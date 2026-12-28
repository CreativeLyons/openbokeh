//! Finds the parts of a mostly black frame that no light reaches, so that the gather can leave them out. The picture of
//! the clear surfaces of a deep image, such as glass, is black almost everywhere. An alpha is 1 almost everywhere, and stays
//! 1 where only solid surfaces reach.
use super::DimLight;
use super::super::OPAQUE_ALPHA;
use crate::convolve_settings::ConvolveSettings;
use crate::runners::adaptive::PreparedLayers;
use ndarray::Array3;

/// Edge in pixels of the cells that the gather writes or skips: the quadrants of a 16 px tile.
const CELL: usize = 8;
/// The search is worth its cost when at least one in this many cells is black.
const BLACK_SHARE: usize = 8;
/// Pixels added to the reach of every cell, for the interpolation between pixels.
const MARGIN: f32 = 2.0;
/// Cells that are gathered around those that something other than a solid surface reaches: a whole tile, for the steps after
/// the gather that read neighbours.
const SOLID_MARGIN: usize = 2;

/// The grid of cells over a frame, whole tiles of two by two.
#[derive(Clone, Copy)]
struct Grid {
    /// Position of the frame in its first tile, x and y.
    origin: [usize; 2],
    /// Frame size, width and height.
    size: [usize; 2],
    /// Columns and rows of cells.
    cells: [usize; 2],
}

impl Grid {
    /// Returns the grid over a frame of `size`, width and height, that starts at `origin` in its first tile.
    fn new(size: [usize; 2], origin: glam::UVec2) -> Self {
        let origin = [origin.x as usize, origin.y as usize];
        Self {
            origin,
            size,
            cells: std::array::from_fn(|axis| (size[axis] + origin[axis]).div_ceil(2 * CELL) * 2),
        }
    }

    /// Returns which cells of the picture `rgba`, four floats per pixel, hold a colour other than zero, or `None` when too
    /// few cells are black to be worth it.
    fn lit(&self, rgba: &[f32]) -> Option<Vec<bool>> {
        let width = self.size[0];
        let lit = self.map(|column, row| {
            let columns = self.pixels(0, column);
            self.pixels(1, row).any(|y| {
                rgba[(y * width + columns.start) * 4..(y * width + columns.end) * 4]
                    .iter()
                    .any(|&value| value != 0.0)
            })
        });
        let black = lit.iter().filter(|&&lit| !lit).count();
        (black * BLACK_SHARE >= lit.len()).then_some(lit)
    }

    /// Returns the pixels along `axis` that cell `cell` covers, none for one outside the frame.
    fn pixels(&self, axis: usize, cell: usize) -> std::ops::Range<usize> {
        let edge = |cell: usize| {
            (cell * CELL)
                .saturating_sub(self.origin[axis])
                .min(self.size[axis])
        };
        edge(cell)..edge(cell + 1)
    }

    /// Returns `value(column, row)` of every cell, row by row, with the rows spread over the threads.
    fn map<R: Send>(&self, value: impl Fn(usize, usize) -> R + Sync) -> Vec<R> {
        let [columns, rows] = self.cells;
        let band = rows.div_ceil(crate::parallel::thread_count()).max(1);
        let value = &value;
        crate::parallel::run_all(
            (0..rows)
                .step_by(band)
                .map(|first| {
                    move || -> Vec<R> {
                        (first..(first + band).min(rows))
                            .flat_map(|row| (0..columns).map(move |column| value(column, row)))
                            .collect()
                    }
                })
                .collect(),
        )
        .into_iter()
        .flatten()
        .collect()
    }
}

/// Returns the skipped quadrants of every tile, `skipped` with every cell added that stays black, or `None` when too few
/// cells are black to be worth it. A cell stays black when neither its own pixels nor any layer pixel of `prepared`
/// whose disc can reach it holds a colour other than zero. `origin` is the position of the frame in its first tile.
pub(super) fn with_black_cells(
    skipped: Option<&[u32]>,
    source: &Array3<f32>,
    prepared: &PreparedLayers,
    origin: glam::UVec2,
    lens: Option<&ConvolveSettings>,
) -> Option<Vec<u32>> {
    let width = prepared.width;
    let grid = Grid::new([width, prepared.height], origin);
    let lit = grid.lit(source.as_slice()?)?;
    let pixels = &*prepared.pixels;
    // Largest radius of the pixels of a cell that hold light, or `None` when it has none.
    let radii = grid.map(|column, row| {
        let columns = grid.pixels(0, column);
        let mut radius = lit[row * grid.cells[0] + column].then_some(0.0_f32);
        for y in grid.pixels(1, row) {
            for pixel in &pixels[y * width + columns.start..y * width + columns.end] {
                for (color, coc) in [
                    (&pixel.near_rgba, pixel.near_coc),
                    (&pixel.far_rgba, pixel.far_coc),
                ] {
                    if color.iter().any(|&value| value != 0.0) {
                        radius = Some(radius.unwrap_or(0.0).max(coc.abs()));
                    }
                }
            }
        }
        radius
    });
    let reached = reached_cells(&grid, &radii, lens, |_, _| false);
    Some(with_unreached(skipped, &grid, &reached, |_| false))
}

/// Like [`with_black_cells`], for the picture `rgba` of `size`, width and height, whose pixels are all blurred by `radius` and lie behind the focal plane.
pub(super) fn black_cells_of_even(
    rgba: &[f32],
    size: [usize; 2],
    radius: f32,
    origin: glam::UVec2,
    lens: Option<&ConvolveSettings>,
) -> Option<Vec<u32>> {
    let grid = Grid::new(size, origin);
    let radii: Vec<_> = grid
        .lit(rgba)?
        .into_iter()
        .map(|lit| lit.then_some(radius))
        .collect();
    let reached = reached_cells(&grid, &radii, lens, |_, _| false);
    Some(with_unreached(None, &grid, &reached, |_| false))
}

/// Returns the quadrants of every tile that are 1 in the blur of `source`, an alpha in every channel, or `None` when too few
/// are to be worth it. Only solid surfaces behind the focus, whose alpha is 1 up to rounding, reach their pixels and those
/// around them. Under the rim of a solid surface in front of the focus the blur can be below 1, also in the picture itself:
/// with axial aberration a colour can miss there what alpha still finds. Cells in `skipped` are left out. The other
/// arguments are those of [`with_black_cells`].
pub(super) fn solid_cells(
    skipped: Option<&[u32]>,
    source: &Array3<f32>,
    prepared: &PreparedLayers,
    origin: glam::UVec2,
    lens: Option<&ConvolveSettings>,
) -> Option<Vec<u32>> {
    let width = prepared.width;
    let grid = Grid::new([width, prepared.height], origin);
    let rgba = source.as_slice()?;
    // Written so that a value that is not a number is not solid.
    let is_one = |value: &f32| (value - 1.0).abs() <= 1.0 - OPAQUE_ALPHA;
    // Largest radius of the pixels of a cell that are not solid and behind the focus, or `None` when all of them are.
    let radii = grid.map(|column, row| {
        let columns = grid.pixels(0, column);
        let mut radius: Option<f32> = None;
        for y in grid.pixels(1, row) {
            let pixels = y * width + columns.start..y * width + columns.end;
            for (pixel, color) in prepared.pixels[pixels.clone()]
                .iter()
                .zip(rgba[pixels.start * 4..pixels.end * 4].chunks_exact(4))
            {
                let is_solid = color.iter().chain(&pixel.far_rgba).all(is_one) && is_one(&pixel.far_valid);
                if !is_solid || pixel.near_valid > 0.0 {
                    let reach = pixel.near_coc.abs().max(pixel.far_coc.abs());
                    radius = Some(radius.unwrap_or(0.0).max(reach));
                }
            }
        }
        radius
    });
    if radii.iter().filter(|radius| radius.is_none()).count() * BLACK_SHARE < radii.len() {
        return None;
    }
    let reached = reached_cells(&grid, &radii, lens, |_, _| false);
    let [columns, rows] = grid.cells;
    let mut gathered = reached.clone();
    for index in (0..reached.len()).filter(|&index| reached[index]) {
        let (column, row) = (index % columns, index / columns);
        let across = column.saturating_sub(SOLID_MARGIN)..(column + SOLID_MARGIN + 1).min(columns);
        for y in row.saturating_sub(SOLID_MARGIN)..(row + SOLID_MARGIN + 1).min(rows) {
            gathered[y * columns + across.start..y * columns + across.end].fill(true);
        }
    }
    let mut solid = with_unreached(None, &grid, &gathered, |_| false);
    if let Some(skipped) = skipped {
        for (solid, skipped) in solid.iter_mut().zip(skipped) {
            *solid &= !skipped;
        }
    }
    Some(solid)
}

/// Writes 1 into the pixels of `gathered` in the quadrants of `solid`, from [`solid_cells`].
pub(super) fn fill_solid_cells(gathered: &mut Array3<f32>, solid: &[u32], origin: glam::UVec2) {
    let (_, width, channels) = gathered.dim();
    let (left, top) = (origin.x as usize, origin.y as usize);
    let tiles_x = (width + left).div_ceil(2 * CELL);
    let Some(values) = gathered.as_slice_mut() else {
        return;
    };
    crate::parallel::fill_bands(values, width * channels, |start, band| {
        let first = start / (width * channels);
        for (y, row) in (first + top..).zip(band.chunks_exact_mut(width * channels)) {
            let tiles = &solid[y / (2 * CELL) * tiles_x..][..tiles_x];
            for cell in 0..2 * tiles_x {
                if tiles[cell / 2] & (1 << (y / CELL % 2 * 2 + cell % 2)) != 0 {
                    let edge = |cell: usize| (cell * CELL).saturating_sub(left).min(width);
                    row[edge(cell) * channels..edge(cell + 1) * channels].fill(1.0);
                }
            }
        }
    });
}

/// Returns the skipped quadrants of every tile, `skipped` with every cell added that lies outside the kept part of
/// `dim` and that only light up to its limit reaches, or `None` when the frame has no such cell. The other arguments
/// are those of [`with_black_cells`].
pub(super) fn with_dim_cells(
    skipped: Option<&[u32]>,
    source: &Array3<f32>,
    prepared: &PreparedLayers,
    origin: glam::UVec2,
    lens: Option<&ConvolveSettings>,
    dim: DimLight,
) -> Option<Vec<u32>> {
    let (width, height) = (prepared.width, prepared.height);
    let origin = [origin.x as usize, origin.y as usize];
    let grid = Grid {
        origin,
        size: [width, height],
        cells: [
            (width + origin[0]).div_ceil(2 * CELL) * 2,
            (height + origin[1]).div_ceil(2 * CELL) * 2,
        ],
    };
    // Cells that touch the kept part, with one more around it for the steps after the gather that read neighbours.
    let kept: [std::ops::Range<usize>; 2] = std::array::from_fn(|axis| {
        let cell = |pixel: i32| (pixel.max(0) as usize + origin[axis]) / CELL;
        cell(dim.kept[axis]).saturating_sub(1)
            ..(cell(dim.kept[axis + 2] - 1) + 2).min(grid.cells[axis])
    });
    let covers = |columns: &std::ops::Range<usize>, rows: &std::ops::Range<usize>| {
        kept[0].start <= columns.start
            && columns.end <= kept[0].end
            && kept[1].start <= rows.start
            && rows.end <= kept[1].end
    };
    if covers(&(0..grid.cells[0]), &(0..grid.cells[1])) {
        return None;
    }
    let rgba = source.as_slice()?;
    // Written so that a value that is not a number counts as bright.
    let bright = |color: &[f32]| !color[..3].iter().all(|&value| value <= dim.limit);
    let radii = grid.map(|column, row| {
        let columns = grid.pixels(0, column);
        let mut radius: Option<f32> = None;
        for y in grid.pixels(1, row) {
            let pixels = y * width + columns.start..y * width + columns.end;
            for (pixel, color) in prepared.pixels[pixels.clone()]
                .iter()
                .zip(rgba[pixels.start * 4..pixels.end * 4].chunks_exact(4))
            {
                for (color, coc) in [
                    (color, 0.0),
                    (&pixel.near_rgba[..], pixel.near_coc),
                    (&pixel.far_rgba[..], pixel.far_coc),
                ] {
                    if bright(color) {
                        radius = Some(radius.unwrap_or(0.0).max(coc.abs()));
                    }
                }
            }
        }
        radius
    });
    let reached = reached_cells(&grid, &radii, lens, covers);
    let is_kept = |[column, row]: [usize; 2]| kept[0].contains(&column) && kept[1].contains(&row);
    Some(with_unreached(skipped, &grid, &reached, is_kept))
}

/// Returns which cells of `grid` the light of any cell can reach, given the largest radius of the light in each cell,
/// or `None` for a cell without any. Light whose reach, in columns and rows, `ignored` holds for is left out.
fn reached_cells(
    grid: &Grid,
    radii: &[Option<f32>],
    lens: Option<&ConvolveSettings>,
    ignored: impl Fn(&std::ops::Range<usize>, &std::ops::Range<usize>) -> bool,
) -> Vec<bool> {
    let origin = grid.origin;
    let [columns, rows] = grid.cells;
    let mut reached = vec![false; columns * rows];
    for (index, radius) in radii.iter().enumerate() {
        let Some(radius) = radius else { continue };
        let (column, row) = (index % columns, index / columns);
        let warp = lens.map_or(1.0, |lens| {
            let corner = glam::Vec2::new(column as f32, row as f32) * CELL as f32
                - glam::Vec2::new(origin[0] as f32, origin[1] as f32)
                + glam::Vec2::new(lens.full_region.x as f32, lens.full_region.y as f32);
            lens.astigmatic_reach(corner, corner + (CELL - 1) as f32)
        });
        // A cell beside the light is always kept, as in the gather's own search radii. The limit keeps an endless
        // reach countable.
        let reach =
            ((radius * warp + MARGIN) / CELL as f32).min((columns + rows) as f32) as usize + 1;
        let across = column.saturating_sub(reach)..(column + reach + 1).min(columns);
        let down = row.saturating_sub(reach)..(row + reach + 1).min(rows);
        if ignored(&across, &down) {
            continue;
        }
        for y in down {
            reached[y * columns + across.start..y * columns + across.end].fill(true);
        }
    }
    reached
}

/// Returns `skipped`, or no skipped quadrants, with every cell of `grid` added that is neither `reached` nor `kept`.
fn with_unreached(
    skipped: Option<&[u32]>,
    grid: &Grid,
    reached: &[bool],
    kept: impl Fn([usize; 2]) -> bool,
) -> Vec<u32> {
    let [columns, rows] = grid.cells;
    let mut masks = skipped.map_or_else(|| vec![0; columns * rows / 4], <[u32]>::to_vec);
    for (index, _) in reached.iter().enumerate().filter(|&(_, &reached)| !reached) {
        let (column, row) = (index % columns, index / columns);
        if kept([column, row]) {
            continue;
        }
        masks[row / 2 * (columns / 2) + column / 2] |= 1 << (row % 2 * 2 + column % 2);
    }
    masks
}

#[cfg(test)]
/// Tests of which cells stay black, which need no GPU.
mod tests {
    use super::*;
    use crate::runners::adaptive::AdaptiveLayerPixel;
    use bytemuck::Zeroable;

    /// A black frame of `width` by `height` whose far layer is valid everywhere, and its `lights`: x, y and radius.
    fn black_frame(
        (width, height): (usize, usize),
        lights: &[(usize, usize, f32)],
    ) -> (Array3<f32>, PreparedLayers) {
        let mut pixels = vec![AdaptiveLayerPixel::zeroed(); width * height];
        for pixel in &mut pixels {
            pixel.far_coc = -60.0;
            pixel.far_valid = 1.0;
        }
        let mut source = Array3::zeros((height, width, 4));
        for &(x, y, radius) in lights {
            pixels[y * width + x].far_rgba = [0.0, 0.5, 0.0, 0.0];
            pixels[y * width + x].far_coc = -radius;
            source[[y, x, 1]] = 0.5;
        }
        let prepared = PreparedLayers {
            width,
            height,
            pixels: pixels.into(),
            near_edge_distance: vec![-1.0; width * height].into(),
        };
        (source, prepared)
    }

    /// Whether `masks` leave out pixel `(x, y)` of a frame of `width` at `origin` in its first tile.
    fn is_skipped(masks: &[u32], width: usize, origin: [usize; 2], (x, y): (usize, usize)) -> bool {
        let (gx, gy) = (x + origin[0], y + origin[1]);
        let mask = masks[gy / 16 * (width + origin[0]).div_ceil(16) + gx / 16];
        mask & (1 << (gy % 16 / 8 * 2 + gx % 16 / 8)) != 0
    }

    #[test]
    /// Verifies that every pixel under the disc of a light is gathered, that pixels well away from all of them are
    /// not, and that a light held by the layers alone counts too, at several positions in the tile grid.
    fn pixels_in_reach_of_a_light_are_gathered() {
        let size = (203, 151);
        let lights = [(3, 5, 0.0), (90, 70, 21.5), (202, 150, 9.0), (150, 20, 1.0)];
        for origin in [[0, 0], [5, 11], [15, 8]] {
            let (mut source, prepared) = black_frame(size, &lights);
            source[[70, 90, 1]] = 0.0;
            let at = glam::UVec2::new(origin[0] as u32, origin[1] as u32);
            let masks = with_black_cells(None, &source, &prepared, at, None).unwrap();
            for y in 0..size.1 {
                for x in 0..size.0 {
                    let gap = |light: &(usize, usize, f32)| {
                        x.abs_diff(light.0).max(y.abs_diff(light.1)) as f32 - light.2
                    };
                    let nearest = lights.iter().map(gap).fold(f32::MAX, f32::min);
                    let skipped = is_skipped(&masks, size.0, origin, (x, y));
                    assert!(!skipped || nearest > MARGIN, "({x}, {y}) at {origin:?}");
                    assert!(skipped || nearest < 32.0, "({x}, {y}) at {origin:?}");
                }
            }
        }
    }

    #[test]
    /// Verifies that dim light outside the kept part is left out, that every pixel in reach of a bright light is
    /// gathered, and that the kept part is gathered whole, at several positions in the tile grid.
    fn dim_light_is_left_out_around_the_kept_part() {
        let size = (203, 151);
        for origin in [[0, 0], [5, 11], [15, 8]] {
            let (mut source, mut prepared) = black_frame(size, &[]);
            source.fill(0.4);
            for pixel in prepared.pixels.iter_mut() {
                pixel.far_rgba = [0.4; 4];
            }
            let light = &mut prepared.pixels[20 * size.0 + 180];
            (light.near_rgba, light.near_coc) = ([0.0, 0.0, 0.6, 1.0], 17.0);
            let at = glam::UVec2::new(origin[0] as u32, origin[1] as u32);
            let dim = DimLight {
                kept: [40, 0, 120, 100],
                limit: 0.5,
            };
            let masks = with_dim_cells(None, &source, &prepared, at, None, dim).unwrap();
            for y in 0..size.1 {
                for x in 0..size.0 {
                    let skipped = is_skipped(&masks, size.0, origin, (x, y));
                    let kept = (40..120).contains(&x) && y < 100;
                    let gap = x.abs_diff(180).max(y.abs_diff(20)) as f32 - 17.0;
                    assert!(!skipped || (!kept && gap > MARGIN), "({x}, {y}) {origin:?}");
                    let outside = !(24..136).contains(&x) || y >= 116;
                    assert!(skipped || !outside || gap < 32.0, "({x}, {y}) {origin:?}");
                }
            }
            let whole = DimLight {
                kept: [0, 0, size.0 as i32, size.1 as i32],
                ..dim
            };
            assert!(with_dim_cells(None, &source, &prepared, at, None, whole).is_none());
        }
    }

    #[test]
    /// Verifies that an alpha is gathered wherever a surface reaches that is not solid or lies in front of the focus, that
    /// the rest is not, that rounding does not count, and that exactly the skipped pixels are filled.
    fn solid_parts_of_an_alpha_are_left_out() {
        let size = (203, 151);
        let holes = [(3, 5, 0.0), (90, 70, 21.5), (202, 150, 9.0), (150, 20, 1.0)];
        for origin in [[0, 0], [5, 11], [15, 8]] {
            let (mut source, mut prepared) = black_frame(size, &[]);
            source.fill(1.0 - f32::EPSILON);
            for pixel in prepared.pixels.iter_mut() {
                (pixel.far_rgba, pixel.far_valid) = ([1.0 + f32::EPSILON; 4], 1.0);
            }
            for (index, &(x, y, radius)) in holes.iter().enumerate() {
                let pixel = &mut prepared.pixels[y * size.0 + x];
                pixel.far_coc = -radius;
                match index % 3 {
                    0 => source[[y, x, 3]] = 0.9,
                    1 => pixel.far_rgba = [0.5; 4],
                    // Solid as well, but in front of the focus.
                    _ => (pixel.near_rgba, pixel.near_valid, pixel.near_coc) = ([1.0; 4], 1.0, radius),
                }
            }
            let at = glam::UVec2::new(origin[0] as u32, origin[1] as u32);
            let solid = solid_cells(None, &source, &prepared, at, None).unwrap();
            let mut filled = Array3::zeros((size.1, size.0, 5));
            fill_solid_cells(&mut filled, &solid, at);
            for y in 0..size.1 {
                for x in 0..size.0 {
                    let gap = |hole: &(usize, usize, f32)| {
                        x.abs_diff(hole.0).max(y.abs_diff(hole.1)) as f32 - hole.2
                    };
                    let nearest = holes.iter().map(gap).fold(f32::MAX, f32::min);
                    let is_left_out = is_skipped(&solid, size.0, origin, (x, y));
                    assert!(!is_left_out || nearest > MARGIN + 16.0, "({x}, {y}) at {origin:?}");
                    assert!(is_left_out || nearest < 48.0, "({x}, {y}) at {origin:?}");
                    let expected = f32::from(u8::from(is_left_out));
                    assert!((0..5).all(|c| filled[[y, x, c]] == expected), "({x}, {y})");
                }
            }
            let before = vec![0b1111; solid.len()];
            let none = solid_cells(Some(&before), &source, &prepared, at, None).unwrap();
            assert!(none.iter().all(|&cells| cells == 0));
            source.fill(0.5);
            assert!(solid_cells(None, &source, &prepared, at, None).is_none());
        }
    }

    #[test]
    /// Verifies that quadrants skipped before stay skipped, also where light reaches.
    fn earlier_skips_are_kept() {
        let (source, prepared) = black_frame((64, 64), &[(8, 8, 20.0)]);
        let mut before = vec![0; 16];
        before[0] = 0b0110;
        let masks =
            with_black_cells(Some(&before), &source, &prepared, glam::UVec2::ZERO, None).unwrap();
        assert_eq!((masks[0], masks[15]), (0b0110, 0b1111));
    }

    #[test]
    /// Verifies that a frame without black areas is left alone.
    fn bright_frames_are_not_searched() {
        let (mut source, prepared) = black_frame((64, 64), &[]);
        source.fill(0.1);
        assert!(with_black_cells(None, &source, &prepared, glam::UVec2::ZERO, None).is_none());
    }
}

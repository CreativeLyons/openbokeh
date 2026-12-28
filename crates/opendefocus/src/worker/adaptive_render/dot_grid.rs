//! The test view: points and lines of light on black, blurred by the lens of a render. Nothing is gathered over the
//! frame. Every tile of the image adds up the discs that reach it, with the weights of the same shader function as the
//! gather, and a line, which is straight and hardly changes along its way, gets the light across it at a few places.
use super::{
    inputs::{aperture_resolution, build_aperture},
    light_loss::LightLoss,
    plan::FrameGeometry,
};
use crate::{
    convolve_settings::ConvolveSettings,
    datamodel::{Settings, render::RenderSpecs, settings_to_convolve_settings},
    error::{Error, Result},
    fill_bands, validate_adaptive_settings,
    runners::{
        WgpuRunner,
        dot_grid::{Point, ROW_CELLS, Row},
    },
};
use glam::Vec2;
use ndarray::{Array3, ArrayViewMut3};

/// Smallest CoC of a point: a disc that stays within its own pixel, and one without a size has no shape.
const LEAST_COC: f32 = 0.5;
/// Most times its CoC that light can land away from its source. Beyond it the astigmatic warp folds over.
const MOST_REACH: f32 = 4.0;
/// Pixels between two places of a line at which the light across it is worked out, where the blur is small, and that as
/// part of what the light reaches where it is large.
const STATION_SPACING: f32 = 32.0;
const STATION_SHARE: f32 = 0.25;
/// Most points of a line that a place of it adds up.
const LINE_POINTS: f32 = 96.0;
/// Points of a line between two whose reach is worked out.
const REACH_STEP: usize = 4;
/// Cells across a square that the light of a whole disc is summed in. A disc that fits takes a cell for each pixel.
const DISC_CELLS: usize = 2 * ROW_CELLS;
/// Rows of a tile of the image, which is [`ROW_CELLS`] wide.
const TILE_ROWS: usize = 16;

/// A point of light.
#[derive(Clone, Copy, Debug)]
pub struct GridPoint {
    /// Frame pixel (x, y), whole in the middle of a pixel.
    pub place: [f32; 2],
    /// Signed CoC in pixels, positive in front of the focal plane.
    pub coc: f32,
}

/// A straight line of light: points at equal steps of about a pixel.
#[derive(Clone, Debug)]
pub struct GridLine(pub Vec<GridPoint>);

/// What [`crate::OpenDefocusRenderer::draw_light_grid`] draws.
#[allow(missing_debug_implementations, reason = "holds a function")]
pub struct LightGrid<'a> {
    /// Points of light.
    pub dots: &'a [GridPoint],
    /// Lines of light.
    pub lines: &'a [GridLine],
    /// How bright the disc of every point is, whatever its size.
    pub dot_level: f32,
    /// How bright the middle of a line is, whatever its blur.
    pub line_level: f32,
    /// Pixels across a point and a line in focus.
    pub dot_width: f32,
    /// See `dot_width`.
    pub line_width: f32,
    /// The light that a source of the given light at the given place gets before the blur, as for a highlight boost.
    pub boost: &'a (dyn Fn(f32, [f32; 2]) -> f32 + Sync),
}

/// A place on a line at which the light across it is worked out.
struct Station {
    /// Index of the point of the line.
    index: usize,
    /// Pixels to each side that the light reaches, and along the line that light comes from.
    extent: f32,
    /// See `extent`.
    along: f32,
}

/// A line and the places on it.
struct Course<'a> {
    /// The points of the line.
    line: &'a [GridPoint],
    /// Direction of the line, and pixels between two of its points.
    along: Vec2,
    /// See `along`.
    step: f32,
    /// Samples across the line at each station.
    samples: usize,
    /// The places, in their order on the line.
    stations: Vec<Station>,
}

/// The light across a line at its places.
struct Profile {
    /// Place of the first point of the line, relative to the image.
    start: Vec2,
    /// Direction of the line, and pixels between two of its points.
    along: Vec2,
    /// See `along`.
    step: f32,
    /// Place of every station in points, and its extent.
    stations: Vec<(f32, f32)>,
    /// Samples across the line at each station.
    samples: usize,
    /// Light of every sample, station by station.
    light: Vec<[f32; 4]>,
}

/// Points and rows for the shader.
#[derive(Default)]
struct Work {
    /// Rows of cells.
    rows: Vec<Row>,
    /// Points that the rows add up.
    points: Vec<Point>,
}

impl Work {
    /// Adds `cells` cells from `at` on, which add up the `points` from `first_point` on.
    fn add(&mut self, at: Vec2, step: Vec2, cells: usize, (first_point, points): (usize, usize)) {
        for part in 0..cells.div_ceil(ROW_CELLS) {
            let from = part * ROW_CELLS;
            self.rows.push(Row {
                at: (at + step * from as f32).to_array(),
                step: step.to_array(),
                first_point: first_point as u32,
                points: points as u32,
                cells: (cells - from).min(ROW_CELLS) as u32,
                padding: 0,
            });
        }
    }
}

/// Returns the CoC of `point` with a size of at least [`LEAST_COC`].
fn sized(point: &GridPoint) -> f32 {
    point.coc.abs().max(LEAST_COC).copysign(point.coc)
}

/// Returns how far the light of `point` can land from it, in pixels.
fn reach_of(lens: &ConvolveSettings, point: &GridPoint) -> f32 {
    let place = Vec2::from(point.place);
    sized(point).abs() * lens.astigmatic_reach(place, place).clamp(1.0, MOST_REACH) + 1.0
}

/// Returns the sum of `weights` per channel, where a channel without any counts as one.
fn total(weights: impl Iterator<Item = [f32; 4]>) -> [f32; 4] {
    let sum = weights.fold([0.0; 4], |sum: [f32; 4], weight| std::array::from_fn(|c| sum[c] + weight[c]));
    sum.map(|sum| if sum > 0.0 { sum } else { 1.0 })
}

/// Returns the shares of a source `width` pixels wide that lie in the pixels around its middle, from `-n` to `n`.
fn spread(width: f32) -> Vec<f32> {
    let reach = (width * 0.5 - 0.5).max(0.0).ceil() as i32;
    let covered = |at: i32| (width * 0.5 + 0.5 - at.abs() as f32).clamp(0.0, 1.0);
    let sum: f32 = (-reach..=reach).map(covered).sum();
    (-reach..=reach).map(|at| covered(at) / sum).collect()
}

/// Adds a square of cells around `point`, whose light reaches `reach` pixels far. Returns its first row, its cells across
/// and the area of a cell in pixels.
fn add_disc(work: &mut Work, point: &GridPoint, at: Vec2, reach: f32) -> (usize, usize, f32) {
    let across = 2 * reach.ceil() as usize + 1;
    let cells = across.min(DISC_CELLS);
    let step = across as f32 / cells as f32;
    let (first_row, first_point) = (work.rows.len(), work.points.len());
    work.points.push(Point { place: at.to_array(), coc: sized(point), reach: f32::MAX.sqrt(), light: [1.0; 4] });
    let corner = at - 0.5 * step * (cells - 1) as f32;
    for y in 0..cells {
        work.add(corner + Vec2::new(0.0, y as f32 * step), Vec2::new(step, 0.0), cells, (first_point, 1));
    }
    (first_row, cells, step * step)
}

/// Adds the tiles of an image `width` by `height` pixels that light reaches. `dots` are in pixels of that image, whose
/// corner is at `corner`. Returns the first row of every tile, line by line, and the number of tiles in a line.
fn add_tiles(work: &mut Work, dots: &[Point], (width, height): (usize, usize), corner: Vec2) -> (Vec<Option<usize>>, usize) {
    // Pixels from `place` to the closest one of `count` from `first` on.
    let away = |place: f32, first: usize, count: usize| (first as f32 - place).max(place - (first + count - 1) as f32).max(0.0);
    let mut tiles = Vec::new();
    for top in (0..height).step_by(TILE_ROWS) {
        let rows = TILE_ROWS.min(height - top);
        let near: Vec<(&Point, f32)> =
            dots.iter().map(|dot| (dot, away(dot.place[1], top, rows))).filter(|(dot, down)| *down < dot.reach).collect();
        for left in (0..width).step_by(ROW_CELLS) {
            let cells = ROW_CELLS.min(width - left);
            let first_point = work.points.len();
            let reaches = near.iter().filter(|(dot, down)| away(dot.place[0], left, cells).hypot(*down) < dot.reach);
            work.points.extend(reaches.map(|(dot, _)| Point { place: (Vec2::from(dot.place) + corner).to_array(), ..**dot }));
            let points = work.points.len() - first_point;
            tiles.push((points > 0).then_some(work.rows.len()));
            if points > 0 {
                for row in 0..rows {
                    work.add(corner + Vec2::new(left as f32, (top + row) as f32), Vec2::X, cells, (first_point, points));
                }
            }
        }
    }
    (tiles, width.div_ceil(ROW_CELLS))
}

impl<'a> Course<'a> {
    /// Finds the places of `line` whose light can be seen, for which `visible` gets a point and the pixels around it.
    fn new(line: &'a [GridPoint], width: f32, lens: &ConvolveSettings, visible: impl Fn(&GridPoint, f32) -> bool) -> Option<Self> {
        let way = Vec2::from(line.last()?.place) - Vec2::from(line.first()?.place);
        let step = way.length() / (line.len() - 1).max(1) as f32;
        if step <= 0.0 {
            return None;
        }
        let reaches: Vec<(usize, f32)> = (0..line.len()).step_by(REACH_STEP).map(|index| (index, reach_of(lens, &line[index]))).collect();
        let mut stations = Vec::new();
        let mut next = 0;
        while next < line.len() {
            let index = next;
            let own = reach_of(lens, &line[index]);
            let (mut extent, mut along) = (own, own);
            // Where the blur grows along the line, light comes from farther away than the blur here.
            for &(other, reach) in &reaches {
                let away = other.abs_diff(index) as f32 * step;
                if away < reach {
                    along = along.max(away + REACH_STEP as f32 * step);
                    extent = extent.max((reach * reach - away * away).sqrt());
                }
            }
            extent += 0.5 * width + 1.0;
            let spacing = STATION_SPACING.max(STATION_SHARE * extent);
            if visible(&line[index], extent + 2.0 * spacing) {
                stations.push(Station { index, extent, along });
            }
            next = index + (spacing / step).round().max(1.0) as usize;
            if index + 1 < line.len() {
                next = next.min(line.len() - 1);
            }
        }
        let most = stations.iter().map(|station| station.extent).fold(0.0, f32::max);
        let samples = if 2.0 * most < ROW_CELLS as f32 { ROW_CELLS } else { 2 * ROW_CELLS };
        (!stations.is_empty()).then(|| Self { line, along: way.normalize(), step, samples, stations })
    }

    /// Adds the cells across the line at every station. `level` tells how bright the middle of the line is at a point.
    /// Returns the first row of each and its light, summed across.
    fn add_to(&self, work: &mut Work, to_shader: impl Fn(Vec2) -> Vec2, level: impl Fn(&GridPoint) -> [f32; 4]) -> Vec<(usize, [f32; 4])> {
        let across = self.along.perp();
        let add = |station: &Station| {
            let (first_row, first_point) = (work.rows.len(), work.points.len());
            let own = self.line[station.index];
            let count = (2.0 * station.along).clamp(0.5 * ROW_CELLS as f32, LINE_POINTS).round();
            // Light that a disc gives to the line across: what it has, over its area, on the chord there.
            let chord = |coc: f32, away: f32| (coc * coc - away * away).max(0.0).sqrt() / (coc * coc);
            let (mut light, mut even) = ([0.0; 4], 0.0);
            for number in 0..count as usize {
                let away = station.along * ((2 * number + 1) as f32 / count - 1.0);
                even += chord(sized(&own), away);
                let at = station.index as f32 + away / self.step;
                if at < 0.0 || at > (self.line.len() - 1) as f32 {
                    continue;
                }
                let before = (at as usize).min(self.line.len() - 2);
                let (low, high) = (self.line[before], self.line[before + 1]);
                let place = Vec2::from(low.place).lerp(high.place.into(), at - before as f32);
                let point = GridPoint { place: place.to_array(), coc: low.coc + (high.coc - low.coc) * (at - before as f32) };
                let own_light = level(&point);
                let chord = chord(sized(&point), away);
                light.iter_mut().zip(own_light).for_each(|(sum, light)| *sum += light * chord);
                work.points.push(Point {
                    place: to_shader(place).to_array(),
                    coc: sized(&point),
                    reach: f32::MAX.sqrt(),
                    light: own_light,
                });
            }
            let at = to_shader(own.place.into()) - across * station.extent;
            let between = across * (2.0 * station.extent / (self.samples - 1) as f32);
            work.add(at, between, self.samples, (first_point, work.points.len() - first_point));
            // Half of what the chords of an even blur come to, in case it is too small for the steps.
            let least = 0.25 * std::f32::consts::PI * 0.5 * count / station.along;
            (first_row, light.map(|light| light / even.max(least)))
        };
        self.stations.iter().map(add).collect()
    }

    /// Returns the light across the line for the `weights` and `lights` of [`Self::add_to`]. The line is `line_width` pixels wide,
    /// and `start` is its first point in the image.
    fn profile(&self, weights: &[[f32; 4]], lights: &[(usize, [f32; 4])], line_width: f32, start: Vec2) -> Profile {
        let mut light = Vec::with_capacity(lights.len() * self.samples);
        for (station, (first_row, level)) in self.stations.iter().zip(lights) {
            let first = first_row * ROW_CELLS;
            let weights = &weights[first..first + self.samples];
            let spacing = 2.0 * station.extent / (self.samples - 1) as f32;
            let sums = total(weights.iter().copied());
            let share: [f32; 4] = std::array::from_fn(|c| level[c] * line_width / (sums[c] * spacing));
            // The line is as wide as its light is even across.
            let kernel = spread((line_width / spacing).max(1.0));
            let reach = kernel.len() / 2;
            light.extend((0..self.samples).map(|at| {
                let mut sum = [0.0; 4];
                for (offset, part) in kernel.iter().enumerate() {
                    if let Some(weight) = (at + offset).checked_sub(reach).and_then(|at| weights.get(at)) {
                        sum.iter_mut().zip(weight).for_each(|(sum, weight)| *sum += weight * part);
                    }
                }
                std::array::from_fn(|c| sum[c] * share[c])
            }));
        }
        Profile {
            start,
            along: self.along,
            step: self.step,
            stations: self.stations.iter().map(|station| (station.index as f32, station.extent)).collect(),
            samples: self.samples,
            light,
        }
    }
}

/// Draws `grid` over the black `image`, which covers the full region of `specs`.
///
/// # Errors
/// Returns an error when the settings or sizes are not valid, or the GPU work fails.
pub(crate) async fn draw(
    runner: &WgpuRunner,
    specs: &RenderSpecs,
    settings: &Settings,
    mut image: ArrayViewMut3<'_, f32>,
    grid: &LightGrid<'_>,
    filter: Option<Array3<f32>>,
) -> Result<()> {
    let _rendering = runner.begin_render();
    validate_adaptive_settings(settings)?;
    let frame = FrameGeometry::new(specs, image.dim())?;
    let origin = Vec2::new(frame.full.x as f32, frame.full.y as f32);
    let size = Vec2::new(frame.width as f32, frame.height as f32);
    let aperture = build_aperture(runner, filter, settings)?;
    let resolution = aperture_resolution(aperture.as_deref(), settings);
    let mut lens = settings_to_convolve_settings(settings, specs, resolution, 0);
    let all = || grid.dots.iter().chain(grid.lines.iter().flat_map(|line| &line.0));
    let farthest = all().map(|point| reach_of(&lens, point)).fold(0.0, f32::max);
    if !farthest.is_finite() {
        return Err(Error::InvalidParameter);
    }
    let visible = |point: &GridPoint, reach: f32| {
        let place = Vec2::from(point.place) - origin;
        (place + reach).cmpge(Vec2::ZERO).all() && (place - reach).cmple(size).all()
    };
    let courses: Vec<Course<'_>> =
        grid.lines.iter().filter_map(|line| Course::new(&line.0, grid.line_width, &lens, visible)).collect();
    let discs: Vec<(&GridPoint, f32)> = grid
        .dots
        .iter()
        .map(|dot| (dot, reach_of(&lens, dot)))
        .filter(|(dot, reach)| visible(dot, reach + grid.dot_width))
        .collect();
    // The shader counts pixels from zero, and discs go on past the edge of the frame.
    let margin = (4.0 * farthest).ceil() + 4.0 * STATION_SPACING;
    lens.full_region.x -= margin as i32;
    lens.full_region.y -= margin as i32;
    let to_shader = |place: Vec2| place - origin + margin;
    // What the lens effects keep out, for a source that covers the given pixels.
    let loss = LightLoss::new(settings, specs, aperture.as_deref());
    let kept = |point: &GridPoint, covers: [f32; 2]| {
        loss.as_ref().map_or([1.0; 4], |loss| loss.kept_on_black(point.place.into(), point.coc, covers))
    };

    // First the light that the lens lets through for every disc, and how much that is for its size in the middle of the
    // picture, so that every disc and every shape comes out equally bright.
    let largest = grid.dots.iter().map(|dot| dot.coc.abs()).fold(LEAST_COC * 8.0, f32::max);
    let middle = GridPoint { place: lens.center.to_array(), coc: -largest };
    let mut work = Work::default();
    let mut place_disc = |point: &GridPoint, reach| add_disc(&mut work, point, to_shader(point.place.into()), reach);
    let whole = place_disc(&middle, reach_of(&lens, &middle));
    let squares: Vec<_> = discs.iter().map(|&(dot, reach)| place_disc(dot, reach)).collect();
    let weights = runner.weigh_points(&work.rows, &work.points, &lens, aperture.as_deref()).await?;
    let sum_of = |&(first_row, cells, area): &(usize, usize, f32)| {
        let length = cells.next_multiple_of(ROW_CELLS);
        let rows = weights[first_row * ROW_CELLS..].chunks_exact(length).take(cells);
        total(rows.flat_map(|row| &row[..cells]).map(|weight| weight.map(|weight| weight * area)))
    };
    let open = sum_of(&whole)[..3].iter().fold(0.0_f32, |most, sum| most.max(*sum));

    // Then the light of all of them in the image, with as many pixels around it as a dot in focus covers.
    let dot = spread(grid.dot_width);
    let half = dot.len() / 2;
    let dot_area = (1.0 / dot.iter().fold(0.0_f32, |most, share| most.max(*share))).powi(2);
    let lights: Vec<Point> = discs
        .iter()
        .zip(&squares)
        .map(|(&(point, reach), square)| {
            // As bright as its disc is large, so that all discs look alike.
            let light = grid.dot_level * (open * point.coc.powi(2) / dot_area).max(1.0);
            let light = (grid.boost)(light, point.place) * dot_area;
            let place = (Vec2::from(point.place) - origin).round() + half as f32;
            let (sums, kept) = (sum_of(square), kept(point, [grid.dot_width; 2]));
            Point { place: place.to_array(), coc: sized(point), reach, light: std::array::from_fn(|c| light * kept[c] / sums[c]) }
        })
        .collect();
    let mut work = Work::default();
    let (width, wide) = (frame.width, frame.width + 2 * half);
    let (tiles, tiles_across) = add_tiles(&mut work, &lights, (wide, frame.height + 2 * half), to_shader(origin) - half as f32);
    let level = |point: &GridPoint| {
        let level = grid.line_level * (open * sized(point).abs() / (2.0 * grid.line_width)).max(1.0);
        let level = (grid.boost)(level, point.place);
        kept(point, [grid.line_width, f32::INFINITY]).map(|kept| level * kept)
    };
    let across: Vec<_> = courses.iter().map(|course| course.add_to(&mut work, to_shader, level)).collect();
    let weights = runner.weigh_points(&work.rows, &work.points, &lens, aperture.as_deref()).await?;
    if crate::abort::get_aborted() {
        return Err(Error::AdaptiveCancelled);
    }
    let profiles: Vec<Profile> = courses
        .iter()
        .zip(&across)
        .map(|(course, lights)| course.profile(&weights, lights, grid.line_width, Vec2::from(course.line[0].place) - origin))
        .collect();

    let channels = frame.channels;
    let row_length = width * channels;
    let pixels = image.as_slice_mut().ok_or(Error::NonContiguousArray)?;
    fill_bands(pixels, row_length, |start, band| {
        let (mut line, mut down) = (vec![[0.0_f32; 4]; width], vec![[0.0_f32; 4]; wide]);
        for (index, row) in band.chunks_exact_mut(row_length).enumerate() {
            let y = start / row_length + index;
            line.fill([0.0; 4]);
            for profile in &profiles {
                profile.add_to(&mut line, y);
            }
            // Every disc is that of a point. A dot is as many of them as it has pixels, down and then across.
            down.fill([0.0; 4]);
            let mut is_lit = false;
            for (y, part) in (y..).zip(&dot) {
                let tiles = tiles.iter().skip(y / TILE_ROWS * tiles_across);
                for (tile, to) in tiles.zip(down.chunks_mut(ROW_CELLS)) {
                    let Some(first_row) = tile else { continue };
                    is_lit = true;
                    for (to, light) in to.iter_mut().zip(&weights[(first_row + y % TILE_ROWS) * ROW_CELLS..]) {
                        for c in 0..4 {
                            to[c] += light[c] * part;
                        }
                    }
                }
            }
            if is_lit {
                for (to, around) in line.iter_mut().zip(down.windows(dot.len())) {
                    for (light, part) in around.iter().zip(&dot) {
                        for c in 0..4 {
                            to[c] += light[c] * part;
                        }
                    }
                }
            }
            for (to, from) in row.chunks_exact_mut(channels).zip(&line) {
                to.copy_from_slice(&from[..channels]);
            }
        }
    });
    Ok(())
}

impl Profile {
    /// Adds the light of the line to `row`, the pixels of the image row `y`.
    fn add_to(&self, row: &mut [[f32; 4]], y: usize) {
        let across = self.along.perp();
        let (Some(first), Some(last)) = (self.stations.first(), self.stations.last()) else { return };
        let most = self.stations.iter().map(|(_, extent)| *extent).fold(0.0, f32::max);
        let left = Vec2::new(0.0, y as f32) - self.start;
        // Pixels from the line and points along it, at the first pixel of the row and from one pixel to the next.
        let (away, place) = (left.dot(across), left.dot(self.along) / self.step);
        let (away_step, place_step) = (across.x, self.along.x / self.step);
        let mut range = (0.0_f32, row.len() as f32);
        for (value, step, low, high) in [(away, away_step, -most, most), (place, place_step, first.0, last.0)] {
            if step.abs() < 1.0e-6 {
                if value < low || value > high {
                    return;
                }
            } else {
                let (a, b) = ((low - value) / step, (high - value) / step);
                range = (range.0.max(a.min(b)), range.1.min(a.max(b) + 1.0));
            }
        }
        let (from, to) = (range.0.ceil().max(0.0) as usize, range.1.max(0.0) as usize);
        let mut station = 0;
        let last = self.stations.len() - 1;
        let sample = |station: usize, share: f32| {
            let at = share * (self.samples - 1) as f32;
            let before = (at as usize).min(self.samples - 2);
            let on = at - before as f32;
            let first = station * self.samples + before;
            let (low, high) = (&self.light[first], &self.light[first + 1]);
            std::array::from_fn::<f32, 4, _>(|c| low[c] + (high[c] - low[c]) * on)
        };
        for (x, pixel) in row.iter_mut().enumerate().take(to).skip(from) {
            let (away, place) = (away + away_step * x as f32, place + place_step * x as f32);
            while station > 0 && self.stations[station].0 > place {
                station -= 1;
            }
            while station + 1 < last && self.stations[station + 1].0 <= place {
                station += 1;
            }
            let next = (station + 1).min(last);
            let (low, high) = (self.stations[station], self.stations[next]);
            let on = if next == station { 0.0 } else { ((place - low.0) / (high.0 - low.0)).clamp(0.0, 1.0) };
            let extent = low.1 + (high.1 - low.1) * on;
            let share = 0.5 + 0.5 * away / extent;
            if !(0.0..=1.0).contains(&share) {
                continue;
            }
            let (low, high) = (sample(station, share), sample(next, share));
            for c in 0..4 {
                pixel[c] += low[c] + (high[c] - low[c]) * on;
            }
        }
    }
}

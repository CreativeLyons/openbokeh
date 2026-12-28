//! The way of the CPU through a frame that is blurred alike everywhere. Without an effect that changes over the frame,
//! every pixel looks through the same lens shape, so the sums along the rows of the picture are worked out once: a pixel
//! then only reads them where the shape begins, ends or changes, instead of walking the tree. Nothing is guessed or
//! blended between pixels.
use super::scatter::{Aperture, Lens};
use crate::{
    convolve_settings::{ConvolveSettings, GlobalFlags, NonUniformFlags},
    error::{Error, Result},
    parallel::{fill_bands, run_all, thread_count},
    renders::resize::MipmapBuffer,
    runners::{EvenSource, GATHER_OUTPUT_CHANNELS},
};
use ndarray::Array3;
use std::sync::Mutex;

/// Changes of the shape per pixel of radius up to which this way is taken. With more, as with a large and colourful
/// aperture picture, the tree is faster.
const MOST_CHANGES: f32 = 400.0;
/// Changes of the shape below this part of its largest weight wait until they add up to more.
const LEAST_CHANGE: f32 = 1.0e-5;
/// Weight of the alpha up to which a pixel saw nothing (`FAR_MIN_VALID` in the shader), for a disc of radius one.
const LEAST_SEEN: f64 = 1.0e-6;
/// Rows that one thread works out together, because they read the same rows of the picture.
const ROWS: usize = 8;
/// Columns that are worked out together, so that their sums stay in the fastest memory.
const COLUMNS: usize = 256;

/// Four channels in double precision: the difference of two sums over a whole row has to stay exact.
type Color = [f64; 4];

/// The lens shape: what a pixel reads of the picture around it.
struct Shape {
    /// Largest distance along an axis that the shape reaches.
    reach: usize,
    /// For every row from `-reach` to `reach`, the columns where the weights change, counted from `-reach`, and by how
    /// much they fall there.
    changes: Vec<Vec<(usize, Color)>>,
    /// Sums of the weights over all rows above and columns before a place, one more of each than the shape has.
    sums: Vec<Color>,
}

impl Shape {
    /// Returns the shape of `lens` for a CoC of `coc`, or `None` when it changes in too many places.
    fn new(lens: &ConvolveSettings, aperture: Option<&MipmapBuffer>, coc: f32) -> Option<Self> {
        let radius = lens
            .axial_radii(coc)
            .into_iter()
            .fold(0.0f32, |most, radius| most.max(radius.abs()));
        let reach = radius.ceil() as usize + 2;
        let side = 2 * reach + 1;
        let shape = Lens::whole(*lens, aperture.map(|mips| Aperture::new(mips, false)));
        let mut weights = vec![[0.0f32; 4]; side * side];
        let offset = |at: usize| at as f32 - reach as f32;
        fill_bands(&mut weights, side, |start, band| {
            for (index, weight) in (start..).zip(band) {
                *weight =
                    shape.weights([0.0; 2], [offset(index / side), offset(index % side)], coc);
            }
        });
        let least = LEAST_CHANGE
            * weights
                .iter()
                .flatten()
                .fold(0.0f32, |most, &weight| most.max(weight));
        let mut changes = Vec::with_capacity(side);
        let mut sums = vec![[0.0; 4]; (side + 1) * (side + 1)];
        let mut count = 0;
        for (row, weights) in weights.chunks_exact(side).enumerate() {
            let mut falls = Vec::new();
            let mut last = [0.0f32; 4];
            let mut along = [0.0; 4];
            for column in 0..=side {
                let next = weights.get(column).copied().unwrap_or_default();
                let is_end = is_empty(next) && !is_empty(last);
                if is_end || (0..4).any(|channel| (next[channel] - last[channel]).abs() > least) {
                    falls.push((
                        column,
                        std::array::from_fn(|channel| {
                            f64::from(last[channel]) - f64::from(next[channel])
                        }),
                    ));
                    last = next;
                }
                if column < side {
                    for channel in 0..4 {
                        along[channel] += f64::from(last[channel]);
                        sums[(row + 1) * (side + 1) + column + 1][channel] =
                            sums[row * (side + 1) + column + 1][channel] + along[channel];
                    }
                }
            }
            count += falls.len();
            changes.push(falls);
        }
        (count as f32 <= MOST_CHANGES * radius).then_some(Self {
            reach,
            changes,
            sums,
        })
    }

    /// Returns the weight of the part of the shape around `place`, a column and a row, that lies in a picture of `size`.
    fn seen(&self, place: [usize; 2], size: [usize; 2]) -> Color {
        let first = place.map(|at| self.reach.saturating_sub(at));
        let end: [usize; 2] =
            std::array::from_fn(|axis| self.reach + (size[axis] - place[axis]).min(self.reach + 1));
        let at = |column: usize, row: usize| self.sums[row * (2 * self.reach + 2) + column];
        let corners = [
            at(end[0], end[1]),
            at(first[0], end[1]),
            at(end[0], first[1]),
            at(first[0], first[1]),
        ];
        std::array::from_fn(|channel| {
            corners[0][channel] - corners[1][channel] - corners[2][channel] + corners[3][channel]
        })
    }
}

/// The sums along the rows of a picture, from its left edge up to each pixel, with `reach + 1` more on both sides.
struct RowSums {
    /// The sums, row by row.
    sums: Vec<Color>,
    /// Sums per row.
    width: usize,
}

impl RowSums {
    /// Adds up the rows of `width` pixels in `rgba`.
    fn new(rgba: &[f32], width: usize, reach: usize) -> Self {
        let height = rgba.len() / (width * 4);
        let long = width + 2 * reach + 2;
        let mut sums: Vec<Color> = bytemuck::zeroed_vec(height * long);
        fill_bands(&mut sums, long, |start, band| {
            for (row, sums) in (start / long..).zip(band.chunks_exact_mut(long)) {
                let pixels = rgba[row * width * 4..(row + 1) * width * 4]
                    .as_chunks::<4>()
                    .0;
                let mut sum = [0.0; 4];
                let (inside, after) = sums[reach..].split_at_mut(width);
                for (to, pixel) in inside.iter_mut().zip(pixels) {
                    *to = sum;
                    for (sum, value) in sum.iter_mut().zip(pixel) {
                        *sum += f64::from(*value);
                    }
                }
                after.fill(sum);
            }
        });
        Self { sums, width: long }
    }
}

/// Whether the lens lets nothing through at a place of `weights`.
fn is_empty(weights: [f32; 4]) -> bool {
    weights.iter().all(|weight| *weight == 0.0)
}

/// Adds the pixels of four `rows`, each times its part of `by`, to `sums`.
fn add_four(sums: &mut [Color], rows: [&[Color]; 4], by: [Color; 4]) {
    let [a, b, c, d] = rows.map(|row| &row[..sums.len()]);
    for (at, sum) in sums.iter_mut().enumerate() {
        for channel in 0..4 {
            sum[channel] += (a[at][channel] * by[0][channel] + b[at][channel] * by[1][channel])
                + (c[at][channel] * by[2][channel] + d[at][channel] * by[3][channel]);
        }
    }
}

/// Adds what one row of the picture gives the pixels of `sums`: the row's sums from the first of them on, `long`, at the
/// `changes` of the shape there.
fn add_changes(sums: &mut [Color], long: &[Color], changes: &[(usize, Color)]) {
    let (fours, rest) = changes.as_chunks::<4>();
    for four in fours {
        add_four(
            sums,
            four.map(|(at, _)| &long[at..]),
            four.map(|(_, by)| by),
        );
    }
    for &(at, by) in rest {
        for (sum, value) in sums.iter_mut().zip(&long[at..]) {
            for channel in 0..4 {
                sum[channel] += value[channel] * by[channel];
            }
        }
    }
}

/// Returns the colour of a pixel whose lens gathered `sum` through the weight `seen`, or nothing when the weight of its
/// alpha is not over `least`.
fn mean(sum: &Color, seen: Color, least: f64) -> [f32; 4] {
    if seen[3] <= least {
        return [0.0; 4];
    }
    std::array::from_fn(|channel| {
        if seen[channel] > 0.0 {
            (sum[channel] / seen[channel]) as f32
        } else {
            0.0
        }
    })
}

/// Whether the shape of `lens` is the same all over the frame.
fn is_same_everywhere(lens: &ConvolveSettings) -> bool {
    !GlobalFlags::from_bits_retain(lens.flags).contains(GlobalFlags::USE_NON_UNIFORM)
        || !NonUniformFlags::from_bits_retain(lens.non_uniform_flags).intersects(
            NonUniformFlags::CATSEYE_ENABLED
                | NonUniformFlags::ASTIGMATISM_ENABLED
                | NonUniformFlags::BARNDOORS_ENABLED
                | NonUniformFlags::COMA_ENABLED,
        )
}

/// Blurs the pixels `region` (left, top, right and bottom) of the picture `source` of `size`, width and height, with the
/// CoC `coc`, which is negative. The result has the channels of the gather and the size of the picture, and is zero
/// around the region. Returns `None` for a lens that the tree is better at.
///
/// # Errors
/// Returns an error when an abort is requested.
pub(super) fn convolve(
    source: EvenSource<'_>,
    size: [usize; 2],
    region: [usize; 4],
    coc: f32,
    lens: &ConvolveSettings,
    aperture: Option<&MipmapBuffer>,
) -> Result<Option<Array3<f32>>> {
    if !is_same_everywhere(lens) {
        return Ok(None);
    }
    let Some(shape) = Shape::new(lens, aperture, coc) else {
        return Ok(None);
    };
    let [width, height] = size;
    let [left, top, right, bottom] = region;
    let rows = RowSums::new(source.rgba, width, shape.reach);
    let least = LEAST_SEEN * f64::from(coc) * f64::from(coc);
    let line = width * GATHER_OUTPUT_CHANNELS;
    let mut output: Vec<f32> = bytemuck::zeroed_vec(height * line);
    // The fast cores take more bands than the slow ones.
    let bands = Mutex::new(
        output[top * line..bottom * line]
            .chunks_mut(ROWS * line)
            .enumerate(),
    );
    let work = || {
        let mut sums = vec![[0.0; 4]; ROWS * COLUMNS];
        loop {
            let Some((number, band)) = bands
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .next()
            else {
                return Ok(());
            };
            if crate::abort::get_aborted() {
                return Err(Error::AdaptiveCancelled);
            }
            let (first, count) = (top + number * ROWS, band.len() / line);
            for start in (left..right).step_by(COLUMNS) {
                let columns = COLUMNS.min(right - start);
                sums.fill([0.0; 4]);
                for row in
                    first.saturating_sub(shape.reach)..(first + count + shape.reach).min(height)
                {
                    let long = &rows.sums[row * rows.width + start..(row + 1) * rows.width];
                    for (place, sums) in
                        (first..first + count).zip(sums.as_chunks_mut::<COLUMNS>().0)
                    {
                        let changes = (row + shape.reach)
                            .checked_sub(place)
                            .and_then(|at| shape.changes.get(at));
                        add_changes(
                            &mut sums[..columns],
                            long,
                            changes.map_or(&[], Vec::as_slice),
                        );
                    }
                }
                for (row, sums) in sums.as_chunks::<COLUMNS>().0.iter().enumerate().take(count) {
                    for (column, sum) in (start..).zip(&sums[..columns]) {
                        let seen = shape.seen([column, first + row], size);
                        let color = mean(sum, seen, least);
                        let own = ((first + row) * width + column) * 4;
                        let own = std::array::from_fn(|channel| source.rgba[own + channel]);
                        let [r, g, b, a] = source.with_source_alpha(color, own);
                        let to = row * line + column * GATHER_OUTPUT_CHANNELS;
                        band[to..to + GATHER_OUTPUT_CHANNELS].copy_from_slice(&[r, g, b, a, a]);
                    }
                }
            }
        }
    };
    run_all((0..thread_count()).map(|_| &work).collect())
        .into_iter()
        .collect::<Result<()>>()?;
    Ok(Some(Array3::from_shape_vec(
        (height, width, GATHER_OUTPUT_CHANNELS),
        output,
    )?))
}

/// Tests of the sums along the rows against the sum over every pixel.
#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies that every pixel holds the weighted mean of what its lens sees, up to the corners of the picture, and
    /// that nothing is written around the region.
    #[test]
    fn test_convolve_sums_the_whole_shape() {
        let (size, coc) = ([37, 23], -9.3);
        let picture = Array3::from_shape_fn((size[1], size[0], 4), |(y, x, channel)| {
            let light = if (x, y) == (30, 4) { 5000.0 } else { 0.1 };
            if channel == 3 {
                (x as f32 / 20.0).min(1.0)
            } else {
                light * (channel + y) as f32
            }
        });
        let lens = ConvolveSettings {
            resolution: glam::UVec2::new(size[0] as u32, size[1] as u32),
            pixel_aspect: 2.0,
            pixel_aspect_normalizer: 0.5,
            flags: GlobalFlags::SIMPLE_DISC.bits(),
            ..Default::default()
        };
        let source = EvenSource::new(&picture, coc, 10.0).unwrap();
        let region = [3, 0, 37, 21];
        let blurred = convolve(source, size, region, coc, &lens, None)
            .unwrap()
            .unwrap();
        let shape = Lens::whole(lens, None);
        for ((y, x, channel), &value) in blurred
            .indexed_iter()
            .filter(|((_, _, channel), _)| *channel < 4)
        {
            if x < region[0] || y >= region[3] {
                assert_eq!(value, 0.0, "({x}, {y})");
                continue;
            }
            let (mut sum, mut seen) = (0.0, 0.0);
            for ((row, column, _), &light) in picture
                .indexed_iter()
                .filter(|((_, _, at), _)| *at == channel)
            {
                let weight =
                    shape.weights([y as f32, x as f32], [row as f32, column as f32], coc)[channel];
                (sum, seen) = (sum + f64::from(weight * light), seen + f64::from(weight));
            }
            let expected = (sum / seen) as f32;
            assert!(
                (value - expected).abs() <= 2.0e-4 * expected.abs().max(0.1),
                "({x}, {y}, {channel}): {value} != {expected}"
            );
        }
    }

    /// Verifies that a lens that looks different over the frame is left to the tree.
    #[test]
    fn test_convolve_leaves_changing_shapes_alone() {
        let picture = Array3::ones((8, 8, 4));
        let lens = ConvolveSettings {
            flags: (GlobalFlags::SIMPLE_DISC | GlobalFlags::USE_NON_UNIFORM).bits(),
            non_uniform_flags: NonUniformFlags::CATSEYE_ENABLED.bits(),
            ..Default::default()
        };
        let source = EvenSource::new(&picture, -4.0, 5.0).unwrap();
        assert!(
            convolve(source, [8, 8], [0, 0, 8, 8], -4.0, &lens, None)
                .unwrap()
                .is_none()
        );
    }
}

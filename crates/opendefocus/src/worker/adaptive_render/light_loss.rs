//! Light that cat's eye and barndoors keep out of the lens. The gather gives a cut disc the light of a whole one, so that
//! an even surface keeps its brightness, and a small light gets brighter with every bit that is cut off its disc. Here such
//! lights lose that much before the blur, so that a cut disc is as bright as a whole one.
//!
//! Only what makes a bokeh shape loses light: the part of a pixel that stands out from the mean of what its own disc covers.
//! In focus that is the pixel itself and on a wall it is the wall, so neither gets darker, and there is no vignette. The mean
//! and the cut both follow the blur, so the loss comes in smoothly while the focus moves.
use super::{
    inputs::{aperture_resolution, build_aperture},
    plan::FrameGeometry,
    scatter::{Aperture, Lens},
    validated_max_radius,
};
use crate::{
    convolve_settings::ConvolveSettings,
    datamodel::{Settings, render::RenderSpecs, settings_to_convolve_settings},
    error::{Error, Result},
    fill_bands,
    parallel::run_all,
    renders::resize::MipmapBuffer,
    runners::{WgpuRunner, adaptive::SurfaceBehind},
};
use glam::{IVec4, UVec2, Vec2};
use ndarray::{Array2, Array3};

/// Places at which the share is measured on each side of the lens centre, along each axis.
const STEPS: usize = 20;
/// How far the places go, as a part of the way from the lens centre to the edge of the frame.
const OVER_EDGE: f32 = 1.25;
/// Smallest part of a pixel that its front is taken to cover, to tell how bright it is.
const LEAST_COVERAGE: f32 = 0.05;
/// Places along an axis.
const PLACES: usize = 2 * STEPS + 1;
/// Radius in pixels of the disc that the share is measured with. The effects have their full amount there.
const RADIUS: f32 = 16.0;
/// CoC in pixels from which the effects have their full amount. Below it they grow with the CoC, as at a place closer to the
/// lens centre. Matches the 0.2 in the shader.
const FULL_EFFECT: f32 = 5.0;
/// How many times brighter than the mean around it a pixel may be before it counts as a light. Texture stays below that.
const STANDS_OUT: f32 = 1.5;
/// Longer side in pixels of the frame that disc lies in: so large that the effects hardly change across the disc.
const FRAME: f32 = 16384.0;

/// The part of the light that arrives at every place of a frame, relative to the lens centre.
struct OpenShare {
    /// Shares at the places, row by row.
    shares: Vec<f32>,
    /// Lens centre in frame pixels.
    center: Vec2,
    /// Pixels between two places.
    spacing: Vec2,
}

/// Returns whether anything in `settings` takes light away.
pub(super) fn applies(settings: &Settings) -> bool {
    let lens = &settings.non_uniform;
    lens.light_loss.iter().any(|&amount| amount > 0.0)
        && (lens.catseye.enable || lens.barndoors.enable)
}

impl OpenShare {
    /// Measures the lens of `convolve` with its `aperture`, for the frame that `convolve` describes.
    fn new(convolve: ConvolveSettings, aperture: impl Fn() -> Option<Aperture> + Sync) -> Self {
        let normalizer = convolve.screen_normalizer();
        // The places depend on the frame alone, so that a part of it gets the same shares as the whole.
        let spacing = (normalizer * OVER_EDGE).max(Vec2::ONE) / STEPS as f32;
        let scale = FRAME / convolve.resolution.max_element().max(1) as f32;
        // The same lens over a much larger frame, counted from its centre, with one size for all colours.
        let large = |cut: bool| {
            let mut lens = convolve;
            lens.resolution = (convolve.resolution.as_vec2() * scale).round().as_uvec2();
            lens.center = Vec2::ZERO;
            lens.full_region = IVec4::ZERO;
            Lens::shaped(lens, aperture(), cut)
        };
        let (whole, cut) = (large(false), large(true));
        let to_large = (convolve.resolution.as_vec2() * scale).round() * 0.5 / normalizer;
        let mut shares = vec![1.0; PLACES * PLACES];
        fill_bands_of(&mut shares, |index| {
            let step = |at: usize| at as f32 - STEPS as f32;
            let place = Vec2::new(step(index % PLACES), step(index / PLACES)) * spacing * to_large;
            let light = |lens: &Lens| {
                let reach = (RADIUS * lens.reach_scale([place.y, place.x])).ceil() as i32 + 1;
                let mut sum = 0.0;
                for y in -reach..=reach {
                    for x in -reach..=reach {
                        let source = [place.y + y as f32, place.x + x as f32];
                        let weight = lens.weights([place.y, place.x], source, -RADIUS);
                        sum += weight[0] + weight[1] + weight[2];
                    }
                }
                sum
            };
            let open = light(&whole);
            if open > 0.0 { light(&cut) / open } else { 1.0 }
        });
        // Cat's eye has a soft rim that takes a little everywhere. The exposure is that of the lens centre.
        let middle = shares[STEPS * PLACES + STEPS];
        if middle > 0.0 {
            shares
                .iter_mut()
                .for_each(|share| *share = (*share / middle).min(1.0));
        }
        Self {
            shares,
            center: convolve.center,
            spacing,
        }
    }

    /// Returns the part of the light that arrives from `position` in a disc of `coc`.
    fn at(&self, position: Vec2, coc: f32) -> f32 {
        let place = self.center + (position - self.center) * (coc.abs() / FULL_EFFECT).min(1.0);
        let ((left, right), (above, below)) = (self.along(place.x, 0), self.along(place.y, 1));
        let row = |first: usize| self.shares[first] + (self.shares[first + 1] - self.shares[first]) * right;
        let first = above * PLACES + left;
        (row(first) + (row(first + PLACES) - row(first)) * below).clamp(0.0, 1.0)
    }

    /// Returns the place before `position` along an axis, and how far on it lies towards the next. Past the last place the
    /// share goes on as it did before it, for one more `OVER_EDGE`.
    fn along(&self, position: f32, axis: usize) -> (usize, f32) {
        let at = (position - self.center[axis]) / self.spacing[axis] + STEPS as f32;
        let at = at.clamp(-(STEPS as f32), (PLACES - 1 + STEPS) as f32);
        let before = (at.max(0.0) as usize).min(PLACES - 2);
        (before, at - before as f32)
    }
}

/// Fills `values` with `work` of their indices on all threads.
fn fill_bands_of(values: &mut [f32], work: impl Fn(usize) -> f32 + Sync) {
    // The work per value is large, so each thread gets some although there are few.
    let threads = crate::parallel::thread_count().min(values.len()).max(1);
    let band = values.len().div_ceil(threads);
    let work = &work;
    std::thread::scope(|scope| {
        for (number, values) in values.chunks_mut(band).enumerate() {
            scope.spawn(move || {
                for (index, value) in values.iter_mut().enumerate() {
                    *value = work(number * band + index);
                }
            });
        }
    });
}

/// Returns half the side of a square as large as a disc of `coc`, and at least that of a pixel.
fn half_side(coc: f32) -> f32 {
    0.5 + 0.5 * std::f32::consts::PI.sqrt() * coc.abs()
}

/// Returns which part of a light stands out, where `mean` is the mean around it.
fn standing_out(light: f32, mean: f32) -> f32 {
    if light > STANDS_OUT * mean { 1.0 - STANDS_OUT * mean / light } else { 0.0 }
}

/// The light that every source loses.
pub(super) struct LightLoss {
    /// The part of the light that arrives.
    share: OpenShare,
    /// How much of the blocked light each channel loses.
    amounts: [f32; 4],
}

impl LightLoss {
    /// Measures the lens of `settings` with its `aperture`, or returns `None` when no light gets lost.
    pub(super) fn new(settings: &Settings, render_specs: &RenderSpecs, aperture: Option<&MipmapBuffer>) -> Option<Self> {
        applies(settings).then(|| {
            let resolution: UVec2 = aperture_resolution(aperture, settings);
            let convolve = settings_to_convolve_settings(settings, render_specs, resolution, 0);
            Self {
                share: OpenShare::new(convolve, || aperture.map(|aperture| Aperture::new(aperture, false))),
                amounts: settings.non_uniform.light_loss,
            }
        })
    }

    /// Returns the part of its light that each channel of a source on black keeps. It covers `width` by `height` pixels at
    /// the frame pixel `place` and has a disc of `coc`.
    pub(super) fn kept_on_black(&self, place: Vec2, coc: f32, [width, height]: [f32; 2]) -> [f32; 4] {
        let side = 2.0 * half_side(coc);
        let lost = (1.0 - self.share.at(place, coc)) * standing_out(1.0, (width / side).min(1.0) * (height / side).min(1.0));
        self.amounts.map(|amount| 1.0 - amount * lost)
    }
}

/// Sums of the light over the rectangles from the corner of an image to each of its pixels.
struct Sums {
    /// The sums, one more in each row and column than there are pixels.
    values: Vec<f64>,
    /// Pixels in a row and rows.
    size: [usize; 2],
}

/// Returns the brightest of the `channels` of `pixel` that lose light. What is no light counts as none.
fn brightest(pixel: &[f32], amounts: &[f32]) -> f32 {
    let light = pixel.iter().zip(amounts).filter(|(_, amount)| **amount > 0.0);
    light.fold(0.0, |most, (value, _)| if value.is_finite() { most.max(*value) } else { most })
}

impl Sums {
    /// Sums the `lights` of an image whose rows are `width` pixels long.
    fn new(lights: &[f32], width: usize) -> Self {
        let (height, line) = (lights.len() / width, width + 1);
        let mut values = vec![0.0_f64; line * (height + 1)];
        let rows = height.div_ceil(crate::parallel::thread_count()).max(1);
        // Every band adds up its own rows, and then what lies above it.
        run_all(
            values[line..]
                .chunks_mut(rows * line)
                .zip(lights.chunks(rows * width))
                .map(|(sums, lights)| {
                    move || {
                        for (y, lights) in lights.chunks_exact(width).enumerate() {
                            let (above, row) = sums.split_at_mut(y * line);
                            let above = y.checked_sub(1).map(|y| &above[y * line..]);
                            let mut sum = 0.0;
                            for (x, light) in lights.iter().enumerate() {
                                sum += f64::from(*light);
                                row[x + 1] = sum + above.map_or(0.0, |above| above[x + 1]);
                            }
                        }
                    }
                })
                .collect(),
        );
        let mut above = vec![0.0; line];
        let mut tasks = Vec::new();
        for band in values[line..].chunks_mut(rows * line) {
            let before = above.clone();
            let last = band.len() - line;
            above.iter_mut().zip(&band[last..]).for_each(|(above, sum)| *above += sum);
            tasks.push(move || {
                for row in band.chunks_exact_mut(line) {
                    row.iter_mut().zip(&before).for_each(|(sum, before)| *sum += before);
                }
            });
        }
        run_all(tasks);
        Self { values, size: [width, height] }
    }

    /// Returns the mean over the part of the image that a square around the pixel in column `x` and row `y` covers.
    fn mean(&self, x: usize, y: usize, half: f32) -> f32 {
        let ends = |at: usize, size: usize| {
            let (middle, half, size) = (at as f64 + 0.5, f64::from(half), size as f64);
            [(middle - half).max(0.0), (middle + half).min(size)]
        };
        let ([left, right], [top, bottom]) = (ends(x, self.size[0]), ends(y, self.size[1]));
        let line = self.size[0] + 1;
        let split = |at: f64, size: usize| {
            let before = (at as usize).min(size - 1);
            (before, at - before as f64)
        };
        let ((left_at, left_on), (right_at, right_on)) = (split(left, self.size[0]), split(right, self.size[0]));
        // Between the rows and the columns the sums run straight, as each pixel is even.
        let across = |row: usize| {
            let row = &self.values[row * line..][..line];
            let at = |before: usize, on: f64| row[before] + (row[before + 1] - row[before]) * on;
            at(right_at, right_on) - at(left_at, left_on)
        };
        let down = |at: f64| {
            let (before, on) = split(at, self.size[1]);
            let first = across(before);
            first + (across(before + 1) - first) * on
        };
        ((down(bottom) - down(top)) / ((bottom - top) * (right - left))) as f32
    }
}

/// Takes from the lights in `rgba` and in the surfaces `behind` what the lens effects of `settings` keep out.
///
/// # Errors
/// Returns an error when the aperture cannot be built.
pub(super) fn dim_lights(
    runner: &WgpuRunner,
    settings: &Settings,
    frame: &FrameGeometry,
    render_specs: &RenderSpecs,
    rgba: &mut Array3<f32>,
    coc: &Array2<f32>,
    behind: Option<&mut Vec<SurfaceBehind>>,
    filter: &Option<Array3<f32>>,
) -> Result<()> {
    if !applies(settings) {
        return Ok(());
    }
    let aperture = build_aperture(runner, filter.clone(), settings)?;
    let Some(loss) = LightLoss::new(settings, render_specs, aperture.as_deref()) else {
        return Ok(());
    };
    let most = validated_max_radius(settings)?;
    let width = frame.width;
    // A channel that the caller's image does not have says nothing about its light.
    let amounts = &loss.amounts[..frame.channels];
    let pixels = rgba.as_slice_mut().ok_or(Error::NonContiguousArray)?;
    let mut lights = vec![0.0; pixels.len() / 4];
    fill_bands(&mut lights, 1, |start, band| {
        for (light, pixel) in band.iter_mut().zip(pixels[start * 4..].chunks_exact(4)) {
            *light = brightest(pixel, amounts);
        }
    });
    let sums = Sums::new(&lights, width);
    let corner = Vec2::new(frame.full.x as f32, frame.full.y as f32);
    let lost = |sums: &Sums, pixel: usize, light: f32, coc: f32| {
        let coc = coc.abs().min(most);
        let (x, y) = (pixel % width, pixel / width);
        if coc == 0.0 || light <= 0.0 {
            return 0.0;
        }
        let part = standing_out(light, sums.mean(x, y, half_side(coc)));
        if part > 0.0 { part * (1.0 - loss.share.at(corner + Vec2::new(x as f32, y as f32), coc)) } else { 0.0 }
    };
    // A pixel holds its front and what shows of its back, and each loses by its own blur.
    let mut mixed = Vec::new();
    if let Some(behind) = behind {
        mixed.reserve(behind.len());
        // A back stands out from what lies around it back there. Beside the front that hides it, the glow of a lamp behind a
        // dark post counted as a light, from the step of a focus pull on in which the back became known.
        for surface in behind.iter() {
            lights[surface.pixel as usize] = brightest(&surface.color, amounts);
        }
        let backs = Sums::new(&lights, width);
        for surface in behind.iter_mut() {
            let pixel = surface.pixel as usize;
            let (own, open) = (&pixels[pixel * 4..][..4], 1.0 - surface.front_coverage);
            let front: [f32; 4] = std::array::from_fn(|c| own[c] - surface.color[c] * open);
            let front_light = brightest(&front, amounts) / surface.front_coverage.max(LEAST_COVERAGE);
            let front_lost = lost(&sums, pixel, front_light, coc[[pixel / width, pixel % width]]);
            let back_lost = lost(&backs, pixel, brightest(&surface.color, amounts), surface.coc);
            mixed.push((pixel, std::array::from_fn::<f32, 4, _>(|c| {
                own[c] - loss.amounts[c] * (front[c] * front_lost + surface.color[c] * open * back_lost)
            })));
            for (value, amount) in surface.color.iter_mut().zip(loss.amounts) {
                *value *= 1.0 - amount * back_lost;
            }
        }
    }
    let coc = coc.as_slice().ok_or(Error::NonContiguousArray)?;
    fill_bands(pixels, 4, |start, band| {
        for (pixel, value) in (start / 4..).zip(band.chunks_exact_mut(4)) {
            let part = lost(&sums, pixel, brightest(value, amounts), coc[pixel]);
            if part > 0.0 {
                value.iter_mut().zip(loss.amounts).for_each(|(value, amount)| *value *= 1.0 - amount * part);
            }
        }
    });
    for (pixel, value) in mixed {
        pixels[pixel * 4..][..4].copy_from_slice(&value);
    }
    Ok(())
}

#[cfg(test)]
/// Tests of the mean around a pixel.
mod tests {
    use super::*;

    #[test]
    /// The mean over a square is that of its pixels, each by the part of it that the square covers, up to the edges of the
    /// image. What is no light, and channels that lose none, count as nothing.
    fn the_mean_is_that_of_the_covered_pixels() {
        let (width, height) = (37, 90);
        let mut pixels: Vec<f32> = (0..width * height * 4).map(|at| ((at * 7919) % 101) as f32 * 0.01).collect();
        (pixels[400], pixels[804], pixels[1208]) = (f32::NAN, f32::INFINITY, -5.0);
        let amounts = [1.0, 0.5, 1.0, 0.0];
        let lights: Vec<f32> = pixels.chunks_exact(4).map(|pixel| brightest(pixel, &amounts)).collect();
        let sums = Sums::new(&lights, width);
        for (x, y, half) in [(0, 0, 0.5), (18, 40, 0.5), (18, 40, 3.7), (2, 88, 9.25), (36, 3, 200.0)] {
            let covered = |at: usize, middle: usize| {
                let away = (at as f32 - middle as f32).abs();
                (half + 0.5 - away).clamp(0.0, 1.0_f32.min(2.0 * half))
            };
            let (mut light, mut area) = (0.0, 0.0);
            for (at, pixel) in pixels.chunks_exact(4).enumerate() {
                let part = covered(at % width, x) * covered(at / width, y);
                light += part * brightest(pixel, &amounts);
                area += part;
            }
            let mean = sums.mean(x, y, half);
            assert!((mean - light / area).abs() < 1e-4, "{x} {y} {half}: {mean} instead of {}", light / area);
        }
    }
}

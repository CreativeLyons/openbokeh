//! Brute-force CPU reference of the far gather with the far occlusion model, pixel by pixel in f64, for far-only
//! scenes with a plain disc aperture.
use ndarray::Array3;

use super::references::{disc_coverage, disc_weight};

/// The gather's inclusion radius (`GATHER_MIN_COC`), at which the first bin of the fill lies.
const GATHER_MIN_COC: f64 = 0.5;
/// Bins of the lens fill (`FAR_FILL_BINS`, `FAR_FILL_BINS_PER_OCTAVE`).
const BINS: usize = 20;
/// Bins per doubling of the `CoC`.
const BINS_PER_OCTAVE: f64 = 1.5;
/// Fill up to which a surface hides nothing of itself, fill from which nothing behind it is seen, and how fast what
/// is left closes before that (`FAR_FILL_MOST`, `FAR_FILL_FULL`, `FAR_FILL_CLOSING`).
const FILL: (f64, f64, f64) = (1.03, 0.95, 2.0);
/// Most that a source counts more where the lens stays open, and what the deeper sources weigh where they start to take
/// the open part and where they take all of it (`FAR_DEEPER_MOST`, `FAR_DEEPER_LEAST`, `FAR_DEEPER_SURE`).
const DEEPER: (f64, f64, f64) = (4.0, 1e-3, 0.1);
/// Bins around the mean over which a source starts to count more (`FAR_DEEPER_SOFT`).
const DEEPER_SOFT: f64 = 0.5;
/// Smallest part of a disc inside the frame that the fill is divided by (`FAR_FILL_MIN_SHARE`).
const MIN_SHARE: f64 = 0.1;
/// Visible fractions of the far validity between which the remainder hands over from the surface's own colour
/// (`FAR_HIDDEN_RESIDUE`, `FAR_HIDDEN_TRUSTED`).
const HIDDEN_TRUST: (f64, f64) = (0.01, 0.05);
/// Far `CoC` from which a destination shows its far gather instead of its own source (`FAR_CENTER_BLURRED_COC`).
const CENTER_BLURRED_COC: f64 = 1.0;

/// Smooth Hermite step of `x` between `low` and `high`, as WGSL's `smoothstep`.
fn smoothstep(low: f64, high: f64, x: f64) -> f64 {
    let t = ((x - low) / (high - low)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Place of `coc` among the bins of the fill.
fn bin_of(coc: f64) -> f64 {
    ((coc.max(GATHER_MIN_COC) / GATHER_MIN_COC).log2() * BINS_PER_OCTAVE).min((BINS - 1) as f64)
}

/// Part of a disc beyond a line at `distance` radii from its centre.
fn segment(distance: f64) -> f64 {
    let height = distance.clamp(0.0, 1.0);
    (height.acos() - height * (1.0 - height * height).sqrt()) / std::f64::consts::PI
}

/// Visible part of the sources of every bin at `(x, y)`: the far pixels fill the lens from the least to the most
/// blurred, each with its share of its own disc, until it is full. What stays open is hidden behind the nearer ones, so
/// it goes to the deeper sources, in proportion to the bins that they lie behind the mean: their part is over one. That
/// starts softly, half a bin before the mean.
fn visible_bins(
    (w, h): (usize, usize),
    radius: &impl Fn(usize, usize) -> f32,
    (x, y): (usize, usize),
) -> [f64; BINS] {
    let mut fill = [0.0f64; BINS];
    for sy in 0..h {
        for sx in 0..w {
            let coc = f64::from(radius(sx, sy)).max(GATHER_MIN_COC);
            let distance = (sx as f64 - x as f64).hypot(sy as f64 - y as f64);
            let part = (coc - distance + 0.5).clamp(0.0, 1.0) / (std::f64::consts::PI * coc * coc);
            let bin = bin_of(coc);
            let lower = (bin as usize).min(BINS - 2);
            fill[lower] += part * (1.0 - (bin - lower as f64));
            fill[lower + 1] += part * (bin - lower as f64);
        }
    }
    let mut visible = [1.0; BINS];
    let mut full = 0.0;
    let mut closed = false;
    let mut filled_bins = [0.0f64; BINS];
    for (bin, filled) in fill.into_iter().enumerate() {
        if closed {
            visible[bin] = 0.0;
            continue;
        }
        if filled <= 0.0 {
            continue;
        }
        let disc = GATHER_MIN_COC * (bin as f64 / BINS_PER_OCTAVE).exp2();
        let beyond = |before: f64, size: usize| {
            1.0 - segment((before + 0.5) / disc) - segment((size as f64 - before - 0.5) / disc)
        };
        let filled = filled / (beyond(x as f64, w) * beyond(y as f64, h)).max(MIN_SHARE);
        let open = (FILL.0 - full).min((FILL.1 - full) * FILL.2).max(0.0);
        if filled > open {
            visible[bin] = open / filled;
            closed = true;
        }
        full += filled;
        filled_bins[bin] = filled;
    }
    if !closed && full > 0.0 && full < FILL.1 {
        let moment = |of: &dyn Fn(f64) -> f64| -> f64 {
            (0..BINS).map(|bin| filled_bins[bin] * of(bin as f64)).sum()
        };
        let middle = moment(&|bin| bin) / full;
        let after = |bin: f64| {
            let beyond = bin - middle;
            let rise = (beyond + DEEPER_SOFT).clamp(0.0, 2.0 * DEEPER_SOFT);
            beyond.max(rise * rise / (4.0 * DEEPER_SOFT))
        };
        let behind = moment(&after);
        if behind > DEEPER.1 {
            let sure = ((behind - DEEPER.1) / (DEEPER.2 - DEEPER.1)).min(1.0);
            let open = (FILL.1 - full) * sure * sure * (3.0 - 2.0 * sure);
            for (bin, visible) in visible.iter_mut().enumerate() {
                let more = after(bin as f64) * open / behind;
                *visible = 1.0 + more.min(DEEPER.0);
            }
        }
    }
    visible
}

/// Hidden fraction of a far source of `CoC` `coc`, linear between the bins around it.
fn hidden_fraction(visible: &[f64; BINS], coc: f64) -> f64 {
    let bin = bin_of(coc);
    let lower = (bin as usize).min(BINS - 2);
    let above = bin - lower as f64;
    1.0 - (visible[lower] * (1.0 - above) + visible[lower + 1] * above)
}

/// Far layer only, every pixel valid, plain disc: the normalised far gather with every source weighted by the part
/// the far occlusion leaves visible, handing over to the destination's own colour when almost all of it is hidden.
/// Destinations whose own far `CoC` is below the gather's blur keep their colour.
pub(super) fn far_occluded_reference(
    (w, h): (usize, usize),
    color: impl Fn(usize, usize) -> [f32; 4],
    radius: impl Fn(usize, usize) -> f32,
) -> Array3<f32> {
    let mut out = Array3::zeros((h, w, 4));
    for y in 0..h {
        for x in 0..w {
            let own = f64::from(radius(x, y));
            let visible_bins = visible_bins((w, h), &radius, (x, y));
            let (mut premul, mut valid, mut hidden) = ([0.0f64; 4], 0.0f64, 0.0f64);
            for sy in 0..h {
                for sx in 0..w {
                    let coc = radius(sx, sy);
                    let offset = (sx as f64 - x as f64, sy as f64 - y as f64);
                    if f64::from(coc) <= GATHER_MIN_COC {
                        continue;
                    }
                    let weight = f64::from(disc_weight(coc, offset.0 as f32, offset.1 as f32));
                    let hidden_weight = weight * hidden_fraction(&visible_bins, f64::from(coc));
                    for (channel, sum) in premul.iter_mut().enumerate() {
                        *sum += (weight - hidden_weight) * f64::from(color(sx, sy)[channel]);
                    }
                    valid += weight - hidden_weight;
                    hidden += hidden_weight;
                }
            }
            let surface = color(x, y);
            let visible = valid / (valid + hidden).max(1e-6);
            let trust = if hidden > 0.0 {
                smoothstep(HIDDEN_TRUST.0, HIDDEN_TRUST.1, visible)
            } else {
                1.0
            };
            let blur = smoothstep(GATHER_MIN_COC, CENTER_BLURRED_COC, own);
            for channel in 0..4 {
                let remainder = premul[channel] / valid.max(1e-6);
                let gathered =
                    f64::from(surface[channel]) + trust * (remainder - f64::from(surface[channel]));
                let value = f64::from(surface[channel]) * (1.0 - blur) + gathered * blur;
                out[[y, x, channel]] = value as f32;
            }
        }
    }
    out
}

#[test]
/// The occlusion-free limit of the reference is the plain normalised disc gather.
fn far_occluded_reference_without_occluders_is_the_plain_gather() {
    let color = |x: usize, y: usize| [x as f32 * 0.1, y as f32 * 0.2, 0.5, 1.0];
    let reference = far_occluded_reference((7, 5), color, |_, _| 3.0);
    let plain = super::references::far_reference((7, 5), color, |_, _| 3.0);
    for (a, b) in reference.iter().zip(plain.iter()) {
        assert!((a - b).abs() < 1e-6, "{a} != {b}");
    }
    assert!(disc_coverage(3.0, 0.0, 0.0) > 0.0);
}

#[test]
/// A surface with a `CoC` of 2 px hides the background of 8 px away from its edge, and none of it far beyond.
fn far_occluded_reference_hides_the_background_behind_a_surface() {
    let (surface, behind) = ([0.2, 0.3, 0.4, 1.0], [6.0, 2.0, 1.0, 1.0]);
    let color = |x: usize, _: usize| if x < 20 { surface } else { behind };
    let radius = |x: usize, _: usize| if x < 20 { 2.0 } else { 8.0 };
    let reference = far_occluded_reference((40, 24), color, radius);
    for (x, expected) in [(14, surface), (17, surface), (30, behind)] {
        for (channel, expected) in expected.into_iter().enumerate() {
            let value = reference[[12, x, channel]];
            assert!((value - expected).abs() < 1e-5, "{x}: {value}");
        }
    }
}

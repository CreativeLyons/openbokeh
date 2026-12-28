//! Hardware tests of the error bound for aggregating tree nodes through an image aperture.
use ndarray::Array3;

use super::scenes::{effect_settings, lens_for, uniform_layers};
use super::{feature, grouped_and_exact, high, keep_rows};
use crate::convolve_settings::{ConvolveSettings, GlobalFlags, NonUniformFlags};
use crate::datamodel::Settings;
use crate::renders::resize::{MipmapBuffer, create_mipmaps};
use crate::runners::adaptive::AdaptiveLayerPixel;

/// Frame size (width, height), not a multiple of the tiles the traversal shares.
pub(super) const SIZE: (usize, usize) = (203, 171);
/// Index outside `effect_settings`: no lens effect.
pub(super) const NO_EFFECT: usize = usize::MAX;
/// Error an Accurate pixel may have, relative to its value. Nodes across the disc edge take one CoC and colour, as
/// the blocks of the plain disc do, which moves the pixels on the rim of the disc by up to half their CoC range.
const MAX_RELATIVE_ERROR: f32 = 5e-3;
/// Values below this are compared as if they were this large.
const REFERENCE_FLOOR: f32 = 0.01;
/// Strength of the highlights in the test frame.
const HIGHLIGHT: f32 = 400.0;

/// Frame colour: a smooth slope, grain in one half, and sparse highlights.
pub(super) fn color(x: usize, y: usize) -> [f32; 4] {
    let grain = if x < SIZE.0 / 2 {
        ((x * 7919 + y * 104_729) % 97) as f32 / 970.0
    } else {
        0.0
    };
    let base = 0.2 + 0.003 * x as f32 + grain;
    let light = if x % 61 == 7 && y % 53 == 11 {
        HIGHLIGHT
    } else {
        0.0
    };
    [base + light, 0.5 * base + 0.5 * light, 0.1 + light, 1.0]
}

/// Longest side of an aperture that every disc of these tests magnifies.
const MAGNIFIED_SIDE: usize = 48;

/// Mip chain of a hexagon of `width` by `height` texels with a hard edge, a bright rim and a hole. A magnified one gets a
/// faint slope: the walk that reads every pixel would take whole blocks of its even areas at once, and sort them by one
/// blur, which came to 0.6 % of a pixel on a sloped surface.
pub(super) fn hexagon((width, height): (usize, usize)) -> MipmapBuffer {
    let image = Array3::from_shape_fn((height, width, 4), |(y, x, _)| {
        let [u, v] = [(x, width), (y, height)]
            .map(|(at, side)| ((at as f32 + 0.5) / (side as f32 / 2.0) - 1.0).abs());
        let reach = (0.866 * u + 0.5 * v).max(v) / 0.866;
        let slope = if width.max(height) <= MAGNIFIED_SIDE {
            0.02 * (x as f32 / width as f32 + y as f32 / height as f32)
        } else {
            0.0
        };
        if reach >= 1.0 || u.hypot(v) < 0.2 {
            0.0
        } else if reach > 0.9 {
            1.0 - slope
        } else {
            0.5 + slope
        }
    });
    MipmapBuffer::from_vec(create_mipmaps(&image).unwrap()).unwrap()
}

/// Largest relative error between grouped and exact gathers of layers made by `pixel` with CoC up to `max_radius`,
/// with axial aberration of `axial_amount` unless it is `None`.
async fn largest_error(
    aperture_side: usize,
    max_radius: f32,
    inverse_foreground: bool,
    axial_amount: Option<f32>,
    pixel: impl Fn(usize, usize) -> AdaptiveLayerPixel,
) -> f32 {
    let settings = aperture_settings(inverse_foreground, axial_amount);
    largest_lens_error(aperture_side, max_radius, &settings, pixel).await
}

/// Settings without lens effects other than axial aberration of `axial_amount`.
fn aperture_settings(inverse_foreground: bool, axial_amount: Option<f32>) -> Settings {
    let center = (SIZE.0 as f32 * 0.5, SIZE.1 as f32 * 0.5);
    let mut settings = effect_settings(NO_EFFECT, SIZE, center);
    settings.non_uniform.inverse_foreground = inverse_foreground;
    if let Some(amount) = axial_amount {
        settings.non_uniform.axial_aberration.enable = true;
        settings.non_uniform.axial_aberration.amount = amount;
    }
    settings
}

/// Whether `settings` have no lens effect.
fn settings_are_plain(settings: &Settings) -> bool {
    let effects = &settings.non_uniform;
    !(effects.spherical_aberration.enable
        || effects.astigmatism.enable
        || effects.catseye.enable
        || effects.axial_aberration.enable)
}

/// Makes the gather read every pixel, as it does with barndoors, by adding some that are open everywhere: they are so
/// far apart that their cut lies beyond every disc.
pub(super) fn read_every_pixel(lens: &mut ConvolveSettings) {
    if lens.flags & GlobalFlags::USE_NON_UNIFORM.bits() == 0 {
        lens.non_uniform_flags = 0;
    }
    lens.flags |= GlobalFlags::USE_NON_UNIFORM.bits();
    lens.non_uniform_flags |= NonUniformFlags::BARNDOORS_ENABLED.bits();
    lens.barndoors_amount = -100.0;
    lens.barndoors_gamma = 1.0;
    lens.barndoors_top = 50.0;
    lens.barndoors_bottom = 50.0;
    lens.barndoors_left = 50.0;
    lens.barndoors_right = 50.0;
}

/// Largest relative error between gathers with `settings` in the depth modes that group pixels and those that read every
/// pixel.
async fn largest_lens_error(
    aperture_side: usize,
    max_radius: f32,
    settings: &Settings,
    pixel: impl Fn(usize, usize) -> AdaptiveLayerPixel,
) -> f32 {
    let shape = (aperture_side, aperture_side);
    largest_mode_error(shape, max_radius, settings, false, pixel).await
}

/// [`largest_lens_error`] through an aperture of `shape` texels, width by height, and when `two_d` in 2D mode, where single
/// pixels read the aperture at its full size.
async fn largest_mode_error(
    shape: (usize, usize),
    max_radius: f32,
    settings: &Settings,
    two_d: bool,
    pixel: impl Fn(usize, usize) -> AdaptiveLayerPixel,
) -> f32 {
    largest_aperture_error(&hexagon(shape), shape, max_radius, settings, two_d, pixel).await
}

/// [`largest_mode_error`] through `aperture`, which has `shape` texels.
async fn largest_aperture_error(
    aperture: &MipmapBuffer,
    shape: (usize, usize),
    max_radius: f32,
    settings: &Settings,
    two_d: bool,
    pixel: impl Fn(usize, usize) -> AdaptiveLayerPixel,
) -> f32 {
    let (width, height) = SIZE;
    let source = Array3::from_shape_fn((height, width, 4), |(y, x, c)| color(x, y)[c]);
    let prepared = uniform_layers(SIZE, pixel);
    let features =
        vec![feature(-max_radius, max_radius, 3.0); width.div_ceil(16) * height.div_ceil(16)];
    let mut lens = lens_for(settings, SIZE, None);
    lens.filter_resolution = glam::UVec2::new(shape.0 as u32, shape.1 as u32);
    lens.filter_aspect_ratio = shape.0 as f32 / shape.1 as f32;
    lens.filter_aspect_ratio_normalizer = 1.0 / lens.filter_aspect_ratio;
    lens.flags &= !GlobalFlags::SIMPLE_DISC.bits();
    let mut flags = GlobalFlags::from_bits_retain(lens.flags);
    flags.set(GlobalFlags::IS_2D, two_d);
    lens.flags = flags.bits();
    let case = format!(
        "{shape:?} 2D {two_d} radius {max_radius} {:?}",
        settings.non_uniform
    );
    let [grouped, exact] = grouped_and_exact(&case, async |runner, exact, rows| {
        let mut lens = lens;
        if exact {
            read_every_pixel(&mut lens);
        }
        keep_rows(&mut lens, width, rows);
        runner
            .gather_adaptive_frame_with_aperture(
                &source,
                &prepared,
                &features,
                max_radius,
                high(),
                &lens,
                aperture,
            )
            .await
            .unwrap()
    })
    .await;
    largest_difference(&grouped, &exact)
}

/// Largest difference of a pixel of `actual` from `exact`, relative to the value of the pixel.
pub(super) fn largest_difference(actual: &Array3<f32>, exact: &Array3<f32>) -> f32 {
    actual
        .rows()
        .into_iter()
        .zip(exact.rows())
        .map(|(actual, exact)| {
            let scale = exact
                .iter()
                .fold(REFERENCE_FLOOR, |largest, value| largest.max(value.abs()));
            (&actual - &exact)
                .iter()
                .fold(0.0f32, |largest, value| largest.max(value.abs()))
                / scale
        })
        .fold(0.0, f32::max)
}

/// Far layer pixel of the test frame with `coc`.
pub(super) fn far(x: usize, y: usize, coc: f32) -> AdaptiveLayerPixel {
    super::scenes::far_pixel(color(x, y), coc)
}

/// Near layer pixel of the test frame with `coc`, in front of a far layer.
pub(super) fn near(x: usize, y: usize, coc: f32) -> AdaptiveLayerPixel {
    AdaptiveLayerPixel {
        near_rgba: color(x, y),
        near_coc: coc,
        near_valid: 1.0,
        ..far(x, y, -24.0)
    }
}

/// Largest relative errors with `settings` of a far layer and of a near layer with a silhouette and a varying radius.
async fn far_and_near_errors(settings: &Settings) -> [f32; 2] {
    let far_error = largest_lens_error(100, 37.0, settings, |x, y| far(x, y, -37.0)).await;
    let near_error = largest_lens_error(100, 48.0, settings, |x, y| {
        if x + y < 220 {
            near(x, y, 30.0 + 0.08 * x as f32)
        } else {
            far(x, y, -24.0)
        }
    })
    .await;
    [far_error, near_error]
}

/// Far layers of one radius, with the aperture minified, at its own scale and magnified, and of a varying radius.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_grouped_far_apertures_stay_within_the_error_bound() {
    for aperture_side in [48, 100, 256] {
        for radius in [24.0, 37.0, 64.0] {
            let error = largest_error(aperture_side, radius, false, None, |x, y| {
                far(x, y, -radius)
            })
            .await;
            assert!(
                error <= MAX_RELATIVE_ERROR,
                "{aperture_side} {radius}: {error}"
            );
        }
    }
    let error = largest_error(100, 64.0, false, None, |x, y| {
        far(x, y, -24.0 - 0.19 * x as f32)
    })
    .await;
    assert!(error <= MAX_RELATIVE_ERROR, "slope: {error}");
}

/// Near layers with a silhouette and a varying radius, also with the aperture turned around.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_grouped_near_apertures_stay_within_the_error_bound() {
    for aperture_side in [48, 100, 256] {
        for inverse_foreground in [false, true] {
            let error = largest_error(aperture_side, 48.0, inverse_foreground, None, |x, y| {
                if x + y < 220 {
                    near(x, y, 30.0 + 0.08 * x as f32)
                } else {
                    far(x, y, -24.0)
                }
            })
            .await;
            assert!(
                error <= MAX_RELATIVE_ERROR,
                "{aperture_side} inverse {inverse_foreground}: {error}"
            );
        }
    }
}

/// Axial aberration with both signs: each channel weighs the groups of its own scale of the aperture, far and near.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_grouped_axial_apertures_stay_within_the_error_bound() {
    for amount in [1.0, -1.0] {
        let error = largest_error(100, 37.0, false, Some(amount), |x, y| far(x, y, -37.0)).await;
        assert!(error <= MAX_RELATIVE_ERROR, "far {amount}: {error}");
        let error = largest_error(100, 48.0, true, Some(amount), |x, y| {
            if x + y < 220 {
                near(x, y, 30.0 + 0.08 * x as f32)
            } else {
                far(x, y, -24.0)
            }
        })
        .await;
        assert!(error <= MAX_RELATIVE_ERROR, "near {amount}: {error}");
    }
}

/// Cat's eye, far and near, soft and hard, alone and with axial aberration: the groups inside its edge keep their mean
/// weight, and those across it weigh every pixel, with a CoC of their own when the edge is hard.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_grouped_catseye_apertures_stay_within_the_error_bound() {
    for (softness, inverse_foreground, axial_amount) in [
        (0.2, false, None),
        (0.1, true, None),
        (0.0, true, None),
        (0.5, true, Some(1.0)),
        (0.2, false, Some(-1.0)),
    ] {
        let mut settings = aperture_settings(inverse_foreground, axial_amount);
        settings.non_uniform.catseye.enable = true;
        settings.non_uniform.catseye.amount = 0.8;
        settings.non_uniform.catseye.softness = softness;
        let [far_error, near_error] = far_and_near_errors(&settings).await;
        assert!(
            far_error <= MAX_RELATIVE_ERROR && near_error <= MAX_RELATIVE_ERROR,
            "softness {softness} axial {axial_amount:?}: far {far_error} near {near_error}"
        );
    }
}

/// Spherical aberration and astigmatism of both signs, alone, together and with the other effects: the groups whose
/// weights the lens hardly changes keep their mean weight, bent and moved as a whole.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_grouped_bent_apertures_stay_within_the_error_bound() {
    for (spherical, astigmatism, catseye, axial_amount) in [
        (0.5, 0.0, 0.0, None),
        (-1.0, 0.0, 0.0, None),
        (0.0, 0.5, 0.0, None),
        (0.0, -0.7, 0.0, None),
        (0.5, 0.5, 0.0, None),
        (0.4, 0.3, 0.5, None),
        (0.4, 0.3, 0.5, Some(0.4)),
    ] {
        let mut settings = aperture_settings(true, axial_amount);
        let effects = &mut settings.non_uniform;
        effects.spherical_aberration.enable = spherical != 0.0;
        effects.spherical_aberration.amount = spherical;
        effects.astigmatism.enable = astigmatism != 0.0;
        effects.astigmatism.amount = astigmatism;
        effects.catseye.enable = catseye != 0.0;
        effects.catseye.amount = catseye;
        let [far_error, near_error] = far_and_near_errors(&settings).await;
        assert!(
            far_error <= MAX_RELATIVE_ERROR && near_error <= MAX_RELATIVE_ERROR,
            "spherical {spherical} astigmatism {astigmatism} catseye {catseye} axial {axial_amount:?}: \
             far {far_error} near {near_error}"
        );
    }
}

/// The shapes of coma, from the egg to the folded comet and the wing, alone and with the other effects, in depth and in 2D
/// mode: the groups keep the mean weight of the two shapes that they lie between.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_grouped_shapes_of_coma_stay_within_the_error_bound() {
    let mut beyond = Vec::new();
    for (amount, wing, astigmatism, catseye, axial_amount) in [
        (0.15, 0.0, 0.0, 0.0, None),
        (1.0, 0.0, 0.0, 0.0, None),
        (-0.4, 0.0, 0.0, 0.0, None),
        (1.0, 1.0, 0.0, 0.0, None),
        (0.4, 0.0, 0.5, 0.5, None),
        (0.4, 0.0, 0.0, 0.0, Some(0.4)),
    ] {
        let mut settings = aperture_settings(true, axial_amount);
        let effects = &mut settings.non_uniform;
        effects.coma.enable = true;
        effects.coma.amount = amount;
        effects.coma.wing = wing;
        effects.astigmatism.enable = astigmatism != 0.0;
        effects.astigmatism.amount = astigmatism;
        effects.catseye.enable = catseye != 0.0;
        effects.catseye.amount = catseye;
        let shapes = crate::renders::coma::build(&settings).unwrap();
        let side = (128, 128);
        let slope = |x, y| near(x, y, 18.0 + 0.04 * x as f32);
        let errors = [
            largest_aperture_error(&shapes, side, 24.0, &settings, false, |x, y| {
                far(x, y, -24.0)
            })
            .await,
            largest_aperture_error(&shapes, side, 27.0, &settings, false, slope).await,
            largest_aperture_error(&shapes, side, 24.0, &settings, true, |x, y| {
                far(x, y, -24.0)
            })
            .await,
            // Large enough for the groups across a rim.
            largest_aperture_error(&shapes, side, 48.0, &settings, false, |x, y| {
                far(x, y, -48.0)
            })
            .await,
        ];
        println!("coma {amount} wing {wing} astigmatism {astigmatism} catseye {catseye} axial {axial_amount:?}: {errors:?}");
        if errors.iter().any(|error| *error > MAX_RELATIVE_ERROR) {
            beyond.push((amount, wing, errors));
        }
    }
    assert!(beyond.is_empty(), "far, near, 2D, large: {beyond:?}");
}

/// Near pixels with a blur of 0.5 to 2 pixels, in stripes over a far surface, everywhere in the frame.
pub(super) fn hardly_blurred_stripes(x: usize, y: usize) -> AdaptiveLayerPixel {
    if (x + y) % 40 < 24 {
        near(x, y, 0.5 + 0.1 * ((3 * x + 5 * y) % 16) as f32)
    } else {
        far(x, y, -24.0)
    }
}

/// Fronts that are hardly blurred, through an aperture with astigmatism: the pixels in reach that neighbours look for
/// together are those that each pixel finds in the whole tree, in the middle, at the edges and in the corners.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_hardly_blurred_fronts_through_bent_apertures_find_every_pixel_in_reach() {
    for (astigmatism, axial_amount) in [(0.5, None), (-0.5, None), (1.0, None), (0.5, Some(0.8))] {
        let mut settings = aperture_settings(true, axial_amount);
        settings.non_uniform.astigmatism.enable = true;
        settings.non_uniform.astigmatism.amount = astigmatism;
        let error = largest_lens_error(100, 24.0, &settings, hardly_blurred_stripes).await;
        assert!(
            error <= MAX_RELATIVE_ERROR,
            "astigmatism {astigmatism} axial {axial_amount:?}: {error}"
        );
    }
}

/// Squeezed pixels along either axis, alone and with the other effects: a square of pixels is a rectangle of the
/// aperture, weighed as rows of squares.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_grouped_squeezed_apertures_stay_within_the_error_bound() {
    for (pixel_aspect, spherical, catseye, axial_amount) in [
        (2.0, 0.0, 0.0, None),
        (0.5, 0.0, 0.0, None),
        (1.33, 0.0, 0.0, None),
        (3.0, 0.0, 0.0, None),
        (2.0, 0.5, 0.0, None),
        (0.6, -1.0, 0.0, None),
        (1.8, 0.0, 0.8, None),
        (1.8, 0.0, 0.0, Some(1.0)),
        (2.0, 0.0, 0.0, Some(1.0)),
        (0.5, 0.4, 0.5, Some(-0.4)),
    ] {
        let mut settings = aperture_settings(true, axial_amount);
        settings.defocus.circle_of_confusion.pixel_aspect = pixel_aspect;
        let effects = &mut settings.non_uniform;
        effects.spherical_aberration.enable = spherical != 0.0;
        effects.spherical_aberration.amount = spherical;
        effects.catseye.enable = catseye != 0.0;
        effects.catseye.amount = catseye;
        let [far_error, near_error] = far_and_near_errors(&settings).await;
        assert!(
            far_error <= MAX_RELATIVE_ERROR && near_error <= MAX_RELATIVE_ERROR,
            "aspect {pixel_aspect} spherical {spherical} catseye {catseye} axial {axial_amount:?}: \
             far {far_error} near {near_error}"
        );
    }
}

/// Squeezed pixels where a far surface hides part of one behind it: the walk of what is hidden groups them too.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_grouped_squeezed_apertures_hide_far_surfaces_within_the_error_bound() {
    for (pixel_aspect, catseye, axial_amount) in
        [(2.0, 0.0, None), (0.5, 0.0, Some(1.0)), (1.8, 0.8, None)]
    {
        let mut settings = aperture_settings(true, axial_amount);
        settings.defocus.circle_of_confusion.pixel_aspect = pixel_aspect;
        settings.non_uniform.catseye.enable = catseye != 0.0;
        settings.non_uniform.catseye.amount = catseye;
        let error = largest_lens_error(100, 64.0, &settings, |x, y| {
            let nearest = if x + y < 180 { -12.0 } else { -44.0 };
            far(x, y, nearest - 0.04 * x as f32)
        })
        .await;
        assert!(
            error <= MAX_RELATIVE_ERROR,
            "aspect {pixel_aspect} catseye {catseye} axial {axial_amount:?}: {error}"
        );
    }
}

/// 2D mode, whose frame has one blur, near or far, with the aperture minified, at its own scale and magnified, alone and
/// with every effect: the groups read the aperture at its full size as single pixels do.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_grouped_two_d_apertures_stay_within_the_error_bound() {
    for (pixel_aspect, spherical, astigmatism, catseye, axial_amount) in [
        (1.0, 0.0, 0.0, 0.0, None),
        (2.0, 0.0, 0.0, 0.0, None),
        (1.0, 0.5, 0.0, 0.0, None),
        (1.0, 0.0, 0.5, 0.0, None),
        (1.0, 0.0, 0.0, 0.8, None),
        (1.0, 0.0, 0.0, 0.0, Some(1.0)),
        (1.0, 0.4, 0.3, 0.5, Some(0.4)),
        (2.0, 0.0, 0.5, 0.0, None),
        (0.5, 0.4, -0.6, 0.5, None),
    ] {
        let mut settings = aperture_settings(true, axial_amount);
        settings.defocus.circle_of_confusion.pixel_aspect = pixel_aspect;
        let effects = &mut settings.non_uniform;
        effects.spherical_aberration.enable = spherical != 0.0;
        effects.spherical_aberration.amount = spherical;
        effects.astigmatism.enable = astigmatism != 0.0;
        effects.astigmatism.amount = astigmatism;
        effects.catseye.enable = catseye != 0.0;
        effects.catseye.amount = catseye;
        let plain = pixel_aspect == 1.0 && settings_are_plain(&settings);
        for aperture_side in [48, 100, 256] {
            for radius in [25.0, 48.0] {
                // The effects are weighed alike at every scale of the aperture.
                if !plain && (aperture_side, radius) != (100, 25.0) {
                    continue;
                }
                let far_error = largest_mode_error(
                    (aperture_side, aperture_side),
                    64.0,
                    &settings,
                    true,
                    |x, y| far(x, y, -radius),
                )
                .await;
                let near_error = largest_mode_error(
                    (aperture_side, aperture_side),
                    64.0,
                    &settings,
                    true,
                    |x, y| near(x, y, radius),
                )
                .await;
                assert!(
                    far_error <= MAX_RELATIVE_ERROR && near_error <= MAX_RELATIVE_ERROR,
                    "aspect {pixel_aspect} spherical {spherical} astigmatism {astigmatism} catseye {catseye} axial \
                     {axial_amount:?} aperture {aperture_side} radius {radius}: far {far_error} near {near_error}"
                );
            }
        }
    }
}

/// Square pixels where a sloped far surface hides part of one behind it. The slope gives the pixels of a node across the
/// rim of the disc different CoCs, and what is hidden is taken off the sum, which leaves less for the error to hide in.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_grouped_apertures_hide_sloped_far_surfaces_within_the_error_bound() {
    let mut beyond = Vec::new();
    for (catseye, spherical, axial_amount) in [
        (0.0, 0.0, None),
        (0.0, 0.5, None),
        (0.8, 0.0, None),
        (0.0, 0.0, Some(1.0)),
        (0.8, 0.5, Some(1.0)),
    ] {
        let mut settings = aperture_settings(true, axial_amount);
        let effects = &mut settings.non_uniform;
        effects.catseye.enable = catseye != 0.0;
        effects.catseye.amount = catseye;
        effects.spherical_aberration.enable = spherical != 0.0;
        effects.spherical_aberration.amount = spherical;
        for slope in [0.02, 0.04, 0.08, 0.16] {
            let error = largest_lens_error(100, 64.0, &settings, |x, y| {
                let nearest = if x + y < 180 { -12.0 } else { -44.0 };
                far(x, y, nearest - slope * x as f32)
            })
            .await;
            if error > MAX_RELATIVE_ERROR {
                beyond.push(format!(
                    "catseye {catseye} spherical {spherical} axial {axial_amount:?} slope {slope}: {error}"
                ));
            }
        }
    }
    assert!(beyond.is_empty(), "{}", beyond.join("\n"));
}

/// Two near surfaces, of which the more blurred one lies over the other, with and without a slope: the walk that tells
/// them apart sorts groups of pixels by their blur as it does single ones.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_grouped_overlapping_near_surfaces_stay_within_the_error_bound() {
    for (catseye, spherical, astigmatism, axial_amount) in [
        (0.0, 0.0, 0.0, None),
        (0.8, 0.0, 0.0, None),
        (0.0, 0.0, 0.0, Some(1.0)),
        (0.5, 0.4, 0.3, None),
        (0.5, 0.4, 0.3, Some(0.4)),
    ] {
        let mut settings = aperture_settings(true, axial_amount);
        let effects = &mut settings.non_uniform;
        effects.catseye.enable = catseye != 0.0;
        effects.catseye.amount = catseye;
        effects.spherical_aberration.enable = spherical != 0.0;
        effects.spherical_aberration.amount = spherical;
        effects.astigmatism.enable = astigmatism != 0.0;
        effects.astigmatism.amount = astigmatism;
        for slope in [0.0, 0.08] {
            let error = largest_lens_error(100, 64.0, &settings, |x, y| {
                let coc = if x + y < 220 { 44.0 } else { 18.0 };
                near(x, y, coc + slope * x as f32)
            })
            .await;
            assert!(
                error <= MAX_RELATIVE_ERROR,
                "catseye {catseye} spherical {spherical} astigmatism {astigmatism} axial {axial_amount:?} \
                 slope {slope}: {error}"
            );
        }
    }
}

/// Two surfaces in front, one over the other, before a far surface that hides one behind it, all blurred by 48 pixels or
/// more. The pixels of a tile then fill the lens and sort the fronts together, where the gather that reads every pixel does
/// both for each pixel alone.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_tiles_fill_and_sort_as_their_pixels_do() {
    for axial_amount in [None, Some(1.0)] {
        for (pixel_aspect, slope) in [(1.0, 0.0), (1.0, 0.05), (2.0, 0.05), (0.5, 0.05)] {
            let mut settings = aperture_settings(true, axial_amount);
            settings.defocus.circle_of_confusion.pixel_aspect = pixel_aspect;
            let error = largest_lens_error(100, 80.0, &settings, |x, y| {
                let drift = slope * x as f32;
                let behind = if x + 2 * y < 260 { -50.0 } else { -70.0 };
                let below = far(x, y, behind + drift);
                if y > 130 {
                    return below;
                }
                let front = if x < 100 { 66.0 } else { 48.0 };
                AdaptiveLayerPixel {
                    near_rgba: color(x, y),
                    near_coc: front + drift,
                    near_valid: 1.0,
                    ..below
                }
            })
            .await;
            assert!(
                error <= MAX_RELATIVE_ERROR,
                "axial {axial_amount:?} pixel aspect {pixel_aspect} slope {slope}: {error}"
            );
        }
    }
}

/// A near surface that fills the frame, from flat to steep, over a range of radii: where its sum counts as one lens
/// without a walk, the picture is that of the gather that walks for every pixel.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_near_surfaces_taken_as_one_lens_stay_within_the_error_bound() {
    for axial_amount in [None, Some(1.0)] {
        let settings = aperture_settings(false, axial_amount);
        for radius in [20.0, 25.0, 31.0, 40.0, 52.0] {
            for slope in [0.0, 0.01, 0.03, 0.06] {
                let error = largest_lens_error(100, 80.0, &settings, |x, y| {
                    near(x, y, radius + slope * x as f32)
                })
                .await;
                assert!(
                    error <= MAX_RELATIVE_ERROR,
                    "axial {axial_amount:?} radius {radius} slope {slope}: {error}"
                );
            }
        }
    }
}

/// Flat apertures along either axis, minified and magnified, alone, with every effect and with squeezed pixels: a square
/// of pixels is still a square of texels, but lies elsewhere in the disc. Far, near with a silhouette and a varying
/// radius, far behind a sloped far surface, and near behind a more blurred near one.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_grouped_flat_apertures_stay_within_the_error_bound() {
    let mut beyond = Vec::new();
    for (shape, pixel_aspect, spherical, astigmatism, catseye, axial_amount) in [
        ((100, 50), 1.0, 0.0, 0.0, 0.0, None),
        ((50, 100), 1.0, 0.0, 0.0, 0.0, None),
        ((256, 86), 1.0, 0.0, 0.0, 0.0, None),
        ((86, 256), 1.0, 0.0, 0.0, 0.0, None),
        ((48, 24), 1.0, 0.0, 0.0, 0.0, None),
        ((100, 50), 1.0, 0.5, 0.0, 0.0, None),
        ((50, 100), 1.0, -1.0, 0.0, 0.0, None),
        ((100, 50), 1.0, 0.0, 0.5, 0.0, None),
        ((50, 100), 1.0, 0.0, -0.7, 0.0, None),
        ((100, 50), 1.0, 0.0, 0.0, 0.8, None),
        ((50, 100), 1.0, 0.0, 0.0, 0.0, Some(1.0)),
        ((100, 50), 1.0, 0.4, 0.3, 0.5, Some(0.4)),
        ((100, 50), 2.0, 0.0, 0.0, 0.0, None),
        ((50, 100), 0.5, 0.5, 0.0, 0.0, None),
        ((100, 100), 2.0, 0.0, 0.5, 0.0, None),
        ((100, 100), 0.5, 0.0, -0.7, 0.0, None),
        ((100, 50), 2.0, 0.4, 0.3, 0.5, Some(0.4)),
    ] {
        let mut settings = aperture_settings(true, axial_amount);
        settings.defocus.circle_of_confusion.pixel_aspect = pixel_aspect;
        let effects = &mut settings.non_uniform;
        effects.spherical_aberration.enable = spherical != 0.0;
        effects.spherical_aberration.amount = spherical;
        effects.astigmatism.enable = astigmatism != 0.0;
        effects.astigmatism.amount = astigmatism;
        effects.catseye.enable = catseye != 0.0;
        effects.catseye.amount = catseye;
        let plain =
            largest_mode_error(shape, 37.0, &settings, false, |x, y| far(x, y, -37.0)).await;
        let front = largest_mode_error(shape, 48.0, &settings, false, |x, y| {
            if x + y < 220 {
                near(x, y, 30.0 + 0.08 * x as f32)
            } else {
                far(x, y, -24.0)
            }
        })
        .await;
        let hidden = largest_mode_error(shape, 64.0, &settings, false, |x, y| {
            let nearest = if x + y < 180 { -12.0 } else { -44.0 };
            far(x, y, nearest - 0.04 * x as f32)
        })
        .await;
        let overlapping = largest_mode_error(shape, 64.0, &settings, false, |x, y| {
            let coc = if x + y < 220 { 44.0 } else { 18.0 };
            near(x, y, coc + 0.08 * x as f32)
        })
        .await;
        let flat = largest_mode_error(shape, 64.0, &settings, true, |x, y| far(x, y, -37.5)).await;
        if [plain, front, hidden, overlapping, flat]
            .iter()
            .any(|error| *error > MAX_RELATIVE_ERROR)
        {
            beyond.push(format!(
                "{shape:?} pixel aspect {pixel_aspect} spherical {spherical} astigmatism {astigmatism} catseye \
                 {catseye} axial {axial_amount:?}: far {plain} near {front} hidden {hidden} overlapping {overlapping} 2D {flat}"
            ));
        }
    }
    assert!(beyond.is_empty(), "{}", beyond.join("\n"));
}

/// Two overlapping near surfaces inside which the whole lens is measured: from 24 px of blur up the integral of the
/// aperture stands for it, and the picture is still that of the gather that walks for every pixel.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_overlapping_near_surfaces_measured_by_the_whole_lens_stay_within_the_error_bound()
{
    for axial_amount in [None, Some(1.0)] {
        let settings = aperture_settings(false, axial_amount);
        for radius in [31.0, 52.0] {
            for slope in [0.0, 0.01] {
                let error = largest_lens_error(100, 80.0, &settings, |x, y| {
                    let share = if x + y < 220 { 1.0 } else { 0.5 };
                    near(x, y, radius * share + slope * x as f32)
                })
                .await;
                assert!(
                    error <= MAX_RELATIVE_ERROR,
                    "axial {axial_amount:?} radius {radius} slope {slope}: {error}"
                );
            }
        }
    }
}

/// The straight edge of a blurred near surface, across which the lens goes from full over 95, 90 and 85 % to empty: above
/// 90 % the front's own weight takes over, and below it the gather no longer counts how much is filled. The picture is
/// still that of the gather that walks the whole lens for every pixel, for a hexagon and for a tinted aperture.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_edges_of_near_surfaces_stay_within_the_error_bound_however_full_the_lens_is() {
    let side = 100;
    let tinted = Array3::from_shape_fn((side, side, 4), |(y, x, channel)| {
        let [u, v] = [x, y].map(|at| (at as f32 + 0.5) / (0.5 * side as f32) - 1.0);
        let rim = ((1.0 - u.hypot(v)) * 10.0).clamp(0.0, 1.0);
        rim * [0.3 + 0.7 * u.max(0.0), 0.5 + 0.4 * v, 0.2 + u * u, 1.0][channel]
    });
    let tinted = MipmapBuffer::from_vec(create_mipmaps(&tinted).unwrap()).unwrap();
    let mut beyond = Vec::new();
    for (name, aperture) in [("hexagon", hexagon((side, side))), ("tinted", tinted)] {
        assert!(aperture.weight_in_circle().min_element() > 0.0, "{name}");
        for axial_amount in [None, Some(0.5)] {
            let settings = aperture_settings(false, axial_amount);
            for slope in [0.0, 0.01] {
                // The lens of the pixels in the middle of the frame, whose discs stay inside it, is filled from none
                // to all: the edge runs down, across, or slanted.
                for (across, down, edge) in [(1.0, 0.0, 128.0), (0.0, 1.0, 120.0), (0.8, -0.6, 40.0)] {
                    let error = largest_aperture_error(
                        &aperture,
                        (side, side),
                        80.0,
                        &settings,
                        false,
                        |x, y| {
                            if across * x as f32 + down * y as f32 >= edge {
                                far(x, y, -6.0)
                            } else {
                                near(x, y, 52.0 + slope * x as f32)
                            }
                        },
                    )
                    .await;
                    if error > MAX_RELATIVE_ERROR {
                        beyond.push(format!(
                            "{name} axial {axial_amount:?} slope {slope} edge {across} {down}: {error}"
                        ));
                    }
                }
            }
        }
    }
    assert!(beyond.is_empty(), "{}", beyond.join("\n"));
}

/// Two overlapping near surfaces from slanted to steep, and a single steep one: a node across the rim of the disc holds
/// pixels of several CoCs, and the walk that tells the surfaces apart weighs them as the plain gather does.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_grouped_steep_near_surfaces_stay_within_the_error_bound() {
    let mut beyond = Vec::new();
    for (axial_amount, radius, behind, slope) in [
        (None, 20.0, 0.5, 0.12),
        (None, 25.0, 1.0, 0.12),
        (Some(1.0), 25.0, 0.5, 0.12),
        (Some(1.0), 31.0, 0.5, 0.03),
        (Some(1.0), 31.0, 0.5, 0.12),
    ] {
        let settings = aperture_settings(false, axial_amount);
        let error = largest_lens_error(100, 80.0, &settings, |x, y| {
            let share = if x + y < 220 { 1.0 } else { behind };
            near(x, y, radius * share + slope * x as f32)
        })
        .await;
        if error > MAX_RELATIVE_ERROR {
            beyond.push(format!(
                "axial {axial_amount:?} radius {radius} behind {behind} slope {slope}: {error}"
            ));
        }
    }
    assert!(beyond.is_empty(), "{}", beyond.join("\n"));
}

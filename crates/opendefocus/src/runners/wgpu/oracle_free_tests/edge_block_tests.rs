//! Hardware tests of the error of weighing tree nodes at disc edges in blocks.
use ndarray::Array3;

use super::image_aperture_tests::{
    NO_EFFECT, SIZE, color, far, hardly_blurred_stripes, largest_difference, near, read_every_pixel,
};
use super::scenes::{effect_settings, lens_for, uniform_layers};
use super::{WgpuRunner, feature, grouped_and_exact, high, keep_rows, limit, runner};
use crate::datamodel::Settings;
use crate::runners::adaptive::AdaptiveLayerPixel;

/// Error an Accurate disc may have, relative to the value of the pixel.
const MAX_RELATIVE_ERROR: f32 = 5e-3;
/// Error from adding up floats in another order.
const EXACT_ERROR: f32 = 1e-5;
/// Index of catseye in `effect_settings`.
const CATSEYE: usize = 0;
/// Index of barndoors in `effect_settings`.
const BARNDOORS: usize = 1;
/// Index of astigmatism in `effect_settings`.
const ASTIGMATISM: usize = 2;
/// Index of axial aberration in `effect_settings`.
const AXIAL: usize = 3;
/// CoC of the tiles for the exact render: below the radius at which the blocks are used.
const SMALL_COC: f32 = 8.0;
/// The same with spherical aberration: below the radius at which it shows, whose nodes need the same data.
const SMALL_SPHERICAL_COC: f32 = 1.0;

/// Settings of `effect` with the lens centred on the frame.
fn centred(effect: usize) -> Settings {
    effect_settings(effect, SIZE, (SIZE.0 as f32 * 0.5, SIZE.1 as f32 * 0.5))
}

/// Settings with axial aberration and `spherical` aberration.
fn bent_channels(spherical: f32) -> Settings {
    let mut settings = centred(AXIAL);
    settings.non_uniform.axial_aberration.amount = 0.4;
    settings.non_uniform.spherical_aberration.enable = true;
    settings.non_uniform.spherical_aberration.amount = spherical;
    settings
}

/// Gathers layers made by `pixel` on `runner`, with blocks or with `exact`ly every pixel, and only `rows` if given.
async fn gather(
    runner: &WgpuRunner,
    settings: &Settings,
    max_radius: f32,
    exact: bool,
    rows: Option<std::ops::Range<usize>>,
    pixel: impl Fn(usize, usize) -> AdaptiveLayerPixel,
) -> Array3<f32> {
    let (width, height) = SIZE;
    let source = Array3::from_shape_fn((height, width, 4), |(y, x, c)| color(x, y)[c]);
    let prepared = uniform_layers(SIZE, pixel);
    let mut lens = lens_for(settings, SIZE, None);
    keep_rows(&mut lens, width, rows);
    let coc = if !exact {
        max_radius
    } else if settings.non_uniform.spherical_aberration.enable {
        SMALL_SPHERICAL_COC
    } else {
        SMALL_COC
    };
    let features = vec![feature(-coc, coc, 3.0); width.div_ceil(16) * height.div_ceil(16)];
    runner
        .gather_adaptive_frame_with_lens(
            &source,
            &prepared,
            &features,
            max_radius,
            high(),
            Some(&lens),
        )
        .await
        .unwrap()
}

/// Asserts that blocks are used and stay within the error bound on far and near layers of one radius and of a varying
/// radius.
async fn check_blocks(settings: &Settings, radius: f32, case: &str) {
    check_scenes(settings, radius, case, 0).await;
}

/// `check_blocks` from the scene `first` on: 0 and 1 are far layers, 2 and 3 near ones.
async fn check_scenes(settings: &Settings, radius: f32, case: &str, first: usize) {
    let slope = |x: usize| radius - 0.02 * x as f32;
    let behind = |x, y, coc| {
        if x + y < 220 {
            near(x, y, coc)
        } else {
            far(x, y, -24.0)
        }
    };
    let scenes: [&dyn Fn(usize, usize) -> AdaptiveLayerPixel; 4] = [
        &|x, y| far(x, y, -radius),
        &|x, y| far(x, y, -slope(x)),
        &|x, y| behind(x, y, radius),
        &|x, y| behind(x, y, slope(x)),
    ];
    for (scene, pixel) in scenes.iter().enumerate().skip(first) {
        let name = format!("{case} radius {radius} scene {scene}");
        let [blocks, exact] = grouped_and_exact(&name, async |runner, exact, rows| {
            gather(runner, settings, radius, exact, rows, pixel).await
        })
        .await;
        let error = largest_difference(&blocks, &exact);
        assert!(error <= MAX_RELATIVE_ERROR, "{name}: {error}");
    }
}

/// Layers through the lens effects that use blocks.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_disc_edge_blocks_stay_within_the_error_bound() {
    // These close the middle of the discs in the corners, which then read every pixel.
    let mut extreme_barndoors = centred(BARNDOORS);
    extreme_barndoors.non_uniform.barndoors.amount = 2.0;
    extreme_barndoors.non_uniform.barndoors.gamma = 1.0;
    // A frame of one pixel in the corner of the picture: far outside it astigmatism shrinks discs to a line.
    let mut tiny_frame = effect_settings(ASTIGMATISM, SIZE, (0.5, 0.5));
    tiny_frame.render.resolution = crate::datamodel::UVector2 { x: 1, y: 1 };
    for (settings, case) in [
        (centred(NO_EFFECT), "disc"),
        (centred(CATSEYE), "catseye"),
        (centred(BARNDOORS), "barndoors"),
        (extreme_barndoors, "extreme barndoors"),
        (centred(ASTIGMATISM), "astigmatism"),
        (tiny_frame, "astigmatism around a corner lens centre"),
        (
            effect_settings(
                ASTIGMATISM,
                SIZE,
                (SIZE.0 as f32 * 0.25, SIZE.1 as f32 * 0.25),
            ),
            "astigmatism of an image that reaches beyond the frame",
        ),
        (centred(AXIAL), "axial"),
        (bent_channels(0.5), "spherical and axial"),
        (bent_channels(-0.5), "negative spherical and axial"),
    ] {
        for radius in [44.0, 64.0] {
            check_blocks(&settings, radius, case).await;
        }
    }
}

/// Two near surfaces, of which the more blurred one lies over the other, through discs with axial aberration: the walk that
/// tells them apart sorts what it takes as a whole, or for several pixels at once, as the one that asks every pixel does.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_overlapping_near_surfaces_through_axial_discs_stay_within_the_error_bound() {
    const RADIUS: f32 = 64.0;
    let mut every_effect = bent_channels(0.4);
    every_effect.non_uniform.catseye.enable = true;
    every_effect.non_uniform.catseye.amount = 0.5;
    every_effect.non_uniform.astigmatism.enable = true;
    every_effect.non_uniform.astigmatism.amount = 0.3;
    let mut inverse = centred(AXIAL);
    inverse.non_uniform.inverse_foreground = true;
    let (width, height) = SIZE;
    let source = Array3::from_shape_fn((height, width, 4), |(y, x, c)| color(x, y)[c]);
    let features = vec![feature(-RADIUS, RADIUS, 3.0); width.div_ceil(16) * height.div_ceil(16)];
    for (settings, case) in [
        (centred(AXIAL), "axial"),
        (inverse, "axial, inverse foreground"),
        (bent_channels(0.5), "spherical and axial"),
        (every_effect, "every effect"),
    ] {
        for slope in [0.0, 0.08] {
            let prepared = uniform_layers(SIZE, |x, y| {
                let coc = if x + y < 220 { 44.0 } else { 18.0 };
                near(x, y, coc + slope * x as f32)
            });
            let name = format!("{case} slope {slope}");
            let [sorted, exact] = grouped_and_exact(&name, async |runner, exact, rows| {
                let mut lens = lens_for(&settings, SIZE, None);
                if exact {
                    read_every_pixel(&mut lens);
                    // Doors that are wide open leave every group as it is. Without a gamma nothing is known of a group, and
                    // each pixel is asked. On a slope the bins sort single pixels apart that they take together in a group,
                    // so there the doors come in by a hair: only the groups at their edges are asked for their pixels.
                    if slope == 0.0 {
                        lens.barndoors_gamma = 0.0;
                    } else {
                        lens.barndoors_amount = 1.0e-4;
                    }
                }
                keep_rows(&mut lens, width, rows);
                runner
                    .gather_adaptive_frame_with_lens(
                        &source,
                        &prepared,
                        &features,
                        RADIUS,
                        high(),
                        Some(&lens),
                    )
                    .await
                    .unwrap()
            })
            .await;
            let error = largest_difference(&sorted, &exact);
            assert!(error <= MAX_RELATIVE_ERROR, "{name}: {error}");
        }
    }
}

/// Fronts that are hardly blurred, through discs with astigmatism: neighbours look together for the pixels in reach.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_hardly_blurred_fronts_through_bent_discs_find_every_pixel_in_reach() {
    const RADIUS: f32 = 24.0;
    let (width, height) = SIZE;
    let source = Array3::from_shape_fn((height, width, 4), |(y, x, c)| color(x, y)[c]);
    let prepared = uniform_layers(SIZE, hardly_blurred_stripes);
    let features = vec![feature(-RADIUS, RADIUS, 3.0); width.div_ceil(16) * height.div_ceil(16)];
    for amount in [0.5, -0.5, 1.0] {
        let mut settings = centred(ASTIGMATISM);
        settings.non_uniform.astigmatism.amount = amount;
        let name = format!("astigmatism {amount}");
        let [together, exact] = grouped_and_exact(&name, async |runner, exact, rows| {
            let mut lens = lens_for(&settings, SIZE, None);
            if exact {
                read_every_pixel(&mut lens);
            }
            keep_rows(&mut lens, width, rows);
            runner
                .gather_adaptive_frame_with_lens(
                    &source,
                    &prepared,
                    &features,
                    RADIUS,
                    high(),
                    Some(&lens),
                )
                .await
                .unwrap()
        })
        .await;
        let error = largest_difference(&together, &exact);
        assert!(error <= MAX_RELATIVE_ERROR, "{name}: {error}");
    }
}

/// A disc of squeezed pixels takes blocks, which are rectangles of the lens, to measure how full of near pixels it is.
/// None of the discs is as wide as the lights of the picture are apart: the CPU does not see where one ends in the column
/// in which the next one starts.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_squeezed_disc_edge_blocks_stay_within_the_error_bound() {
    for pixel_aspect in [2.0, 0.5, 1.5] {
        let mut settings = centred(NO_EFFECT);
        settings.defocus.circle_of_confusion.pixel_aspect = pixel_aspect;
        for radius in [72.0, 128.0] {
            check_scenes(
                &settings,
                radius,
                &format!("pixel aspect {pixel_aspect}"),
                2,
            )
            .await;
        }
    }
}

/// Discs with a tiny axial channel and small discs read every pixel.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_disc_edges_without_blocks_stay_exact() {
    let mut tiny_channel = centred(AXIAL);
    tiny_channel.non_uniform.axial_aberration.amount = 4.0;
    for (settings, coc, case) in [
        (tiny_channel, 64.0, "axial channel without radius"),
        (centred(NO_EFFECT), 24.0, "small radius"),
    ] {
        let runner = runner().await;
        let pixel = |x, y| far(x, y, -coc);
        let blocks = gather(&runner, &settings, 64.0, false, None, pixel).await;
        let exact = gather(&runner, &settings, 64.0, true, None, pixel).await;
        assert!(exact.iter().any(|value| *value != 0.0), "{case} is empty");
        let error = largest_difference(&blocks, &exact);
        assert!(error <= EXACT_ERROR, "{case}: {error}");
    }
}

/// Pixels of a layer with `coc`: far where `sign` is negative, near otherwise.
fn on_side(sign: f32, coc: f32) -> impl Fn(usize, usize) -> AdaptiveLayerPixel {
    move |x, y| {
        if sign < 0.0 {
            far(x, y, -coc)
        } else {
            near(x, y, coc)
        }
    }
}

/// Under axial aberration a channel is a disc of a radius of its own, so spherical aberration gives it the shape that it
/// gives the disc of that radius without axial aberration.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_spherical_aberration_shapes_each_axial_channel_as_its_own_disc() {
    const RADIUS: f32 = 40.0;
    let runner = runner().await;
    for spherical in [0.5, -1.0] {
        let settings = bent_channels(spherical);
        let mut plain = settings.clone();
        plain.non_uniform.axial_aberration.enable = false;
        for sign in [-1.0, 1.0] {
            let radii = lens_for(&settings, SIZE, None).axial_radii(sign * RADIUS);
            let side = on_side(sign, RADIUS);
            let fringed = gather(&runner, &settings, 64.0, false, None, side).await;
            for (channel, radius) in radii.iter().take(3).enumerate() {
                let side = on_side(sign, radius.abs());
                let alone = gather(&runner, &plain, 64.0, false, None, side).await;
                let slice = ndarray::s![.., .., channel..=channel];
                let error = largest_difference(
                    &fringed.slice(slice).to_owned(),
                    &alone.slice(slice).to_owned(),
                );
                // The CPU blends other pixels of the fringed gather than of the plain one.
                assert!(
                    error <= limit(&runner, MAX_RELATIVE_ERROR, 6e-3),
                    "spherical {spherical} side {sign} channel {channel} radius {radius}: {error}"
                );
            }
        }
    }
}

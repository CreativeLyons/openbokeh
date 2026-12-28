//! Hardware tests of the far occlusion: a far surface hides the more blurred far background behind it, while a
//! receding far surface keeps the full reach of its farther parts.
use ndarray::Array3;

use crate::runners::adaptive::{AdaptiveLayerPixel, PreparedLayers};

use super::far_occlusion_reference::far_occluded_reference;
use super::references::{assert_close, far_reference};
use super::scenes::{effect_settings, far_pixel, lens_for, uniform_layers};
use super::{feature, high, limit, runner};

/// Frame size (width, height) of the far occlusion scenes.
const SIZE: (usize, usize) = (96, 32);
/// Column where the far surface of the occluder scene ends and the background starts.
const SILHOUETTE: usize = 48;
/// Far `CoC` of the occluding surface, in pixels.
const SURFACE_COC: f32 = 2.0;
/// Far `CoC` of the background behind it, and the largest radius of every scene.
const BACKGROUND_COC: f32 = 24.0;
/// Opaque surface colour.
const SURFACE: [f32; 4] = [0.1, 0.2, 0.3, 1.0];
/// Bright HDR background colour, so that any leak is large.
const BACKGROUND: [f32; 4] = [4.0, 2.0, 1.0, 1.0];
/// Distance in pixels from the silhouette beyond which rays reaching a surface pixel cross only the surface.
const HIDDEN_DISTANCE: usize = 8;

/// Index of the axial aberration effect (amount 1.5) in `effect_settings`: its channel radii differ by about a
/// quarter.
const AXIAL_EFFECT: usize = 4;
/// Index of the astigmatism effect in `effect_settings`.
const ASTIGMATISM_EFFECT: usize = 2;

/// Renders opaque far-only `color` with far `coc` through the gather.
async fn render_far_layer(
    color: impl Fn(usize, usize) -> [f32; 4],
    coc: impl Fn(usize, usize) -> f32,
) -> (Array3<f32>, Array3<f32>) {
    render_far_layer_with_lens(color, coc, None).await
}

/// Renders opaque far-only `color` with far `coc` through the gather, with the lens `lens`.
async fn render_far_layer_with_lens(
    color: impl Fn(usize, usize) -> [f32; 4],
    coc: impl Fn(usize, usize) -> f32,
    lens: Option<&crate::convolve_settings::ConvolveSettings>,
) -> (Array3<f32>, Array3<f32>) {
    let runner = runner().await;
    let (width, height) = SIZE;
    let source = Array3::from_shape_fn((height, width, 4), |(y, x, c)| color(x, y)[c]);
    let prepared: PreparedLayers = uniform_layers(SIZE, |x, y| far_pixel(color(x, y), -coc(x, y)));
    let features =
        vec![feature(-BACKGROUND_COC, 0.0, 2.0); width.div_ceil(16) * height.div_ceil(16)];
    let output = runner
        .gather_adaptive_frame_with_lens(
            &source,
            &prepared,
            &features,
            BACKGROUND_COC,
            high(),
            lens,
        )
        .await
        .unwrap();
    (source, output)
}

/// A slightly blurred far surface in front of a strongly blurred far background (the right edge of the glossy
/// sphere in the bundled `render3d` scene). The rays that reach a surface pixel cross the surface's depth inside a
/// disc of its own `CoC`, so away from the silhouette the background must not show through. A single normalised far
/// gather lets every background disc that reaches a surface pixel bleed into it; in `render3d` that washed out the
/// sphere's rim, and the hand-over from the sharp source to the far gather drew a hard line across it.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_far_surface_hides_the_background_behind_it() {
    let (_, output) = render_far_layer(
        |x, _| if x < SILHOUETTE { SURFACE } else { BACKGROUND },
        |x, _| {
            if x < SILHOUETTE {
                SURFACE_COC
            } else {
                BACKGROUND_COC
            }
        },
    )
    .await;
    assert_surface_hides_background(&output, SILHOUETTE - HIDDEN_DISTANCE);
}

/// Asserts that the output of the occluder scene shows the surface colour in every channel
/// left of column `hidden_end`, away from the frame edge.
fn assert_surface_hides_background(output: &Array3<f32>, hidden_end: usize) {
    for y in 8..SIZE.1 - 8 {
        for x in 8..hidden_end {
            for (channel, expected) in SURFACE.iter().enumerate() {
                let actual = output[[y, x, channel]];
                assert!(
                    (actual - expected).abs() <= 1e-4,
                    "background leaks into the surface at ({x}, {y}) channel {channel}: {actual}"
                );
            }
        }
    }
}

/// The occluder scene through axial aberration, whose channel radii differ: the hidden background is subtracted
/// with each channel's own aperture weights, so no channel keeps a residue of the background. One weight for every
/// channel (that of alpha) left the other channels' background partly in the gather.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_far_surface_hides_the_background_in_every_channel_with_axial_aberration() {
    let center = (SIZE.0 as f32 * 0.5, SIZE.1 as f32 * 0.5);
    let lens = lens_for(&effect_settings(AXIAL_EFFECT, SIZE, center), SIZE, None);
    let (_, output) = render_far_layer_with_lens(
        |x, _| if x < SILHOUETTE { SURFACE } else { BACKGROUND },
        |x, _| {
            if x < SILHOUETTE {
                SURFACE_COC
            } else {
                BACKGROUND_COC
            }
        },
        Some(&lens),
    )
    .await;
    assert_surface_hides_background(&output, SILHOUETTE - HIDDEN_DISTANCE);
}

/// The occluder scene through astigmatism, with and without cat's eye. One walk gathers the moved sources and adds up how
/// much of the plain lens each depth fills, so a source has to be hidden with the weight it was gathered with.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_far_surface_hides_the_background_with_astigmatism() {
    let center = (SIZE.0 as f32 * 0.5, SIZE.1 as f32 * 0.5);
    for catseye in [false, true] {
        let mut settings = effect_settings(ASTIGMATISM_EFFECT, SIZE, center);
        settings.non_uniform.catseye.enable = catseye;
        let lens = lens_for(&settings, SIZE, None);
        let (_, output) = render_far_layer_with_lens(
            |x, _| if x < SILHOUETTE { SURFACE } else { BACKGROUND },
            |x, _| {
                if x < SILHOUETTE {
                    SURFACE_COC
                } else {
                    BACKGROUND_COC
                }
            },
            Some(&lens),
        )
        .await;
        assert_surface_hides_background(&output, SILHOUETTE - HIDDEN_DISTANCE);
    }
}

/// Largest difference between a receding surface with and without the far occlusion, away from the first and last
/// rows, where most of the lens looks past the frame. Traced rays are nearer to the picture with it.
const RECEDING_CHANGE: f32 = 0.01;

/// A far surface that recedes steeply (0.75 px of `CoC` per row) hardly hides itself: the exact gather matches the
/// brute-force reference of the far occlusion, which stays close to the gather without any.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_receding_far_surface_keeps_its_far_reach() {
    let coc = |_: usize, y: usize| (1.5 + 0.75 * (SIZE.1 - 1 - y) as f32).min(BACKGROUND_COC);
    let color = |x: usize, y: usize| {
        let checker = if (x / 4 + y / 2).is_multiple_of(2) {
            0.8
        } else {
            0.2
        };
        [checker, 0.5 * checker, 0.25, 1.0]
    };
    let (_, exact) = render_far_layer(color, coc).await;
    assert_close(
        &exact,
        &far_occluded_reference(SIZE, color, coc),
        // The CPU blends pixels where the surface is blurred most.
        limit(&*runner().await, 1e-3, 3.5e-3),
        "receding far surface",
    );
    let inside = ndarray::s![8..SIZE.1 - 8, .., ..];
    let change = exact
        .slice(inside)
        .iter()
        .zip(far_reference(SIZE, color, coc).slice(inside))
        .fold(0.0_f32, |largest, (a, b)| largest.max((a - b).abs()));
    assert!(change < RECEDING_CHANGE, "{change}");
}

/// Far `CoC` of the blinds and of the darkness behind them.
const BLINDS_COC: (f32, f32) = (8.0, BACKGROUND_COC);
/// Rows from one slat to the next, and rows of a slat.
const SLATS: (usize, usize) = (8, 5);
/// Largest difference from the traced picture, and between two rows of the blurred blinds. Judging what a pixel sees
/// by the pixel's own depth stamped the sharp gaps onto the blur, in steps of about 0.2.
const BLINDS_TOLERANCE: (f32, f32) = (0.08, 0.05);

/// Bright window blinds in front of darkness, both behind the focus. Every ray of a pixel crosses the slats at its
/// place in the lens times their `CoC`, whether the pixel itself shows a slat or a gap, so the blurred picture has
/// no trace of the sharp gaps. The reference traces the rays.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_blinds_leave_no_sharp_outline_on_their_blur() {
    let slat = |y: f32| y.rem_euclid(SLATS.0 as f32) < SLATS.1 as f32;
    // Rays through rows of the lens, each as many as the lens is wide there.
    let trace = |y: usize| {
        let (mut lit, mut rays) = (0.0_f32, 0.0_f32);
        for v in (-40..=40).map(|row| row as f32 / 40.0) {
            let width = (1.0 - v * v).sqrt();
            rays += width;
            if slat((y as f32 + v * BLINDS_COC.0).round()) {
                lit += width;
            }
        }
        0.8 * lit / rays
    };
    let (_, output) = render_far_layer(
        |_, y| {
            if slat(y as f32) {
                [0.8, 0.8, 0.8, 1.0]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            }
        },
        |_, y| {
            if slat(y as f32) {
                BLINDS_COC.0
            } else {
                BLINDS_COC.1
            }
        },
    )
    .await;
    // Discs that cross the frame edge see slats that the picture does not hold.
    for y in 9..SIZE.1 - 9 {
        for x in 30..SIZE.0 - 30 {
            let traced = trace(y);
            let value = output[[y, x, 0]];
            assert!(
                (value - traced).abs() <= BLINDS_TOLERANCE.0,
                "({x}, {y}): {value}, traced {traced}"
            );
            let step = (output[[y + 1, x, 0]] - value).abs();
            assert!(step <= BLINDS_TOLERANCE.1, "step {step} below ({x}, {y})");
        }
    }
}

/// Far `CoC` of the ring between the surface and the background in the ring scene: between that of
/// the surface and that of the background.
const RING_COC: f32 = 9.4;
/// Far `CoC` of the surface in front of the ring.
const RING_SURFACE_COC: f32 = 4.0;
/// Columns of the ring in the ring scene; the background starts at its end.
const RING: std::ops::Range<usize> = 48..52;
/// Colour of the ring: no red, so that channel 0 measures the background alone.
const RING_COLOR: [f32; 4] = [0.0, 0.0, 4.0, 1.0];
/// Largest step in channel 0 (the background alone) between neighbouring surface pixels of the ring scene. The
/// background fades in over the blur of the surface; an occlusion that switched from hiding it to hiding nothing drew
/// a step of about 0.6.
const RING_MAX_STEP: f32 = 0.3;

/// A far surface in front of a moderately blurred ring and a strongly blurred background behind it (the blue sphere
/// of the bundled `render3d` scene at focal plane 5.44, with the 13.3-deep ring around it). Every occlusion weight is
/// continuous in space, so the surface shows no hard arc where its blur first reaches the ring.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_far_occlusion_has_no_step_in_front_of_a_ring() {
    let (_, output) = render_far_layer(
        |x, _| {
            if x < RING.start {
                SURFACE
            } else if x < RING.end {
                RING_COLOR
            } else {
                BACKGROUND
            }
        },
        |x, _| {
            if x < RING.start {
                RING_SURFACE_COC
            } else if x < RING.end {
                RING_COC
            } else {
                BACKGROUND_COC
            }
        },
    )
    .await;
    for y in 8..SIZE.1 - 8 {
        for x in 8..RING.start - 4 {
            let step = (output[[y, x + 1, 0]] - output[[y, x, 0]]).abs();
            assert!(
                step <= RING_MAX_STEP,
                "step {step} between ({x}, {y}) and ({}, {y})",
                x + 1
            );
        }
    }
}

/// Columns of the blurred foreground strip in the strip scene.
const STRIP: std::ops::Range<usize> = 44..52;
/// Columns of the focused surface that the strip crosses in the strip scene.
const FOCUSED: std::ops::Range<usize> = 24..72;
/// Near `CoC` of the strip and far `CoC` of the background, in pixels.
const STRIP_COC: f32 = 12.0;
/// Colour of the strip.
const STRIP_COLOR: [f32; 4] = [0.8, 0.03, 0.01, 1.0];

/// A blurred foreground strip across a focused surface with a blurred far background behind that surface (the
/// `occlusion` scene). Beside the strip the focused surface lies in the near layer and the background in the far
/// layer under it; under the strip the far layer continues the focused surface. That surface hides the background at
/// its own pixels, though it is not gathered: letting the background through drew a sharp line along each side of the
/// strip.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_blurred_strip_over_focus_has_no_line_at_its_sides() {
    let runner = runner().await;
    let (width, height) = SIZE;
    let pixel = |x: usize| {
        if STRIP.contains(&x) {
            AdaptiveLayerPixel {
                near_rgba: STRIP_COLOR,
                far_rgba: SURFACE,
                near_coc: STRIP_COC,
                far_coc: 0.0,
                near_valid: 1.0,
                far_valid: 1.0,
            }
        } else if FOCUSED.contains(&x) {
            AdaptiveLayerPixel {
                near_rgba: SURFACE,
                far_rgba: BACKGROUND,
                near_coc: 0.0,
                far_coc: -STRIP_COC,
                near_valid: 1.0,
                far_valid: 1.0,
            }
        } else {
            far_pixel(BACKGROUND, -STRIP_COC)
        }
    };
    let prepared = uniform_layers(SIZE, |x, _| pixel(x));
    let source = Array3::from_shape_fn((height, width, 4), |(_, x, c)| {
        let pixel = pixel(x);
        if pixel.near_valid > 0.0 {
            pixel.near_rgba[c]
        } else {
            pixel.far_rgba[c]
        }
    });
    let features =
        vec![feature(-STRIP_COC, STRIP_COC, 2.0); width.div_ceil(16) * height.div_ceil(16)];
    let output = runner
        .gather_adaptive_frame_with_budget(&source, &prepared, &features, STRIP_COC, high())
        .await
        .unwrap();
    let y = height / 2;
    for x in [STRIP.start, STRIP.end - 1] {
        for channel in 0..3 {
            let (left, here, right) = (
                output[[y, x - 1, channel]],
                output[[y, x, channel]],
                output[[y, x + 1, channel]],
            );
            assert!(
                here >= left.min(right) - 0.02 && here <= left.max(right) + 0.02,
                "line at the strip side x={x} channel {channel}: {left} {here} {right}"
            );
        }
    }
}

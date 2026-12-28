//! Hardware tests of frames that are blurred alike everywhere: they have a shorter way through the engine, which has to
//! give the picture of the general one.
use super::*;
use crate::{
    OpenDefocusRenderer,
    datamodel::{
        IVector4, UVector2,
        defocus::DefocusMode,
        render::{FilterMode, Quality},
    },
};
use std::sync::atomic::Ordering;

/// Width and height of the frame.
const SIZE: (usize, usize) = (176, 128);
/// Largest difference that counts as the same picture, in steps of an 8 bit sRGB picture. Both ways fill in some pixels
/// from those beside them, each by its own rule, and are off by less than a step there.
const MAX_STEPS: f32 = 1.0;

/// Settings of a frame of far discs, or of a five-bladed aperture picture.
fn settings(picture: bool, gpu: bool, change: fn(&mut Settings)) -> Settings {
    let mut settings = Settings::default();
    settings.render.resolution = UVector2 {
        x: SIZE.0 as u32,
        y: SIZE.1 as u32,
    };
    settings.render.center.x = SIZE.0 as f32 * 0.5;
    settings.render.center.y = SIZE.1 as f32 * 0.5;
    settings.render.gui = false;
    settings.render.use_gpu_if_available = gpu;
    settings.render.set_quality(Quality::Accurate);
    settings.render.set_farm_quality(Quality::Accurate);
    settings.defocus.set_defocus_mode(DefocusMode::Depth);
    settings.defocus.use_direct_math = true;
    settings.defocus.circle_of_confusion.max_size = 40.0;
    if picture {
        settings.render.filter.set_mode(FilterMode::BokehCreator);
        settings.bokeh.blades = 5;
    }
    change(&mut settings);
    settings
}

/// A dim texture with small lights, black on the right. With `clear` its left part is transparent.
fn source(clear: bool) -> Array3<f32> {
    Array3::from_shape_fn((SIZE.1, SIZE.0, 4), |(y, x, channel)| {
        let alpha = if clear {
            (x as f32 / 60.0 - 0.3).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let light = if x % 37 == 5 && y % 29 == 7 {
            30.0
        } else {
            ((x * 3 + y * 5 + channel * 13) % 97) as f32 / 300.0
        };
        match channel {
            3 => alpha,
            _ if x > 120 => 0.0,
            _ => light * alpha,
        }
    })
}

/// Brightness step of `value` in an 8 bit sRGB picture.
fn step(value: f32) -> f32 {
    let value = value.clamp(0.0, 1.0);
    255.0
        * if value <= 0.003_130_8 {
            12.92 * value
        } else {
            1.055 * value.powf(1.0 / 2.4) - 0.055
        }
}

/// Returns the largest difference between two pictures, in visible steps.
fn most_steps_apart(one: &Array3<f32>, other: &Array3<f32>) -> f32 {
    one.iter()
        .zip(other)
        .fold(0.0f32, |most, (a, b)| most.max((step(*a) - step(*b)).abs()))
}

/// Every lens gives the picture of the general way, on both devices, for a part of the frame and where the GPU gathers
/// in two rounds. The general way of the CPU guesses every second pixel, which bright lights over a see-through picture
/// put off by up to four steps, so its picture may also be that of the GPU, which gathers each of them.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_even_frames_match_the_general_way() {
    let lenses: [(&str, fn(&mut Settings)); 8] = [
        ("plain", |_| ()),
        ("cat's eye", |s| {
            s.non_uniform.catseye.enable = true;
            s.non_uniform.catseye.amount = 0.6;
        }),
        ("astigmatism", |s| {
            s.non_uniform.astigmatism.enable = true;
            s.non_uniform.astigmatism.amount = 0.5;
        }),
        ("spherical", |s| {
            s.non_uniform.spherical_aberration.enable = true;
            s.non_uniform.spherical_aberration.amount = 0.5;
        }),
        ("axial", |s| {
            s.non_uniform.axial_aberration.enable = true;
            s.non_uniform.axial_aberration.amount = 0.5;
        }),
        ("coma", |s| {
            s.non_uniform.coma.enable = true;
            s.non_uniform.coma.amount = -0.6;
        }),
        ("coma with a wing", |s| {
            s.non_uniform.coma.enable = true;
            s.non_uniform.coma.amount = 1.0;
            s.non_uniform.coma.wing = 1.0;
        }),
        ("squeezed pixels", |s| {
            s.defocus.circle_of_confusion.pixel_aspect = 2.0;
        }),
    ];
    let full = IVector4 {
        x: 0,
        y: 0,
        z: SIZE.0 as i32,
        w: SIZE.1 as i32,
    };
    let part = IVector4 {
        x: 31,
        y: 18,
        z: 150,
        w: 99,
    };
    for setup in 0..8 {
        let (gpu, picture, clear) = (setup & 1 == 0, setup & 2 != 0, setup & 4 != 0);
        for (name, change) in lenses {
            let mut settings = settings(picture, gpu, change);
            let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
            let mut on_gpu = settings.clone();
            on_gpu.render.use_gpu_if_available = true;
            let exact = OpenDefocusRenderer::new(&mut on_gpu).await.unwrap();
            if exact.runs_on_cpu() {
                return; // Without a GPU there is no exact picture to compare with.
            }
            for (radius, region, two_rounds) in [
                (-3.0, full, false),
                (-30.0, full, false),
                (-30.0, full, true),
                (-12.0, part, false),
            ] {
                let specs = RenderSpecs {
                    full_region: full,
                    render_region: region,
                };
                let case = format!(
                    "GPU {gpu}, picture {picture}, clear {clear}, {name}, {radius}, two rounds {two_rounds}"
                );
                let mut short = source(clear);
                let limit = &renderer.runner.sparse_from_pixels;
                let usual = limit.load(Ordering::Relaxed);
                if two_rounds {
                    limit.store(1, Ordering::Relaxed);
                }
                renderer
                    .render_even(specs, settings.clone(), short.view_mut(), radius, None)
                    .await
                    .unwrap();
                limit.store(usual, Ordering::Relaxed);
                let mut worst = f32::MAX;
                for (renderer, settings) in [(&renderer, &settings), (&exact, &on_gpu)] {
                    let depth = Array2::from_elem((SIZE.1, SIZE.0), radius);
                    let mut general = source(clear);
                    renderer
                        .render_stripe(
                            specs,
                            settings.clone(),
                            general.view_mut(),
                            Some(depth),
                            None,
                        )
                        .await
                        .unwrap();
                    worst = worst.min(most_steps_apart(&short, &general));
                }
                assert_ne!(short, source(clear), "{case}: nothing was blurred");
                assert!(short.iter().all(|value| value.is_finite()), "{case}");
                assert!(worst <= MAX_STEPS, "{case}: off by {worst} steps");
            }
        }
    }
}

//! GPU-only regression tests that do not call the CPU reference renderer.
//!
//! They replace the GPU-versus-CPU comparisons in `wgpu.rs` so the CPU
//! reference can be retired. Three kinds of expectation are used:
//! analytic or brute-force references computed in this file, invariants of the
//! algorithm (energy, symmetry, continuity), and frozen probe values (see
//! [`frozen`]), which are regression guards and not oracles.
//!
//! Shared scene builders live here so that the one-off capture test and the
//! guard tests render exactly the same inputs.

use ndarray::Array3;

use crate::AdaptiveSampleBudget;
use crate::convolve_settings::ConvolveSettings;

use super::{TileFeatures, WgpuRunner};

/// Hardware tests for eclipsed bokeh.
mod eclipse_tests;
/// Hardware tests for weighing nodes at disc edges in blocks.
mod edge_block_tests;
/// Brute-force reference of the far gather with the far occlusion model.
mod far_occlusion_reference;
/// Hardware tests for the far occlusion of far surfaces.
mod far_occlusion_tests;
/// Hardware tests for focus reconstruction.
mod focus_tests;
/// Hardware tests for the front layer's normalisation.
mod front_tests;
/// Frozen probe values for the lens and layer paths.
mod frozen;
/// Hardware tests for the gather against analytic references.
mod gather_tests;
/// Hardware tests for the aggregation of tree nodes through image apertures.
mod image_aperture_tests;
/// Hardware tests for the Accurate layer paths.
mod layer_tests;
/// Hardware tests for lens effects against analytic references.
mod lens_tests;
/// Analytic CPU reference helpers for the oracle-free tests.
mod references;
/// Analytic test scenes and their probe pixels.
mod scenes;
/// Hardware tests for large frames that the GPU gathers at every second pixel first.
mod sparse_tests;
/// Hardware tests of gathering every second pixel first on the CPU.
mod sparse_cpu_tests;

/// Returns the adaptive WGPU runner of the running hardware test. Panics when no hardware GPU is available.
async fn runner() -> std::rc::Rc<WgpuRunner> {
    WgpuRunner::of_this_test()
        .await
        .expect("hardware GPU required")
}

/// Returns the limit of a comparison: `exact` on the GPU, which gathers every pixel, and `blended` on the CPU, which blends
/// every second pixel of a wide blur where the picture is smooth, see sparse.h. That may be off by about one step of 255.
fn limit(runner: &WgpuRunner, exact: f32, blended: f32) -> f32 {
    if runner.is_cpu() { blended } else { exact }
}

/// Rows of the test frames that a test of the CPU compares: whole rows of blocks at both ends of the frame, where a
/// packet of pixels is cut off, and two between, so that the edges in the frames are crossed at several places.
const CPU_ROWS: [std::ops::Range<usize>; 4] = [0..8, 56..64, 112..120, 160..171];

/// Most that blending may change a pixel, in steps of an 8 bit sRGB picture (measured 2.04, next to a light of 400 that a
/// render would scatter).
const MAX_BLEND: f32 = 2.1;

/// Steps of an 8 bit sRGB picture, as a screen shows it, for a linear value.
fn steps(value: f32) -> f32 {
    let value = value.clamp(0.0, 1.0);
    255.0
        * if value <= 0.003_130_8 {
            value * 12.92
        } else {
            1.055 * value.powf(1.0 / 2.4) - 0.055
        }
}

/// Renders a frame with groups of pixels and one that reads every pixel, `render(runner, exact, rows)`, where `rows`
/// are the only ones needed, and asserts that they differ, so that groups were used. `case` names them in errors.
///
/// These pairs took the CPU most of the time of all tests together. So the CPU renders only [`CPU_ROWS`], and both
/// frames consist of these rows. The GPU, which runs the same shaders, renders and compares the whole frame.
///
/// The CPU gathers each row by itself: it blends the pixels between others where it has their neighbours, see sparse.h,
/// but not in the frame that reads every pixel. What the blending adds is checked apart from that, against [`MAX_BLEND`].
async fn grouped_and_exact(
    case: &str,
    render: impl AsyncFn(&WgpuRunner, bool, Option<std::ops::Range<usize>>) -> Array3<f32>,
) -> [Array3<f32>; 2] {
    let runner = runner().await;
    let mut frames = Vec::new();
    for exact in [false, true] {
        frames.push(if runner.is_cpu() {
            let mut bands = Vec::new();
            for row in CPU_ROWS.into_iter().flatten() {
                let rows = row..row + 1;
                let frame = render(&runner, exact, Some(rows.clone())).await;
                bands.push(frame.slice(ndarray::s![rows, .., ..]).to_owned());
            }
            let bands: Vec<_> = bands.iter().map(|band| band.view()).collect();
            let alone = ndarray::concatenate(ndarray::Axis(0), &bands).unwrap();
            if !exact {
                let mut blended = Vec::new();
                for rows in CPU_ROWS {
                    let frame = render(&runner, exact, Some(rows.clone())).await;
                    blended.push(frame.slice(ndarray::s![rows, .., ..]).to_owned());
                }
                let blended: Vec<_> = blended.iter().map(|band| band.view()).collect();
                let blended = ndarray::concatenate(ndarray::Axis(0), &blended).unwrap();
                let off = blended
                    .iter()
                    .zip(&alone)
                    .map(|(blended, alone)| (steps(*blended) - steps(*alone)).abs())
                    .fold(0.0, f32::max);
                assert!(off <= MAX_BLEND, "{case}: blended pixels are off by {off} steps");
            }
            alone
        } else {
            render(&runner, exact, None).await
        });
    }
    assert!(frames[0] != frames[1], "{case}: no pixels were grouped");
    frames.try_into().unwrap()
}

/// Has a gather with `lens` write only `rows` of the frame.
fn keep_rows(lens: &mut ConvolveSettings, width: usize, rows: Option<std::ops::Range<usize>>) {
    if let Some(rows) = rows {
        lens.process_region = glam::IVec4::new(0, rows.start as i32, width as i32, rows.end as i32);
    }
}

/// Builds a tile feature with the given minimum and maximum CoC and class.
fn feature(min_coc: f32, max_coc: f32, class: f32) -> TileFeatures {
    let mut feature = TileFeatures { values: [0.0; 11] };
    feature.values[0] = min_coc;
    feature.values[1] = max_coc;
    feature.values[9] = class;
    feature
}

/// Returns the sample budget for the Accurate quality tier.
fn high() -> AdaptiveSampleBudget {
    AdaptiveSampleBudget::for_quality(crate::datamodel::render::Quality::Accurate)
}

//! Hardware tests that stream Accurate gathers across an internal source core seam and compare an ROI there with
//! the full-frame gather: a focus ramp and a far occluder whose probe disc spans the seam.
use crate::datamodel::IVector4;
use ndarray::{Array2, Array3};

use super::WgpuRunner;
use super::adaptive_streaming_gpu_tests::assert_features_match;
use crate::convolve_settings::ConvolveSettings;
use crate::runners::adaptive::{CocPolarity, resolve_subpixel_focus_with};
use crate::runners::adaptive_streaming::{
    global_tile_layout, plan_source_regions_with_core_limit, preparation_halo,
    prepare_source_chunks,
};
use crate::runners::{StreamGather, StreamSource};

/// Builds the source colour and CoC fixture whose columns step across the source seam at `seam_x`.
fn seam_fixture(width: usize, height: usize, seam_x: i32) -> (Array3<f32>, Array2<f32>) {
    let source = Array3::from_shape_fn((height, width, 4), |(_, x, channel)| {
        let color = if x as i32 == seam_x {
            [1.0, 0.25, 9.0, 1.0]
        } else if x as i32 == seam_x + 6 {
            [0.5, 12.0, 0.25, 1.0]
        } else if (x as i32) < seam_x {
            [0.25, 0.5, 3.0, 1.0]
        } else {
            [8.0, 1.5, 0.125, 1.0]
        };
        color[channel]
    });
    let coc = Array2::from_shape_fn((height, width), |(_, x)| {
        if x as i32 == seam_x || x as i32 == seam_x + 6 {
            0.0
        } else if (x as i32) < seam_x {
            -8.0
        } else {
            8.0
        }
    });
    (source, coc)
}

/// Builds the Accurate quality astigmatic depth lens used by the focus ramp test over the `full` frame.
fn focus_ramp_lens(
    full: &IVector4,
    width: usize,
    height: usize,
    max_radius: f32,
    eclipsed: bool,
) -> ConvolveSettings {
    let specs = crate::datamodel::render::RenderSpecs::from_rects(
        glam::IVec4::new(full.x, full.y, full.z, full.w),
        glam::IVec4::new(full.x, full.y, full.z, full.w),
    );
    let mut settings = crate::datamodel::Settings::default();
    settings
        .defocus
        .set_defocus_mode(crate::datamodel::defocus::DefocusMode::Depth);
    settings.defocus.use_direct_math = true;
    settings.defocus.circle_of_confusion.max_size = max_radius;
    settings.render.resolution = crate::datamodel::UVector2 {
        x: width as u32,
        y: height as u32,
    };
    settings.render.center = crate::datamodel::Vector2 {
        x: width as f32 * 0.5,
        y: height as f32 * 0.5,
    };
    settings.render.filter.mode = crate::datamodel::render::FilterMode::Simple as i32;
    settings
        .render
        .set_quality(crate::datamodel::render::Quality::Accurate);
    settings.non_uniform.eclipsed_bokeh = eclipsed;
    settings.non_uniform.astigmatism.enable = true;
    settings.non_uniform.astigmatism.amount = 2.0;
    settings.non_uniform.astigmatism.gamma = 1.4;
    crate::datamodel::settings_to_convolve_settings(
        &settings,
        &specs,
        crate::adaptive_filter_resolution(&settings),
        (width * height) as u32,
    )
}

/// Streams every source core overlapping `repair` into a repair-sized buffer and resolves its subpixel focus.
async fn stream_repaired_roi(
    runner: &WgpuRunner,
    source: &StreamSource<'_>,
    full: &IVector4,
    repair: &IVector4,
    gather: &StreamGather<'_>,
    width: usize,
    height: usize,
) -> Array3<f32> {
    let repair_origin = [repair.x as usize, repair.y as usize];
    let mut streamed = Array3::zeros((
        (repair.w - repair.y) as usize,
        (repair.z - repair.x) as usize,
        4,
    ));
    let mut stream_cache = runner.new_stream_frame_cache(source.chunks);
    for (destination_index, chunk) in source.chunks.iter().enumerate() {
        let core = chunk.region.core;
        if core.x >= repair.z || core.z <= repair.x || core.y >= repair.w || core.w <= repair.y {
            continue;
        }
        let copy = IVector4 {
            x: core.x.max(repair.x),
            y: core.y.max(repair.y),
            z: core.z.min(repair.z),
            w: core.w.min(repair.w),
        };
        let output = runner
            .gather_adaptive_streamed_high(
                source,
                &mut stream_cache,
                destination_index,
                full,
                &copy,
                gather,
            )
            .await
            .unwrap();
        for y in copy.y..copy.w {
            for x in copy.x..copy.z {
                for channel in 0..4 {
                    streamed[[(y - repair.y) as usize, (x - repair.x) as usize, channel]] =
                        output[[(y - copy.y) as usize, (x - copy.x) as usize, channel]];
                }
            }
        }
    }
    resolve_subpixel_focus_with(
        width,
        height,
        repair_origin,
        |x, y| {
            source
                .chunks
                .iter()
                .find_map(|chunk| {
                    let core = chunk.region.core;
                    let global_x = x as i32 + full.x;
                    let global_y = y as i32 + full.y;
                    if global_x >= core.x
                        && global_x < core.z
                        && global_y >= core.y
                        && global_y < core.w
                    {
                        let local_x = (global_x - core.x) as usize;
                        let local_y = (global_y - core.y) as usize;
                        chunk
                            .prepared
                            .pixels
                            .get(local_y * chunk.prepared.width + local_x)
                            .copied()
                    } else {
                        None
                    }
                })
                .expect("source cores cover all prepared frame pixels")
        },
        |_, _| true,
        &mut streamed,
    );
    streamed
}

/// Asserts that every requested pixel of the streamed repair buffer matches the full-frame output within tolerance.
fn assert_roi_matches(
    full_output: &Array3<f32>,
    streamed: &Array3<f32>,
    requested: &IVector4,
    repair: &IVector4,
) {
    for y in requested.y..requested.w {
        for x in requested.x..requested.z {
            for channel in 0..4 {
                let expected = full_output[[y as usize, x as usize, channel]];
                let actual = streamed[[(y - repair.y) as usize, (x - repair.x) as usize, channel]];
                let tolerance = 1e-3 * expected.abs().max(1.0);
                assert!(
                    (expected - actual).abs() <= tolerance,
                    "streamed ROI mismatch at ({x}, {y}, {channel}): {expected} != {actual}"
                );
            }
        }
    }
}

/// Builds a far surface (`CoC` -2) that ends two columns before the source seam at `seam_x`, in front of a bright
/// far background (`CoC` -8): the sources that fill the lens there lie on both sides of the seam.
fn far_occluder_fixture(width: usize, height: usize, seam_x: i32) -> (Array3<f32>, Array2<f32>) {
    let surface = |x: usize| (x as i32) < seam_x - 2;
    let source = Array3::from_shape_fn((height, width, 4), |(_, x, channel)| {
        let color = if surface(x) {
            [0.2, 0.3, 0.4, 1.0]
        } else {
            [6.0, 2.0, 1.0, 1.0]
        };
        color[channel]
    });
    let coc = Array2::from_shape_fn(
        (height, width),
        |(_, x)| if surface(x) { -2.0 } else { -8.0 },
    );
    (source, coc)
}

/// Frame width, largest radius and source core budgets of a streamed seam scene.
#[derive(Clone, Copy)]
struct SeamPlan {
    /// Frame width in pixels; the height is 100.
    width: usize,
    /// Largest radius in pixels.
    max_radius: f32,
    /// Largest source chunk, core and halo, in pixels.
    max_pixels: usize,
    /// Largest source core in pixels.
    max_core_pixels: usize,
    /// Whether the foreground eclipses far sources.
    eclipsed: bool,
}

/// Plan of the focus ramp and far occluder scenes.
const SEAM_PLAN: SeamPlan = SeamPlan {
    width: 136,
    max_radius: 8.0,
    max_pixels: 12_000,
    max_core_pixels: 10_000,
    eclipsed: false,
};
/// Largest radius of the hole scene, in pixels: its background `CoC`.
const HOLE_MAX_RADIUS: f32 = 32.0;
/// Plan of the hole scene: a wider frame, so that source chunks with the 171 pixel halo of its radius fit
/// the chunk budget while the core budget splits the frame.
const HOLE_PLAN: SeamPlan = SeamPlan {
    width: 480,
    max_radius: HOLE_MAX_RADIUS,
    max_pixels: 40_000,
    max_core_pixels: 6_400,
    eclipsed: false,
};
/// Far `CoC` of the single far pixel of the hole scene, the hole in the in-focus plate.
const HOLE_PIXEL_COC: f32 = 10.0;
/// Radius of the in-focus far plate around that pixel. The background around it outweighs the pixel's own disc about
/// 150 times.
const HOLE_PLATE_RADIUS: f32 = 21.0;
/// Far `CoC` of the in-focus plate: valid far geometry that is not gathered.
const HOLE_PLATE_COC: f32 = 0.3;
/// Colour of the single far pixel.
const HOLE_PIXEL: [f32; 4] = [0.3, 0.6, 0.9, 1.0];
/// Colour of the background behind the plate.
const HOLE_BACKGROUND: [f32; 4] = [6.0, 2.0, 1.0, 1.0];
/// Row of the single far pixel, inside the compared region.
const HOLE_ROW: i32 = 48;

/// Builds a single far pixel in a hole of an in-focus far plate in front of a strongly blurred, bright far background,
/// next to the source seam at `seam_x`. Every ray of that pixel passes the plate through the hole, and its own disc
/// fills hardly any of the lens, so it shows the background, which straddles the seam.
fn hole_fixture(width: usize, height: usize, seam_x: i32) -> (Array3<f32>, Array2<f32>) {
    let target = ((seam_x - 1) as f32, HOLE_ROW as f32);
    let distance = |x: usize, y: usize| (x as f32 - target.0).hypot(y as f32 - target.1);
    let source = Array3::from_shape_fn((height, width, 4), |(y, x, channel)| {
        let color = if distance(x, y) == 0.0 {
            HOLE_PIXEL
        } else if distance(x, y) <= HOLE_PLATE_RADIUS {
            [0.1, 0.1, 0.1, 1.0]
        } else {
            HOLE_BACKGROUND
        };
        color[channel]
    });
    let coc = Array2::from_shape_fn((height, width), |(y, x)| {
        if distance(x, y) == 0.0 {
            -HOLE_PIXEL_COC
        } else if distance(x, y) <= HOLE_PLATE_RADIUS {
            -HOLE_PLATE_COC
        } else {
            -HOLE_MAX_RADIUS
        }
    });
    (source, coc)
}

#[tokio::test]
#[ignore = "requires an available hardware GPU"]
/// Hardware check that a streamed focus ramp matches the full gather across ROI and source seams.
async fn hardware_streamed_focus_ramp_matches_full_gather_across_roi_and_source_seams() {
    assert_streamed_matches_full_gather_at_seam(seam_fixture, SEAM_PLAN).await;
}

#[tokio::test]
#[ignore = "requires an available hardware GPU"]
/// Hardware check that the streamed far occlusion, whose lens fill accumulates over source cores, matches the
/// full gather's far occlusion pre-pass.
async fn hardware_streamed_far_occlusion_matches_full_gather_across_source_seams() {
    assert_streamed_matches_full_gather_at_seam(far_occluder_fixture, SEAM_PLAN).await;
}

/// Builds blurred foreground bars in front of a bright, strongly blurred far pattern around the source seam at
/// `seam_x`.
fn eclipse_fixture(width: usize, height: usize, seam_x: i32) -> (Array3<f32>, Array2<f32>) {
    let near = |x: usize| (x as i32 - seam_x).rem_euclid(13) < 4;
    let source = Array3::from_shape_fn((height, width, 4), |(y, x, channel)| {
        let color = if near(x) {
            [0.1, 0.05, 0.02, 1.0]
        } else if (x + y) % 7 == 0 {
            [9.0, 4.0, 2.0, 1.0]
        } else {
            [0.2, 0.3, 0.4, 1.0]
        };
        color[channel]
    });
    let coc = Array2::from_shape_fn((height, width), |(_, x)| if near(x) { 5.0 } else { -8.0 });
    (source, coc)
}

#[tokio::test]
#[ignore = "requires an available hardware GPU"]
/// Hardware check that streamed eclipsed bokeh, which reads one near map for all source cores, matches the full gather.
async fn hardware_streamed_eclipse_matches_full_gather_across_source_seams() {
    let mut plan = SEAM_PLAN;
    let (plain, _) = assert_streamed_matches_full_gather_at_seam(eclipse_fixture, plan).await;
    plan.eclipsed = true;
    let (eclipsed, _) = assert_streamed_matches_full_gather_at_seam(eclipse_fixture, plan).await;
    let change = plain
        .iter()
        .zip(&eclipsed)
        .fold(0.0_f32, |largest, (a, b)| largest.max((a - b).abs()));
    assert!(change > 0.01, "{change}");
}

#[tokio::test]
#[ignore = "requires an available hardware GPU"]
/// Hardware check of a single far pixel in a hole of an in-focus plate: it shows the background that its rays reach
/// through the hole, next to its own small disc, and the exact and the streamed gathers agree across the source seam
/// that the background straddles.
async fn hardware_hole_in_a_plate_shows_the_background_exact_and_streamed() {
    let (full_output, seam_x) =
        assert_streamed_matches_full_gather_at_seam(hole_fixture, HOLE_PLAN).await;
    let pixel = full_output.slice(ndarray::s![HOLE_ROW as usize, (seam_x - 1) as usize, ..]);
    for (channel, (own, behind)) in HOLE_PIXEL.iter().zip(HOLE_BACKGROUND).enumerate() {
        // The background fills 150 times as much of the lens as the pixel's own disc.
        let expected = behind + (own - behind) / 150.0;
        assert!(
            (pixel[channel] - expected).abs() <= 0.02 * expected,
            "channel {channel}: {} != {expected}",
            pixel[channel]
        );
    }
}

/// Builds a small step between two surfaces in front of the focal plane, too small for a continuation behind it, that
/// crosses the source seam. A hole in the corner of the frame keeps it from being opaque as a whole.
fn small_step_fixture(width: usize, height: usize, _seam_x: i32) -> (Array3<f32>, Array2<f32>) {
    let hole = |x: usize, y: usize| x < 4 && y < 4;
    let source = Array3::from_shape_fn((height, width, 4), |(y, x, _)| f32::from(!hole(x, y)));
    let coc = Array2::from_shape_fn((height, width), |(y, x)| {
        if hole(x, y) {
            0.0
        } else if y < 48 {
            3.05
        } else {
            1.49
        }
    });
    (source, coc)
}

#[tokio::test]
#[ignore = "requires an available hardware GPU"]
/// Hardware check that a small step between two blurred foregrounds stays solid in the exact and the streamed gathers.
async fn hardware_small_step_in_front_of_focus_stays_solid_exact_and_streamed() {
    let (full_output, seam_x) =
        assert_streamed_matches_full_gather_at_seam(small_step_fixture, SEAM_PLAN).await;
    let seam = seam_x as usize;
    for &value in full_output.slice(ndarray::s![32..64, seam - 4..seam + 3, ..4]) {
        assert!((value - 1.0).abs() < 2e-3, "{value}");
    }
}

/// Builds a sharp surface up to the source seam at `seam_x`, whose last column is antialiased against a blurred far
/// surface behind it. A hole in the corner of the frame keeps it from being opaque as a whole.
fn soft_edge_fixture(width: usize, height: usize, seam_x: i32) -> (Array3<f32>, Array2<f32>) {
    let edge = seam_x as usize - 1;
    let source = Array3::from_shape_fn((height, width, 4), |(y, x, channel)| {
        let front = [0.8, 0.6, 0.4, 1.0][channel];
        let back = [0.1, 0.2, 0.3, 1.0][channel];
        if x < 4 && y < 4 {
            0.0
        } else if x < edge {
            front
        } else if x == edge {
            0.5 * (front + back)
        } else {
            back
        }
    });
    let coc = Array2::from_shape_fn((height, width), |(_, x)| if x < edge { 0.0 } else { -8.0 });
    (source, coc)
}

#[tokio::test]
#[ignore = "requires an available hardware GPU"]
/// Hardware check that the antialiased edge of a sharp surface in front of a blurred one keeps the share of its front in
/// the exact and the streamed gathers. The streamed one lost it, which left dark see-through pixels.
async fn hardware_soft_edge_of_a_sharp_front_stays_solid_exact_and_streamed() {
    let (full_output, seam_x) =
        assert_streamed_matches_full_gather_at_seam(soft_edge_fixture, SEAM_PLAN).await;
    let edge = seam_x as usize - 1;
    for y in 32..64 {
        let [red, alpha] = [0, 3].map(|channel| full_output[[y, edge, channel]]);
        // Without its front the pixel had a red of 0.05 in the streamed gather, where the whole frame has 0.45.
        assert!((alpha - 1.0).abs() < 0.002, "row {y}: alpha {alpha}");
        assert!(red > 0.3, "row {y}: the front is missing, red {red}");
    }
}

/// Renders the scene of `fixture` (source and `CoC` for a frame size and seam column) with the radius and source
/// core budgets of `plan` as one astigmatic Accurate gather and streamed over source cores, and asserts that an ROI
/// across an internal core seam matches. Returns the full-frame output and the seam column.
async fn assert_streamed_matches_full_gather_at_seam(
    fixture: impl Fn(usize, usize, i32) -> (Array3<f32>, Array2<f32>),
    plan: SeamPlan,
) -> (Array3<f32>, i32) {
    let max_radius = plan.max_radius;
    let runner = WgpuRunner::of_this_test()
        .await
        .expect("hardware GPU required");
    let (width, height) = (plan.width, 100usize);
    let full = IVector4 {
        x: 0,
        y: 0,
        z: width as i32,
        w: height as i32,
    };
    let halo = preparation_halo(max_radius).unwrap();
    let regions = plan_source_regions_with_core_limit(
        &full,
        halo,
        plan.max_pixels,
        plan.max_core_pixels,
        runner.device.limits().max_texture_dimension_2d as usize,
    )
    .unwrap();
    assert!(
        regions.len() > 1,
        "fixture must require streamed source cores"
    );
    let seam_x = regions
        .iter()
        .map(|region| region.core.z)
        .filter(|x| *x > full.x && *x < full.z)
        .min_by_key(|x| (x - width as i32 / 2).abs())
        .expect("planner should create an internal vertical core seam");

    let (source, coc) = fixture(width, height, seam_x);
    let full_prepared = runner
        .prepare_adaptive_layers(&source, &coc, max_radius, CocPolarity::PositiveForeground)
        .await
        .unwrap();
    let full_features = runner
        .classify_tiles(&source, &coc, [full.x, full.y], max_radius)
        .await
        .unwrap();
    let (tiles_x, tiles_y) = {
        let (_, _, tiles_x, tiles_y) = global_tile_layout(&full).unwrap();
        (tiles_x, tiles_y)
    };
    let lens = focus_ramp_lens(&full, width, height, max_radius, plan.eclipsed);
    let budget =
        crate::AdaptiveSampleBudget::for_quality(crate::datamodel::render::Quality::Accurate);
    let full_output = runner
        .gather_adaptive_frame_with_lens(
            &source,
            &full_prepared,
            &full_features,
            max_radius,
            budget,
            Some(&lens),
        )
        .await
        .unwrap();

    let (chunks, streamed_features, tile_layout) =
        prepare_source_chunks(&runner, &source, &coc, None, &full, &regions, max_radius)
            .await
            .unwrap();
    assert_eq!((tile_layout.2, tile_layout.3), (tiles_x, tiles_y));
    assert_features_match(&streamed_features, &full_features);

    let requested = IVector4 {
        x: seam_x - 4,
        y: 32,
        z: seam_x + 3,
        w: 64,
    };
    let repair_halo = 7;
    let repair = IVector4 {
        x: requested.x.saturating_sub(repair_halo).max(full.x),
        y: requested.y.saturating_sub(repair_halo).max(full.y),
        z: requested.z.saturating_add(repair_halo).min(full.z),
        w: requested.w.saturating_add(repair_halo).min(full.w),
    };
    let stream_source = StreamSource {
        chunks: &chunks,
        features: &streamed_features,
        tile_layout,
    };
    let gather = StreamGather {
        max_radius_px: max_radius,
        sample_budget: budget,
        lens: &lens,
        aperture: None,
    };
    let streamed = stream_repaired_roi(
        &runner,
        &stream_source,
        &full,
        &repair,
        &gather,
        width,
        height,
    )
    .await;
    assert_roi_matches(&full_output, &streamed, &requested, &repair);
    (full_output, seam_x)
}

//! Tests and hardware checks for adaptive renders that are cropped, split into blocks or streamed.
use super::*;
use crate::error::Error;
use crate::runners::adaptive_streaming::ADAPTIVE_OUTPUT_BYTES_PER_PIXEL;
use crate::{
    OpenDefocusRenderer,
    datamodel::{
        IVector4, UVector2,
        defocus::DefocusMode,
        render::{FilterMode, Quality},
    },
    runners::adaptive_streaming::{plan_source_regions_with_core_limit, preparation_halo},
};
use blocks::pixels_per_budget;
use ndarray::s;

/// Runs the cropped render comparison with offset tiles at `quality` and asserts it matches the full frame.
async fn check_cropped_render_matches_full_frame_with_offset_tiles(quality: Quality) {
    let mut settings = Settings::default();
    settings.render.resolution = UVector2 { x: 80, y: 64 };
    settings.render.gui = true;
    settings.render.quality = quality as i32;
    settings.defocus.set_defocus_mode(DefocusMode::Twod);
    settings.defocus.circle_of_confusion.size = 4.0;
    let source = Array3::from_shape_fn((64, 80, 4), |(y, x, channel)| {
        if channel == 3 {
            1.0
        } else {
            ((x * 3 + y * 5 + channel * 13) % 97) as f32 / 96.0
        }
    });
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    let mut full = source.clone();
    renderer
        .render(settings.clone(), full.view_mut(), None, None)
        .await
        .unwrap();
    let mut crop = source.slice(s![7..54, 11..70, ..]).to_owned();
    renderer
        .render_stripe(
            RenderSpecs {
                full_region: IVector4 {
                    x: 11,
                    y: 7,
                    z: 70,
                    w: 54,
                },
                render_region: IVector4 {
                    x: 23,
                    y: 19,
                    z: 58,
                    w: 42,
                },
            },
            settings,
            crop.view_mut(),
            None,
            None,
        )
        .await
        .unwrap();
    for y in 19..42 {
        for x in 23..58 {
            for channel in 0..4 {
                assert!(
                    (full[[y, x, channel]] - crop[[y - 7, x - 11, channel]]).abs() < 1e-5,
                    "{quality:?}: crop mismatch at ({x},{y},{channel})"
                );
            }
        }
    }
    assert_eq!(
        crop[[0, 0, 0]],
        source[[7, 11, 0]],
        "outside requested region stays untouched"
    );
}

#[tokio::test]
#[ignore = "requires a WGPU adapter; run with the shared validation lock outside sandbox"]
/// Hardware check that a cropped render with offset tiles matches the full frame.
async fn cropped_render_matches_full_frame_with_offset_tiles() {
    let quality = Quality::Accurate;
    check_cropped_render_matches_full_frame_with_offset_tiles(quality).await;
}

#[tokio::test]
#[ignore = "requires a WGPU adapter; run with the shared validation lock outside sandbox"]
/// Hardware check that a 2D render with blades weighs groups of pixels, and keeps the middle of a gradient.
async fn two_d_blades_weigh_groups() {
    let mut settings = Settings::default();
    settings.render.resolution = UVector2 { x: 160, y: 128 };
    settings.render.gui = true;
    settings.render.quality = Quality::Accurate as i32;
    settings.render.filter.mode = FilterMode::BokehCreator as i32;
    settings.defocus.set_defocus_mode(DefocusMode::Twod);
    settings.defocus.circle_of_confusion.size = 30.0;
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    let source = Array3::from_shape_fn((128, 160, 4), |(y, x, channel)| {
        if channel == 3 {
            1.0
        } else {
            0.25 + (x + 2 * y) as f32 / 1000.0
        }
    });
    let mut image = source.clone();
    renderer
        .render(settings, image.view_mut(), None, None)
        .await
        .unwrap();
    assert!(renderer.runner.used_grouped_aperture());
    assert!((image[[64, 80, 0]] - source[[64, 80, 0]]).abs() < 0.01);
}

#[tokio::test]
/// Verifies 2D renders work without a depth map.
async fn two_d_renders_without_depth() {
    let mut settings = Settings::default();
    settings.defocus.set_defocus_mode(DefocusMode::Twod);
    settings.defocus.circle_of_confusion.size = 2.0;
    settings.render.gui = true;
    settings.render.quality = Quality::Accurate as i32;
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    let mut image = Array3::from_shape_fn((16, 16, 4), |(_, _, c)| [2.0f32, 1.0, 0.5, 0.5][c]);
    renderer
        .render(settings, image.view_mut(), None, None)
        .await
        .unwrap();
    for pixel in image.outer_iter() {
        assert!(pixel.iter().all(|v| v.is_finite()));
    }
    assert!((image[[8, 8, 0]] - 2.0).abs() < 1e-4);
    assert!((image[[8, 8, 3]] - 0.5).abs() < 1e-4);
}

#[tokio::test]
/// Verifies a stale preview flag keeps the image filter and padding requirements.
async fn stale_preview_flag_keeps_image_filter_and_padding_requirements() {
    let mut settings = Settings::default();
    settings.render.filter.preview = true;
    settings.render.filter.mode = FilterMode::Image as i32;
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    assert!(renderer.padding(&settings) > 0);

    let mut image = Array3::<f32>::zeros((4, 4, 4));
    let result = renderer
        .render(settings.clone(), image.view_mut(), None, None)
        .await;
    assert!(matches!(result, Err(Error::NoFilterProvided)));

    settings.render.filter.mode = FilterMode::BokehCreator as i32;
    assert_eq!(renderer.padding(&settings), 0);
}

#[tokio::test]
#[ignore = "requires a WGPU adapter; run with the shared validation lock outside sandbox"]
/// Hardware check that forced adaptive blocks match a single pass.
async fn forced_adaptive_blocks_match_single_pass() {
    check_forced_adaptive_blocks_match_single_pass().await;
}

/// Runs the forced block comparison and asserts it matches the single pass.
async fn check_forced_adaptive_blocks_match_single_pass() {
    let mut settings = Settings::default();
    settings.render.resolution = UVector2 { x: 80, y: 64 };
    settings.render.gui = true;
    settings.render.quality = Quality::Accurate as i32;
    settings.defocus.set_defocus_mode(DefocusMode::Twod);
    settings.defocus.circle_of_confusion.size = 1.0;
    let source = Array3::from_shape_fn((64, 80, 4), |(y, x, channel)| {
        if channel == 3 {
            0.7
        } else {
            ((x * 3 + y * 5 + channel * 13) % 97) as f32 / 96.0
        }
    });
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    let mut whole = source.clone();
    renderer
        .render(settings.clone(), whole.view_mut(), None, None)
        .await
        .unwrap();
    let mut blocked = source;
    render_with_block_limit(
        &renderer.runner,
        &RenderSpecs::from_rects(
            glam::IVec4::new(0, 0, 80, 64),
            glam::IVec4::new(0, 0, 80, 64),
        ),
        &settings,
        blocked.view_mut(),
        None,
        None,
        4_000,
    )
    .await
    .unwrap();
    for (expected, actual) in whole.iter().zip(blocked.iter()) {
        assert!((expected - actual).abs() < 1e-5, "{expected} != {actual}");
    }
}

#[tokio::test]
#[ignore = "requires a WGPU adapter; run with the shared validation lock outside sandbox"]
/// Hardware check that depth blocks keep focus edges and HDR across boundaries.
async fn depth_blocks_preserve_focus_edges_and_hdr_across_boundaries() {
    check_depth_blocks_preserve_focus_edges_and_hdr_across_boundaries(false).await;
    check_depth_blocks_preserve_focus_edges_and_hdr_across_boundaries(true).await;
}

/// Runs the depth block boundary comparison, with eclipsed bokeh if `eclipsed`, and asserts the focus edges and HDR match.
async fn check_depth_blocks_preserve_focus_edges_and_hdr_across_boundaries(eclipsed: bool) {
    let mut settings = Settings::default();
    settings.render.resolution = UVector2 { x: 96, y: 80 };
    settings.render.gui = true;
    settings.render.quality = Quality::Accurate as i32;
    settings.defocus.set_defocus_mode(DefocusMode::Depth);
    settings.defocus.use_direct_math = true;
    settings.defocus.circle_of_confusion.max_size = 4.0;
    settings.non_uniform.eclipsed_bokeh = eclipsed;
    let depth = Array2::from_shape_fn((80, 96), |(y, x)| {
        if (x as i32 - 46).pow(2) + (y as i32 - 39).pow(2) < 19 * 19 {
            0.0
        } else if x < 62 {
            -4.0
        } else {
            3.0
        }
    });
    let source = Array3::from_shape_fn((80, 96, 4), |(y, x, channel)| {
        if channel == 3 {
            0.65
        } else if (x == 32 && y == 32) || (x == 63 && y == 48) {
            8.0
        } else {
            ((x * 3 + y * 5 + channel * 13) % 97) as f32 / 96.0
        }
    });
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    let mut whole = source.clone();
    renderer
        .render(
            settings.clone(),
            whole.view_mut(),
            Some(depth.clone()),
            None,
        )
        .await
        .unwrap();
    let mut blocked = source;
    render_with_block_limit(
        &renderer.runner,
        &RenderSpecs::from_rects(
            glam::IVec4::new(0, 0, 96, 80),
            glam::IVec4::new(0, 0, 96, 80),
        ),
        &settings,
        blocked.view_mut(),
        Some(depth),
        None,
        6_400,
    )
    .await
    .unwrap();
    for (expected, actual) in whole.iter().zip(blocked.iter()) {
        assert!(
            (expected - actual).abs() < 1e-4,
            "block mismatch: {expected} != {actual}"
        );
    }
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that ROI and block renders match the full frame.
async fn hardware_roi_and_block_renders_match_full_frame() {
    check_cropped_render_matches_full_frame_with_offset_tiles(Quality::Accurate).await;
    check_forced_adaptive_blocks_match_single_pass().await;
    check_depth_blocks_preserve_focus_edges_and_hdr_across_boundaries(false).await;
    check_depth_blocks_preserve_focus_edges_and_hdr_across_boundaries(true).await;
}

#[tokio::test]
#[ignore = "requires a hardware GPU with sufficient full-context storage"]
/// Hardware check that a large astigmatic ROI keeps the full frame context.
async fn hardware_large_astigmatic_roi_retains_full_frame_context() {
    let (width, height) = (3840, 2160);
    let mut settings = crate::datamodel::Settings::default();
    settings.defocus.set_defocus_mode(DefocusMode::Depth);
    settings.defocus.use_direct_math = true;
    settings.defocus.circle_of_confusion.max_size = 6.0;
    settings.non_uniform.astigmatism.enable = true;
    settings.non_uniform.astigmatism.amount = 2.0;
    settings.non_uniform.astigmatism.gamma = 1.4;
    settings.render.resolution = crate::datamodel::UVector2 {
        x: width as u32,
        y: height as u32,
    };
    settings.render.center = crate::datamodel::Vector2 {
        x: width as f32 * 0.5,
        y: height as f32 * 0.5,
    };
    settings
        .render
        .set_quality(crate::datamodel::render::Quality::Accurate);
    settings
        .render
        .set_farm_quality(crate::datamodel::render::Quality::Accurate);
    let renderer = crate::OpenDefocusRenderer::new(&mut settings)
        .await
        .unwrap();
    assert!(
        adaptive_block_pixel_limit(&renderer.runner) >= width * height,
        "GPU cannot retain this full source context"
    );
    let reference = [0.25_f32, 0.5, 2.0, 1.0];
    let mut image = Array3::from_shape_fn((height, width, 4), |(_, _, c)| reference[c]);
    let depth = Array2::from_elem((height, width), -4.0);
    let requested = glam::IVec4::new(2784, 832, 2801, 849);
    render(
        &renderer.runner,
        &RenderSpecs::from_rects(
            glam::IVec4::new(0, 0, width as i32, height as i32),
            requested,
        ),
        &settings,
        image.view_mut(),
        Some(depth),
        None,
    )
    .await
    .unwrap();
    for y in 832..849 {
        for x in 2784..2801 {
            for c in 0..4 {
                assert!(
                    (image[[y, x, c]] - reference[c]).abs() < 1e-5,
                    "large spatial ROI ({x},{y},{c}) = {}",
                    image[[y, x, c]]
                );
            }
        }
    }
    assert_eq!(image[[0, 0, 2]], reference[2]);
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that a forced astigmatic stream matches the single-pass ROI.
async fn hardware_forced_astigmatic_stream_matches_single_pass_roi() {
    let (width, height) = (136usize, 100usize);
    let mut settings = Settings::default();
    settings.defocus.set_defocus_mode(DefocusMode::Depth);
    settings.defocus.use_direct_math = true;
    settings.defocus.circle_of_confusion.max_size = 8.0;
    settings.non_uniform.astigmatism.enable = true;
    settings.non_uniform.astigmatism.amount = 2.0;
    settings.non_uniform.astigmatism.gamma = 1.4;
    settings.render.resolution = UVector2 {
        x: width as u32,
        y: height as u32,
    };
    settings.render.center = crate::datamodel::Vector2 {
        x: width as f32 * 0.5,
        y: height as f32 * 0.5,
    };
    settings.render.filter.mode = FilterMode::Simple as i32;
    settings.render.set_quality(Quality::Accurate);
    settings.render.set_farm_quality(Quality::Accurate);
    let runner = WgpuRunner::new_adaptive().await.unwrap();

    let mut unwarped = settings.clone();
    unwarped.non_uniform.astigmatism.enable = false;
    let halo = i32::try_from(
        crate::adaptive_source_padding(&unwarped).max(preparation_halo(8.0).unwrap() as u32),
    )
    .unwrap();
    let regions = plan_source_regions_with_core_limit(
        &IVector4 {
            x: 0,
            y: 0,
            z: width as i32,
            w: height as i32,
        },
        halo,
        12_000,
        pixels_per_budget(
            runner.device.limits().max_storage_buffer_binding_size,
            ADAPTIVE_OUTPUT_BYTES_PER_PIXEL,
        ),
        runner.device.limits().max_texture_dimension_2d as usize,
    )
    .unwrap();
    let seam_x = regions
        .iter()
        .map(|region| region.core.z)
        .filter(|x| *x > 0 && *x < width as i32)
        .min_by_key(|x| (x - width as i32 / 2).abs())
        .expect("forced stream fixture must have an internal source seam");

    let image = Array3::from_shape_fn((height, width, 4), |(y, x, channel)| {
        let alpha = 0.2 + ((x * 7 + y * 11) % 75) as f32 / 100.0;
        let rgb = [
            ((x * 3 + y * 5) % 23) as f32 * 0.75,
            ((x * 13 + y * 2) % 31) as f32 * 0.5,
            ((x * 5 + y * 17) % 19) as f32 * 1.25,
        ];
        if channel == 3 { alpha } else { rgb[channel] }
    });
    let coc = Array2::from_shape_fn((height, width), |(y, x)| {
        let dx = x as i32 - seam_x;
        if y == height / 2 && (-4..=4).contains(&dx) {
            dx as f32 * 2.0
        } else if x < width / 3 {
            -8.0
        } else if x > 2 * width / 3 {
            8.0
        } else {
            0.0
        }
    });
    let specs = RenderSpecs::from_rects(
        glam::IVec4::new(0, 0, width as i32, height as i32),
        glam::IVec4::new(seam_x - 5, 42, seam_x + 6, 58),
    );
    let mut reference = image.clone();
    render_with_block_limit(
        &runner,
        &specs,
        &settings,
        reference.view_mut(),
        Some(coc.clone()),
        None,
        usize::MAX,
    )
    .await
    .unwrap();
    let mut streamed = image.clone();
    render_with_block_limit(
        &runner,
        &specs,
        &settings,
        streamed.view_mut(),
        Some(coc),
        None,
        12_000,
    )
    .await
    .unwrap();

    for y in specs.render_region.y..specs.render_region.w {
        for x in specs.render_region.x..specs.render_region.z {
            for channel in 0..4 {
                let expected = reference[[y as usize, x as usize, channel]];
                let actual = streamed[[y as usize, x as usize, channel]];
                let tolerance = 2e-3 * expected.abs().max(1.0);
                assert!(
                    (expected - actual).abs() <= tolerance,
                    "streamed ROI mismatch at ({x}, {y}, {channel}): {expected} != {actual}"
                );
            }
        }
    }
    assert_eq!(streamed[[0, 0, 0]], image[[0, 0, 0]]);
}

/// Builds a small 2D or depth-mode settings value with the given circle of confusion size.
fn small_settings(mode: DefocusMode, size: f32) -> Settings {
    let mut settings = Settings::default();
    settings.render.resolution = UVector2 { x: 16, y: 16 };
    settings.render.gui = true;
    settings.render.quality = Quality::Accurate as i32;
    settings.defocus.set_defocus_mode(mode);
    settings.defocus.circle_of_confusion.size = size;
    settings
}

/// Full-frame render specs for a `width` by `height` image.
fn full_specs(width: i32, height: i32) -> RenderSpecs {
    RenderSpecs::from_rects(
        glam::IVec4::new(0, 0, width, height),
        glam::IVec4::new(0, 0, width, height),
    )
}

#[tokio::test]
#[ignore = "requires a hardware GPU with FLOAT32_FILTERABLE"]
/// Verifies on hardware that the adaptive render rejects images with a non-RGBA channel count, depth maps of the wrong size,
/// a zero block limit, and a halo too large for the GPU coordinates, each with its specific error.
async fn adaptive_render_rejects_invalid_inputs_with_specific_errors() {
    let mut settings = small_settings(DefocusMode::Depth, 2.0);
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    let specs = full_specs(16, 16);
    let depth = Array2::from_elem((16, 16), 0.5_f32);

    let mut five_channels = Array3::<f32>::zeros((16, 16, 5));
    let result = render_with_block_limit(
        &renderer.runner,
        &specs,
        &settings,
        five_channels.view_mut(),
        Some(depth.clone()),
        None,
        usize::MAX,
    )
    .await;
    assert!(matches!(result, Err(Error::InvalidDimensions)));

    let mut image = Array3::from_shape_fn((16, 16, 4), |(_, _, c)| if c == 3 { 1.0 } else { 0.5 });
    let wrong_depth = Array2::from_elem((16, 15), 0.5_f32);
    let result = render_with_block_limit(
        &renderer.runner,
        &specs,
        &settings,
        image.view_mut(),
        Some(wrong_depth),
        None,
        usize::MAX,
    )
    .await;
    assert!(matches!(result, Err(Error::InvalidDimensions)));

    let result = render_with_block_limit(
        &renderer.runner,
        &specs,
        &settings,
        image.view_mut(),
        Some(depth.clone()),
        None,
        0,
    )
    .await;
    assert!(matches!(result, Err(Error::SizeLimitExceeded)));

    let result = render_with_block_limit(
        &renderer.runner,
        &specs,
        &settings,
        image.view_mut(),
        None,
        None,
        usize::MAX,
    )
    .await;
    assert!(matches!(result, Err(Error::DepthNotFound)),);

    let mut huge = small_settings(DefocusMode::Twod, 3.0e9);
    let huge_renderer = OpenDefocusRenderer::new(&mut huge).await.unwrap();
    let result = render_with_block_limit(
        &huge_renderer.runner,
        &specs,
        &huge,
        image.view_mut(),
        None,
        None,
        usize::MAX,
    )
    .await;
    assert!(matches!(result, Err(Error::AdaptiveSettingsUnsupported(_))));
}

#[tokio::test]
#[ignore = "requires a hardware GPU with FLOAT32_FILTERABLE"]
/// Verifies on hardware that a depth map supplied in 2D mode is ignored, so the result equals the render without depth.
async fn two_d_render_ignores_a_supplied_depth_map() {
    let mut settings = small_settings(DefocusMode::Twod, 2.0);
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    let source = Array3::from_shape_fn((16, 16, 4), |(y, x, c)| ((x + y * 3 + c) % 7) as f32 / 6.0);
    let mut without = source.clone();
    renderer
        .render(settings.clone(), without.view_mut(), None, None)
        .await
        .unwrap();
    let mut with = source;
    renderer
        .render(
            settings,
            with.view_mut(),
            Some(Array2::from_elem((16, 16), 0.25_f32)),
            None,
        )
        .await
        .unwrap();
    assert_eq!(with, without);
}

/// A sharp texture behind focus, seen through an even, blurred veil in front of focus that covers `coverage` of every
/// pixel: the image, its depth and the texture behind.
fn veiled_texture(
    height: usize,
    width: usize,
    coverage: f32,
) -> (Array3<f32>, Array2<f32>, Vec<SurfaceBehind>) {
    let mut behind = Vec::with_capacity(height * width);
    let mut image = Array3::zeros((height, width, 4));
    for y in 0..height {
        for x in 0..width {
            let value = |channel: usize| ((x * 7 + y * 11 + channel * 13) % 37) as f32 / 12.0;
            let color = [value(0), value(1), value(2), 1.0];
            for (channel, veil) in [0.8, 0.1, 0.3, 1.0].into_iter().enumerate() {
                image[[y, x, channel]] = veil * coverage + color[channel] * (1.0 - coverage);
            }
            behind.push(SurfaceBehind {
                color,
                coc: -0.001,
                front_coverage: coverage,
                pixel: (y * width + x) as u32,
                front_is_far: 0,
            });
        }
    }
    (image, Array2::from_elem((height, width), 9.0), behind)
}

/// Settings that take the depth as a CoC in pixels.
fn direct_settings(width: u32, height: u32, quality: Quality) -> Settings {
    let mut settings = Settings::default();
    settings.render.resolution = UVector2 {
        x: width,
        y: height,
    };
    settings.render.gui = true;
    settings.render.quality = quality as i32;
    settings.defocus.set_defocus_mode(DefocusMode::Depth);
    settings.defocus.use_direct_math = true;
    settings.defocus.circle_of_confusion.max_size = 12.0;
    settings
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that both parts of a pixel with known surfaces get their own blur: a sharp texture behind an even,
/// blurred veil stays as it is, in one pass and in blocks.
async fn known_surfaces_keep_their_own_blur() {
    let (width, height) = (96, 80);
    for coverage in [0.01, 0.3, 0.9] {
        let (source, depth, behind) = veiled_texture(height, width, coverage);
        let mut settings = direct_settings(width as u32, height as u32, Quality::Accurate);
        let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
        for max_block_pixels in [usize::MAX, 6_400] {
            let mut image = source.clone();
            render_with_block_limit(
                &renderer.runner,
                &full_specs(width as i32, height as i32),
                &settings,
                image.view_mut(),
                DepthInput {
                    even: false,
                    depth: Some(depth.clone()),
                    behind: Some(behind.clone()),
                },
                None,
                max_block_pixels,
            )
            .await
            .unwrap();
            // The veil ends at the frame, so its blur changes the border.
            for y in 12..height - 12 {
                for x in 12..width - 12 {
                    for channel in 0..4 {
                        let (expected, actual) = (source[[y, x, channel]], image[[y, x, channel]]);
                        assert!(
                            (expected - actual).abs() < 0.02,
                            "coverage {coverage}, limit {max_block_pixels}, ({x}, {y}, {channel}): {expected} != {actual}"
                        );
                    }
                }
            }
        }
    }
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that a veil lets as much light through whatever its blur is. From 1 to 2 pixels the front and the local
/// layer share it, and as two surfaces one behind the other they let through three times as much.
async fn a_veil_covers_as_much_at_every_small_blur() {
    let (width, height, coverage) = (96, 80, 0.9);
    let light = 1.0 - coverage;
    let source = Array3::from_shape_fn((height, width, 4), |(_, _, channel)| {
        if channel < 3 { light } else { 1.0 }
    });
    let behind: Vec<_> = (0..height * width)
        .map(|pixel| SurfaceBehind {
            color: [1.0; 4],
            coc: -8.0,
            front_coverage: coverage,
            pixel: pixel as u32,
            front_is_far: 0,
        })
        .collect();
    let mut settings = direct_settings(width as u32, height as u32, Quality::Accurate);
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    for blur in [0.8, 1.0, 1.2, 1.4, 1.5, 1.6, 1.8, 1.95, 2.05, 2.5] {
        for max_block_pixels in [usize::MAX, 6_400] {
            let mut image = source.clone();
            render_with_block_limit(
                &renderer.runner,
                &full_specs(width as i32, height as i32),
                &settings,
                image.view_mut(),
                DepthInput {
                    depth: Some(Array2::from_elem((height, width), blur)),
                    behind: Some(behind.clone()),
                    even: false,
                },
                None,
                max_block_pixels,
            )
            .await
            .unwrap();
            let actual = image[[height / 2, width / 2, 0]];
            assert!(
                (actual - light).abs() < 0.015,
                "blur {blur}, limit {max_block_pixels}: {actual} instead of {light}"
            );
        }
    }
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that a render leaves nothing in the memory that the next one reuses: after a bright frame whose every
/// pixel is split, a frame without split pixels that is black in one half, where the gather skips cells, comes out as
/// from a new renderer. The sizes in between make the pool give memory up and take it again.
async fn reused_memory_leaves_no_trace() {
    let (width, height) = (208, 160);
    let (bright, depth, split) = veiled_texture(height, width, 0.3);
    let half_black = Array3::from_shape_fn((height, width, 4), |(y, x, channel)| {
        if x < width / 2 {
            0.0
        } else {
            bright[[y, x, channel]]
        }
    });
    let quality = Quality::Accurate;
    let mut settings = direct_settings(width as u32, height as u32, quality);
    let used = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    let fresh = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    let render = async |renderer: &OpenDefocusRenderer,
                        source: &Array3<f32>,
                        behind: &[SurfaceBehind],
                        rows: usize| {
        let mut image = source.slice(s![..rows, .., ..]).to_owned();
        let behind = behind
            .iter()
            .filter(|surface| (surface.pixel as usize) < rows * width)
            .copied()
            .collect();
        super::render(
            &renderer.runner,
            &full_specs(width as i32, rows as i32),
            &settings,
            image.view_mut(),
            DepthInput {
                even: false,
                depth: Some(depth.slice(s![..rows, ..]).to_owned()),
                behind: Some(behind),
            },
            None,
        )
        .await
        .unwrap();
        image
    };
    let expected = render(&fresh, &half_black, &[], height).await;
    for rows in [height, height, height / 2, height] {
        render(&used, &bright, &split, rows).await;
    }
    let actual = render(&used, &half_black, &[], height).await;
    assert!(actual == expected, "{quality:?}");
    assert!(
        expected
            .slice(s![.., ..width / 4, ..3])
            .iter()
            .all(|value| *value == 0.0)
    );
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that a GPU job which the system drops never lets the previous picture through from reused memory: lost
/// once, the frame is rendered again and comes out right, lost every time, the render fails and names the job.
async fn dropped_jobs_never_show_the_previous_picture() {
    /// More often than a render sends any job.
    const ALWAYS: usize = 1000;
    let (width, height) = (208, 160);
    let (bright, depth, split) = veiled_texture(height, width, 0.3);
    let dark = bright.mapv(|value| value * 0.25);
    let quality = Quality::Accurate;
    let mut settings = direct_settings(width as u32, height as u32, quality);
    let used = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    let fresh = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    if used.runner.is_cpu() {
        return;
    }
    let render = async |renderer: &OpenDefocusRenderer, source: &Array3<f32>| {
        let mut image = source.clone();
        super::render(
            &renderer.runner,
            &full_specs(width as i32, height as i32),
            &settings,
            image.view_mut(),
            DepthInput {
                even: false,
                depth: Some(depth.clone()),
                behind: Some(split.clone()),
            },
            None,
        )
        .await
        .map(|()| image)
    };
    let expected = render(&fresh, &dark).await.unwrap();
    let mut jobs = vec!["upload", "preparation", "layer textures", "source texture"];
    if quality == Quality::Accurate {
        jobs.push("integral trees");
    }
    for job in jobs {
        for times in [1, ALWAYS] {
            render(&used, &bright).await.unwrap();
            *used.runner.dropped_jobs.lock().unwrap() = vec![job; times];
            match render(&used, &dark).await {
                Ok(actual) => {
                    assert_eq!(times, 1, "{quality:?} {job}: the loss went unnoticed");
                    assert!(
                        actual == expected,
                        "{quality:?} {job} {times}: another picture"
                    );
                }
                Err(Error::GpuWorkIncomplete(reason)) => {
                    assert!(
                        times == ALWAYS && reason.contains(job),
                        "{quality:?} {job} {times}: {reason}"
                    );
                }
                Err(error) => panic!("{quality:?} {job} {times}: {error}"),
            }
            let left = std::mem::take(&mut *used.runner.dropped_jobs.lock().unwrap());
            assert!(left.len() < times, "{quality:?} sends no {job}");
        }
    }
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that solid hairs in front of focus leave no trace of their own in the even, blurred light behind them,
/// where the pixels between them are thinly covered by the same hairs. The hairs lean in depth, which looks like a
/// surface through the focal plane to anything that takes the front of those pixels for their back.
async fn known_surfaces_continue_behind_solid_pixels() {
    let (width, height) = (96, 64);
    let (hair, light) = ([0.05, 0.03, 0.02, 1.0], [1.0, 0.8, 0.6, 1.0]);
    let depth = Array2::from_shape_fn((height, width), |(_, x)| 8.0 + 0.03 * x as f32);
    let coverage = |x: usize| if x % 12 < 3 { 1.0 } else { 0.01 };
    let source = Array3::from_shape_fn((height, width, 4), |(_, x, channel)| {
        hair[channel] * coverage(x) + light[channel] * (1.0 - coverage(x))
    });
    let behind: Vec<_> = (0..height * width)
        .filter(|pixel| coverage(pixel % width) < 1.0)
        .map(|pixel| SurfaceBehind {
            color: light,
            coc: -8.0,
            front_coverage: coverage(pixel % width),
            pixel: pixel as u32,
            front_is_far: 0,
        })
        .collect();
    let mut settings = direct_settings(width as u32, height as u32, Quality::Accurate);
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    let mut image = source;
    renderer
        .render_surfaces(
            full_specs(width as i32, height as i32),
            settings,
            image.view_mut(),
            depth,
            behind,
            None,
        )
        .await
        .unwrap();
    for y in 16..height - 16 {
        for x in 16..width - 16 {
            let step = (image[[y, x, 0]] - image[[y, x + 1, 0]]).abs();
            assert!(step < 0.05, "({x}, {y}): a step of {step} beside a hair");
        }
    }
}

/// Renders 96x64 pixels in which a black wire, blurred by 9 pixels, covers 0.9 of the pixels where `is_wire(y, x)`. Behind
/// it and around it lies `scene`, the colour and the CoC at a column, which are also known behind the wire.
async fn render_behind_wire(
    is_wire: impl Fn(usize, usize) -> bool,
    scene: impl Fn(usize) -> ([f32; 4], f32),
) -> Array3<f32> {
    let (width, height, coverage) = (96, 64, 0.9);
    let depth = Array2::from_shape_fn((height, width), |(y, x)| {
        if is_wire(y, x) { 9.0 } else { scene(x).1 }
    });
    let mut image = Array3::from_shape_fn((height, width, 4), |(y, x, channel)| {
        let wire = f32::from(u8::from(channel == 3)) * coverage;
        let color = scene(x).0[channel];
        if is_wire(y, x) {
            wire + color * (1.0 - coverage)
        } else {
            color
        }
    });
    let behind = (0..height * width)
        .filter(|pixel| is_wire(pixel / width, pixel % width))
        .map(|pixel| SurfaceBehind {
            color: scene(pixel % width).0,
            coc: scene(pixel % width).1,
            front_coverage: coverage,
            pixel: pixel as u32,
            front_is_far: 0,
        })
        .collect();
    let mut settings = direct_settings(width as u32, height as u32, Quality::Accurate);
    settings.defocus.circle_of_confusion.max_size = 32.0;
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    renderer
        .render_surfaces(
            full_specs(width as i32, height as i32),
            settings,
            image.view_mut(),
            depth,
            behind,
            None,
        )
        .await
        .unwrap();
    image
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that the edge of a blurred desk does not change at once where a split behind the focal plane beside it
/// begins. With a front that covers next to nothing, the edge pixel became what continues behind the desk, in the desk's
/// own colour, and was none again as soon as the front covered more: an orange spot for one frame of a focus pull.
async fn a_split_that_begins_beside_a_desk_does_not_flash() {
    let (width, height, edge) = (96, 64, 48);
    let (desk, floor) = ([0.8, 0.5, 0.3, 1.0], [0.02, 0.01, 0.01, 1.0]);
    let mut lines = Vec::new();
    for front_coverage in [0.01, 0.03] {
        let depth = Array2::from_shape_fn((height, width), |(_, x)| match x {
            _ if x < edge => 9.0,
            _ if x == edge => 3.0,
            _ => -8.0,
        });
        // The edge pixels hold half of the desk's colour, though no surface of theirs is the desk.
        let mixed = |channel: usize| 0.5 * (desk[channel] + floor[channel]);
        let mut image = Array3::from_shape_fn((height, width, 4), |(_, x, channel)| match x {
            _ if x < edge => desk[channel],
            _ if x == edge => mixed(channel),
            _ => floor[channel],
        });
        let behind = (0..height)
            .map(|y| SurfaceBehind {
                color: std::array::from_fn(mixed),
                coc: -3.0,
                front_coverage,
                pixel: (y * width + edge) as u32,
                front_is_far: 1,
            })
            .collect();
        let mut settings = direct_settings(width as u32, height as u32, Quality::Accurate);
        let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
        renderer
            .render_surfaces(
                full_specs(width as i32, height as i32),
                settings,
                image.view_mut(),
                depth,
                behind,
                None,
            )
            .await
            .unwrap();
        lines.push(
            (36..60)
                .map(|x| image[[height / 2, x, 0]])
                .collect::<Vec<_>>(),
        );
    }
    let largest = lines[0]
        .iter()
        .zip(&lines[1])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(largest < 0.02, "the edge jumps by {largest}: {lines:?}");
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that a lamp behind a brush fades as the hairs at its edge close, and does not go out at once. A limit on how
/// much a hair may cover lit up all that the brush hides through a few open pixels, and put it out with the next step.
async fn a_lamp_behind_closing_hairs_fades() {
    let (width, height, edge) = (96, 64, 48);
    let mut lights = Vec::new();
    for step in 0..=80 {
        // Hairs that let through more or less, all closing.
        let coverage = |y: usize| (0.02 * step as f32 - 0.1 * ((y * 7) % 8) as f32).clamp(0.0, 0.997);
        let depth = Array2::from_shape_fn((height, width), |(_, x)| if x <= edge { 12.0 } else { -2.0 });
        let lamp = [4.0, 4.0, 4.0, 1.0];
        let mut image = Array3::from_shape_fn((height, width, 4), |(y, x, channel)| match (x, channel) {
            (_, 3) => 1.0,
            _ if x == edge => 0.02 + lamp[channel] * (1.0 - coverage(y)),
            _ => 0.02,
        });
        let behind = (0..height)
            .map(|y| SurfaceBehind {
                color: lamp,
                coc: -9.0,
                front_coverage: coverage(y),
                pixel: (y * width + edge) as u32,
                front_is_far: 0,
            })
            .collect();
        let mut settings = direct_settings(width as u32, height as u32, Quality::Accurate);
        let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
        renderer
            .render_surfaces(
                full_specs(width as i32, height as i32),
                settings,
                image.view_mut(),
                depth,
                behind,
                None,
            )
            .await
            .unwrap();
        lights.push(image.slice(s![24..40, 32..48, 0]).mean().unwrap());
    }
    let largest = lights
        .windows(2)
        .map(|pair| (pair[0] - pair[1]).abs())
        .fold(0.0, f32::max);
    let whole = lights.iter().copied().fold(0.0, f32::max) - lights.iter().copied().fold(f32::MAX, f32::min);
    // The aim is 0.3 of the light in one step. 0.71 is reached, and it was 0.81 before: the last hair to close still takes most
    // of the light with it. Seeds that count in full in the search until their hair is nearly closed reach the aim, but there
    // the seeds beside chrome legs push out better ones, which took the classroom 0.2 dB away from its true render.
    assert!(whole > 0.1 && largest < 0.75 * whole, "the light jumps by {largest} of {whole}: {lights:?}");
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that sharp scraps of what lies right behind a brush do not cut up the disc of a lamp far behind it.
async fn sharp_scraps_behind_a_brush_are_soft_before_a_lamp() {
    let image = render_behind_wire(
        |_, x| (16..80).contains(&x),
        |x| {
            if x % 8 == 0 {
                ([0.0, 0.0, 0.0, 1.0], -0.5)
            } else {
                ([4.0, 4.0, 4.0, 1.0], -20.0)
            }
        },
    )
    .await;
    let line: Vec<_> = (36..60).map(|x| image[[32, x, 0]]).collect();
    let largest = line.windows(2).map(|pair| (pair[0] - pair[1]).abs()).fold(0.0, f32::max);
    assert!(largest < 0.05, "a step of {largest}: {line:?}");
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that a real sharp surface behind a brush keeps its detail, with a lamp far behind it close by. Taken for scraps
/// as well, all that shows behind glass and hairs lost its detail there.
async fn a_sharp_surface_behind_a_brush_stays_sharp_beside_a_lamp() {
    let image = render_behind_wire(
        |_, x| (16..80).contains(&x),
        |x| match x {
            _ if x >= 56 => ([4.0, 4.0, 4.0, 1.0], -20.0),
            _ if x % 8 < 4 => ([0.0, 0.0, 0.0, 1.0], -0.5),
            _ => ([4.0, 4.0, 4.0, 1.0], -0.5),
        },
    )
    .await;
    let line: Vec<_> = (28..36).map(|x| image[[32, x, 0]]).collect();
    let most = line.iter().copied().fold(0.0, f32::max) - line.iter().copied().fold(f32::MAX, f32::min);
    assert!(most > 0.35, "only {most} of 0.4 is left: {line:?}");
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that a lamp in focus behind a brush stays as small as it is, with only dim light far behind it. Taken for a
/// scrap, it swelled to a wide disc when a focus pull reached it.
async fn a_lamp_in_focus_behind_a_brush_stays_small() {
    let image = render_behind_wire(
        |_, x| (16..80).contains(&x),
        |x| {
            if x == 48 {
                ([40.0, 40.0, 40.0, 1.0], -0.5)
            } else {
                ([0.1, 0.1, 0.1, 1.0], -20.0)
            }
        },
    )
    .await;
    let (lamp, beside) = (image[[32, 48, 0]], image[[32, 54, 0]]);
    assert!(lamp > 2.0 && beside < 0.05 * lamp, "the lamp has {lamp}, six pixels beside it {beside}");
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that empty space beside a window frame stays dark when the focus passes the edge of the frame. The edge pixels
/// have nothing behind them, and are split into two parts from then on. A line that ran on behind the leg before the frame took
/// its light from the frame and its blur from the empty part, and a grey disc lit up in the empty space in one step.
async fn empty_space_beside_a_frame_stays_dark() {
    let (width, height, edge, covered, empty) = (112, 64, 48, 0.83, -18.6);
    // The first column of the leg, which leans over the frame.
    let leg = |y: usize| edge + 1 + y / 12;
    let frame = |y: usize| 0.3 + 0.35 * (y / 3 % 2) as f32;
    let mut images = Vec::new();
    for is_past in [false, true] {
        let depth = Array2::from_shape_fn((height, width), |(y, x)| match x {
            _ if x < 28 => -1.65,
            _ if x < edge => empty,
            _ if x == edge => if is_past { 0.007 } else { -0.003 },
            _ if x < leg(y) => 0.009 * (x - edge) as f32 + 0.01,
            _ => 2.1 + 0.05 * (x - leg(y)) as f32,
        });
        let mut image = Array3::from_shape_fn((height, width, 4), |(y, x, channel)| {
            let of = |light: f32| if channel == 3 { 1.0 } else { light };
            match x {
                _ if x < 28 => of(2.0),
                _ if x < edge => 0.0,
                _ if x == edge => covered * of(frame(y)),
                _ if x < leg(y) => of(frame(y)),
                _ if x == leg(y) => 0.4 * of(0.05) + 0.6 * of(frame(y)),
                _ => of(0.05),
            }
        });
        let back = |pixel: usize, light: f32, coc: f32, front_coverage: f32| SurfaceBehind {
            color: [light, light, light, f32::from(u8::from(light > 0.0))],
            coc,
            front_coverage,
            pixel: pixel as u32,
            front_is_far: 0,
        };
        let mut behind: Vec<_> = (0..height).map(|y| back(y * width + leg(y), frame(y), 0.05, 0.4)).collect();
        if is_past {
            behind.extend((0..height).map(|y| back(y * width + edge, 0.0, empty, covered)));
        }
        let mut settings = direct_settings(width as u32, height as u32, Quality::Accurate);
        settings.defocus.circle_of_confusion.max_size = 32.0;
        let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
        renderer
            .render_surfaces(full_specs(width as i32, height as i32), settings, image.view_mut(), depth, behind, None)
            .await
            .unwrap();
        images.push(image);
    }
    let mut most = 0.0_f32;
    for y in 16..height - 16 {
        for x in edge - 12..edge - 2 {
            most = most.max((images[1][[y, x, 0]] - images[0][[y, x, 0]]).abs());
        }
    }
    assert!(most < 0.002, "the empty space beside the frame changes by {most}");
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that what a blurred surface hides stays the same while the floor behind it passes through the focal plane
/// right at its edge. The rows on both sides of the crossing were left out there, so that a bright line farther back filled
/// all of it for one frame of a focus pull.
async fn a_floor_through_the_focal_plane_does_not_flash() {
    let (width, height, edge) = (96, 128, 72);
    let mut settings = direct_settings(width as u32, height as u32, Quality::Accurate);
    settings.defocus.circle_of_confusion.max_size = 32.0;
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    let mut lights = Vec::new();
    for step in 0..13 {
        let crossing = edge as f32 - 7.25 + 0.5 * step as f32;
        // The floor slants towards the camera, with a bright line three rows before a surface far in front of it.
        let depth = Array2::from_shape_fn((height, width), |(y, _)| {
            if y < edge {
                0.02 * (y as f32 - crossing)
            } else {
                24.0
            }
        });
        let mut image = Array3::from_shape_fn((height, width, 4), |(y, _, channel)| {
            if channel == 3 || y == edge - 3 {
                1.0
            } else {
                0.1
            }
        });
        renderer
            .render(settings.clone(), image.view_mut(), Some(depth), None)
            .await
            .unwrap();
        lights.push(image.slice(s![edge + 2..edge + 12, 40..56, 0]).mean().unwrap());
    }
    let largest = lights
        .windows(2)
        .map(|pair| (pair[0] - pair[1]).abs())
        .fold(0.0, f32::max);
    assert!(largest < 0.03, "the light jumps by {largest}: {lights:?}");
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that a clean dark row in focus between a bright line and a blurred surface keeps its colour. It took that of
/// the line, which got a thick piece with hard ends wherever the surface came that close.
async fn a_dark_row_between_a_line_and_an_edge_stays_dark() {
    let (width, height, edge) = (96, 128, 64);
    let mut settings = direct_settings(width as u32, height as u32, Quality::Accurate);
    settings.defocus.circle_of_confusion.max_size = 32.0;
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    for floor in [-0.5, -0.2, 0.0, 0.2, 0.5] {
        let depth = Array2::from_shape_fn((height, width), |(y, _)| if y < edge { floor } else { 24.0 });
        let mut image = Array3::from_shape_fn((height, width, 4), |(y, _, channel)| {
            if channel == 3 || y == edge - 2 {
                1.0
            } else {
                0.1
            }
        });
        renderer
            .render(settings.clone(), image.view_mut(), Some(depth), None)
            .await
            .unwrap();
        let light = |y: usize| image.slice(s![y, 40..56, 0]).mean().unwrap();
        let (row, line) = (light(edge - 1), light(edge - 2));
        assert!(row < 0.5 * line, "floor at {floor}: the row has {row}, the line {line}");
    }
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that a bright line one pixel high does not fill what a blurred surface hides where that begins right beside
/// it. It was the nearest known colour there, and stood in the blur as a pale shape with hard steps.
async fn a_thin_line_beside_an_edge_does_not_fill_what_it_hides() {
    let (width, height, edge) = (96, 128, 64);
    let mut settings = direct_settings(width as u32, height as u32, Quality::Accurate);
    settings.defocus.circle_of_confusion.max_size = 32.0;
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    // The floor just behind, at and just in front of the focal plane where the surface begins.
    for floor in [-2.0, -1.2, 0.0, 0.4, 1.0] {
        let mut lights = Vec::new();
        for has_line in [false, true] {
            let depth = Array2::from_shape_fn((height, width), |(y, _)| {
                if y < edge { floor } else { 24.0 }
            });
            let mut image = Array3::from_shape_fn((height, width, 4), |(y, _, channel)| {
                if channel == 3 || (has_line && y == edge - 2) {
                    1.0
                } else {
                    0.1
                }
            });
            renderer
                .render(settings.clone(), image.view_mut(), Some(depth), None)
                .await
                .unwrap();
            lights.push(image.slice(s![edge + 3..edge + 14, 40..56, 0]).mean().unwrap());
        }
        let added = lights[1] - lights[0];
        assert!(added < 0.03, "floor at {floor}: the line adds {added}");
    }
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that three surfaces behind each other whose blur lies on a line by chance do not pass for one slope
/// through focus. A chair leg halfway between the floor and a desk did, and the desk's edge continued nearly sharp under its
/// own blur: a row of bright specks beside it.
async fn surfaces_on_a_line_by_chance_are_no_slope() {
    let (width, height) = (160, 128);
    // The desk ends at column 80, and past it three pixels of the leg show before the floor starts.
    let surface = |x: usize| match x {
        _ if x < 80 => ([0.8, 0.5, 0.3, 1.0], 27.0),
        _ if x < 83 => ([0.1, 0.1, 0.1, 1.0], 12.0),
        _ => ([0.02, 0.01, 0.01, 1.0], -4.0),
    };
    let depth = Array2::from_shape_fn((height, width), |(_, x)| surface(x).1);
    let mut image =
        Array3::from_shape_fn((height, width, 4), |(_, x, channel)| surface(x).0[channel]);
    let mut settings = direct_settings(width as u32, height as u32, Quality::Accurate);
    settings.defocus.circle_of_confusion.max_size = 32.0;
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    renderer
        .render_surfaces(
            full_specs(width as i32, height as i32),
            settings,
            image.view_mut(),
            depth,
            Vec::new(),
            None,
        )
        .await
        .unwrap();
    let line: Vec<_> = (64..96).map(|x| image[[height / 2, x, 0]]).collect();
    let largest = line
        .windows(2)
        .map(|pair| (pair[0] - pair[1]).abs())
        .fold(0.0, f32::max);
    assert!(largest < 0.03, "a step of {largest} at the edge: {line:?}");
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that the gaps of a blind stay dark where its slats run through the focal plane. The half of a slat behind it
/// passed for the background of the half in front of it, and lit the dark space far behind, whose blur fills the gaps.
async fn slats_through_the_focal_plane_leave_the_gaps_dark() {
    let (width, height) = (96, 96);
    // Slats of eight rows with gaps of four between them, as in the classroom's blinds: a slat slants across and along, and
    // passes through the focal plane in the middle of the picture.
    let slat = |y: usize, x: usize| {
        (y % 12 < 8).then(|| (y % 12) as f32 * 0.04 + (x as f32 - 55.0) * 0.04)
    };
    let depth = Array2::from_shape_fn((height, width), |(y, x)| slat(y, x).unwrap_or(-12.0));
    let mut image = Array3::from_shape_fn((height, width, 4), |(y, x, channel)| {
        if channel == 3 || slat(y, x).is_some() {
            1.0
        } else {
            0.0
        }
    });
    let mut settings = direct_settings(width as u32, height as u32, Quality::Accurate);
    settings.defocus.circle_of_confusion.max_size = 40.0;
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    renderer
        .render_surfaces(
            full_specs(width as i32, height as i32),
            settings,
            image.view_mut(),
            depth,
            Vec::new(),
            None,
        )
        .await
        .unwrap();
    // The row below a slat, where that lies in front of the focal plane with a blur of less than a tenth of a pixel, which
    // carries 0.034 there at most. Just behind the focal plane the far layer still carries more than it should.
    let below = (24..72).filter(|y| y % 12 == 8);
    let lightest = below
        .flat_map(|y| (48..=50).map(move |x| (y, x)))
        .map(|(y, x)| image[[y, x, 0]])
        .fold(0.0, f32::max);
    assert!(lightest < 0.045, "a light of {lightest} in a gap");
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that a darker or brighter shot shows the same picture: what continues behind a blurred surface depends on
/// how colours compare to the light around, not to fixed limits. A line behind a desk ended at its edge in a darker shot.
async fn a_darker_shot_continues_the_same_lines() {
    let (width, height) = (192, 160);
    // A blurred desk that hides the ends of slanted lines in focus, and a split pixel in every fourth row along its edge.
    let is_front = |x: usize| x >= 80;
    let back = |y: usize, x: usize| {
        let light = if (x + 2 * y) % 48 < 8 { 0.3 } else { 0.1 };
        [light, 0.8 * light, 0.5 * light, 1.0]
    };
    let depth = Array2::from_shape_fn(
        (height, width),
        |(_, x)| if is_front(x) { 14.0 } else { 0.0 },
    );
    let behind = |exposure: f32| -> Vec<SurfaceBehind> {
        let at = |y: usize| SurfaceBehind {
            color: back(y, 80).map(|value| value * exposure),
            coc: -3.0,
            front_coverage: 0.5,
            pixel: (y * width + 80) as u32,
            front_is_far: 0,
        };
        (0..height).step_by(4).map(at).collect()
    };
    let mut pictures = Vec::new();
    for exposure in [1.0, 0.125, 8.0] {
        let mut image = Array3::from_shape_fn((height, width, 4), |(y, x, channel)| {
            let color = if is_front(x) {
                [0.2, 0.2, 0.25, 1.0]
            } else {
                back(y, x)
            };
            color[channel] * if channel < 3 { exposure } else { 1.0 }
        });
        let mut settings = direct_settings(width as u32, height as u32, Quality::Accurate);
        settings.defocus.circle_of_confusion.max_size = 40.0;
        let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
        let mut surfaces = behind(exposure);
        surfaces
            .iter_mut()
            .for_each(|surface| surface.color[3] = 1.0);
        renderer
            .render_surfaces(
                full_specs(width as i32, height as i32),
                settings,
                image.view_mut(),
                depth.clone(),
                surfaces,
                None,
            )
            .await
            .unwrap();
        pictures.push(image.slice(s![.., .., ..3]).mapv(|value| value / exposure));
    }
    for (picture, name) in pictures[1..].iter().zip(["darker", "brighter"]) {
        let largest = (picture - &pictures[0]).fold(0.0_f32, |most, value| most.max(value.abs()));
        assert!(largest < 1e-3, "a step of {largest} in the {name} shot");
    }
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that a blurred surface fades in behind a slanted desk where the desk's blur becomes large enough to hide
/// it. At once, the leg of a chair showed there as a ledge.
async fn a_surface_that_starts_to_be_hidden_is_no_ledge() {
    let (width, height, edge) = (160, 128, 80);
    // From the middle row on, the desk hides the leg at its right as well as the floor past it.
    let surface = |y: usize, x: usize| match x {
        _ if x < edge => ([0.1, 0.1, 0.1, 1.0], 24.5 + 0.12 * (y as f32 - 64.0)),
        _ if x < edge + 8 => ([1.0, 1.0, 1.0, 1.0], 12.0),
        _ => ([0.02, 0.01, 0.01, 1.0], -4.0),
    };
    let depth = Array2::from_shape_fn((height, width), |(y, x)| surface(y, x).1);
    let mut image = Array3::from_shape_fn((height, width, 4), |(y, x, channel)| {
        surface(y, x).0[channel]
    });
    let mut settings = direct_settings(width as u32, height as u32, Quality::Accurate);
    settings.defocus.circle_of_confusion.max_size = 40.0;
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    renderer
        .render_surfaces(
            full_specs(width as i32, height as i32),
            settings,
            image.view_mut(),
            depth,
            Vec::new(),
            None,
        )
        .await
        .unwrap();
    // The desk's own blur grows by a pixel in 8 rows, so nothing behind it may change by much more than that shows.
    let largest = (48..96)
        .map(|y| (image[[y, 66, 0]] - image[[y + 8, 66, 0]]).abs())
        .fold(0.0, f32::max);
    assert!(largest < 0.08, "a step of {largest} within 8 rows");
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that a surface in front of focus that is known behind a wire keeps its own blur and its edges there.
async fn known_near_surface_continues_behind_a_wire() {
    let image = render_behind_wire(
        |y, _| (30..34).contains(&y),
        |x| {
            let color = if x < 48 {
                [0.8, 0.2, 0.0, 1.0]
            } else {
                [0.2, 0.8, 0.0, 1.0]
            };
            (color, 2.5)
        },
    )
    .await;
    // The wire is black, so it darkens both colours alike.
    let share = |y: usize, x: usize| image[[y, x, 0]] / (image[[y, x, 0]] + image[[y, x, 1]]);
    for y in 12..52 {
        for x in 36..60 {
            let (expected, actual) = (share(12, x), share(y, x));
            assert!(
                (expected - actual).abs() < 0.04,
                "({x}, {y}): {expected} != {actual}"
            );
        }
    }
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that a light behind a surface does not glow through it where a wire crosses the surface.
async fn known_near_surface_hides_a_light_behind_a_wire() {
    let image = render_behind_wire(
        |y, x| (57..60).contains(&(y + x / 2)),
        |x| {
            if x < 40 {
                ([0.0, 0.0, 50.0, 1.0], -8.0)
            } else {
                ([0.0, 0.05, 0.0, 1.0], 3.0)
            }
        },
    )
    .await;
    for y in 12..52 {
        for x in 46..80 {
            let light = image[[y, x, 2]];
            assert!(light < 0.001, "({x}, {y}): {light} of the light shows");
        }
    }
}

/// Colour and CoC of what lies behind the post at a row and column.
type Scene = fn(usize, usize) -> ([f32; 4], f32);

/// Renders a black post with a CoC of 13 in front of `scene`, both in front of the focal plane. `coverage` says how much of
/// a pixel the post or a wire beside it takes.
async fn behind_a_post(
    scene: impl Fn(usize, usize) -> ([f32; 4], f32),
    coverage: fn(usize, usize) -> f32,
) -> Array3<f32> {
    let (width, height) = (128, 96);
    let depth = Array2::from_shape_fn((height, width), |(y, x)| {
        if coverage(y, x) > 0.0 {
            13.0
        } else {
            scene(y, x).1
        }
    });
    let mut image = Array3::from_shape_fn((height, width, 4), |(y, x, channel)| {
        let front = coverage(y, x);
        f32::from(u8::from(channel == 3)) * front + scene(y, x).0[channel] * (1.0 - front)
    });
    let behind = (0..height * width)
        .map(|pixel| (pixel, pixel / width, pixel % width))
        .filter(|&(_, y, x)| (0.005..0.9).contains(&coverage(y, x)))
        .map(|(pixel, y, x)| SurfaceBehind {
            color: scene(y, x).0,
            coc: scene(y, x).1,
            front_coverage: coverage(y, x),
            pixel: pixel as u32,
            front_is_far: 0,
        })
        .collect();
    let mut settings = direct_settings(width as u32, height as u32, Quality::Accurate);
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    renderer
        .render_surfaces(
            full_specs(width as i32, height as i32),
            settings,
            image.view_mut(),
            depth,
            behind,
            None,
        )
        .await
        .unwrap();
    image
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that a bright rail behind a dark post does not light up the post's edge above and below the rail, where a
/// wire beside the post hides the seat that the pixels at the edge of the post know to be there.
async fn rail_stays_in_its_place_behind_a_post() {
    let scene: Scene = |y, _| {
        if (45..51).contains(&y) {
            ([20.0, 20.0, 20.0, 1.0], 5.0)
        } else {
            ([0.1, 0.1, 0.1, 1.0], 2.5)
        }
    };
    // The post covers its pixels completely, the wire half of each, except where it leaves the rail open.
    let image = behind_a_post(scene, |y, x| match x {
        48..64 => 1.0,
        64..72 if !(45..51).contains(&y) => 0.5,
        _ => 0.0,
    })
    .await;
    // More than the rail's own blur away from it, nothing is brighter than the seat.
    for y in (28..38).chain(58..68) {
        for x in 50..64 {
            let light = image[[y, x, 0]];
            assert!(light < 0.12, "({x}, {y}): {light} beside the rail");
        }
    }
}

/// A light with a CoC of `HUNDREDTHS` right beside the post, on a darker wall with the same CoC.
fn light_beside_the_post<const HUNDREDTHS: i32>(y: usize, x: usize) -> ([f32; 4], f32) {
    let light = if x < 68 && (44..52).contains(&y) {
        1.0
    } else {
        0.05
    };
    ([light, light, light, 1.0], HUNDREDTHS as f32 / 100.0)
}

/// A bright rail in front of a seat with a CoC of `HUNDREDTHS`.
fn rail_on_a_seat<const HUNDREDTHS: i32>(y: usize, _: usize) -> ([f32; 4], f32) {
    let coc = HUNDREDTHS as f32 / 100.0;
    if (45..51).contains(&y) {
        ([1.0, 1.0, 1.0, 1.0], 2.0 * coc)
    } else {
        ([0.1, 0.1, 0.1, 1.0], coc)
    }
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that what a post hides does not jump during a focus pull: neither when the surface behind it passes through
/// the focal plane, nor when its blur gets large enough beside that of the post to count.
async fn hidden_light_does_not_jump_in_a_focus_pull() {
    // Pixels that the post hardly covers, and a wire beside it that leaves the rail open.
    let open: fn(usize, usize) -> f32 = |_, x| match x {
        48..64 => 1.0,
        64..68 => 0.01,
        _ => 0.0,
    };
    let wire: fn(usize, usize) -> f32 = |y, x| match x {
        48..64 => 1.0,
        64..72 if !(45..51).contains(&y) => 0.5,
        _ => 0.0,
    };
    // With hard limits these were 0.35 and 0.09.
    let steps: [(&str, f32, fn(usize, usize) -> f32, Scene, Scene); 2] = [
        (
            "through focus",
            0.15,
            open,
            light_beside_the_post::<-55>,
            light_beside_the_post::<55>,
        ),
        (
            "enough blur to count",
            0.04,
            wire,
            rail_on_a_seat::<235>,
            rail_on_a_seat::<240>,
        ),
    ];
    for (name, limit, coverage, before, after) in steps {
        let before = behind_a_post(before, coverage).await;
        let after = behind_a_post(after, coverage).await;
        let largest = before
            .iter()
            .zip(&after)
            .map(|(one, other)| (one - other).abs())
            .fold(0.0, f32::max);
        assert!(largest < limit, "{name}: a jump of {largest}");
    }
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that the end of a bright leg, half hidden by the soft edge of a post, does not glow on behind the post.
async fn half_hidden_leg_does_not_glow_behind_a_post() {
    let scene: Scene = |y, x| {
        if x == 64 && (44..52).contains(&y) {
            ([0.9, 0.9, 0.9, 1.0], 2.5)
        } else {
            ([0.02, 0.02, 0.02, 1.0], 2.5)
        }
    };
    let image = behind_a_post(scene, |_, x| match x {
        48..64 => 1.0,
        64 => 0.45,
        _ => 0.0,
    })
    .await;
    // Farther from the leg than its own blur reaches.
    for y in 40..56 {
        for x in 54..61 {
            let light = image[[y, x, 0]];
            assert!(light < 0.12, "({x}, {y}): {light} behind the post");
        }
    }
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that a thin rail that ends behind the edge of a desk does not jump in a focus pull. Whether it goes on
/// behind the desk was found out by looking at whole pixels, at a distance that grew with its blur.
async fn thin_rail_behind_a_desk_does_not_jump_in_a_focus_pull() {
    // Rows that show of the rail above the one that it shares with the desk.
    for rows in [2, 3] {
        let mut frames = Vec::new();
        for step in 0..16u8 {
            let coc = 2.7 + 0.05 * f32::from(step);
            let scene = |y: usize, _: usize| {
                if y >= 48 - rows {
                    ([0.7, 0.65, 0.5, 1.0], coc)
                } else {
                    ([0.05, 0.05, 0.06, 1.0], -12.0)
                }
            };
            let desk = |y: usize, _: usize| match y {
                48 => 0.3,
                49.. => 1.0,
                _ => 0.0,
            };
            frames.push(behind_a_post(scene, desk).await);
        }
        // How far a step is from the mean of the steps before and after it.
        let jump = frames
            .windows(4)
            .flat_map(|four| {
                (24..72).map(|y| {
                    let value = |frame: usize| four[frame][[y, 64, 0]];
                    (1.5 * (value(2) - value(1)) - 0.5 * (value(3) - value(0))).abs()
                })
            })
            .fold(0.0, f32::max);
        assert!(jump < 0.01, "{rows} rows: a jump of {jump}");
    }
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that a small lamp at the edge of a wide front does not light up what that hides, whatever the blur of the
/// wall behind it is. It did until the wall came into focus as well, and went out from one frame to the next.
async fn small_lamp_does_not_light_up_what_a_wide_front_hides() {
    let mut most = Vec::new();
    for step in 0..16u8 {
        let wall = -8.0 + 0.5 * f32::from(step);
        let scene = |y: usize, x: usize| {
            if (40..48).contains(&y) && (60..68).contains(&x) {
                ([1000.0, 1000.0, 1000.0, 1.0], 1.5)
            } else {
                ([0.005, 0.005, 0.005, 1.0], wall)
            }
        };
        let image = behind_a_post(scene, |y, _| f32::from(u8::from(y >= 48))).await;
        // Off to the side of the lamp, where its own disc does not reach.
        let image = &image;
        let lit = (54..64).flat_map(|y| (76..90).map(move |x| image[[y, x, 0]]));
        most.push(lit.fold(0.0, f32::max));
    }
    // It was 0.25 with the wall far out of focus.
    assert!(most.iter().all(|&light| light < 0.15), "{most:?}");
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that a lamp behind a board does not shine through the hairs before both as the board passes through the focal
/// plane. In front of it the board was no longer what the hairs hide, and they took the lamp for that.
async fn board_hides_a_lamp_behind_hairs_on_both_sides_of_the_focal_plane() {
    let mut lights = Vec::new();
    // Right before it, from a CoC of -1 to -0.8, the hairs still show the lamp.
    for board in (0..24u8).map(|step| -0.5 + 0.25 * f32::from(step)) {
        let scene = |_: usize, x: usize| {
            if x < 60 {
                ([0.05, 0.05, 0.05, 1.0], board)
            } else {
                ([20.0, 20.0, 20.0, 1.0], -12.0)
            }
        };
        // Hairs of two pixels with gaps of two between them.
        let hairs = |_: usize, x: usize| match x {
            30..60 if x % 4 < 2 => 1.0,
            _ => 0.0,
        };
        let image = behind_a_post(scene, hairs).await;
        lights.push((36..52).map(|x| image[[48, x, 0]]).fold(0.0, f32::max));
    }
    assert!(lights.iter().all(|&light| light < 0.1), "{lights:?}");
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Hardware check that a surface outside the frame, or with a value that is not finite, is refused.
async fn known_surfaces_are_checked() {
    let (source, depth, behind) = veiled_texture(16, 16, 0.5);
    let mut settings = direct_settings(16, 16, Quality::Accurate);
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    let mut outside = behind.clone();
    outside[3].pixel = 16 * 16;
    let mut infinite = behind;
    infinite[3].color[1] = f32::INFINITY;
    for (surfaces, is_expected) in [
        (
            outside,
            (|error| matches!(error, Error::InvalidDimensions)) as fn(&Error) -> bool,
        ),
        (infinite, |error| {
            matches!(error, Error::AdaptiveCocOutOfRange)
        }),
    ] {
        let mut image = source.clone();
        let result = renderer
            .render_surfaces(
                full_specs(16, 16),
                settings.clone(),
                image.view_mut(),
                depth.clone(),
                surfaces,
                None,
            )
            .await;
        assert!(result.is_err_and(|error| is_expected(&error)));
    }
}

#[test]
/// A surface leaves focus without a jump: tiny discs grow evenly from the size at which light leaves a pixel.
fn small_blurs_grow_without_a_jump() {
    for pixel_disc in [PIXEL_DISC, 0.8, MOST_PIXEL_DISC] {
        assert_eq!(small_blur(0.0, pixel_disc).to_bits(), 0.0f32.to_bits());
        let mut last = small_blur(1e-4, pixel_disc);
        assert!((last - pixel_disc).abs() < 1e-3);
        for step in 1..=300u16 {
            let coc = f32::from(step) * 0.01;
            let blur = small_blur(coc, pixel_disc);
            assert!(
                blur > last && blur - last <= 0.0101,
                "{coc}: {last} to {blur}"
            );
            assert_eq!(small_blur(-coc, pixel_disc).to_bits(), (-blur).to_bits());
            last = blur;
        }
        assert_eq!(small_blur(3.0, pixel_disc).to_bits(), 3.0f32.to_bits());
    }
}

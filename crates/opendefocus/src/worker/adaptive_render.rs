//! Renders a frame through the adaptive pipeline, splitting it into blocks when the frame exceeds the per-operation budget.
#[cfg(test)]
/// Hardware tests of non-square apertures.
mod aperture_aspect_tests;
#[cfg(test)]
/// Hardware test of axial aberration on a uniform surface crossing focus.
mod axial_flat_tests;
/// Steadying of the known surfaces behind narrow blurred ones.
mod backs;
#[cfg(test)]
mod block_tests;
/// Block-wise executor: cores with halo, rendered one after the other.
mod blocked;
/// Block planning helpers for the adaptive renderer.
mod blocks;
#[cfg(test)]
/// Hardware tests of coma.
mod coma_tests;
#[cfg(test)]
/// Hardware test of the background continuation's end behind a defocused near layer.
mod continuation_tests;
#[cfg(test)]
/// Hardware tests of the barndoors and of the light that a covered lens loses.
mod door_tests;
#[cfg(test)]
/// Hardware test of the lists that hold the lens maths of cat's eye and astigmatism on the CPU.
mod lens_list_tests;
/// Exact full-resolution gather of the regions that Fast's half-size render gets wrong.
mod exact_regions;
/// The test view with dots and lines.
pub(crate) mod dot_grid;
/// The way of the CPU through frames of one blur.
mod convolved;
#[cfg(test)]
/// Hardware tests of frames of one blur.
mod even_tests;
#[cfg(test)]
/// Hardware tests of images that cover a part of the frame.
mod frame_tests;
/// Half-resolution path of the Fast quality.
mod half;
/// Preparation of the CoC, aperture and RGBA inputs.
mod inputs;
/// Light that cat's eye and barndoors keep out of the lens.
mod light_loss;
#[cfg(test)]
/// Hardware tests of lateral chromatic aberration.
mod lateral_tests;
/// Request validation and the choice between blocks and the astigmatic stream.
mod plan;
/// Lateral chromatic aberration, diffusion and bloom after the gather.
mod post;
#[cfg(test)]
/// Hardware tests of the halo kernel.
mod post_kernel_tests;
#[cfg(test)]
/// Hardware tests of diffusion and bloom.
mod post_tests;
/// Rectangle maths and window copies.
mod region;
#[cfg(test)]
/// Tests for the adaptive render path.
mod render_tests;
mod scatter;
#[cfg(test)]
/// Hardware tests of sharp silhouettes over a blurred background.
mod silhouette_tests;
#[cfg(test)]
/// Hardware tests that solid surfaces stay solid beside edges, holes and small steps in depth.
mod solid_tests;
#[cfg(test)]
/// Tests of the row spans, the CPU path for discs with lens effects.
mod span_tests;
#[cfg(test)]
/// Hardware tests of spherical aberration.
mod spherical_tests;
/// Streamed executor for astigmatic frames that exceed the block limits.
mod streamed;

use crate::datamodel::{Settings, render::RenderSpecs, settings_to_convolve_settings};
use crate::{
    error::{Error, Result},
    is_bokeh_filter_preview,
    renders::resize::MipmapBuffer,
    runners::{
        WgpuRunner,
        adaptive::{LightAround, SurfaceBehind},
    },
    validate_adaptive_settings,
    worker::adaptive_preview::render_adaptive_preview,
};
use blocked::render_blocks;
use blocks::adaptive_block_pixel_limit;
use glam::UVec2;
use inputs::{
    aperture_resolution, bound_coc, build_aperture, coc_from_depth, rgba_from_image,
    surfaces_behind, validated_max_radius,
};
use ndarray::{Array2, Array3, ArrayViewMut3};
use plan::{DeviceLimits, FrameGeometry, RenderPlan, Strategy, plan_render};
use streamed::render_streamed;

/// Bytes of GPU storage the preparation stage needs per source pixel: its largest per-pixel binding, 13 floats.
const ADAPTIVE_PREPARE_BYTES_PER_PIXEL: u64 = 13 * 4;
/// Pixel count of the CPU reference frame used by block-split tests.
#[cfg(test)]
const CPU_REFERENCE_FRAME_PIXELS: usize = 2_400_000;
/// Edge length in pixels of a classifier and gather tile. Block cores align to this grid.
const ADAPTIVE_TILE_SIZE: i32 = 16;
/// Halo in pixels around a region whose focus is repaired. Focus repair writes up to three pixels from a
/// crossing and reads its endpoints four pixels away, so those neighbours are gathered too.
const FOCUS_REPAIR_HALO: i32 = 7;

/// Read-only state shared by the block and streamed executors.
struct RenderContext<'a> {
    /// Runner that owns the device.
    runner: &'a WgpuRunner,
    /// Validated render settings.
    settings: &'a Settings,
    /// Decisions made before rendering.
    plan: &'a RenderPlan,
    /// Aperture texture with mips, or `None` for the simple disc.
    aperture: Option<&'a MipmapBuffer>,
    /// Aperture resolution passed to the lens settings.
    filter_resolution: UVec2,
    /// 8 px cells of the frame, from its full-region origin, that the gather writes; `None` writes every pixel.
    gather_cells: Option<&'a exact_regions::GatherCells>,
    /// Border of the frame whose dim light the gather may leave out; `None` renders all light.
    dim_border: Option<post::DimBorder>,
    /// Light around in the whole source, measured for the first block.
    around: std::sync::OnceLock<LightAround>,
}

/// Depth of a frame, with the surfaces behind the focal plane in pixels that hold both sides of it, if they are known.
#[derive(Default)]
pub(crate) struct DepthInput {
    /// Whether `depth` is the same everywhere and nothing lies in front of anything else, so that every pixel is blurred
    /// alike.
    pub(crate) even: bool,
    /// Depth or CoC of every pixel, which is that of its front.
    pub(crate) depth: Option<Array2<f32>>,
    /// Surfaces behind the focal plane, or `None` when only `depth` is known.
    pub(crate) behind: Option<Vec<SurfaceBehind>>,
}

impl From<Option<Array2<f32>>> for DepthInput {
    fn from(depth: Option<Array2<f32>>) -> Self {
        Self {
            depth,
            behind: None,
            even: false,
        }
    }
}

/// Full-frame source data an executor renders from.
struct SourceFrame {
    /// Source image as RGBA.
    rgba: Array3<f32>,
    /// CoC clamped to the maximum radius.
    coc: Array2<f32>,
    /// Surfaces behind the focal plane in pixels that hold both sides of it, or `None` when they are not known.
    behind: Option<Vec<SurfaceBehind>>,
    /// Whether every pixel is blurred alike and hides nothing; see [`DepthInput::even`].
    even: bool,
}

/// Render a frame through the shared adaptive pipeline. `image` covers
/// `render_specs.full_region`; only `render_specs.render_region` is written.
///
/// # Errors
/// Returns an error when the render inputs are invalid, a block cannot be planned, or GPU work fails.
pub(crate) async fn render(
    runner: &WgpuRunner,
    render_specs: &RenderSpecs,
    settings: &Settings,
    image: ArrayViewMut3<'_, f32>,
    depth: impl Into<DepthInput>,
    filter: Option<Array3<f32>>,
) -> Result<()> {
    render_with_block_limit(
        runner,
        render_specs,
        settings,
        image,
        depth,
        filter,
        adaptive_block_pixel_limit(runner),
    )
    .await
}

/// Renders with an explicit per-block pixel limit. [`render`] passes the device limit, so smaller limits split the frame into more blocks.
/// When lateral chromatic aberration, diffusion or bloom is enabled, they run after the gather; otherwise the render
/// is unchanged.
/// # Errors
/// Returns an error when the render inputs are invalid or GPU work fails.
async fn render_with_block_limit(
    runner: &WgpuRunner,
    render_specs: &RenderSpecs,
    settings: &Settings,
    image: ArrayViewMut3<'_, f32>,
    depth: impl Into<DepthInput>,
    filter: Option<Array3<f32>>,
    max_block_pixels: usize,
) -> Result<()> {
    let _rendering = runner.begin_render();
    let depth = depth.into();
    let passes = crate::post::scatter_passes(settings);
    let lateral = crate::post::Aberration::new(settings);
    if passes.is_empty() && lateral.is_none() {
        return render_region(
            runner,
            render_specs,
            settings,
            image,
            depth,
            filter,
            max_block_pixels,
            None,
        )
        .await;
    }
    post::render_post(
        runner,
        render_specs,
        settings,
        image,
        depth,
        filter,
        max_block_pixels,
        lateral.as_ref(),
        &passes,
    )
    .await
}

/// See [`crate::OpenDefocusRenderer::effects_region`].
pub(crate) fn effects_region(
    render_specs: &RenderSpecs,
    settings: &Settings,
) -> Option<crate::datamodel::IVector4> {
    let passes = crate::post::scatter_passes(settings);
    let lateral = crate::post::Aberration::new(settings);
    if passes.is_empty() && lateral.is_none() {
        return None;
    }
    let (requested, full) = (&render_specs.render_region, &render_specs.full_region);
    Some(post::widened_region(
        requested,
        full,
        lateral.as_ref(),
        &passes,
    ))
}

/// See [`crate::OpenDefocusRenderer::add_effects`].
///
/// # Errors
/// Returns an error when the settings or sizes are not valid, or the GPU work fails.
pub(crate) async fn add_effects(
    runner: &WgpuRunner,
    render_specs: &RenderSpecs,
    settings: &Settings,
    mut image: ArrayViewMut3<'_, f32>,
    alphas: Option<ArrayViewMut3<'_, f32>>,
) -> Result<()> {
    let _rendering = runner.begin_render();
    validate_adaptive_settings(settings)?;
    FrameGeometry::new(render_specs, image.dim())?;
    let (height, width, _) = image.dim();
    if alphas
        .as_ref()
        .is_some_and(|alphas| alphas.dim() != (height, width, 3))
    {
        return Err(Error::InvalidDimensions);
    }
    let Some(blurred) = effects_region(render_specs, settings) else {
        return Ok(());
    };
    let passes = crate::post::scatter_passes(settings);
    let lateral = crate::post::Aberration::new(settings);
    post::add(
        runner,
        render_specs,
        &blurred,
        &mut image,
        alphas,
        lateral.as_ref(),
        &passes,
    )
    .await
}

/// Renders `render_specs.render_region` of `image` without any post effect. The light in `dim_border` may be left out.
/// # Errors
/// Returns an error when the render inputs are invalid or GPU work fails.
async fn render_region(
    runner: &WgpuRunner,
    render_specs: &RenderSpecs,
    settings: &Settings,
    mut image: ArrayViewMut3<'_, f32>,
    DepthInput {
        depth,
        behind,
        even,
    }: DepthInput,
    filter: Option<Array3<f32>>,
    max_block_pixels: usize,
    dim_border: Option<post::DimBorder>,
) -> Result<()> {
    if is_bokeh_filter_preview(settings) {
        render_adaptive_preview(runner, settings, image.view_mut(), None).await?;
        return Ok(());
    }
    validate_adaptive_settings(settings)?;
    let frame = FrameGeometry::new(render_specs, image.dim())?;
    let mut rgba = rgba_from_image(&image.view())?;
    let coc = coc_from_depth(depth, settings, &frame)?;
    if render_adaptive_preview(runner, settings, image.view_mut(), Some(coc.view())).await? {
        return Ok(());
    }
    let mut behind = surfaces_behind(behind, settings, &coc)?;
    if let Some(behind) = &mut behind {
        backs::steady(behind, &mut rgba, &coc);
    }
    light_loss::dim_lights(
        runner,
        settings,
        &frame,
        render_specs,
        &mut rgba,
        &coc,
        behind.as_mut(),
        &filter,
    )?;
    let coc = grow_small_blurs(coc, behind.iter_mut().flatten(), settings, render_specs);
    let source = SourceFrame {
        rgba,
        coc,
        behind,
        even,
    };
    if half::applies(settings, &frame, &source.coc) {
        exact_regions::render_fast(
            runner,
            settings,
            frame,
            &mut image,
            source,
            filter,
            max_block_pixels,
        )
        .await?;
    } else {
        render_planned(
            runner,
            settings,
            frame,
            &mut image,
            source,
            filter,
            max_block_pixels,
            dim_border,
        )
        .await?;
    }
    Ok(())
}

/// CoC of the largest disc that stays within its own pixel in the gathers. Matches `GATHER_MIN_COC` in the shader.
const PIXEL_DISC: f32 = 0.5;
/// CoC up to which [`small_blur`] corrects the size of a disc, relative to that of the largest disc that stays in its pixel.
const SMALL_BLUR: f32 = 1.5;

/// CoC with which the gathers spread the light of a pixel as far as a disc of `coc` does, where the largest disc that
/// stays within its own pixel has a CoC of `pixel_disc`.
///
/// A disc spreads light into the pixels beside its own in proportion to its size, but the discs of the gathers start to
/// at half a pixel, and then soon catch up. Uncorrected, a surface stayed sharp until its blur reached half a pixel and
/// then snapped out of focus, which flickered while the focus moved.
fn small_blur(coc: f32, pixel_disc: f32) -> f32 {
    if coc == 0.0 || coc.abs() >= SMALL_BLUR * pixel_disc {
        return coc;
    }
    (pixel_disc + coc.abs() * (1.0 - 1.0 / SMALL_BLUR)).copysign(coc)
}

/// Returns `coc` with [`small_blur`] at every pixel, and does the same to the surfaces `behind`. Astigmatism makes the
/// next pixel look farther away, so a disc has to grow further before it reaches it.
fn grow_small_blurs<'a>(
    mut coc: Array2<f32>,
    behind: impl Iterator<Item = &'a mut SurfaceBehind>,
    settings: &Settings,
    render_specs: &RenderSpecs,
) -> Array2<f32> {
    let width = coc.ncols();
    let lens = settings_to_convolve_settings(settings, render_specs, UVec2::ZERO, 0);
    let warped = plan::astigmatism_active(settings);
    let grown = |value: f32, pixel: usize| {
        if value.abs() >= SMALL_BLUR * MOST_PIXEL_DISC {
            return value;
        }
        let pixel_disc = if warped {
            let origin = glam::IVec2::new(lens.full_region.x, lens.full_region.y).as_vec2();
            let position = origin + glam::Vec2::new((pixel % width) as f32, (pixel / width) as f32);
            (lens.astigmatic_neighbor(position) - PIXEL_DISC).clamp(PIXEL_DISC, MOST_PIXEL_DISC)
        } else {
            PIXEL_DISC
        };
        small_blur(value, pixel_disc)
    };
    match coc.as_slice_mut() {
        Some(values) => crate::parallel::fill_bands(values, 1, |start, band| {
            for (pixel, value) in (start..).zip(band) {
                *value = grown(*value, pixel);
            }
        }),
        None => coc
            .iter_mut()
            .enumerate()
            .for_each(|(pixel, value)| *value = grown(*value, pixel)),
    }
    for surface in behind {
        surface.coc = grown(surface.coc, surface.pixel as usize);
    }
    coc
}

/// Largest disc that is taken to stay within its own pixel, under the strongest astigmatism that makes sense.
const MOST_PIXEL_DISC: f32 = 1.5;

/// Plans and renders `source` at its own resolution, writing the requested region of `frame` into `image`.
///
/// # Errors
/// Returns an error when the settings are invalid, a block cannot be planned, or GPU work fails.
async fn render_planned(
    runner: &WgpuRunner,
    settings: &Settings,
    frame: FrameGeometry,
    image: &mut ArrayViewMut3<'_, f32>,
    source: SourceFrame,
    filter: Option<Array3<f32>>,
    max_block_pixels: usize,
    dim_border: Option<post::DimBorder>,
) -> Result<()> {
    let max_radius = validated_max_radius(settings)?;
    let source = SourceFrame {
        coc: bound_coc(source.coc, max_radius),
        ..source
    };
    let limits = DeviceLimits::of(runner);
    let plan = plan_render(frame, settings, max_radius, limits, max_block_pixels)?;
    let aperture = build_aperture(runner, filter, settings)?;
    let context = RenderContext {
        runner,
        settings,
        plan: &plan,
        aperture: aperture.as_deref(),
        filter_resolution: aperture_resolution(aperture.as_deref(), settings),
        gather_cells: None,
        dim_border,
        around: std::sync::OnceLock::new(),
    };
    match plan.strategy {
        Strategy::Streamed => render_streamed(&context, image, source).await,
        Strategy::Blocks(blocks) => render_blocks(&context, blocks, image, &source).await,
    }
}

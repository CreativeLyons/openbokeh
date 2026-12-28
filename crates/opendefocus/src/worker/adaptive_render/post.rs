//! Post effects after the gather: the requested region is rendered widened by the reach of each effect, the lateral
//! chromatic aberration and the light scatter run on the GPU, and only the requested region is written back to the
//! caller's image.
use super::{
    DepthInput,
    blocks::align_down,
    region::{copy_region, grow_clamped, origin, region_size, window},
    render_region,
};
use crate::datamodel::{IVector4, Settings, render::RenderSpecs};
use crate::error::Result;
use crate::post::{Aberration, BLOOM_KNEE, Scatter, ScatterPass, alignment};
use crate::runners::WgpuRunner;
use ndarray::{Array3, ArrayViewMut3, s};

/// Returns the region to render so that the effects can act on `requested`: it grows by the reach of the aberration
/// and of every pass,
/// stays inside `full`, and starts on the coarsest texel grid of the global frame, which keeps a ROI or stripe
/// identical to the same pixels of the whole frame.
pub(super) fn widened_region(
    requested: &IVector4,
    full: &IVector4,
    lateral: Option<&Aberration>,
    passes: &[ScatterPass],
) -> IVector4 {
    let reach =
        passes.iter().map(ScatterPass::reach).sum::<u32>() + lateral.map_or(0, Aberration::reach);
    let grown = grow_clamped(requested, i32::try_from(reach).unwrap_or(i32::MAX), full);
    let grid = i32::try_from(alignment(passes)).unwrap_or(1);
    IVector4 {
        x: align_down(grown.x, grid).max(full.x),
        y: align_down(grown.y, grid).max(full.y),
        ..grown
    }
}

/// Part of [`dim_border`]'s limit that is left for rounding in the gather.
const DIM_ROUNDING: f32 = 0.99;

/// Pixels around the picture that only bloom sees, and that the gather can leave black where no bright light arrives.
#[derive(Debug, Clone, Copy)]
pub(super) struct DimBorder {
    /// Region that is rendered whole.
    pub(super) kept: IVector4,
    /// Colour value up to which light outside `kept` changes nothing.
    pub(super) limit: f32,
}

/// Returns the border around `requested` whose dim light has no effect, or `None` when all light has one. Bloom takes
/// nothing from light under its knee. A gathered pixel is an average of what reaches it, also after the aberration, so
/// its luminance is at most the largest colour value among that.
fn dim_border(
    requested: &IVector4,
    full: &IVector4,
    lateral: Option<&Aberration>,
    passes: &[ScatterPass],
) -> Option<DimBorder> {
    let [
        ScatterPass {
            scatter: Scatter::Highlights { threshold },
            ..
        },
    ] = passes
    else {
        return None;
    };
    let limit = threshold * (1.0 - BLOOM_KNEE) * DIM_ROUNDING;
    let reach = lateral.map_or(0, Aberration::reach);
    let kept = grow_clamped(requested, i32::try_from(reach).unwrap_or(i32::MAX), full);
    (limit > 0.0).then_some(DimBorder { kept, limit })
}

/// Returns the up to four parts of `outer` around `inner`: above, below, left and right of it.
fn frame_around(outer: &IVector4, inner: &IVector4) -> impl Iterator<Item = IVector4> {
    [
        IVector4 {
            w: inner.y,
            ..*outer
        },
        IVector4 {
            y: inner.w,
            ..*outer
        },
        IVector4 {
            x: outer.x,
            z: inner.x,
            ..*inner
        },
        IVector4 {
            x: inner.z,
            z: outer.z,
            ..*inner
        },
    ]
    .into_iter()
    .filter(|part| part.x < part.z && part.y < part.w)
}

/// Runs the aberration `lateral` and the scatter `passes` on the region `blurred` of `image`, which covers
/// `render_specs.full_region`, and writes only `render_specs.render_region`. With `alphas`, which covers the same region with
/// three channels, that part of it gets the alpha that belongs to each colour after the aberration.
///
/// # Errors
/// Returns an error when the GPU work fails.
pub(super) async fn add(
    runner: &WgpuRunner,
    render_specs: &RenderSpecs,
    blurred: &IVector4,
    image: &mut ArrayViewMut3<'_, f32>,
    alphas: Option<ArrayViewMut3<'_, f32>>,
    lateral: Option<&Aberration>,
    passes: &[ScatterPass],
) -> Result<()> {
    let (rows, columns) = window(blurred, origin(&render_specs.full_region));
    let mut alphas = alphas.map(|alphas| alphas.slice_move(s![rows.clone(), columns.clone(), ..]));
    let window_origin = [blurred.x, blurred.y];
    runner
        .post_process_window(
            &mut image.slice_mut(s![rows, columns, ..]),
            alphas.as_mut(),
            lateral.map(|aberration| (aberration, window_origin)),
            passes,
            window(&render_specs.render_region, origin(blurred)),
        )
        .await
}

/// Renders `render_specs.render_region` widened by the reach of the effects, runs the aberration `lateral` and the
/// scatter `passes`, and writes only the requested region into `image`. Pixels outside it keep the source context the caller supplied.
///
/// # Errors
/// Returns an error when the render or the scatter pass fails.
#[allow(
    clippy::too_many_arguments,
    reason = "the render entry point's arguments pass through unchanged"
)]
pub(super) async fn render_post(
    runner: &WgpuRunner,
    render_specs: &RenderSpecs,
    settings: &Settings,
    mut image: ArrayViewMut3<'_, f32>,
    depth: DepthInput,
    filter: Option<Array3<f32>>,
    max_block_pixels: usize,
    lateral: Option<&Aberration>,
    passes: &[ScatterPass],
) -> Result<()> {
    let requested = render_specs.render_region;
    let widened = widened_region(&requested, &render_specs.full_region, lateral, passes);
    let specs = RenderSpecs {
        render_region: widened,
        ..*render_specs
    };
    let image_origin = origin(&render_specs.full_region);
    let channels = image.dim().2;
    // The source around the requested region, which the render writes over.
    let mut context = Vec::new();
    for part in frame_around(&widened, &requested) {
        let (width, height) = region_size(&part)?;
        let mut saved = Array3::zeros((height, width, channels));
        copy_region(
            &mut saved.view_mut(),
            origin(&part),
            &image.view(),
            image_origin,
            &part,
            channels,
        );
        context.push((part, saved));
    }
    render_region(
        runner,
        &specs,
        settings,
        image.view_mut(),
        depth,
        filter,
        max_block_pixels,
        dim_border(&requested, &render_specs.full_region, lateral, passes),
    )
    .await?;
    add(
        runner,
        render_specs,
        &widened,
        &mut image,
        None,
        lateral,
        passes,
    )
    .await?;
    for (part, saved) in &context {
        copy_region(
            &mut image,
            image_origin,
            &saved.view(),
            origin(part),
            part,
            channels,
        );
    }
    Ok(())
}

//! Block-wise render: the requested region is cut into globally aligned cores, and each core is rendered from its own padded source context.
use super::{
    FOCUS_REPAIR_HALO, MOST_PIXEL_DISC, RenderContext, SMALL_BLUR, SourceFrame,
    blocks::{AdaptiveBlockPlan, align_down},
    convolved::convolve,
    exact_regions::skipped_quadrants,
    inputs::{bound_coc, gpu_pixel_count},
    region::{copy_region, grow_clamped, origin, region_size, window},
};
use crate::{
    convolve_settings::ConvolveSettings,
    datamodel::{IVector4, render::RenderSpecs, settings_to_convolve_settings},
    error::{Error, Result},
    runners::{
        DimLight, EvenSource, GATHER_OUTPUT_CHANNELS, adaptive::LightAround,
        adaptive_streaming::surfaces_in_window, node_deviations,
    },
};
use ndarray::{Array3, ArrayViewMut3, s};
use std::borrow::Cow;

/// Returns the `(start, end)` spans along one axis that cover `start..end` in steps of `size`.
/// Spans are aligned to multiples of `size`, so the first span may begin before `start`.
pub(super) fn core_spans(start: i32, end: i32, size: i32) -> Vec<(i32, i32)> {
    let mut spans = Vec::new();
    let mut span_start = align_down(start, size);
    while span_start < end {
        let span_end = span_start.saturating_add(size).min(end);
        spans.push((span_start, span_end));
        span_start = span_end;
    }
    spans
}

/// Renders the requested region of the frame block by block and writes it into `image`.
///
/// # Errors
/// Returns an error when a block fails to classify, prepare or gather.
pub(super) async fn render_blocks(
    context: &RenderContext<'_>,
    blocks: AdaptiveBlockPlan,
    image: &mut ArrayViewMut3<'_, f32>,
    source: &SourceFrame,
) -> Result<()> {
    let frame = &context.plan.frame;
    let (full, requested) = (frame.full, frame.requested);
    for (core_y, core_y_end) in core_spans(requested.y, requested.w, blocks.core_height) {
        for (core_x, core_x_end) in core_spans(requested.x, requested.z, blocks.core_width) {
            let core = IVector4 {
                x: core_x,
                y: core_y,
                z: core_x_end,
                w: core_y_end,
            };
            let block = if blocks.single_pass {
                full
            } else {
                grow_clamped(&core, context.plan.halo, &full)
            };
            let render_region = IVector4 {
                x: core_x.max(requested.x),
                y: core_y.max(requested.y),
                z: core_x_end.min(requested.z),
                w: core_y_end.min(requested.w),
            };
            let output = render_block(context, source, &block, &render_region).await?;
            copy_region(
                image,
                origin(&full),
                &output.view(),
                origin(&block),
                &render_region,
                frame.channels,
            );
        }
    }
    Ok(())
}

/// Renders `block`, a core plus its halo, and returns the result for the whole block: RGBA and the front-layer
/// transmittance (see [`GATHER_OUTPUT_CHANNELS`]). `render_region` is the part of the block that is kept. With
/// [`RenderContext::gather_cells`], pixels outside those cells stay zero.
/// When the system dropped a GPU job, the block is rendered once more, in new memory.
///
/// # Errors
/// Returns an error when classification, preparation or the gather fails, or the gather returns an unexpected size.
pub(super) async fn render_block(
    context: &RenderContext<'_>,
    source: &SourceFrame,
    block: &IVector4,
    render_region: &IVector4,
) -> Result<Array3<f32>> {
    match try_block(context, source, block, render_region).await {
        Err(Error::GpuWorkIncomplete(_)) if !crate::abort::get_aborted() => {
            context.runner.free_kept_memory();
            try_block(context, source, block, render_region).await
        }
        result => result,
    }
}

/// Renders a block as [`render_block`] does, but once.
///
/// # Errors
/// Returns `GpuWorkIncomplete` when the system dropped a job, and the errors of [`render_block`].
async fn try_block(
    context: &RenderContext<'_>,
    source: &SourceFrame,
    block: &IVector4,
    render_region: &IVector4,
) -> Result<Array3<f32>> {
    let plan = context.plan;
    let (rows, columns) = window(block, origin(&plan.frame.full));
    let first = [columns.start as u32, rows.start as u32];
    // A block that covers the whole source, as the exact regions of a frame often do, reads it in place: a copy of a
    // full frame took 2 ms before its preparation could start.
    let behind = source.behind.as_deref().map(|behind| {
        if (rows.len(), columns.len()) == source.coc.dim() {
            Cow::Borrowed(behind)
        } else {
            Cow::Owned(surfaces_in_window(
                behind,
                source.coc.dim().1,
                &rows,
                &columns,
            ))
        }
    });
    let block_rgba = if (rows.len(), columns.len()) == (source.rgba.dim().0, source.rgba.dim().1) {
        Cow::Borrowed(&source.rgba)
    } else {
        Cow::Owned(
            source
                .rgba
                .slice(s![rows.clone(), columns.clone(), ..])
                .to_owned(),
        )
    };
    // The frame's own CoC is mostly within the radius already, and then serves as it is.
    if let Some(coc) = even_coc(context, source, block) {
        let picture = EvenSource::new(&block_rgba, coc, plan.max_radius)?;
        let (size, lens) = (
            [columns.len(), rows.len()],
            block_lens(context, block, render_region)?,
        );
        if context.runner.is_cpu() {
            let region = [
                render_region.x - block.x,
                render_region.y - block.y,
                render_region.z - block.x,
                render_region.w - block.y,
            ];
            let region = region.map(|at| at as usize);
            if let Some(output) =
                convolve(picture, size, region, coc, &lens, context.aperture)?
            {
                return checked(output, block);
            }
        }
        let output = context
            .runner
            .gather_even_frame(
                picture,
                size,
                coc,
                plan.max_radius,
                plan.budget,
                &lens,
                context.aperture,
            )
            .await?;
        return checked(output, block);
    }
    let whole_coc = source
        .coc
        .as_slice()
        .filter(|_| (rows.len(), columns.len()) == source.coc.dim());
    let largest_of = |coc: &[f32]| {
        largest_magnitude(&crate::parallel::map_bands(coc.len(), 1, |band| {
            largest_magnitude(&coc[band])
        }))
    };
    let whole_largest = whole_coc
        .map(largest_of)
        .filter(|largest| *largest <= plan.max_radius);
    let block_coc = if whole_largest.is_some() {
        Cow::Borrowed(&source.coc)
    } else {
        Cow::Owned(bound_coc(
            source.coc.slice(s![rows, columns]).to_owned(),
            plan.max_radius,
        ))
    };
    let pixels = source.rgba.as_slice().ok_or(Error::NonContiguousArray)?;
    let around = context.around.get_or_init(|| {
        let (height, width, channels) = source.rgba.dim();
        LightAround::new(pixels, (width, height, channels))
    });
    let lens = block_lens(context, block, render_region)?;
    let trees = plan.budget.uses_integrals().then(|| {
        let largest =
            whole_largest.unwrap_or_else(|| largest_of(block_coc.as_slice().unwrap_or_default()));
        node_deviations(
            largest,
            context.aperture,
            Some(&lens),
        )
    });
    let (features, prepared, layers) = context
        .runner
        .classify_and_prepare(
            &block_rgba,
            &block_coc,
            behind.as_deref(),
            (around, first),
            [block.x, block.y],
            plan.max_radius,
            trees,
        )
        .await?;
    let skipped = context
        .gather_cells
        .map(|cells| skipped_quadrants(cells, &plan.frame.full, block));
    let output = context
        .runner
        .gather_adaptive_frame_with_transmittance(
            &block_rgba,
            &prepared,
            &features,
            plan.max_radius,
            plan.budget,
            &lens,
            context.aperture,
            Some(&layers),
            skipped.as_deref(),
            context.settings.render.is_matte,
            context.dim_border.map(|border| DimLight {
                kept: [
                    border.kept.x - block.x,
                    border.kept.y - block.y,
                    border.kept.z - block.x,
                    border.kept.w - block.y,
                ],
                limit: border.limit,
            }),
        )
        .await?;
    context.runner.keep_resident(layers, prepared);
    checked(output, block)
}

/// Returns `output` when it has the size of `block`.
///
/// # Errors
/// Returns `InvalidDimensions` when it has not.
fn checked(output: Array3<f32>, block: &IVector4) -> Result<Array3<f32>> {
    let (width, height) = region_size(block)?;
    if output.dim() == (height, width, GATHER_OUTPUT_CHANNELS) {
        Ok(output)
    } else {
        Err(Error::InvalidDimensions)
    }
}

/// Returns the lens settings of a `block` of which `render_region` is kept.
///
/// # Errors
/// Returns an error when the block is empty or too large.
fn block_lens(
    context: &RenderContext<'_>,
    block: &IVector4,
    render_region: &IVector4,
) -> Result<ConvolveSettings> {
    let (width, height) = region_size(block)?;
    // The block's absolute bounds are the gather origin, while the lens centre stays at its screen-space position.
    let specs = RenderSpecs {
        full_region: *block,
        render_region: *render_region,
    };
    let mut lens = settings_to_convolve_settings(
        context.settings,
        &specs,
        context.filter_resolution,
        gpu_pixel_count(width, height)?,
    );
    let process = grow_clamped(render_region, FOCUS_REPAIR_HALO, block);
    lens.process_region = glam::IVec4::new(process.x, process.y, process.z, process.w);
    Ok(lens)
}

/// Returns the CoC of every pixel of `source` when they are all blurred alike behind the focal plane and `block` can be
/// gathered as such a frame. Blurs so small that the place of a pixel can change them go the way of any other frame.
fn even_coc(context: &RenderContext<'_>, source: &SourceFrame, block: &IVector4) -> Option<f32> {
    let coc = source.coc.first().copied().filter(|_| source.even)?;
    let fits = context.plan.budget.uses_integrals()
        && context.gather_cells.is_none()
        && block.z - block.x > 1
        && block.w - block.y > 1;
    (fits && coc <= -SMALL_BLUR * MOST_PIXEL_DISC).then_some(coc)
}

/// Returns the largest magnitude of `values`, 0 without any.
fn largest_magnitude(values: &[f32]) -> f32 {
    values
        .iter()
        .fold(0.0, |largest, value| largest.max(value.abs()))
}

#[cfg(test)]
/// Tests for the core span iteration.
mod tests {
    use super::*;

    #[test]
    /// Verifies spans are aligned to the grid, clipped to the end and contiguous.
    fn spans_align_to_the_grid_and_clip_to_the_end() {
        assert_eq!(core_spans(5, 40, 16), vec![(0, 16), (16, 32), (32, 40)]);
        assert_eq!(core_spans(16, 32, 16), vec![(16, 32)]);
        assert_eq!(core_spans(-3, 3, 16), vec![(-16, 0), (0, 3)]);
    }

    #[test]
    /// Verifies the unlimited core size yields one span from the start to the end.
    fn unlimited_core_gives_one_span() {
        assert_eq!(core_spans(7, 90, i32::MAX), vec![(7, 90)]);
    }
}

//! Dispatches the post pass on the WGPU runner: the lateral chromatic aberration resample, then the diffusion and
//! bloom scatter passes, in one submission.
use super::{PostParams, WgpuRunner};
use crate::abort::get_aborted;
use crate::error::{Error, Result};
use crate::post::{Aberration, BLOOM_KNEE, Scatter, ScatterPass};
use crate::runners::wgpu::{dispatch_pass, receipts::Receipts};
use ndarray::{ArrayViewMut3, Axis, s};
use std::ops::Range;

/// Threads per workgroup edge of the post shader.
const WORKGROUP_EDGE: u32 = 8;
/// Floats per RGBA pixel.
const RGBA_CHANNELS: usize = 4;
/// Bytes per RGBA pixel.
const PIXEL_BYTES: u64 = (RGBA_CHANNELS * std::mem::size_of::<f32>()) as u64;

/// The four compute pipelines of the post shader.
#[derive(Debug, Clone)]
pub(super) struct PostPipelines {
    /// Spreads the colours along the line from the centre.
    aberrate: wgpu::ComputePipeline,
    /// Halves a level.
    downsample: wgpu::ComputePipeline,
    /// Adds the upsampled coarser level to a level.
    upsample: wgpu::ComputePipeline,
    /// Writes the frame from the original and the halo.
    composite: wgpu::ComputePipeline,
}

impl PostPipelines {
    /// Compiles the post shader once and creates one pipeline per entry point.
    fn new(device: &wgpu::Device) -> Self {
        let shader = super::pipelines::shader_module(
            device,
            wgpu::ShaderModuleDescriptor {
                label: Some("Native adaptive post"),
                source: wgpu::ShaderSource::Wgsl(crate::kernel::wgsl(
                    crate::kernel::ADAPTIVE_POST_WGSL,
                    "adaptive_post.wgsl",
                )),
            },
        );
        let make = |entry_point| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: None,
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        Self {
            aberrate: make("aberrate"),
            downsample: make("downsample"),
            upsample: make("upsample_accumulate"),
            composite: make("composite"),
        }
    }
}

/// Returns `image` as RGBA floats, borrowed when it already is one contiguous RGBA block; channels the image does
/// not have are zero, and alpha is one.
fn rgba_from_view<'a>(image: &'a ndarray::ArrayView3<'_, f32>) -> std::borrow::Cow<'a, [f32]> {
    let (height, width, channels) = image.dim();
    if channels == RGBA_CHANNELS
        && let Some(values) = image.to_slice()
    {
        return values.into();
    }
    let row_values = width * RGBA_CHANNELS;
    let mut rgba = vec![0.0; height * row_values];
    crate::parallel::fill_bands(&mut rgba, row_values, |start, band| {
        for (offset, target) in band.chunks_exact_mut(row_values).enumerate() {
            let row = image.index_axis(Axis(0), start / row_values + offset);
            if channels == RGBA_CHANNELS
                && let Some(values) = row.as_slice()
            {
                target.copy_from_slice(values);
                continue;
            }
            for (target, pixel) in target
                .as_chunks_mut::<RGBA_CHANNELS>()
                .0
                .iter_mut()
                .zip(row.rows())
            {
                target[RGBA_CHANNELS - 1] = 1.0;
                for (target, value) in target.iter_mut().zip(pixel) {
                    *target = *value;
                }
            }
        }
    });
    rgba.into()
}

/// Writes the channels `image` has from the RGBA floats `rgba`, whose rows are `row_pixels` long and hold the first
/// column of `image` at `first_column`. Rows are written in bands on several threads.
fn write_rgba(
    image: &mut ArrayViewMut3<'_, f32>,
    rgba: &[f32],
    row_pixels: usize,
    first_column: usize,
) {
    let (height, width, channels) = image.dim();
    let row_values = row_pixels * RGBA_CHANNELS;
    let columns = first_column * RGBA_CHANNELS..(first_column + width) * RGBA_CHANNELS;
    let band = height.div_ceil(crate::parallel::thread_count()).max(1);
    let columns = &columns;
    crate::parallel::run_all(
        image
            .axis_chunks_iter_mut(Axis(0), band)
            .zip(rgba.chunks(band * row_values))
            .map(|(mut image, rgba)| {
                move || {
                    for (mut row, source) in image
                        .axis_iter_mut(Axis(0))
                        .zip(rgba.chunks_exact(row_values))
                    {
                        let source = &source[columns.clone()];
                        if channels == RGBA_CHANNELS
                            && let Some(values) = row.as_slice_mut()
                        {
                            values.copy_from_slice(source);
                            continue;
                        }
                        for (mut pixel, source) in row
                            .rows_mut()
                            .into_iter()
                            .zip(source.as_chunks::<RGBA_CHANNELS>().0)
                        {
                            for (value, scattered) in pixel.iter_mut().zip(source) {
                                *value = *scattered;
                            }
                        }
                    }
                }
            })
            .collect(),
    );
}

/// Returns the size of the next coarser level.
fn halved((width, height): (u32, u32)) -> (u32, u32) {
    (width.div_ceil(2).max(1), height.div_ceil(2).max(1))
}

/// Everything one dispatch of the post shader needs besides its two buffers.
struct Step<'a> {
    /// Pipeline to run.
    pipeline: &'a wgpu::ComputePipeline,
    /// Label of the pass.
    label: &'static str,
    /// Source buffer, binding 1.
    source: &'a wgpu::Buffer,
    /// Target buffer, binding 2.
    target: &'a wgpu::Buffer,
    /// Source and target size in texels.
    sizes: [(u32, u32); 2],
    /// Weights of the target and of the source level, and the amount.
    weights: [f32; 3],
    /// True when the step reads the original frame, so that bloom selects its highlights there.
    reads_original: bool,
}

impl WgpuRunner {
    /// Runs [`Self::post_process_window`] and writes the whole of `image`.
    ///
    /// # Errors
    /// As [`Self::post_process_window`].
    #[cfg(test)]
    pub(crate) async fn post_process(
        &self,
        image: &mut ArrayViewMut3<'_, f32>,
        lateral: Option<(&Aberration, [i32; 2])>,
        passes: &[ScatterPass],
    ) -> Result<()> {
        let (height, width, _) = image.dim();
        self.post_process_window(image, None, lateral, passes, (0..height, 0..width))
            .await
    }

    /// Runs the post pass on `image`, a window of the frame: first the lateral chromatic aberration `lateral`, given
    /// with the full-frame position of the window's first texel, then the scatter `passes`, which move a share of the light into the halo of each in turn; only RGB changes, and light
    /// beyond the window is not scattered into it. Texels beyond the window
    /// clamp to its edge, so the caller widens the window by the reach of each stage. Only the rows and columns
    /// `written` of the window are read back; the rest of `image` keeps its values. With `alphas`, which has the size of
    /// `image` and three channels, the same rows and columns of it get the alpha that belongs to red, green and blue after
    /// the aberration.
    ///
    /// # Errors
    /// Returns `SizeLimitExceeded` when the window does not fit a storage buffer, `AdaptiveCancelled` when aborted,
    /// and a GPU error when the work or the readback fails.
    pub(crate) async fn post_process_window(
        &self,
        image: &mut ArrayViewMut3<'_, f32>,
        alphas: Option<&mut ArrayViewMut3<'_, f32>>,
        lateral: Option<(&Aberration, [i32; 2])>,
        passes: &[ScatterPass],
        (rows, columns): (Range<usize>, Range<usize>),
    ) -> Result<()> {
        let (height, width, _) = image.dim();
        if rows.is_empty() || columns.is_empty() || rows.end > height || columns.end > width {
            return Err(Error::InvalidDimensions);
        }
        if width == 0 || height == 0 {
            return Err(Error::InvalidDimensions);
        }
        let size = (
            u32::try_from(width).map_err(|_| Error::SizeLimitExceeded)?,
            u32::try_from(height).map_err(|_| Error::SizeLimitExceeded)?,
        );
        let bytes = u64::from(size.0) * u64::from(size.1) * PIXEL_BYTES;
        // The alphas are written behind the picture.
        let alphas = alphas.filter(|_| lateral.is_some());
        let shifted_bytes = if alphas.is_some() { 2 * bytes } else { bytes };
        if shifted_bytes > self.device.limits().max_storage_buffer_binding_size {
            return Err(Error::SizeLimitExceeded);
        }
        if get_aborted() {
            return Err(Error::AdaptiveCancelled);
        }
        let pipelines = self.post.get_or_init(|| PostPipelines::new(&self.device));
        let view = image.view();
        let rgba = rgba_from_view(&view);
        // Every pass writes the whole of its target, so memory of the last render can hold them.
        let frame_buffer = || self.gpu_buffer("Post frame", bytes);
        let mut used = Vec::new();
        let mut frame = frame_buffer();
        let receipts = Receipts::default();
        self.write_rows(&frame, bytemuck::cast_slice(&rgba), (1, 1), &receipts)?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Post pass"),
            });
        let mut keep_alive: Vec<Box<dyn std::any::Any>> = Vec::new();
        if let Some((aberration, origin)) = lateral {
            let shifted = self.gpu_buffer("Post frame", shifted_bytes);
            let params = aberration_params(aberration, origin, size, alphas.is_some());
            let uniform = self.uniform_buffer("Post parameters", bytemuck::bytes_of(&params));
            let bind_group = self.buffer_bind_group(
                "Post aberrate",
                &pipelines.aberrate,
                &[(0, &uniform), (1, &frame), (2, &shifted)],
            );
            dispatch_pass(
                &mut encoder,
                "Post aberrate",
                &pipelines.aberrate,
                &bind_group,
                [
                    size.0.div_ceil(WORKGROUP_EDGE),
                    size.1.div_ceil(WORKGROUP_EDGE),
                ],
            );
            keep_alive.push(Box::new((uniform, bind_group)));
            used.push(std::mem::replace(&mut frame, shifted));
        }
        for pass in passes {
            used.extend(self.encode_scatter(
                &mut encoder,
                pipelines,
                &frame,
                size,
                pass,
                &mut keep_alive,
            ));
        }
        let row_bytes = u64::from(size.0) * PIXEL_BYTES;
        let read_bytes = rows.len() as u64 * row_bytes;
        let staged = if alphas.is_some() {
            2 * read_bytes
        } else {
            read_bytes
        };
        let staging = self.readback_buffer("Post readback", staged);
        encoder.copy_buffer_to_buffer(
            &frame,
            rows.start as u64 * row_bytes,
            &staging,
            0,
            read_bytes,
        );
        if alphas.is_some() {
            encoder.copy_buffer_to_buffer(
                &frame,
                bytes + rows.start as u64 * row_bytes,
                &staging,
                read_bytes,
                read_bytes,
            );
        }
        let (sender, receiver) = futures_channel::oneshot::channel();
        encoder.map_buffer_on_submit(&staging, wgpu::MapMode::Read, .., |result| {
            crate::runners::wgpu::complete_readback(sender, result);
        });
        self.submit_with_receipt(encoder, "post pass", &receipts);
        self.wait_for_gpu()?;
        receipts.check().await?;
        receiver.await??;
        let view = staging.slice(..).get_mapped_range()?;
        let (picture, behind) = view.split_at(read_bytes as usize);
        write_rgba(
            &mut image.slice_mut(s![rows.clone(), columns.clone(), ..]),
            bytemuck::cast_slice(picture),
            width,
            columns.start,
        );
        if let Some(alphas) = alphas {
            write_rgba(
                &mut alphas.slice_mut(s![rows, columns.clone(), ..]),
                bytemuck::cast_slice(behind),
                width,
                columns.start,
            );
        }
        drop(view);
        staging.unmap();
        drop(keep_alive);
        used.extend([frame, staging]);
        self.keep_buffers(used);
        Ok(())
    }

    /// Records the pyramid of one pass over `frame`: downsample to the coarsest level, add the levels back up
    /// from the coarsest, and composite into `frame`. Uniforms and bind groups that the recorded passes use are
    /// pushed on `keep_alive`, and the buffers of the levels are returned.
    fn encode_scatter(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipelines: &PostPipelines,
        frame: &wgpu::Buffer,
        frame_size: (u32, u32),
        pass: &ScatterPass,
        keep_alive: &mut Vec<Box<dyn std::any::Any>>,
    ) -> Vec<wgpu::Buffer> {
        let mut sizes = vec![frame_size];
        for _ in 0..pass.levels {
            let last = sizes.last().copied().unwrap_or(frame_size);
            sizes.push(halved(last));
        }
        let levels: Vec<wgpu::Buffer> = sizes[1..]
            .iter()
            .map(|(width, height)| {
                self.gpu_buffer(
                    "Post level",
                    u64::from(*width) * u64::from(*height) * PIXEL_BYTES,
                )
            })
            .collect();
        let top = pass.levels as usize;
        let buffer_of = |index: usize| {
            if index == 0 {
                frame
            } else {
                &levels[index - 1]
            }
        };
        let mut steps = Vec::new();
        for index in 1..=top {
            steps.push(Step {
                pipeline: &pipelines.downsample,
                label: "Post downsample",
                source: buffer_of(index - 1),
                target: buffer_of(index),
                sizes: [sizes[index - 1], sizes[index]],
                weights: [0.0; 3],
                reads_original: index == 1,
            });
        }
        for index in (1..top).rev() {
            let coarse = if index + 1 == top {
                pass.weight(pass.levels)
            } else {
                1.0
            };
            steps.push(Step {
                pipeline: &pipelines.upsample,
                label: "Post upsample",
                source: buffer_of(index + 1),
                target: buffer_of(index),
                sizes: [sizes[index + 1], sizes[index]],
                weights: [pass.weight(index as u32), coarse, 0.0],
                reads_original: false,
            });
        }
        steps.push(Step {
            pipeline: &pipelines.composite,
            label: "Post composite",
            source: buffer_of(1),
            target: frame,
            sizes: [sizes[1], sizes[0]],
            weights: [0.0, 0.0, pass.amount],
            reads_original: true,
        });
        for step in &steps {
            let params = post_params(pass, step);
            let uniform = self.uniform_buffer("Post parameters", bytemuck::bytes_of(&params));
            let bind_group = self.buffer_bind_group(
                step.label,
                step.pipeline,
                &[(0, &uniform), (1, step.source), (2, step.target)],
            );
            dispatch_pass(
                encoder,
                step.label,
                step.pipeline,
                &bind_group,
                [
                    step.sizes[1].0.div_ceil(WORKGROUP_EDGE),
                    step.sizes[1].1.div_ceil(WORKGROUP_EDGE),
                ],
            );
            keep_alive.push(Box::new((uniform, bind_group)));
        }
        levels
    }
}

/// Builds the uniform parameters of one step. Only the steps that read the original frame select the highlights.
fn post_params(pass: &ScatterPass, step: &Step<'_>) -> PostParams {
    let [source, target] = step.sizes;
    let threshold = match pass.scatter {
        Scatter::Highlights { threshold } if step.reads_original => Some(threshold),
        _ => None,
    };
    PostParams {
        sizes: [source.0, source.1, target.0, target.1],
        weights: [step.weights[0], step.weights[1], step.weights[2], 0.0],
        bloom: [
            threshold.unwrap_or(0.0),
            threshold.map_or(0.0, |value| value * BLOOM_KNEE),
            f32::from(u8::from(threshold.is_some())),
            0.0,
        ],
        lens: [0.0; 4],
        lateral: [0.0; 4],
        colors: [0.0; 4],
        turn: [0.0; 4],
    }
}

/// Builds the uniform parameters of the aberration resample of a window of `size` texels whose first texel is at the
/// full-frame pixel `origin`. With `alphas`, the alpha of each colour is written as well.
fn aberration_params(
    aberration: &Aberration,
    origin: [i32; 2],
    size: (u32, u32),
    alphas: bool,
) -> PostParams {
    let [red, green, blue] = aberration.places;
    let (sine, cosine) = aberration.swirl.sin_cos();
    PostParams {
        sizes: [size.0, size.1, size.0, size.1],
        weights: [origin[0] as f32, origin[1] as f32, 0.0, 0.0],
        bloom: [0.0; 4],
        lens: [
            aberration.centre[0],
            aberration.centre[1],
            aberration.amount * aberration.half_diagonal(),
            aberration.half_diagonal(),
        ],
        lateral: [
            aberration.gamma,
            aberration.aspect[0],
            aberration.aspect[1],
            0.0,
        ],
        colors: [red, green, blue, aberration.blend],
        turn: [
            cosine,
            sine,
            aberration.protect,
            f32::from(u8::from(alphas)),
        ],
    }
}

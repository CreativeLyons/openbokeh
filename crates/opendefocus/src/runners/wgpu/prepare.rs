//! Dispatches layer preparation on the WGPU runner: initialization, jump-flood propagation and composition of the near and far layers.
use super::validate_adaptive_inputs;
use super::{PrepareParams, TileFeatures, WgpuRunner};
use crate::abort::get_aborted;
use crate::error::{Error, Result};
use crate::runners::adaptive::{
    CocPolarity, LayerValues, LightAround, PreparedLayers, SurfaceBehind,
};
use crate::runners::wgpu::{dispatch_pass, receipts::Receipts};
use ndarray::{Array2, Array3};
use std::sync::Arc;

/// Floats per pixel of the prepared layer output: near and far `RGBA`, two `CoC` values, two coverages and the edge distance.
const PREPARED_FLOATS_PER_PIXEL: usize = 13;
/// Floats of one layer record, [`AdaptiveLayerPixel`](crate::runners::adaptive::AdaptiveLayerPixel): the prepared output without the edge distance.
const LAYER_FLOATS_PER_PIXEL: usize = 12;
/// Words per pixel of one jump-flood seed buffer: the packed nearest far and exact-focus seeds.
const SEED_WORDS_PER_PIXEL: u64 = 2;
/// Bytes of the edges that the composition keeps for other pixels. Matches `KEPT_EDGES` and `KEPT_WORDS` in the shader.
const KEPT_EDGES_SIZE: u64 = 65536 * 14 * 4;
/// Edge in pixels of the cells that one scout looks for. Matches `SCOUT_CELL` in the shader.
const SCOUT_CELL: u32 = 4;
/// Threads per workgroup edge of the preparation shaders.
const WORKGROUP_EDGE: u32 = 8;
/// Threads per workgroup of the pass that splits mixed pixels.
const SPLIT_GROUP: usize = 64;
/// Workgroups in a row of that pass, which keeps both counts below the device limit. Matches `SPLIT_ROW` in the shader.
const SPLIT_ROW: usize = 1024;
/// GPU buffers of a preparation that the gather binds instead of uploading or building them again.
pub(crate) struct ResidentLayers {
    /// Starts with the layer pixels, in the layout the gather uploads.
    pub(crate) layers: wgpu::Buffer,
    /// Integral trees of the layers, when they were asked for.
    pub(crate) trees: Option<ResidentTrees>,
    /// The copy that the host reads the layers from, mapped as long as they exist.
    readback: wgpu::Buffer,
}

/// Near and far integral trees on the GPU.
pub(crate) struct ResidentTrees {
    /// Node buffers, near and far.
    pub(crate) nodes: [wgpu::Buffer; 2],
    /// Whether the deviation of every node follows the nodes.
    pub(crate) deviations: bool,
    /// Receipt of the job that builds them, which may still run.
    pub(super) receipts: Receipts,
}

/// The preparation pipelines.
struct PreparePipelines<'a> {
    /// Seeds the far background search.
    initialize: &'a wgpu::ComputePipeline,
    /// One jump-flood step.
    jump_flood: &'a wgpu::ComputePipeline,
    /// Composes the near and far layers from the final seeds.
    compose: &'a wgpu::ComputePipeline,
    /// Takes from the near layer what is joined beside it.
    beside: &'a wgpu::ComputePipeline,
    /// Search for joined surfaces from one pixel per cell.
    scout: &'a wgpu::ComputePipeline,
    /// Splits the pixels with known surfaces on both sides of the focal plane.
    split: &'a wgpu::ComputePipeline,
}

/// Returns the jump-flood step sizes from the largest power of two above `max_radius_px` down to one.
fn jump_steps(max_radius_px: f32) -> Vec<u32> {
    let max_radius = max_radius_px.ceil() as u32;
    let mut step = 1u32;
    while step <= max_radius && step <= (u32::MAX / 2) {
        step *= 2;
    }
    let mut steps = Vec::new();
    while step > 0 {
        steps.push(step);
        step /= 2;
    }
    steps
}

impl WgpuRunner {
    /// Split premultiplied source pixels into near/far layers and extend valid
    /// far background under occluders and exactly-focused background beneath
    /// defocused near pixels using a bounded jump-flood search. Focused color
    /// is never copied into the far mip support of focused pixels themselves.
    ///
    /// # Errors
    /// Returns an error when the inputs are invalid, or when a GPU resource cannot be created or read back.
    pub async fn prepare_adaptive_layers(
        &self,
        rgba: &Array3<f32>,
        coc: &Array2<f32>,
        max_radius_px: f32,
        polarity: CocPolarity,
    ) -> Result<PreparedLayers> {
        let (prepared, _, _) = self
            .prepare_resident_layers(rgba, coc, max_radius_px, polarity)
            .await?;
        Ok(prepared)
    }

    /// Like [`Self::prepare_adaptive_layers`], and also returns the GPU buffer of the preparation, which starts with
    /// the layer pixels in the layout the gather uploads, so the gather can bind it instead, and the buffer that the returned layers are read from.
    ///
    /// # Errors
    /// Returns an error when the inputs are invalid, or when a GPU resource cannot be created or read back.
    pub(crate) async fn prepare_resident_layers(
        &self,
        rgba: &Array3<f32>,
        coc: &Array2<f32>,
        max_radius_px: f32,
        polarity: CocPolarity,
    ) -> Result<(PreparedLayers, wgpu::Buffer, wgpu::Buffer)> {
        let pipelines = self.prepare_pipelines()?;
        let (height, width, channels) = rgba.dim();
        if channels != 4 || coc.dim() != (height, width) || width == 0 || height == 0 {
            return Err(Error::InvalidDimensions);
        }
        validate_adaptive_inputs(Some(rgba), coc, max_radius_px)?;
        if get_aborted() {
            return Err(Error::AdaptiveCancelled);
        }
        let (sizes, size) = preparation_sizes(self, width, height)?;
        let inverted_coc =
            (polarity == CocPolarity::NegativeForeground).then(|| coc.mapv(|value| -value));
        let canonical_coc = inverted_coc.as_ref().unwrap_or(coc);
        let inputs = [
            self.storage_buffer(
                "Adaptive layer source color",
                bytemuck::cast_slice(rgba.as_slice().ok_or(Error::NonContiguousArray)?),
            ),
            self.storage_buffer(
                "Adaptive layer source CoC",
                bytemuck::cast_slice(canonical_coc.as_slice().ok_or(Error::NonContiguousArray)?),
            ),
        ];
        let around = LightAround::new(
            rgba.as_slice().ok_or(Error::NonContiguousArray)?,
            (width, height, channels),
        );
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Adaptive near/far preparation encoder"),
            });
        let pending = self.encode_preparation(
            &mut encoder,
            &pipelines,
            [&inputs[0], &inputs[1]],
            None,
            (&around, [0, 0]),
            size,
            max_radius_px,
            sizes,
        );
        self.queue.submit([encoder.finish()]);
        self.wait_for_gpu()?;
        pending.read(width, height).await
    }

    /// Classifies the frame into tiles and prepares its layers, as [`Self::classify_tiles`] and
    /// [`Self::prepare_resident_layers`] with [`CocPolarity::PositiveForeground`] do, with one upload of the inputs and
    /// one submission: separately they uploaded the frame twice and waited for the GPU twice.
    ///
    /// With `behind`, the surfaces of every pixel are known: those in the list are split into their real parts, and
    /// the other pixels hold one side of the focal plane only.
    ///
    /// `around` is the light around in the whole frame, and the column and row in it of the first pixel here.
    ///
    /// With `trees`, the integral trees of the layers are built right behind the preparation, with node deviations when
    /// it holds true, so that the GPU works on them while the host reads the layers.
    ///
    /// # Errors
    /// Returns an error when the inputs are invalid, or when a GPU resource cannot be created or read back.
    #[allow(
        clippy::too_many_arguments,
        reason = "the inputs and limits of one recorded stage"
    )]
    pub(crate) async fn classify_and_prepare(
        &self,
        rgba: &Array3<f32>,
        coc: &Array2<f32>,
        behind: Option<&[SurfaceBehind]>,
        around: (&LightAround, [u32; 2]),
        origin: [i32; 2],
        max_radius_px: f32,
        trees: Option<bool>,
    ) -> Result<(Vec<TileFeatures>, PreparedLayers, ResidentLayers)> {
        let pipelines = self.prepare_pipelines()?;
        let (height, width, channels) = rgba.dim();
        if channels != 4 || coc.dim() != (height, width) || width == 0 || height == 0 {
            return Err(Error::InvalidDimensions);
        }
        validate_adaptive_inputs(Some(rgba), coc, max_radius_px)?;
        if get_aborted() {
            return Err(Error::AdaptiveCancelled);
        }
        let (sizes, size) = preparation_sizes(self, width, height)?;
        let receipts = Receipts::default();
        let inputs = [
            self.uploaded_buffer(
                "Adaptive source color",
                bytemuck::cast_slice(rgba.as_slice().ok_or(Error::NonContiguousArray)?),
                &receipts,
            )?,
            self.uploaded_buffer(
                "Adaptive source CoC",
                bytemuck::cast_slice(coc.as_slice().ok_or(Error::NonContiguousArray)?),
                &receipts,
            )?,
        ];
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Adaptive classification and preparation encoder"),
            });
        let features = self.encode_classification(
            &mut encoder,
            [&inputs[0], &inputs[1]],
            (width, height),
            origin,
            max_radius_px,
        )?;
        let mut layers = self.encode_preparation(
            &mut encoder,
            &pipelines,
            [&inputs[0], &inputs[1]],
            behind,
            around,
            size,
            max_radius_px,
            sizes,
        );
        let submission = self.submit_with_receipt(encoder, "preparation", &receipts);
        self.keep_buffers(inputs.into_iter().chain(std::mem::take(&mut layers.seeds)));
        let trees = trees
            .map(|deviations| {
                let max_storage = self.device.limits().max_storage_buffer_binding_size;
                let topology = self.integral_topology(size.0, size.1, true, max_storage)?;
                let receipts = Receipts::default();
                let nodes = self.build_gpu_integral_trees(
                    &layers.output,
                    &topology,
                    size,
                    deviations,
                    max_storage,
                    &receipts,
                )?;
                Ok::<_, Error>(ResidentTrees {
                    nodes,
                    deviations,
                    receipts,
                })
            })
            .transpose()?;
        self.check_device()?;
        self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })?;
        receipts.check().await?;
        let features = features.read().await?;
        let (prepared, layers, readback) = layers.read(width, height).await?;
        let resident = ResidentLayers {
            layers,
            trees,
            readback,
        };
        Ok((features, prepared, resident))
    }

    /// Keeps the memory of `resident` for the next preparation, and that of the layers `prepared` that came with it. No
    /// gather may use them any more, and `prepared` must have no copies.
    pub(crate) fn keep_resident(&self, resident: ResidentLayers, prepared: PreparedLayers) {
        drop(prepared);
        resident.readback.unmap();
        let trees = resident.trees.map(|trees| trees.nodes);
        self.keep_buffers(
            trees
                .into_iter()
                .flatten()
                .chain([resident.layers, resident.readback]),
        );
    }

    /// Returns the preparation pipelines.
    ///
    /// # Errors
    /// Returns `AdaptiveClassifierUnavailable` when the runner was built without them.
    fn prepare_pipelines(&self) -> Result<PreparePipelines<'_>> {
        Ok(PreparePipelines {
            initialize: self
                .adaptive_prepare_init
                .as_ref()
                .ok_or(Error::AdaptiveClassifierUnavailable)?,
            jump_flood: self
                .adaptive_prepare_jump
                .as_ref()
                .ok_or(Error::AdaptiveClassifierUnavailable)?,
            compose: self
                .adaptive_prepare_compose
                .as_ref()
                .ok_or(Error::AdaptiveClassifierUnavailable)?,
            beside: self
                .adaptive_prepare_beside
                .as_ref()
                .ok_or(Error::AdaptiveClassifierUnavailable)?,
            scout: self
                .adaptive_prepare_scout
                .as_ref()
                .ok_or(Error::AdaptiveClassifierUnavailable)?,
            split: self
                .adaptive_prepare_split
                .as_ref()
                .ok_or(Error::AdaptiveClassifierUnavailable)?,
        })
    }

    /// Creates the uniform buffer of one preparation stage. `behind` is the number of pixels to split, or `None` when
    /// the surfaces of the pixels are not known. `around` are the places in a row of the light around, and the column and
    /// row of the first pixel in its frame.
    fn prepare_params(
        &self,
        (width, height): (u32, u32),
        jump_step: u32,
        max_radius: f32,
        behind: Option<usize>,
        (around_columns, around_origin): (u32, [u32; 2]),
    ) -> wgpu::Buffer {
        self.uniform_buffer(
            "Adaptive layer stage parameters",
            bytemuck::bytes_of(&PrepareParams {
                width,
                height,
                jump_step,
                foreground_positive: 1,
                max_radius,
                measured: u32::from(behind.is_some()),
                behind_count: behind.unwrap_or(0) as u32,
                around_columns,
                around_origin,
                padding: [0; 2],
            }),
        )
    }

    /// Records initialization, the jump-flood passes and composition of a `size` (width, height) frame into
    /// `encoder`, reading the RGBA and canonical CoC buffers `inputs`, and the copy of the prepared layers for
    /// reading back. The pixels in `behind` are split first. `sizes` are the byte sizes of the prepared output and of
    /// one seed buffer.
    #[allow(
        clippy::too_many_arguments,
        reason = "the inputs, sizes and limits of one recorded stage"
    )]
    fn encode_preparation(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipelines: &PreparePipelines<'_>,
        [input_color, input_coc]: [&wgpu::Buffer; 2],
        behind: Option<&[SurfaceBehind]>,
        (around, around_origin): (&LightAround, [u32; 2]),
        size: (u32, u32),
        max_radius_px: f32,
        (output_size, seed_size): (u64, u64),
    ) -> PendingLayers {
        let seed = |label| self.gpu_buffer(label, seed_size);
        let (seed_a, seed_b) = (seed("Adaptive far seed A"), seed("Adaptive far seed B"));
        let output = self.gpu_buffer("Adaptive prepared near and far layers", output_size);
        let staging = self.readback_buffer("Adaptive prepared layer readback", output_size);
        // The composition reads the marks that split pixels leave in the output, so no old ones may be there.
        self.clear_reused(encoder, &output);
        let steps = jump_steps(max_radius_px);
        let (places, columns) = around.places();
        let around_place = (columns as u32, around_origin);
        let places = self.storage_buffer("Adaptive light around", bytemuck::cast_slice(places));
        let init_params = self.prepare_params(
            size,
            0,
            max_radius_px,
            behind.map(<[_]>::len),
            around_place,
        );
        let init_group = self.buffer_bind_group(
            "Adaptive seed initialization bindings",
            pipelines.initialize,
            &[
                (0, &init_params),
                (1, input_color),
                (2, input_coc),
                (4, &seed_a),
                (5, &output),
                (7, &places),
            ],
        );
        let compose_params = self.prepare_params(
            size,
            0,
            max_radius_px,
            behind.map(<[_]>::len),
            around_place,
        );
        // The composition keeps what it found out about joined surfaces in the seeds that are no longer needed.
        let (final_seeds, spare_seeds) = if steps.len().is_multiple_of(2) {
            (&seed_a, &seed_b)
        } else {
            (&seed_b, &seed_a)
        };
        let cells = [size.0.div_ceil(SCOUT_CELL), size.1.div_ceil(SCOUT_CELL)];
        let kept_edges = self.gpu_buffer("Adaptive kept edges", KEPT_EDGES_SIZE + u64::from(cells[0] * cells[1]) * 4);
        // Those of another frame are wrong here.
        self.clear_reused(encoder, &kept_edges);
        let compose_group = self.buffer_bind_group(
            "Adaptive layer composition bindings",
            pipelines.compose,
            &[
                (0, &compose_params),
                (1, input_color),
                (2, input_coc),
                (3, final_seeds),
                (4, spare_seeds),
                (5, &output),
                (7, &places),
                (8, &kept_edges),
            ],
        );
        let scout_group = self.buffer_bind_group(
            "Adaptive scout bindings",
            pipelines.scout,
            &[
                (0, &compose_params),
                (1, input_color),
                (2, input_coc),
                (3, final_seeds),
                (5, &output),
                (8, &kept_edges),
            ],
        );
        let beside_group = self.buffer_bind_group(
            "Adaptive joined surface bindings",
            pipelines.beside,
            &[
                (0, &compose_params),
                (1, input_color),
                (2, input_coc),
                (3, final_seeds),
                (4, spare_seeds),
                (5, &output),
                (8, &kept_edges),
            ],
        );
        let jump_groups: Vec<_> = steps
            .iter()
            .enumerate()
            .map(|(index, &jump_step)| {
                let (seeds_in, seeds_out) = if index % 2 == 0 {
                    (&seed_a, &seed_b)
                } else {
                    (&seed_b, &seed_a)
                };
                let params = self.prepare_params(size, jump_step, max_radius_px, None, around_place);
                let group = self.buffer_bind_group(
                    "Adaptive jump flood bindings",
                    pipelines.jump_flood,
                    &[
                        (0, &params),
                        (2, input_coc),
                        (3, seeds_in),
                        (4, seeds_out),
                        (5, &output),
                    ],
                );
                (params, group)
            })
            .collect();

        let workgroups = [
            size.0.div_ceil(WORKGROUP_EDGE),
            size.1.div_ceil(WORKGROUP_EDGE),
        ];
        if let Some(behind) = behind.filter(|behind| !behind.is_empty()) {
            let list =
                self.storage_buffer("Adaptive surfaces behind", bytemuck::cast_slice(behind));
            let group = self.buffer_bind_group(
                "Adaptive pixel split bindings",
                pipelines.split,
                &[
                    (0, &compose_params),
                    (1, input_color),
                    (2, input_coc),
                    (5, &output),
                    (6, &list),
                ],
            );
            let groups = behind.len().div_ceil(SPLIT_GROUP);
            dispatch_pass(
                encoder,
                "Adaptive split of mixed pixels",
                pipelines.split,
                &group,
                [
                    groups.min(SPLIT_ROW) as u32,
                    groups.div_ceil(SPLIT_ROW) as u32,
                ],
            );
        }
        dispatch_pass(
            encoder,
            "Adaptive far seed initialization",
            pipelines.initialize,
            &init_group,
            workgroups,
        );
        for (_, group) in &jump_groups {
            dispatch_pass(
                encoder,
                "Adaptive bounded background extension",
                pipelines.jump_flood,
                group,
                workgroups,
            );
        }
        dispatch_pass(
            encoder,
            "Adaptive scouts for joined surfaces",
            pipelines.scout,
            &scout_group,
            cells.map(|count| count.div_ceil(WORKGROUP_EDGE)),
        );
        dispatch_pass(
            encoder,
            "Adaptive near/far layer output",
            pipelines.compose,
            &compose_group,
            workgroups,
        );
        dispatch_pass(
            encoder,
            "Adaptive surfaces joined beside a pixel",
            pipelines.beside,
            &beside_group,
            workgroups,
        );
        encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, output_size);
        let (sender, receiver) = futures_channel::oneshot::channel();
        encoder.map_buffer_on_submit(&staging, wgpu::MapMode::Read, .., |result| {
            crate::runners::wgpu::complete_readback(sender, result);
        });
        PendingLayers {
            staging,
            output,
            seeds: vec![seed_a, seed_b, kept_edges],
            receiver,
        }
    }
}

/// Returns the bytes of the layer pixels of a frame of `width` by `height`.
pub(super) fn layers_size((width, height): (u32, u32)) -> u64 {
    u64::from(width) * u64::from(height) * LAYER_FLOATS_PER_PIXEL as u64 * size_of::<f32>() as u64
}

/// Returns the byte sizes of the prepared output and of one seed buffer of a `width` x `height` frame, and the frame
/// size as `u32`.
///
/// # Errors
/// Returns `SizeLimitExceeded` when the frame or a buffer exceeds what the device can bind.
fn preparation_sizes(
    runner: &WgpuRunner,
    width: usize,
    height: usize,
) -> Result<((u64, u64), (u32, u32))> {
    let width = u32::try_from(width).map_err(|_| Error::SizeLimitExceeded)?;
    let height = u32::try_from(height).map_err(|_| Error::SizeLimitExceeded)?;
    let pixels = u64::from(width) * u64::from(height);
    let output_size = pixels * PREPARED_FLOATS_PER_PIXEL as u64 * 4;
    let seed_size = pixels * SEED_WORDS_PER_PIXEL * 4;
    let max_storage = runner.device.limits().max_storage_buffer_binding_size;
    if output_size > max_storage || seed_size > max_storage {
        return Err(Error::SizeLimitExceeded);
    }
    Ok(((output_size, seed_size), (width, height)))
}

/// Prepared layers that a recorded preparation copies for reading back, available once its submission completes.
struct PendingLayers {
    /// Mappable copy of the prepared layers.
    staging: wgpu::Buffer,
    /// The GPU buffer of the preparation, which the gather binds.
    output: wgpu::Buffer,
    /// Seed buffers and kept edges, free once the preparation is submitted.
    seeds: Vec<wgpu::Buffer>,
    /// Completes when the copy is mapped.
    receiver: futures_channel::oneshot::Receiver<std::result::Result<(), wgpu::BufferAsyncError>>,
}

impl PendingLayers {
    /// Waits for the mapping and returns the prepared layers of a `width` x `height` frame, the GPU buffer of the
    /// preparation, and the mapped copy that the layers are read from. The submission that copies them must have been
    /// made.
    ///
    /// # Errors
    /// Returns an error when the mapping fails.
    async fn read(
        self,
        width: usize,
        height: usize,
    ) -> Result<(PreparedLayers, wgpu::Buffer, wgpu::Buffer)> {
        self.receiver.await??;
        let view = Arc::new(self.staging.slice(..).get_mapped_range()?);
        let layers_end = width * height * LAYER_FLOATS_PER_PIXEL * size_of::<f32>();
        let end = width * height * PREPARED_FLOATS_PER_PIXEL * size_of::<f32>();
        let prepared = PreparedLayers {
            width,
            height,
            pixels: LayerValues::mapped(&view, 0..layers_end),
            near_edge_distance: LayerValues::mapped(&view, layers_end..end),
        };
        Ok((prepared, self.output, self.staging))
    }
}

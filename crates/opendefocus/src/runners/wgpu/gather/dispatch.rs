//! Binds the adaptive gather resources, selects its pipeline and runs the pass with readback.
use super::super::{
    LensSpecialization, NEAR_MAP_BINDING, WgpuRunner, buffer_entry, receipts::Receipts, view_entry,
};
use super::{completion, even::EvenSource, sparse::SparseFrame, strips::Work};
use crate::error::Result;
use ndarray::Array3;

/// The answer of the GPU when a buffer can be read.
pub(super) type Mapped =
    futures_channel::oneshot::Receiver<std::result::Result<(), wgpu::BufferAsyncError>>;

/// Every resource the gather shader binds, borrowed for the lifetime of one dispatch.
#[derive(Clone, Copy)]
pub(super) struct GatherBindings<'a> {
    /// Uniform with frame, tile and sample parameters (binding 0).
    pub(super) params: &'a wgpu::Buffer,
    /// Clamped linear sampler (binding 1).
    pub(super) sampler: &'a wgpu::Sampler,
    /// Output storage buffer (binding 2).
    pub(super) output: &'a wgpu::Buffer,
    /// Source image view (binding 3, and 14 when there is no aperture).
    pub(super) source_view: &'a wgpu::TextureView,
    /// Near layer colour view (binding 4).
    pub(super) near_color_view: &'a wgpu::TextureView,
    /// Far layer colour view (binding 5).
    pub(super) far_color_view: &'a wgpu::TextureView,
    /// Near layer metadata view (binding 6).
    pub(super) near_metadata_view: &'a wgpu::TextureView,
    /// Far layer metadata view (binding 7).
    pub(super) far_metadata_view: &'a wgpu::TextureView,
    /// Tile classes (binding 8).
    pub(super) classes: &'a wgpu::Buffer,
    /// Sample offset table (binding 9).
    pub(super) sample_offsets: &'a wgpu::Buffer,
    /// Packed near/far search radii per tile (binding 10).
    pub(super) search_radii: &'a wgpu::Buffer,
    /// Lens uniform (binding 11).
    pub(super) lens: &'a wgpu::Buffer,
    /// What tells whether the gather is slow and has to run in strips, or `None` for one job.
    pub(super) work: Option<Work<'a>>,
    /// Near and far integral hierarchies (bindings 12 and 13).
    pub(super) integral_nodes: [&'a wgpu::Buffer; 2],
    /// Aperture mip chain view, or the source view when there is no aperture (binding 14).
    pub(super) aperture_view: &'a wgpu::TextureView,
    /// Aperture integral bounds, or the unused circle bounds (binding 15).
    pub(super) aperture_bounds: &'a wgpu::Buffer,
    /// Exclusive subtree end of each integral node (binding 16).
    pub(super) topology: &'a wgpu::Buffer,
    /// Near map view, or the source view without eclipsed bokeh (binding 19).
    pub(super) near_map_view: &'a wgpu::TextureView,
}

impl<'a> GatherBindings<'a> {
    /// Returns the bind group entries in binding order.
    fn entries(&self) -> Vec<wgpu::BindGroupEntry<'a>> {
        vec![
            buffer_entry(0, self.params),
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(self.sampler),
            },
            buffer_entry(2, self.output),
            view_entry(3, self.source_view),
            view_entry(4, self.near_color_view),
            view_entry(5, self.far_color_view),
            view_entry(6, self.near_metadata_view),
            view_entry(7, self.far_metadata_view),
            buffer_entry(8, self.classes),
            buffer_entry(10, self.search_radii),
            buffer_entry(9, self.sample_offsets),
            buffer_entry(11, self.lens),
            view_entry(14, self.aperture_view),
            buffer_entry(12, self.integral_nodes[0]),
            buffer_entry(13, self.integral_nodes[1]),
            buffer_entry(15, self.aperture_bounds),
            buffer_entry(16, self.topology),
            view_entry(NEAR_MAP_BINDING, self.near_map_view),
        ]
    }
}

/// The pipelines of one gather variant.
#[derive(Debug, Clone)]
pub(in crate::runners::wgpu) struct GatherPipelines {
    /// The gather over every requested pixel.
    pub(in crate::runners::wgpu) gather: wgpu::ComputePipeline,
    /// The exact far occlusion pass, run before the gather: it leaves in each pixel's output slots the far sources
    /// that a nearer far surface hides there, which the gather subtracts. It is a separate pipeline so that the
    /// exact gather keeps its register budget; Fast has none.
    pub(in crate::runners::wgpu) far_occlusion: Option<wgpu::ComputePipeline>,
}

impl WgpuRunner {
    /// Returns the convolution pipelines for the gather variant, creating them on first use.
    /// Exact Accurate gathers use the integral traversal, with specialisations for the plain circle.
    pub(super) fn gather_pipeline(
        &self,
        use_integrals: bool,
        plain_circle: bool,
        fused_capped_circle: bool,
        sparse: bool,
        lens: LensSpecialization,
    ) -> GatherPipelines {
        let (cell, high, plain, fused) = if use_integrals && plain_circle {
            if fused_capped_circle {
                (&self.adaptive_convolution_circle_fused, true, true, true)
            } else {
                (&self.adaptive_convolution_circle, true, true, false)
            }
        } else {
            let create = || {
                Self::create_gather_pipelines(
                    &self.device,
                    use_integrals,
                    false,
                    false,
                    sparse,
                    lens,
                )
            };
            // A poisoned lock still holds a valid cache: entries are inserted whole.
            if use_integrals {
                return self
                    .adaptive_convolution_high
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .entry((lens, sparse))
                    .or_insert_with(create)
                    .clone();
            }
            return self
                .adaptive_convolution_sampled
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .entry(lens)
                .or_insert_with(create)
                .clone();
        };
        cell[usize::from(lens.eclipsed) + 2 * usize::from(sparse)]
            .get_or_init(|| {
                Self::create_gather_pipelines(&self.device, high, plain, fused, sparse, lens)
            })
            .clone()
    }

    /// Returns the streamed Accurate gather pipeline specialized for `lens`, creating it on first use.
    pub(in crate::runners::wgpu) fn stream_pipeline(
        &self,
        lens: LensSpecialization,
    ) -> wgpu::ComputePipeline {
        // A poisoned lock still holds a valid cache: entries are inserted whole.
        self.adaptive_convolution_stream_high
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(lens)
            .or_insert_with(|| Self::create_adaptive_streaming_convolution(&self.device, lens))
            .clone()
    }

    /// Dispatches the gather over a `width` by `height` frame and reads the five-channel result back. `receipts` holds
    /// those of the jobs before it, which are checked with its own. With `even`, the source of a frame of one blur behind
    /// the focal plane, only the far occlusion pass runs, and the pixels are finished while they are read.
    ///
    /// # Errors
    /// Returns an error when the GPU work fails, did not complete or the readback cannot be mapped, and `AdaptiveCancelled`
    /// when an abort is requested between two strips.
    pub(super) async fn run_gather(
        &self,
        pipelines: &GatherPipelines,
        bindings: &GatherBindings<'_>,
        (width, height): (u32, u32),
        output_size: u64,
        sparse: Option<&SparseFrame>,
        even: Option<EvenSource<'_>>,
        receipts: &Receipts,
    ) -> Result<Array3<f32>> {
        let staging = self.readback_buffer("Adaptive gather readback", output_size);
        let in_strips = match bindings.work {
            Some(work) => {
                let target = (&staging, output_size);
                self.gather_strips(
                    pipelines,
                    bindings,
                    work,
                    (width, height),
                    sparse,
                    target,
                    receipts,
                )
                .await?
            }
            None => None,
        };
        if let Some(mapped) = in_strips {
            mapped.await??;
        } else {
            let whole = (width, height);
            self.gather_at_once(
                pipelines,
                bindings,
                whole,
                sparse,
                even.is_some(),
                receipts,
                &staging,
            )
            .await?;
        }
        let view = staging.slice(..).get_mapped_range()?;
        let output = Array3::from_shape_vec(
            (
                height as usize,
                width as usize,
                super::GATHER_OUTPUT_CHANNELS,
            ),
            match even {
                Some(even) => even.finished(bytemuck::cast_slice(&view)),
                None => crate::parallel::copied(bytemuck::cast_slice::<u8, f32>(&view)),
            },
        )?;
        drop(view);
        staging.unmap();
        self.keep_buffers([staging]);
        Ok(output)
    }

    /// Gathers a whole frame of `width` by `height` as one job and copies it to `staging`, which can be read then. With
    /// `is_even` only the far occlusion pass runs.
    ///
    /// # Errors
    /// Returns an error when the GPU work fails, did not complete or the readback cannot be mapped.
    async fn gather_at_once(
        &self,
        pipelines: &GatherPipelines,
        bindings: &GatherBindings<'_>,
        (width, height): (u32, u32),
        sparse: Option<&SparseFrame>,
        is_even: bool,
        receipts: &Receipts,
        staging: &wgpu::Buffer,
    ) -> Result<()> {
        let marks_size = completion::marks_size(width, height);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Adaptive circular gather encoder"),
            });
        // Pixels that the gather skips stay zero.
        self.clear_reused(&mut encoder, bindings.output);
        encoder.clear_buffer(
            bindings.output,
            bindings.output.size() - marks_size,
            Some(marks_size),
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Adaptive smooth/detail gathers"),
                timestamp_writes: None,
            });
            let group = self.gather_bind_group(pipelines, bindings);
            // The gather reads what the far occlusion pass leaves in its output slots, so that pass runs first.
            let own = || {
                let last = (!is_even).then_some(&pipelines.gather);
                pipelines.far_occlusion.iter().chain(last)
            };
            let count = [width, height].map(|side| side.div_ceil(completion::GROUP_SIDE));
            Self::dispatch_gather(&mut pass, own(), &group, count);
            if let Some(sparse) = sparse {
                self.refine(&mut pass, bindings, [width, height], sparse);
                Self::dispatch_gather(&mut pass, own(), &group, count);
            }
        }
        encoder.copy_buffer_to_buffer(bindings.output, 0, staging, 0, staging.size());
        let (marks, marks_mapped) = self.read_marks(&mut encoder, bindings, marks_size);
        let pixels_mapped = Self::map_for_reading(&encoder, staging);
        // The web has no clock here.
        let start = (!cfg!(target_arch = "wasm32")).then(std::time::Instant::now);
        self.submit_with_receipt(encoder, "gather", receipts);
        self.wait_for_gpu()?;
        let elapsed = start.map_or(std::time::Duration::ZERO, |start| start.elapsed());
        pixels_mapped.await??;
        marks_mapped.await??;
        completion::check(
            bytemuck::cast_slice(&marks.slice(..).get_mapped_range()?),
            [pipelines.far_occlusion.is_some(), !is_even],
            elapsed,
        )?;
        receipts.check().await
    }

    /// Returns the bind group of a gather. Both pipelines of a variant share one explicit layout, so one serves them.
    pub(super) fn gather_bind_group(
        &self,
        pipelines: &GatherPipelines,
        bindings: &GatherBindings<'_>,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Adaptive gather bindings"),
            layout: &pipelines.gather.get_bind_group_layout(0),
            entries: &bindings.entries(),
        })
    }

    /// Adds `pipelines` with `columns` by `rows` workgroups to `pass`, one after the other.
    pub(super) fn dispatch_gather<'a>(
        pass: &mut wgpu::ComputePass<'_>,
        pipelines: impl Iterator<Item = &'a wgpu::ComputePipeline>,
        group: &wgpu::BindGroup,
        [columns, rows]: [u32; 2],
    ) {
        for pipeline in pipelines {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(columns, rows, 1);
        }
    }

    /// Copies the completion marks at the end of the output to memory that can be read once the job is through. That is
    /// new memory: a reused buffer holds the marks of the last gather, which would vouch for work that the system
    /// aborted, copy included.
    pub(super) fn read_marks(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bindings: &GatherBindings<'_>,
        marks_size: u64,
    ) -> (wgpu::Buffer, Mapped) {
        let marks = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Adaptive gather completion marks"),
            size: marks_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let offset = bindings.output.size() - marks_size;
        encoder.copy_buffer_to_buffer(bindings.output, offset, &marks, 0, marks_size);
        let mapped = Self::map_for_reading(encoder, &marks);
        (marks, mapped)
    }

    /// Maps `buffer` for reading once the job of `encoder` is submitted.
    pub(super) fn map_for_reading(encoder: &wgpu::CommandEncoder, buffer: &wgpu::Buffer) -> Mapped {
        let (sender, receiver) = futures_channel::oneshot::channel();
        encoder.map_buffer_on_submit(buffer, wgpu::MapMode::Read, .., |result| {
            crate::runners::wgpu::complete_readback(sender, result);
        });
        receiver
    }
}

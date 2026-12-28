//! Weighs single points of light with the lens of a render, see `dot_grid.wgsl`.
use super::gather::{APERTURE_VIEW, native_lens};
use super::{GatherParams, WgpuRunner, buffer_entry, disc_shift, receipts::Receipts, view_entry};
use crate::convolve_settings::ConvolveSettings;
use crate::error::{Error, Result};
use crate::renders::resize::MipmapBuffer;

/// Cells of a [`Row`]; matches `GRID_ROW_CELLS` in the shader.
pub(crate) const ROW_CELLS: usize = 64;
/// Rows next to each other in a dispatch; matches `GRID_DISPATCH_COLUMNS` in the shader.
const DISPATCH_COLUMNS: u32 = 1024;
/// Most rows that are worked out at once, which come to 256 MB of light.
const MOST_ROWS: usize = 1 << 18;
/// Bytes of the light of a row.
const ROW_BYTES: u64 = (ROW_CELLS * 4 * std::mem::size_of::<f32>()) as u64;

/// Cells at equal steps, each of which adds up the same points. Mirrors `GridRow` in the shader.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct Row {
    /// Place of the first cell, not negative within the frame.
    pub(crate) at: [f32; 2],
    /// Pixels from one cell to the next.
    pub(crate) step: [f32; 2],
    /// First of the points it adds up.
    pub(crate) first_point: u32,
    /// Number of points.
    pub(crate) points: u32,
    /// Number of cells, at most [`ROW_CELLS`].
    pub(crate) cells: u32,
    /// Fills the row up to the size of the shader's.
    pub(crate) padding: u32,
}

/// A point of light. Mirrors `GridPoint` in the shader.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct Point {
    /// Frame pixel.
    pub(crate) place: [f32; 2],
    /// Signed CoC, never 0.
    pub(crate) coc: f32,
    /// Pixels from which on its light does not reach a cell.
    pub(crate) reach: f32,
    /// Light in each channel.
    pub(crate) light: [f32; 4],
}

impl WgpuRunner {
    /// Compiles the pipeline of the test view.
    fn create_dot_grid(&self) -> wgpu::ComputePipeline {
        let shader = super::pipelines::shader_module(
            &self.device,
            wgpu::ShaderModuleDescriptor {
                label: Some("Dot grid"),
                source: wgpu::ShaderSource::Wgsl(crate::kernel::wgsl(
                    crate::kernel::DOT_GRID_WGSL,
                    "adaptive_convolution.wgsl adaptive_image_tile.wgsl dot_grid.wgsl",
                )),
            },
        );
        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Dot grid"),
                layout: None,
                module: &shader,
                entry_point: Some("dot_grid"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
    }

    /// Returns the light of `points` in the cells of `rows`, [`ROW_CELLS`] for each row, with the lens and the `aperture` of a
    /// render.
    ///
    /// # Errors
    /// Returns `AdaptiveCancelled` when the render is stopped between two parts, and an error when the GPU work fails.
    pub(crate) async fn weigh_points(
        &self,
        rows: &[Row],
        points: &[Point],
        lens: &ConvolveSettings,
        aperture: Option<&MipmapBuffer>,
    ) -> Result<Vec<[f32; 4]>> {
        if rows.is_empty() || points.is_empty() {
            return Ok(vec![[0.0; 4]; rows.len() * ROW_CELLS]);
        }
        let mut light = Vec::new();
        for part in rows.chunks(MOST_ROWS) {
            if crate::abort::get_aborted() {
                return Err(Error::AdaptiveCancelled);
            }
            let part = self.weigh_rows(part, points, lens, aperture).await?;
            if rows.len() <= MOST_ROWS {
                return Ok(part);
            }
            light.extend(part);
        }
        Ok(light)
    }

    /// See [`Self::weigh_points`].
    async fn weigh_rows(
        &self,
        rows: &[Row],
        points: &[Point],
        lens: &ConvolveSettings,
        aperture: Option<&MipmapBuffer>,
    ) -> Result<Vec<[f32; 4]>> {
        let bytes = rows.len() as u64 * ROW_BYTES;
        let pipeline = self.dot_grid.get_or_init(|| self.create_dot_grid());
        let shift = disc_shift(Some(lens));
        let params = self.uniform_buffer(
            "Dot grid parameters",
            bytemuck::bytes_of(&GatherParams {
                frame: [0; 4],
                tile_origin: [0; 2],
                source_opaque: 0,
                first_group: 0,
                samples: [0; 4],
                radius: [lens.max_size, 0.0, shift.x, shift.y],
            }),
        );
        let native = native_lens(Some(lens), 1, 1, lens.max_size, aperture);
        let lens_buffer = self.uniform_buffer("Dot grid lens", bytemuck::bytes_of(&native));
        // The simple disc reads no texture, but the shader names one.
        let texture = match aperture {
            Some(aperture) => self.upload_aperture_texture(aperture, Some(lens), false)?,
            None => self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Dot grid without an aperture"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            }),
        };
        let view = texture.create_view(&APERTURE_VIEW);
        let last_mip = aperture.map_or(0, |aperture| aperture.get_images_view().len() - 1);
        let sampler = self.gather_sampler(aperture.is_some(), last_mip as f32);
        let row_buffer = self.storage_buffer("Dot grid rows", bytemuck::cast_slice(rows));
        let point_buffer = self.storage_buffer("Dot grid points", bytemuck::cast_slice(points));
        let output = self.gpu_buffer("Dot grid weights", bytes);
        let lens_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Dot grid lens"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                buffer_entry(0, &params),
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                buffer_entry(2, &output),
                buffer_entry(11, &lens_buffer),
                view_entry(14, &view),
            ],
        });
        let grid_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Dot grid points"),
            layout: &pipeline.get_bind_group_layout(1),
            entries: &[buffer_entry(0, &row_buffer), buffer_entry(1, &point_buffer)],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("Dot grid") });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Dot grid"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &lens_group, &[]);
            pass.set_bind_group(1, &grid_group, &[]);
            let count = rows.len() as u32;
            pass.dispatch_workgroups(count.min(DISPATCH_COLUMNS), count.div_ceil(DISPATCH_COLUMNS), 1);
        }
        let staging = self.readback_buffer("Dot grid readback", bytes);
        encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, bytes);
        let (sender, receiver) = futures_channel::oneshot::channel();
        encoder.map_buffer_on_submit(&staging, wgpu::MapMode::Read, .., |result| {
            super::complete_readback(sender, result);
        });
        let receipts = Receipts::default();
        self.submit_with_receipt(encoder, "dot grid", &receipts);
        self.wait_for_gpu()?;
        receipts.check().await?;
        receiver.await??;
        // The buffer of an earlier render can be larger than asked for.
        let mapped = staging.slice(..).get_mapped_range()?;
        let weights = crate::parallel::copied(bytemuck::cast_slice(&mapped[..bytes as usize]));
        drop(mapped);
        staging.unmap();
        self.keep_buffers([output, staging]);
        Ok(weights)
    }
}

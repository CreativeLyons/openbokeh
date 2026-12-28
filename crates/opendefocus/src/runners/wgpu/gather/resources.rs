//! Small GPU resources shared by the adaptive gather: storage buffers, the source texture, the sampler and the lens uniform.
use super::super::{WgpuRunner, receipts::Receipts};
use crate::convolve_settings::{ConvolveSettings, GlobalFlags};
use crate::error::Result;
use crate::renders::resize::MipmapBuffer;

/// Bytes of one RGBA32F texel.
const RGBA32F_TEXEL_BYTES: u32 = 16;

/// Builds the lens settings the shader reads: the caller's lens, or a neutral one covering the frame.
/// Without an aperture texture the shader gathers a simple disc.
pub(in crate::runners::wgpu) fn native_lens(
    lens: Option<&ConvolveSettings>,
    width: u32,
    height: u32,
    max_radius_px: f32,
    aperture: Option<&MipmapBuffer>,
) -> ConvolveSettings {
    let mut native = lens.copied().unwrap_or_else(|| ConvolveSettings {
        full_region: glam::IVec4::new(0, 0, width as i32, height as i32),
        process_region: glam::IVec4::new(0, 0, width as i32, height as i32),
        resolution: glam::UVec2::new(width, height),
        pixel_aspect: 1.0,
        pixel_aspect_normalizer: 1.0,
        filter_aspect_ratio: 1.0,
        filter_aspect_ratio_normalizer: 1.0,
        max_size: max_radius_px,
        ..Default::default()
    });
    match aperture {
        None => native.flags |= GlobalFlags::SIMPLE_DISC.bits(),
        Some(aperture) if aperture.is_monochrome() => {
            native.flags |= GlobalFlags::MONOCHROME_APERTURE.bits();
        }
        Some(_) => {}
    }
    native.aperture_weight = aperture.map_or(
        glam::Vec4::splat(std::f32::consts::PI),
        MipmapBuffer::weight_in_circle,
    );
    native
}

impl WgpuRunner {
    /// Uploads `data`, tightly packed RGBA32F rows, as a `width` by `height` texture. The receipts of the
    /// jobs go to `receipts`.
    ///
    /// # Errors
    /// Returns an error when the upload memory cannot be mapped.
    pub(super) fn upload_source_texture(
        &self,
        width: u32,
        height: u32,
        data: &[u8],
        receipts: &Receipts,
    ) -> Result<wgpu::Texture> {
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = self.pooled_texture("Adaptive gather source texture", size, 1);
        let row_bytes = width * RGBA32F_TEXEL_BYTES;
        if self.is_cpu() {
            self.queue.write_texture(
                texture.as_image_copy(),
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row_bytes),
                    rows_per_image: Some(height),
                },
                size,
            );
            return Ok(texture);
        }
        // `write_texture` copies the frame on one thread, so the rows go through a buffer that all threads fill.
        let stride = row_bytes.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let rows = self.gpu_buffer(
            "Adaptive gather source rows",
            u64::from(stride) * u64::from(height),
        );
        self.write_rows(&rows, data, (row_bytes as usize, stride as usize), receipts)?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Adaptive gather source encoder"),
            });
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &rows,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: Some(height),
                },
            },
            texture.as_image_copy(),
            size,
        );
        self.submit_with_receipt(encoder, "source texture", receipts);
        self.keep_buffers([rows]);
        Ok(texture)
    }

    /// Creates the clamped linear sampler of the gather. Aperture lookups filter between mips; layer lookups do not.
    pub(in crate::runners::wgpu) fn gather_sampler(&self, use_aperture: bool, max_lod: f32) -> wgpu::Sampler {
        self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Adaptive gather linear sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: if use_aperture {
                wgpu::MipmapFilterMode::Linear
            } else {
                wgpu::MipmapFilterMode::Nearest
            },
            lod_min_clamp: 0.0,
            lod_max_clamp: max_lod,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        })
    }
}

//! Uploads the aperture mip chain and its integral bounds for the adaptive gather.
use super::super::WgpuRunner;
use crate::convolve_settings::ConvolveSettings;
use crate::error::{Error, Result};
use crate::kernel::{APERTURE_GROUP_LEVELS, ApertureMip, build_aperture_groups};
use crate::renders::resize::MipmapBuffer;
use ndarray::ArrayView3;
use wgpu::util::DeviceExt;

/// Bytes of one RGBA32F aperture texel.
const APERTURE_TEXEL_BYTES: u32 = 16;
/// Bytes of one texel of the shapes of coma, which are half floats: GPUs filter those several times faster.
const SHAPE_TEXEL_BYTES: u32 = 8;
/// View of an aperture, whose groups are the layers after the first.
pub(in crate::runners::wgpu) const APERTURE_VIEW: wgpu::TextureViewDescriptor<'static> =
    wgpu::TextureViewDescriptor {
        label: None,
        format: None,
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        usage: None,
        aspect: wgpu::TextureAspect::All,
        base_mip_level: 0,
        mip_level_count: None,
        base_array_layer: 0,
        array_layer_count: None,
    };
/// Largest side of an aperture that gets group layers, which take eleven times its memory. Larger ones are integrated
/// pixel by pixel.
const MAX_GROUPED_SIDE: usize = 512;
/// Flattest aperture that gets group layers, as its long side over its short one. The mips of flatter ones keep too few
/// texels along the short side. Matches `GROUP_MAX_STRETCH` in the gather shader.
const MAX_GROUPED_STRETCH: usize = 4;
/// Layers of an aperture with groups: the aperture, and the means and deviations of every group size.
const GROUPED_LAYERS: u32 = 1 + 2 * APERTURE_GROUP_LEVELS;
/// Channels of an aperture mip.
const APERTURE_CHANNELS: usize = 4;

/// Checks that the mips form a halving chain of finite RGBA images whose base matches the lens filter resolution
/// and fits the texture limit.
///
/// # Errors
/// Returns `InvalidDimensions` when the chain is empty, mismatched or contains non-finite values.
fn validate_aperture_mips(
    mips: &[ArrayView3<'_, f32>],
    lens: &ConvolveSettings,
    max_texture_dimension: usize,
) -> Result<()> {
    let Some(base) = mips.first() else {
        return Err(Error::InvalidDimensions);
    };
    let (base_height, base_width, _) = base.dim();
    if base_height > max_texture_dimension
        || base_width > max_texture_dimension
        || base_width != lens.filter_resolution.x as usize
        || base_height != lens.filter_resolution.y as usize
        || mips.iter().any(|mip| {
            mip.dim().2 != APERTURE_CHANNELS || mip.iter().any(|value| !value.is_finite())
        })
    {
        return Err(Error::InvalidDimensions);
    }
    let (mut expected_width, mut expected_height) = (base_width, base_height);
    for mip in &mips[1..] {
        expected_width = (expected_width / 2).max(1);
        expected_height = (expected_height / 2).max(1);
        if mip.dim() != (expected_height, expected_width, APERTURE_CHANNELS) {
            return Err(Error::InvalidDimensions);
        }
    }
    Ok(())
}

/// Whether the exact gather aggregates nodes through `aperture`: apertures with a mip chain that are not too flat. Axial
/// aberration only scales each channel's aperture, cat's eye and barndoors leave the groups inside their edges as they are,
/// spherical aberration weighs them with its mean, and astigmatism moves them.
pub(super) fn aperture_is_grouped(aperture: &MipmapBuffer) -> bool {
    let resolution = aperture.get_resolution();
    let (long, short) = (resolution.max_element(), resolution.min_element());
    long <= MAX_GROUPED_SIDE
        && long <= short * MAX_GROUPED_STRETCH
        && aperture.get_images_view().len() > 1
}

/// Reads the RGBA texels of an aperture mip.
///
/// # Errors
/// Returns `NonContiguousArray` when the mip cannot be read directly.
fn mip_texels(mip: &ArrayView3<'_, f32>) -> Result<Vec<glam::Vec4>> {
    let values = mip.as_slice().ok_or(Error::NonContiguousArray)?;
    Ok(values
        .as_chunks::<APERTURE_CHANNELS>()
        .0
        .iter()
        .map(|texel| glam::Vec4::from_array(*texel))
        .collect())
}

/// Resolution of an aperture mip as (width, height).
fn mip_resolution(mip: &ArrayView3<'_, f32>) -> glam::UVec2 {
    glam::UVec2::new(mip.dim().1 as u32, mip.dim().0 as u32)
}

/// Rounds a weight, which is never negative, to a half float.
fn to_half(value: f32) -> u16 {
    // Scaled by this, the exponent of a float is that of a half, and what is too small for one rounds to its steps.
    const SCALE: f32 = f32::from_bits((127 - 112) << 23);
    let bits = (value.clamp(0.0, 65504.0) * SCALE).to_bits();
    ((bits + 0xfff + ((bits >> 13) & 1)) >> 13) as u16
}

impl WgpuRunner {
    /// Uploads every mip of `aperture` into one RGBA32F texture. With `grouped` its further layers hold the means and
    /// then the deviations of the aperture weights over groups of pixels. The texture of the runner's cached aperture
    /// is uploaded once and reused.
    ///
    /// # Errors
    /// Returns `MissingLensSettings` without a lens, `InvalidDimensions` for a malformed mip chain,
    /// and `NonContiguousArray` when a mip cannot be uploaded directly.
    pub(in crate::runners::wgpu) fn upload_aperture_texture(
        &self,
        aperture: &MipmapBuffer,
        lens: Option<&ConvolveSettings>,
        grouped: bool,
    ) -> Result<wgpu::Texture> {
        let lens_settings = lens.ok_or(Error::MissingLensSettings)?;
        let mip_views = aperture.get_images_view();
        validate_aperture_mips(
            &mip_views,
            lens_settings,
            self.device.limits().max_texture_dimension_2d as usize,
        )?;
        self.resident_aperture(
            aperture,
            |entry| &mut entry.textures[usize::from(grouped)],
            || {
                let further: Vec<_> = aperture.further_steps().collect();
                self.build_aperture_texture(&mip_views, &further, grouped)
            },
        )
    }

    /// Creates the aperture texture of the validated `mip_views` and writes every mip, those of the `further` shapes of
    /// a table behind them, with the group layers when `grouped`.
    ///
    /// # Errors
    /// Returns `NonContiguousArray` when a mip cannot be uploaded directly.
    fn build_aperture_texture(
        &self,
        mip_views: &[ArrayView3<'_, f32>],
        further: &[Vec<ArrayView3<'_, f32>>],
        grouped: bool,
    ) -> Result<wgpu::Texture> {
        let layers = if grouped { GROUPED_LAYERS } else { 1 };
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Adaptive aperture/filter mip chain"),
            size: wgpu::Extent3d {
                width: mip_views[0].dim().1 as u32,
                height: mip_views[0].dim().0 as u32,
                depth_or_array_layers: layers * (1 + further.len() as u32),
            },
            mip_level_count: mip_views.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: if further.is_empty() {
                wgpu::TextureFormat::Rgba32Float
            } else {
                wgpu::TextureFormat::Rgba16Float
            },
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let steps: Vec<_> = std::iter::once(mip_views)
            .chain(further.iter().map(Vec::as_slice))
            .collect();
        let layers_of = |mips: &[ArrayView3<'_, f32>]| {
            mips.iter()
                .map(|mip| {
                    let texels = mip_texels(mip)?;
                    let resolution = mip_resolution(mip);
                    let groups = grouped.then(|| {
                        build_aperture_groups(&ApertureMip {
                            resolution,
                            pixels: &texels,
                        })
                    });
                    Ok((texels, resolution, groups))
                })
                .collect::<Result<Vec<_>>>()
        };
        let layers_of = &layers_of;
        let tasks: Vec<_> = steps.iter().map(|mips| move || layers_of(mips)).collect();
        let built = crate::parallel::run_all(tasks)
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        for (first, (mip_level, (texels, resolution, groups))) in (0..)
            .step_by(layers as usize)
            .zip(&built)
            .flat_map(|(first, mips)| (0..).zip(mips).map(move |mip| (first, mip)))
        {
            let resolution = *resolution;
            let write = |layer: u32, texels: &[glam::Vec4]| {
                self.write_aperture_layer(&texture, mip_level, first + layer, resolution, texels);
            };
            write(0, texels);
            if let Some(groups) = groups {
                for (layer, means) in (1..).zip(&groups.means) {
                    write(layer, means);
                }
                for (layer, deviations) in (1 + APERTURE_GROUP_LEVELS..).zip(&groups.deviations) {
                    let texels: Vec<_> = deviations
                        .iter()
                        .map(|value| glam::Vec4::splat(*value))
                        .collect();
                    write(layer, &texels);
                }
            }
        }
        Ok(texture)
    }

    /// Writes the `texels` of one mip of one layer of an aperture texture.
    fn write_aperture_layer(
        &self,
        texture: &wgpu::Texture,
        mip_level: u32,
        layer: u32,
        resolution: glam::UVec2,
        texels: &[glam::Vec4],
    ) {
        let halves: Vec<u16>;
        let (bytes, texel): (&[u8], u32) = if texture.format() == wgpu::TextureFormat::Rgba16Float {
            halves = bytemuck::cast_slice::<_, f32>(texels)
                .iter()
                .map(|value| to_half(*value))
                .collect();
            (bytemuck::cast_slice(&halves), SHAPE_TEXEL_BYTES)
        } else {
            (bytemuck::cast_slice(texels), APERTURE_TEXEL_BYTES)
        };
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(resolution.x * texel),
                rows_per_image: Some(resolution.y),
            },
            wgpu::Extent3d {
                width: resolution.x,
                height: resolution.y,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Returns the min/max bounds of the aperture mips that the integral traversal uses to skip empty regions, as a
    /// storage buffer. The bounds of the runner's cached aperture are built once and reused.
    ///
    /// # Errors
    /// Returns `NonContiguousArray` when a mip cannot be read directly, and `SizeLimitExceeded` when the
    /// bounds exceed `max_storage` bytes.
    pub(super) fn upload_aperture_bounds(
        &self,
        aperture: &MipmapBuffer,
        max_storage: u64,
    ) -> Result<wgpu::Buffer> {
        let bounds = self.resident_aperture(
            aperture,
            |entry| &mut entry.bounds,
            || self.build_aperture_bounds(aperture, max_storage),
        )?;
        if bounds.size() > max_storage {
            return Err(Error::SizeLimitExceeded);
        }
        Ok(bounds)
    }

    /// Builds the aperture bounds of [`Self::upload_aperture_bounds`] and uploads them.
    ///
    /// # Errors
    /// Returns `NonContiguousArray` when a mip cannot be read directly, and `SizeLimitExceeded` when the
    /// bounds exceed `max_storage` bytes.
    fn build_aperture_bounds(
        &self,
        aperture: &MipmapBuffer,
        max_storage: u64,
    ) -> Result<wgpu::Buffer> {
        let mip_views = aperture.get_images_view();
        let aperture_pixels = mip_views
            .iter()
            .map(mip_texels)
            .collect::<Result<Vec<_>>>()?;
        let aperture_mips: Vec<_> = aperture_pixels
            .iter()
            .zip(&mip_views)
            .map(|(pixels, mip)| ApertureMip {
                resolution: mip_resolution(mip),
                pixels,
            })
            .collect();
        let mut bounds = crate::kernel::build_aperture_bounds(&aperture_mips);
        bounds.extend(crate::kernel::build_aperture_bounds_layout(&aperture_mips));
        let packed_bounds: Vec<f32> = bounds
            .iter()
            .flat_map(|bound| {
                [
                    bound.min.x,
                    bound.min.y,
                    bound.min.z,
                    bound.min.w,
                    bound.max.x,
                    bound.max.y,
                    bound.max.z,
                    bound.max.w,
                ]
            })
            .collect();
        let bounds_bytes = (packed_bounds.len() as u64) * 4;
        if bounds_bytes == 0 || bounds_bytes > max_storage {
            return Err(Error::SizeLimitExceeded);
        }
        Ok(self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Adaptive aperture integral bounds"),
                contents: bytemuck::cast_slice(&packed_bounds),
                usage: wgpu::BufferUsages::STORAGE,
            }))
    }
}

#[cfg(test)]
/// Tests of the half floats.
mod tests {
    use super::to_half;

    #[test]
    /// Every half float comes back as it is, and other values go to the nearest one.
    fn halves_are_rounded() {
        for half in 0..0x7c00_u16 {
            let value = if half < 0x400 {
                f32::from(half) * 2.0_f32.powi(-24)
            } else {
                f32::from_bits((u32::from(half) << 13) + (112 << 23))
            };
            assert_eq!(to_half(value), half, "{value}");
        }
        for (value, half) in [(1.0, 0x3c00), (1.0004, 0x3c00), (1.0006, 0x3c01), (1.0e9, 0x7bff), (-1.0, 0)] {
            assert_eq!(to_half(value), half, "{value}");
        }
    }
}

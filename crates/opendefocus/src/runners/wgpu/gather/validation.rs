//! Input validation, device-limit checks and CPU-side decisions made before the adaptive gather allocates GPU resources.
use super::super::{TileFeatures, WgpuRunner};
use crate::abort::get_aborted;
use crate::convolve_settings::{ConvolveSettings, NonUniformFlags};
use crate::error::{Error, Result};
use crate::runners::adaptive::{LayerScan, PreparedLayers};
use ndarray::Array3;

/// Edge length in pixels of a gather tile.
const GATHER_TILE_SIZE: i32 = 16;
/// Floats per pixel of the gather output: RGBA plus one auxiliary channel.
const OUTPUT_FLOATS_PER_PIXEL: u64 = super::GATHER_OUTPUT_CHANNELS as u64;
/// Floats per pixel of the prepared layer input.
const LAYER_FLOATS_PER_PIXEL: u64 = 12;
/// Bytes per float.
const FLOAT_BYTES: u64 = 4;
/// CoC radius in pixels above which the fused capped-circle specialization can pay off.
const FUSED_MIN_RADIUS_PX: f32 = 2.0;
/// Smallest CoC radius in pixels of a disc whose edge is weighed in blocks; `EDGE_MIN_RADIUS` in the gather shader.
const EDGE_GROUP_MIN_RADIUS_PX: f32 = 32.0;

/// Frame dimensions and the sizes derived from them for one gather.
pub(super) struct GatherGeometry {
    /// Frame width in pixels.
    pub(super) width: u32,
    /// Frame height in pixels.
    pub(super) height: u32,
    /// Number of gather tiles along x.
    pub(super) tiles_x: u32,
    /// Number of gather tiles along y.
    pub(super) tiles_y: u32,
    /// Offset of the frame inside the global tile grid.
    pub(super) tile_origin: glam::UVec2,
    /// Byte size of the gather output buffer.
    pub(super) output_size: u64,
    /// Largest storage buffer binding the device allows.
    pub(super) max_storage: u64,
}

/// Returns true when `source`, `prepared` and `features` describe the same `width` by `height` frame
/// with `tile_count` tiles and `max_radius_px` is usable.
fn inputs_are_consistent(
    source: &Array3<f32>,
    prepared: &PreparedLayers,
    features: &[TileFeatures],
    max_radius_px: f32,
    tile_count: usize,
) -> bool {
    let (height, width, channels) = source.dim();
    channels == 4
        && width != 0
        && height != 0
        && width == prepared.width
        && height == prepared.height
        && prepared.pixels.len() == width * height
        && prepared.near_edge_distance.len() == width * height
        && max_radius_px.is_finite()
        && max_radius_px >= 0.0
        && features.len() == tile_count
}

impl WgpuRunner {
    /// Validates the gather inputs against each other and the device limits and returns the frame geometry. The values of
    /// the prepared pixels are left to [`LayerScan::valid`].
    ///
    /// # Errors
    /// Returns `InvalidDimensions` for inconsistent inputs, `AdaptiveCancelled` when an abort is requested,
    /// and `SizeLimitExceeded` when the frame does not fit the device.
    pub(super) fn gather_geometry(
        &self,
        source: &Array3<f32>,
        prepared: &PreparedLayers,
        features: &[TileFeatures],
        max_radius_px: f32,
        lens: Option<&ConvolveSettings>,
    ) -> Result<GatherGeometry> {
        let (height, width, _) = source.dim();
        let geometry = self.frame_geometry((width, height), lens)?;
        let tiles = geometry.tiles_x as usize * geometry.tiles_y as usize;
        if !inputs_are_consistent(source, prepared, features, max_radius_px, tiles) {
            return Err(Error::InvalidDimensions);
        }
        Ok(geometry)
    }

    /// Returns the geometry of a gather over a `width` by `height` frame.
    ///
    /// # Errors
    /// Returns `AdaptiveCancelled` when an abort is requested, and `SizeLimitExceeded` when the frame does not fit the
    /// device.
    pub(super) fn frame_geometry(
        &self,
        (width, height): (usize, usize),
        lens: Option<&ConvolveSettings>,
    ) -> Result<GatherGeometry> {
        let tile_origin = lens.map_or(glam::UVec2::ZERO, |lens| {
            glam::UVec2::new(
                lens.full_region.x.rem_euclid(GATHER_TILE_SIZE) as u32,
                lens.full_region.y.rem_euclid(GATHER_TILE_SIZE) as u32,
            )
        });
        let tile_size = GATHER_TILE_SIZE as usize;
        let tiles_x = (width + tile_origin.x as usize).div_ceil(tile_size);
        let tiles_y = (height + tile_origin.y as usize).div_ceil(tile_size);
        if get_aborted() {
            return Err(Error::AdaptiveCancelled);
        }
        let width = u32::try_from(width).map_err(|_| Error::SizeLimitExceeded)?;
        let height = u32::try_from(height).map_err(|_| Error::SizeLimitExceeded)?;
        let tiles_x = u32::try_from(tiles_x).map_err(|_| Error::SizeLimitExceeded)?;
        let tiles_y = u32::try_from(tiles_y).map_err(|_| Error::SizeLimitExceeded)?;
        let pixels = u64::from(width) * u64::from(height);
        let output_size = pixels * OUTPUT_FLOATS_PER_PIXEL * FLOAT_BYTES;
        let tile_count = u64::from(tiles_x) * u64::from(tiles_y);
        let search_radii_size = tile_count * 2 * FLOAT_BYTES;
        let limits = self.device.limits();
        let max_storage = limits.max_storage_buffer_binding_size;
        if width > limits.max_texture_dimension_2d
            || height > limits.max_texture_dimension_2d
            || output_size > max_storage
            || pixels * LAYER_FLOATS_PER_PIXEL * FLOAT_BYTES > max_storage
            || search_radii_size > max_storage
        {
            return Err(Error::SizeLimitExceeded);
        }
        Ok(GatherGeometry {
            width,
            height,
            tiles_x,
            tiles_y,
            tile_origin,
            output_size,
            max_storage,
        })
    }
}

/// Returns the largest CoC magnitude in the tiles.
pub(super) fn largest_coc(features: &[TileFeatures]) -> f32 {
    features
        .iter()
        .flat_map(|tile| &tile.values[..2])
        .fold(0.0, |largest, coc| largest.max(coc.abs()))
}

/// Whether the integral trees carry the deviation of their colours, in a frame whose largest CoC magnitude is
/// `largest_coc`: unless an aperture image decides, when a disc is large enough that weighing nodes at its edge in
/// blocks saves more than it costs, or the spherical aberration weighs nodes by that deviation (it is on and a disc is
/// large enough to show the profile, `SPHERICAL_FADE_FROM` of the shader).
pub(super) fn needs_node_deviations(
    circular: bool,
    largest_coc: f32,
    lens: Option<&ConvolveSettings>,
) -> bool {
    let spherical = lens.is_some_and(|lens| {
        NonUniformFlags::from_bits_retain(lens.non_uniform_flags)
            .contains(NonUniformFlags::SPHERICAL_ENABLED)
            && largest_coc * lens.full_size_scale >= crate::spherical::SPHERICAL_FADE_FROM
    });
    (circular && largest_coc >= EDGE_GROUP_MIN_RADIUS_PX) || spherical
}

/// Returns true when the frame of `scan` is one that the fused capped-circle specialization gathers cheaper than the
/// general circle gather: most near pixels sit at the radius cap.
pub(super) fn capped_pixels_dominate(scan: &LayerScan, max_radius_px: f32) -> bool {
    max_radius_px > FUSED_MIN_RADIUS_PX && scan.capped_pixels_dominate()
}

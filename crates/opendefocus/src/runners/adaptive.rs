//! Adaptive renderer types: prepared near and far layers, the source pyramid, CoC polarity and tile-class packing.
//! The submodules hold the integral, search-radius, subpixel and preview stages.
#[cfg(test)]
/// Deviation of the summed colour in the nodes of the integral trees, the host reference of the GPU tree build.
mod deviation;
/// Integral-tree construction for the exact Accurate gather.
mod integral;
/// Near map of eclipsed bokeh.
mod near_map;
/// Preview and overlay images for prepared layers and classifier tiles.
mod previews;
/// Gather search radii for near and far source tiles.
mod search_radii;
/// Subpixel focus resolution.
mod subpixel;
#[cfg(test)]
/// Tests for the adaptive stage helpers.
mod tests;

#[cfg(test)]
pub(crate) use integral::build_gather_integral_nodes_with_deviations;
pub(crate) use integral::{EMPTY_TOPOLOGY, build_gather_integral_nodes, gather_integral_topology};
pub(crate) use near_map::{NEAR_MAP_LEVELS, NearMap, NearMapPart};
pub use previews::classifier_overlay;
#[cfg(test)]
pub(crate) use search_radii::adaptive_layer_search_radii;
pub(crate) use search_radii::{LayerScan, adaptive_near_far_search_radii};
pub use search_radii::{adaptive_far_search_radii, adaptive_near_search_radii};
pub(crate) use subpixel::resolve_subpixel_focus_with;

use super::wgpu::TileFeatures;
use crate::parallel::{run_all, thread_count};

/// First bit of the four tile-class bits that mark the 8 px quadrants of a tile (row-major) the gather leaves
/// unwritten; `SKIPPED_QUADRANTS_SHIFT` in the gather shader.
pub(crate) const SKIPPED_QUADRANTS_SHIFT: u32 = 26;
/// Bit of a tile's skipped-quadrant mask that has the gather write only the pixels of the tile at even coordinates
/// of the tile grid, and so of the frame; `SPARSE_TILE_BIT` in the gather shader.
pub(crate) const SPARSE_TILE: u32 = 1 << 4;

/// Pack the classifier's blur class and depth-discontinuity bit for the gather.
/// The high bit is reserved so the kernel can select the edge-only sample tier.
pub(crate) fn adaptive_gather_tile_class(feature: &TileFeatures) -> u32 {
    let class = feature.values[9].round().clamp(0.0, 2.0) as u32;
    let depth_edge = (feature.values[8].round() as u32) & 1 != 0;
    class | ((depth_edge as u32) << 31)
}

/// Sign convention for the explicitly supplied `CoC` buffer. Preparation
/// canonicalizes either convention to positive foreground and negative far.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CocPolarity {
    /// The input CoC is positive in front of focus; the sign is already canonical.
    PositiveForeground,
    /// The input CoC is negative in front of focus; preparation flips it to the canonical sign.
    NegativeForeground,
}

/// Prepared per-pixel near and far layers. RGB remains premultiplied linear HDR;
/// valid near `CoC` is canonicalized positive and valid far `CoC` negative.
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct AdaptiveLayerPixel {
    /// Premultiplied linear RGBA of the near layer.
    pub near_rgba: [f32; 4],
    /// Premultiplied linear RGBA of the far layer.
    pub far_rgba: [f32; 4],
    /// Near-layer CoC radius in pixels, canonically positive.
    pub near_coc: f32,
    /// Far-layer CoC radius in pixels, canonically negative.
    pub far_coc: f32,
    /// Near-layer validity: 1 where the layer has geometry at this pixel, 0 otherwise.
    pub near_valid: f32,
    /// Far-layer validity: 1 where the layer has geometry at this pixel, 0 otherwise.
    pub far_valid: f32,
}

/// Light that counts as white, as a multiple of the light around. Matches `AROUND_WHITE` in the shader.
pub(crate) const AROUND_WHITE: f32 = 8.0;
/// Light that black counts for, as a multiple of the light around. Matches `AROUND_DARK` in the shader.
pub const AROUND_DARK: f32 = 0.1;
/// Radius in pixels of the disc that tells the light around, and the pixels read there. Judged by the
/// nearest surfaces alone, the grain of a dark floor passed for lines.
/// With few pixels read, one place hit a small bright rail by chance and its light counted for less all around it.
const AROUND_RADIUS: f32 = 128.0;
/// See [`AROUND_RADIUS`].
const AROUND_TAPS: usize = 256;
/// Pixels between the places where the light around is measured. Matches `AROUND_CELL` in the shader.
const AROUND_CELL: usize = 32;
/// Smallest number of places worth a thread of its own.
const AROUND_SHARE: usize = 64;

/// The light around every pixel of an image, against which its colours are compared. Against fixed limits, the same shot
/// showed other edges when it was darker. Measured in places, and even in between. The shader reads the same places, of the
/// whole frame also when it only has a block of it.
#[derive(Debug, Clone)]
pub struct LightAround {
    /// Light in every place, row by row.
    places: Vec<f32>,
    /// Places in a row.
    columns: usize,
}

impl LightAround {
    /// Measures the image `pixels` of `width` by `height` with `channels` values per pixel, of which the first three count.
    #[must_use]
    pub fn new(pixels: &[f32], (width, height, channels): (usize, usize, usize)) -> Self {
        let mut offsets = [(0_isize, 0_isize); AROUND_TAPS];
        let mut angle = 0.0_f32;
        for (tap, offset) in offsets.iter_mut().enumerate() {
            angle += std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
            let distance = AROUND_RADIUS * ((tap as f32 + 0.5) / AROUND_TAPS as f32).sqrt();
            *offset = (
                (angle.cos() * distance).round() as isize,
                (angle.sin() * distance).round() as isize,
            );
        }
        let columns = width.div_ceil(AROUND_CELL) + 1;
        let rows = height.div_ceil(AROUND_CELL) + 1;
        let root = |x: usize, y: usize, (dx, dy): (isize, isize)| {
            let x = x.saturating_add_signed(dx).min(width - 1);
            let y = y.saturating_add_signed(dy).min(height - 1);
            let color = &pixels[(y * width + x) * channels..][..channels.min(3)];
            let brightest = color.iter().fold(0.0_f32, |most, value| most.max(*value));
            brightest.sqrt().sqrt()
        };
        let light = |place: usize| {
            let (x, y) = (place % columns * AROUND_CELL, place / columns * AROUND_CELL);
            let sum: f32 = offsets.iter().map(|offset| root(x, y, *offset)).sum();
            (sum / AROUND_TAPS as f32).powi(4).max(1.0e-20)
        };
        let (count, light) = (columns * rows, &light);
        let share = count.div_ceil(thread_count()).max(AROUND_SHARE);
        let places = run_all(
            (0..count)
                .step_by(share)
                .map(|first| {
                    move || -> Vec<f32> { (first..(first + share).min(count)).map(light).collect() }
                })
                .collect(),
        )
        .concat();
        Self { places, columns }
    }

    /// Returns the light in every place, row by row, and the places in a row.
    pub(crate) fn places(&self) -> (&[f32], usize) {
        (&self.places, self.columns)
    }

    /// Returns the light around the pixel in column `x` and row `y`.
    #[must_use]
    pub fn at(&self, x: usize, y: usize) -> f32 {
        let place = y / AROUND_CELL * self.columns + x / AROUND_CELL;
        let part = |value: usize| (value % AROUND_CELL) as f32 / AROUND_CELL as f32;
        let row = |place: usize| {
            self.places[place] + (self.places[place + 1] - self.places[place]) * part(x)
        };
        row(place) + (row(place + self.columns) - row(place)) * part(y)
    }
}

/// The back of a pixel that holds two surfaces with a different blur, the first in front of the focal plane, as the
/// samples of a deep image tell. The CoC of such a pixel is that of its front.
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct SurfaceBehind {
    /// Premultiplied linear RGBA of what lies behind, composited over nothing else.
    pub color: [f32; 4],
    /// CoC of what lies behind, positive where that is in front of the focal plane as well.
    pub coc: f32,
    /// Part of the pixel that the surfaces in front cover, from 0 to 1.
    pub front_coverage: f32,
    /// Index of the pixel in its image, counted along the rows.
    pub pixel: u32,
    /// 1 where the surfaces in front lie behind the focal plane as well, and 0 elsewhere. The CoC of such a pixel is
    /// positive all the same. [`FRONT_ALONE`], [`FRONT_FADED`] and [`FRONT_DOUBTED`] tell more about such a pixel.
    pub front_is_far: u32,
}

/// `front_is_far` of a pixel that holds one surface alone, given to both layers because the edge beside it is split.
pub const FRONT_ALONE: u32 = 2;
/// `front_is_far` of a pixel that is split in part. Its back holds some of its front, so it is not what lies behind.
pub const FRONT_FADED: u32 = 3;
/// `front_is_far` of a hidden pixel whose back is a guess that counts in part, plus how little it counts in [`DOUBT_STEPS`].
/// Matches the value in the shader, as does the next.
pub const FRONT_DOUBTED: u32 = 256;
/// Steps from a guess that counts fully to one that does not count.
pub const DOUBT_STEPS: f32 = 4096.0;

/// Edge distance of a pixel that was split by its [`SurfaceBehind`]. Matches `SPLIT_PIXEL` in the shader.
pub(crate) const SPLIT_PIXEL: f32 = -2.0;

/// Values of prepared layers: in memory of their own, or read in place from the mapped GPU copy. A full frame holds more
/// than 100 MB of them, which took as long to copy as several walks over them.
#[derive(Debug, Clone)]
pub struct LayerValues<T>(Values<T>);

/// Where [`LayerValues`] are.
#[derive(Debug, Clone)]
enum Values<T> {
    /// In memory of their own.
    Owned(Vec<T>),
    /// A byte range of a mapped readback buffer.
    #[cfg(not(target_arch = "wasm32"))]
    Mapped(std::sync::Arc<::wgpu::BufferView>, std::ops::Range<usize>),
}

impl<T: bytemuck::Pod> LayerValues<T> {
    /// Returns the values in `bytes` of the mapped `view`, without a copy where the platform maps memory. The buffer
    /// can be unmapped once they are dropped.
    pub(crate) fn mapped(
        view: &std::sync::Arc<::wgpu::BufferView>,
        bytes: std::ops::Range<usize>,
    ) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        return Self(Values::Mapped(std::sync::Arc::clone(view), bytes));
        #[cfg(target_arch = "wasm32")]
        return Self(Values::Owned(bytemuck::cast_slice(&view[bytes]).to_vec()));
    }
}

impl<T: bytemuck::Pod> std::ops::Deref for LayerValues<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        match &self.0 {
            Values::Owned(values) => values,
            #[cfg(not(target_arch = "wasm32"))]
            Values::Mapped(view, bytes) => bytemuck::cast_slice(&view[bytes.clone()]),
        }
    }
}

impl<T> From<Vec<T>> for LayerValues<T> {
    fn from(values: Vec<T>) -> Self {
        Self(Values::Owned(values))
    }
}

impl<T> FromIterator<T> for LayerValues<T> {
    fn from_iter<I: IntoIterator<Item = T>>(values: I) -> Self {
        Self(Values::Owned(values.into_iter().collect()))
    }
}

impl<'a, T: bytemuck::Pod> IntoIterator for &'a LayerValues<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[cfg(test)]
impl<T: bytemuck::Pod> std::ops::DerefMut for LayerValues<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        if !matches!(self.0, Values::Owned(_)) {
            self.0 = Values::Owned(self.to_vec());
        }
        match &mut self.0 {
            Values::Owned(values) => values,
            #[cfg(not(target_arch = "wasm32"))]
            Values::Mapped(..) => &mut [],
        }
    }
}

/// CPU-visible diagnostic result from the adaptive near/far preparation pass.
#[derive(Debug, Clone)]
pub struct PreparedLayers {
    /// Width of the prepared layers in pixels.
    pub width: usize,
    /// Height of the prepared layers in pixels.
    pub height: usize,
    /// One entry per pixel, `width * height` in total.
    pub pixels: LayerValues<AdaptiveLayerPixel>,
    /// Distance from each foreground pixel to the estimated silhouette; -1 where
    /// no such edge is near, and -2 or less for a pixel split by its known
    /// surfaces, the only values that rendering looks at.
    pub near_edge_distance: LayerValues<f32>,
}

#[derive(Debug, Clone)]
/// One level of the source pyramid, with its resolution and per-pixel layers.
pub struct AdaptivePyramidLevel {
    /// Width of this level in pixels.
    pub width: usize,
    /// Height of this level in pixels.
    pub height: usize,
    /// Per-pixel near and far layer data for this level.
    pub pixels: Vec<AdaptiveLayerPixel>,
}

#[derive(Debug, Clone)]
/// Mip pyramid of prepared layers used by the adaptive gather.
pub struct AdaptiveSourcePyramid {
    /// Level zero is the original prepared input; subsequent levels halve each
    /// dimension, folding an odd edge into the final cell to match GPU mip sizes.
    /// The near/far layers remain independent.
    pub levels: Vec<AdaptivePyramidLevel>,
}

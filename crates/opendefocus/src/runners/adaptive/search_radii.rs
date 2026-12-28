//! Conservative per-tile gather radii: how far each 16x16 output tile must look for contributing near and far source tiles.
use super::{AdaptiveLayerPixel, PreparedLayers};
use crate::convolve_settings::ConvolveSettings;
use crate::runners::wgpu::TileFeatures;

/// Compute a conservative near-layer gather radius for each 16x16 output tile.
/// A near source tile contributes its maximum positive `CoC` when its footprint
/// can reach the output tile; the pixel kernel still rejects samples outside
/// each source pixel's actual `CoC`.
#[must_use]
pub fn adaptive_near_search_radii(
    features: &[TileFeatures],
    tiles_x: usize,
    tiles_y: usize,
    max_radius_px: f32,
) -> Vec<f32> {
    adaptive_search_radii(
        features,
        (tiles_x, tiles_y),
        max_radius_px,
        &|_| 1.0,
        |feature| feature.values[0].max(feature.values[1]).max(0.0),
    )
}

/// Compute a conservative far-layer gather radius for every 16x16 output tile.
/// The renderer's canonical `CoC` convention is positive foreground and negative
/// background, so the far extent is the magnitude of each tile's minimum signed `CoC`.
#[must_use]
pub fn adaptive_far_search_radii(
    features: &[TileFeatures],
    tiles_x: usize,
    tiles_y: usize,
    max_radius_px: f32,
) -> Vec<f32> {
    adaptive_search_radii(
        features,
        (tiles_x, tiles_y),
        max_radius_px,
        &|_| 1.0,
        |feature| (-feature.values[0].min(feature.values[1])).max(0.0),
    )
}

/// Returns the gather radius of every tile of a `tiles` (columns, rows) grid: the largest radius of the source tiles
/// that reach it within `max_radius_px`. A source tile of radius `r` reaches `r` times `reach(index)` pixels.
pub(crate) fn adaptive_search_radii(
    features: &[TileFeatures],
    (tiles_x, tiles_y): (usize, usize),
    max_radius_px: f32,
    reach: &dyn Fn(usize) -> f32,
    radius_from_feature: impl Fn(&TileFeatures) -> f32,
) -> Vec<f32> {
    /// Tile edge length in pixels, used to turn tile gaps into pixel distances.
    const TILE_SIZE: usize = 16;
    let source_radii: Vec<f32> = features
        .iter()
        .map(|feature| radius_from_feature(feature).min(max_radius_px.max(0.0)))
        .collect();
    let source_reaches: Vec<f32> = source_radii
        .iter()
        .enumerate()
        .map(|(source, radius)| radius * reach(source))
        .collect();
    // No source reaches a tile further away than the largest reach there is.
    let largest_reach = source_reaches.iter().copied().fold(0.0, f32::max);
    let max_tile_gap = ((max_radius_px.max(0.0) / TILE_SIZE as f32).ceil() as usize)
        .min((largest_reach / TILE_SIZE as f32) as usize)
        + 1;
    let row_radii: Vec<f32> = source_radii
        .chunks(tiles_x.max(1))
        .map(|row| row.iter().copied().fold(0.0, f32::max))
        .collect();
    let radius_at = |tile_x: usize, tile_y: usize| {
        let columns = tile_x.saturating_sub(max_tile_gap)..(tile_x + max_tile_gap + 1).min(tiles_x);
        let mut radius = 0.0f32;
        for source_y in
            tile_y.saturating_sub(max_tile_gap)..(tile_y + max_tile_gap + 1).min(tiles_y)
        {
            if row_radii[source_y] <= radius.max(0.5) {
                continue;
            }
            let gap_y = (source_y.abs_diff(tile_y).saturating_sub(1) * TILE_SIZE) as f32;
            for source_x in columns.clone() {
                let source = source_y * tiles_x + source_x;
                // Only a larger radius than the one found so far can change the answer.
                if source_radii[source] <= radius.max(0.5) {
                    continue;
                }
                let gap_x = source_x.abs_diff(tile_x).saturating_sub(1) * TILE_SIZE;
                if gap_x as f32 <= source_reaches[source] && gap_y <= source_reaches[source] {
                    radius = source_radii[source];
                }
            }
        }
        radius
    };
    let mut output = vec![0.0; tiles_x * tiles_y];
    let band = tiles_y.div_ceil(crate::parallel::thread_count()).max(1) * tiles_x.max(1);
    let radius_at = &radius_at;
    crate::parallel::run_all(
        output
            .chunks_mut(band)
            .enumerate()
            .map(|(index, tiles)| {
                move || {
                    for (offset, radius) in tiles.iter_mut().enumerate() {
                        let tile = index * band + offset;
                        *radius = radius_at(tile % tiles_x, tile / tiles_x);
                    }
                }
            })
            .collect(),
    );
    output
}

/// Returns the near radii followed by the far radii, in the buffer order the kernel reads.
pub(crate) fn adaptive_near_far_search_radii(
    features: &[TileFeatures],
    tiles_x: usize,
    tiles_y: usize,
    max_radius_px: f32,
) -> Vec<f32> {
    let mut radii = adaptive_near_search_radii(features, tiles_x, tiles_y, max_radius_px);
    radii.extend(adaptive_far_search_radii(
        features,
        tiles_x,
        tiles_y,
        max_radius_px,
    ));
    radii
}

/// What the gather needs to know about all prepared pixels, found in one walk over them: they take more than 100 MB in a
/// full frame, so every further walk costs as much as this one.
pub(crate) struct LayerScan {
    /// Extreme far (value 0) and near (value 1) `CoC` of the valid pixels of every tile.
    bounds: Vec<TileFeatures>,
    /// Columns and rows of tiles.
    tiles: (usize, usize),
    /// Whether every pixel has finite `CoC`s and coverages from 0 to 1.
    pub(crate) valid: bool,
    /// Pixels with a near layer.
    near: usize,
    /// Those of them whose `CoC` is the largest there may be.
    capped: usize,
    /// Pixels whose source colour [`PreparedLayers::corrected_source`] replaces, in order.
    pub(crate) corrections: Vec<usize>,
}

/// Counts of [`LayerScan`] in some rows of tiles.
struct RowCounts {
    /// See [`LayerScan::valid`].
    valid: bool,
    /// See [`LayerScan::near`].
    near: usize,
    /// See [`LayerScan::capped`].
    capped: usize,
    /// See [`LayerScan::corrections`].
    corrections: Vec<usize>,
}

impl LayerScan {
    /// Walks over `prepared`, whose frame starts at `tile_origin` in its first tile, with `max_radius_px` as the largest
    /// `CoC`. Without `source` no corrections are looked for.
    pub(crate) fn new(
        prepared: &PreparedLayers,
        source: Option<&[f32]>,
        max_radius_px: f32,
        tile_origin: glam::UVec2,
    ) -> Self {
        let origin = (tile_origin.x as usize, tile_origin.y as usize);
        let tiles_x = (prepared.width + origin.0).div_ceil(16);
        let tiles_y = (prepared.height + origin.1).div_ceil(16);
        let mut bounds = vec![TileFeatures { values: [0.0; 11] }; tiles_x * tiles_y];
        let band = tiles_y.div_ceil(crate::parallel::thread_count()).max(1);
        let pixels: &[AdaptiveLayerPixel] = &prepared.pixels;
        let size = (prepared.width, prepared.height);
        let bands = crate::parallel::run_all(
            bounds
                .chunks_mut(band * tiles_x)
                .enumerate()
                .map(|(index, tiles)| {
                    move || {
                        scan_tile_rows(
                            pixels,
                            source,
                            size,
                            origin,
                            (tiles_x, index * band),
                            max_radius_px,
                            tiles,
                        )
                    }
                })
                .collect(),
        );
        Self {
            bounds,
            tiles: (tiles_x, tiles_y),
            valid: bands.iter().all(|band| band.valid),
            near: bands.iter().map(|band| band.near).sum(),
            capped: bands.iter().map(|band| band.capped).sum(),
            corrections: bands
                .into_iter()
                .flat_map(|band| band.corrections)
                .collect(),
        }
    }

    /// Returns true when most pixels with a near layer have the largest `CoC`.
    pub(crate) fn capped_pixels_dominate(&self) -> bool {
        self.near > 0 && self.capped * 2 >= self.near
    }

    /// Returns the gather radii of the scanned frame at `tile_origin` in its first tile: the near radii of all tiles, then
    /// the far radii. Each tile's extreme `CoC` comes from its valid pixels, so preparation polarity and classifier sign
    /// conventions cannot disagree. With `lens`, a source tile reaches as far as its astigmatic warp lets it
    /// (`astigmatic_reach`).
    pub(crate) fn search_radii(
        &self,
        max_radius_px: f32,
        tile_origin: glam::UVec2,
        lens: Option<&ConvolveSettings>,
    ) -> Vec<f32> {
        let (tiles_x, tiles_y) = self.tiles;
        let reach = |index: usize| {
            lens.map_or(1.0, |lens| {
                let corner = glam::Vec2::new((index % tiles_x) as f32, (index / tiles_x) as f32)
                    * 16.0
                    - tile_origin.as_vec2()
                    + glam::Vec2::new(lens.full_region.x as f32, lens.full_region.y as f32);
                lens.astigmatic_reach(corner, corner + 15.0)
            })
        };
        let mut radii = adaptive_search_radii(
            &self.bounds,
            (tiles_x, tiles_y),
            max_radius_px,
            &reach,
            |feature| feature.values[0].max(feature.values[1]).max(0.0),
        );
        radii.extend(adaptive_search_radii(
            &self.bounds,
            (tiles_x, tiles_y),
            max_radius_px,
            &reach,
            |feature| (-feature.values[0].min(feature.values[1])).max(0.0),
        ));
        radii
    }
}

/// Fills whole rows of `tiles`, the first of which is tile row `first` of rows of `tiles_x`, with the extreme near
/// (value 1) and far (value 0) `CoC` of their valid pixels, and counts what [`LayerScan`] tells about these pixels.
/// `size` is the width and height of the frame and `origin` its position in its first tile.
fn scan_tile_rows(
    prepared: &[AdaptiveLayerPixel],
    source: Option<&[f32]>,
    (width, height): (usize, usize),
    origin: (usize, usize),
    (tiles_x, first): (usize, usize),
    max_radius_px: f32,
    tiles: &mut [TileFeatures],
) -> RowCounts {
    let mut counts = RowCounts {
        valid: true,
        near: 0,
        capped: 0,
        corrections: Vec::new(),
    };
    let rows = (first * 16).saturating_sub(origin.1)
        ..((first + tiles.len() / tiles_x) * 16 - origin.1).min(height);
    for y in rows {
        let tile_row = ((y + origin.1) / 16 - first) * tiles_x;
        let mut start = 0;
        for feature in &mut tiles[tile_row..tile_row + tiles_x] {
            let end = (start + 16 - (start + origin.0) % 16).min(width);
            let [mut far, mut near] = [feature.values[0], feature.values[1]];
            for x in start..end {
                let index = y * width + x;
                let pixel = &prepared[index];
                let [near_coc, far_coc] = [pixel.near_coc, pixel.far_coc];
                let has_near = pixel.near_valid > 0.0;
                near = near.max(if has_near { near_coc } else { near });
                far = far.min(if pixel.far_valid > 0.0 { far_coc } else { far });
                counts.valid &= near_coc.is_finite()
                    & far_coc.is_finite()
                    & (0.0..=1.0).contains(&pixel.near_valid)
                    & (0.0..=1.0).contains(&pixel.far_valid);
                #[allow(
                    clippy::float_cmp,
                    reason = "exact equality against the radius limit identifies capped CoC samples"
                )]
                let is_capped = has_near && near_coc == max_radius_px;
                counts.near += usize::from(has_near);
                counts.capped += usize::from(is_capped);
                if has_near
                    && source.is_some_and(|source| {
                        pixel.needs_source_correction(&source[index * 4..index * 4 + 4])
                    })
                {
                    counts.corrections.push(index);
                }
            }
            [feature.values[0], feature.values[1]] = [far, near];
            start = end;
        }
    }
    counts
}

/// Derive reach from the canonical layer metadata so preparation polarity and
/// classifier sign conventions cannot disagree during gather.
/// Returns per-tile gather radii derived from the prepared layers, offset by `tile_origin`: the near radii, then the
/// far radii. Each tile's extreme CoC comes from its valid pixels, so the reach follows the canonical sign
/// convention. With `lens`, a source tile reaches as far as its astigmatic warp lets it (`astigmatic_reach`).
#[cfg(test)]
pub(crate) fn adaptive_layer_search_radii(
    prepared: &PreparedLayers,
    max_radius_px: f32,
    tile_origin: glam::UVec2,
    lens: Option<&ConvolveSettings>,
) -> Vec<f32> {
    LayerScan::new(prepared, None, max_radius_px, tile_origin).search_radii(
        max_radius_px,
        tile_origin,
        lens,
    )
}

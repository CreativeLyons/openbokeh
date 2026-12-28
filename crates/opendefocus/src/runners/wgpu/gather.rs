//! Adaptive gather dispatch on the WGPU runner: frame-level entry points, the shared implementation, and the cached integral topology.
/// Aperture texture and bounds upload.
mod aperture;
/// Per-workgroup completion marks of the gather.
mod completion;
/// Bind group, pipeline selection and the gather pass.
mod dispatch;
/// Parts of the frame that no light reaches.
mod empty;
/// Frames of one blur behind the focal plane.
mod even;
pub(crate) use even::EvenSource;
/// Small shared GPU resources.
mod resources;
/// Frames whose smooth parts are gathered at every second pixel only.
mod sparse;
/// Slow gathers as several GPU jobs.
mod strips;
/// Input validation and limit checks.
mod validation;

use super::adaptive_gpu;
use super::disc_shift;
use super::prepare::ResidentLayers;
use super::receipts::Receipts;
use super::{GatherParams, LensSpecialization, TileFeatures, WgpuRunner, eclipses_bokeh};
use crate::AdaptiveSampleBudget;
use crate::convolve_settings::{ConvolveSettings, GlobalFlags};
use crate::error::{Error, Result};
use crate::renders::resize::MipmapBuffer;
use crate::runners::adaptive::{
    EMPTY_TOPOLOGY, LayerScan, NearMap, NearMapPart, PreparedLayers, SKIPPED_QUADRANTS_SHIFT,
    SPARSE_TILE, adaptive_gather_tile_class, gather_integral_topology,
};
pub(super) use aperture::APERTURE_VIEW;
use aperture::aperture_is_grouped;
use dispatch::GatherBindings;
pub(super) use dispatch::GatherPipelines;
use ndarray::Array3;
pub(super) use resources::native_lens;
#[cfg(test)]
pub(super) use sparse::MIN_PIXELS as SPARSE_MIN_PIXELS;
#[cfg(test)]
pub(super) use strips::FIRST_ROWS as FIRST_STRIP;
use validation::{capped_pixels_dominate, largest_coc, needs_node_deviations};

/// Channels of every gathered pixel: premultiplied RGBA, then the front-layer transmittance of the sampled gather (the
/// part of everything under the blurred foreground that stays visible). The exact gathers leave alpha there.
pub(crate) const GATHER_OUTPUT_CHANNELS: usize = 5;

/// Floats per pixel that exact gathers through apertures whose channels weigh differently (custom images, axial
/// aberration, lens effects) append after the gathered layout: the red, green and blue validity of the far sources
/// the far occlusion hides, which the gather subtracts per channel (`FAR_HIDDEN_CHANNEL_FLOATS` in the shader). They
/// are not read back.
const FAR_HIDDEN_CHANNEL_FLOATS: u64 = 3;

impl WgpuRunner {
    /// Render caller-provided layers with the default Fast circular sample budget.
    /// Use the settings-aware entry point to supply custom aperture and lens settings.
    ///
    /// # Errors
    /// Returns an error when the inputs are invalid, or when a GPU resource cannot be created or read back.
    pub async fn gather_adaptive_frame(
        &self,
        source: &Array3<f32>,
        prepared: &PreparedLayers,
        features: &[TileFeatures],
        max_radius_px: f32,
    ) -> Result<Array3<f32>> {
        self.gather_adaptive_frame_with_budget(
            source,
            prepared,
            features,
            max_radius_px,
            AdaptiveSampleBudget::for_quality(crate::datamodel::render::Quality::Unified),
        )
        .await
    }

    /// Gathers a frame with the given sample budget and no lens. Delegates to [`Self::gather_adaptive_frame_with_lens`].
    /// # Errors
    /// Returns an error when the inputs are invalid or GPU work fails.
    pub async fn gather_adaptive_frame_with_budget(
        &self,
        source: &Array3<f32>,
        prepared: &PreparedLayers,
        features: &[TileFeatures],
        max_radius_px: f32,
        sample_budget: AdaptiveSampleBudget,
    ) -> Result<Array3<f32>> {
        self.gather_adaptive_frame_with_lens(
            source,
            prepared,
            features,
            max_radius_px,
            sample_budget,
            None,
        )
        .await
    }

    /// Gathers a frame with an optional lens (`lens`), which carries the aperture and lens settings.
    /// # Errors
    /// Returns an error when the inputs are invalid or GPU work fails.
    pub async fn gather_adaptive_frame_with_lens(
        &self,
        source: &Array3<f32>,
        prepared: &PreparedLayers,
        features: &[TileFeatures],
        max_radius_px: f32,
        sample_budget: AdaptiveSampleBudget,
        lens: Option<&ConvolveSettings>,
    ) -> Result<Array3<f32>> {
        self.gather_adaptive_frame_impl(
            source,
            prepared,
            features,
            max_radius_px,
            sample_budget,
            lens,
            None,
            true,
        )
        .await
    }

    /// Gathers with an existing filter and aperture mip chain. Accurate quality
    /// uses aperture-aware integral traversal; lower qualities sample the filter.
    ///
    /// # Errors
    /// Returns an error when the inputs are invalid, or when a GPU resource cannot be created or read back.
    #[cfg(test)]
    pub async fn gather_adaptive_frame_with_aperture(
        &self,
        source: &Array3<f32>,
        prepared: &PreparedLayers,
        features: &[TileFeatures],
        max_radius_px: f32,
        sample_budget: AdaptiveSampleBudget,
        lens: &ConvolveSettings,
        aperture: &MipmapBuffer,
    ) -> Result<Array3<f32>> {
        self.gather_adaptive_frame_impl(
            source,
            prepared,
            features,
            max_radius_px,
            sample_budget,
            Some(lens),
            Some(aperture),
            true,
        )
        .await
    }

    /// Gathers a frame with the lens `lens` and an optional aperture mip chain, and returns all
    /// [`GATHER_OUTPUT_CHANNELS`] channels: RGBA and the sampled front-layer transmittance.
    /// `skipped_quadrants` holds one value per tile of `features`, whose low four bits mark the 8 px quadrants
    /// (row-major) the gather leaves unwritten and whose [`SPARSE_TILE`] bit leaves the tile's pixels at odd
    /// coordinates unwritten; `None` gathers every pixel. With `is_matte`, `source` holds an alpha in every channel, and
    /// pixels that only solid surfaces reach are 1 without a gather. Where `dim_light` allows it, dim light is left out.
    /// # Errors
    /// Returns an error when the inputs are invalid or GPU work fails.
    pub(crate) async fn gather_adaptive_frame_with_transmittance(
        &self,
        source: &Array3<f32>,
        prepared: &PreparedLayers,
        features: &[TileFeatures],
        max_radius_px: f32,
        sample_budget: AdaptiveSampleBudget,
        lens: &ConvolveSettings,
        aperture: Option<&MipmapBuffer>,
        layers: Option<&ResidentLayers>,
        skipped_quadrants: Option<&[u32]>,
        is_matte: bool,
        dim_light: Option<DimLight>,
    ) -> Result<Array3<f32>> {
        let request = GatherRequest {
            lens: Some(lens),
            aperture,
            fused_capped_circle: true,
            layers,
            skipped_quadrants,
            is_matte,
            dim_light,
        };
        self.gather_all_channels(
            source,
            prepared,
            features,
            max_radius_px,
            sample_budget,
            request,
        )
        .await
    }

    /// Shared implementation of the adaptive gather; returns RGBA. `fused_capped_circle` selects the fused plain-circle Accurate specialization when it applies.
    /// # Errors
    /// Returns an error when the inputs are invalid or GPU work fails.
    pub(super) async fn gather_adaptive_frame_impl(
        &self,
        source: &Array3<f32>,
        prepared: &PreparedLayers,
        features: &[TileFeatures],
        max_radius_px: f32,
        sample_budget: AdaptiveSampleBudget,
        lens: Option<&ConvolveSettings>,
        aperture: Option<&MipmapBuffer>,
        fused_capped_circle: bool,
    ) -> Result<Array3<f32>> {
        let request = GatherRequest {
            lens,
            aperture,
            fused_capped_circle,
            layers: None,
            skipped_quadrants: None,
            is_matte: false,
            dim_light: None,
        };
        let gathered = self
            .gather_all_channels(
                source,
                prepared,
                features,
                max_radius_px,
                sample_budget,
                request,
            )
            .await?;
        Ok(gathered.slice(ndarray::s![.., .., ..4]).to_owned())
    }

    /// Runs the adaptive gather of `request` and returns all [`GATHER_OUTPUT_CHANNELS`] channels, with the subpixel
    /// focus crossings of the RGBA channels resolved.
    /// # Errors
    /// Returns an error when the inputs are invalid or GPU work fails.
    async fn gather_all_channels(
        &self,
        source: &Array3<f32>,
        prepared: &PreparedLayers,
        features: &[TileFeatures],
        max_radius_px: f32,
        sample_budget: AdaptiveSampleBudget,
        request: GatherRequest<'_>,
    ) -> Result<Array3<f32>> {
        let GatherRequest {
            lens,
            aperture,
            fused_capped_circle,
            layers,
            skipped_quadrants,
            is_matte,
            dim_light,
        } = request;
        if skipped_quadrants.is_some_and(|skipped| skipped.len() != features.len()) {
            return Err(Error::InvalidDimensions);
        }
        let use_integrals = sample_budget.uses_integrals();
        let sample_offsets = self
            .adaptive_sample_offsets
            .as_ref()
            .ok_or(Error::AdaptiveClassifierUnavailable)?;
        let geometry = self.gather_geometry(source, prepared, features, max_radius_px, lens)?;
        let scan = LayerScan::new(
            prepared,
            source.as_slice(),
            max_radius_px,
            geometry.tile_origin,
        );
        if !scan.valid {
            return Err(Error::InvalidDimensions);
        }
        let (width, height) = (geometry.width, geometry.height);
        let groups_aperture = use_integrals && groups_aperture(aperture);
        let topology =
            self.integral_topology(width, height, use_integrals, geometry.max_storage)?;
        let plain_circle = is_plain_circle(lens, aperture.is_some());
        let use_fused_capped_circle = use_integrals
            && plain_circle
            && fused_capped_circle
            && capped_pixels_dominate(&scan, max_radius_px);

        let corrected_source = prepared.corrected_source(source, &scan.corrections);
        let gather_source = corrected_source.as_ref().unwrap_or(source);
        let source_data = gather_source.as_slice().ok_or(Error::NonContiguousArray)?;
        let receipts = Receipts::default();
        let trees = layers.and_then(|layers| layers.trees.as_ref());
        let layers = self.upload_prepared_layers(prepared, layers.map(|layers| &layers.layers))?;
        let adaptive_gpu::GatherTextures {
            textures:
                [
                    near_color_texture,
                    far_color_texture,
                    near_metadata_texture,
                    far_metadata_texture,
                ],
            max_mip,
        } = self.resident_layer_textures((width, height), &layers, use_integrals, &receipts)?;
        let deviations = node_deviations(largest_coc(features), aperture, lens);
        let trees = trees.filter(|trees| trees.deviations == deviations);
        let owned_trees = use_integrals && trees.is_none();
        let [near_nodes_buffer, far_nodes_buffer] = if use_integrals {
            match trees {
                Some(trees) => trees.nodes.clone(),
                None => self.build_gpu_integral_trees(
                    &layers,
                    &topology,
                    (width, height),
                    deviations,
                    geometry.max_storage,
                    &receipts,
                )?,
            }
        } else {
            [
                "Adaptive near integral hierarchy",
                "Adaptive far integral hierarchy",
            ]
            .map(|label| self.storage_buffer(label, bytemuck::cast_slice(&[[0u32; 8]])))
        };
        let source_texture = self.upload_source_texture(
            width,
            height,
            bytemuck::cast_slice(source_data),
            &receipts,
        )?;
        let aperture_texture = aperture
            .map(|aperture| self.upload_aperture_texture(aperture, lens, groups_aperture))
            .transpose()?;
        let aperture_bounds = match aperture {
            Some(aperture) if use_integrals => {
                self.upload_aperture_bounds(aperture, geometry.max_storage)?
            }
            _ => self.storage_buffer(
                "Circular aperture unused bounds",
                bytemuck::cast_slice(&[1.0_f32; 8]),
            ),
        };
        let aperture_max_mip = aperture.map_or(0.0, |aperture| {
            aperture.get_images_view().len().saturating_sub(1) as f32
        });

        let view_of =
            |texture: &wgpu::Texture| texture.create_view(&wgpu::TextureViewDescriptor::default());
        let source_view = view_of(&source_texture);
        let aperture_view = aperture_texture
            .as_ref()
            .unwrap_or(&source_texture)
            .create_view(&APERTURE_VIEW);
        let (near_color_view, far_color_view) =
            (view_of(&near_color_texture), view_of(&far_color_texture));
        let (near_metadata_view, far_metadata_view) = (
            view_of(&near_metadata_texture),
            view_of(&far_metadata_texture),
        );
        let sampler = self.gather_sampler(aperture.is_some(), max_mip.max(aperture_max_mip));
        let dim_cells = dim_light.filter(|_| use_integrals).and_then(|dim| {
            empty::with_dim_cells(
                skipped_quadrants,
                gather_source,
                prepared,
                geometry.tile_origin,
                lens,
                dim,
            )
        });
        let skipped_quadrants = dim_cells.as_deref().or(skipped_quadrants);
        // The sampled gather's transmittance is read where the frame is black too; the exact gathers have none.
        let black_cells = use_integrals
            .then(|| {
                empty::with_black_cells(
                    skipped_quadrants,
                    gather_source,
                    prepared,
                    geometry.tile_origin,
                    lens,
                )
            })
            .flatten();
        let gathered_cells = black_cells.as_deref().or(skipped_quadrants);
        let mut classes = tile_classes(features, gathered_cells);
        let sparse_from_pixels = self.sparse_from_pixels();
        // Coma draws bright lines that lie between the pixels of a coarse gather.
        let has_coma = lens.is_some_and(ConvolveSettings::has_coma);
        let mut sparse = (use_integrals && !self.is_cpu() && !has_coma)
            .then(|| sparse::SparseFrame::new(&geometry, features, &classes, sparse_from_pixels))
            .flatten();
        let solid_cells = (use_integrals && is_matte)
            .then(|| {
                empty::solid_cells(
                    gathered_cells,
                    gather_source,
                    prepared,
                    geometry.tile_origin,
                    lens,
                )
            })
            .flatten();
        if let Some(solid) = &solid_cells {
            for (class, solid) in classes.iter_mut().zip(solid) {
                *class |= solid << SKIPPED_QUADRANTS_SHIFT;
            }
            if let Some(sparse) = &mut sparse {
                sparse.leave_out(&geometry, &classes);
            }
        }
        let classes_buffer = match &sparse {
            Some(sparse) => {
                let marked = [classes.as_slice(), &sparse.marks].concat();
                self.storage_buffer(
                    "Adaptive gather tile classes",
                    bytemuck::cast_slice(&marked),
                )
            }
            None => self.storage_buffer(
                "Adaptive gather tile classes",
                bytemuck::cast_slice(&classes),
            ),
        };
        let (search_radii, near_map_view) = self.search_radii_and_near_map(
            &scan,
            prepared,
            lens,
            geometry.tile_origin,
            max_radius_px,
        )?;
        let search_radii_buffer = self.storage_buffer(
            "Adaptive gather packed near/far search radii",
            bytemuck::cast_slice(&search_radii),
        );
        let disc_shift = disc_shift(lens);
        let gather_params = GatherParams {
            frame: [width, height, geometry.tiles_x, geometry.tiles_y],
            tile_origin: [geometry.tile_origin.x, geometry.tile_origin.y],
            source_opaque: u32::from(super::source_is_opaque(source)),
            first_group: 0,
            samples: sample_budget.kernel_params(),
            radius: [max_radius_px, max_mip, disc_shift.x, disc_shift.y],
        };
        let params = self.uniform_buffer(
            "Adaptive gather parameters",
            bytemuck::bytes_of(&gather_params),
        );
        // Only an eclipsed gather reads the hidden far sources; others take the far
        // background that the far occlusion pass leaves in the output.
        let eclipsed = use_integrals && lens.is_some_and(eclipses_bokeh);
        let output = self.create_gather_output(&geometry, eclipsed && !plain_circle, eclipsed)?;
        let native_lens = native_lens(lens, width, height, max_radius_px, aperture);
        let lens_buffer =
            self.uniform_buffer("Adaptive lens parameters", bytemuck::bytes_of(&native_lens));
        let bindings = GatherBindings {
            params: &params,
            sampler: &sampler,
            output: &output,
            source_view: &source_view,
            near_color_view: &near_color_view,
            far_color_view: &far_color_view,
            near_metadata_view: &near_metadata_view,
            far_metadata_view: &far_metadata_view,
            classes: &classes_buffer,
            sample_offsets,
            search_radii: &search_radii_buffer,
            lens: &lens_buffer,
            // A plain disc is fast, and one job saves it the wait between two.
            work: (use_integrals && !plain_circle && !self.is_cpu()).then(|| strips::Work {
                params: &gather_params,
                lens: &native_lens,
                kind: LensSpecialization::of(&native_lens),
                largest_coc: largest_coc(features).min(max_radius_px),
            }),
            integral_nodes: [&near_nodes_buffer, &far_nodes_buffer],
            aperture_view: &aperture_view,
            aperture_bounds: &aperture_bounds,
            topology: &topology,
            near_map_view: near_map_view.as_ref().unwrap_or(&source_view),
        };
        let pipelines = self.gather_pipeline(
            use_integrals,
            plain_circle,
            use_fused_capped_circle,
            sparse.is_some(),
            LensSpecialization::of(&native_lens),
        );
        let mut gathered = self
            .run_gather(
                &pipelines,
                &bindings,
                (width, height),
                geometry.output_size,
                sparse.as_ref(),
                None,
                &receipts,
            )
            .await?;
        if let Some(trees) = trees {
            trees.receipts.check().await?;
        }
        self.keep_buffers([output]);
        self.keep_textures([
            source_texture,
            near_color_texture,
            far_color_texture,
            near_metadata_texture,
            far_metadata_texture,
        ]);
        if owned_trees {
            self.keep_buffers([near_nodes_buffer, far_nodes_buffer]);
        }
        prepared.resolve_written_subpixel_focus(&mut gathered, |x, y| {
            gathered_pixel(&classes, &geometry, x, y)
        });
        if let Some(solid) = &solid_cells {
            empty::fill_solid_cells(&mut gathered, solid, geometry.tile_origin);
        }
        Ok(gathered)
    }
}

impl WgpuRunner {
    /// Returns the smallest frame in pixels that is gathered in two rounds.
    #[cfg_attr(not(test), allow(clippy::unused_self, reason = "tests set it for each runner"))]
    fn sparse_from_pixels(&self) -> u32 {
        #[cfg(not(test))]
        return sparse::MIN_PIXELS;
        #[cfg(test)]
        self.sparse_from_pixels
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Returns the search radii per tile of the prepared frame, which `scan` has walked over. When `lens` enables eclipsed bokeh, they are followed by
    /// the reach of the near map, which is uploaded and returned too.
    ///
    /// # Errors
    /// Returns `SizeLimitExceeded` when the map does not fit a texture.
    fn search_radii_and_near_map(
        &self,
        scan: &LayerScan,
        prepared: &PreparedLayers,
        lens: Option<&ConvolveSettings>,
        tile_origin: glam::UVec2,
        max_radius_px: f32,
    ) -> Result<(Vec<f32>, Option<wgpu::TextureView>)> {
        let mut search_radii = scan.search_radii(max_radius_px, tile_origin, lens);
        if !lens.is_some_and(eclipses_bokeh) {
            return Ok((search_radii, None));
        }
        let part = NearMapPart {
            origin: [0, 0],
            layers: prepared,
        };
        let map = NearMap::new(
            [prepared.width, prepared.height],
            &[part],
            tile_origin.to_array().map(|value| value as usize),
            max_radius_px,
        );
        search_radii.extend(&map.smallest_reach);
        Ok((search_radii, Some(self.upload_near_map(&map)?)))
    }

    /// Returns the buffer with the topology of the integral trees of a `width` by `height` frame. It depends on the
    /// size only, so the buffer of the last size is kept. Without `use_integrals` it is a placeholder, because the
    /// shader still binds it.
    ///
    /// # Errors
    /// Returns `SizeLimitExceeded` when the topology does not fit 16-bit bounds or `max_storage` bytes.
    pub(super) fn integral_topology(
        &self,
        width: u32,
        height: u32,
        use_integrals: bool,
        max_storage: u64,
    ) -> Result<wgpu::Buffer> {
        let label = "Adaptive integral topology";
        if !use_integrals {
            return Ok(self.storage_buffer(label, bytemuck::bytes_of(&EMPTY_TOPOLOGY)));
        }
        // A poisoned lock still holds a valid cache: the entry is replaced whole.
        let mut cached = self
            .integral_topology_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((size, buffer)) = cached.as_ref()
            && *size == (width, height)
        {
            return Ok(buffer.clone());
        }
        let topology = gather_integral_topology(width, height)?;
        let bytes: &[u8] = bytemuck::cast_slice(&topology);
        if bytes.len() as u64 > max_storage {
            return Err(Error::SizeLimitExceeded);
        }
        let buffer = self.storage_buffer(label, bytes);
        *cached = Some(((width, height), buffer.clone()));
        Ok(buffer)
    }

    /// Creates the gather output buffer for `geometry`: the gathered layout, followed by the per-channel hidden far
    /// validity when `per_channel_hidden` (eclipsed exact gathers through apertures whose channels weigh differently), the
    /// validity that the far surface hides alone when `eclipsed`, and the completion marks.
    ///
    /// # Errors
    /// Returns `SizeLimitExceeded` when the buffer exceeds one storage binding.
    fn create_gather_output(
        &self,
        geometry: &validation::GatherGeometry,
        per_channel_hidden: bool,
        eclipsed: bool,
    ) -> Result<wgpu::Buffer> {
        let hidden_floats =
            u64::from(per_channel_hidden) * FAR_HIDDEN_CHANNEL_FLOATS + u64::from(eclipsed);
        let hidden_size = u64::from(geometry.width)
            * u64::from(geometry.height)
            * hidden_floats
            * std::mem::size_of::<f32>() as u64;
        let size = geometry.output_size
            + hidden_size
            + completion::marks_size(geometry.width, geometry.height);
        if size > geometry.max_storage {
            return Err(Error::SizeLimitExceeded);
        }
        Ok(self.gpu_buffer("Adaptive gathered output", size))
    }
}

/// Returns whether the exact gather aggregates nodes through `aperture`; see [`aperture_is_grouped`].
fn groups_aperture(aperture: Option<&MipmapBuffer>) -> bool {
    aperture.is_some_and(aperture_is_grouped)
}

/// Returns whether the integral trees of an exact gather hold the deviation of every node, in a frame whose largest CoC
/// magnitude is `largest_coc`.
pub(crate) fn node_deviations(
    largest_coc: f32,
    aperture: Option<&MipmapBuffer>,
    lens: Option<&ConvolveSettings>,
) -> bool {
    groups_aperture(aperture) || needs_node_deviations(aperture.is_none(), largest_coc, lens)
}

/// Returns whether a gather with `lens` is a plain round disc, which selects the plain-circle pipelines: no aperture
/// image (`has_aperture`), square pixels, and no non-uniform effect or axial aberration.
fn is_plain_circle(lens: Option<&ConvolveSettings>, has_aperture: bool) -> bool {
    !has_aperture
        && lens.is_none_or(|lens| {
            crate::convolve_settings::is_square_pixel_aspect(lens.pixel_aspect)
                && !GlobalFlags::from_bits_retain(lens.flags)
                    .intersects(GlobalFlags::USE_NON_UNIFORM | GlobalFlags::AXIAL_ABERRATION_ENABLE)
        })
}

/// Lens, aperture and specialization choice of one gather.
#[derive(Clone, Copy)]
struct GatherRequest<'a> {
    /// Lens and aperture settings, or `None` for a plain disc without lens effects.
    lens: Option<&'a ConvolveSettings>,
    /// Aperture mip chain of an image filter.
    aperture: Option<&'a MipmapBuffer>,
    /// Whether the fused plain-circle Accurate specialization may be used.
    fused_capped_circle: bool,
    /// GPU buffers of the preparation, from [`WgpuRunner::classify_and_prepare`].
    layers: Option<&'a ResidentLayers>,
    /// Quadrants per tile that the gather leaves unwritten; see
    /// [`WgpuRunner::gather_adaptive_frame_with_transmittance`].
    skipped_quadrants: Option<&'a [u32]>,
    /// Whether the source holds an alpha in every channel.
    is_matte: bool,
    /// Light that the gather may leave out.
    dim_light: Option<DimLight>,
}

/// Light around a part of a frame that the gather may leave out, because nothing uses it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DimLight {
    /// Part of the frame that is gathered whole: left, top, right and bottom in pixels.
    pub(crate) kept: [i32; 4],
    /// Largest value of red, green and blue of the light that may be missing outside it.
    pub(crate) limit: f32,
}

/// Edge in pixels of a gather tile.
const TILE: usize = 16;

/// Returns whether the gather writes pixel `(x, y)` of the frame of `geometry`, whose tiles have `classes`: the
/// pixels of skipped quadrants and the pixels at odd coordinates of sparse tiles stay unwritten.
fn gathered_pixel(
    classes: &[u32],
    geometry: &validation::GatherGeometry,
    x: usize,
    y: usize,
) -> bool {
    let (gx, gy) = (
        x + geometry.tile_origin.x as usize,
        y + geometry.tile_origin.y as usize,
    );
    let Some(&class) = classes.get(gy / TILE * geometry.tiles_x as usize + gx / TILE) else {
        return true;
    };
    let mask = class >> SKIPPED_QUADRANTS_SHIFT;
    let quadrant = gy % TILE / (TILE / 2) * 2 + gx % TILE / (TILE / 2);
    mask & (1 << quadrant) == 0 && (mask & SPARSE_TILE == 0 || (gx % 2 == 0 && gy % 2 == 0))
}

/// Returns the gather's class of every tile of `features`, with the tile's skipped quadrants (see
/// [`WgpuRunner::gather_adaptive_frame_with_transmittance`]) in its [`SKIPPED_QUADRANTS_SHIFT`] bits.
fn tile_classes(features: &[TileFeatures], skipped_quadrants: Option<&[u32]>) -> Vec<u32> {
    features
        .iter()
        .enumerate()
        .map(|(index, feature)| {
            let skipped = skipped_quadrants.map_or(0, |skipped| skipped[index]);
            adaptive_gather_tile_class(feature) | (skipped << SKIPPED_QUADRANTS_SHIFT)
        })
        .collect()
}

//! Frames in which every pixel has the same blur and lies behind the focal plane, as when the node blurs without a depth.
//! Nothing hides anything there and nothing lies in front, so the layers are the picture itself: no edge has to be looked
//! for, nothing has to be guessed, and the pass that lays the front over the far background has nothing to add.
use super::super::{
    GatherParams, LensSpecialization, TileFeatures, WgpuRunner, disc_shift, prepare::layers_size,
    receipts::Receipts,
};
use super::{
    APERTURE_VIEW, adaptive_gpu, dispatch::GatherBindings, empty, groups_aperture, is_plain_circle,
    native_lens, node_deviations, sparse::SparseFrame, tile_classes,
};
use crate::AdaptiveSampleBudget;
use crate::convolve_settings::{ConvolveSettings, GlobalFlags, NonUniformFlags};
use crate::error::{Error, Result};
use crate::renders::resize::MipmapBuffer;
use crate::runners::wgpu::{OPAQUE_ALPHA, dispatch_pass, source_is_opaque};
use ndarray::Array3;

/// Smallest blur in pixels with which the GPU gathers a frame of any size in two rounds: every second pixel, then those
/// between them where the picture bends. All of the picture is smooth then. At 50 px it already saved time with blades,
/// at 25 px it cost a tenth more.
const WIDE_BLUR_PX: f32 = 40.0;
/// Threads per workgroup edge of the shader that prepares the layers.
const WORKGROUP_EDGE: u32 = 8;
/// Alpha that the far occlusion pass leaves where the lens saw nothing (`FAR_UNKNOWN` in the shader).
const UNKNOWN: f32 = -1.0;
/// Alpha up to which a pixel counts as empty, as in `preserve_source_alpha_coverage` of the shader.
const EMPTY_ALPHA: f32 = 1.0e-6;

/// The picture that a frame of one blur is made of, for the last step of its pixels.
#[derive(Clone, Copy)]
pub(crate) struct EvenSource<'a> {
    /// Its pixels, four floats each.
    pub(crate) rgba: &'a [f32],
    /// Whether every pixel is opaque.
    opaque: bool,
}

impl<'a> EvenSource<'a> {
    /// Returns the picture `source` for a blur with the CoC `coc`, which has to lie behind the focal plane.
    ///
    /// # Errors
    /// Returns an error for a picture without four channels or with values that are not finite, and for a CoC that is not
    /// negative or over `max_radius_px`.
    pub(crate) fn new(source: &'a Array3<f32>, coc: f32, max_radius_px: f32) -> Result<Self> {
        let rgba = source.as_slice().ok_or(Error::NonContiguousArray)?;
        if rgba.is_empty() || source.dim().2 != 4 {
            return Err(Error::InvalidDimensions);
        }
        let is_finite =
            |band: std::ops::Range<usize>| rgba[band].iter().all(|value| value.is_finite());
        let is_radius = coc < 0.0 && -coc <= max_radius_px + f32::EPSILON;
        if !is_radius || crate::parallel::map_bands(rgba.len(), 1, is_finite).contains(&false) {
            return Err(Error::AdaptiveCocOutOfRange);
        }
        Ok(Self {
            rgba,
            opaque: source_is_opaque(source),
        })
    }

    /// Returns the pixels that the far occlusion pass left in `background`, [`super::GATHER_OUTPUT_CHANNELS`] floats each,
    /// as the gather would leave them with nothing in front.
    pub(super) fn finished(self, background: &[f32]) -> Vec<f32> {
        const CHANNELS: usize = super::GATHER_OUTPUT_CHANNELS;
        let mut finished: Vec<f32> = bytemuck::zeroed_vec(background.len());
        crate::parallel::fill_bands(&mut finished, CHANNELS, |start, band| {
            let pixels = background[start..start + band.len()]
                .as_chunks::<CHANNELS>()
                .0;
            let sources = self.rgba[start / CHANNELS * 4..].as_chunks::<4>().0;
            for ((to, from), source) in band
                .as_chunks_mut::<CHANNELS>()
                .0
                .iter_mut()
                .zip(pixels)
                .zip(sources)
            {
                let [r, g, b, a] =
                    self.with_source_alpha([from[0], from[1], from[2], from[3]], *source);
                *to = [r, g, b, a, a];
            }
        });
        finished
    }

    /// `preserve_source_alpha_coverage` of the shader, for the far background `color` over a pixel `source`.
    pub(crate) fn with_source_alpha(self, color: [f32; 4], source: [f32; 4]) -> [f32; 4] {
        let [r, g, b, alpha] = color;
        let alpha = if alpha == UNKNOWN { 0.0 } else { alpha };
        let is_empty = alpha <= EMPTY_ALPHA;
        if self.opaque && source[3] >= OPAQUE_ALPHA {
            return if is_empty {
                source
            } else {
                [r / alpha, g / alpha, b / alpha, 1.0]
            };
        }
        if is_empty && source[3] > 0.0 {
            source
        } else {
            [r, g, b, alpha]
        }
    }
}

/// Whether the far occlusion pass finds what fills the lens in the same walk as the colours (`fuses_far` and
/// `fuses_far_moved` in the shader). Then it costs nothing to ask for it.
fn fills_along(lens: &ConvolveSettings) -> bool {
    let flags = GlobalFlags::from_bits_retain(lens.flags);
    if !flags.contains(GlobalFlags::SIMPLE_DISC)
        || flags.contains(GlobalFlags::AXIAL_ABERRATION_ENABLE)
    {
        return false;
    }
    let effects = NonUniformFlags::from_bits_retain(lens.non_uniform_flags);
    !flags.contains(GlobalFlags::USE_NON_UNIFORM)
        || !effects
            .intersects(NonUniformFlags::SPHERICAL_ENABLED | NonUniformFlags::BARNDOORS_ENABLED)
}

impl WgpuRunner {
    /// Gathers the picture `source` of a `frame` of that width and height, with the CoC `coc` at every pixel, which is negative, and returns the channels of
    /// [`Self::gather_adaptive_frame_with_transmittance`]. The picture is the one that the preparation and gather of any
    /// frame give, up to the rounding of the last digit.
    ///
    /// # Errors
    /// Returns an error when the inputs are invalid or GPU work fails.
    pub(crate) async fn gather_even_frame(
        &self,
        source: EvenSource<'_>,
        frame: [usize; 2],
        coc: f32,
        max_radius_px: f32,
        sample_budget: AdaptiveSampleBudget,
        lens: &ConvolveSettings,
        aperture: Option<&MipmapBuffer>,
    ) -> Result<Array3<f32>> {
        let sample_offsets = self
            .adaptive_sample_offsets
            .as_ref()
            .ok_or(Error::AdaptiveClassifierUnavailable)?;
        // Only what lies in front of the focal plane eclipses anything.
        let lens = ConvolveSettings {
            flags: lens.flags & !GlobalFlags::ECLIPSED_BOKEH.bits(),
            ..*lens
        };
        let geometry = self.frame_geometry(frame.into(), Some(&lens))?;
        let size = (geometry.width, geometry.height);
        let receipts = Receipts::default();
        let layers = self.even_layers(source.rgba, size, coc, &receipts)?;
        let topology = self.integral_topology(size.0, size.1, true, geometry.max_storage)?;
        let nodes = self.build_gpu_integral_trees(
            &layers,
            &topology,
            size,
            node_deviations(-coc, aperture, Some(&lens)),
            geometry.max_storage,
            &receipts,
        )?;
        let adaptive_gpu::GatherTextures { textures, max_mip } =
            self.resident_layer_textures(size, &layers, true, &receipts)?;

        let aperture_texture = aperture
            .map(|own| self.upload_aperture_texture(own, Some(&lens), groups_aperture(aperture)))
            .transpose()?;
        let aperture_bounds = match aperture {
            Some(aperture) => self.upload_aperture_bounds(aperture, geometry.max_storage)?,
            None => self.storage_buffer(
                "Circular aperture unused bounds",
                bytemuck::cast_slice(&[1.0_f32; 8]),
            ),
        };
        let aperture_max_mip = aperture.map_or(0.0, |aperture| {
            aperture.get_images_view().len().saturating_sub(1) as f32
        });
        let [near_color, far_color, near_metadata, far_metadata] = textures
            .each_ref()
            .map(|texture| texture.create_view(&wgpu::TextureViewDescriptor::default()));
        let aperture_view = aperture_texture
            .as_ref()
            .unwrap_or(&textures[1])
            .create_view(&APERTURE_VIEW);
        let sampler = self.gather_sampler(aperture.is_some(), max_mip.max(aperture_max_mip));

        let tiles = geometry.tiles_x as usize * geometry.tiles_y as usize;
        let mut tile = TileFeatures { values: [0.0; 11] };
        tile.values[..2].fill(coc);
        let features = vec![tile; tiles];
        let black =
            empty::black_cells_of_even(source.rgba, frame, -coc, geometry.tile_origin, Some(&lens));
        let mut classes = tile_classes(&features, black.as_deref());
        let from_pixels = if -coc >= WIDE_BLUR_PX {
            0
        } else {
            self.sparse_from_pixels()
        };
        // As in the general gather, a coarse one would miss the bright lines of coma.
        let sparse = (!self.is_cpu() && !lens.has_coma())
            .then(|| SparseFrame::new(&geometry, &features, &classes, from_pixels))
            .flatten();
        if let Some(sparse) = &sparse {
            classes.extend(&sparse.marks);
        }
        let classes = self.storage_buffer(
            "Adaptive gather tile classes",
            bytemuck::cast_slice(&classes),
        );
        // The near radii, then the far ones. Of these the pass only asks whether to look for what fills the lens and hides
        // the rest. With one blur that takes the same part of every colour, which changes nothing.
        let native = native_lens(Some(&lens), size.0, size.1, max_radius_px, aperture);
        let far_radius = if fills_along(&native) { -coc } else { 0.0 };
        let mut radii = vec![0.0; tiles];
        radii.resize(2 * tiles, far_radius);
        let search_radii = self.storage_buffer(
            "Adaptive gather packed near/far search radii",
            bytemuck::cast_slice(&radii),
        );
        let shift = disc_shift(Some(&lens));
        let params = self.uniform_buffer(
            "Adaptive gather parameters",
            bytemuck::bytes_of(&GatherParams {
                frame: [size.0, size.1, geometry.tiles_x, geometry.tiles_y],
                tile_origin: geometry.tile_origin.to_array(),
                source_opaque: u32::from(source.opaque),
                first_group: 0,
                samples: sample_budget.kernel_params(),
                radius: [max_radius_px, max_mip, shift.x, shift.y],
            }),
        );
        let output = self.create_gather_output(&geometry, false, false)?;
        let lens_buffer =
            self.uniform_buffer("Adaptive lens parameters", bytemuck::bytes_of(&native));
        let bindings = GatherBindings {
            params: &params,
            sampler: &sampler,
            output: &output,
            // The far layer is the picture.
            source_view: &far_color,
            near_color_view: &near_color,
            far_color_view: &far_color,
            near_metadata_view: &near_metadata,
            far_metadata_view: &far_metadata,
            classes: &classes,
            sample_offsets,
            search_radii: &search_radii,
            lens: &lens_buffer,
            work: None,
            integral_nodes: [&nodes[0], &nodes[1]],
            aperture_view: &aperture_view,
            aperture_bounds: &aperture_bounds,
            topology: &topology,
            near_map_view: &far_color,
        };
        let pipelines = self.gather_pipeline(
            true,
            is_plain_circle(Some(&lens), aperture.is_some()),
            false,
            sparse.is_some(),
            LensSpecialization::of(&native),
        );
        let gathered = self
            .run_gather(
                &pipelines,
                &bindings,
                size,
                geometry.output_size,
                sparse.as_ref(),
                Some(source),
                &receipts,
            )
            .await?;
        self.keep_buffers(nodes.into_iter().chain([output, layers]));
        self.keep_textures(textures);
        Ok(gathered)
    }

    /// Returns the prepared layers of the picture `rgba` of `size` with the CoC `coc` at every pixel, in the layout of
    /// [`Self::upload_prepared_layers`]. The receipts of the jobs go to `receipts`.
    ///
    /// # Errors
    /// Returns an error when the upload memory cannot be mapped or the pipeline is missing.
    fn even_layers(
        &self,
        rgba: &[f32],
        size: (u32, u32),
        coc: f32,
        receipts: &Receipts,
    ) -> Result<wgpu::Buffer> {
        let spread = self
            .adaptive_spread_even
            .as_ref()
            .ok_or(Error::AdaptiveClassifierUnavailable)?;
        let source = self.uploaded_buffer(
            "Adaptive source color",
            bytemuck::cast_slice(rgba),
            receipts,
        )?;
        let layers = self.gpu_buffer("Adaptive layers of one blur", layers_size(size));
        let params = self.uniform_buffer(
            "Adaptive layers of one blur parameters",
            bytemuck::cast_slice(&[size.0, size.1, coc.to_bits(), 0]),
        );
        let group = self.buffer_bind_group(
            "Adaptive layers of one blur bindings",
            spread,
            &[(0, &params), (1, &source), (2, &layers)],
        );
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Adaptive layers of one blur encoder"),
            });
        dispatch_pass(
            &mut encoder,
            "Adaptive layers of one blur",
            spread,
            &group,
            [
                size.0.div_ceil(WORKGROUP_EDGE),
                size.1.div_ceil(WORKGROUP_EDGE),
            ],
        );
        self.submit_with_receipt(encoder, "layers of one blur", receipts);
        self.keep_buffers([source]);
        Ok(layers)
    }
}

/// Tests of the last step of the pixels.
#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies that the alpha of the source is kept as the shader keeps it.
    #[test]
    fn test_finished_pixels_keep_the_alpha_of_their_source() {
        let source = [0.1, 0.2, 0.3, 1.0];
        let finished = |background: [f32; 5], alpha: f32, opaque: bool| {
            let rgba = [source[0], source[1], source[2], alpha];
            let finished = EvenSource {
                rgba: &rgba,
                opaque,
            }
            .finished(&background);
            assert_eq!(finished[3], finished[4]);
            <[f32; 4]>::try_from(&finished[..4]).unwrap()
        };
        assert_eq!(
            finished([0.2, 0.4, 0.1, 0.5, 0.0], 1.0, true),
            [0.4, 0.8, 0.2, 1.0]
        );
        assert_eq!(finished([0.0, 0.0, 0.0, UNKNOWN, 0.0], 1.0, true), source);
        assert_eq!(
            finished([0.2, 0.4, 0.1, 0.5, 0.0], 0.7, false),
            [0.2, 0.4, 0.1, 0.5]
        );
        assert_eq!(
            finished([0.0, 0.0, 0.0, 0.0, 0.0], 0.7, false),
            [0.1, 0.2, 0.3, 0.7]
        );
        assert_eq!(
            finished([0.0, 0.0, 0.0, UNKNOWN, 0.0], 0.0, false),
            [0.0; 4]
        );
    }
}

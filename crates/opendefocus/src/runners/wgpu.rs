//! WGPU runner: adapter and device setup, the pipeline and buffer fields, and the uniform parameter structs
//! that mirror the WGSL shader layouts. Each stage's dispatch code lives in a submodule.
/// Adaptive pipeline construction and dispatch on the runner.
#[path = "adaptive_gpu.rs"]
mod adaptive_gpu;
/// Streaming of large frames as disjoint source cores with halos.
mod adaptive_streaming;
/// Reuse of the last built aperture across frames.
mod aperture_cache;
/// Tile classifier dispatch.
mod classify;
/// Adaptive gather dispatch and integral-tree subtree ends.
mod gather;
/// Weights of single points of light, for the test view.
pub(crate) mod dot_grid;
/// Integral tree construction on the GPU.
mod integral_trees;
/// Near map upload.
mod near_map;
/// Compute pipeline creation for the adaptive shaders.
mod pipelines;
/// GPU memory kept between renders.
mod pool;
/// Diffusion and bloom scatter dispatch.
mod post;
/// Layer preparation dispatch: near and far initialization, jump flooding and composition.
mod prepare;
/// Focal and bokeh preview dispatch.
mod preview;
/// Mip pyramid reduction and packing dispatch.
mod pyramid;
/// Proof that every GPU job ran.
mod receipts;

pub(crate) use adaptive_streaming::{StreamGather, StreamSource};
use aperture_cache::CachedAperture;
use gather::GatherPipelines;
pub(crate) use gather::{DimLight, EvenSource, GATHER_OUTPUT_CHANNELS, node_deviations};
use pipelines::{LensSpecialization, NEAR_MAP_BINDING, eclipses_bokeh};
#[cfg(test)]
#[path = "adaptive_streaming_gpu_tests.rs"]
/// Hardware tests for streamed gathers.
mod adaptive_streaming_gpu_tests;
#[cfg(test)]
#[path = "adaptive_streaming_seam_gpu_tests.rs"]
/// Hardware tests for streamed gathers across a source core seam.
mod adaptive_streaming_seam_gpu_tests;
#[cfg(test)]
/// Tests for the tile classifier.
mod classifier_tests;
#[cfg(test)]
/// Hardware tests for the adaptive gather.
mod gather_tests;
#[cfg(test)]
/// Hardware tests for lens effects.
mod lens_tests;
#[cfg(test)]
/// Tests that compare GPU output with analytic probes instead of CPU oracles.
mod oracle_free_tests;
#[cfg(test)]
/// Hardware tests for layer preparation.
mod preparation_tests;

use crate::abort::get_aborted;
use crate::error::{Error, Result};
use crate::runners::adaptive::PreparedLayers;
use ndarray::Array3;
use wgpu::util::DeviceExt;
use wgpu::{ExperimentalFeatures, Limits};

#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
/// Per-tile features from the classifier: eleven floats per 16x16 tile, documented on `values`.
pub struct TileFeatures {
    /// min/max signed `CoC`, min/max alpha, min/max luminance, max local contrast,
    /// peak luminance, reason bits, class (0 sharp, 1 smooth, 2 detail), max adjacent `CoC` step.
    pub values: [f32; 11],
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
/// Uniform parameters of the classifier pass.
struct ClassifierParams {
    /// Frame width in pixels.
    width: u32,
    /// Frame height in pixels.
    height: u32,
    /// Number of tile columns.
    tiles_x: u32,
    /// Number of tile rows.
    tiles_y: u32,
    /// Global x origin of the frame, which keeps tiles aligned for cropped frames.
    origin_x: i32,
    /// Global y origin of the frame, which keeps tiles aligned for cropped frames.
    origin_y: i32,
    /// Largest neighbour search reach in tiles.
    max_search_tiles: u32,
    /// Explicit padding that keeps the uniform layout aligned.
    padding: u32,
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
/// Uniform parameters of the layer preparation pass.
struct PrepareParams {
    /// Frame width in pixels.
    width: u32,
    /// Frame height in pixels.
    height: u32,
    /// Jump-flood step distance in pixels for the current pass.
    jump_step: u32,
    /// 1 when the input CoC is positive in front of focus, 0 when it is negative.
    foreground_positive: u32,
    /// Largest search radius in pixels.
    max_radius: f32,
    /// 1 when every pixel's surfaces are known, so that no edge has to be guessed from colours.
    measured: u32,
    /// Pixels that hold surfaces on both sides of the focal plane.
    behind_count: u32,
    /// Places in a row of the light around.
    around_columns: u32,
    /// Column and row of the first pixel in the frame whose light around was measured.
    around_origin: [u32; 2],
    /// Explicit padding that keeps the uniform layout aligned.
    padding: [u32; 2],
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
/// Uniform parameters of one pyramid reduction step.
struct PyramidParams {
    /// Frame dimensions for the reduction step, packed into four words as the pyramid shader reads them.
    frame: [u32; 4],
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
/// Uniform parameters of one post pass dispatch.
struct PostParams {
    /// Source width and height, then target width and height, in texels.
    sizes: [u32; 4],
    /// Weight of the target level, weight of the coarser level, and the scattered share; for the aberration, the
    /// full-frame pixel of the window's first texel.
    weights: [f32; 4],
    /// Bloom threshold, knee, and 1 when only the light above the threshold scatters.
    bloom: [f32; 4],
    /// Lens centre in full-frame pixels, the shift of a colour at place 1 at field height 1 in physical pixels, and half
    /// the diagonal.
    lens: [f32; 4],
    /// Gamma of the shift, and the factors from pixel offsets (x, y) to physical offsets.
    lateral: [f32; 4],
    /// Places of red, green and blue along the shift, and how far the light of each is blended.
    colors: [f32; 4],
    /// Cosine and sine of the turn of the shift, the field height up to which nothing moves, and 1 to write the alphas
    /// of the colours.
    turn: [f32; 4],
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
/// Uniform parameters of one gather dispatch.
struct GatherParams {
    /// Frame dimensions and origin, packed into four words as the gather shader reads them.
    frame: [u32; 4],
    /// Origin of the dispatched tile block in the frame.
    tile_origin: [u32; 2],
    /// 1 when the source alpha is opaque everywhere, which enables opaque coverage restore.
    source_opaque: u32,
    /// Column and row of the first workgroup of the job, 16 bits each.
    first_group: u32,
    /// Sample counts for the smooth and detail tiers, followed by their offsets in the sample table.
    samples: [u32; 4],
    /// Gather radii in pixels, in the order the gather shader reads them.
    radius: [f32; 4],
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
/// Uniform parameters of one preview dispatch.
struct PreviewParams {
    /// Preview image dimensions, packed as the preview shader reads them.
    dimensions: [u32; 4],
    /// Chunk parameters for chunked preview dispatch.
    chunk: [u32; 4],
    /// Lens shape parameters of the preview.
    shape: [f32; 4],
    /// Ring parameters of the preview lens.
    ring: [f32; 4],
    /// Colour parameters of the preview.
    color: [f32; 4],
}

#[derive(Debug, Clone)]
/// Owns the WGPU device and queue and the adaptive pipelines. The core stages are built by `new_adaptive`; the convolution and preview pipelines are built on first use.
pub struct WgpuRunner {
    /// The WGPU device the renderer allocates resources on.
    pub device: wgpu::Device,
    /// Command queue used for uploads and submissions.
    queue: wgpu::Queue,
    /// Tile classifier pipeline.
    adaptive_classifier: Option<wgpu::ComputePipeline>,
    /// Jump-flood propagation pipeline.
    adaptive_propagation: Option<wgpu::ComputePipeline>,
    /// Layer initialization pipeline of the prepare stage.
    adaptive_prepare_init: Option<wgpu::ComputePipeline>,
    /// Jump-flood step pipeline of the prepare stage.
    adaptive_prepare_jump: Option<wgpu::ComputePipeline>,
    /// Composition pipeline of the prepare stage.
    adaptive_prepare_compose: Option<wgpu::ComputePipeline>,
    /// Second pass of the composition, for surfaces joined beside a pixel.
    adaptive_prepare_beside: Option<wgpu::ComputePipeline>,
    /// Looks for joined surfaces from one pixel per cell.
    adaptive_prepare_scout: Option<wgpu::ComputePipeline>,
    /// Pipeline of the prepare stage that splits pixels with known surfaces on both sides of the focal plane.
    adaptive_prepare_split: Option<wgpu::ComputePipeline>,
    /// Mip pyramid reduction pipeline.
    adaptive_pyramid: Option<wgpu::ComputePipeline>,
    /// Packing pipeline that writes the gather layout.
    adaptive_pack: Option<wgpu::ComputePipeline>,
    /// Prepares the layers of a frame of one blur.
    adaptive_spread_even: Option<wgpu::ComputePipeline>,
    /// Integral tree pipeline that sums one level of the near and far trees.
    adaptive_integral_tree: Option<wgpu::ComputePipeline>,
    /// Integral tree pipeline that sums one level of the rising sums of the far tree, on the CPU only.
    adaptive_integral_rises: Option<wgpu::ComputePipeline>,
    /// Sampled gather pipelines for Fast, one per lens flag combination, built on first use. Clones of the runner
    /// share the cache.
    adaptive_convolution_sampled: std::sync::Arc<
        std::sync::Mutex<std::collections::HashMap<LensSpecialization, GatherPipelines>>,
    >,
    /// Exact Accurate gather pipelines, one per lens flag combination and for whole and sparse frames, built on first
    /// use. Clones of the runner share the cache.
    adaptive_convolution_high: std::sync::Arc<
        std::sync::Mutex<std::collections::HashMap<(LensSpecialization, bool), GatherPipelines>>,
    >,
    /// Exact plain-circle Accurate specializations without and with eclipsed bokeh, for whole and then for sparse frames,
    /// built on first use.
    adaptive_convolution_circle: [std::sync::OnceLock<GatherPipelines>; 4],
    /// Fused plain-circle Accurate specializations that walk the near tree once, without and with eclipsed bokeh, built
    /// on first use.
    adaptive_convolution_circle_fused: [std::sync::OnceLock<GatherPipelines>; 4],
    /// The pass between the two gathers of a sparse frame, built on first use.
    adaptive_refine: std::sync::OnceLock<wgpu::ComputePipeline>,
    /// Frame size and buffer of the last integral tree topology. Clones of the runner share it.
    integral_topology_cache: std::sync::Arc<std::sync::Mutex<Option<((u32, u32), wgpu::Buffer)>>>,
    /// Last apertures built and their inputs, most recently used first, reused while they are unchanged. Clones of
    /// the runner share them.
    aperture_cache: std::sync::Arc<std::sync::Mutex<Vec<CachedAperture>>>,
    /// Large buffers and textures kept between renders. Clones of the runner share them.
    pool: pool::Pool,
    /// Seconds that the last gather of each kind took for each part of its work, see `gather::strips`. Clones of the runner
    /// share them.
    gather_times: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<LensSpecialization, f64>>>,
    /// Names of the jobs that the next renders lose, for tests of the receipts.
    #[cfg(test)]
    pub(crate) dropped_jobs: std::sync::Arc<std::sync::Mutex<Vec<&'static str>>>,
    /// Smallest frame in pixels that is gathered in two rounds, so that tests of it need no 4K frames.
    #[cfg(test)]
    pub(crate) sparse_from_pixels: std::sync::Arc<std::sync::atomic::AtomicU32>,
    /// Rows of the first strip of a slow gather, so that tests of the strips need no large frames, or 0 for one job.
    #[cfg(test)]
    pub(crate) first_strip: std::sync::Arc<std::sync::atomic::AtomicU32>,
    /// Accurate gather for streamed source cores, built on first use.
    adaptive_convolution_stream_high: std::sync::Arc<
        std::sync::Mutex<std::collections::HashMap<LensSpecialization, wgpu::ComputePipeline>>,
    >,
    /// Compaction pipeline that packs finalized RGBA into 16 bytes per pixel, built on first use.
    adaptive_stream_compact: std::sync::OnceLock<wgpu::ComputePipeline>,
    /// Focal and bokeh preview pipeline, built on first use.
    adaptive_preview: std::sync::OnceLock<wgpu::ComputePipeline>,
    /// Diffusion and bloom pipelines, built on first use.
    post: std::sync::OnceLock<post::PostPipelines>,
    /// Pipeline of the test view, built on first use.
    dot_grid: std::sync::OnceLock<wgpu::ComputePipeline>,
    /// Sample offset table buffer, created by `new_adaptive`.
    adaptive_sample_offsets: Option<wgpu::Buffer>,
    /// Why wgpu gave up the device, once it did. Clones of the runner share it.
    lost: std::sync::Arc<std::sync::OnceLock<String>>,
    /// Name of the graphics backend, such as Metal.
    backend_name: String,
    /// Name of the selected adapter as reported by WGPU.
    adapter_name: String,
}

/// Largest single buffer of a render, on the GPU and on the CPU: 1 GiB. The preparation needs 52 bytes per pixel, so a 4K
/// frame fits in one piece with the border that a wide blur with astigmatism puts around it (11.6 million pixels).
pub(crate) const MAX_BUFFER_BYTES: u64 = 1 << 30;

/// Rejects non-finite or out-of-range prepared `CoC` (and non-finite source
/// pixels when `rgba` is given) before any GPU work is recorded.
///
/// # Errors
/// Returns `AdaptiveCocOutOfRange` when the CoC magnitude exceeds `max_radius_px`, or when any CoC or source value is not finite.
pub(crate) fn validate_adaptive_inputs(
    rgba: Option<&Array3<f32>>,
    coc: &ndarray::Array2<f32>,
    max_radius_px: f32,
) -> Result<()> {
    if !max_radius_px.is_finite()
        || max_radius_px < 0.0
        || any_value(&coc.view().into_dyn(), |value| {
            !value.is_finite() || value.abs() > max_radius_px + f32::EPSILON
        })
        || rgba.is_some_and(|rgba| any_value(&rgba.view().into_dyn(), |value| !value.is_finite()))
    {
        return Err(Error::AdaptiveCocOutOfRange);
    }
    Ok(())
}
/// Smallest alpha that counts as opaque.
pub(super) const OPAQUE_ALPHA: f32 = 1.0 - 1.0e-6;

/// Returns true when `source` is RGBA and every pixel is opaque, which enables the opaque coverage restore. Rows are
/// scanned in bands at the same time: one thread took 4 ms per 1080p frame, before its gather could start.
pub(crate) fn source_is_opaque(source: &Array3<f32>) -> bool {
    const CHANNELS: usize = 4;
    if source.dim().2 != CHANNELS {
        return false;
    }
    match source.as_slice() {
        Some(values) => !crate::parallel::map_bands(values.len(), CHANNELS, |band| {
            values[band]
                .as_chunks::<CHANNELS>()
                .0
                .iter()
                .all(|pixel| pixel[CHANNELS - 1] >= OPAQUE_ALPHA)
        })
        .contains(&false),
        None => source
            .index_axis(ndarray::Axis(2), CHANNELS - 1)
            .iter()
            .all(|alpha| *alpha >= OPAQUE_ALPHA),
    }
}

/// Returns true when `test` holds for any of `values`.
fn any_value(values: &ndarray::ArrayViewD<'_, f32>, test: impl Fn(f32) -> bool + Sync) -> bool {
    match values.as_slice() {
        Some(slice) => crate::parallel::map_bands(slice.len(), 1, |band| {
            slice[band].iter().any(|value| test(*value))
        })
        .contains(&true),
        None => values.iter().any(|value| test(*value)),
    }
}

/// Returns the display name of a WGPU backend as shown in device descriptions.
fn backend_label(backend: wgpu::Backend) -> &'static str {
    match backend {
        wgpu::Backend::Vulkan => "Vulkan",
        wgpu::Backend::Metal => "Metal",
        wgpu::Backend::Dx12 => "DirectX 12",
        wgpu::Backend::Gl => "OpenGL",
        wgpu::Backend::BrowserWebGpu => "WebGPU",
        wgpu::Backend::Noop => "Unknown",
    }
}

/// Hands a mapped-buffer result to the reader waiting on `sender`. The reader is gone when the render
/// future was dropped before the map finished, and then nobody is left to inform.
pub(crate) fn complete_readback<T>(sender: futures_channel::oneshot::Sender<T>, result: T) {
    sender.send(result).ok();
}

/// Returns the sub-texel shift applied to the bokeh shape when the lens inverts the foreground shape.
pub(crate) fn disc_shift(lens: Option<&crate::convolve_settings::ConvolveSettings>) -> glam::Vec2 {
    lens.filter(|lens| {
        crate::convolve_settings::GlobalFlags::from_bits_retain(lens.flags)
            .contains(crate::convolve_settings::GlobalFlags::INVERSE_FOREGROUND_BOKEH_SHAPE)
    })
    .map_or(glam::Vec2::ZERO, |lens| {
        2.0 / lens.filter_resolution.as_vec2()
    })
}

/// Binds the whole `buffer` at `binding`.
pub(crate) fn buffer_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// Binds `view` at `binding`.
pub(crate) fn view_entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

/// Records one compute pass that runs `pipeline` with `bind_group` over `workgroups` groups.
pub(crate) fn dispatch_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &'static str,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    workgroups: [u32; 2],
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.dispatch_workgroups(workgroups[0], workgroups[1], 1);
}

/// Part of the mapped memory of an upload, which one thread fills.
struct UploadBand<'a>(wgpu::WriteOnly<'a, [u8]>);

// SAFETY: the band is the only access to its bytes, and bytes may be written from any thread. wgpu implements `Send` for
// sized contents only.
unsafe impl Send for UploadBand<'_> {}

impl UploadBand<'_> {
    /// Copies `rows`, `row_bytes` each, to multiples of `stride` bytes.
    fn write(mut self, rows: &[u8], row_bytes: usize, stride: usize) {
        if row_bytes == stride {
            self.0.copy_from_slice(rows);
            return;
        }
        for (row, values) in rows.chunks(row_bytes).enumerate() {
            let start = row * stride;
            self.0
                .slice(start..start + values.len())
                .copy_from_slice(values);
        }
    }
}

impl WgpuRunner {
    /// Creates a read-only storage buffer holding `contents`.
    pub(crate) fn storage_buffer(&self, label: &'static str, contents: &[u8]) -> wgpu::Buffer {
        let aligned = contents
            .len()
            .is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT as usize);
        if contents.is_empty() || !aligned {
            return self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage: wgpu::BufferUsages::STORAGE,
                });
        }
        // A buffer mapped at creation is zero-filled before the copy; a queued write of the whole buffer is not. The
        // layer and tree uploads are tens of megabytes per frame.
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: contents.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buffer, 0, contents);
        buffer
    }

    /// Returns a pooled buffer holding `contents`, for [`Self::keep_buffers`] after its use.
    ///
    /// # Errors
    /// Returns an error when the upload memory cannot be mapped.
    fn uploaded_buffer(
        &self,
        label: &'static str,
        contents: &[u8],
        receipts: &receipts::Receipts,
    ) -> Result<wgpu::Buffer> {
        let buffer = self.gpu_buffer(label, contents.len() as u64);
        self.write_rows(&buffer, contents, (1, 1), receipts)?;
        Ok(buffer)
    }

    /// Writes the whole of `buffer`: the rows of `contents`, `row_bytes` each, every one of them at a multiple of
    /// `stride` bytes. The bytes between rows are undefined; equal sizes mean one run of bytes. Large contents are
    /// copied on all threads to pooled memory, by a job whose receipt goes to `receipts`.
    ///
    /// # Errors
    /// Returns an error when the upload memory cannot be mapped.
    pub(crate) fn write_rows(
        &self,
        buffer: &wgpu::Buffer,
        contents: &[u8],
        (row_bytes, stride): (usize, usize),
        receipts: &receipts::Receipts,
    ) -> Result<()> {
        // The CPU device has no memory of its own: a write there is the copy itself. Small buffers are always new, so a
        // lost write leaves no old contents in them.
        if row_bytes == stride && (self.is_cpu() || buffer.size() < pool::MIN_BYTES) {
            self.queue.write_buffer(buffer, 0, contents);
            return Ok(());
        }
        let upload = self.upload_buffer(buffer.size());
        let mut mapped = self.map_for_upload(&upload)?;
        let band = (contents.len() / row_bytes)
            .div_ceil(crate::parallel::thread_count())
            .max(1);
        let mut rest = mapped.slice(..);
        let mut tasks = Vec::new();
        for rows in contents.chunks(band * row_bytes) {
            let bytes = (band * stride).min(rest.len());
            let (target, after) = rest.split_at(bytes);
            rest = after;
            let target = UploadBand(target);
            tasks.push(move || target.write(rows, row_bytes, stride));
        }
        crate::parallel::run_all(tasks);
        drop(mapped);
        upload.unmap();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Upload encoder"),
            });
        encoder.copy_buffer_to_buffer(&upload, 0, buffer, 0, buffer.size());
        self.submit_with_receipt(encoder, "upload", receipts);
        self.keep_buffers([upload]);
        Ok(())
    }

    /// Creates a uniform buffer holding `contents`.
    pub(crate) fn uniform_buffer(&self, label: &'static str, contents: &[u8]) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: wgpu::BufferUsages::UNIFORM,
            })
    }

    /// Creates a bind group for `pipeline` that binds each of `buffers` whole at its binding index.
    pub(crate) fn buffer_bind_group(
        &self,
        label: &'static str,
        pipeline: &wgpu::ComputePipeline,
        buffers: &[(u32, &wgpu::Buffer)],
    ) -> wgpu::BindGroup {
        let entries: Vec<_> = buffers
            .iter()
            .map(|(binding, buffer)| buffer_entry(*binding, buffer))
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        })
    }

    /// Blocks until all submitted GPU work has finished.
    ///
    /// # Errors
    /// Returns an error when the device cannot be polled or was lost.
    pub(crate) fn wait_for_gpu(&self) -> Result<()> {
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        self.check_device()
    }

    /// Checks that the device still works: wgpu drops work for a lost device without an error of its own.
    ///
    /// # Errors
    /// Returns `GpuLost` with wgpu's reason.
    fn check_device(&self) -> Result<()> {
        self.lost
            .get()
            .map_or(Ok(()), |reason| Err(Error::GpuLost(reason.clone())))
    }

    /// Creates a runner on the first suitable WGPU adapter. On macOS only the Metal backend is used; elsewhere all backends are tried.
    ///
    /// The high-performance adapter is tried first, then the fallback adapter. The device requests `FLOAT32_FILTERABLE`, a 16384 texture dimension limit and a buffer limit of 512 MiB or the adapter maximum, whichever is smaller.
    ///
    /// # Errors
    /// Returns `NoAdapter` when no adapter is found, or a wgpu error when the device cannot be created.
    #[cfg(test)]
    pub async fn new() -> Result<Self> {
        Self::new_on(true).await
    }

    /// Creates a runner on the CPU device.
    #[cfg(all(feature = "cpu", not(target_arch = "wasm32")))]
    fn new_cpu() -> Self {
        let (device, queue) = crate::runners::cpu::device_and_queue();
        Self::with_device(
            device,
            queue,
            "openBokeh".to_string(),
            "CPU".to_string(),
            pool::bytes_to_keep(wgpu::DeviceType::Cpu),
        )
    }

    /// Creates a runner like [`Self::new`], or on the CPU when `use_gpu` is off, when there is no suitable GPU, or when
    /// the environment variable `OPENBOKEH_USE_GPU` is 0.
    ///
    /// # Errors
    /// Returns the errors from [`Self::new`]. Without the `cpu` feature there is no CPU device, and a missing GPU gives
    /// `NoAdapter`.
    pub async fn new_on(use_gpu: bool) -> Result<Self> {
        #[cfg(all(feature = "cpu", not(target_arch = "wasm32")))]
        {
            if !use_gpu || std::env::var("OPENBOKEH_USE_GPU").is_ok_and(|value| value == "0") {
                return Ok(Self::new_cpu());
            }
            match Self::new_gpu().await {
                Err(Error::NoAdapter) => Ok(Self::new_cpu()),
                result => result,
            }
        }
        #[cfg(not(all(feature = "cpu", not(target_arch = "wasm32"))))]
        {
            let _ = use_gpu;
            Self::new_gpu().await
        }
    }

    /// Creates a runner on the first suitable GPU; see [`Self::new`].
    async fn new_gpu() -> Result<Self> {
        #[cfg(target_os = "macos")]
        let backends = wgpu::Backends::METAL;

        #[cfg(not(target_os = "macos"))]
        let backends = wgpu::Backends::all();

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });

        let adapter = match instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                apply_limit_buckets: false,
            })
            .await
        {
            Ok(adapter) => adapter,
            Err(_) => instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: true,
                    compatible_surface: None,
                    apply_limit_buckets: false,
                })
                .await
                .map_err(|_| Error::NoAdapter)?,
        };

        let info = adapter.get_info();
        // A graphics driver that runs on the CPU is slower than the CPU device.
        if cfg!(feature = "cpu") && info.device_type == wgpu::DeviceType::Cpu {
            return Err(Error::NoAdapter);
        }
        let backend_name = backend_label(info.backend).to_string();
        let adapter_name = info.name.clone();

        // Raising a limit does not allocate a buffer.
        let supported_limits = adapter.limits();
        let adaptive_buffer_limit = MAX_BUFFER_BYTES
            .min(supported_limits.max_buffer_size)
            .min(supported_limits.max_storage_buffer_binding_size);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("GPU Device"),
                experimental_features: ExperimentalFeatures::disabled(),
                required_limits: Limits {
                    max_storage_buffer_binding_size: adaptive_buffer_limit,
                    max_buffer_size: adaptive_buffer_limit,
                    max_texture_dimension_2d: supported_limits.max_texture_dimension_2d.min(16_384),
                    // The shapes of coma are the layers of one texture.
                    max_texture_array_layers: supported_limits.max_texture_array_layers.min(2048),
                    ..Default::default()
                },
                required_features: wgpu::Features::FLOAT32_FILTERABLE,
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::default(),
            })
            .await?;
        let most_kept = pool::bytes_to_keep(info.device_type);
        Ok(Self::with_device(
            device,
            queue,
            adapter_name,
            backend_name,
            most_kept,
        ))
    }

    /// Creates a runner without pipelines on `device`, which keeps up to `most_kept` bytes between renders for each
    /// picture.
    fn with_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_name: String,
        backend_name: String,
        most_kept: u64,
    ) -> Self {
        let lost = std::sync::Arc::new(std::sync::OnceLock::new());
        let reason = std::sync::Arc::clone(&lost);
        device.set_device_lost_callback(move |kind, message| {
            reason.set(format!("{kind:?} {message}")).ok();
        });
        Self {
            device,
            queue,
            lost,
            adaptive_classifier: None,
            adaptive_propagation: None,
            adaptive_prepare_init: None,
            adaptive_prepare_jump: None,
            adaptive_prepare_compose: None,
            adaptive_prepare_beside: None,
            adaptive_prepare_scout: None,
            adaptive_prepare_split: None,
            adaptive_pyramid: None,
            adaptive_pack: None,
            adaptive_spread_even: None,
            adaptive_integral_tree: None,
            adaptive_integral_rises: None,
            adaptive_convolution_sampled: std::sync::Arc::default(),
            adaptive_convolution_high: std::sync::Arc::default(),
            adaptive_convolution_circle: Default::default(),
            adaptive_convolution_circle_fused: Default::default(),
            adaptive_refine: std::sync::OnceLock::new(),
            integral_topology_cache: std::sync::Arc::default(),
            aperture_cache: std::sync::Arc::default(),
            pool: pool::Pool::new(most_kept),
            gather_times: std::sync::Arc::default(),
            #[cfg(test)]
            dropped_jobs: std::sync::Arc::default(),
            #[cfg(test)]
            sparse_from_pixels: std::sync::Arc::new(gather::SPARSE_MIN_PIXELS.into()),
            #[cfg(test)]
            first_strip: std::sync::Arc::new(gather::FIRST_STRIP.into()),
            adaptive_convolution_stream_high: std::sync::Arc::default(),
            adaptive_stream_compact: std::sync::OnceLock::new(),
            adaptive_preview: std::sync::OnceLock::new(),
            post: std::sync::OnceLock::new(),
            dot_grid: std::sync::OnceLock::new(),
            adaptive_sample_offsets: None,
            backend_name,
            adapter_name,
        }
    }

    /// Creates a runner and builds the classifier, prepare, pyramid, pack, integral tree and sample offset pipelines.
    /// # Errors
    /// Returns the errors from [`Self::new`].
    #[cfg(test)]
    pub async fn new_adaptive() -> Result<Self> {
        Self::new_adaptive_on(true).await
    }

    /// Returns the adaptive runner of the running test: all pictures of a test come from one runner, as they do in the
    /// node. Starting a runner and building its pipelines takes the GPU longer than most of these pictures. A test has a
    /// thread of its own, so no two tests share a runner; where they run on the main thread, one after another, nothing
    /// is kept.
    /// # Errors
    /// Returns the errors from [`Self::new_adaptive`].
    #[cfg(test)]
    pub async fn of_this_test() -> Result<std::rc::Rc<Self>> {
        thread_local! {
            static KEPT: std::cell::OnceCell<std::rc::Rc<WgpuRunner>> = const { std::cell::OnceCell::new() };
        }
        if let Some(runner) = KEPT.with(|kept| kept.get().cloned()) {
            return Ok(runner);
        }
        let runner = std::rc::Rc::new(Self::new_adaptive().await?);
        if std::thread::current().name() != Some("main") {
            KEPT.with(|kept| kept.set(runner.clone()).ok());
        }
        Ok(runner)
    }

    /// Creates a runner like [`Self::new_adaptive`], on the CPU in the cases of [`Self::new_on`].
    /// # Errors
    /// Returns the errors from [`Self::new_on`].
    pub async fn new_adaptive_on(use_gpu: bool) -> Result<Self> {
        let mut runner = Self::new_on(use_gpu).await?;
        runner.adaptive_classifier = Some(Self::create_adaptive_classifier(&runner.device));
        runner.adaptive_propagation = Some(Self::create_adaptive_propagation(&runner.device));
        let [
            initialize,
            jump_flood,
            compose_layers,
            compose_beside,
            split_pixels,
            scout_spans,
        ] = Self::create_adaptive_prepare_pipelines(&runner.device);
        runner.adaptive_prepare_init = Some(initialize);
        runner.adaptive_prepare_jump = Some(jump_flood);
        runner.adaptive_prepare_compose = Some(compose_layers);
        runner.adaptive_prepare_beside = Some(compose_beside);
        runner.adaptive_prepare_scout = Some(scout_spans);
        runner.adaptive_prepare_split = Some(split_pixels);
        runner.adaptive_pyramid = Some(Self::create_adaptive_pyramid(&runner.device));
        runner.adaptive_pack = Some(Self::create_adaptive_pack(&runner.device));
        runner.adaptive_spread_even = Some(Self::create_adaptive_spread_even(&runner.device));
        let tree = |entry| Self::create_adaptive_integral_tree(&runner.device, entry);
        let rises = runner.is_cpu().then(|| tree("build_rise_level"));
        runner.adaptive_integral_tree = Some(tree("build_tree_level"));
        runner.adaptive_integral_rises = rises;
        runner.adaptive_sample_offsets = Some(Self::create_adaptive_sample_offsets(&runner.device));
        Ok(runner)
    }

    /// Whether this runner uses the CPU device.
    pub(crate) fn is_cpu(&self) -> bool {
        self.device.adapter_info().device_type == wgpu::DeviceType::Cpu
    }

    /// Returns the adapter and backend description, such as `Name - Metal`.
    pub(crate) fn device_description(&self) -> String {
        format!("{} - {}", self.adapter_name, self.backend_name)
    }
}

#[cfg(test)]
/// Tests for the WGPU backend display names.
mod tests {
    use super::{WgpuRunner, backend_label};
    use crate::error::Error;

    #[tokio::test]
    #[ignore = "requires an available hardware GPU"]
    /// Waiting for a device that is gone returns wgpu's reason instead of success.
    async fn hardware_lost_device_is_reported() {
        let runner = WgpuRunner::new().await.unwrap();
        runner.wait_for_gpu().unwrap();
        if runner.is_cpu() {
            return;
        }
        runner.device.destroy();
        assert!(
            matches!(runner.wait_for_gpu(), Err(Error::GpuLost(reason)) if reason.starts_with("Destroyed"))
        );
    }

    #[test]
    /// Verifies every WGPU backend maps to its readable device-description name.
    fn backend_label_names_every_backend() {
        assert_eq!(backend_label(wgpu::Backend::Vulkan), "Vulkan");
        assert_eq!(backend_label(wgpu::Backend::Metal), "Metal");
        assert_eq!(backend_label(wgpu::Backend::Dx12), "DirectX 12");
        assert_eq!(backend_label(wgpu::Backend::Gl), "OpenGL");
        assert_eq!(backend_label(wgpu::Backend::BrowserWebGpu), "WebGPU");
        assert_eq!(backend_label(wgpu::Backend::Noop), "Unknown");
    }
}

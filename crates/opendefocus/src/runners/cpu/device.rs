//! Buffers, textures and commands of the CPU device.
//!
//! Commands are recorded and carried out by `submit` before it returns, so nothing is ever pending. Features that the
//! renderer does not use are refused with a panic that names them.
use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::ops::Range;
use std::pin::Pin;
use std::ptr::null;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

#[allow(
    clippy::wildcard_imports,
    reason = "a device implements nearly all of them"
)]
use wgpu::custom::*;
use wgpu::{BufferAddress, Extent3d, TextureFormat};

use super::kernels::{Binding, GROUP_SLOTS, GROUPS, Image, Kernel, MAX_MIPS, find};

/// Largest texture side, as on a GPU.
const MAX_TEXTURE_SIDE: u32 = 16_384;
/// Alignment of buffers and textures: a cache line, more than the widest vector needs.
const ALIGNMENT: usize = 64;
/// Bytes of a texel in memory. Every format is held as four floats.
const TEXEL: usize = 16;

/// Creates the CPU device.
pub(crate) fn device_and_queue() -> (wgpu::Device, wgpu::Queue) {
    (
        wgpu::Device::from_custom(CpuDevice),
        wgpu::Queue::from_custom(CpuQueue),
    )
}

/// Reports a WGPU feature that the renderer does not use.
fn unsupported(what: &str) -> ! {
    panic!("CPU rendering does not support {what}")
}

/// Locks `mutex`; nothing here can leave the data half changed.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Zeroed memory that shaders and copies write to, as GPU memory: whoever records the commands keeps readers and
/// writers apart.
#[derive(Debug)]
struct Memory {
    /// The bytes, with room to align them.
    bytes: UnsafeCell<Vec<u8>>,
    /// First aligned byte.
    offset: usize,
    /// Usable bytes.
    len: usize,
}
// SAFETY: access follows the order of the recorded commands, as on a GPU.
unsafe impl Send for Memory {}
// SAFETY: as above.
unsafe impl Sync for Memory {}

impl Memory {
    /// Allocates `len` zeroed bytes. The system hands out zeroed pages, so this does not touch them.
    fn new(len: usize) -> Arc<Self> {
        let bytes = vec![0_u8; len + ALIGNMENT];
        let offset = bytes.as_ptr().align_offset(ALIGNMENT);
        Arc::new(Self {
            bytes: UnsafeCell::new(bytes),
            offset,
            len,
        })
    }

    /// Returns the address of a range, after checking that it is inside.
    fn at(&self, start: usize, len: usize) -> *mut u8 {
        assert!(
            start.checked_add(len).is_some_and(|end| end <= self.len),
            "range outside CPU memory"
        );
        // SAFETY: the vector never moves or resizes, and the range was checked.
        unsafe { (*self.bytes.get()).as_mut_ptr().add(self.offset + start) }
    }

    /// Copies `source` to `start`.
    fn write(&self, start: usize, source: &[u8]) {
        // SAFETY: `at` checks the range, and `source` is borrowed from outside this memory.
        unsafe {
            std::ptr::copy_nonoverlapping(
                source.as_ptr(),
                self.at(start, source.len()),
                source.len(),
            );
        }
    }

    /// Returns a range for reading.
    ///
    /// # Safety
    /// Nothing may write to the range meanwhile.
    unsafe fn slice(&self, start: usize, len: usize) -> &[u8] {
        // SAFETY: `at` checks the range; the caller rules out writers.
        unsafe { std::slice::from_raw_parts(self.at(start, len), len) }
    }
}

/// A buffer.
#[derive(Debug)]
struct CpuBuffer(Arc<Memory>);

impl CpuBuffer {
    /// Returns the memory of a WGPU buffer of this device.
    fn of(buffer: &wgpu::Buffer) -> &Arc<Memory> {
        buffer.as_custom::<Self>().map_or_else(
            || unsupported("buffers of another device"),
            |buffer| &buffer.0,
        )
    }

    /// Returns the memory behind the inner handle of a WGPU buffer.
    fn inner(buffer: &DispatchBuffer) -> &Arc<Memory> {
        buffer.as_custom::<Self>().map_or_else(
            || unsupported("buffers of another device"),
            |buffer| &buffer.0,
        )
    }
}

impl BufferInterface for CpuBuffer {
    fn map_async(&self, _: wgpu::MapMode, _: Range<BufferAddress>, callback: BufferMapCallback) {
        callback(Ok(()));
    }
    fn get_mapped_range(
        &self,
        range: Range<BufferAddress>,
    ) -> Result<DispatchBufferMappedRange, wgpu::MapRangeError> {
        let (start, len) = (range.start as usize, (range.end - range.start) as usize);
        Ok(DispatchBufferMappedRange::custom(Mapped {
            memory: Arc::clone(&self.0),
            start,
            len,
        }))
    }
    fn unmap(&self) {}
    fn destroy(&self) {}
}

/// A mapped range of a buffer: the memory itself.
#[derive(Debug)]
struct Mapped {
    /// Memory of the buffer.
    memory: Arc<Memory>,
    /// First byte.
    start: usize,
    /// Number of bytes.
    len: usize,
}

impl BufferMappedRangeInterface for Mapped {
    fn len(&self) -> usize {
        self.len
    }
    unsafe fn read_slice(&self) -> &[u8] {
        // SAFETY: WGPU does not submit work on a mapped buffer.
        unsafe { self.memory.slice(self.start, self.len) }
    }
    unsafe fn write_slice(&mut self) -> wgpu::WriteOnly<'_, [u8]> {
        // SAFETY: WGPU hands out each mapped range once, and `at` checks it.
        wgpu::WriteOnly::from(unsafe {
            std::slice::from_raw_parts_mut(self.memory.at(self.start, self.len), self.len)
        })
    }
}

/// Size and place of one mip of a texture.
#[derive(Debug, Clone, Copy)]
struct Mip {
    /// Width in texels.
    width: usize,
    /// Height in texels.
    height: usize,
    /// First byte in the texture's memory.
    start: usize,
}

/// A texture. Each mip holds its layers one after the other, four floats per texel.
#[derive(Debug)]
struct Texture {
    /// Format that copies to and from the texture use.
    format: TextureFormat,
    /// Mips from large to small.
    mips: Vec<Mip>,
    /// Array layers.
    layers: usize,
    /// The texels.
    memory: Arc<Memory>,
    /// What `alpha_of` returned last, until the texture is written to.
    alpha: Mutex<Option<Arc<Alpha>>>,
}

/// The alpha of a texture on its own. Each layer of a mip has its edge texels repeated once around it, so a blend of
/// four neighbours reads two pairs.
#[derive(Debug)]
struct Alpha {
    /// The values of each mip.
    mips: Vec<Vec<f32>>,
}

/// Where a copy finds its rows.
#[derive(Debug, Clone, Copy)]
struct Rows {
    /// First byte.
    offset: usize,
    /// Bytes from one row to the next.
    row: usize,
    /// Bytes from one layer to the next.
    layer: usize,
}

/// The part of a texture that a copy covers.
#[derive(Debug, Clone, Copy)]
struct Region {
    /// Mip level.
    mip: usize,
    /// First texel and layer.
    origin: [usize; 3],
    /// Width, height and layers.
    size: [usize; 3],
}

impl Region {
    /// Reads the region of a WGPU copy.
    fn new(texture: &wgpu::TexelCopyTextureInfo<'_>, size: Extent3d) -> Self {
        Self {
            mip: texture.mip_level as usize,
            origin: [texture.origin.x, texture.origin.y, texture.origin.z]
                .map(|value| value as usize),
            size: [size.width, size.height, size.depth_or_array_layers].map(|value| value as usize),
        }
    }
}

impl Texture {
    /// Returns a WGPU texture of this device.
    fn of(texture: &wgpu::Texture) -> &Arc<Self> {
        texture.as_custom::<CpuTexture>().map_or_else(
            || unsupported("textures of another device"),
            |texture| &texture.0,
        )
    }

    /// Bytes of a texel in a copy.
    fn copied_texel(&self) -> usize {
        match self.format {
            TextureFormat::Rgba32Float => TEXEL,
            TextureFormat::Rgba16Float => TEXEL / 2,
            _ => unsupported("this texture format"),
        }
    }

    /// Returns how `layout` places the rows of `region`.
    fn rows(&self, layout: wgpu::TexelCopyBufferLayout, region: &Region) -> Rows {
        let row = layout
            .bytes_per_row
            .map_or(region.size[0] * self.copied_texel(), |bytes| bytes as usize);
        let rows = layout
            .rows_per_image
            .map_or(region.size[1], |rows| rows as usize);
        Rows {
            offset: layout.offset as usize,
            row,
            layer: row * rows,
        }
    }

    /// Calls `copy` with the first byte of every row outside and inside the texture.
    fn each_row(&self, region: &Region, rows: Rows, mut copy: impl FnMut(usize, usize)) {
        let mip = self.mips[region.mip];
        let [x, y, z] = region.origin;
        let [width, height, layers] = region.size;
        assert!(
            x + width <= mip.width && y + height <= mip.height && z + layers <= self.layers,
            "copy outside a texture"
        );
        for layer in 0..layers {
            for row in 0..height {
                let texel = ((z + layer) * mip.height + y + row) * mip.width + x;
                copy(
                    rows.offset + layer * rows.layer + row * rows.row,
                    mip.start + texel * TEXEL,
                );
            }
        }
    }

    /// Returns the alpha on its own. Shaders write to no texture that has a view of layers, so copies are all that
    /// can change it.
    fn alpha_of(&self) -> Arc<Alpha> {
        let mut known = lock(&self.alpha);
        let alpha = known.get_or_insert_with(|| {
            let mips = self.mips.iter().map(|mip| {
                let (width, height) = (mip.width, mip.height);
                let mut values = Vec::with_capacity(self.layers * (width + 2) * (height + 2));
                for layer in 0..self.layers {
                    let start = mip.start + layer * width * height * TEXEL;
                    // SAFETY: commands run one after the other, so nothing writes to the texture meanwhile.
                    let texels = unsafe { self.memory.slice(start, width * height * TEXEL) };
                    let texels: &[[f32; 4]] = bytemuck::cast_slice(texels);
                    for y in 0..height + 2 {
                        let row = y.saturating_sub(1).min(height - 1) * width;
                        let row = &texels[row..row + width];
                        values.push(row[0][3]);
                        values.extend(row.iter().map(|texel| texel[3]));
                        values.push(row[width - 1][3]);
                    }
                }
                values
            });
            Arc::new(Alpha {
                mips: mips.collect(),
            })
        });
        Arc::clone(alpha)
    }

    /// Fills a region from `source`.
    fn write(&self, region: &Region, source: &[u8], rows: Rows) {
        *lock(&self.alpha) = None;
        let bytes = region.size[0] * self.copied_texel();
        self.each_row(region, rows, |outside, inside| {
            let source = &source[outside..outside + bytes];
            if self.format == TextureFormat::Rgba32Float {
                self.memory.write(inside, source);
            } else {
                let texels: Vec<f32> = source
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|half| half_to_float(u16::from_le_bytes(*half)))
                    .collect();
                self.memory.write(inside, bytemuck::cast_slice(&texels));
            }
        });
    }

    /// Copies a region to `target`.
    fn read(&self, region: &Region, target: &Memory, rows: Rows) {
        if self.format != TextureFormat::Rgba32Float {
            unsupported("reading this texture format back");
        }
        self.each_row(region, rows, |outside, inside| {
            // SAFETY: commands run one after the other, so nothing writes to the texture meanwhile.
            target.write(outside, unsafe {
                self.memory.slice(inside, region.size[0] * TEXEL)
            });
        });
    }
}

/// Converts a half float.
fn half_to_float(half: u16) -> f32 {
    let sign = u32::from(half & 0x8000) << 16;
    let (exponent, fraction) = (u32::from(half >> 10 & 0x1f), u32::from(half & 0x3ff));
    match exponent {
        // Zero and the smallest numbers, in steps of 2^-24.
        0 => f32::from_bits(sign | (fraction as f32 / 16_777_216.0).to_bits()),
        0x1f => f32::from_bits(sign | 0x7f80_0000 | fraction << 13),
        _ => f32::from_bits(sign | (exponent + 112) << 23 | fraction << 13),
    }
}

/// Handle of a texture.
#[derive(Debug)]
struct CpuTexture(Arc<Texture>);

impl TextureInterface for CpuTexture {
    fn create_view(&self, desc: &wgpu::TextureViewDescriptor<'_>) -> DispatchTextureView {
        let texture = &self.0;
        let first_mip = desc.base_mip_level as usize;
        let mips = desc
            .mip_level_count
            .map_or(texture.mips.len() - first_mip, |count| count as usize);
        let first_layer = desc.base_array_layer as usize;
        let layers = desc
            .array_layer_count
            .map_or(texture.layers - first_layer, |count| count as usize);
        let mut image = Image {
            texels: [null(); MAX_MIPS],
            widths: [0; MAX_MIPS],
            heights: [0; MAX_MIPS],
            mips: mips as i32,
            layers: layers as i32,
            alpha: [null(); MAX_MIPS],
        };
        for (level, mip) in texture.mips[first_mip..first_mip + mips].iter().enumerate() {
            let layer = mip.width * mip.height * TEXEL;
            image.texels[level] = texture
                .memory
                .at(mip.start + first_layer * layer, layers * layer)
                .cast();
            image.widths[level] = mip.width as i32;
            image.heights[level] = mip.height as i32;
        }
        DispatchTextureView::custom(View(Arc::new(ViewData {
            image,
            layered: desc.dimension == Some(wgpu::TextureViewDimension::D2Array),
            first_mip,
            first_layer,
            texture: Arc::clone(texture),
        })))
    }
    fn destroy(&self) {}
}

/// A view, and the memory it points into.
#[derive(Debug)]
struct ViewData {
    /// The view as shaders see it.
    image: Image,
    /// Whether shaders see layers.
    layered: bool,
    /// First mip of the texture that the view shows.
    first_mip: usize,
    /// First layer of the texture that the view shows.
    first_layer: usize,
    /// The texture, which keeps the texels alive.
    texture: Arc<Texture>,
}

/// A view of layers for one dispatch, with the alpha on its own.
struct Layered {
    /// The view as shaders see it.
    image: Box<Image>,
    /// Keeps the alpha alive.
    _alpha: Arc<Alpha>,
}

impl ViewData {
    /// Returns the view with the alpha on its own.
    fn with_alpha(&self) -> Layered {
        let alpha = self.texture.alpha_of();
        let mut image = Box::new(self.image);
        let mips = self.first_mip..self.first_mip + image.mips as usize;
        for (target, level) in image.alpha.iter_mut().zip(mips) {
            let mip = self.texture.mips[level];
            let layer = (mip.width + 2) * (mip.height + 2);
            *target = alpha.mips[level][self.first_layer * layer..].as_ptr();
        }
        Layered {
            image,
            _alpha: alpha,
        }
    }
}
// SAFETY: the pointers lead into the memory of `texture`, which may be shared.
unsafe impl Send for ViewData {}
// SAFETY: as above.
unsafe impl Sync for ViewData {}

/// Handle of a view.
#[derive(Debug)]
struct View(Arc<ViewData>);
impl TextureViewInterface for View {}

/// A sampler. Every sampler of the renderer is linear and clamps to the edge.
#[derive(Debug)]
struct Sampler {
    /// Whether it blends between mips.
    blend_mips: bool,
}
impl SamplerInterface for Sampler {}

/// One bound resource.
#[derive(Debug, Clone)]
enum Bound {
    /// Nothing at this number.
    Empty,
    /// A range of a buffer: first byte and length.
    Buffer(Arc<Memory>, usize, usize),
    /// A texture view.
    View(Arc<ViewData>),
    /// A sampler, and whether it blends between mips.
    Sampler(bool),
}

impl Bound {
    /// Returns the resource as a kernel sees it. The binding of a view of layers points into what `layered` gets.
    fn binding(&self, layered: &mut Vec<Layered>) -> Binding {
        let mut binding = Binding {
            data: std::ptr::null_mut(),
            size: 0,
            image: null(),
            blend_mips: false,
        };
        match self {
            Self::Empty => {}
            Self::Buffer(memory, start, len) => {
                binding.data = memory.at(*start, *len).cast::<c_void>();
                binding.size = *len;
            }
            Self::View(view) if view.layered => {
                let own = view.with_alpha();
                binding.image = &raw const *own.image;
                layered.push(own);
            }
            Self::View(view) => binding.image = &raw const view.image,
            Self::Sampler(blend_mips) => binding.blend_mips = *blend_mips,
        }
        binding
    }
}

/// Resources by binding number.
#[derive(Debug)]
struct BindGroup(Arc<Vec<Bound>>);
impl BindGroupInterface for BindGroup {}

/// A pipeline: one compiled shader.
#[derive(Debug)]
struct Pipeline(&'static Kernel);
impl ComputePipelineInterface for Pipeline {
    fn get_bind_group_layout(&self, _: u32) -> DispatchBindGroupLayout {
        DispatchBindGroupLayout::custom(Layout)
    }
}

/// Layouts and shader modules carry nothing: the kernels know their bindings.
#[derive(Debug)]
struct Layout;
impl BindGroupLayoutInterface for Layout {}
impl PipelineLayoutInterface for Layout {}
impl ShaderModuleInterface for Layout {
    fn get_compilation_info(&self) -> Pin<Box<dyn ShaderCompilationInfoFuture>> {
        Box::pin(std::future::ready(wgpu::CompilationInfo {
            messages: Vec::new(),
        }))
    }
}

/// The bind groups of a dispatch.
type BoundGroups = [Option<Arc<Vec<Bound>>>; GROUPS];

/// Returns the resources of `groups` by the numbers that kernels know, and what has to outlive them.
fn bindings_of(groups: &BoundGroups) -> (Vec<Binding>, Vec<Layered>) {
    let mut layered = Vec::new();
    let mut bindings = vec![Bound::Empty.binding(&mut layered); GROUPS * GROUP_SLOTS];
    for (group, slots) in groups
        .iter()
        .zip(bindings.as_chunks_mut::<GROUP_SLOTS>().0.iter_mut())
    {
        for (bound, slot) in group.iter().flat_map(|group| group.iter()).zip(slots) {
            *slot = bound.binding(&mut layered);
        }
    }
    (bindings, layered)
}

/// One recorded command.
#[derive(Debug)]
enum Command {
    /// Runs a shader.
    Dispatch(&'static Kernel, BoundGroups, [u32; 3]),
    /// Copies bytes between buffers: source, its start, target, its start, length.
    Copy(Arc<Memory>, usize, Arc<Memory>, usize, usize),
    /// Zeroes a range of a buffer.
    Clear(Arc<Memory>, usize, usize),
    /// Fills part of a texture from a buffer.
    ToTexture(Arc<Memory>, Rows, Arc<Texture>, Region),
    /// Copies part of a texture to a buffer.
    FromTexture(Arc<Texture>, Region, Arc<Memory>, Rows),
}

impl Command {
    /// Carries the command out.
    fn run(self) {
        match self {
            Self::Dispatch(kernel, bound, groups) => {
                let (bindings, _layered) = bindings_of(&bound);
                // SAFETY: `bound` and `_layered` keep the memory alive, and the renderer binds what its shaders declare.
                unsafe { kernel.dispatch(&bindings, groups) }
            }
            Self::Copy(source, from, target, to, len) => {
                // SAFETY: commands run one after the other; a copy within a buffer does not overlap.
                target.write(to, unsafe { source.slice(from, len) });
            }
            // SAFETY: `at` checks the range, and commands run one after the other.
            Self::Clear(memory, start, len) => unsafe { memory.at(start, len).write_bytes(0, len) },
            Self::ToTexture(source, rows, texture, region) => {
                // SAFETY: commands run one after the other.
                texture.write(&region, unsafe { source.slice(0, source.len) }, rows);
            }
            Self::FromTexture(texture, region, target, rows) => {
                texture.read(&region, &target, rows);
            }
        }
    }
}

/// Commands that an encoder and its passes record.
type Commands = Arc<Mutex<Vec<Command>>>;

/// Records commands.
#[derive(Debug, Default)]
struct Encoder(Commands);

impl Encoder {
    /// Adds a command.
    fn record(&self, command: Command) {
        lock(&self.0).push(command);
    }
}

impl CommandEncoderInterface for Encoder {
    fn copy_buffer_to_buffer(
        &self,
        source: &DispatchBuffer,
        from: BufferAddress,
        target: &DispatchBuffer,
        to: BufferAddress,
        size: Option<BufferAddress>,
    ) {
        let (source, target) = (CpuBuffer::inner(source), CpuBuffer::inner(target));
        let len = size.map_or(source.len - from as usize, |size| size as usize);
        self.record(Command::Copy(
            Arc::clone(source),
            from as usize,
            Arc::clone(target),
            to as usize,
            len,
        ));
    }
    fn copy_buffer_to_texture(
        &self,
        source: wgpu::TexelCopyBufferInfo<'_>,
        target: wgpu::TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        let (texture, region) = (Texture::of(target.texture), Region::new(&target, size));
        let rows = texture.rows(source.layout, &region);
        self.record(Command::ToTexture(
            Arc::clone(CpuBuffer::of(source.buffer)),
            rows,
            Arc::clone(texture),
            region,
        ));
    }
    fn copy_texture_to_buffer(
        &self,
        source: wgpu::TexelCopyTextureInfo<'_>,
        target: wgpu::TexelCopyBufferInfo<'_>,
        size: Extent3d,
    ) {
        let (texture, region) = (Texture::of(source.texture), Region::new(&source, size));
        let rows = texture.rows(target.layout, &region);
        self.record(Command::FromTexture(
            Arc::clone(texture),
            region,
            Arc::clone(CpuBuffer::of(target.buffer)),
            rows,
        ));
    }
    fn copy_texture_to_texture(
        &self,
        _: wgpu::TexelCopyTextureInfo<'_>,
        _: wgpu::TexelCopyTextureInfo<'_>,
        _: Extent3d,
    ) {
        unsupported("copies between textures")
    }
    fn begin_compute_pass(&self, _: &wgpu::ComputePassDescriptor<'_>) -> DispatchComputePass {
        DispatchComputePass::custom(Pass {
            commands: Arc::clone(&self.0),
            kernel: None,
            bound: BoundGroups::default(),
        })
    }
    fn begin_render_pass(&self, _: &wgpu::RenderPassDescriptor<'_>) -> DispatchRenderPass {
        unsupported("render passes")
    }
    fn finish(&mut self) -> DispatchCommandBuffer {
        DispatchCommandBuffer::custom(Recorded(Mutex::new(std::mem::take(&mut *lock(&self.0)))))
    }
    fn clear_texture(&self, _: &DispatchTexture, _: &wgpu::ImageSubresourceRange) {
        unsupported("clearing textures")
    }
    fn clear_buffer(
        &self,
        buffer: &DispatchBuffer,
        offset: BufferAddress,
        size: Option<BufferAddress>,
    ) {
        let memory = CpuBuffer::inner(buffer);
        let len = size.map_or(memory.len - offset as usize, |size| size as usize);
        self.record(Command::Clear(Arc::clone(memory), offset as usize, len));
    }
    fn insert_debug_marker(&self, _: &str) {}
    fn push_debug_group(&self, _: &str) {}
    fn pop_debug_group(&self) {}
    fn write_timestamp(&self, _: &DispatchQuerySet, _: u32) {
        unsupported("queries")
    }
    fn resolve_query_set(
        &self,
        _: &DispatchQuerySet,
        _: u32,
        _: u32,
        _: &DispatchBuffer,
        _: BufferAddress,
    ) {
        unsupported("queries")
    }
    fn mark_acceleration_structures_built<'a>(
        &self,
        _: &mut dyn Iterator<Item = &'a wgpu::Blas>,
        _: &mut dyn Iterator<Item = &'a wgpu::Tlas>,
    ) {
        unsupported("ray tracing")
    }
    fn build_acceleration_structures<'a>(
        &self,
        _: &mut dyn Iterator<Item = &'a wgpu::BlasBuildEntry<'a>>,
        _: &mut dyn Iterator<Item = &'a wgpu::Tlas>,
    ) {
        unsupported("ray tracing")
    }
    fn transition_resources<'a>(
        &mut self,
        _: &mut dyn Iterator<Item = wgpu::wgt::BufferTransition<&'a DispatchBuffer>>,
        _: &mut dyn Iterator<Item = wgpu::wgt::TextureTransition<&'a DispatchTexture>>,
    ) {
    }
}

/// Commands ready to submit.
#[derive(Debug)]
struct Recorded(Mutex<Vec<Command>>);
impl CommandBufferInterface for Recorded {}

/// Records the dispatches of a compute pass.
#[derive(Debug)]
struct Pass {
    /// Commands of the encoder.
    commands: Commands,
    /// Shader to run.
    kernel: Option<&'static Kernel>,
    /// Resources to run it on.
    bound: BoundGroups,
}

impl Drop for Pass {
    fn drop(&mut self) {}
}

impl ComputePassInterface for Pass {
    fn set_pipeline(&mut self, pipeline: &DispatchComputePipeline) {
        self.kernel = pipeline.as_custom::<Pipeline>().map(|pipeline| pipeline.0);
    }
    fn set_bind_group(
        &mut self,
        index: u32,
        group: Option<&DispatchBindGroup>,
        offsets: &[wgpu::DynamicOffset],
    ) {
        if !offsets.is_empty() {
            unsupported("dynamic offsets");
        }
        self.bound[index as usize] = group
            .and_then(|group| group.as_custom::<BindGroup>())
            .map(|group| Arc::clone(&group.0));
    }
    fn set_immediates(&mut self, _: u32, _: &[u8]) {
        unsupported("immediates")
    }
    fn insert_debug_marker(&mut self, _: &str) {}
    fn push_debug_group(&mut self, _: &str) {}
    fn pop_debug_group(&mut self) {}
    fn write_timestamp(&mut self, _: &DispatchQuerySet, _: u32) {
        unsupported("queries")
    }
    fn begin_pipeline_statistics_query(&mut self, _: &DispatchQuerySet, _: u32) {
        unsupported("queries")
    }
    fn end_pipeline_statistics_query(&mut self) {
        unsupported("queries")
    }
    fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        let Some(kernel) = self.kernel else {
            unsupported("a dispatch without a pipeline")
        };
        lock(&self.commands).push(Command::Dispatch(kernel, self.bound.clone(), [x, y, z]));
    }
    fn dispatch_workgroups_indirect(&mut self, _: &DispatchBuffer, _: BufferAddress) {
        unsupported("indirect dispatches")
    }
    fn transition_resources<'a>(
        &mut self,
        _: &mut dyn Iterator<Item = wgpu::wgt::BufferTransition<&'a DispatchBuffer>>,
        _: &mut dyn Iterator<Item = wgpu::wgt::TextureTransition<&'a DispatchTextureView>>,
    ) {
    }
}

/// Carries out commands and uploads.
#[derive(Debug)]
struct CpuQueue;

impl QueueInterface for CpuQueue {
    fn write_buffer(&self, buffer: &DispatchBuffer, offset: BufferAddress, data: &[u8]) {
        CpuBuffer::inner(buffer).write(offset as usize, data);
    }
    fn create_staging_buffer(&self, _: wgpu::BufferSize) -> Option<DispatchQueueWriteBuffer> {
        unsupported("staging buffers")
    }
    fn validate_write_buffer(
        &self,
        buffer: &DispatchBuffer,
        offset: BufferAddress,
        size: wgpu::BufferSize,
    ) -> Option<()> {
        (offset + size.get() <= CpuBuffer::inner(buffer).len as u64).then_some(())
    }
    fn write_staging_buffer(
        &self,
        _: &DispatchBuffer,
        _: BufferAddress,
        _: &DispatchQueueWriteBuffer,
    ) {
        unsupported("staging buffers")
    }
    fn write_texture(
        &self,
        target: wgpu::TexelCopyTextureInfo<'_>,
        data: &[u8],
        layout: wgpu::TexelCopyBufferLayout,
        size: Extent3d,
    ) {
        let (texture, region) = (Texture::of(target.texture), Region::new(&target, size));
        texture.write(&region, data, texture.rows(layout, &region));
    }
    fn submit(&self, buffers: &mut dyn Iterator<Item = DispatchCommandBuffer>) -> u64 {
        for buffer in buffers {
            let Some(recorded) = buffer.as_custom::<Recorded>() else {
                unsupported("commands of another device")
            };
            for command in std::mem::take(&mut *lock(&recorded.0)) {
                command.run();
            }
        }
        0
    }
    fn get_timestamp_period(&self) -> f32 {
        0.0
    }
    fn on_submitted_work_done(&self, callback: BoxSubmittedWorkDoneCallback) {
        callback();
    }
    fn compact_blas(&self, _: &DispatchBlas) -> (Option<u64>, DispatchBlas) {
        unsupported("ray tracing")
    }
    fn present(&self, _: &DispatchSurfaceOutputDetail) {
        unsupported("windows")
    }
}

/// Creates resources.
#[derive(Debug)]
struct CpuDevice;

impl DeviceInterface for CpuDevice {
    fn features(&self) -> wgpu::Features {
        wgpu::Features::FLOAT32_FILTERABLE
    }
    fn limits(&self) -> wgpu::Limits {
        wgpu::Limits {
            max_storage_buffer_binding_size: crate::runners::MAX_BUFFER_BYTES,
            max_buffer_size: crate::runners::MAX_BUFFER_BYTES,
            max_texture_dimension_2d: MAX_TEXTURE_SIDE,
            ..Default::default()
        }
    }
    fn adapter_info(&self) -> wgpu::AdapterInfo {
        wgpu::AdapterInfo::new(wgpu::DeviceType::Cpu, wgpu::Backend::Noop)
    }
    fn create_shader_module(
        &self,
        _: wgpu::ShaderModuleDescriptor<'_>,
        _: wgpu::ShaderRuntimeChecks,
    ) -> DispatchShaderModule {
        DispatchShaderModule::custom(Layout)
    }
    unsafe fn create_shader_module_passthrough(
        &self,
        _: &wgpu::ShaderModuleDescriptorPassthrough<'_>,
    ) -> DispatchShaderModule {
        unsupported("compiled shader modules")
    }
    fn create_bind_group_layout(
        &self,
        _: &wgpu::BindGroupLayoutDescriptor<'_>,
    ) -> DispatchBindGroupLayout {
        DispatchBindGroupLayout::custom(Layout)
    }
    fn create_bind_group(&self, desc: &wgpu::BindGroupDescriptor<'_>) -> DispatchBindGroup {
        let count = desc
            .entries
            .iter()
            .map(|entry| entry.binding as usize + 1)
            .max()
            .unwrap_or(0);
        let mut bound = vec![Bound::Empty; count];
        for entry in desc.entries {
            bound[entry.binding as usize] = match &entry.resource {
                wgpu::BindingResource::Buffer(range) => {
                    let memory = CpuBuffer::of(range.buffer);
                    let start = range.offset as usize;
                    let len = range
                        .size
                        .map_or(memory.len - start, |size| size.get() as usize);
                    Bound::Buffer(Arc::clone(memory), start, len)
                }
                wgpu::BindingResource::TextureView(view) => match view.as_custom::<View>() {
                    Some(view) => Bound::View(Arc::clone(&view.0)),
                    None => unsupported("views of another device"),
                },
                wgpu::BindingResource::Sampler(sampler) => Bound::Sampler(
                    sampler
                        .as_custom::<Sampler>()
                        .is_some_and(|sampler| sampler.blend_mips),
                ),
                _ => unsupported("this kind of binding"),
            };
        }
        DispatchBindGroup::custom(BindGroup(Arc::new(bound)))
    }
    fn create_pipeline_layout(
        &self,
        _: &wgpu::PipelineLayoutDescriptor<'_>,
    ) -> DispatchPipelineLayout {
        DispatchPipelineLayout::custom(Layout)
    }
    fn create_render_pipeline(
        &self,
        _: &wgpu::RenderPipelineDescriptor<'_>,
    ) -> DispatchRenderPipeline {
        unsupported("render pipelines")
    }
    fn create_mesh_pipeline(&self, _: &wgpu::MeshPipelineDescriptor<'_>) -> DispatchRenderPipeline {
        unsupported("render pipelines")
    }
    fn create_compute_pipeline(
        &self,
        desc: &wgpu::ComputePipelineDescriptor<'_>,
    ) -> DispatchComputePipeline {
        let entry = desc.entry_point.unwrap_or_default();
        match find(entry, desc.compilation_options.constants) {
            Some(kernel) => DispatchComputePipeline::custom(Pipeline(kernel)),
            None => unsupported(&format!(
                "the shader variant {entry} {:?}",
                desc.compilation_options.constants
            )),
        }
    }
    unsafe fn create_pipeline_cache(
        &self,
        _: &wgpu::PipelineCacheDescriptor<'_>,
    ) -> DispatchPipelineCache {
        unsupported("pipeline caches")
    }
    fn create_buffer(&self, desc: &wgpu::BufferDescriptor<'_>) -> DispatchBuffer {
        DispatchBuffer::custom(CpuBuffer(Memory::new(desc.size as usize)))
    }
    fn create_texture(&self, desc: &wgpu::TextureDescriptor<'_>) -> DispatchTexture {
        let layers = desc.size.depth_or_array_layers as usize;
        let mut end = 0;
        let mips = (0..desc.mip_level_count)
            .map(|level| {
                let side = |size: u32| (size >> level).max(1) as usize;
                let mip = Mip {
                    width: side(desc.size.width),
                    height: side(desc.size.height),
                    start: end,
                };
                end += mip.width * mip.height * layers * TEXEL;
                mip
            })
            .collect();
        // colour_texels.h also loads the texels right of the last column and below the last row, whose share is zero.
        let beyond = (desc.size.width as usize + 2) * TEXEL;
        let memory = Memory::new(end + beyond);
        DispatchTexture::custom(CpuTexture(Arc::new(Texture {
            format: desc.format,
            mips,
            layers,
            memory,
            alpha: Mutex::new(None),
        })))
    }
    fn create_external_texture(
        &self,
        _: &wgpu::ExternalTextureDescriptor<'_>,
        _: &[&wgpu::TextureView],
    ) -> DispatchExternalTexture {
        unsupported("external textures")
    }
    fn create_blas(
        &self,
        _: &wgpu::CreateBlasDescriptor<'_>,
        _: wgpu::BlasGeometrySizeDescriptors,
    ) -> (Option<u64>, DispatchBlas) {
        unsupported("ray tracing")
    }
    fn create_tlas(&self, _: &wgpu::CreateTlasDescriptor<'_>) -> DispatchTlas {
        unsupported("ray tracing")
    }
    fn create_sampler(&self, desc: &wgpu::SamplerDescriptor<'_>) -> DispatchSampler {
        DispatchSampler::custom(Sampler {
            blend_mips: desc.mipmap_filter == wgpu::MipmapFilterMode::Linear,
        })
    }
    fn create_query_set(&self, _: &wgpu::QuerySetDescriptor<'_>) -> DispatchQuerySet {
        unsupported("queries")
    }
    fn create_command_encoder(
        &self,
        _: &wgpu::CommandEncoderDescriptor<'_>,
    ) -> DispatchCommandEncoder {
        DispatchCommandEncoder::custom(Encoder::default())
    }
    fn create_render_bundle_encoder(
        &self,
        _: &wgpu::RenderBundleEncoderDescriptor<'_>,
    ) -> DispatchRenderBundleEncoder {
        unsupported("render bundles")
    }
    fn set_device_lost_callback(&self, _: BoxDeviceLostCallback) {}
    fn on_uncaptured_error(&self, _: Arc<dyn wgpu::UncapturedErrorHandler>) {}
    fn push_error_scope(&self, _: wgpu::ErrorFilter) -> u32 {
        0
    }
    fn pop_error_scope(&self, _: u32) -> Pin<Box<dyn PopErrorScopeFuture>> {
        Box::pin(std::future::ready(None))
    }
    unsafe fn start_graphics_debugger_capture(&self) {}
    unsafe fn stop_graphics_debugger_capture(&self) {}
    fn poll(&self, _: wgpu::wgt::PollType<u64>) -> Result<wgpu::PollStatus, wgpu::PollError> {
        Ok(wgpu::PollStatus::QueueEmpty)
    }
    fn get_internal_counters(&self) -> wgpu::InternalCounters {
        wgpu::InternalCounters::default()
    }
    fn generate_allocator_report(&self) -> Option<wgpu::AllocatorReport> {
        None
    }
    fn destroy(&self) {}
}

#[cfg(test)]
/// Tests for the CPU device.
mod tests {
    use super::half_to_float;

    #[test]
    /// Verifies the half float conversion on ordinary, tiny and special values.
    fn half_floats_convert_exactly() {
        for (half, value) in [
            (0x3c00, 1.0),
            (0xc000, -2.0),
            (0x3555, 0.333_251_95),
            (0x0001, 5.960_464_5e-8),
            (0x7bff, 65504.0),
        ] {
            assert_eq!(half_to_float(half).to_bits(), f32::to_bits(value));
        }
        assert_eq!(half_to_float(0xfc00), f32::NEG_INFINITY);
        assert!(half_to_float(0x7e00).is_nan());
        assert_eq!(half_to_float(0x8000).to_bits(), (-0.0_f32).to_bits());
    }
}

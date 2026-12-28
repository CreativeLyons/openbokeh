//! Keeps the large GPU buffers and textures of a render for the next one. A render of a 1080p frame needs about 800 MB of
//! them, one of a 4K frame about 3 GB, and getting that much fresh memory from the system took longer than any other step
//! around the gather.
use super::WgpuRunner;
use crate::error::Result;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

/// Smaller resources are quick to create and are not kept.
pub(super) const MIN_BYTES: u64 = 1 << 18;
/// Bytes that may always be kept between renders, for each picture that is rendered at the same time: enough for 1080p.
const LEAST_KEPT: u64 = 1 << 30;
/// Most bytes kept for each picture on a machine with enough memory: a 4K frame needs about 3 GB.
const MOST_KEPT: u64 = 4 << 30;
/// Part of the memory of the machine that is kept for each picture, so that two pictures hold at most a quarter of it.
const PART_OF_MEMORY: u64 = 8;
/// Most pictures rendered at the same time that memory is kept for.
const MAX_PICTURES: u64 = 2;
/// How long the memory is kept after its last use.
const IDLE: Duration = Duration::from_secs(5);
/// Usage of every pooled buffer that only the GPU touches. One usage for all lets the steps of a render share them.
const GPU_BUFFER: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_SRC)
    .union(wgpu::BufferUsages::COPY_DST);
/// Usage of the buffers that uploads are written to.
const UPLOAD: wgpu::BufferUsages =
    wgpu::BufferUsages::MAP_WRITE.union(wgpu::BufferUsages::COPY_SRC);
/// Usage of the buffers that results are read from.
const READBACK: wgpu::BufferUsages =
    wgpu::BufferUsages::MAP_READ.union(wgpu::BufferUsages::COPY_DST);

/// A kept buffer or texture.
#[derive(Debug, Clone)]
enum Resource {
    /// A buffer, unmapped.
    Buffer(wgpu::Buffer),
    /// An RGBA32F texture.
    Texture(wgpu::Texture),
}

/// A resource that no render uses now.
#[derive(Debug)]
struct Kept {
    /// The resource.
    resource: Resource,
    /// Its size.
    bytes: u64,
    /// The frame that used it last.
    frame: u64,
}

/// Returns the bytes of memory in this Mac, or `None` on other systems and when macOS does not tell.
#[cfg(target_os = "macos")]
fn memory_of_mac() -> Option<u64> {
    use std::ffi::{c_char, c_int, c_void};
    unsafe extern "C" {
        /// Reads the system value called `name`.
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_bytes: *mut usize,
            new: *mut c_void,
            new_bytes: usize,
        ) -> c_int;
    }
    let mut memory = 0_u64;
    let mut bytes = size_of::<u64>();
    // SAFETY: `memory` has room for the `bytes` bytes that macOS may write, and nothing is set.
    let failed = unsafe {
        sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut memory).cast(),
            &raw mut bytes,
            std::ptr::null_mut(),
            0,
        )
    };
    (failed == 0 && bytes == size_of::<u64>()).then_some(memory)
}

/// Returns the bytes of memory in this Mac, or `None` on other systems and when macOS does not tell.
#[cfg(not(target_os = "macos"))]
fn memory_of_mac() -> Option<u64> {
    None
}

/// Returns how many bytes to keep at most for each picture on a machine with `memory` bytes that its GPU shares, or `None`
/// where that is not known.
fn share_of(memory: Option<u64>) -> u64 {
    memory.map_or(LEAST_KEPT, |memory| {
        (memory / PART_OF_MEMORY).clamp(LEAST_KEPT, MOST_KEPT)
    })
}

/// Returns how many bytes to keep at most for each picture on a GPU of `kind`. The memory of a graphics card is not known:
/// wgpu does not tell.
pub(super) fn bytes_to_keep(kind: wgpu::DeviceType) -> u64 {
    share_of(
        (kind == wgpu::DeviceType::IntegratedGpu)
            .then(memory_of_mac)
            .flatten(),
    )
}

/// Contents of the pool.
#[derive(Debug, Default)]
struct Contents {
    /// Most bytes kept for each picture that is rendered at the same time.
    most: u64,
    /// Resources free to take.
    kept: Vec<Kept>,
    /// Number of the current frame.
    frame: u64,
    /// Renders that run now.
    running: u64,
    /// Most renders of the current frame that ran at the same time.
    pictures: u64,
    /// Whether the current frame took something that the last one left, so that it needs the same sizes.
    same_sizes: bool,
    /// Large resources taken from here and made new, for the tests.
    #[cfg(test)]
    taken_and_new: (u64, u64),
    /// When a resource was kept last.
    last_use: Option<Instant>,
    /// Whether a thread waits to free the memory.
    waiting: bool,
}

impl Contents {
    /// Size of everything kept.
    fn bytes(&self) -> u64 {
        self.kept.iter().map(|kept| kept.bytes).sum()
    }

    /// Frees what the current frame has not used.
    fn free_last_frame(&mut self) {
        let frame = self.frame;
        self.kept.retain(|kept| kept.frame == frame);
    }
}

/// Resources kept between renders. Clones share them.
#[derive(Debug, Clone)]
pub(super) struct Pool(Arc<Mutex<Contents>>);

/// Locks `contents`. A poisoned lock still holds valid contents: entries are added and removed whole.
fn lock(contents: &Mutex<Contents>) -> MutexGuard<'_, Contents> {
    contents.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Frees the memory once it was not used for [`IDLE`].
fn free_when_idle(pool: &Weak<Mutex<Contents>>) {
    let mut wait = IDLE;
    loop {
        std::thread::sleep(wait);
        let Some(pool) = pool.upgrade() else { return };
        let mut contents = lock(&pool);
        let unused = contents.last_use.map_or(IDLE, |last| last.elapsed());
        if unused >= IDLE {
            contents.waiting = false;
            let kept = std::mem::take(&mut contents.kept);
            drop(contents);
            drop(kept);
            return;
        }
        wait = IDLE.saturating_sub(unused);
    }
}

impl Pool {
    /// Creates an empty pool that keeps up to `most` bytes for each picture.
    pub(super) fn new(most: u64) -> Self {
        Self(Arc::new(Mutex::new(Contents {
            most,
            ..Contents::default()
        })))
    }

    /// Removes and returns the first kept resource that `matches`.
    fn take(&self, matches: impl Fn(&Resource) -> bool) -> Option<Resource> {
        let mut contents = lock(&self.0);
        if let Some(index) = contents
            .kept
            .iter()
            .position(|kept| matches(&kept.resource))
        {
            let kept = contents.kept.swap_remove(index);
            contents.same_sizes |= kept.frame != contents.frame;
            #[cfg(test)]
            {
                contents.taken_and_new.0 += 1;
            }
            return Some(kept.resource);
        }
        #[cfg(test)]
        {
            contents.taken_and_new.1 += 1;
        }
        // Something of another size is needed than in the last frame, so what is left of that frame is in the way. In a
        // frame like the last one, two pictures only happened to need the same thing at once, and will need the rest.
        if !contents.same_sizes {
            contents.free_last_frame();
        }
        None
    }

    /// Keeps `resource` of `bytes` for the next user, unless that would keep too much.
    fn keep(&self, resource: Resource, bytes: u64) {
        let mut contents = lock(&self.0);
        if bytes < MIN_BYTES {
            return;
        }
        let most = contents.most * contents.pictures.clamp(1, MAX_PICTURES);
        if contents.bytes() + bytes > most {
            contents.free_last_frame();
            if contents.bytes() + bytes > most {
                return;
            }
        }
        if !contents.waiting {
            let pool = Arc::downgrade(&self.0);
            let waiting = std::thread::Builder::new()
                .name("openBokeh memory".into())
                .spawn(move || free_when_idle(&pool));
            // Without the thread nothing would free the memory.
            if waiting.is_err() {
                return;
            }
            contents.waiting = true;
        }
        contents.last_use = Some(Instant::now());
        let frame = contents.frame;
        contents.kept.push(Kept {
            resource,
            bytes,
            frame,
        });
    }

    /// Starts a render. The first of those that run at the same time starts a frame and frees what the last one did not
    /// use. The others belong to the same frame: they must not free what the last frame left for all of them.
    fn begin(&self) -> Rendering {
        let mut contents = lock(&self.0);
        if contents.running == 0 {
            contents.free_last_frame();
            contents.frame += 1;
            contents.pictures = 0;
            contents.same_sizes = false;
        }
        contents.running += 1;
        contents.pictures = contents.pictures.max(contents.running);
        drop(contents);
        Rendering(self.clone())
    }
}

/// A render that runs, until this is dropped.
#[derive(Debug)]
pub(crate) struct Rendering(Pool);

impl Drop for Rendering {
    fn drop(&mut self) {
        lock(&self.0.0).running -= 1;
    }
}

impl WgpuRunner {
    /// Whether resources are kept: the memory of the CPU device costs nothing to get, and the web has no thread that
    /// would free it.
    pub(super) fn uses_pool(&self) -> bool {
        !cfg!(target_arch = "wasm32") && !self.is_cpu()
    }

    /// Starts a render, which lasts until the result is dropped. Unless another one runs, this starts a frame: kept
    /// memory that the last frame did not use is freed.
    pub(crate) fn begin_render(&self) -> Option<Rendering> {
        self.uses_pool().then(|| self.pool.begin())
    }

    /// Frees all kept memory.
    pub(crate) fn free_kept_memory(&self) {
        let kept = std::mem::take(&mut lock(&self.pool.0).kept);
        drop(kept);
    }

    /// Returns a buffer of `size` bytes and `usage`, a kept one if there is one: its contents are undefined.
    fn pooled_buffer(
        &self,
        label: &'static str,
        size: u64,
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        let kept = (self.uses_pool() && size >= MIN_BYTES)
            .then(|| {
                self.pool.take(|resource| {
                    matches!(resource, Resource::Buffer(buffer)
                        if buffer.size() == size && buffer.usage() == usage)
                })
            })
            .flatten();
        if let Some(Resource::Buffer(buffer)) = kept {
            return buffer;
        }
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    }

    /// Returns a storage buffer of `size` bytes that can also be copied from and to. Its contents are undefined: a
    /// pass that leaves parts of it unwritten needs [`Self::clear_reused`] first.
    pub(super) fn gpu_buffer(&self, label: &'static str, size: u64) -> wgpu::Buffer {
        self.pooled_buffer(label, size, GPU_BUFFER)
    }

    /// Returns a buffer of `size` bytes to copy results to and map for reading.
    pub(super) fn readback_buffer(&self, label: &'static str, size: u64) -> wgpu::Buffer {
        self.pooled_buffer(label, size, READBACK)
    }

    /// Returns an unmapped buffer of `size` bytes to map for writing and copy from.
    pub(super) fn upload_buffer(&self, size: u64) -> wgpu::Buffer {
        self.pooled_buffer("Upload", size, UPLOAD)
    }

    /// Returns an RGBA32F texture with `mip_count` levels that can be sampled and copied. Its contents are undefined.
    pub(super) fn pooled_texture(
        &self,
        label: &'static str,
        size: wgpu::Extent3d,
        mip_count: u32,
    ) -> wgpu::Texture {
        let kept = self
            .uses_pool()
            .then(|| {
                self.pool.take(|resource| {
                    matches!(resource, Resource::Texture(texture)
                        if texture.size() == size && texture.mip_level_count() == mip_count)
                })
            })
            .flatten();
        if let Some(Resource::Texture(texture)) = kept {
            return texture;
        }
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size,
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    /// Records zeroes for the whole of `buffer`, as in a new one. The CPU device always gives new ones.
    pub(super) fn clear_reused(&self, encoder: &mut wgpu::CommandEncoder, buffer: &wgpu::Buffer) {
        if self.uses_pool() {
            encoder.clear_buffer(buffer, 0, None);
        }
    }

    /// Keeps `buffers` from this module for later use. The caller must have submitted all work that uses them and must
    /// not use them again; those that were mapped must be unmapped.
    pub(super) fn keep_buffers(&self, buffers: impl IntoIterator<Item = wgpu::Buffer>) {
        if self.uses_pool() {
            for buffer in buffers {
                let bytes = buffer.size();
                self.pool.keep(Resource::Buffer(buffer), bytes);
            }
        }
    }

    /// Like [`Self::keep_buffers`], for textures of [`Self::pooled_texture`].
    pub(super) fn keep_textures(&self, textures: impl IntoIterator<Item = wgpu::Texture>) {
        /// Bytes of one RGBA32F texel.
        const TEXEL_BYTES: u64 = 16;
        if self.uses_pool() {
            for texture in textures {
                let size = texture.size();
                let base = u64::from(size.width) * u64::from(size.height) * TEXEL_BYTES;
                // All smaller mips together take a third of the largest.
                let bytes = if texture.mip_level_count() > 1 {
                    base + base / 3
                } else {
                    base
                };
                self.pool.keep(Resource::Texture(texture), bytes);
            }
        }
    }

    /// Maps `buffer`, from [`Self::upload_buffer`], for writing.
    ///
    /// # Errors
    /// Returns an error when the device cannot be polled or the buffer cannot be mapped.
    pub(super) fn map_for_upload(&self, buffer: &wgpu::Buffer) -> Result<wgpu::BufferViewMut> {
        let (sender, receiver) = std::sync::mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Write, move |result| {
                sender.send(result).ok();
            });
        // The first poll maps a buffer that the GPU is done with.
        self.device.poll(wgpu::PollType::Poll)?;
        let mapped = if let Ok(mapped) = receiver.try_recv() {
            mapped
        } else {
            self.wait_for_gpu()?;
            // Another render may have polled the device and be about to report this buffer, so this waits for it.
            receiver
                .recv()
                .map_err(|_| futures_channel::oneshot::Canceled)?
        };
        mapped?;
        Ok(buffer.slice(..).get_mapped_range_mut()?)
    }
}

#[cfg(test)]
/// Hardware checks of the memory that renders leave for each other.
mod tests {
    use super::*;
    use crate::OpenDefocusRenderer;
    use crate::datamodel::{Settings, UVector2, defocus::DefocusMode, render::Quality};
    use ndarray::{Array2, Array3};

    /// Returns a runner on the GPU, or `None` when the tests run on the CPU, which keeps no memory.
    async fn gpu() -> Option<WgpuRunner> {
        let runner = WgpuRunner::new().await.unwrap();
        runner.uses_pool().then_some(runner)
    }

    #[tokio::test]
    #[ignore = "requires a hardware GPU"]
    /// Hardware check that a second render that starts beside the first frees nothing that the last frame left, and that
    /// the next frame alone frees what was not used.
    async fn a_second_picture_keeps_what_the_last_frame_left() {
        let Some(runner) = gpu().await else { return };
        let count = || lock(&runner.pool.0).kept.len();
        let frame = runner.begin_render();
        let buffers = [1, 2, 3].map(|size| runner.gpu_buffer("Test", size * MIN_BYTES));
        runner.keep_buffers(buffers);
        drop(frame);
        let pictures = [runner.begin_render(), runner.begin_render()];
        assert_eq!(count(), 3);
        let used = runner.gpu_buffer("Test", MIN_BYTES);
        // Both pictures need this size at once, which says nothing about the other sizes.
        let extra = runner.gpu_buffer("Test", MIN_BYTES);
        assert_eq!(count(), 2);
        runner.keep_buffers([used, extra]);
        drop(pictures);
        let _next = runner.begin_render();
        assert_eq!(count(), 2);
        let _other_size = runner.gpu_buffer("Test", 5 * MIN_BYTES);
        assert_eq!(count(), 0);
    }

    #[test]
    /// Checks that small Macs and other systems keep as much as a 1080p frame needs, and large Macs a 4K frame.
    fn kept_memory_follows_the_mac() {
        const GIB: u64 = 1 << 30;
        for (memory, kept) in [(4, 1), (8, 1), (16, 2), (24, 3), (36, 4), (512, 4)] {
            assert_eq!(share_of(Some(memory * GIB)), kept * GIB, "{memory} GiB");
        }
        assert_eq!(share_of(None), GIB);
        assert_eq!(bytes_to_keep(wgpu::DeviceType::DiscreteGpu), GIB);
        assert_eq!(memory_of_mac().is_some(), cfg!(target_os = "macos"));
    }

    #[tokio::test]
    #[ignore = "requires a hardware GPU"]
    /// Hardware check that a 4K frame takes all its large buffers and textures from the frame before it.
    async fn a_4k_frame_reuses_all_its_memory() {
        let (width, height) = (3840, 2160);
        let mut settings = Settings::default();
        settings.render.resolution = UVector2 {
            x: width,
            y: height,
        };
        settings.render.quality = Quality::Accurate as i32;
        settings.defocus.set_defocus_mode(DefocusMode::Depth);
        settings.defocus.use_direct_math = true;
        settings.defocus.circle_of_confusion.max_size = 12.0;
        let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
        let pool = &renderer.runner.pool;
        // Asks the machine, not the pool: a limit that is too low must fail here.
        if !renderer.runner.uses_pool()
            || memory_of_mac().is_none_or(|memory| memory < PART_OF_MEMORY * MOST_KEPT)
        {
            println!("skipped: no GPU, or too little memory to keep a 4K frame");
            return;
        }
        assert_eq!(lock(&pool.0).most, MOST_KEPT);
        let (rows, columns) = (height as usize, width as usize);
        let source = Array3::from_shape_fn((rows, columns, 4), |(y, x, c)| {
            ((x * 3 + y * 5 + c * 13) % 97) as f32 / 96.0
        });
        let depth = Array2::from_shape_fn((rows, columns), |(y, _)| 12.0 * y as f32 / rows as f32);
        let mut counts = Vec::new();
        for _ in 0..3 {
            let mut image = source.clone();
            lock(&pool.0).taken_and_new = (0, 0);
            renderer
                .render(
                    settings.clone(),
                    image.view_mut(),
                    Some(depth.clone()),
                    None,
                )
                .await
                .unwrap();
            counts.push(lock(&pool.0).taken_and_new);
        }
        let kept = lock(&pool.0).bytes();
        println!("(taken, new) in each frame: {counts:?}, {kept} bytes kept");
        assert!(counts[0].1 > 10, "{counts:?}");
        assert!(counts[1..].iter().all(|(_, new)| *new == 0), "{counts:?}");
        assert!(kept > 2 * LEAST_KEPT && kept <= MOST_KEPT, "{kept} kept");
    }

    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "requires a hardware GPU"]
    /// Hardware check that two pictures rendered at once, as for deep with glass, reuse the memory of the last two.
    async fn two_pictures_at_once_reuse_memory() {
        let (width, height) = (640, 400);
        let mut settings = Settings::default();
        settings.render.resolution = UVector2 {
            x: width,
            y: height,
        };
        settings.render.quality = Quality::Accurate as i32;
        settings.defocus.set_defocus_mode(DefocusMode::Twod);
        settings.defocus.circle_of_confusion.size = 6.0;
        let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
        if !renderer.runner.uses_pool() {
            return;
        }
        let source = Array3::from_shape_fn((height as usize, width as usize, 4), |(y, x, c)| {
            ((x * 3 + y * 5 + c * 13) % 97) as f32 / 96.0
        });
        let picture = async || {
            let mut image = source.clone();
            renderer
                .render(settings.clone(), image.view_mut(), None, None)
                .await
                .unwrap();
            image
        };
        let runtime = tokio::runtime::Handle::current();
        let both = || {
            std::thread::scope(|scope| {
                let start = || runtime.block_on(picture());
                [scope.spawn(start), scope.spawn(start)].map(|thread| thread.join().unwrap())
            })
        };
        let expected = tokio::task::block_in_place(both);
        lock(&renderer.runner.pool.0).taken_and_new = (0, 0);
        for _ in 0..8 {
            let actual = tokio::task::block_in_place(both);
            assert!(actual == expected);
        }
        let (taken, new) = lock(&renderer.runner.pool.0).taken_and_new;
        assert!(taken > 4 * new, "{taken} taken, {new} new");
    }

    #[tokio::test]
    #[ignore = "requires a hardware GPU"]
    /// Hardware check that upload memory gets mapped while another thread polls the device: that thread may take the
    /// news of the mapping and pass it on only after this one has found the GPU idle.
    async fn uploads_wait_for_news_that_another_thread_took() {
        let Some(runner) = gpu().await else { return };
        let done = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| {
                    while !done.load(std::sync::atomic::Ordering::Relaxed) {
                        runner.device.poll(wgpu::PollType::Poll).ok();
                    }
                });
            }
            let failed = (0..20_000)
                .filter(|_| {
                    let buffer = runner.upload_buffer(MIN_BYTES);
                    let failed = runner.map_for_upload(&buffer).is_err();
                    buffer.unmap();
                    runner.keep_buffers([buffer]);
                    failed
                })
                .count();
            done.store(true, std::sync::atomic::Ordering::Relaxed);
            assert_eq!(failed, 0);
        });
    }
}

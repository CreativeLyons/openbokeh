//! The compiled shaders and the threads that run them.
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard, PoisonError};

use crate::abort::get_aborted;
use crate::parallel::thread_count;

/// Mip levels a view can have; `Image` in `shim.h`.
pub(super) const MAX_MIPS: usize = 16;
/// Bind groups of a dispatch.
pub(super) const GROUPS: usize = 2;
/// Slots for each bind group; matches `build.rs`.
pub(super) const GROUP_SLOTS: usize = 20;
/// Workgroups that a thread takes at a time.
const JOB_GROUPS: u32 = 8;

/// One texture view as the shaders see it. Mirrors `Image` in `shim.h`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(super) struct Image {
    /// First texel of each mip.
    pub texels: [*const [f32; 4]; MAX_MIPS],
    /// Width of each mip.
    pub widths: [i32; MAX_MIPS],
    /// Height of each mip.
    pub heights: [i32; MAX_MIPS],
    /// Number of mips.
    pub mips: i32,
    /// Number of array layers.
    pub layers: i32,
    /// Alpha of each mip on its own, with the edge of each layer repeated around it, or null.
    pub alpha: [*const f32; MAX_MIPS],
}

/// What a kernel gets for each binding number. Mirrors `Binding` in `shim.h`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(super) struct Binding {
    /// First byte of a buffer.
    pub data: *mut c_void,
    /// Bytes of a buffer.
    pub size: usize,
    /// A texture view.
    pub image: *const Image,
    /// Whether a sampler blends between mips.
    pub blend_mips: bool,
}

/// Runs workgroups `from` to `to` of row `y`, `z`.
type Run = unsafe extern "C" fn(*const Binding, u32, u32, u32, u32);

/// One compiled entry point.
#[derive(Debug)]
pub(super) struct Kernel {
    /// Entry point name.
    entry: &'static str,
    /// Variant, as `variant_key` returns it.
    key: u8,
    /// The compiled functions. Each one starts when the one before it is done with all workgroups.
    steps: &'static [Run],
    /// The other way round to the same picture, for the lenses that it knows; see `spans.h`.
    spans: Option<Spans>,
}

/// The gather of discs with lens effects in which the sources write their shapes.
#[derive(Debug)]
struct Spans {
    /// The compiled function. It takes a whole row of workgroups at a time.
    run: Run,
    /// Returns whether it knows the lens of the bindings. With `true`, only where it is worth it as well.
    knows: unsafe extern "C" fn(*const Binding, bool) -> bool,
    /// Prepares what the threads share, before the first of them starts.
    open: unsafe extern "C" fn(*const Binding),
    /// Frees it when they are done.
    close: unsafe extern "C" fn(*const Binding),
}

/// What the threads of a dispatch with [`Spans`] share, for as long as it runs.
struct Shared<'a> {
    /// The functions that made it.
    spans: &'a Spans,
    /// The bindings that it belongs to.
    bindings: *const Binding,
}

impl<'a> Shared<'a> {
    /// Prepares it.
    ///
    /// # Safety
    /// `bindings` must hold live memory of the kinds and sizes that the shader declares, until this is dropped.
    unsafe fn new(spans: &'a Spans, bindings: *const Binding) -> Self {
        // SAFETY: the caller promises the bindings.
        unsafe { (spans.open)(bindings) };
        Self { spans, bindings }
    }
}

impl Drop for Shared<'_> {
    fn drop(&mut self) {
        // SAFETY: `new` was promised the bindings until now, and no thread works on them any more.
        unsafe { (self.spans.close)(self.bindings) };
    }
}

#[cfg(test)]
thread_local! {
    /// What [`wanted_spans`] answers to the renders of a test's own thread.
    pub(crate) static SPANS_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Which discs with lens effects are gathered with [`Spans`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum Wanted {
    /// None.
    Never,
    /// Those for which that is clearly faster.
    Worth,
    /// All of which it knows the lens.
    Known,
}

/// What `OPENBOKEH_ROW_SPANS` asks for: 0 for never, 1 for all lenses that [`Spans`] knows. It is there to compare the two.
fn wanted_spans() -> Wanted {
    #[cfg(test)]
    if let Some(wanted) = SPANS_IN_TEST.get() {
        return if wanted { Wanted::Known } else { Wanted::Never };
    }
    match std::env::var_os("OPENBOKEH_ROW_SPANS") {
        Some(value) if value == "0" => Wanted::Never,
        Some(value) if value == "1" => Wanted::Known,
        _ => Wanted::Worth,
    }
}

include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

/// Returns the variant that pipeline constants select, in the bit order of `VARIANT_CONSTANTS` in `build.rs`. The lens
/// flags do not count: the compiled variants read them from the lens uniform.
fn variant_key(constants: &[(&str, f64)]) -> u8 {
    let on = |name| {
        constants
            .iter()
            .any(|(constant, value)| *constant == name && *value != 0.0)
    };
    u8::from(on("PLAIN_CIRCLE"))
        | u8::from(on("FUSED_CAPPED_CIRCLE")) << 1
        | u8::from(on("ECLIPSED")) << 2
        | u8::from(on("STREAMED")) << 3
}

/// Finds the compiled variant of an entry point.
pub(super) fn find(entry: &str, constants: &[(&str, f64)]) -> Option<&'static Kernel> {
    let key = variant_key(constants);
    KERNELS
        .iter()
        .find(|kernel| kernel.entry == entry && kernel.key == key)
}

/// One run of a shader over its workgroups.
struct Dispatch {
    /// Shader to run.
    run: Run,
    /// Bindings of the caller, who waits until `working` is 0 and every job is taken.
    bindings: *const Binding,
    /// Workgroups in each direction.
    groups: [u32; 3],
    /// Workgroups that a thread takes at a time.
    job_groups: u32,
    /// Jobs per row of workgroups.
    per_row: usize,
    /// Number of jobs.
    jobs: usize,
    /// Next job to take.
    next: AtomicUsize,
    /// Threads working on this dispatch. Changes only while the pool is locked.
    working: AtomicUsize,
    /// Set when a thread stopped because the render was cancelled.
    is_cut_short: AtomicBool,
}
// SAFETY: the caller keeps the bindings alive while a thread works on them, and workgroups write to separate places,
// as on a GPU.
unsafe impl Send for Dispatch {}
// SAFETY: as above.
unsafe impl Sync for Dispatch {}

impl Dispatch {
    /// Takes jobs until none are left, or until the render is cancelled.
    fn work(&self) {
        let [columns, rows, _] = self.groups;
        while !get_aborted() {
            let job = self.next.fetch_add(1, Ordering::Relaxed);
            if job >= self.jobs {
                return;
            }
            let (row, column) = (job / self.per_row, (job % self.per_row) as u32 * self.job_groups);
            let (y, z) = (row as u32 % rows, row as u32 / rows);
            let to = (column + self.job_groups).min(columns);
            // SAFETY: the caller of `Kernel::dispatch` promises the bindings; the workgroups are inside the dispatch.
            unsafe { (self.run)(self.bindings, column, to, y, z) };
        }
        self.is_cut_short.store(true, Ordering::Relaxed);
        self.next.store(self.jobs, Ordering::Relaxed);
    }

    /// Returns whether every job is taken.
    fn is_taken(&self) -> bool {
        self.next.load(Ordering::Relaxed) >= self.jobs
    }
}

/// What the worker threads share.
#[derive(Default)]
struct Queue {
    /// Dispatches with jobs left, oldest first.
    dispatches: Vec<Arc<Dispatch>>,
    /// Threads started so far.
    threads: usize,
    /// Threads working now, never more than `thread_count`.
    busy: usize,
}

/// The worker threads of the process. The renderer runs some passes side by side, so one team serves them all;
/// threads for each pass would go over the limit together.
struct Pool {
    /// The shared state.
    queue: Mutex<Queue>,
    /// Wakes threads for new work.
    work: Condvar,
    /// Wakes callers when a dispatch is done.
    done: Condvar,
}

/// The team of the process.
static POOL: LazyLock<Pool> = LazyLock::new(|| Pool {
    queue: Mutex::default(),
    work: Condvar::new(),
    done: Condvar::new(),
});

impl Pool {
    /// Locks the state; nothing here can leave it half changed.
    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Runs a dispatch on the team and returns once it is done.
    fn run(&'static self, dispatch: &Arc<Dispatch>) {
        let mut queue = self.lock();
        while queue.threads < thread_count() {
            queue.threads += 1;
            // Without a new thread the others do the work, and with none at all the caller does.
            if std::thread::Builder::new()
                .name("openBokeh".to_string())
                .spawn(move || self.serve())
                .is_err()
            {
                queue.threads -= 1;
                break;
            }
        }
        if queue.threads == 0 {
            drop(queue);
            dispatch.work();
            return;
        }
        queue.dispatches.push(Arc::clone(dispatch));
        self.work.notify_all();
        while !(dispatch.is_taken() && dispatch.working.load(Ordering::Relaxed) == 0) {
            queue = self
                .done
                .wait(queue)
                .unwrap_or_else(PoisonError::into_inner);
        }
        queue
            .dispatches
            .retain(|other| !Arc::ptr_eq(other, dispatch));
    }

    /// Serves dispatches for as long as the process lives.
    fn serve(&self) {
        let mut queue = self.lock();
        loop {
            queue.dispatches.retain(|dispatch| !dispatch.is_taken());
            let next = (queue.busy < thread_count())
                .then(|| queue.dispatches.first().map(Arc::clone))
                .flatten();
            let Some(dispatch) = next else {
                queue = self
                    .work
                    .wait(queue)
                    .unwrap_or_else(PoisonError::into_inner);
                continue;
            };
            queue.busy += 1;
            dispatch.working.fetch_add(1, Ordering::Relaxed);
            drop(queue);
            dispatch.work();
            queue = self.lock();
            queue.busy -= 1;
            if dispatch.working.fetch_sub(1, Ordering::Relaxed) == 1 {
                self.done.notify_all();
            }
        }
    }
}

impl Kernel {
    /// Runs `groups` workgroups on the worker threads and returns once they are done. When the render is cancelled the
    /// threads stop at their next job, and the result is incomplete.
    ///
    /// # Safety
    /// `bindings` must hold live memory of the kinds and sizes that the shader declares at those numbers.
    pub(super) unsafe fn dispatch(&self, bindings: &[Binding], groups: [u32; 3]) {
        let [columns, rows, slices] = groups;
        // SAFETY: the caller promises the bindings.
        let spans = self
            .spans
            .as_ref()
            .filter(|spans| {
                let wanted = wanted_spans();
                wanted != Wanted::Never && unsafe { (spans.knows)(bindings.as_ptr(), wanted == Wanted::Worth) }
            });
        // SAFETY: the caller promises the bindings, and all threads are done when this function returns.
        let _shared = spans.map(|spans| unsafe { Shared::new(spans, bindings.as_ptr()) });
        let spans = spans.map(|spans| [spans.run]);
        let (steps, job_groups) = spans
            .as_ref()
            .map_or((self.steps, JOB_GROUPS), |run| (&run[..], columns.max(1)));
        let per_row = columns.div_ceil(job_groups) as usize;
        for &run in steps {
            let dispatch = Arc::new(Dispatch {
                run,
                bindings: bindings.as_ptr(),
                groups,
                job_groups,
                per_row,
                jobs: per_row * rows as usize * slices as usize,
                next: AtomicUsize::new(0),
                working: AtomicUsize::new(0),
                is_cut_short: AtomicBool::new(false),
            });
            // Waking the team takes longer than one job.
            if dispatch.jobs < 2 {
                dispatch.work();
            } else {
                POOL.run(&dispatch);
            }
            // The next step reads what this one wrote.
            if dispatch.is_cut_short.load(Ordering::Relaxed) {
                return;
            }
        }
    }
}

#[cfg(test)]
/// Tests for the kernel table.
mod tests {
    use super::*;

    #[test]
    /// Verifies that every variant the pipelines can ask for was compiled.
    fn every_gather_variant_is_compiled() {
        for entry in [
            "adaptive_convolution_high",
            "adaptive_far_occlusion",
            "adaptive_convolution_sampled",
        ] {
            for (plain, fused) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)] {
                for eclipsed in [0.0, 1.0] {
                    let constants = [
                        ("PLAIN_CIRCLE", plain),
                        ("FUSED_CAPPED_CIRCLE", fused),
                        ("ECLIPSED", eclipsed),
                        ("LENS_FLAGS", 2.0),
                    ];
                    assert!(find(entry, &constants).is_some(), "{entry} {constants:?}");
                }
            }
        }
        for eclipsed in [0.0, 1.0] {
            let constants = [("STREAMED", 1.0), ("ECLIPSED", eclipsed)];
            assert!(find("adaptive_convolution_stream_high", &constants).is_some());
        }
    }
}

//! Receipts for GPU jobs. The system may drop a job, and wgpu then reports it as finished. New memory would show the
//! gap, but reused memory still holds what the last render left there, and the previous picture would pass for the new
//! one. So every job ends by copying a number that is used only once into new memory, and nothing that depends on the
//! job is used before that number has come back.
use super::WgpuRunner;
use crate::error::{Error, Result};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

/// Bytes of a number.
const NUMBER_BYTES: u64 = std::mem::size_of::<u64>() as u64;
/// Spreads the numbers over all bits, so that none looks like a value that memory may hold by chance. Odd, which keeps
/// them different.
const SPREAD: u64 = 0x9E37_79B9_7F4A_7C15;

/// Returns a number that this process has not used yet, never 0.
fn unique_number() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed).wrapping_mul(SPREAD)
}

/// The receipt of one submitted job.
#[derive(Debug)]
struct Receipt {
    /// Name of the job for the error.
    job: &'static str,
    /// Number that the job copies.
    number: u64,
    /// New memory that the job copies it to.
    copy: wgpu::Buffer,
    /// Completes when the copy is mapped.
    mapped: futures_channel::oneshot::Receiver<std::result::Result<(), wgpu::BufferAsyncError>>,
}

/// Receipts of the jobs that one result depends on.
#[derive(Debug, Default)]
pub(crate) struct Receipts(Mutex<Vec<Receipt>>);

impl Receipts {
    /// Checks and removes the receipts so far. The caller must have waited for their jobs.
    ///
    /// # Errors
    /// Returns `GpuWorkIncomplete` with the name of a job whose number did not come back.
    pub(super) async fn check(&self) -> Result<()> {
        let receipts = std::mem::take(&mut *self.0.lock().unwrap_or_else(PoisonError::into_inner));
        for receipt in receipts {
            receipt.mapped.await??;
            let view = receipt.copy.slice(..).get_mapped_range()?;
            if *view != receipt.number.to_ne_bytes() {
                return Err(Error::GpuWorkIncomplete(format!(
                    "the job \"{}\" left no receipt",
                    receipt.job
                )));
            }
        }
        Ok(())
    }
}

impl WgpuRunner {
    /// Submits `encoder` as `job` and adds its receipt to `receipts`. The number travels with the writes that wgpu puts
    /// before the job, so the receipt vouches for those too.
    pub(super) fn submit_with_receipt(
        &self,
        encoder: wgpu::CommandEncoder,
        job: &'static str,
        receipts: &Receipts,
    ) -> wgpu::SubmissionIndex {
        if !self.uses_pool() {
            return self.queue.submit([encoder.finish()]);
        }
        let mut encoder = encoder;
        let buffer = |label, usage| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: NUMBER_BYTES,
                usage,
                mapped_at_creation: false,
            })
        };
        let number = unique_number();
        let source = buffer(
            "Receipt number",
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        let copy = buffer(
            "Receipt",
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        self.queue.write_buffer(&source, 0, &number.to_ne_bytes());
        if self.drops(job) {
            encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        } else {
            encoder.copy_buffer_to_buffer(&source, 0, &copy, 0, NUMBER_BYTES);
        }
        let (sender, mapped) = futures_channel::oneshot::channel();
        encoder.map_buffer_on_submit(&copy, wgpu::MapMode::Read, .., |result| {
            super::complete_readback(sender, result);
        });
        let submission = self.queue.submit([encoder.finish()]);
        let receipt = Receipt {
            job,
            number,
            copy,
            mapped,
        };
        receipts
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(receipt);
        submission
    }

    /// Whether a test wants `job` dropped now, as the system may do.
    #[cfg(test)]
    fn drops(&self, job: &'static str) -> bool {
        let mut dropped = self
            .dropped_jobs
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let index = dropped.iter().position(|name| *name == job);
        index.map(|index| dropped.swap_remove(index)).is_some()
    }

    /// Jobs are dropped on purpose in tests only.
    #[cfg(not(test))]
    #[expect(clippy::unused_self, reason = "the test version reads the runner")]
    const fn drops(&self, _job: &'static str) -> bool {
        false
    }
}

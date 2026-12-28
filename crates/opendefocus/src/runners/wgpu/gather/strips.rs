//! The gather of a lens effect or an aperture image in strips, one GPU job each. Such a gather can take seconds, and the
//! GPU does not stop within a job: as one job it could not be cancelled, and the system had no GPU for anything else.
//! Between two strips the GPU runs out of work, so a gather that the last one tells to be fast stays one job. A job starts
//! only the workgroups of its own part: the frame can be many times larger than what is asked of it.
use super::super::{GatherParams, LensSpecialization, WgpuRunner, receipts::Receipts};
use super::dispatch::{GatherBindings, GatherPipelines, Mapped};
use super::{completion, sparse::SparseFrame};
use crate::abort::get_aborted;
use crate::convolve_settings::ConvolveSettings;
use crate::error::{Error, Result};
use std::ops::Range;
use std::time::Duration;

/// Rows of the first strip when nothing tells how long a row takes.
pub(in crate::runners::wgpu) const FIRST_ROWS: u32 = 128;
/// Fewest rows of a strip; its edges lie on multiples of this, so that no workgroup and no tile is shared.
const ROW_STEP: u32 = 16;
/// How long a strip should take. With half of that, the waits made a gather of 1.5 s 9% slower, with this 2%.
const TARGET: Duration = Duration::from_millis(500);
/// How long a gather may take as one job, in seconds.
const ONE_JOB: f64 = 1.0;
/// How many times the rows of the last strip a strip may have: the next rows can be slower than those before.
const GROWTH: f64 = 4.0;

/// Returns the rows of the strip that follows one of `rows` rows that took `elapsed`.
fn next_rows(rows: u32, elapsed: Duration) -> u32 {
    let growth = (TARGET.as_secs_f64() / elapsed.as_secs_f64().max(1e-6)).min(GROWTH);
    ((f64::from(rows) * growth) as u32 / ROW_STEP * ROW_STEP).max(ROW_STEP)
}

/// Returns the rows of the first strip of `rows` rows that should take `expected` seconds, if anything tells, or all of
/// them when one job is short enough.
fn first_rows(expected: Option<f64>, rows: u32) -> u32 {
    match expected {
        None => FIRST_ROWS,
        Some(expected) if expected <= ONE_JOB => u32::MAX,
        Some(expected) => next_rows(rows, Duration::from_secs_f64(expected)),
    }
}

/// Returns the end of the strip of about `rows` rows from `start` in rows that end at `end`. A short rest joins it.
fn strip_end(start: u32, rows: u32, end: u32) -> u32 {
    let edge = (start / ROW_STEP * ROW_STEP).saturating_add(rows);
    if edge.saturating_add(rows / 4) >= end {
        end
    } else {
        edge
    }
}

/// Whether `lens` asks for a part of the frame instead of all of it.
fn asks_for_a_part(lens: &ConvolveSettings) -> bool {
    let region = lens.process_region;
    region.z > region.x && region.w > region.y
}

/// Returns the columns and rows of a frame of `width` by `height` that a gather with `lens` writes.
fn requested(lens: &ConvolveSettings, (width, height): (u32, u32)) -> [Range<u32>; 2] {
    if !asks_for_a_part(lens) {
        return [0..width, 0..height];
    }
    let (region, origin) = (lens.process_region, lens.full_region);
    let part = |from: i32, to: i32, origin: i32, size: u32| {
        let place = |at: i32| at.saturating_sub(origin).clamp(0, size as i32) as u32;
        place(from)..place(to)
    };
    [
        part(region.x, region.z, origin.x, width),
        part(region.y, region.w, origin.y, height),
    ]
}

/// Returns `lens` for a gather of `rows` of a frame of `width`, within what it asked for.
fn lens_of_rows(lens: &ConvolveSettings, width: u32, rows: &Range<u32>) -> ConvolveSettings {
    let mut part = *lens;
    let origin = lens.full_region;
    if !asks_for_a_part(lens) {
        part.process_region.x = origin.x;
        part.process_region.z = origin.x + width as i32;
    }
    part.process_region.y = origin.y + rows.start as i32;
    part.process_region.w = origin.y + rows.end as i32;
    part
}

/// Returns the workgroups on one side whose threads write `pixels`. A thread of a sparse tile writes a pixel up to a tile
/// of two groups after its own.
fn groups(pixels: &Range<u32>) -> Range<u32> {
    let first = (pixels.start / completion::GROUP_SIDE / 2 * 2).saturating_sub(2);
    first..pixels.end.div_ceil(completion::GROUP_SIDE)
}

/// A gather that may be slow, and what its time depends on.
#[derive(Clone, Copy)]
pub(super) struct Work<'a> {
    /// Contents of the parameters uniform.
    pub(super) params: &'a GatherParams,
    /// Contents of the lens uniform.
    pub(super) lens: &'a ConvolveSettings,
    /// The effects that are on.
    pub(super) kind: LensSpecialization,
    /// Largest CoC magnitude of the frame.
    pub(super) largest_coc: f32,
}

impl Work<'_> {
    /// Returns a measure of the work for a frame of `size`: its time grows about with the radius.
    fn amount(&self, size: (u32, u32)) -> f64 {
        let pixels: f64 = requested(self.lens, size)
            .iter()
            .map(|side| side.len() as f64)
            .product();
        pixels * f64::from(self.largest_coc.max(1.0))
    }
}

/// Where the pixels of the last strip go: the buffer to read them from, and their bytes.
pub(super) type Target<'a> = (&'a wgpu::Buffer, u64);

impl WgpuRunner {
    /// Gathers what `lens` asks of a frame of `width` by `height` into the output of `bindings`, strip by strip, each
    /// checked before the next one starts, and copies all of it to `target`. Every pixel is gathered as in one job, which
    /// is what a gather gets that the last one of its kind tells to be short. Returns what completes when the copy can be
    /// read, or `None` when the lens asks for no pixel.
    ///
    /// # Errors
    /// Returns `AdaptiveCancelled` when an abort is requested, and an error when the GPU work fails or did not complete.
    pub(super) async fn gather_strips(
        &self,
        pipelines: &GatherPipelines,
        bindings: &GatherBindings<'_>,
        work: Work<'_>,
        (width, height): (u32, u32),
        sparse: Option<&SparseFrame>,
        target: Target<'_>,
        receipts: &Receipts,
    ) -> Result<Option<Mapped>> {
        let [columns, rows] = requested(work.lens, (width, height));
        if columns.is_empty() || rows.is_empty() {
            return Ok(None);
        }
        let marks_size = completion::marks_size(width, height);
        let marks_offset = bindings.output.size() - marks_size;
        let first = self.first_strip(work, (width, height));
        let rounds = 1 + u32::from(sparse.is_some());
        let mut whole = Duration::ZERO;
        let mut encoder = self.strip_encoder();
        // Pixels that the gather skips stay zero.
        self.clear_reused(&mut encoder, bindings.output);
        let mut copied = None;
        for round in 1..=rounds {
            // The first of two rounds cannot tell which groups are through; its receipts vouch for it.
            let is_last_round = round == rounds;
            if let Some(sparse) = sparse.filter(|_| round == 2) {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                self.refine(&mut pass, bindings, [width, height], sparse);
            }
            let mut start = rows.start;
            let mut count = first;
            while start < rows.end {
                if get_aborted() {
                    return Err(Error::AdaptiveCancelled);
                }
                let strip = start..strip_end(start, count, rows.end);
                let part = [groups(&columns), groups(&strip)];
                encoder.clear_buffer(bindings.output, marks_offset, Some(marks_size));
                let lens = lens_of_rows(work.lens, width, &strip);
                let lens = self
                    .uniform_buffer("Adaptive strip lens parameters", bytemuck::bytes_of(&lens));
                let params = GatherParams {
                    first_group: part[0].start | part[1].start << 16,
                    ..*work.params
                };
                let params =
                    self.uniform_buffer("Adaptive strip parameters", bytemuck::bytes_of(&params));
                let bindings = GatherBindings {
                    lens: &lens,
                    params: &params,
                    ..*bindings
                };
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("Adaptive gather of a strip"),
                        timestamp_writes: None,
                    });
                    let group = self.gather_bind_group(pipelines, &bindings);
                    let own = pipelines.far_occlusion.iter().chain([&pipelines.gather]);
                    let count = part.each_ref().map(|side| side.end - side.start);
                    Self::dispatch_gather(&mut pass, own, &group, count);
                }
                let marks =
                    is_last_round.then(|| self.read_marks(&mut encoder, &bindings, marks_size));
                if is_last_round && strip.end == rows.end {
                    encoder.copy_buffer_to_buffer(bindings.output, 0, target.0, 0, target.1);
                    copied = Some(Self::map_for_reading(&encoder, target.0));
                }
                // The web has no clock here.
                let clock = (!cfg!(target_arch = "wasm32")).then(std::time::Instant::now);
                self.submit_with_receipt(encoder, "gather", receipts);
                self.wait_for_gpu()?;
                let elapsed = clock.map_or(Duration::ZERO, |clock| clock.elapsed());
                if let Some((marks, mapped)) = marks {
                    mapped.await??;
                    let marks = marks.slice(..).get_mapped_range()?;
                    let marks =
                        completion::marks_within(bytemuck::cast_slice(&marks), width, &part);
                    completion::check(&marks, [pipelines.far_occlusion.is_some(), true], elapsed)?;
                }
                receipts.check().await?;
                whole += elapsed;
                count = next_rows(strip.end - strip.start, elapsed);
                start = strip.end;
                encoder = self.strip_encoder();
            }
        }
        self.remember_time(work, (width, height), whole);
        Ok(copied)
    }

    /// Keeps the time that `work` took for the next gather of its kind.
    fn remember_time(&self, work: Work<'_>, size: (u32, u32), elapsed: Duration) {
        if !elapsed.is_zero() {
            // A poisoned lock still holds valid times.
            self.gather_times
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(work.kind, elapsed.as_secs_f64() / work.amount(size));
        }
    }

    /// Returns the rows of the first strip of `work`.
    fn first_strip(&self, work: Work<'_>, size: (u32, u32)) -> u32 {
        #[cfg(test)]
        match self.first_strip.load(std::sync::atomic::Ordering::Relaxed) {
            FIRST_ROWS => {}
            rows => return rows,
        }
        let time = self
            .gather_times
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&work.kind)
            .copied();
        let [_, rows] = requested(work.lens, size);
        first_rows(
            time.map(|time| time * work.amount(size)),
            rows.end - rows.start,
        )
    }

    /// Returns a new encoder for one strip.
    fn strip_encoder(&self) -> wgpu::CommandEncoder {
        self.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Adaptive strip encoder"),
            })
    }
}

/// Tests for the rows of the strips.
#[cfg(test)]
mod tests {
    use super::*;

    /// Returns the strips of `rows` when every row takes `row_seconds`.
    fn strips(rows: Range<u32>, row_seconds: f64) -> Vec<Range<u32>> {
        let (mut start, mut count, mut found) = (rows.start, FIRST_ROWS, Vec::new());
        while start < rows.end {
            let end = strip_end(start, count, rows.end);
            count = next_rows(
                end - start,
                Duration::from_secs_f64(row_seconds * f64::from(end - start)),
            );
            found.push(start..end);
            start = end;
        }
        found
    }

    /// Verifies that the strips cover every row once, with their inner edges between tiles.
    #[test]
    fn strips_cover_all_rows_once() {
        for rows in [0..1080, 0..1, 7..2160, 13..14, 100..229] {
            for row_seconds in [0.0, 1e-5, 1e-3, 0.1, 5.0] {
                let strips = strips(rows.clone(), row_seconds);
                assert_eq!(strips[0].start, rows.start);
                assert_eq!(strips[strips.len() - 1].end, rows.end);
                for pair in strips.windows(2) {
                    assert_eq!(pair[0].end, pair[1].start);
                    assert!(pair[0].end % ROW_STEP == 0 && !pair[0].is_empty());
                }
            }
        }
    }

    /// Verifies that fast frames take few jobs, and that the jobs of slow ones stay near the target.
    #[test]
    fn strips_follow_the_time_of_a_row() {
        assert!(strips(0..1080, 1e-5).len() <= 3);
        let slow = strips(0..1080, 5e-3);
        assert!(slow[1..].iter().all(|strip| strip.len() <= 128), "{slow:?}");
    }

    /// Verifies that a gather is one job only when the last one tells that it is short.
    #[test]
    fn short_gathers_are_one_job() {
        assert_eq!(first_rows(None, 1080), FIRST_ROWS);
        assert_eq!(first_rows(Some(0.9), 1080), u32::MAX);
        assert_eq!(first_rows(Some(2.0), 1080), 256);
        assert_eq!(first_rows(Some(1e6), 1080), ROW_STEP);
    }

    /// Verifies that a strip stays within what the lens asks for, also where the frame lies elsewhere.
    #[test]
    fn strips_keep_the_requested_region() {
        let mut lens = ConvolveSettings {
            full_region: glam::IVec4::new(-10, -20, 90, 180),
            ..Default::default()
        };
        assert_eq!(requested(&lens, (100, 200)), [0..100, 0..200]);
        let part = lens_of_rows(&lens, 100, &(16..32));
        assert_eq!(part.process_region, glam::IVec4::new(-10, -4, 90, 12));
        lens.process_region = glam::IVec4::new(5, 0, 40, 100);
        assert_eq!(requested(&lens, (100, 200)), [15..50, 20..120]);
        let part = lens_of_rows(&lens, 100, &(32..48));
        assert_eq!(part.process_region, glam::IVec4::new(5, 12, 40, 28));
        lens.process_region = glam::IVec4::new(5, 400, 40, 500);
        assert!(requested(&lens, (100, 200))[1].is_empty());
        // The threads of a sparse tile lie before the pixels that they write.
        assert_eq!(
            [groups(&(0..16)), groups(&(15..50)), groups(&(32..33))],
            [0..2, 0..7, 2..5]
        );
    }
}

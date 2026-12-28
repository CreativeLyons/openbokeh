//! Completion marks that the block gather sets per workgroup, so that GPU work the system aborted is reported as an
//! error instead of read back as a finished frame.
use crate::error::{Error, Result};
use std::ops::Range;
use std::time::Duration;

/// Side in pixels of a gather workgroup (`@workgroup_size(8, 8, 1)` in the shader).
pub(super) const GROUP_SIDE: u32 = 8;
/// Passes with marks, in buffer order: far occlusion, then the gather (`COMPLETION_PASSES` in the shader).
const PASSES: u64 = 2;
/// Value of a mark that its workgroup set.
const COMPLETED: f32 = 1.0;

/// Returns the number of workgroups of a gather over a `width` by `height` frame.
fn workgroups(width: u32, height: u32) -> u64 {
    u64::from(width.div_ceil(GROUP_SIDE)) * u64::from(height.div_ceil(GROUP_SIDE))
}

/// Returns the bytes of the completion marks at the end of the output buffer of a `width` by `height` gather.
pub(super) fn marks_size(width: u32, height: u32) -> u64 {
    PASSES * workgroups(width, height) * std::mem::size_of::<f32>() as u64
}

/// Returns the marks of the workgroups in `columns` and `rows` out of those of a frame of `width`.
pub(super) fn marks_within(
    marks: &[f32],
    width: u32,
    [columns, rows]: &[Range<u32>; 2],
) -> Vec<f32> {
    let per_row = width.div_ceil(GROUP_SIDE) as usize;
    let (far, own) = marks.split_at(marks.len() / 2);
    let within = |marks: &[f32]| {
        rows.clone()
            .flat_map(|row| {
                let first = row as usize * per_row;
                marks[first + columns.start as usize..first + columns.end as usize].to_vec()
            })
            .collect::<Vec<f32>>()
    };
    [within(far), within(own)].concat()
}

/// Checks the marks read back from a gather that took `elapsed` from its submission: every workgroup of the far occlusion
/// pass when `far_occlusion` ran, and of the gather when `gather` ran, must have set its mark.
///
/// # Errors
/// Returns `GpuWorkIncomplete` when a mark is missing. It says how many each pass misses and how long the work took,
/// which tells work that never started (all marks missing at once) from work stopped halfway or after a time limit.
pub(super) fn check(
    marks: &[f32],
    [far_occlusion, gather]: [bool; 2],
    elapsed: Duration,
) -> Result<()> {
    let missing = |marks: &[f32]| marks.iter().filter(|&&mark| mark != COMPLETED).count();
    let (far, own) = marks.split_at(marks.len() / 2);
    let missing_far = if far_occlusion { missing(far) } else { 0 };
    let missing_gather = if gather { missing(own) } else { 0 };
    if far.len() == own.len() && missing_far + missing_gather == 0 {
        return Ok(());
    }
    let groups = own.len();
    let far = if far_occlusion {
        format!("{missing_far} of {groups} groups of the far occlusion pass and ")
    } else {
        String::new()
    };
    Err(Error::GpuWorkIncomplete(format!(
        "{far}{missing_gather} of {groups} groups of the gather are missing after {:.3} s",
        elapsed.as_secs_f64()
    )))
}

/// Tests for the mark layout and check.
#[cfg(test)]
mod tests {
    use super::*;

    /// How long the gathers of these tests took.
    const TIME: Duration = Duration::from_millis(20);

    /// Verifies the mark count of frames that do and do not fill their last workgroups.
    #[test]
    fn test_marks_size_counts_partial_workgroups() {
        assert_eq!(marks_size(8, 8), 8);
        assert_eq!(marks_size(203, 171), 2 * 26 * 22 * 4);
    }

    /// Verifies that the marks of a part of the frame are those of its groups, for both passes.
    #[test]
    fn test_marks_within_a_part() {
        let marks: Vec<f32> = (0..24_u8).map(f32::from).collect();
        // Four groups in a row, three rows.
        let part = marks_within(&marks, 30, &[1..3, 1..3]);
        assert_eq!(part, [5.0, 6.0, 9.0, 10.0, 17.0, 18.0, 21.0, 22.0]);
    }

    /// Verifies that a missing mark fails, and that far occlusion marks count only when that pass ran.
    #[test]
    fn test_check_reports_unwritten_marks() {
        assert!(check(&[1.0; 6], [true, true], TIME).is_ok());
        assert!(check(&[0.0, 0.0, 0.0, 1.0, 1.0, 1.0], [false, true], TIME).is_ok());
        assert!(check(&[1.0, 1.0, 1.0, 0.0, 0.0, 0.0], [true, false], TIME).is_ok());
        assert!(check(&[1.0, 0.0, 1.0, 0.0, 0.0, 0.0], [true, false], TIME).is_err());
        assert!(matches!(
            check(&[0.0, 0.0, 0.0, 1.0, 1.0, 1.0], [true, true], TIME),
            Err(Error::GpuWorkIncomplete(_))
        ));
        assert!(matches!(
            check(&[1.0, 1.0, 1.0, 1.0, 0.0, 1.0], [false, true], TIME),
            Err(Error::GpuWorkIncomplete(_))
        ));
        assert!(check(&[0.0; 4], [false, true], TIME).is_err());
    }

    /// Verifies that the error names what each pass misses, and the time.
    #[test]
    fn test_check_says_what_is_missing() {
        let marks = [1.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        assert_eq!(
            check(&marks, [true, true], TIME).unwrap_err().to_string(),
            "The GPU did not finish the render (1 of 3 groups of the far occlusion pass and 3 of 3 groups of the gather \
             are missing after 0.020 s); the system may have aborted it"
        );
    }
}

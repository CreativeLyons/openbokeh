//! Hardware tests of gathering every second pixel first, which the CPU does in wide blurs; see sparse.h.
use ndarray::Array3;

use super::image_aperture_tests::SIZE;
use super::scenes::{effect_settings, far_pixel, lens_for, uniform_layers};
use super::{MAX_BLEND, WgpuRunner, feature, high, keep_rows, runner};
use crate::datamodel::Settings;

/// Most that a pixel may be off, in steps of an 8 bit sRGB picture (measured 0.05).
const MAX_STEPS: f32 = 0.25;
/// CoC of the test frame, wide enough for two steps.
const COC: f32 = 24.0;
/// Index of astigmatism in `effect_settings`.
const ASTIGMATISM: usize = 2;
/// Rows that are compared, on both sides of the edges of the discs.
const ROWS: [usize; 8] = [21, 40, 61, 62, 63, 90, 109, 110];

/// Steps of an 8 bit sRGB picture for a linear value.
fn steps(value: f32) -> f32 {
    255.0
        * if value <= 0.003_130_8 {
            value * 12.92
        } else {
            1.055 * value.powf(1.0 / 2.4) - 0.055
        }
}

/// Gathers a gentle slope with bright `dots` whole, and `rows` of it alone. A row that is gathered alone has no
/// neighbours to blend, so it holds what a gather of every pixel gives. Returns how many values differ, and by how many
/// steps at most.
async fn whole_against_rows(
    runner: &WgpuRunner,
    settings: &Settings,
    dots: &[(usize, usize)],
    rows: &[usize],
) -> (usize, f32) {
    let (width, height) = SIZE;
    let color = |x: usize, y: usize| {
        let dot = if dots.contains(&(x, y)) { 400.0 } else { 0.0 };
        let slope = 0.1 + x as f32 * 0.002 + y as f32 * 0.001;
        [slope + dot, slope * 0.5 + dot * 0.5, slope * 0.1, 1.0]
    };
    let source = Array3::from_shape_fn((height, width, 4), |(y, x, c)| color(x, y)[c]);
    let prepared = uniform_layers(SIZE, |x, y| far_pixel(color(x, y), COC));
    let features = vec![feature(-COC, COC, 3.0); width.div_ceil(16) * height.div_ceil(16)];
    let gather = async |rows| {
        let mut lens = lens_for(settings, SIZE, None);
        keep_rows(&mut lens, width, rows);
        runner
            .gather_adaptive_frame_with_lens(
                &source,
                &prepared,
                &features,
                COC,
                high(),
                Some(&lens),
            )
            .await
            .unwrap()
    };
    let frame = gather(None).await;
    let (mut changed, mut worst) = (0, 0.0f32);
    for &row in rows {
        let alone = gather(Some(row..row + 1)).await;
        for x in 0..width {
            for c in 0..4 {
                let (frame, alone) = (frame[[row, x, c]], alone[[row, x, c]]);
                changed += usize::from(frame != alone);
                worst = worst.max((steps(frame) - steps(alone)).abs());
            }
        }
    }
    (changed, worst)
}

/// A gentle slope blurs to a smooth picture, and two bright dots to discs with hard edges.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_every_second_pixel_first_stays_close_to_every_pixel() {
    let runner = runner().await;
    let middle = (SIZE.0 as f32 * 0.5, SIZE.1 as f32 * 0.5);
    let settings = effect_settings(usize::MAX, SIZE, middle);
    let (changed, worst) =
        whole_against_rows(&runner, &settings, &[(70, 85), (101, 70)], &ROWS).await;
    assert!(worst <= MAX_STEPS, "off by {worst} steps");
    assert_eq!(
        changed > 0,
        runner.is_cpu(),
        "{changed} values were blended"
    );
}

/// The strongest astigmatism squeezes the discs of the lights in the corners of the frame to half their width, and with
/// the frame ending in the corner of the picture to a line that can lie between the
/// pixels gathered first, so nothing is blended there.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_every_second_pixel_first_keeps_squeezed_discs() {
    let runner = runner().await;
    let (width, height) = SIZE;
    let middle = (width as f32 * 0.5, height as f32 * 0.5);
    let mut line = effect_settings(ASTIGMATISM, SIZE, (0.5, 0.5));
    line.render.resolution = crate::datamodel::UVector2 { x: 1, y: 1 };
    let dots = [
        (14, 12),
        (width - 21, 17),
        (30, height - 14),
        (width - 12, height - 23),
    ];
    let rows: Vec<usize> = (1..height).step_by(9).collect();
    for (mut settings, case, blends) in [
        (effect_settings(ASTIGMATISM, SIZE, middle), "corners", true),
        (line, "line", false),
    ] {
        for amount in [1.0, -1.0] {
            settings.non_uniform.astigmatism.amount = amount;
            let (changed, worst) = whole_against_rows(&runner, &settings, &dots, &rows).await;
            assert!(worst <= MAX_BLEND, "{case} {amount}: off by {worst} steps");
            assert_eq!(
                changed > 0,
                blends && runner.is_cpu(),
                "{case} {amount}: {changed} values were blended"
            );
        }
    }
}

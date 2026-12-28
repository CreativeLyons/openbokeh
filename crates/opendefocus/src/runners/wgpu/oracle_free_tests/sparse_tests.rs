//! Hardware tests of frames that are gathered at every second pixel where they are smooth.
use ndarray::Array3;

use super::image_aperture_tests::{NO_EFFECT, hexagon};
use super::scenes::{effect_settings, far_pixel, lens_for, uniform_layers};
use super::{WgpuRunner, feature, high, runner};
use crate::convolve_settings::{ConvolveSettings, GlobalFlags};
use crate::datamodel::defocus::DefocusMode;
use crate::datamodel::{IVector4, Settings};
use crate::runners::adaptive::AdaptiveLayerPixel;

/// Frame size (width, height): large enough to be gathered in two rounds, and no multiple of the blocks.
const SIZE: (usize, usize) = (2571, 1603);
/// Blur of the test frame in pixels.
const RADIUS: f32 = 40.5;
/// Texels along one side of the aperture picture.
const APERTURE_SIDE: usize = 128;
/// Size (width, height) of the frames that are rendered through every lens, no multiple of the blocks either.
const LENS_SIZE: (usize, usize) = (779, 491);
/// Blur in pixels of the front of these frames.
const FRONT_RADIUS: f32 = 28.0;
/// Edge in pixels of the cells of these frames that hold one light each, somewhere in a square of [`LIGHT_PLACES`] pixels
/// at the corner. So no two discs touch: the line where two just do is lost between the even pixels, through any lens.
const LIGHT_CELL: usize = 137;
/// Edge in pixels of that square.
const LIGHT_PLACES: usize = 48;
/// Light of these highlights.
const LIGHT: f32 = 100.0;
/// Largest error in steps of 1 / 255 as on a screen: less than one, so that nobody sees which pixels were filled in.
const MAX_STEPS: f32 = 0.9;

/// Frame colour: slow waves, grain in one half, and sparse highlights whose discs do not clip.
fn color(x: usize, y: usize) -> [f32; 4] {
    let grain = if x < SIZE.0 / 2 {
        ((x * 7919 + y * 104_729) % 97) as f32 / 970.0
    } else {
        0.0
    };
    let base = 0.2 + 0.1 * (x as f32 / 90.0).sin() * (y as f32 / 70.0).cos() + grain;
    let light = if x % 161 == 7 && y % 153 == 11 {
        400.0
    } else {
        0.0
    };
    [base + light, 0.5 * base + 0.5 * light, 0.1 + light, 1.0]
}

/// Brightness of `light` on a screen, in steps.
fn steps(light: f32) -> f32 {
    let light = light.clamp(0.0, 1.0);
    255.0
        * if light <= 0.003_130_8 {
            12.92 * light
        } else {
            1.055 * light.powf(1.0 / 2.4) - 0.055
        }
}

/// Colour behind the front of the frames for the lenses: slow waves, and one light per cell at a place of its own.
fn lit_color(x: usize, y: usize) -> [f32; 4] {
    let mut place =
        ((x / LIGHT_CELL * 1009 + y / LIGHT_CELL + 1) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    place ^= place >> 29;
    let [column, row] =
        [place >> 8, place >> 24].map(|bits| (bits & 0xFFFF) as usize % LIGHT_PLACES);
    let light = if (x % LIGHT_CELL, y % LIGHT_CELL) == (column, row) {
        LIGHT
    } else {
        0.0
    };
    let base = 0.2 + 0.1 * (x as f32 / 90.0).sin() * (y as f32 / 70.0).cos();
    [base + light, 0.5 * base + 0.5 * light, 0.1 + light, 1.0]
}

/// Rows and columns from the slanted edge of the front, negative on the front.
fn beyond_front(x: usize, y: usize) -> i32 {
    3 * x as i32 + y as i32 - 1100
}

/// Colour of the front of the frames for the lenses.
fn front_color(x: usize) -> [f32; 4] {
    [0.5 + 0.1 * (x as f32 / 60.0).sin(), 0.3, 0.2, 1.0]
}

/// A frame that is gathered whole and at every second pixel.
struct Scene {
    /// Width and height in pixels.
    size: (usize, usize),
    /// Place of the frame on the grid of the tiles.
    origin: (usize, usize),
    /// Colour of the background.
    color: fn(usize, usize) -> [f32; 4],
    /// Whether a blurred front covers a part of it.
    front: bool,
}

impl Scene {
    /// Whether the front covers this pixel.
    fn in_front(&self, x: usize, y: usize) -> bool {
        self.front && beyond_front(x, y) < 0
    }

    /// Returns the features of the tiles. The sparse gather needs a sign that no pixel of the tile changes, so with `whole`
    /// every tile claims both.
    fn features(&self, whole: bool) -> Vec<super::TileFeatures> {
        let [columns, rows] = [self.size.0 + self.origin.0, self.size.1 + self.origin.1]
            .map(|size| size.div_ceil(16));
        let coc = |x, y| {
            if self.in_front(x, y) {
                FRONT_RADIUS
            } else {
                -RADIUS
            }
        };
        (0..columns * rows)
            .map(|index| {
                let start = [index % columns * 16, index / columns * 16];
                let [left, top] = [
                    start[0].saturating_sub(self.origin.0),
                    start[1].saturating_sub(self.origin.1),
                ];
                if whole {
                    feature(-RADIUS, RADIUS, 3.0)
                } else {
                    feature(coc(left + 15, top + 15), coc(left, top), 3.0)
                }
            })
            .collect()
    }

    /// Gathers the frame through `lens`, at every pixel if `whole`.
    async fn gather(
        &self,
        runner: &WgpuRunner,
        lens: &ConvolveSettings,
        whole: bool,
    ) -> Array3<f32> {
        let (width, height) = self.size;
        let source = Array3::from_shape_fn((height, width, 4), |(y, x, c)| {
            if self.in_front(x, y) {
                front_color(x)[c]
            } else {
                (self.color)(x, y)[c]
            }
        });
        let prepared = uniform_layers(self.size, |x, y| {
            let far = far_pixel((self.color)(x, y), -RADIUS);
            if self.in_front(x, y) {
                AdaptiveLayerPixel {
                    near_rgba: front_color(x),
                    near_coc: FRONT_RADIUS,
                    near_valid: 1.0,
                    ..far
                }
            } else {
                far
            }
        });
        let features = self.features(whole);
        if lens.flags & GlobalFlags::SIMPLE_DISC.bits() != 0 {
            return runner
                .gather_adaptive_frame_with_lens(
                    &source,
                    &prepared,
                    &features,
                    RADIUS,
                    high(),
                    Some(lens),
                )
                .await
                .unwrap();
        }
        let aperture = hexagon((APERTURE_SIDE, APERTURE_SIDE));
        runner
            .gather_adaptive_frame_with_aperture(
                &source,
                &prepared,
                &features,
                RADIUS,
                high(),
                lens,
                &aperture,
            )
            .await
            .unwrap()
    }

    /// Returns the lens of `settings` for this frame, a round one or with an aperture `picture`.
    fn lens(&self, settings: &Settings, picture: bool) -> ConvolveSettings {
        let region = IVector4 {
            x: self.origin.0 as i32,
            y: self.origin.1 as i32,
            z: (self.origin.0 + self.size.0) as i32,
            w: (self.origin.1 + self.size.1) as i32,
        };
        let mut lens = lens_for(settings, self.size, Some(region));
        lens.flags |= GlobalFlags::SIMPLE_DISC.bits();
        if picture {
            lens.flags &= !GlobalFlags::SIMPLE_DISC.bits();
            lens.filter_resolution = glam::UVec2::splat(APERTURE_SIDE as u32);
            lens.filter_aspect_ratio = 1.0;
            lens.filter_aspect_ratio_normalizer = 1.0;
        }
        lens
    }
}

/// Largest difference of two frames in steps.
fn worst(whole: &Array3<f32>, sparse: &Array3<f32>) -> f32 {
    whole
        .iter()
        .zip(sparse)
        .map(|(&whole, &sparse)| (steps(whole) - steps(sparse)).abs())
        .fold(0.0, f32::max)
}

/// Filled in pixels look like gathered ones, wherever the frame lies on the grid of the tiles.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_sparse_gather_looks_like_the_whole_one() {
    let runner = runner().await;
    // The CPU has a way of its own, see sparse_cpu_tests.
    if runner.is_cpu() {
        return;
    }
    let settings = effect_settings(NO_EFFECT, SIZE, (1285.5, 801.5));
    for (origin, image) in [((0, 0), false), ((11, 5), true)] {
        let scene = Scene {
            size: SIZE,
            origin,
            color,
            front: false,
        };
        let case = format!("origin {origin:?}, aperture picture {image}");
        let lens = scene.lens(&settings, image);
        let whole = scene.gather(&runner, &lens, true).await;
        let sparse = scene.gather(&runner, &lens, false).await;
        assert!(whole != sparse, "{case}: every pixel was gathered");
        let worst = worst(&whole, &sparse);
        assert!(worst <= MAX_STEPS, "{case}: off by {worst} steps");
    }
}

/// Compares the frames of the lens that `change` sets up, round and with an aperture picture: a blurred front over a
/// background of bright lights. Some pixels have to be filled in, beside the front and elsewhere.
async fn check_lens(change: impl Fn(&mut crate::datamodel::non_uniform::Settings)) {
    let runner = runner().await;
    if runner.is_cpu() {
        return;
    }
    runner
        .sparse_from_pixels
        .store(1, std::sync::atomic::Ordering::Relaxed);
    let centre = (LENS_SIZE.0 as f32 * 0.5, LENS_SIZE.1 as f32 * 0.5);
    let mut settings = effect_settings(NO_EFFECT, LENS_SIZE, centre);
    settings.defocus.set_defocus_mode(DefocusMode::Depth);
    settings.defocus.circle_of_confusion.max_size = RADIUS;
    change(&mut settings.non_uniform);
    let scene = Scene {
        size: LENS_SIZE,
        origin: (0, 0),
        color: lit_color,
        front: true,
    };
    for picture in [false, true] {
        let lens = scene.lens(&settings, picture);
        let whole = scene.gather(&runner, &lens, true).await;
        let filled = scene.gather(&runner, &lens, false).await;
        // One job for the whole frame gives the same picture as the strips, bit for bit.
        for (is_whole, strips) in [(true, &whole), (false, &filled)] {
            for rows in [0, 16, u32::MAX] {
                runner
                    .first_strip
                    .store(rows, std::sync::atomic::Ordering::Relaxed);
                let other = scene.gather(&runner, &lens, is_whole).await;
                assert!(
                    other == *strips,
                    "picture {picture}, strips from {rows} rows"
                );
            }
        }
        for near in [false, true] {
            let any = whole.indexed_iter().any(|((y, x, c), &value)| {
                (beyond_front(x, y).abs() < 60) == near && value != filled[[y, x, c]]
            });
            assert!(
                any,
                "nothing filled in, picture {picture}, near the front {near}"
            );
        }
        let worst = worst(&whole, &filled);
        assert!(
            worst <= MAX_STEPS,
            "aperture picture {picture}: off by {worst} steps"
        );
    }
}

/// Makes a test for each lens, so that they run side by side.
macro_rules! lens_tests {
    ($($name:ident, $change:expr;)*) => {$(
        #[tokio::test]
        #[ignore = "requires an available hardware GPU"]
        async fn $name() {
            check_lens($change).await;
        }
    )*};
}

lens_tests! {
    hardware_sparse_gather_is_smooth_in_depth, |_| {};
    hardware_sparse_gather_is_smooth_with_catseye, |lens| lens.catseye.enable = true;
    hardware_sparse_gather_is_smooth_with_spherical, |lens| lens.spherical_aberration.enable = true;
    hardware_sparse_gather_is_smooth_with_astigmatism, |lens| {
        lens.astigmatism.enable = true;
        lens.astigmatism.amount = 1.0;
    };
    hardware_sparse_gather_is_smooth_with_turned_astigmatism, |lens| {
        lens.astigmatism.enable = true;
        lens.astigmatism.amount = -1.0;
    };
    hardware_sparse_gather_is_smooth_with_axial, |lens| lens.axial_aberration.enable = true;
    hardware_sparse_gather_is_smooth_with_eclipse, |lens| lens.eclipsed_bokeh = true;
    hardware_sparse_gather_is_smooth_with_barndoors, |lens| lens.barndoors.enable = true;
}

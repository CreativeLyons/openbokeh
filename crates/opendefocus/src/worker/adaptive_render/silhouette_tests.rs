//! Hardware tests that a sharp, bright subject over a strongly blurred background keeps an antialiased silhouette and
//! does not glow, also when the depth misses the edge of the colour.
use ndarray::{Array2, Array3};

use crate::{
    OpenDefocusRenderer,
    datamodel::{Settings, defocus::DefocusMode, render::Quality},
};

/// Frame side in pixels.
const SIDE: usize = 128;
/// Centre of the subject, off the pixel grid so that its edge covers pixels by varying amounts.
const CENTER: (f32, f32) = (63.8, 64.3);
/// Radius of the disc that is the subject, in pixels.
const RADIUS: f32 = 24.0;
/// Colour of the subject.
const SUBJECT: [f32; 3] = [2.0, 1.0, 0.1];
/// Colour of the background.
const BACKGROUND: [f32; 3] = [0.02, 0.02, 0.03];
/// Largest change of the subject's edge, relative to its red.
const MAX_EDGE_CHANGE: f32 = 0.25;
/// The same for a subject just behind focus, whose edge pixels blur by up to a pixel where the depth is soft. Spreading
/// each of them by its own `CoC` alone would change the edge by 0.7.
const MAX_BLURRED_EDGE_CHANGE: f32 = 0.35;
/// `CoC` of the background in pixels.
const BACKGROUND_COC: f32 = -16.0;
/// Distances outside the silhouette between which a glow is measured.
const GLOW_RING: std::ops::Range<f32> = 5.0..20.0;
/// Largest red of the background in that ring. One pixel row of the subject left in the background reached 0.08 to 0.11.
const MAX_RING_RED: f32 = 0.045;

/// Distance of pixel `(x, y)` from the silhouette, negative inside the subject.
fn distance(x: usize, y: usize) -> f32 {
    (x as f32 - CENTER.0).hypot(y as f32 - CENTER.1) - RADIUS
}

/// Share of pixel `(x, y)` that the subject covers.
fn coverage(x: usize, y: usize) -> f32 {
    (0.5 - distance(x, y)).clamp(0.0, 1.0)
}

/// The antialiased subject over the background.
fn plate() -> Array3<f32> {
    Array3::from_shape_fn((SIDE, SIDE, 4), |(y, x, channel)| {
        if channel == 3 {
            return 1.0;
        }
        let share = coverage(x, y);
        SUBJECT[channel] * share + BACKGROUND[channel] * (1.0 - share)
    })
}

/// Renders `image` with `coc` as direct `CoC` input.
async fn render(mut image: Array3<f32>, coc: Array2<f32>, quality: Quality) -> Array3<f32> {
    let mut settings = Settings::default();
    settings.defocus.set_defocus_mode(DefocusMode::Depth);
    settings.defocus.use_direct_math = true;
    settings.defocus.circle_of_confusion.max_size = -BACKGROUND_COC;
    settings.render.set_quality(quality);
    settings.render.set_farm_quality(quality);
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    renderer
        .render(settings, image.view_mut(), Some(coc), None)
        .await
        .unwrap();
    image
}

/// Share of the subject in the depth of pixel `(x, y)`, for every depth edge that has to render cleanly.
const DEPTH_EDGES: [(&str, fn(usize, usize) -> f32); 4] = [
    ("aligned", |x, y| f32::from(coverage(x, y) >= 0.5)),
    ("antialiased", coverage),
    ("filtered", |x, y| {
        let t = (0.5 - distance(x, y) / 5.0).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }),
    ("one pixel small", |x, y| f32::from(distance(x, y) < -1.0)),
];

/// Asserts that `output` has no glow of the subject in the ring and the plate's coverage along the silhouette.
fn assert_clean_silhouette(output: &Array3<f32>, label: &str, max_edge_change: f32) {
    for ((y, x, _), &red) in output.slice(ndarray::s![.., .., ..1]).indexed_iter() {
        let expected = SUBJECT[0] * coverage(x, y);
        assert!(
            !GLOW_RING.contains(&distance(x, y)) || red < MAX_RING_RED,
            "{label}: glow of {red} at ({x}, {y})"
        );
        assert!(
            distance(x, y) >= 1.0 || (red - expected).abs() < max_edge_change * SUBJECT[0],
            "{label}: edge {red} for {expected} at ({x}, {y})"
        );
    }
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// The subject's colour does not spread into the blurred background, and its edge keeps the coverage of the plate.
async fn hardware_sharp_silhouette_is_antialiased_and_does_not_glow() {
    let quality = Quality::Accurate;
    for subject_coc in [0.0f32, 0.3, -0.3] {
        for (name, share) in DEPTH_EDGES {
            let coc = Array2::from_shape_fn((SIDE, SIDE), |(y, x)| {
                BACKGROUND_COC + (subject_coc - BACKGROUND_COC) * share(x, y)
            });
            let output = render(plate(), coc, quality).await;
            let label = format!("{quality:?}, subject at {subject_coc}, {name} depth");
            let max_edge_change = if subject_coc < 0.0 {
                MAX_BLURRED_EDGE_CHANGE
            } else {
                MAX_EDGE_CHANGE
            };
            assert_clean_silhouette(&output, &label, max_edge_change);
        }
    }
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// A light of the background right beside the silhouette is no mixture with the subject, so it keeps its bokeh.
async fn hardware_background_light_beside_silhouette_keeps_its_bokeh() {
    let mut image = plate();
    let light = (CENTER.0 as usize + RADIUS as usize + 3, CENTER.1 as usize);
    image[[light.1, light.0, 2]] = 50.0;
    let coc = Array2::from_shape_fn((SIDE, SIDE), |(y, x)| {
        if coverage(x, y) >= 0.5 {
            0.0
        } else {
            BACKGROUND_COC
        }
    });
    let output = render(image, coc, Quality::Accurate).await;
    let blue = output[[light.1, light.0 + 8, 2]];
    assert!(blue > 2.0 * BACKGROUND[2], "bokeh lost: {blue}");
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Where an edge inside the background crosses the silhouette of a darker subject, the darker side of that edge has the
/// colour of a mixture of the subject and the brighter side. It stays background: no pixel of it is drawn sharp.
async fn hardware_background_edge_crossing_a_dark_silhouette_stays_background() {
    let on_subject = |x: usize, y: usize| x + y < SIDE;
    let image = Array3::from_shape_fn((SIDE, SIDE, 4), |(y, x, channel)| {
        if channel == 3 {
            1.0
        } else if on_subject(x, y) {
            0.05
        } else if y < SIDE / 2 {
            0.15
        } else {
            0.6
        }
    });
    let coc = Array2::from_shape_fn((SIDE, SIDE), |(y, x)| {
        if on_subject(x, y) {
            0.0
        } else {
            BACKGROUND_COC
        }
    });
    let output = render(image, coc, Quality::Accurate).await;
    // The background is blurred, so along the silhouette pixels 4 px apart differ little.
    for y in SIDE / 2 - 8..SIDE / 2 + 8 {
        let edge = (0..SIDE).find(|&x| !on_subject(x, y)).unwrap();
        let step = (output[[y, edge, 0]] - output[[y, edge + 4, 0]]).abs();
        assert!(step < 0.1, "speck with a step of {step} at ({edge}, {y})");
    }
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// A small step between two surfaces in front of the focal plane stays solid when the frame has a hole elsewhere. The
/// step is too small for a continuation behind it, and the lens drew alpha down to 0.77 and a dark line along it.
async fn hardware_small_step_in_front_of_focus_stays_solid() {
    let hole = |x: usize, y: usize| x < 4 && y < 4;
    let image = Array3::from_shape_fn((SIDE, SIDE, 4), |(y, x, _)| f32::from(!hole(x, y)));
    let coc = Array2::from_shape_fn((SIDE, SIDE), |(y, x)| {
        if hole(x, y) {
            0.0
        } else if 8 * y < 4 * SIDE + x {
            3.05
        } else {
            1.49
        }
    });
    let quality = Quality::Accurate;
    let output = render(image.clone(), coc.clone(), quality).await;
    for ((y, x, channel), &value) in output.indexed_iter() {
        assert!(
            x + y < 24 || (value - 1.0).abs() < 2e-3,
            "{quality:?}: channel {channel} is {value} at ({x}, {y})"
        );
    }
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// At the edge of such a step the lens sees the surface below it: a bright one shines through under a dark edge, and a
/// see-through one stays see-through. Filled with the edge's own colour, both were lost there.
async fn hardware_small_step_in_front_of_focus_shows_the_surface_below() {
    let edge = SIDE / 2;
    let coc = Array2::from_shape_fn((SIDE, SIDE), |(y, _)| if y < edge { 3.05 } else { 1.49 });
    let above = |colour: f32, alpha: f32, below: f32, below_alpha: f32| {
        Array3::from_shape_fn((SIDE, SIDE, 4), |(y, _, channel)| {
            match (y < edge, channel == 3) {
                (true, true) => alpha,
                (true, false) => colour,
                (false, true) => below_alpha,
                (false, false) => below,
            }
        })
    };
    // Two pixels above the edge about a fifth of the disc of radius 3.05 lies past it.
    let pixel = [edge - 2, SIDE / 2];
    let quality = Quality::Accurate;
    let bright = render(above(0.0, 1.0, 1.0, 1.0), coc.clone(), quality).await;
    let shine = bright[[pixel[0], pixel[1], 0]];
    assert!((0.12..0.32).contains(&shine), "{quality:?}: {shine}");
    let open = render(above(1.0, 1.0, 0.0, 0.0), coc.clone(), quality).await;
    let alpha = open[[pixel[0], pixel[1], 3]];
    assert!((0.68..0.88).contains(&alpha), "{quality:?}: {alpha}");
}

/// Largest change of a pixel while the focus moves by [`FOCUS_STEP`]. It was 0.4 to 0.7 when a pixel took on the colour of
/// the next one as soon as it lay behind the focal plane, or hid what lies behind it as soon as it lay before it.
const MAX_FOCUS_CHANGE: f32 = 0.1;
/// The same on the slope on which Fast also changes from its half-size gather to the full one, at a blur of one pixel.
/// That jump has nothing to do with the focal plane.
const MAX_FAST_CHANGE: f32 = 0.25;
/// Change of the `CoC` in pixels between two renders.
const FOCUS_STEP: f32 = 0.02;

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// No pixel jumps when a surface passes through the focal plane: not on a slope, where one pixel after the other does,
/// and not at the edge of a surface in front of a blurred background, whose edge pixels hold the colours of both.
async fn hardware_no_pixel_jumps_when_it_passes_through_focus() {
    let noise = |x: usize, y: usize, channel: usize| {
        let mixed = (x * 73_856_093) ^ (y * 19_349_663) ^ (channel * 83_492_791);
        (mixed.wrapping_mul(2_654_435_761) >> 13) % 1000
    };
    let detail = Array3::from_shape_fn((SIDE, SIDE, 4), |(y, x, channel)| {
        if channel == 3 {
            1.0
        } else {
            noise(x, y, channel) as f32 / 1000.0
        }
    });
    let slope = |per_pixel: f32, tilt: f32| {
        move |x: usize, y: usize| per_pixel * (x as f32 - 64.0 + tilt * (y as f32 - 64.0))
    };
    let subject = |x: usize, y: usize| {
        if coverage(x, y) >= 0.5 {
            -0.01 * distance(x, y)
        } else {
            BACKGROUND_COC
        }
    };
    let textured = Array3::from_shape_fn((SIDE, SIDE, 4), |(y, x, channel)| {
        if channel == 3 {
            1.0
        } else if coverage(x, y) >= 0.5 {
            0.2 * detail[[y, x, channel]]
        } else {
            0.5
        }
    });
    let scenes: [(&str, Array3<f32>, Box<dyn Fn(usize, usize) -> f32>); 5] = [
        ("slope of 0.1", detail.clone(), Box::new(slope(0.1, 0.3))),
        ("slope of 0.3", detail.clone(), Box::new(slope(0.3, 0.3))),
        ("slope of 0.8", detail.clone(), Box::new(slope(0.8, 0.3))),
        ("upright slope of 0.8", detail, Box::new(slope(0.8, 0.0))),
        ("edge", textured, Box::new(subject)),
    ];
    for quality in [Quality::Accurate, Quality::Unified] {
        for (name, image, blur) in &scenes {
            let mut last: Option<Array3<f32>> = None;
            let mut worst = (0.0f32, (0, 0, 0), 0);
            for step in 0..6u8 {
                let shift = 0.003 + FOCUS_STEP * (f32::from(step) - 3.0);
                let coc = Array2::from_shape_fn((SIDE, SIDE), |(y, x)| {
                    (blur(x, y) + shift).max(BACKGROUND_COC)
                });
                let output = render(image.clone(), coc, quality).await;
                if let Some(last) = &last {
                    for (at, &value) in output.indexed_iter() {
                        let change = (value - last[at]).abs();
                        if change > worst.0 {
                            worst = (change, at, step);
                        }
                    }
                }
                last = Some(output);
            }
            let most = if quality == Quality::Unified && *name == "slope of 0.8" {
                MAX_FAST_CHANGE
            } else {
                MAX_FOCUS_CHANGE
            };
            assert!(
                worst.0 < most,
                "{quality:?}, {name}: change, (y, x, channel) and step {worst:?}"
            );
        }
    }
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// The edge of a wide foreground blur is the same on both devices. The CPU takes the weight of such a disc as known, where the
/// GPU adds it up.
async fn hardware_wide_foreground_edge_matches_on_gpu_and_cpu() {
    const FRAME: (usize, usize) = (256, 320);
    for near in [38.0f32, 48.0, 64.0] {
        // A slanted board in front of a striped wall.
        let board = |x: usize, y: usize| 3 * x > 420 + y;
        let coc = Array2::from_shape_fn(FRAME, |(y, x)| if board(x, y) { near } else { -4.0 });
        let plate = Array3::from_shape_fn((FRAME.0, FRAME.1, 4), |(y, x, channel)| match (channel, board(x, y)) {
            (3, _) => 1.0,
            (_, true) => 0.6 - 0.1 * channel as f32,
            (_, false) => 0.1 + 0.4 * ((x / 16) % 2) as f32,
        });
        let mut images = Vec::new();
        for gpu in [true, false] {
            let mut settings = Settings::default();
            settings.defocus.set_defocus_mode(DefocusMode::Depth);
            settings.defocus.use_direct_math = true;
            settings.defocus.circle_of_confusion.max_size = near;
            settings.render.use_gpu_if_available = gpu;
            settings.render.set_quality(Quality::Accurate);
            settings.render.set_farm_quality(Quality::Accurate);
            let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
            let mut image = plate.clone();
            renderer.render(settings, image.view_mut(), Some(coc.clone()), None).await.unwrap();
            images.push(image);
        }
        let apart = images[0].iter().zip(&images[1]).map(|(gpu, cpu)| (gpu - cpu).abs()).fold(0.0f32, f32::max);
        assert!(apart < 4e-3, "blur of {near}: {apart}");
        let changed = plate.iter().zip(&images[1]).filter(|(before, after)| (*before - *after).abs() > 0.05).count();
        assert!(changed > 1000, "blur of {near}: only {changed} values blurred");
    }
}

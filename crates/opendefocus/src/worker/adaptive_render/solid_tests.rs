//! Hardware tests that solid surfaces stay solid: alpha neither falls below one beside an edge nor rises over it.
use ndarray::{Array2, Array3, s};

use crate::{
    OpenDefocusRenderer,
    datamodel::{
        Settings, UVector2,
        defocus::DefocusMode,
        render::{FilterMode, Quality},
    },
};

/// Frame side in pixels.
const SIDE: usize = 128;
/// Side of a hole in the first corner. The renderer keeps a frame without any hole solid, which would hide a fault.
const HOLE: usize = 4;
/// Distance from the corner that the blur of the hole may reach.
const MARGIN: usize = 32;
/// Largest distance of a solid pixel's alpha from one.
const TOLERANCE: f32 = 0.005;

/// Grey values of a window rim in front of nothing, from a real shot, around the pixel that once had an alpha of 1.5.
const RIM_GREY: [[f32; 9]; 7] = [
    [0.02, 0.00, 0.27, 0.86, 0.88, 0.95, 1.07, 1.18, 1.35],
    [0.00, 0.00, 0.24, 0.94, 1.05, 1.20, 1.00, 1.26, 1.32],
    [0.00, 0.00, 0.40, 0.96, 0.78, 1.07, 1.15, 1.05, 1.58],
    [0.00, 0.00, 0.34, 0.82, 0.99, 1.02, 0.90, 0.94, 1.04],
    [0.00, 0.00, 0.28, 0.54, 0.89, 1.03, 1.15, 1.04, 0.63],
    [0.00, 0.00, 0.14, 0.74, 0.97, 1.12, 0.82, 0.54, 0.92],
    [0.00, 0.00, 0.21, 0.63, 0.93, 0.75, 0.44, 0.74, 1.28],
];
/// Alpha of the same rim.
const RIM_ALPHA: [[f32; 9]; 7] = [
    [0.17, 0.00, 0.34, 0.97, 1.00, 1.00, 1.00, 1.00, 1.00],
    [0.00, 0.00, 0.34, 0.96, 1.00, 1.00, 1.00, 1.00, 1.00],
    [0.00, 0.00, 0.34, 0.97, 1.00, 1.00, 1.00, 1.00, 1.00],
    [0.00, 0.00, 0.33, 0.96, 1.00, 1.00, 1.00, 1.00, 1.00],
    [0.00, 0.00, 0.32, 0.96, 1.00, 1.00, 1.00, 1.00, 1.00],
    [0.00, 0.00, 0.31, 0.95, 1.00, 1.00, 1.00, 1.00, 1.00],
    [0.00, 0.00, 0.31, 0.96, 1.00, 1.00, 1.00, 1.00, 1.00],
];
/// Blur behind the focus of the same rim in pixels.
const RIM_BLUR: [[f32; 9]; 7] = [
    [1.77, 27.94, 2.39, 2.36, 2.35, 2.33, 2.32, 2.31, 2.31],
    [27.94, 27.94, 2.39, 2.36, 2.35, 2.34, 2.32, 2.31, 2.31],
    [27.94, 27.94, 2.39, 2.36, 2.35, 2.33, 2.32, 2.31, 1.45],
    [27.94, 27.94, 2.39, 2.36, 2.35, 2.34, 1.91, 1.43, 1.16],
    [27.94, 27.94, 2.39, 2.36, 2.35, 1.81, 1.53, 1.21, 1.16],
    [27.94, 27.94, 2.39, 2.36, 1.86, 1.53, 1.27, 1.21, 1.20],
    [27.94, 27.94, 2.39, 1.88, 1.55, 1.34, 1.28, 1.25, 1.27],
];

/// A solid grey frame with a hole in its first corner.
fn grey() -> Array3<f32> {
    let mut image = Array3::<f32>::from_elem((SIDE, SIDE, 4), 0.5);
    image.slice_mut(s![.., .., 3]).fill(1.0);
    image.slice_mut(s![..HOLE, ..HOLE, ..]).fill(0.0);
    image
}

/// Accurate render of `image` with the `CoC`s `coc`, none larger than `max_size`.
async fn render(mut image: Array3<f32>, coc: Array2<f32>, max_size: f32, filter: FilterMode) -> Array3<f32> {
    let mut settings = Settings::default();
    settings.render.resolution = UVector2 {
        x: SIDE as u32,
        y: SIDE as u32,
    };
    settings.render.gui = false;
    settings.render.set_quality(Quality::Accurate);
    settings.render.set_farm_quality(Quality::Accurate);
    settings.render.filter.set_mode(filter);
    settings.defocus.set_defocus_mode(DefocusMode::Depth);
    settings.defocus.use_direct_math = true;
    settings.defocus.circle_of_confusion.max_size = max_size;
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    renderer
        .render(settings, image.view_mut(), Some(coc), None)
        .await
        .unwrap();
    image
}

/// Asserts that every pixel away from the hole in the corner is solid.
fn assert_solid(image: &Array3<f32>) {
    for ((y, x), &alpha) in image.slice(s![.., .., 3]).indexed_iter() {
        assert!(
            (y < MARGIN && x < MARGIN) || (alpha - 1.0).abs() < TOLERANCE,
            "alpha {alpha} at ({x},{y})"
        );
    }
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Both surfaces beside an edge have the largest blur, as with a small maximum size. The lens then sees twice as far
/// under the edge, and what continues there once faded out within a single blur.
async fn hardware_edge_between_the_largest_blurs_stays_solid() {
    let coc = Array2::from_shape_fn((SIDE, SIDE), |(_, x)| if x < SIDE / 2 { 8.0 } else { -8.0 });
    assert_solid(&render(grey(), coc, 8.0, FilterMode::Simple).await);
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// A solid pixel between a sharp surface and a hole may have a colour between both, but its alpha is all its own.
async fn hardware_solid_pixel_beside_a_hole_stays_within_one() {
    // The rim goes on to the borders as its outermost pixels.
    let rim = |table: &[[f32; 9]; 7], y: usize, x: usize| {
        table[(y + 3).saturating_sub(SIDE / 2).min(6)][(x + 4).saturating_sub(SIDE / 2).min(8)]
    };
    let coc = Array2::from_shape_fn((SIDE, SIDE), |(y, x)| -rim(&RIM_BLUR, y, x));
    let image = Array3::from_shape_fn((SIDE, SIDE, 4), |(y, x, c)| rim(if c < 3 { &RIM_GREY } else { &RIM_ALPHA }, y, x));
    let output = render(image, coc, 50.0, FilterMode::Simple).await;
    for ((y, x), &alpha) in output.slice(s![.., .., 3]).indexed_iter() {
        assert!(alpha < 1.0 + TOLERANCE, "alpha {alpha} at ({x},{y})");
    }
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Two sheets that lie close together, the nearer one with a `CoC` that grows past 2: there the front layer has taken
/// over from the local one but for a trace. That trace closes the lens with its full colour under a bladed aperture too.
async fn hardware_last_trace_of_the_local_layer_stays_solid() {
    let edge = SIDE / 2;
    let coc = Array2::from_shape_fn((SIDE, SIDE), |(y, x)| {
        if y < edge {
            1.7 + 0.0012 * x as f32
        } else {
            1.95 + 0.0012 * x as f32 + 0.0035 * (y - edge) as f32
        }
    });
    assert_solid(&render(grey(), coc, 8.0, FilterMode::BokehCreator).await);
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// A bright surface with a dark line along the edge that hides the rest of it. Its light is toned down for what goes on
/// behind the edge, but it stays as solid as it is.
async fn hardware_bright_surface_with_a_dark_edge_stays_solid() {
    let edge = SIDE / 2;
    let coc = Array2::from_shape_fn((SIDE, SIDE), |(_, x)| if x < edge { 8.0 } else { -8.0 });
    let mut image = grey();
    image.slice_mut(s![.., edge..edge + 2, ..3]).fill(0.02);
    assert_solid(&render(image, coc, 8.0, FilterMode::Simple).await);
}

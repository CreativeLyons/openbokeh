//! Renders small scenes through the public API that stress very bright values, depth and alpha.
use ndarray::{Array2, Array3, s};
use opendefocus::{
    OpenDefocusRenderer,
    datamodel::{
        IVector4, Settings, UVector2,
        defocus::DefocusMode,
        render::{FilterMode, Quality, RenderSpecs},
    },
};

/// Scene size in pixels.
const WIDTH: usize = 192;
/// Scene height in pixels.
const HEIGHT: usize = 128;
/// Largest blur radius in pixels, and the focus distance of the scenes.
const MAX_RADIUS: f32 = 24.0;
/// Focus distance of the scenes.
const FOCUS: f32 = 4.0;
/// Largest difference between a frame rendered whole and in stripes.
const STRIPE_TOLERANCE: f32 = 1e-5;

/// One scene: premultiplied RGBA and depth per pixel.
struct Scene {
    /// Name for messages.
    name: &'static str,
    /// Colour and depth at a pixel.
    pixel: fn(usize, usize) -> ([f32; 4], f32),
    /// Aperture picture, or the plain disc.
    aperture: bool,
}

/// A checkerboard of two grey levels with squares of `size` pixels.
fn checker(x: usize, y: usize, size: usize) -> f32 {
    if (x / size + y / size).is_multiple_of(2) {
        0.7
    } else {
        0.15
    }
}

/// A foreground bar and a focused block in front of a detailed background.
fn occlusion(x: usize, y: usize) -> ([f32; 4], f32) {
    let level = checker(x, y, 6);
    if (84..104).contains(&x) {
        ([0.8, 0.2, 0.05, 1.0], 2.2)
    } else if (40..150).contains(&x) && (32..96).contains(&y) {
        ([0.1, level, 0.2, 1.0], FOCUS)
    } else {
        ([level, 0.4 * level, 0.1, 1.0], 20.0)
    }
}

/// A floor that runs from the foreground through the focus to the background.
fn focus_ramp(x: usize, y: usize) -> ([f32; 4], f32) {
    let level = checker(x, y, 8);
    ([level, level, 0.3, 1.0], 2.2 + 0.05 * x as f32)
}

/// Bright points in front of and behind the focus on black.
fn hdr_points(x: usize, y: usize) -> ([f32; 4], f32) {
    let depth = if x < WIDTH / 2 { 2.4 } else { 16.0 };
    if x % 48 == 24 && y % 64 == 32 {
        ([400.0, 200.0, 50.0, 1.0], depth)
    } else {
        ([0.0, 0.0, 0.0, 1.0], depth)
    }
}

/// Discs with soft alpha over nothing, in front of, in and behind the focus.
fn alpha_edges(x: usize, y: usize) -> ([f32; 4], f32) {
    let distance = ((x % 64) as f32 - 32.0).hypot(y as f32 - 64.0);
    let alpha = ((24.0 - distance) / 4.0).clamp(0.0, 1.0);
    let color = [0.9 * alpha, 0.5 * alpha, 0.2 * alpha, alpha];
    (color, [2.4, FOCUS, 14.0][x / 64])
}

/// Aperture picture without any symmetry: a disc with a notch in one corner.
fn notched_aperture() -> Array3<f32> {
    Array3::from_shape_fn((33, 33, 4), |(y, x, _)| {
        let inside = (x as f32 - 16.0).hypot(y as f32 - 16.0) <= 15.0;
        f32::from(u8::from(inside && !(x > 19 && y < 11)))
    })
}

/// Region from the row `top` to `bottom`, over the whole width.
fn rows(top: usize, bottom: usize) -> IVector4 {
    IVector4 {
        x: 0,
        y: top as i32,
        z: WIDTH as i32,
        w: bottom as i32,
    }
}

#[tokio::test]
#[ignore = "requires an available hardware GPU"]
/// Every scene stays finite, keeps alpha between 0 and 1, never gets brighter than its brightest pixel, is blurred at
/// all, and is the same rendered whole and in stripes.
async fn hardware_scenes_keep_their_hdr_depth_and_alpha_contracts() {
    let mut settings = Settings::default();
    settings.defocus.set_defocus_mode(DefocusMode::Depth);
    settings.defocus.use_direct_math = true;
    settings.defocus.circle_of_confusion.max_size = MAX_RADIUS;
    settings.defocus.camera_max_size = MAX_RADIUS;
    settings.defocus.size_multiplier = 1.0;
    settings.defocus.proxy_scale = Some(1.0);
    settings.render.set_quality(Quality::Accurate);
    settings.render.set_farm_quality(Quality::Accurate);
    settings.render.resolution = UVector2 {
        x: WIDTH as u32,
        y: HEIGHT as u32,
    };
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    let scene = |name, pixel, aperture| Scene {
        name,
        pixel,
        aperture,
    };
    for scene in [
        scene("occlusion", occlusion, false),
        scene("focus ramp", focus_ramp, false),
        scene("bright points", hdr_points, false),
        scene("bright points, notched aperture", hdr_points, true),
        scene("alpha edges", alpha_edges, false),
    ] {
        let name = scene.name;
        let input = Array3::from_shape_fn((HEIGHT, WIDTH, 4), |(y, x, c)| (scene.pixel)(x, y).0[c]);
        let coc = Array2::from_shape_fn((HEIGHT, WIDTH), |(y, x)| {
            MAX_RADIUS * (1.0 - FOCUS / (scene.pixel)(x, y).1)
        });
        let mut settings = settings.clone();
        let filter = scene.aperture.then(notched_aperture);
        if scene.aperture {
            settings.render.filter.set_mode(FilterMode::Image);
            settings.render.filter.resolution = 33;
        }
        let mut full = input.clone();
        renderer
            .render(
                settings.clone(),
                full.view_mut(),
                Some(coc.clone()),
                filter.clone(),
            )
            .await
            .unwrap();
        let brightest = input.iter().copied().fold(1.0, f32::max);
        let mut change = 0.0_f32;
        for ((_, _, channel), value) in full.indexed_iter() {
            assert!(value.is_finite(), "{name}: {value}");
            let most = if channel == 3 { 1.0 } else { brightest };
            assert!(
                (-1e-5..=most * (1.0 + 1e-5)).contains(value),
                "{name}: channel {channel} is {value}"
            );
        }
        for (before, after) in input.iter().zip(&full) {
            change = change.max((before - after).abs());
        }
        assert!(change > 0.1, "{name}: nothing was blurred");
        for height in [32, 64] {
            for top in (0..HEIGHT).step_by(height) {
                let mut stripe = input.clone();
                renderer
                    .render_stripe(
                        RenderSpecs {
                            full_region: rows(0, HEIGHT),
                            render_region: rows(top, top + height),
                        },
                        settings.clone(),
                        stripe.view_mut(),
                        Some(coc.clone()),
                        filter.clone(),
                    )
                    .await
                    .unwrap();
                let part = s![top..top + height, .., ..];
                for (whole, stripe) in full.slice(part).iter().zip(stripe.slice(part)) {
                    let difference = (whole - stripe).abs();
                    assert!(
                        difference <= STRIPE_TOLERANCE * whole.abs().max(1.0),
                        "{name}: rows from {top} of {height} differ by {difference}"
                    );
                }
            }
        }
    }
}

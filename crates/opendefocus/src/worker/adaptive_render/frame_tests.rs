//! Hardware tests of images that cover a part of the frame, or more than the frame: Nuke hands over the bounding box.
use super::post_tests::settings;
use crate::{
    OpenDefocusRenderer,
    datamodel::{
        IVector4, Settings, UVector2, Vector2,
        render::{FilterMode, Quality, RenderSpecs},
    },
};
use ndarray::{Array3, s};

/// The frame that the lens belongs to, width and height in pixels.
const FRAME: (i32, i32) = (1024, 768);
/// Radius in pixels of every disc.
const RADIUS: f32 = 12.0;
/// Brightness of a lamp of 3 by 3 pixels, whose disc comes out at about one.
const LAMP: f32 = 50.0;
/// Middles of the lamps in the frame, clear of the borders of all boxes.
const LAMPS: [(i32, i32); 4] = [(800, 500), (940, 600), (860, 690), (970, 480)];
/// Images as (left, top, right, bottom) in the frame: starting left of its middle, just left of it, on it and right of
/// it, and larger than the frame.
const BOXES: [(i32, i32, i32, i32); 5] = [
    (200, 100, 1024, 768),
    (500, 380, 1024, 768),
    (512, 384, 1024, 768),
    (700, 420, 1024, 768),
    (-100, -100, 1124, 868),
];
/// Largest difference between a pixel of a box and of the whole frame: one step of 255.
const TOLERANCE: f32 = 1.0 / 255.0;

/// Renders the lamps on an image that covers `area` of the frame and returns the part that every box shares.
async fn render(settings: &Settings, area: (i32, i32, i32, i32)) -> Array3<f32> {
    let (left, top, right, bottom) = area;
    let (width, height) = (right - left, bottom - top);
    let mut image = Array3::zeros((height as usize, width as usize, 4));
    image.slice_mut(s![.., .., 3]).fill(1.0);
    for (x, y) in LAMPS {
        let (x, y) = (x - left, y - top);
        image
            .slice_mut(s![y - 1..=y + 1, x - 1..=x + 1, ..3])
            .fill(LAMP);
    }
    let mut settings = settings.clone();
    settings.render.resolution = UVector2 {
        x: FRAME.0 as u32,
        y: FRAME.1 as u32,
    };
    // Positions count from the corner of the image, so the middle of the frame moves with it.
    settings.render.center = Vector2 {
        x: FRAME.0 as f32 * 0.5 - left as f32,
        y: FRAME.1 as f32 * 0.5 - top as f32,
    };
    let region = IVector4 {
        x: 0,
        y: 0,
        z: width,
        w: height,
    };
    let specs = RenderSpecs {
        full_region: region,
        render_region: region,
    };
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    renderer
        .render_stripe(specs, settings, image.view_mut(), None, None)
        .await
        .unwrap();
    image
        .slice(s![420 - top..FRAME.1 - top, 700 - left..FRAME.0 - left, ..])
        .to_owned()
}

/// Returns the largest difference between two images.
fn difference(a: &Array3<f32>, b: &Array3<f32>) -> f32 {
    (a - b).fold(0.0, |most, value| most.max(value.abs()))
}

#[tokio::test]
#[ignore = "requires an available hardware GPU"]
/// Cat's eye and astigmatism of a lamp belong to its place in the frame, whatever part of the frame the image covers.
async fn hardware_lens_effects_do_not_depend_on_the_bounding_box() {
    let whole_frame = (0, 0, FRAME.0, FRAME.1);
    let mut plain = settings(Quality::Accurate);
    plain.defocus.circle_of_confusion.size = RADIUS;
    let mut catseye = plain.clone();
    catseye.non_uniform.catseye.enable = true;
    catseye.non_uniform.catseye.amount = 0.5;
    let mut along = plain.clone();
    along.non_uniform.astigmatism.enable = true;
    along.non_uniform.astigmatism.amount = 0.5;
    let mut across = along.clone();
    across.non_uniform.astigmatism.amount = -0.5;
    let mut blades = along.clone();
    blades.non_uniform.catseye = catseye.non_uniform.catseye.clone();
    blades.render.filter.set_mode(FilterMode::BokehCreator);
    let without = render(&plain, whole_frame).await;
    for (settings, name) in [
        (catseye, "cat's eye"),
        (along, "astigmatism"),
        (across, "astigmatism, other way"),
        (blades, "both, blades"),
    ] {
        let whole = render(&settings, whole_frame).await;
        assert!(
            difference(&whole, &without) > 0.1,
            "{name} does not show in this scene"
        );
        for area in BOXES {
            let error = difference(&render(&settings, area).await, &whole);
            assert!(error < TOLERANCE, "{name}, image {area:?}: {error}");
        }
    }
}

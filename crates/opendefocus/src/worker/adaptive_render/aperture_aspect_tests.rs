//! Hardware tests that a non-square aperture and a non-square pixel aspect keep their proportions in the bokeh of
//! one highlight, and that lens effects do not depend on the pixel aspect.
use ndarray::Array3;

use crate::{
    OpenDefocusRenderer,
    datamodel::{
        IVector4, Settings, UVector2,
        defocus::DefocusMode,
        render::{FilterMode, Quality, RenderSpecs},
    },
};

/// Side of the square test frame in pixels.
const SIDE: usize = 160;
/// Side of the frame at a pixel aspect other than one, whose CoC is scaled by it: a bokeh that comes near the
/// frame edge has gather footprints clipped there.
const PIXEL_ASPECT_SIDE: usize = 512;
/// Bokeh radius in pixels.
const RADIUS: f32 = 40.0;
/// Value of the single highlight in every colour channel.
const HIGHLIGHT: f32 = 1000.0;
/// Share of the peak above which a pixel belongs to the bokeh.
const EXTENT_THRESHOLD: f32 = 0.05;
/// Pixels a bokeh extent may differ from the aperture proportions.
const ACCURATE_TOLERANCE: f32 = 2.0;
/// Share of the highlight's total that the bokeh may gain or lose.
const ENERGY_TOLERANCE: f32 = 1e-3;

/// Aperture of a test render.
enum Aperture {
    /// Simple disc.
    Simple,
    /// Generated bokeh with this aspect ratio setting.
    Generated(f32),
    /// All-ones image aperture of (width, height) pixels.
    Image(usize, usize),
}

/// Renders one highlight in the centre of a black frame in 2D mode through `aperture` at `pixel_aspect` with
/// `quality`.
async fn bokeh(aperture: &Aperture, pixel_aspect: f32, quality: Quality) -> Array3<f32> {
    bokeh_of(RADIUS, true, aperture, pixel_aspect, quality).await
}

/// `bokeh` with a bokeh radius of `radius` pixels, turned over in front of the focal plane when `turned`.
async fn bokeh_of(
    radius: f32,
    turned: bool,
    aperture: &Aperture,
    pixel_aspect: f32,
    quality: Quality,
) -> Array3<f32> {
    let mut settings = Settings::default();
    settings.defocus.set_defocus_mode(DefocusMode::Twod);
    settings.defocus.circle_of_confusion.size = radius;
    settings.non_uniform.inverse_foreground = turned;
    settings.defocus.circle_of_confusion.pixel_aspect = pixel_aspect;
    let side = if crate::convolve_settings::is_square_pixel_aspect(pixel_aspect) {
        SIDE
    } else {
        PIXEL_ASPECT_SIDE
    };
    settings.render.set_quality(quality);
    settings.render.set_farm_quality(quality);
    let filter = match *aperture {
        Aperture::Simple => None,
        Aperture::Generated(aspect) => {
            settings.render.filter.set_mode(FilterMode::BokehCreator);
            settings.bokeh.aspect_ratio = aspect;
            None
        }
        Aperture::Image(width, height) => {
            settings.render.filter.set_mode(FilterMode::Image);
            Some(Array3::from_elem((height, width, 4), 1.0))
        }
    };
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    let mut image = Array3::from_shape_fn((side, side, 4), |(_, _, c)| f32::from(c == 3));
    image
        .slice_mut(ndarray::s![side / 2, side / 2, ..3])
        .fill(HIGHLIGHT);
    renderer
        .render(settings, image.view_mut(), None, filter)
        .await
        .unwrap();
    image
}

/// Width and height of the green pixels above `EXTENT_THRESHOLD` of the peak, and the green total.
fn extent(image: &Array3<f32>) -> (f32, f32, f32) {
    let green = image.index_axis(ndarray::Axis(2), 1);
    let peak = green.fold(0.0f32, |peak, &value| peak.max(value));
    let (mut low, mut high) = ([usize::MAX; 2], [0; 2]);
    for ((y, x), &value) in green.indexed_iter() {
        if value > EXTENT_THRESHOLD * peak {
            low = [low[0].min(x), low[1].min(y)];
            high = [high[0].max(x), high[1].max(y)];
        }
    }
    let size = |axis: usize| (high[axis] + 1 - low[axis]) as f32;
    (size(0), size(1), green.sum())
}

/// Checks that the bokeh through `aperture` at `pixel_aspect` is `ratio` times as wide as it is tall and keeps the
/// highlight's energy.
async fn check_proportions(aperture: Aperture, pixel_aspect: f32, ratio: f32) {
    let quality = Quality::Accurate;
    let (width, height, total) = extent(&bokeh(&aperture, pixel_aspect, quality).await);
    let error = if ratio < 1.0 {
        width - height * ratio
    } else {
        height - width / ratio
    };
    assert!(
        error.abs() <= ACCURATE_TOLERANCE,
        "{quality:?} pixel aspect {pixel_aspect} ratio {ratio}: {width} x {height}"
    );
    assert!(
        (total / HIGHLIGHT - 1.0).abs() <= ENERGY_TOLERANCE,
        "{quality:?} pixel aspect {pixel_aspect} ratio {ratio}: total {total}"
    );
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// The aspect ratio is the width over the height of a generated bokeh.
async fn hardware_generated_aspect_ratio_squeezes_the_bokeh() {
    for aspect in [0.5, 0.75, 1.0, 1.33, 1.5, 2.0] {
        check_proportions(Aperture::Generated(aspect), 1.0, aspect).await;
    }
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Tall and wide image apertures keep their proportions.
async fn hardware_non_square_image_apertures_keep_their_proportions() {
    check_proportions(Aperture::Image(64, 128), 1.0, 0.5).await;
    check_proportions(Aperture::Image(128, 64), 1.0, 2.0).await;
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// The bokeh is squeezed along the wide axis of the pixels, so it looks round when shown at the pixel aspect: half
/// as wide at a pixel aspect of two, half as tall at one half.
async fn hardware_pixel_aspect_squeezes_the_bokeh() {
    check_proportions(Aperture::Simple, 2.0, 0.5).await;
    check_proportions(Aperture::Simple, 0.5, 2.0).await;
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// The pixel aspect squeezes a non-square aperture further: generated bokeh with an aspect ratio of 0.5 is a quarter
/// as wide as it is tall at a pixel aspect of two, and round at one half.
async fn hardware_pixel_aspect_combines_with_the_aperture_aspect() {
    check_proportions(Aperture::Generated(0.5), 2.0, 0.25).await;
    check_proportions(Aperture::Generated(0.5), 0.5, 1.0).await;
}

/// Share of the light of a small bokeh that may lie elsewhere than in the plain disc.
const RIM_LIGHT: f32 = 0.01;

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// A picture that fills the lens gives the plain disc at every small blur. It was cut off at the rim, so whole pixels came
/// and went as the blur changed, and small blurs jumped in a focus pull.
async fn hardware_small_bokeh_of_a_picture_ends_like_the_disc() {
    for step in 0..24 {
        let radius = 0.8 + 0.3 * step as f32;
        let disc = bokeh_of(radius, false, &Aperture::Simple, 1.0, Quality::Accurate).await;
        let picture = bokeh_of(
            radius,
            false,
            &Aperture::Image(64, 64),
            1.0,
            Quality::Accurate,
        )
        .await;
        let green = |image: &Array3<f32>| image.index_axis(ndarray::Axis(2), 1).to_owned();
        let moved = 0.5 * (green(&disc) - green(&picture)).mapv(f32::abs).sum() / HIGHLIGHT;
        assert!(
            moved <= RIM_LIGHT,
            "radius {radius}: {moved} of the light moved"
        );
    }
}

/// Shown size (width, height) of the frame whose lens effects are compared between pixel aspects.
const SHOWN: [usize; 2] = [960, 540];
/// Shown positions (x, y) of its highlights: the middle, and near the top edge, the right edge and the corner.
const SPOTS: [[usize; 2]; 4] = [[480, 270], [480, 40], [890, 270], [890, 40]];
/// Shown bokeh radius of the highlights, large enough that the steps of the wide pixels along the rim count for little.
const SHOWN_RADIUS: usize = 100;
/// Distance from a highlight up to which its bokeh is compared.
const WINDOW: usize = 110;
/// Share of the light of a bokeh that may lie elsewhere than with square pixels.
const MOVED_LIGHT: f32 = 0.01;

/// Renders the highlights of `SPOTS` with square pixels, or `squeezed` with pixels shown twice as wide, and returns
/// the green channel in pixels of that width. `turn` swaps the axes of the frame, so its pixels are twice as tall.
async fn shown_highlights(squeezed: bool, turn: bool, effect: &dyn Fn(&mut Settings)) -> Vec<f32> {
    let mut settings = Settings::default();
    settings.defocus.set_defocus_mode(DefocusMode::Twod);
    let pixel_aspect = match (squeezed, turn) {
        (false, _) => 1.0,
        (true, false) => 2.0,
        (true, true) => 0.5,
    };
    // The CoC is the size times the pixel aspect.
    settings.defocus.circle_of_confusion.size = SHOWN_RADIUS as f32 / pixel_aspect;
    settings.defocus.circle_of_confusion.pixel_aspect = pixel_aspect;
    settings.render.set_quality(Quality::Accurate);
    settings.render.set_farm_quality(Quality::Accurate);
    effect(&mut settings);
    let step = if squeezed { 2 } else { 1 };
    let (long, short) = (SHOWN[0] / step, SHOWN[1]);
    let shape = if turn {
        (long, short, 4)
    } else {
        (short, long, 4)
    };
    settings.render.resolution = UVector2 {
        x: shape.1 as u32,
        y: shape.0 as u32,
    };
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    let source = Array3::from_shape_fn(shape, |(row, column, c)| {
        let (x, y) = if turn { (row, column) } else { (column, row) };
        if c == 3 {
            1.0
        } else if SPOTS
            .iter()
            .any(|spot| [x * step / 2, y] == [spot[0] / 2, spot[1]])
        {
            HIGHLIGHT
        } else {
            0.0
        }
    });
    // The test reads the windows around the spots, and those are in two bands of columns: nothing else is rendered.
    let mut image = source.clone();
    for [left, right] in [SPOTS[0], SPOTS[2]].map(|[x, _]| [x - WINDOW, (x + WINDOW).min(SHOWN[0])])
    {
        let (left, right, bottom) = (left / step, right / step, SPOTS[0][1] + WINDOW);
        let band = if turn {
            IVector4 {
                x: 0,
                y: left as i32,
                z: bottom as i32,
                w: right as i32,
            }
        } else {
            IVector4 {
                x: left as i32,
                y: 0,
                z: right as i32,
                w: bottom as i32,
            }
        };
        let specs = RenderSpecs {
            full_region: IVector4 {
                x: 0,
                y: 0,
                z: shape.1 as i32,
                w: shape.0 as i32,
            },
            render_region: band,
        };
        let mut rendered = source.clone();
        renderer
            .render_stripe(specs, settings.clone(), rendered.view_mut(), None, None)
            .await
            .unwrap();
        let band = ndarray::s![band.y..band.w, band.x..band.z, ..];
        image.slice_mut(band).assign(&rendered.slice(band));
    }
    let at = |x: usize, y: usize| image[if turn { [x, y, 1] } else { [y, x, 1] }];
    (0..SHOWN[1] * SHOWN[0] / 2)
        .map(|index| {
            let (x, y) = (index % (SHOWN[0] / 2), index / (SHOWN[0] / 2));
            if squeezed {
                at(x, y)
            } else {
                0.5 * (at(2 * x, y) + at(2 * x + 1, y))
            }
        })
        .collect()
}

#[tokio::test]
#[ignore = "requires a hardware GPU"]
/// Lens effects look the same whatever the pixel aspect: the picture of a frame with pixels shown twice as wide or
/// twice as tall is that of the same frame with square pixels. Astigmatism took the pixel aspect twice, which made
/// discs near the top of the frame a fifth too narrow.
async fn hardware_lens_effects_ignore_the_pixel_aspect() {
    let mut beyond = Vec::new();
    for (astigmatism, catseye, blades) in [
        (0.0, 0.0, false),
        (0.5, 0.0, false),
        (1.0, 0.0, false),
        (-0.5, 0.0, false),
        (0.0, 1.0, false),
        (0.5, 0.0, true),
    ] {
        let effect = |settings: &mut Settings| {
            let effects = &mut settings.non_uniform;
            effects.astigmatism.enable = astigmatism != 0.0;
            effects.astigmatism.amount = astigmatism;
            effects.catseye.enable = catseye != 0.0;
            effects.catseye.amount = catseye;
            if blades {
                settings.render.filter.set_mode(FilterMode::BokehCreator);
            }
        };
        for turn in [false, true] {
            let square = shown_highlights(false, turn, &effect).await;
            let squeezed = shown_highlights(true, turn, &effect).await;
            for [spot_x, spot_y] in SPOTS {
                let (mut moved, mut light) = (0.0, 0.0);
                for y in spot_y.saturating_sub(WINDOW)..(spot_y + WINDOW).min(SHOWN[1]) {
                    for x in (spot_x - WINDOW) / 2..((spot_x + WINDOW) / 2).min(SHOWN[0] / 2) {
                        let index = y * (SHOWN[0] / 2) + x;
                        moved += 0.5 * (square[index] - squeezed[index]).abs();
                        light += square[index];
                    }
                }
                if light <= 0.0 || moved > MOVED_LIGHT * light {
                    beyond.push(format!(
                        "astigmatism {astigmatism} catseye {catseye} blades {blades} turned {turn} at {spot_x} \
                         {spot_y}: {moved} of {light}"
                    ));
                }
            }
        }
    }
    assert!(beyond.is_empty(), "{}", beyond.join("\n"));
}

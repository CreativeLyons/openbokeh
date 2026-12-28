//! Tests of the row spans, the CPU path for discs with lens effects, against a sum over all pixels, the plain disc and the
//! walk over the tree. They need no GPU.
use ndarray::{Array2, Array3};

use crate::{
    OpenDefocusRenderer,
    datamodel::{
        Settings, UVector2,
        defocus::DefocusMode,
        render::{FilterMode, Quality},
    },
    runners::cpu::SPANS_IN_TEST,
};

/// Frame size: width and height. The lens changes faster from pixel to pixel in a small frame than in a real one.
const SIZE: (usize, usize) = (480, 320);
/// Largest blur in pixels, well above the one from which sources are taken together.
const RADIUS: f32 = 44.0;
/// An amount of an effect that changes nothing that can be seen.
const NOTHING: f32 = 1.0e-4;

/// The settings of a frame of discs without lens effects.
fn plain() -> Settings {
    let mut settings = Settings::default();
    settings.render.resolution = UVector2 {
        x: SIZE.0 as u32,
        y: SIZE.1 as u32,
    };
    settings.render.center.x = SIZE.0 as f32 * 0.5;
    settings.render.center.y = SIZE.1 as f32 * 0.5;
    settings.render.gui = false;
    settings.render.use_gpu_if_available = false;
    settings.render.filter.mode = FilterMode::Simple.into();
    settings.render.set_quality(Quality::Accurate);
    settings.render.set_farm_quality(Quality::Accurate);
    settings.defocus.set_defocus_mode(DefocusMode::Depth);
    settings.defocus.use_direct_math = true;
    settings.defocus.circle_of_confusion.max_size = RADIUS;
    settings
}

/// [`plain`] with spherical aberration of `amount`.
fn spherical(amount: f32) -> Settings {
    let mut settings = plain();
    settings.non_uniform.spherical_aberration.enable = true;
    settings.non_uniform.spherical_aberration.amount = amount;
    settings
}

/// An opaque picture of dim noise and a few `lights`, always the same. What `depth` has in front is ten times as bright as
/// the rest, so a wrong coverage shows.
fn picture(depth: &Array2<f32>, lights: bool) -> Array3<f32> {
    let mut seed = 1u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    let mut image = Array3::zeros((SIZE.1, SIZE.0, 4));
    for (mut pixel, blur) in image.lanes_mut(ndarray::Axis(2)).into_iter().zip(depth) {
        let light = if next() > 0.999 && lights {
            20.0
        } else {
            0.1 + 0.2 * next()
        };
        let light = if *blur > 0.0 { light * 10.0 } else { light };
        pixel.assign(&ndarray::arr1(&[light, light * 0.7, light * 0.4, 1.0]));
    }
    image
}

/// Renders the [`picture`] of `depth` with its blur on the CPU, with row spans or with the walk over the tree.
async fn render(
    mut settings: Settings,
    depth: &Array2<f32>,
    lights: bool,
    spans: bool,
) -> Array3<f32> {
    SPANS_IN_TEST.set(Some(spans));
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    let mut image = picture(depth, lights);
    renderer
        .render(settings, image.view_mut(), Some(depth.clone()), None)
        .await
        .unwrap();
    SPANS_IN_TEST.set(None);
    assert!(image.iter().all(|value| value.is_finite()));
    image
}

/// How far two pictures are apart: the most, the mean, and the share of the values that differ by more than `limit`.
fn apart(a: &Array3<f32>, b: &Array3<f32>, limit: f32) -> (f32, f32, f32) {
    let (mut most, mut sum, mut off) = (0.0f32, 0.0f32, 0.0f32);
    for (a, b) in a.iter().zip(b) {
        let difference = (a - b).abs();
        most = most.max(difference);
        sum += difference;
        off += f32::from(u8::from(difference > limit));
    }
    (most, sum / a.len() as f32, off / a.len() as f32)
}

/// A blur that is the same everywhere is the mean of the picture under the disc.
#[tokio::test]
async fn row_spans_are_the_sum_over_all_pixels() {
    for radius in [6.0f32, 17.0, RADIUS] {
        let depth = Array2::from_elem((SIZE.1, SIZE.0), -radius);
        let source = picture(&depth, true);
        let got = render(spherical(NOTHING), &depth, true, true).await;
        // Away from the edges, beyond which the picture goes on in its own way.
        let margin = radius as usize + 2;
        let (mut most, mut sum, mut count) = (0.0f32, 0.0f32, 0.0f32);
        for y in (margin..SIZE.1 - margin).step_by(7) {
            for x in (margin..SIZE.0 - margin).step_by(7) {
                let (mut light, mut weights) = (0.0f64, 0.0f64);
                for v in y - margin..=y + margin {
                    for u in x - margin..=x + margin {
                        let away = (u as f32 - x as f32).hypot(v as f32 - y as f32);
                        let weight = f64::from((radius - away + 0.5).clamp(0.0, 1.0));
                        light += weight * f64::from(source[[v, u, 0]]);
                        weights += weight;
                    }
                }
                let off = (got[[y, x, 0]] - (light / weights) as f32).abs();
                most = most.max(off);
                sum += off;
                count += 1.0;
            }
        }
        assert!(
            most < 0.001 && sum / count < 0.0002,
            "radius {radius}: most {most}, mean {}",
            sum / count
        );
    }
}

/// An effect of almost nothing leaves the picture of the plain disc, also at the edge of something in front.
#[tokio::test]
async fn row_spans_without_an_effect_are_the_plain_disc() {
    let depth = Array2::from_shape_fn((SIZE.1, SIZE.0), |(y, x)| {
        // With gaps, as the front opens and closes by how much of the lens it covers.
        let gap = x % 60 < 2 && y > 200;
        if x > 180 && x + y < 560 && !gap {
            (4.0 + 0.3 * (x - 180) as f32).min(RADIUS)
        } else {
            -12.0
        }
    });
    let expected = render(plain(), &depth, false, false).await;
    let mut axial = plain();
    axial.non_uniform.axial_aberration.enable = true;
    axial.non_uniform.axial_aberration.amount = NOTHING;
    // Every effect that fails is listed, not only the first one.
    let mut wrong = Vec::new();
    for (name, settings) in [("spherical", spherical(NOTHING)), ("axial", axial)] {
        let picture = render(settings, &depth, false, true).await;
        let (most, mean, off) = apart(&picture, &expected, 0.003);
        if !(most < 0.02 && mean < 0.0004 && off < 0.0065) {
            wrong.push(format!("{name}: most {most}, mean {mean}, share off {off}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Every effect gives the picture of the walk over the tree, and the plain disc never takes the row spans.
#[tokio::test]
async fn row_spans_agree_with_the_walk_over_the_tree() {
    let depth = Array2::from_shape_fn((SIZE.1, SIZE.0), |(y, x)| {
        if x > 180 && y > 100 && x + y < 520 {
            RADIUS * 0.8
        } else {
            -4.0 - 0.05 * x as f32
        }
    });
    assert_eq!(
        render(plain(), &depth, true, true).await,
        render(plain(), &depth, true, false).await
    );
    let mut wrong = Vec::new();
    for name in [
        "spherical",
        "cat's eye",
        "astigmatism",
        "axial",
        "doors",
        "all",
    ] {
        let on = |effect| name == effect || name == "all";
        let mut settings = if on("spherical") {
            spherical(0.4)
        } else {
            plain()
        };
        let lens = &mut settings.non_uniform;
        lens.catseye.enable = on("cat's eye");
        lens.catseye.amount = 0.5;
        lens.astigmatism.enable = on("astigmatism");
        lens.astigmatism.amount = 0.4;
        lens.axial_aberration.enable = on("axial");
        lens.axial_aberration.amount = 0.4;
        lens.barndoors.enable = on("doors");
        lens.barndoors.amount = 0.7;
        let spans = render(settings.clone(), &depth, true, true).await;
        let walk = render(settings, &depth, true, false).await;
        assert_ne!(spans, walk, "{name} did not take the row spans");
        // Lights and the front are far brighter than the rest, and the lens of this small frame changes fast.
        let (most, mean, off) = apart(&spans, &walk, 0.02);
        if !(most < 0.1 && mean < 0.0016 && off < 0.015) {
            wrong.push(format!("{name}: most {most}, mean {mean}, share off {off}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

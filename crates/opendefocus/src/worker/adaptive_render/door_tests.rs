//! Hardware tests of the barndoors and of the light that a covered lens loses, on the GPU and on the CPU.
use ndarray::{Array2, Array3};

use crate::{
    OpenDefocusRenderer,
    datamodel::{
        Settings, UVector2,
        defocus::DefocusMode,
        render::{FilterMode, Quality},
    },
};

/// Frame size: width and height.
const SIZE: (usize, usize) = (320, 200);
/// Radius of the discs in pixels.
const RADIUS: f32 = 20.0;
/// Column of the light at the left of the frame, and the column and row of the one in its middle.
const LEFT: usize = 40;
const MIDDLE: (usize, usize) = (160, 100);

/// The settings of a frame of far discs without lens effects, on black.
fn plain() -> Settings {
    let mut settings = Settings::default();
    settings.render.resolution = UVector2 {
        x: SIZE.0 as u32,
        y: SIZE.1 as u32,
    };
    settings.render.center.x = SIZE.0 as f32 * 0.5;
    settings.render.center.y = SIZE.1 as f32 * 0.5;
    settings.render.gui = false;
    settings.render.set_quality(Quality::Accurate);
    settings.render.set_farm_quality(Quality::Accurate);
    settings.defocus.set_defocus_mode(DefocusMode::Depth);
    settings.defocus.use_direct_math = true;
    settings.defocus.circle_of_confusion.max_size = RADIUS;
    settings
}

/// [`plain`] with doors that close the outer side of far discs, as the Nuke node sets them, with `sides` for the top,
/// bottom, left and right. `loss` is the part of the blocked light that the colours lose; the alpha loses none.
fn doors(sides: [f32; 4], loss: f32) -> Settings {
    let mut settings = plain();
    let lens = &mut settings.non_uniform;
    lens.barndoors.enable = true;
    lens.barndoors.inverse = true;
    lens.barndoors.amount = 1.0;
    [
        lens.barndoors.top,
        lens.barndoors.bottom,
        lens.barndoors.left,
        lens.barndoors.right,
    ] = sides;
    lens.light_loss = [loss, loss, loss, 0.0];
    settings
}

/// Small lights at the left and in the middle of an opaque black frame.
fn lights() -> Array3<f32> {
    Array3::from_shape_fn((SIZE.1, SIZE.0, 4), |(y, x, channel)| {
        let lit = y.abs_diff(MIDDLE.1) <= 1 && (x.abs_diff(LEFT) <= 1 || x.abs_diff(MIDDLE.0) <= 1);
        if channel == 3 || lit { [100.0, 50.0, 25.0, 1.0][channel] } else { 0.0 }
    })
}

/// Renders [`lights`] on the GPU or on the CPU.
async fn render(settings: Settings, gpu: bool) -> Array3<f32> {
    render_image(settings, gpu, lights(), RADIUS).await
}

/// Renders `image`, which lies behind the focal plane with a blur of `radius`, on the GPU or on the CPU.
async fn render_image(mut settings: Settings, gpu: bool, mut image: Array3<f32>, radius: f32) -> Array3<f32> {
    settings.render.use_gpu_if_available = gpu;
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    let depth = Array2::from_elem((SIZE.1, SIZE.0), -radius);
    renderer
        .render(settings, image.view_mut(), Some(depth), None)
        .await
        .unwrap();
    assert!(image.iter().all(|value| value.is_finite()));
    image
}

/// The mean of the red light around the middle of the disc whose light is in `column`.
fn brightness(image: &Array3<f32>, column: usize) -> f32 {
    image
        .slice(ndarray::s![MIDDLE.1 - 2..=MIDDLE.1 + 2, column - 2..=column + 2, 0])
        .mean()
        .unwrap()
}

/// The first and the last column that the disc of the light in `column` reaches, on its middle row.
fn ends(image: &Array3<f32>, column: usize) -> [usize; 2] {
    let half = brightness(image, column) * 0.5;
    let mut lit = (column - 30..=column + 30).filter(|&x| image[[MIDDLE.1, x, 0]] > half);
    let first = lit.next().unwrap();
    [first, lit.next_back().unwrap()]
}

/// Largest difference between two pictures, as a part of the largest value of the second.
fn difference(a: &Array3<f32>, b: &Array3<f32>) -> f32 {
    let largest = b.iter().fold(0.0f32, |largest, value| largest.max(value.abs()));
    let apart = a.iter().zip(b).fold(0.0f32, |apart, (a, b)| apart.max((a - b).abs()));
    apart / largest
}

/// A door takes the outer side of a far disc at the edge of the frame and leaves its inner side and the middle of the
/// frame alone. A side at 0 cuts nothing.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_barndoors_cut_only_the_sides_that_are_on() {
    for gpu in [true, false] {
        let open = render(plain(), gpu).await;
        let cut = render(doors([100.0; 4], 0.0), gpu).await;
        let (whole, left) = (ends(&open, LEFT), ends(&cut, LEFT));
        // At this place the door reaches three quarters of the way to the half that it takes at the frame edge.
        let taken = left[0] as f32 - whole[0] as f32;
        assert!((taken - 0.75 * RADIUS).abs() < 2.0, "GPU {gpu}: {whole:?} {left:?}");
        assert!(left[1].abs_diff(whole[1]) <= 1, "GPU {gpu}: {whole:?} {left:?}");
        assert_eq!(ends(&cut, MIDDLE.0), ends(&open, MIDDLE.0), "GPU {gpu}");

        for sides in [[0.0; 4], [100.0, 100.0, 0.0, 100.0]] {
            let shut_off = render(doors(sides, 1.0), gpu).await;
            assert_eq!(ends(&shut_off, LEFT), whole, "GPU {gpu}, {sides:?}");
        }
    }
}

/// With the light loss a cut disc is as bright as a whole one, without it brighter. The alpha never changes.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_light_loss_keeps_the_brightness_of_a_cut_disc() {
    let mut catseye = plain();
    catseye.non_uniform.catseye.enable = true;
    catseye.non_uniform.catseye.amount = 0.5;
    for (name, settings, brighter) in [("barndoors", doors([100.0; 4], 0.0), 1.2), ("cat's eye", catseye, 1.03)] {
        for gpu in [true, false] {
            let kept = render(settings.clone(), gpu).await;
            let mut lossy = settings.clone();
            lossy.non_uniform.light_loss = [1.0, 1.0, 1.0, 0.0];
            let lost = render(lossy, gpu).await;
            let ratio = |image: &Array3<f32>| brightness(image, LEFT) / brightness(image, MIDDLE.0);
            assert!(ratio(&kept) > brighter, "{name}, GPU {gpu}: {}", ratio(&kept));
            assert!((ratio(&lost) - 1.0).abs() < 0.05, "{name}, GPU {gpu}: {}", ratio(&lost));
            let alpha = lost.index_axis(ndarray::Axis(2), 3);
            assert!(alpha.iter().all(|value| (value - 1.0).abs() < 1e-3), "{name}, GPU {gpu}");
        }
    }
}

/// The GPU and the CPU cut the same part of a disc and of a bladed aperture.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_barndoors_match_on_gpu_and_cpu() {
    for blades in [false, true] {
        let mut settings = doors([100.0, 60.0, 100.0, 30.0], 1.0);
        if blades {
            settings.render.filter.mode = FilterMode::BokehCreator as i32;
        }
        let gpu = render(settings.clone(), true).await;
        let cpu = render(settings.clone(), false).await;
        let apart = difference(&cpu, &gpu);
        assert!(apart < 2e-3, "blades {blades}: {apart}");
        settings.non_uniform.barndoors.enable = false;
        let open = render(settings, true).await;
        assert!(difference(&open, &gpu) > 0.1, "blades {blades}: the doors cut nothing");
    }
}

/// A wall loses no light however much it is blurred, texture included, and nothing in focus does.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_light_loss_leaves_walls_and_the_focus_alone() {
    // Bricks with a darker joint, a third brighter or darker than their mean.
    let wall = Array3::from_shape_fn((SIZE.1, SIZE.0, 4), |(y, x, channel)| {
        let joint = y % 12 < 2 || (x + y / 12 * 9) % 18 < 2;
        if channel == 3 { 1.0 } else if joint { 0.3 } else { 0.5 }
    });
    for gpu in [true, false] {
        for (name, image, radius) in [("wall", wall.clone(), RADIUS), ("wall in focus", wall.clone(), 0.0), ("lights in focus", lights(), 0.0)] {
            let kept = render_image(doors([100.0; 4], 0.0), gpu, image.clone(), radius).await;
            let lost = render_image(doors([100.0; 4], 1.0), gpu, image, radius).await;
            assert_eq!(kept, lost, "{name}, GPU {gpu}");
        }
    }
}

/// While the focus moves away from a light, its loss comes in without a jump.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_light_loss_comes_in_smoothly() {
    let light = |image: Array3<f32>| -> f32 { image.slice(ndarray::s![.., ..MIDDLE.0 - 30, 0]).sum() };
    let mut last = 1.0;
    for step in 0..=40 {
        let radius = step as f32 * 0.25;
        let part = light(render_image(doors([100.0; 4], 1.0), true, lights(), radius).await)
            / light(render_image(doors([100.0; 4], 0.0), true, lights(), radius).await);
        assert!(part <= last + 2e-3 && part > last - 0.05, "blur {radius}: {last} and then {part}");
        last = part;
    }
    assert!(last < 0.8, "{last} of the light is left");
}

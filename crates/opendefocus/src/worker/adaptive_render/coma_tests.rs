//! Hardware tests of coma: which way the shapes point, their light, agreement of the GPU and the CPU and of a cropped
//! frame with the whole one, and that coma without an amount changes nothing.
use ndarray::{Array2, Array3, s};

use crate::{
    OpenDefocusRenderer,
    datamodel::{
        IVector4, Settings, UVector2,
        defocus::DefocusMode,
        non_uniform::Coma,
        render::{Quality, RenderSpecs},
    },
};

/// Width and height of the frame.
const SIZE: (usize, usize) = (224, 160);
/// Blur radius of the lights in pixels.
const RADIUS: f32 = 14.0;
/// Peak value of a light.
const LIGHT: f32 = 100.0;

/// Coma of `amount` with a wing of `wing`.
fn coma(amount: f32, wing: f32) -> Coma {
    Coma {
        enable: true,
        amount,
        wing,
        color: 1.0,
    }
}

/// Settings of a frame with `coma`, on the GPU unless `on_cpu`.
fn settings(coma: Coma, on_cpu: bool) -> Settings {
    let mut settings = Settings::default();
    settings.render.resolution = UVector2 {
        x: SIZE.0 as u32,
        y: SIZE.1 as u32,
    };
    settings.render.center.x = 0.5 * SIZE.0 as f32;
    settings.render.center.y = 0.5 * SIZE.1 as f32;
    settings.render.gui = false;
    settings.render.use_gpu_if_available = !on_cpu;
    settings.render.set_quality(Quality::Accurate);
    settings.render.set_farm_quality(Quality::Accurate);
    settings.defocus.set_defocus_mode(DefocusMode::Depth);
    settings.defocus.use_direct_math = true;
    settings.defocus.circle_of_confusion.max_size = RADIUS;
    settings.non_uniform.coma = coma;
    settings
}

/// Renders `image` with the circles of confusion `depth`.
async fn render(mut settings: Settings, image: &Array3<f32>, depth: &Array2<f32>) -> Array3<f32> {
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    assert!(settings.render.use_gpu_if_available || renderer.runner.is_cpu());
    let mut image = image.clone();
    renderer
        .render(settings, image.view_mut(), Some(depth.clone()), None)
        .await
        .unwrap();
    image
}

/// A solid black frame with one light of three by three pixels at (`x`, `y`).
fn light_at(x: usize, y: usize) -> Array3<f32> {
    let mut image = Array3::zeros((SIZE.1, SIZE.0, 4));
    image
        .slice_mut(s![y - 1..=y + 1, x - 1..=x + 1, ..3])
        .fill(LIGHT);
    image.slice_mut(s![.., .., 3]).fill(1.0);
    image
}

/// A frame with grain and lights, and its circles of confusion: slopes behind the focus, with a sharp patch and blurred
/// ones in front of it.
fn busy_frame() -> (Array3<f32>, Array2<f32>) {
    let image = Array3::from_shape_fn((SIZE.1, SIZE.0, 4), |(y, x, channel)| {
        if channel == 3 {
            return 1.0;
        }
        let light = if x % 53 == 20 && y % 47 == 17 { 60.0 } else { 0.0 };
        0.1 + light + ((x * 7 + y * 13 + channel * 5) % 31) as f32 / 60.0
    });
    let depth = Array2::from_shape_fn((SIZE.1, SIZE.0), |(y, x)| match (x / 40, y / 40) {
        (1, 1) | (4, 2) => 8.0 + 0.05 * x as f32,
        (3, 0) => 0.0,
        _ => -2.0 - 0.05 * x as f32,
    });
    (image, depth)
}

/// Steps of an 8 bit sRGB picture, as a screen shows it, for a linear value.
fn steps(value: f32) -> f32 {
    255.0 * value.clamp(0.0, 1.0).powf(1.0 / 2.2)
}

/// Sum of the light of `image` in green and its middle.
fn middle(image: &Array3<f32>) -> (f32, f32, f32) {
    let (mut sum, mut across, mut down) = (0.0, 0.0, 0.0);
    for ((y, x), light) in image.index_axis(ndarray::Axis(2), 1).indexed_iter() {
        sum += light;
        across += light * x as f32;
        down += light * y as f32;
    }
    (sum, across / sum, down / sum)
}

#[tokio::test]
#[ignore = "requires an available hardware GPU"]
/// A light keeps its brightness and its place on both sides of the focus, and its shape lies along the line to the middle
/// of the lens: longer than wide, with the tail away from the middle for a positive amount and towards it for a negative.
async fn hardware_coma_keeps_the_light_and_points_to_the_middle() {
    let mut failed = Vec::new();
    for coc in [-RADIUS, RADIUS] {
        let depth = Array2::from_elem((SIZE.1, SIZE.0), coc);
        for (x, y) in [(172, 80), (52, 80), (112, 118), (165, 115)] {
            let light = light_at(x, y);
            let (plain, ..) = middle(&render(settings(coma(0.0, 0.0), false), &light, &depth).await);
            let away = (x as f32 - 0.5 * SIZE.0 as f32, y as f32 - 0.5 * SIZE.1 as f32);
            let far = away.0.hypot(away.1);
            for (amount, wing) in [(0.15, 0.0), (0.6, 0.0), (-0.4, 0.0), (1.0, 1.0)] {
                let picture = render(settings(coma(amount, wing), false), &light, &depth).await;
                let (sum, across, down) = middle(&picture);
                // The third moment along the line has the sign of the longer side.
                let mut tail = 0.0;
                for ((down, across), light) in picture.index_axis(ndarray::Axis(2), 1).indexed_iter() {
                    let place = (across as f32 - x as f32, down as f32 - y as f32);
                    tail += light / sum * ((place.0 * away.0 + place.1 * away.1) / far / RADIUS).powi(3);
                }
                let moved = (across - x as f32, down - y as f32);
                let along = (moved.0 * away.0 + moved.1 * away.1) / far;
                let beside = (moved.1 * away.0 - moved.0 * away.1) / far;
                let name = format!("coc {coc} light {x},{y} amount {amount} wing {wing}");
                println!("{name}: light {:.4}, moved {along:.2} along, {beside:.2} beside, tail {tail:.4}", sum / plain);
                if tail * amount.signum() < 0.005
                    || along.abs() > 0.3
                    || beside.abs() > 0.1
                    || (sum / plain - 1.0).abs() > 0.03
                {
                    failed.push(name);
                }
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

#[tokio::test]
#[ignore = "requires an available hardware GPU"]
/// The CPU draws the same picture as the GPU, near and far, for the egg, the comet, the teardrop and the wing.
async fn hardware_the_cpu_draws_the_same_coma() {
    let (image, depth) = busy_frame();
    let mut failed = Vec::new();
    for (amount, wing) in [(0.0, 0.0), (0.15, 0.0), (1.0, 0.0), (-0.4, 0.0), (1.0, 1.0)] {
        let gpu = render(settings(coma(amount, wing), false), &image, &depth).await;
        let cpu = render(settings(coma(amount, wing), true), &image, &depth).await;
        let apart: Vec<_> = gpu
            .iter()
            .zip(&cpu)
            .map(|(gpu, cpu)| (steps(*gpu) - steps(*cpu)).abs())
            .collect();
        let largest = apart.iter().copied().fold(0.0, f32::max);
        let visible = apart.iter().filter(|apart| **apart > 1.0).count();
        println!("amount {amount} wing {wing}: {largest} steps, {visible} of {} over one", apart.len());
        // A GPU reads between two texels in 256 steps, which tells on the bright lines of the shapes.
        if !(largest <= 2.5) || visible * 1000 > apart.len() {
            failed.push((amount, wing, largest));
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

#[tokio::test]
#[ignore = "requires an available hardware GPU"]
/// Without coloured rims, and with a blur for each colour, the CPU reads only the channel that a walk needs. That draws
/// the same picture as the GPU too, near and far. Without coloured rims but with a blur for each colour the two were 3.04
/// steps apart before that, too.
async fn hardware_the_cpu_draws_the_same_coma_in_each_colour() {
    let (image, depth) = busy_frame();
    let mut failed = Vec::new();
    for (color, axial) in [(0.0, 0.0), (0.0, 0.8), (1.0, 0.8), (1.0, -0.8)] {
        let coloured = |on_cpu| {
            let mut settings = settings(coma(0.6, 0.5), on_cpu);
            settings.non_uniform.coma.color = color;
            settings.non_uniform.axial_aberration.enable = axial != 0.0;
            settings.non_uniform.axial_aberration.amount = axial;
            settings
        };
        let gpu = render(coloured(false), &image, &depth).await;
        let cpu = render(coloured(true), &image, &depth).await;
        let apart: Vec<_> = gpu.iter().zip(&cpu).map(|(gpu, cpu)| (steps(*gpu) - steps(*cpu)).abs()).collect();
        let largest = apart.iter().copied().fold(0.0, f32::max);
        let visible = apart.iter().filter(|apart| **apart > 1.0).count();
        println!("colour {color} axial {axial}: {largest} steps, {visible} of {} over one", apart.len());
        if !(largest <= 3.1) || visible * 1000 > apart.len() {
            failed.push((color, axial, largest, visible));
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

#[tokio::test]
#[ignore = "requires an available hardware GPU"]
/// Cat's eye, barn doors and their light loss cut the shapes of coma, and on the CPU as on the GPU.
async fn hardware_a_covered_lens_cuts_the_same_coma() {
    let (image, depth) = busy_frame();
    let mut failed = Vec::new();
    for (eye, doors, loss) in [(true, false, 0.0), (false, true, 0.0), (false, true, 1.0), (true, true, 1.0)] {
        let covered = |on_cpu| {
            let mut settings = settings(coma(0.6, 0.0), on_cpu);
            let lens = &mut settings.non_uniform;
            lens.catseye.enable = eye;
            lens.catseye.amount = 0.5;
            lens.barndoors.enable = doors;
            lens.barndoors.inverse = true;
            lens.barndoors.amount = 1.0;
            [lens.barndoors.top, lens.barndoors.bottom, lens.barndoors.left, lens.barndoors.right] = [100.0, 60.0, 100.0, 30.0];
            lens.light_loss = [loss, loss, loss, 0.0];
            settings
        };
        let gpu = render(covered(false), &image, &depth).await;
        let cpu = render(covered(true), &image, &depth).await;
        let open = render(settings(coma(0.6, 0.0), false), &image, &depth).await;
        let largest = |other: &Array3<f32>| {
            let apart = gpu.iter().zip(other).map(|(gpu, other)| (steps(*gpu) - steps(*other)).abs());
            apart.fold(0.0, f32::max)
        };
        let (apart, cut) = (largest(&cpu), largest(&open));
        println!("cat's eye {eye} doors {doors} loss {loss}: {apart} steps apart, cut {cut}");
        if !(apart <= 2.5) || !(cut > 5.0) {
            failed.push((eye, doors, loss, apart, cut));
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

#[tokio::test]
#[ignore = "requires an available hardware GPU"]
/// A part of the frame shows the same as the whole one: it is given enough of the picture around it.
async fn hardware_a_part_of_the_frame_shows_the_same_coma() {
    let (image, depth) = busy_frame();
    let settings = settings(coma(0.6, 0.0), false);
    let whole = render(settings.clone(), &image, &depth).await;
    let mut own = settings.clone();
    let renderer = OpenDefocusRenderer::new(&mut own).await.unwrap();
    let mut part = image.clone();
    let everything = IVector4 { x: 0, y: 0, z: SIZE.0 as i32, w: SIZE.1 as i32 };
    let specs = RenderSpecs {
        full_region: everything,
        render_region: IVector4 { x: 150, y: 90, z: 200, w: 140 },
    };
    renderer
        .render_stripe(specs, own, part.view_mut(), Some(depth), None)
        .await
        .unwrap();
    let area = s![90..140, 150..200, ..];
    let largest = whole
        .slice(area)
        .iter()
        .zip(part.slice(area))
        .map(|(whole, part)| (whole - part).abs() / whole.abs().max(0.05))
        .fold(0.0, f32::max);
    assert!(largest < 1.0e-3, "{largest}");
}

/// Half the width of the light of `image` around (`x`, `y`) along the line to the middle of the lens and across it, as
/// standard deviations in pixels, and its sum.
fn spread(image: &Array3<f32>, x: f32, y: f32) -> (f32, f32, f32) {
    let away = (x - 0.5 * SIZE.0 as f32, y - 0.5 * SIZE.1 as f32);
    let far = away.0.hypot(away.1);
    let (sum, middle_x, middle_y) = middle(image);
    let (mut along, mut across) = (0.0, 0.0);
    for ((down, right), light) in image.index_axis(ndarray::Axis(2), 1).indexed_iter() {
        let place = (right as f32 - middle_x, down as f32 - middle_y);
        along += light / sum * ((place.0 * away.0 + place.1 * away.1) / far).powi(2);
        across += light / sum * ((place.1 * away.0 - place.0 * away.1) / far).powi(2);
    }
    (along.sqrt(), across.sqrt(), sum)
}

#[tokio::test]
#[ignore = "requires an available hardware GPU"]
/// The first bit of coma leaves the discs of astigmatism as they are: as long, as wide and as bright, and turned the
/// same way. They were turned by a quarter and several times as long.
async fn hardware_the_first_coma_leaves_astigmatism_as_it_is() {
    let mut failed = Vec::new();
    let (x, y) = (176, 126);
    let light = light_at(x, y);
    for on_cpu in [false, true] {
        for coc in [-RADIUS, RADIUS] {
            let depth = Array2::from_elem((SIZE.1, SIZE.0), coc);
            for amount in [1.0, 0.5, -0.5, -1.0] {
                let mut spreads = Vec::new();
                for start in [0.0, 0.001] {
                    let mut settings = settings(coma(start, 0.0), on_cpu);
                    settings.non_uniform.astigmatism.enable = true;
                    settings.non_uniform.astigmatism.amount = amount;
                    let picture = render(settings, &light, &depth).await;
                    spreads.push(spread(&picture, x as f32, y as f32));
                }
                let (without, with) = (spreads[0], spreads[1]);
                let close = |one: f32, other: f32| (other / one - 1.0).abs() < 0.08;
                let turned = (without.0 > without.1) == (amount > 0.0);
                if !(close(without.0, with.0) && close(without.1, with.1) && close(without.2, with.2) && turned) {
                    failed.push(format!("cpu {on_cpu}, blur {coc}, astigmatism {amount}: {without:?} became {with:?}"));
                }
            }
        }
    }
    assert!(failed.is_empty(), "along, across, light:\n{}", failed.join("\n"));
}

#[tokio::test]
#[ignore = "requires an available hardware GPU"]
/// Coma without an amount, or switched off, renders the picture without it bit for bit, on the GPU and the CPU.
async fn hardware_no_coma_changes_nothing() {
    let (image, depth) = busy_frame();
    for on_cpu in [false, true] {
        let plain = render(settings(Coma::default(), on_cpu), &image, &depth).await;
        let off = Coma { enable: false, ..coma(1.0, 1.0) };
        for coma in [coma(0.0, 1.0), off] {
            assert_eq!(plain, render(settings(coma, on_cpu), &image, &depth).await, "{coma:?}");
        }
    }
}

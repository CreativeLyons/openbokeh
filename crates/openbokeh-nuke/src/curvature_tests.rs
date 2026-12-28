//! Checks field curvature: how the focus bends, that deep pixels are split by the focus of their own place, and the render.
use std::ffi::c_char;
use std::io::Write;
use std::process::{Command, Stdio};

use super::node_tests::{compile, handed, params, pixels};
use super::{Bend, DONE, LENS_BLENDER, Lens, MODE_LENS, OpenBokehBehind, OpenBokehParams, openbokeh_render_deep};

const FOCUS: f32 = 2.0;

/// A picture of `width` by `height` pixels that fills the format, with the focus bent by `amount`.
fn bent(amount: f32, width: i32, height: i32, plain: OpenBokehParams) -> OpenBokehParams {
    let (format_w, format_h) = (width as f32, height as f32);
    OpenBokehParams { field_curvature: amount, format_w, format_h, center_x: format_w / 2.0, center_y: format_h / 2.0, ..plain }
}

/// The blur of every pixel of a wall at `distance`.
fn wall(p: &OpenBokehParams, distance: f32) -> Vec<f32> {
    let full = [0, 0, p.format_w as i32, p.format_h as i32];
    Lens::over(p, full).expect("a lens").radii(&vec![distance; (full[2] * full[3]) as usize], 3)
}

#[test]
fn a_wall_in_focus_goes_soft_towards_the_corners() {
    const SIZE: [i32; 2] = [401, 225];
    // More pixels than one thread takes, so that every thread has to know where it is.
    assert!((SIZE[0] * SIZE[1]) as usize > super::LEAST_DEPTHS);
    for lens_model in [0, LENS_BLENDER] {
        for amount in [1.0, 0.3, -0.3, -1.0] {
            let p = bent(amount, SIZE[0], SIZE[1], params(MODE_LENS, lens_model, FOCUS, 0.0));
            let (lens, blur) = (Lens::new(&p).expect("a lens"), wall(&p, FOCUS));
            let at = |x: i32, y: i32| blur[(y * SIZE[0] + x) as usize];
            let name = format!("lens model {lens_model}, curvature {amount}");
            assert!(at(200, 112).abs() < 1e-3, "{name}: the middle has a blur of {}", at(200, 112));
            // As much closer or farther as the slider says, so the wall lies behind the focus above 0.
            let right = if amount > 0.0 { -amount } else { 1.0 - 1.0 / (1.0 - amount) } * lens.far_scale;
            for (x, y) in [(0, 0), (400, 0), (0, 224), (400, 224)] {
                assert!((at(x, y) / right - 1.0).abs() < 0.02, "{name}: {} in a corner instead of {right}", at(x, y));
            }
            // From the middle to a corner it only grows, without steps.
            let way: Vec<f32> = (0..=112).map(|i| at(200 - i * 200 / 112, 112 - i).abs()).collect();
            assert!(way.windows(2).all(|pair| pair[1] >= pair[0] && pair[1] - pair[0] < 0.03 * right.abs()), "{name}: {way:?}");
        }
    }
}

#[test]
fn a_corner_is_sharp_where_the_bent_focus_lies() {
    for (amount, distance) in [(1.0, FOCUS / 2.0), (-1.0, FOCUS * 2.0)] {
        let p = bent(amount, 200, 100, params(MODE_LENS, 0, FOCUS, 0.0));
        let (blur, flat) = (wall(&p, distance), wall(&OpenBokehParams { field_curvature: 0.0, ..p }, distance));
        assert!(blur[0].abs() < 0.03 * flat[0].abs(), "{} instead of 0, {} when flat", blur[0], flat[0]);
        assert!((blur[50 * 200 + 100] / flat[0] - 1.0).abs() < 1e-3, "the middle changed");
    }
}

#[test]
fn a_part_of_the_picture_bends_like_the_whole() {
    let p = OpenBokehParams { pixel_aspect: 2.0, ..bent(0.7, 90, 60, params(MODE_LENS, 0, FOCUS, 0.4)) };
    let whole = wall(&p, 3.0);
    let part = Lens::over(&p, [31, 17, 83, 49]).expect("a lens");
    for y in 17..49 {
        for x in 31..83 {
            assert_eq!(part.radius_in((y - 17) * 52 + x - 31, 3.0), whole[y * 90 + x], "at {x} {y}");
        }
    }
}

#[test]
fn a_slider_at_0_changes_nothing() {
    let p = bent(0.0, 60, 40, params(MODE_LENS, 0, FOCUS, 0.4));
    let lens = Lens::over(&p, [0, 0, 60, 40]).expect("a lens");
    assert!(lens.bend.is_none());
    for depth in [0.0, 0.3, 1.0, 1.9, 2.0, 2.3, 7.0, f32::INFINITY] {
        assert_eq!(lens.radius_in(3, depth).to_bits(), Lens::new(&p).expect("a lens").radius(depth).to_bits());
    }
}

#[test]
fn deep_pixels_split_by_the_focus_of_their_own_place() {
    const SIZE: i32 = super::node_tests::SIZE;
    let samples = pixels(|at| 6.0 / (0.25 + 5.0 * at));
    for (mode, lens_model, range) in [(MODE_LENS, 0, 0.0), (MODE_LENS, LENS_BLENDER, 0.6), (1, 0, 0.6)] {
        for amount in [0.8, -0.8] {
            let p = bent(amount, SIZE, SIZE, params(mode, lens_model, FOCUS, range));
            let bend = Bend::new(&p, [0, 0, SIZE, SIZE]).expect("a bent focus");
            // The same blur everywhere, with the samples moved instead of the focus.
            let moved: Vec<Vec<[f32; 2]>> = samples
                .iter()
                .enumerate()
                .map(|(pixel, samples)| samples.iter().map(|&[alpha, at]| [alpha, at * bend.at(pixel)]).collect())
                .collect();
            let flat = OpenBokehParams { field_curvature: 0.0, ..p };
            let name = format!("mode {mode}, lens model {lens_model}, curvature {amount}");
            let close = |a: f32, b: f32| (a - b).abs() <= 1e-5 * b.abs();
            for (found, right) in handed(&p, &samples).iter().zip(&handed(&flat, &moved)) {
                assert!(right.pixel.len() > 100, "{name}: hardly split");
                assert_eq!(found.pixel, right.pixel, "{name}: other pixels are split");
                assert!(found.coverage == right.coverage && found.color == right.color && found.back_color == right.back_color, "{name}: other light");
                // The engine gets the true distances.
                assert!(found.depth.iter().zip(&right.depth).enumerate().all(|(at, (&a, &b))| close(a * bend.at(at), b)), "{name}: other fronts");
                let backs = found.back.iter().zip(&right.back).zip(&right.pixel);
                assert!(backs.into_iter().all(|((&a, &b), &at)| close(a * bend.at(at as usize), b)), "{name}: other backs");
            }
            assert!(handed(&p, &samples) != handed(&flat, &samples), "{name}: the bend splits nothing in another way");
        }
    }
}

#[test]
fn the_picked_focus_makes_its_own_place_sharp() {
    const SIZE: [i32; 2] = [96, 54];
    const WALL: f32 = 4.0;
    let points: Vec<[f32; 4]> = [[48, 27], [3, 50], [90, 2]]
        .iter()
        .flat_map(|&[x, y]| [0.0, 1.0, -1.0, 0.5].map(|amount| [x as f32, y as f32, amount, 0.0]))
        // The even blur has no bend, and the next point has one again.
        .chain([[3.0, 50.0, 1.0, 1.0], [3.0, 50.0, 1.0, 0.0]])
        .collect();
    let mut input: Vec<u8> = SIZE.iter().flat_map(|value| value.to_ne_bytes()).chain(WALL.to_ne_bytes()).collect();
    input.extend((points.len() as i32).to_ne_bytes().into_iter().chain(points.iter().flatten().flat_map(|value| value.to_ne_bytes())));
    let mut child = Command::new(compile("node_focus")).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().expect("the program starts");
    child.stdin.take().expect("it reads").write_all(&input).expect("it takes the points");
    let done = child.wait_with_output().expect("it ends");
    assert!(done.status.success(), "{:?}", done.status);
    let picked: Vec<f32> = done.stdout.chunks_exact(4).map(|v| f32::from_ne_bytes([v[0], v[1], v[2], v[3]])).collect();
    assert_eq!(picked.len(), points.len());
    for (&[x, y, amount, even], focus) in points.iter().zip(picked) {
        let name = format!("({x}, {y}), curvature {amount}, even blur {even}: focus {focus}");
        if amount == 0.0 || even == 1.0 {
            assert!((focus - WALL).abs() < 1e-4, "{name}");
            continue;
        }
        let p = bent(amount, SIZE[0], SIZE[1], params(MODE_LENS, 0, focus, 0.0));
        let pixel = (SIZE[1] - 1 - y as i32) * SIZE[0] + x as i32;
        assert!(wall(&p, WALL)[pixel as usize].abs() < 1e-3, "{name} leaves a blur of {}", wall(&p, WALL)[pixel as usize]);
        assert!(x == 48.0 || (focus - WALL).abs() > 0.5, "{name}: the bend is left out");
    }
}

const PICTURE: [i32; 2] = [160, 90];

/// Renders a wall with fine stripes at the focus, from an image with depth or from deep.
fn render(amount: f32, use_gpu: bool, deep: bool) -> Vec<f32> {
    let p = OpenBokehParams { quality: 1, aspect: 1.0, max_size: 100.0, use_gpu: i32::from(use_gpu), f_stop: 0.4, ..params(MODE_LENS, 0, FOCUS, 0.0) };
    let p = bent(amount, PICTURE[0], PICTURE[1], p);
    let count = (PICTURE[0] * PICTURE[1]) as usize;
    let mut image: Vec<f32> = (0..count).flat_map(|at| if at % PICTURE[0] as usize % 4 < 2 { [1.0, 0.5, 0.2, 1.0] } else { [0.0, 0.1, 0.2, 1.0] }).collect();
    let (depth, full) = (vec![FOCUS; count], [0, 0, PICTURE[0], PICTURE[1]]);
    let none = OpenBokehBehind { pixel: [].as_ptr(), depth: [].as_ptr(), front_coverage: [].as_ptr(), color: [].as_ptr(), count: 0 };
    let behind = if deep { std::ptr::from_ref(&none) } else { std::ptr::null() };
    let mut error: [c_char; 512] = [0; 512];
    // SAFETY: the image and the depth cover the area, and there are no surfaces to read.
    let status = unsafe {
        openbokeh_render_deep(
            &p, image.as_mut_ptr(), 4, depth.as_ptr(), behind, full.as_ptr(), full.as_ptr(), std::ptr::null(), 0, 0, 4, None,
            std::ptr::null_mut(), error.as_mut_ptr(), 512,
        )
    };
    assert_eq!(status, DONE);
    image
}

/// How strong the stripes still are around a pixel, from 0 to 1.
fn contrast(image: &[f32], x: i32, y: i32) -> f32 {
    let row = (x - 4..x + 4).map(|x| image[((y * PICTURE[0] + x) * 4) as usize]);
    let (low, high) = row.fold((1.0_f32, 0.0_f32), |(low, high), v| (low.min(v), high.max(v)));
    high - low
}

fn assert_soft_corners(use_gpu: bool) {
    let flat = render(0.0, use_gpu, false);
    assert!((0..PICTURE[1]).all(|y| contrast(&flat, 8, y) == 1.0), "a wall in focus is blurred without curvature");
    for amount in [1.0, -1.0] {
        let image = render(amount, use_gpu, false);
        let [middle, side, corner] = [(80, 45), (8, 45), (8, 4)].map(|(x, y)| contrast(&image, x, y));
        assert!(middle > 0.99 && side < middle && corner < 0.3, "curvature {amount}: {middle} in the middle, {side} at the side, {corner} in the corner");
        let deep = render(amount, use_gpu, true);
        let most = image.iter().zip(&deep).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(most < 2e-3, "curvature {amount}: deep differs by {most}");
    }
}

#[test]
fn a_rendered_wall_has_soft_corners_with_and_without_deep_on_the_cpu() {
    assert_soft_corners(false);
}

#[test]
#[ignore = "requires a hardware GPU"]
fn a_rendered_wall_has_soft_corners_on_the_gpu_as_on_the_cpu() {
    assert_soft_corners(true);
    for (amount, deep) in [(0.6, false), (-0.6, false), (0.6, true), (-0.6, true)] {
        let (cpu, gpu) = (render(amount, false, deep), render(amount, true, deep));
        let most = cpu.iter().zip(&gpu).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(most < 2e-3, "curvature {amount}, deep {deep}: the GPU differs by {most}");
    }
}

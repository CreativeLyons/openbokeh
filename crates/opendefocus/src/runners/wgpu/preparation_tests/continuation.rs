//! Hardware tests for the background continuation behind a defocused foreground.
use ndarray::{Array2, Array3};

use crate::runners::adaptive::CocPolarity;

use super::super::WgpuRunner;

#[tokio::test]
#[ignore = "requires an available hardware GPU"]
/// Hardware check that the continuation behind a thin blurred foreground blends the surfaces on both sides.
async fn hardware_continuation_blends_both_sides_of_a_thin_foreground() {
    let runner = WgpuRunner::new_adaptive()
        .await
        .expect("hardware GPU required");
    let (width, height) = (64usize, 32usize);
    let slat = 28..36;
    // A defocused slat in front of a focused surface that is red on its left and blue on its right.
    let coc = Array2::from_shape_fn(
        (height, width),
        |(_, x)| {
            if slat.contains(&x) { 16.0 } else { 0.0 }
        },
    );
    let source = Array3::from_shape_fn((height, width, 4), |(_, x, channel)| {
        if x < slat.start {
            [1.0, 0.0, 0.0, 1.0][channel]
        } else {
            [0.0, 0.0, 1.0, 1.0][channel]
        }
    });
    let prepared = runner
        .prepare_adaptive_layers(&source, &coc, 16.0, CocPolarity::PositiveForeground)
        .await
        .unwrap();
    let row = height / 2;
    let mut previous_red = f32::INFINITY;
    for x in slat {
        let pixel = prepared.pixels[row * width + x];
        let [red, _, blue, alpha] = pixel.far_rgba;
        assert!(pixel.far_valid > 0.999, "column {x}");
        assert!(
            (red + blue - 1.0).abs() < 1e-4 && (alpha - 1.0).abs() < 1e-4,
            "column {x}"
        );
        assert!(
            red < previous_red,
            "column {x}: the blend must move from left to right"
        );
        previous_red = red;
    }
    let centre = prepared.pixels[row * width + 32].far_rgba;
    assert!(
        centre[0] > 0.25 && centre[2] > 0.25,
        "the slat centre copies one side: {centre:?}"
    );
}

#[tokio::test]
#[ignore = "requires an available hardware GPU"]
/// Hardware check that a slanted line which ends at a wide blurred foreground continues behind it in its own direction
/// instead of as several rays (the chair leg behind the desk in the classroom).
async fn hardware_slanted_line_continues_straight_behind_a_foreground() {
    let runner = WgpuRunner::new_adaptive()
        .await
        .expect("hardware GPU required");
    let (width, height, edge) = (96usize, 80usize, 40usize);
    // Middle of a bright line, 4 px wide and 17 degrees from upright, that runs down into the foreground.
    let line = |y: usize| 36.0 + 0.3 * y as f32;
    let coc = Array2::from_shape_fn((height, width), |(y, _)| if y < edge { -1.0 } else { 17.0 });
    let source = Array3::from_shape_fn((height, width, 4), |(y, x, channel)| {
        let bright = y < edge && (x as f32 - line(y)).abs() <= 2.0;
        [if bright { 1.0 } else { 0.1 }, 0.1, 0.1, 1.0][channel]
    });
    let prepared = runner
        .prepare_adaptive_layers(&source, &coc, 17.0, CocPolarity::PositiveForeground)
        .await
        .unwrap();
    for y in edge + 2..edge + 11 {
        let red = |x: usize| prepared.pixels[y * width + x].far_rgba[0];
        let middle = line(y).round() as usize;
        assert!(red(middle) > 0.6, "row {y}: the line stops, {}", red(middle));
        for x in (0..width).filter(|x| x.abs_diff(middle) > 6) {
            assert!(red(x) < 0.2, "row {y}, column {x}: a ray, {}", red(x));
        }
    }
}

#[tokio::test]
#[ignore = "requires an available hardware GPU"]
/// Hardware check that the straight edge of a surface that lies in front of another one, and shows on both sides of a blurred
/// foreground, runs straight on behind it, at any slope and in a dark picture as in a bright one. Continued from the nearest side alone, the two sides met in a hard seam half way (the ruler and the mat in
/// the clock shot).
async fn hardware_edge_seen_on_both_sides_runs_straight_behind_a_foreground() {
    let runner = WgpuRunner::new_adaptive()
        .await
        .expect("hardware GPU required");
    let (width, height, from, to) = (240usize, 140usize, 48usize, 92usize);
    let cases = [0.0f32, 0.45, 1.0, 1.3].map(|slope| (slope, 1.0f32)).into_iter().chain([(1.0, 0.125), (1.0, 8.0)]);
    for (slope, brightness) in cases {
        let edge = |y: usize| 120.0 + slope * (y as f32 - 69.5);
        let coc = Array2::from_shape_fn((height, width), |(y, x)| match (from..to).contains(&y) {
            true => 40.0,
            false if (x as f32) < edge(y) => -1.0,
            false => -2.5,
        });
        let source = Array3::from_shape_fn((height, width, 4), |(y, x, channel)| match channel {
            3 => 1.0,
            _ if (x as f32) < edge(y) => brightness,
            _ => 0.05 * brightness,
        });
        let prepared = runner
            .prepare_adaptive_layers(&source, &coc, 40.0, CocPolarity::PositiveForeground)
            .await
            .unwrap();
        // Close to a visible side, what shows there counts more.
        for y in from + 12..to - 12 {
            for x in 40..200 {
                let off = x as f32 - edge(y);
                if off.abs() < 6.0 { continue; }
                let light = prepared.pixels[y * width + x].far_rgba[0] / brightness;
                let expected = if off < 0.0 { 1.0 } else { 0.05 };
                assert!((light - expected).abs() < 0.2, "slope {slope}, brightness {brightness}, {x},{y}: {light}, {off} from the edge");
            }
        }
    }
}

#[tokio::test]
#[ignore = "requires an available hardware GPU"]
/// Hardware check that an edge which is only just found on both sides of a blurred foreground fades in behind it as it
/// gets clearer. Only the pixels around a scout that found the edge look for it, and none of them may switch it on at
/// once: that blinked while the focus moved.
async fn hardware_edge_that_is_only_just_found_fades_in_behind_a_foreground() {
    let runner = WgpuRunner::new_adaptive()
        .await
        .expect("hardware GPU required");
    let (width, height, from, to) = (240usize, 140usize, 48usize, 92usize);
    let edge = |y: usize| 120.0 + 0.45 * (y as f32 - 69.5);
    let source = Array3::from_shape_fn((height, width, 4), |(y, x, channel)| match channel {
        3 => 1.0,
        _ if (x as f32) < edge(y) => 1.0,
        _ => 0.05,
    });
    let mut last: Option<Vec<f32>> = None;
    let (mut first, mut most) = (Vec::new(), 0.0f32);
    for frame in 0..=30 {
        let step = 0.45 + 0.01 * frame as f32;
        let coc = Array2::from_shape_fn((height, width), |(y, x)| match (from..to).contains(&y) {
            true => 40.0,
            false if (x as f32) < edge(y) => -1.0,
            false => -1.0 - step,
        });
        let prepared = runner
            .prepare_adaptive_layers(&source, &coc, 40.0, CocPolarity::PositiveForeground)
            .await
            .unwrap();
        let light: Vec<f32> = (from..to)
            .flat_map(|y| (40..200).map(move |x| y * width + x))
            .map(|index| prepared.pixels[index].far_rgba[0])
            .collect();
        if let Some(last) = &last {
            let change = light.iter().zip(last).map(|(now, then)| (now - then).abs()).fold(0.0, f32::max);
            assert!(change < 0.2, "a step in depth of {step}: a pixel changes by {change} at once");
        } else {
            first.clone_from(&light);
        }
        most = light.iter().zip(&first).map(|(now, then)| (now - then).abs()).fold(most, f32::max);
        last = Some(light);
    }
    assert!(most > 0.4, "the edge was never joined, the most that changed is {most}");
}

#[tokio::test]
#[ignore = "requires an available hardware GPU"]
/// Hardware check that a line one pixel wide, which shows on both sides of a blurred foreground, runs on behind it on every
/// row and in every column. The CPU works out every second pixel first, and a line between those came and went as the focus
/// moved (the clock shot).
async fn hardware_line_of_one_pixel_runs_on_behind_a_foreground_wherever_it_lies() {
    let runner = WgpuRunner::new_adaptive()
        .await
        .expect("hardware GPU required");
    let (size, front) = (96usize, 36..60usize);
    for is_upright in [false, true] {
        let mut lights = Vec::new();
        for line in 40..48 {
            // Along the line, and across it.
            let along = |y: usize, x: usize| if is_upright { (y, x) } else { (x, y) };
            let coc = Array2::from_shape_fn((size, size), |(y, x)| {
                if front.contains(&along(y, x).0) { 24.0 } else { -4.0 }
            });
            let source = Array3::from_shape_fn((size, size, 4), |(y, x, channel)| {
                let (at, across) = along(y, x);
                [if across == line && !front.contains(&at) { 1.0 } else { 0.05 }, 0.05, 0.05, 1.0][channel]
            });
            let prepared = runner
                .prepare_adaptive_layers(&source, &coc, 24.0, CocPolarity::PositiveForeground)
                .await
                .unwrap();
            // All light of the line in the middle of what hides it.
            let light: f32 = (front.start + 6..front.end - 6)
                .flat_map(|at| (line - 4..=line + 4).map(move |across| (at, across)))
                .map(|(at, across)| {
                    let (y, x) = along(at, across);
                    prepared.pixels[y * size + x].far_rgba[0] - 0.05
                })
                .sum();
            lights.push(light);
        }
        let (least, most) = lights.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        assert!(least > 0.8 * most && most > 0.0, "upright {is_upright}: the line fades with its place, {lights:?}");
    }
}

#[tokio::test]
#[ignore = "requires an available hardware GPU"]
/// Hardware check that such an edge also runs straight on behind a slanted foreground, right from its border and when the surfaces
/// behind it are blurred themselves. Past a blur of 10 pixels the nearest colours took over and dented the edge of the ruler in a
/// focus pull of the clock shot, and beside the border single pixels that found no edge drew barbs across it.
async fn hardware_blurred_edge_runs_straight_behind_a_slanted_foreground() {
    let runner = WgpuRunner::new_adaptive()
        .await
        .expect("hardware GPU required");
    let (width, height) = (320usize, 260usize);
    // How far a pixel lies inside the foreground, a bar 48 pixels wide that rises to the right.
    let depth = |x: usize, y: usize| 24.0 - ((y as f32 - 129.5) * 0.92 + (x as f32 - 159.5) * 0.39).abs();
    let edge = |y: usize| 159.5 - 0.99 * (y as f32 - 129.5);
    for blur in [1.0f32, 14.0, 24.0, 34.0] {
        let coc = Array2::from_shape_fn((height, width), |(y, x)| match depth(x, y) > 0.0 {
            true => 110.0,
            false if (x as f32) < edge(y) => -blur,
            false => -blur - 1.5,
        });
        let source = Array3::from_shape_fn((height, width, 4), |(y, x, channel)| match channel {
            3 => 1.0,
            _ if (x as f32) < edge(y) => 1.0,
            _ => 0.05,
        });
        let prepared = runner
            .prepare_adaptive_layers(&source, &coc, 110.0, CocPolarity::PositiveForeground)
            .await
            .unwrap();
        for y in 90..170 {
            for x in 80..240 {
                let off = x as f32 - edge(y);
                if depth(x, y) < 1.5 || off.abs() < 8.0 { continue; }
                let light = prepared.pixels[y * width + x].far_rgba[0];
                let expected = if off < 0.0 { 1.0 } else { 0.05 };
                assert!((light - expected).abs() < 0.25, "blur {blur}, {x},{y}: {light}, {off} from the edge, {} deep", depth(x, y));
            }
        }
    }
}

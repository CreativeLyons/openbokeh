//! Checks the test views: that their dots never move, that they are what a render of the same points gives, and the node.
use std::ffi::c_char;
use std::process::Command;

use super::dot_grid::{OpenBokehGrid, Plane, Sources, openbokeh_dot_grid};
use super::node_tests::{compile, params};
use super::{DONE, FAILED, MODE_LENS, MODE_UNIFORM, OpenBokehParams, openbokeh_render};

const WIDTH: i32 = 640;
const HEIGHT: i32 = 360;
const GRID: OpenBokehGrid = OpenBokehGrid {
    flat: 0,
    lines: 1,
    boost: 0.0,
    boost_edges: 1.0,
    boost_threshold: 0.7,
    boost_width: 2.0 / WIDTH as f32,
    boost_height: 2.0 / HEIGHT as f32,
};

/// A lens with a blur of `radius` pixels for what is infinitely far.
fn lens(radius: f32) -> OpenBokehParams {
    let plain = params(MODE_LENS, 0, 5.0, 0.0);
    let (width, height) = (WIDTH as f32, HEIGHT as f32);
    let far = OpenBokehParams { format_w: width, format_h: height, center_x: 0.5 * width, center_y: 0.5 * height, quality: 1, alpha_channel: 3, lateral_smooth: 1.0, light_loss: 1.0, blades: 6, aspect: 1.0, max_size: 1e4, ..plain };
    let now = super::Lens::new(&far).expect("a lens").radius(0.0).abs();
    OpenBokehParams { f_stop: far.f_stop * now / radius, ..far }
}

/// The view of the part from the corner (`left`, `top`) to (`right`, `bottom`).
fn view(p: &OpenBokehParams, grid: &OpenBokehGrid, [left, top, right, bottom]: [i32; 4]) -> Vec<f32> {
    let mut image = vec![0.0; ((right - left) * (bottom - top) * 4) as usize];
    let mut error = [0 as c_char; 256];
    // SAFETY: the image has the size of the part, and there is no filter.
    let status = unsafe { openbokeh_dot_grid(p, grid, image.as_mut_ptr(), [left, top, right, bottom].as_ptr(), std::ptr::null(), 0, 0, 4, error.as_mut_ptr(), 256) };
    // SAFETY: the message ends with a zero.
    assert_eq!(status, DONE, "{:?} for {p:?}", unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) });
    image
}

const WHOLE: [i32; 4] = [0, 0, WIDTH, HEIGHT];

#[test]
fn the_grid_never_moves() {
    for (mode, flat) in [(MODE_LENS, false), (MODE_LENS, true), (MODE_UNIFORM, false)] {
        let sources = |radius: f32, field_curvature: f32, with_lines: bool| {
            let p = OpenBokehParams { mode, size: radius, max_size: if mode == MODE_UNIFORM { radius } else { 5e3 }, field_curvature, ..lens(radius) };
            Plane::new(&p, flat).expect("a plane").sources(with_lines)
        };
        let places = |dots: &[opendefocus::GridPoint]| dots.iter().map(|dot| dot.place).collect::<Vec<_>>();
        let first = places(&sources(1.0, 0.0, false).dots);
        assert_eq!(first.iter().filter(|place| **place == [320.0, 180.0]).count(), 1, "mode {mode}, flat {flat}: no dot in the centre");
        assert_eq!(first.len(), if flat { 91 } else { 63 }, "mode {mode}, flat {flat}");
        for radius in [1.0, 12.0, 35.0, 100.0, 400.0] {
            for field_curvature in [0.0, 1.0, -1.0] {
                for with_lines in [false, true] {
                    let name = format!("mode {mode}, flat {flat}, lines {with_lines}, curvature {field_curvature}, radius {radius}");
                    let Sources { dots, lines } = sources(radius, field_curvature, with_lines);
                    assert_eq!(places(&dots), first, "{name}");
                    assert_eq!(lines.is_empty(), flat || !with_lines, "{name}");
                    // The size is that of the lens, however large.
                    let largest = dots.iter().map(|dot| dot.coc.abs()).fold(0.0, f32::max);
                    let wanted = if flat || mode == MODE_UNIFORM { radius } else { radius * 6.0 / 7.0 };
                    assert!(field_curvature != 0.0 || (largest / wanted - 1.0).abs() < 0.01, "{name}: {largest} pixels");
                }
            }
        }
    }
}

/// The views hold every lens effect where a render does.
#[test]
fn effects_past_their_limits_act_like_the_limit() {
    let effects: [(&str, f32, fn(&mut OpenBokehParams) -> &mut f32); 7] = [
        ("cat's eye", 2.0, |p| &mut p.catseye),
        ("barn doors", 2.0, |p| &mut p.barndoors),
        ("spherical", 1.0, |p| &mut p.spherical),
        ("astigmatism", 1.0, |p| &mut p.astigmatism),
        ("axial", 3.0, |p| &mut p.axial),
        ("coma", 3.0, |p| &mut p.coma),
        ("lateral", 0.05, |p| &mut p.lateral),
    ];
    for (name, limit, field) in effects {
        let at = |value: f32| {
            let mut p = OpenBokehParams { barndoors_top: 1.0, barndoors_left: 1.0, ..lens(12.0) };
            *field(&mut p) = value;
            view(&p, &GRID, [0, 0, WIDTH / 2, HEIGHT / 2])
        };
        for sign in [1.0, -1.0] {
            assert!(at(sign * limit) == at(sign * limit * 10.0), "{name} at {}", sign * limit * 10.0);
        }
    }
}

#[test]
fn the_plane_goes_evenly_from_far_to_near() {
    let Sources { dots, .. } = Plane::new(&lens(10.0), false).expect("a plane").sources(true);
    let mut rows: Vec<[f32; 2]> = dots.iter().map(|dot| [dot.place[1], dot.coc]).collect();
    rows.sort_by(|a, b| a[0].total_cmp(&b[0]));
    rows.dedup();
    assert_eq!(rows.len(), 7);
    assert!(rows[3][1].abs() < 1e-3, "the middle row has a blur of {}", rows[3][1]);
    for pair in rows.windows(2) {
        // From behind the focus at the top to in front of it at the bottom, by as much for each pixel.
        let step = (pair[1][1] - pair[0][1]) / (pair[1][0] - pair[0][0]);
        assert!((step - 10.0 / 180.0).abs() < 1e-3, "{rows:?}");
    }
    for (mode, flat) in [(MODE_LENS, true), (MODE_UNIFORM, false)] {
        let p = OpenBokehParams { mode, size: 12.0, ..lens(12.0) };
        let Sources { dots, .. } = Plane::new(&p, flat).expect("a plane").sources(true);
        assert!(dots.iter().all(|dot| (dot.coc.abs() - 12.0).abs() < 1e-2), "mode {mode}: {:?}", dots[0]);
    }
}

#[test]
fn every_disc_is_whole_at_a_normal_blur() {
    // Of the light: nothing next to the edge of the picture.
    for (width, height, pixel_aspect) in [(640, 360, 1.0), (320, 360, 2.0), (640, 180, 0.5), (300, 500, 1.0)] {
        for flat in [0, 1] {
            let radius = 0.05 * height as f32 / f32::min(pixel_aspect, 1.0);
            let radius = if flat == 1 { radius } else { 0.6 * radius };
            let p = OpenBokehParams { format_w: width as f32, format_h: height as f32, center_x: 0.5 * width as f32, center_y: 0.5 * height as f32, pixel_aspect, max_size: 5e3, ..lens(radius) };
            let image = view(&p, &OpenBokehGrid { flat, lines: 0, ..GRID }, [0, 0, width, height]);
            let edge = image.chunks_exact(4).enumerate().filter(|(at, _)| {
                let (x, y) = (*at as i32 % width, *at as i32 / width);
                x.min(y).min(width - 1 - x).min(height - 1 - y) < 1
            });
            let most = edge.flat_map(|(_, pixel)| pixel[..3].to_vec()).fold(0.0_f32, |most, light| most.max(light.abs()));
            assert!(most < 0.002, "{width} x {height}, aspect {pixel_aspect}, flat {flat}: {most} at the edge");
        }
    }
}

/// Points as wide and as bright as in the view, with opaque black around them.
fn points(dots: &[opendefocus::GridPoint], open: f32) -> Vec<f32> {
    let width = (4.0 * HEIGHT as f32 / 1080.0).max(1.0);
    let part = |at: i32| (0.5 * width + 0.5 - at.abs() as f32).clamp(0.0, 1.0);
    let mut image = vec![0.0; (WIDTH * HEIGHT * 4) as usize];
    for dot in dots {
        for (dx, dy) in (-1..=1).flat_map(|dx| (-1..=1).map(move |dy| (dx, dy))) {
            let (x, y) = (dot.place[0] as i32 + dx, dot.place[1] as i32 + dy);
            if (0..WIDTH).contains(&x) && (0..HEIGHT).contains(&y) {
                let light = part(dx) * part(dy) * (0.3 * open * dot.coc.powi(2) / width.powi(2)).max(0.3);
                image[((y * WIDTH + x) * 4) as usize..][..3].iter_mut().for_each(|to| *to += light);
            }
        }
    }
    image.chunks_exact_mut(4).for_each(|pixel| pixel[3] = 1.0);
    image
}

/// Blurs `image` with the normal render.
fn render(p: &OpenBokehParams, image: &mut [f32], depth: &[f32]) {
    let mut error = [0 as c_char; 256];
    // SAFETY: the image and the depth have the size of the picture, and there is no filter.
    let status = unsafe {
        openbokeh_render(p, image.as_mut_ptr(), 4, depth.as_ptr(), WHOLE.as_ptr(), WHOLE.as_ptr(), std::ptr::null(), 0, 0, 4, None, std::ptr::null_mut(), error.as_mut_ptr(), 256)
    };
    // SAFETY: the message ends with a zero.
    assert_eq!(status, DONE, "{:?}", unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) });
}

/// Discs far larger than their distance from each other, so that the light of many adds up, as in a real render.
fn overlapping_discs_add_up(use_gpu: i32) {
    for radius in [40.0, 90.0] {
        let p = OpenBokehParams { mode: MODE_UNIFORM, size: radius, max_size: radius, use_gpu, ..lens(radius) };
        let dots = Plane::new(&p, true).expect("a plane").sources(false).dots;
        let mine = view(&p, &OpenBokehGrid { flat: 1, ..GRID }, WHOLE);
        let mut real = points(&dots, std::f32::consts::PI);
        render(&p, &mut real, &vec![1.0; (WIDTH * HEIGHT) as usize]);
        let most = mine.iter().copied().fold(0.0, f32::max);
        assert!(most > 0.6, "radius {radius}: nothing adds up to more than {most}");
        for (at, (a, b)) in mine.chunks_exact(4).zip(real.chunks_exact(4)).enumerate() {
            let (x, y) = (at as i32 % WIDTH, at as i32 / WIDTH);
            assert!((a[0] - b[0]).abs() < 0.03 * most, "radius {radius}: {} instead of {} at {x} {y}", a[0], b[0]);
        }
    }
}

#[test]
fn overlapping_discs_add_up_on_the_cpu() {
    overlapping_discs_add_up(0);
}

#[test]
#[ignore = "requires a hardware GPU"]
fn overlapping_discs_add_up_on_the_gpu() {
    overlapping_discs_add_up(1);
}

/// Lenses to compare with a render.
fn lenses(use_gpu: i32) -> Vec<(&'static str, OpenBokehParams)> {
    let p = OpenBokehParams { use_gpu, ..lens(14.0) };
    vec![
        ("plain", p),
        ("cat's eye", OpenBokehParams { catseye: 0.7, ..p }),
        ("blades", OpenBokehParams { kernel: 1, ..p }),
        ("astigmatism", OpenBokehParams { astigmatism: 0.6, ..p }),
        ("spherical", OpenBokehParams { spherical: 0.6, ..p }),
        ("axial", OpenBokehParams { axial: 0.7, ..p }),
        ("lateral", OpenBokehParams { lateral: 0.01, lateral_own: 0, ..p }),
        ("barn doors", OpenBokehParams { barndoors: 0.8, barndoors_top: 1.0, barndoors_left: 0.6, ..p }),
        ("coma", OpenBokehParams { coma: 0.6, ..p }),
        ("coma with wing and colour", OpenBokehParams { coma: -0.8, coma_wing: 0.6, coma_color: 0.8, catseye: 0.3, ..p }),
        ("uniform", OpenBokehParams { mode: MODE_UNIFORM, size: 14.0, max_size: 14.0, kernel: 1, catseye: 0.5, axial: 0.4, ..p }),
    ]
}

/// Compares the shape of the discs with that of a real render of points at the same places. Every disc has its own light in
/// the view, so each is compared with as much light.
fn matches_a_render(use_gpu: i32) {
    for (name, p) in lenses(use_gpu) {
        let grid = OpenBokehGrid { lines: 0, ..GRID };
        let dots = Plane::new(&p, false).expect("a plane").sources(false).dots;
        let drawn = view(&p, &grid, WHOLE);
        // The same points on a plane at the same distances.
        let mut image = points(&dots, 1.0);
        let depth: Vec<f32> = (0..WIDTH * HEIGHT)
            .map(|pixel| 5.0 / (1.0 + ((pixel / WIDTH) as f32 - 180.0) / 180.0).max(1e-5))
            .collect();
        render(&p, &mut image, &depth);
        let mut compared = 0;
        for dot in dots.iter().filter(|dot| dot.coc.abs() > 4.0) {
            let reach = dot.coc.abs() as i32 + 3;
            let (x, y) = (dot.place[0] as i32, dot.place[1] as i32);
            if x < reach || y < reach || x + reach >= WIDTH || y + reach >= HEIGHT {
                continue;
            }
            let values = |from: &[f32]| -> Vec<f32> {
                (y - reach..=y + reach).flat_map(|y| (x - reach..=x + reach).map(move |x| ((y * WIDTH + x) * 4) as usize)).flat_map(|at| from[at..at + 3].to_vec()).collect()
            };
            let (real, mine) = (values(&image), values(&drawn));
            let (all_real, all_mine) = (real.iter().sum::<f32>(), mine.iter().sum::<f32>());
            let off: f32 = real.iter().zip(&mine).map(|(a, b)| (a / all_real - b / all_mine).abs()).sum();
            assert!(off < 0.06, "{name}: {off} of the light of {dot:?} is elsewhere");
            compared += 1;
        }
        assert!(compared > 20, "{name}: only {compared} discs");
    }
}

#[test]
fn the_view_matches_a_render_on_the_cpu() {
    matches_a_render(0);
}

#[test]
#[ignore = "requires a hardware GPU"]
fn the_view_matches_a_render_on_the_gpu() {
    matches_a_render(1);
}

#[test]
fn a_part_of_the_view_is_the_same_as_the_whole() {
    for radius in [14.0, 80.0] {
        let p = OpenBokehParams { catseye: 0.5, axial: 0.5, lateral: 0.01, ..lens(radius) };
        let (whole, [left, top, right, bottom]) = (view(&p, &GRID, WHOLE), [70, 40, 331, 207]);
        let part = view(&p, &GRID, [left, top, right, bottom]);
        for (at, value) in part.iter().enumerate() {
            let (pixel, c) = (at as i32 / 4, at % 4);
            let from = ((top + pixel / (right - left)) * WIDTH + left + pixel % (right - left)) * 4;
            assert!((value - whole[from as usize + c]).abs() < 0.004, "radius {radius}: {value} instead of {}", whole[from as usize + c]);
        }
    }
}

#[test]
fn a_highlight_boost_brightens_the_discs_away_from_the_centre() {
    let p = OpenBokehParams { mode: MODE_UNIFORM, size: 14.0, max_size: 14.0, ..lens(14.0) };
    let dotted = OpenBokehGrid { flat: 1, ..GRID };
    let (plain, boosted) = (view(&p, &dotted, WHOLE), view(&p, &OpenBokehGrid { boost: 1.0, ..dotted }, WHOLE));
    let at = |image: &[f32], x: f32, y: f32| image[((y * WIDTH as f32 + x) * 4.0) as usize];
    let dots = Plane::new(&p, true).expect("a plane").sources(false).dots;
    let gain = |dot: &opendefocus::GridPoint| at(&boosted, dot.place[0], dot.place[1]) / at(&plain, dot.place[0], dot.place[1]);
    let (centre, corner) = (&dots[dots.len() / 2], &dots[dots.len() - 1]);
    assert!((gain(centre) - 1.0).abs() < 1e-3 && gain(corner) > 1.5, "{} and {}", gain(centre), gain(corner));
}

#[test]
fn a_filter_that_is_missing_is_reported() {
    let p = OpenBokehParams { kernel: 2, ..lens(14.0) };
    let (mut image, mut error) = (vec![0.0; (WIDTH * HEIGHT * 4) as usize], [0 as c_char; 256]);
    // SAFETY: the image has the size of the picture.
    let status = unsafe { openbokeh_dot_grid(&p, &GRID, image.as_mut_ptr(), WHOLE.as_ptr(), std::ptr::null(), 0, 0, 4, error.as_mut_ptr(), 256) };
    assert!(status == FAILED && error[0] != 0);
}

#[test]
fn the_node_draws_the_grid_without_an_input() {
    let done = Command::new(compile("node_grid")).output().expect("the program starts");
    assert!(done.status.success(), "{}", String::from_utf8_lossy(&done.stderr));
}

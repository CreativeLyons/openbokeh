//! Checks how the node's own C++ code splits deep pixels into surfaces, without Nuke. The engine's [`Lens`] says what is right.
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use super::{LENS_BLENDER, Lens, MODE_LENS, OpenBokehParams};

pub(super) const SIZE: i32 = 48;
/// Channels of a picture, and values of a deep sample.
const CHANNELS: usize = 4;

/// Compiles `name` in `tests`, a C++ program that holds the node.
pub(super) fn compile(name: &str) -> PathBuf {
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out = PathBuf::from(env!("OUT_DIR")).join(name);
    let done = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
        .args(["-std=c++17", "-O1", "-fno-access-control", "-pthread", "-I"])
        .arg(here.join("tests/stub"))
        .arg(here.join("tests").join(name).with_extension("cpp"))
        .arg("-o")
        .arg(&out)
        .output()
        .expect("a C++ compiler");
    assert!(done.status.success(), "{}", String::from_utf8_lossy(&done.stderr));
    out
}

/// Compiles `tests/node_split.cpp` once.
fn program() -> &'static PathBuf {
    static PROGRAM: OnceLock<PathBuf> = OnceLock::new();
    PROGRAM.get_or_init(|| compile("node_split"))
}

/// One picture that the node hands to the engine, with its split pixels.
#[derive(PartialEq)]
pub(super) struct Picture {
    pub(super) color: Vec<f32>,
    pub(super) depth: Vec<f32>,
    pub(super) pixel: Vec<u32>,
    pub(super) back: Vec<f32>,
    pub(super) coverage: Vec<f32>,
    pub(super) back_color: Vec<f32>,
}

/// What the node hands to the engine for `pixels`, each a list of samples from the nearest on: alpha and distance.
pub(super) fn handed(params: &OpenBokehParams, pixels: &[Vec<[f32; 2]>]) -> Vec<Picture> {
    let mut input = Vec::new();
    // SAFETY: the settings are plain numbers without gaps, laid out as in C.
    input.extend_from_slice(unsafe { std::slice::from_raw_parts(std::ptr::from_ref(params).cast::<u8>(), size_of::<OpenBokehParams>()) });
    input.extend([SIZE, SIZE].iter().flat_map(|side| side.to_ne_bytes()));
    let mut start = 0_u64;
    input.extend(start.to_ne_bytes());
    for samples in pixels {
        start += samples.len() as u64;
        input.extend(start.to_ne_bytes());
    }
    for (at, &[alpha, distance]) in pixels.iter().flat_map(|samples| samples.iter().enumerate()) {
        let light = alpha * (0.2 + 0.3 * at as f32);
        input.extend([light, 0.5 * light, 0.1 * alpha, alpha, distance, distance].iter().flat_map(|value| value.to_ne_bytes()));
    }
    let mut child = Command::new(program()).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().expect("the program starts");
    child.stdin.take().expect("it reads").write_all(&input).expect("it takes the picture");
    let done = child.wait_with_output().expect("it ends");
    assert!(done.status.success());
    let mut values = done.stdout.chunks_exact(4).map(|bytes| u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
    let mut take = |count: usize| values.by_ref().take(count).collect::<Vec<u32>>();
    let floats = |values: Vec<u32>| values.into_iter().map(f32::from_bits).collect::<Vec<f32>>();
    let mut pictures = Vec::new();
    for _ in 0..2 {
        let (color, depth) = (floats(take(pixels.len() * CHANNELS)), floats(take(pixels.len())));
        let split = take(1).first().map_or(0, |&count| count as usize);
        let (pixel, back, coverage) = (take(split), floats(take(split)), floats(take(split)));
        pictures.push(Picture { color, depth, pixel, back, coverage, back_color: floats(take(split * CHANNELS)) });
    }
    pictures
}

pub(super) fn params(mode: i32, lens_model: i32, focus: f32, focus_range: f32) -> OpenBokehParams {
    // SAFETY: the settings are plain numbers, for which 0 is a value.
    let zero: OpenBokehParams = unsafe { std::mem::zeroed() };
    OpenBokehParams {
        mode,
        lens_model,
        focus,
        focus_range,
        unit_mm: 1000.0,
        focal_length: 50.0,
        f_stop: 1.2,
        haperture: 36.0,
        size: 20.0,
        max_size: 1e6,
        front_mult: 1.0,
        back_mult: 1.0,
        pixel_scale: 1.0,
        pixel_aspect: 1.0,
        format_w: 2000.0,
        format_h: 2000.0,
        ..zero
    }
}

/// Pixels with two to four clear samples before a solid wall, from numbers that only look random. `distance` makes a distance
/// of a number from 0, which is the wall, to 1. A pixel near one that a surface nearly fills does not count as clear.
pub(super) fn pixels(distance: impl Fn(f32) -> f32) -> Vec<Vec<[f32; 2]>> {
    let mut state = 7_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1 << 24) as f32
    };
    (0..SIZE * SIZE)
        .map(|_| {
            let count = 2 + (next() * 3.0) as usize;
            let mut samples: Vec<[f32; 2]> = (0..count).map(|_| [0.05 + 0.6 * next(), next()]).collect();
            samples.sort_by(|a, b| b[1].total_cmp(&a[1]));
            samples.push([1.0, 0.0]);
            samples.into_iter().map(|[alpha, at]| [alpha, distance(at)]).collect()
        })
        .collect()
}

#[test]
fn equal_multipliers_split_pixels_as_none() {
    let pixels = pixels(|at| 6.0 / (0.25 + 5.0 * at));
    for (mode, lens_model) in LENSES {
        let plain = params(mode, lens_model, 2.0, 0.6);
        let as_none = handed(&plain, &pixels);
        assert!(as_none[0].pixel.len() > 100, "hardly split");
        for both in [0.0, 0.3, 2.0] {
            assert!(handed(&OpenBokehParams { front_mult: both, back_mult: both, ..plain }, &pixels) == as_none, "mode {mode}, lens model {lens_model}, {both}");
        }
    }
}

/// Lenses to test: the thin one, that of Blender, and a size set by hand.
const LENSES: [(i32, i32); 3] = [(MODE_LENS, 0), (MODE_LENS, LENS_BLENDER), (1, 0)];

#[test]
fn behind_a_focus_range_pixels_split_as_if_focused_on_its_far_end() {
    // From 3, where the range ends, to 24.
    let pixels = pixels(|at| 3.0 / (1.0 - 0.875 * (1.0 - at)));
    for (mode, lens_model) in LENSES {
        let ranged = handed(&params(mode, lens_model, 2.0, 2.0), &pixels);
        assert!(ranged[0].pixel.len() > 100 && ranged[1].color.iter().filter(|&&light| light > 0.0).count() > 1000, "hardly split");
        assert!(ranged == handed(&params(mode, lens_model, 3.0, 0.0), &pixels), "mode {mode}, lens model {lens_model}");
    }
}

#[test]
fn a_focus_range_and_multipliers_split_pixels_as_a_plain_lens_with_the_same_blurs() {
    const FOCUS: f32 = 2.0;
    // Blurs in front of the range, places in it, and blurs behind it, as parts of the largest one behind it. None of them is close
    // to a limit of the node, some of which are parts of the largest blur as well, and none lies halfway between two others: a
    // surface there fits the front of its pixel as well as the back.
    const LEVELS: [f32; 12] = [-0.93, -0.78, -0.5, -0.27, -0.1, 0.0, 0.0, 0.0, 0.13, 0.31, 0.77, 1.73];
    let level = |at: f32| ((at * LEVELS.len() as f32) as usize).min(LEVELS.len() - 1);
    // The front and back multipliers, which belong to the blur of a surface as well.
    const MULTIPLIERS: [[f32; 2]; 6] = [[1.0, 1.0], [0.5, 1.0], [2.0, 1.0], [1.0, 0.5], [1.0, 2.0], [0.6, 1.5]];
    for (mode, lens_model) in LENSES {
        for (range, [front_mult, back_mult]) in [0.0, 0.8, 1.6].into_iter().flat_map(|range| MULTIPLIERS.map(|both| (range, both))) {
            let ranged = OpenBokehParams { front_mult, back_mult, ..params(mode, lens_model, FOCUS, range) };
            // As much blur behind the focus without a multiplier.
            let plain = params(mode, lens_model, FOCUS, 0.0);
            let plain = OpenBokehParams { size: plain.size * back_mult, f_stop: plain.f_stop / back_mult, ..plain };
            let (lens, plain_lens) = (Lens::new(&ranged).expect("a lens"), Lens::new(&plain).expect("a lens"));
            // The distance at which a lens gives this blur.
            let at_blur = |lens: &Lens, blur: f32| {
                let (focus, scale) = if blur > 0.0 { (lens.near, lens.near_scale) } else { (lens.far, lens.far_scale) };
                focus / (1.0 + blur / scale)
            };
            let in_range = pixels(|at| match level(at) {
                5 => FOCUS + 0.4 * range,
                6 => FOCUS + 0.1 * range,
                7 => FOCUS - 0.4 * range,
                level => at_blur(&lens, LEVELS[level] * lens.far_scale),
            });
            let moved = pixels(|at| if LEVELS[level(at)] == 0.0 { FOCUS } else { at_blur(&plain_lens, LEVELS[level(at)] * lens.far_scale) });
            // Nothing at all counts as infinitely far, where the blurs differ.
            let alike = |a: &[f32], b: &[f32]| {
                a.iter().zip(b).filter(|(a, b)| if **a == 0.0 { **b != 0.0 } else { (lens.radius(**a) - plain_lens.radius(**b)).abs() > 1e-3 * lens.far_scale }).count()
            };
            let name = format!("mode {mode}, lens model {lens_model}, range {range}, multipliers {front_mult} and {back_mult}");
            for (at, (a, b)) in handed(&ranged, &in_range).iter().zip(&handed(&plain, &moved)).enumerate() {
                assert!(a.pixel.len() > 100, "{name}: picture {at} is hardly split");
                assert!(at == 0 || a.back_color.iter().filter(|&&light| light > 0.0).count() > 1000, "{name}: hardly anything is clear");
                assert_eq!(a.pixel, b.pixel, "{name}: other pixels of picture {at} are split");
                assert_eq!(alike(&a.depth, &b.depth), 0, "{name}: fronts of picture {at} with another blur");
                assert_eq!(alike(&a.back, &b.back), 0, "{name}: backs of picture {at} with another blur, of {}", a.back.len());
                assert!(a.coverage == b.coverage && a.color == b.color && a.back_color == b.back_color, "{name}: other light in picture {at}");
            }
        }
    }
}

/// Two clear glasses, one behind the other, with nothing at all behind them.
fn two_glasses() -> Vec<Vec<[f32; 2]>> {
    vec![vec![[0.3, 0.7], [0.3, 0.76]]; (SIZE * SIZE) as usize]
}

/// Checks that every pixel of [`two_glasses`] is split, with nothing behind its front but what is infinitely far.
fn assert_open(params: &OpenBokehParams, name: &str) {
    let picture = &handed(params, &two_glasses())[0];
    assert_eq!(picture.pixel.len(), (SIZE * SIZE) as usize, "{name}: the glass is solid");
    assert!(picture.back.iter().all(|&at| at == 0.0), "{name}: the second glass hides what shines through both");
}

#[test]
fn a_lamp_shines_through_glass_with_nothing_behind_it() {
    for (mode, lens_model) in LENSES {
        // Past both glasses. With the second one right in focus nothing in front of the focus is left but the first.
        for step in 0..60 {
            let focus = 0.77 + 0.01 * step as f32;
            assert_open(&params(mode, lens_model, focus, 0.0), &format!("mode {mode}, lens model {lens_model}, focus {focus}"));
        }
    }
}

#[test]
fn a_lamp_shines_through_glass_that_a_focus_range_reaches() {
    for (mode, lens_model) in LENSES {
        // The near end of the range passes the second glass at 0.96, and the first one stays in front of it.
        for step in 0..20 {
            let focus = 0.92 + 0.005 * step as f32;
            assert_open(&params(mode, lens_model, focus, 0.4), &format!("mode {mode}, lens model {lens_model}, focus {focus}"));
        }
    }
}

/// Alpha of each pixel of the clear picture that is `handed` over for `rows` of the same `row`, with what lies behind a front there,
/// and of the back that is left in the main picture.
fn clear_and_left(row: impl Fn(i32, i32) -> Vec<[f32; 2]>) -> Vec<[f32; 2]> {
    let pixels: Vec<_> = (0..SIZE * SIZE).map(|at| row(at % SIZE, at / SIZE)).collect();
    let pictures = handed(&params(MODE_LENS, 0, 2.0, 0.0), &pixels);
    let [main, clear] = &pictures[..] else { panic!("two pictures") };
    // Without anything clear there is no second picture.
    let mut found = vec![[0.0; 2]; pixels.len()];
    for (found, light) in found.iter_mut().zip(clear.color.chunks(CHANNELS)) {
        found[0] = light[3];
    }
    for (pixel, light) in clear.pixel.iter().zip(clear.back_color.chunks(CHANNELS)) {
        found[*pixel as usize][0] = light[3];
    }
    for (pixel, light) in main.pixel.iter().zip(main.back_color.chunks(CHANNELS)) {
        found[*pixel as usize][1] = light[3];
    }
    found
}

/// Of a pixel that a hair nearly fills, a render has a single sample or two past the hair, and these hit a clear glass or miss it.
#[test]
fn a_glass_stays_clear_where_a_hair_shows_only_a_sample_of_it() {
    const HAIR: i32 = 24;
    let hits = |x: i32, y: i32| x == HAIR && y % 3 == 0;
    let found = clear_and_left(|x, y| match x {
        _ if hits(x, y) => vec![[0.95, 1.0], [1.0, 3.0]],
        HAIR => vec![[0.95, 1.0], [0.3, 3.0], [1.0, 10.0]],
        _ => vec![[0.3, 3.0], [1.0, 10.0]],
    });
    for (at, &[clear, left]) in found.iter().enumerate() {
        let (x, y) = (at as i32 % SIZE, at as i32 / SIZE);
        if hits(x, y) {
            assert!(clear > 0.99 && left < 0.01, "({x}, {y}): the glass is left as a solid dot, {clear} and {left}");
        } else {
            assert!((clear - 0.3).abs() < 0.01, "({x}, {y}): the glass is {clear}");
        }
    }
}

/// The soft edge of a lamp is no clear glass, also where the lamp is seen only through a mesh that nearly hides it.
#[test]
fn a_lamp_in_the_gaps_of_a_mesh_is_no_glass() {
    let found = clear_and_left(|x, _| match x {
        ..20 => vec![[1.0, 1.0]],
        20..23 => vec![[0.95, 1.0], [1.0, 3.0]],
        23 => vec![[0.5, 1.0], [0.5, 3.0], [1.0, 10.0]],
        _ => vec![[1.0, 10.0]],
    });
    assert!(found.iter().all(|[clear, _]| *clear < 0.01), "part of the lamp counts as glass");
}

/// Nor is a small lamp whose middle is hidden behind a bar, so that hardly more than its soft edge shows.
#[test]
fn a_small_lamp_half_behind_a_bar_is_no_glass() {
    let found = clear_and_left(|x, y| match (x, y) {
        (25 | 28, 20..23) => vec![[0.95, 1.0], [1.0, 3.0]],
        (24 | 29, 20..23) => vec![[0.3, 3.0], [1.0, 10.0]],
        (25..29, _) => vec![[1.0, 1.0]],
        _ => vec![[1.0, 10.0]],
    });
    assert!(found.iter().all(|[clear, _]| *clear < 0.01), "the edge of the lamp counts as glass");
}

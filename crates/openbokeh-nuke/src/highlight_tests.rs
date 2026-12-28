//! Checks the layer that gets the highlights alone: what the node's own C++ code hands to the engine for it and draws,
//! without Nuke, and that the engine keeps it in line with the picture.
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use super::fringe_tests::params;
use super::node_tests::compile;
use super::{OpenBokehBehind, OpenBokehParams, OpenBokehPicture, RGBA, openbokeh_render_pictures};

/// The settings, as `Setup` in `tests/node_highlights.cpp`.
#[derive(Clone, Copy)]
struct Setup {
    boost: f32,
    threshold: f32,
    on: i32,
    deep: i32,
    uniform: i32,
    has_alpha: i32,
    asks_picture: i32,
    asks_layer: i32,
    output: i32,
    /// The old bloom.
    bloom: f32,
    /// Part of its light that the engine leaves out of the layer.
    loses: f32,
    /// Whether the image input has a highlights layer already, with -2 everywhere.
    comes_in: i32,
    field_curvature: f32,
    barndoors: f32,
    light_loss: f32,
}

const PLAIN: Setup = Setup {
    boost: 0.0,
    threshold: 0.7,
    on: 1,
    deep: 0,
    uniform: 0,
    has_alpha: 1,
    asks_picture: 1,
    asks_layer: 1,
    output: 0,
    bloom: 0.0,
    loses: 0.0,
    comes_in: 0,
    field_curvature: 0.0,
    barndoors: 0.0,
    light_loss: 1.0,
};
/// The view of what Highlight Boost adds, and the one with the focus drawn over the picture.
const BOOST_VIEW: i32 = 1;
const OVERLAY_VIEW: i32 = 8;

/// What the engine gets for the pixel in the middle: light, distance, and the light, distance and front coverage of what
/// lies behind its front.
type Handed = [f32; 11];

/// One call of the engine: the old bloom and diffusion, the number of pictures, and the two pictures.
struct Run {
    effects: f32,
    count: f32,
    pictures: [Handed; 2],
}

struct Drawn {
    has_layer: bool,
    runs: Vec<Run>,
    /// Picture and layer of each pixel, with -1 for what was not asked for.
    pixels: Vec<[f32; 7]>,
}

fn drawn(s: Setup) -> Drawn {
    static PROGRAM: OnceLock<PathBuf> = OnceLock::new();
    let program = PROGRAM.get_or_init(|| compile("node_highlights"));
    let mut input: Vec<u8> = [s.boost, s.threshold].iter().flat_map(|value| value.to_ne_bytes()).collect();
    let options = [s.on, s.deep, s.uniform, s.has_alpha, s.asks_picture, s.asks_layer, s.output];
    input.extend(options.iter().flat_map(|option| option.to_ne_bytes()));
    input.extend([s.bloom, s.loses].iter().flat_map(|value| value.to_ne_bytes()));
    input.extend(s.comes_in.to_ne_bytes());
    input.extend([s.field_curvature, s.barndoors, s.light_loss].iter().flat_map(|value| value.to_ne_bytes()));
    let mut child = Command::new(program).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().expect("the program starts");
    child.stdin.take().expect("it reads").write_all(&input).expect("it takes the settings");
    let done = child.wait_with_output().expect("it ends");
    assert!(done.status.success(), "{:?}", done.status);
    let words: Vec<[u8; 4]> = done.stdout.chunks_exact(4).map(|word| [word[0], word[1], word[2], word[3]]).collect();
    let whole = |i: usize| i32::from_ne_bytes(words[i]);
    let values: Vec<f32> = words[2..].iter().map(|word| f32::from_ne_bytes(*word)).collect();
    let (runs, pixels) = values.split_at(whole(0) as usize * 24);
    let picture = |run: &[f32], at: usize| std::array::from_fn(|i| run[at + i]);
    Drawn {
        has_layer: whole(1) != 0,
        runs: runs
            .chunks_exact(24)
            .map(|run| Run { effects: run[0], count: run[1], pictures: [picture(run, 2), picture(run, 13)] })
            .collect(),
        pixels: pixels.chunks_exact(7).map(|pixel| std::array::from_fn(|i| pixel[i])).collect(),
    }
}

/// The light of `value` above the threshold of `s` once Highlight Boost has made it brighter.
fn above(value: f32, s: &Setup) -> f32 {
    (value - s.threshold).max(0.0) * (1.0 + s.boost)
}

fn assert_close(found: f32, wanted: f32, name: &str) {
    assert!((found - wanted).abs() < 1e-5, "{name}: {found} instead of {wanted}");
}

#[test]
fn off_adds_nothing() {
    let off = drawn(Setup { on: 0, ..PLAIN });
    assert!(!off.has_layer && off.runs.len() == 1);
    let on = drawn(PLAIN);
    assert!(on.has_layer && on.runs.len() == 2);
    for (off, on) in off.pixels.iter().zip(&on.pixels) {
        assert_eq!(off[..4], on[..4]);
    }
}

#[test]
fn a_layer_that_comes_in_passes_when_off_and_is_replaced_when_on() {
    // Without deep Nuke passes it on by itself, as the node does not write it then.
    let off = drawn(Setup { on: 0, deep: 1, comes_in: 1, ..PLAIN });
    assert!(off.has_layer && off.runs.len() == 1);
    assert!(off.pixels.iter().all(|pixel| pixel[4..] == [-2.0; 3]));
    for deep in [0, 1] {
        let new = drawn(Setup { deep, ..PLAIN });
        let on = drawn(Setup { deep, comes_in: 1, ..PLAIN });
        assert!(on.runs.len() == 2);
        assert_eq!(on.pixels, new.pixels);
    }
}

#[test]
fn the_layer_holds_all_light_above_the_threshold() {
    let plain = drawn(Setup { on: 0, ..PLAIN }).pixels;
    for (boost, threshold, uniform, has_alpha) in [(0.0, 0.7, 0, 1), (0.6, 0.7, 0, 1), (0.0, 0.0, 0, 1), (0.6, 1.5, 1, 0)] {
        let s = Setup { boost, threshold, uniform, has_alpha, ..PLAIN };
        let found = drawn(s);
        assert!(found.has_layer && found.runs.len() == 2);
        let mut bright = 0;
        for (plain, found) in plain.iter().zip(&found.pixels) {
            for c in 0..3 {
                assert_close(found[4 + c], above(plain[c], &s), "layer");
                // What is left of the picture without the layer reaches up to the threshold.
                assert_close(found[c] - found[4 + c], plain[c].min(threshold), "rest");
                bright += i32::from(found[4 + c] > 0.0);
            }
        }
        assert!(bright > 100);
    }
}

#[test]
fn the_layer_is_the_same_alone_and_only_blurred_when_asked_for() {
    let both = drawn(PLAIN);
    let layer = drawn(Setup { asks_picture: 0, ..PLAIN });
    let picture = drawn(Setup { asks_layer: 0, ..PLAIN });
    assert!(picture.has_layer && picture.runs.len() == 1);
    for ((both, layer), picture) in both.pixels.iter().zip(&layer.pixels).zip(&picture.pixels) {
        assert_eq!((&both[..4], &both[4..]), (&picture[..4], &layer[4..]));
    }
}

#[test]
fn the_layer_is_hidden_as_the_picture() {
    for boost in [0.0, 0.6] {
        let s = Setup { boost, deep: 1, bloom: 0.25, ..PLAIN };
        let found = drawn(s);
        let [picture, layer] = &found.runs[..] else { panic!("{} runs", found.runs.len()) };
        assert!(layer.effects == 0.0 && picture.effects > 0.0);
        assert!(layer.count == 2.0 && picture.count == 2.0);
        for (layer, picture) in layer.pictures.iter().zip(&picture.pictures) {
            // Alphas, distances and coverage.
            assert_eq!([3, 4, 8, 9, 10].map(|i| layer[i]), [3, 4, 8, 9, 10].map(|i| picture[i]));
            assert!((0..3).all(|c| layer[c] <= picture[c] && layer[5 + c] <= picture[5 + c]));
        }
        // The back of a split pixel keeps the same part of its light as the whole pixel, so the front does too.
        let ([layer, _], [picture, _]) = (layer.pictures, picture.pictures);
        assert!(picture[10] > 0.4 && picture[10] < 0.6);
        assert!((0..3).any(|c| layer[c] > 0.1));
        for c in 0..3 {
            assert_close(layer[5 + c] * picture[c], picture[5 + c] * layer[c], "part of the back");
        }
    }
}

#[test]
fn what_is_left_of_the_picture_never_goes_over_the_threshold() {
    // With deep, clear surfaces and what is behind them share the threshold.
    for (loses, boost, deep) in [(1.0, 0.0, 0), (0.4, 0.5, 0), (-0.8, 0.0, 0), (0.0, 0.0, 1), (0.4, 0.5, 1)] {
        let s = Setup { boost, loses, deep, ..PLAIN };
        for pixel in drawn(s).pixels {
            for c in 0..3 {
                let (picture, layer) = (pixel[c], pixel[4 + c]);
                let left = picture - layer;
                assert!((0.0..=s.threshold + 1e-5).contains(&left), "{left} left of {picture}");
                // Nothing is made up where there is no highlight.
                assert!(picture > s.threshold || layer == 0.0, "{layer} of {picture}");
            }
        }
    }
}

#[test]
fn the_layer_gets_the_lens_of_the_picture() {
    // The program itself compares the two, and fails when a setting got lost.
    let lenses = [(1.0, 0.0, 1.0), (-0.6, 0.0, 1.0), (0.0, 0.8, 1.0), (0.0, -0.5, 0.4), (0.7, 0.8, 0.0)];
    for (deep, has_alpha) in [(0, 1), (0, 0), (1, 1)] {
        for (field_curvature, barndoors, light_loss) in lenses {
            let s = Setup { field_curvature, barndoors, light_loss, deep, has_alpha, boost: 0.6, ..PLAIN };
            let found = drawn(s);
            assert!(found.has_layer && found.runs.len() == 2);
            for pixel in found.pixels {
                assert!((0..3).all(|c| (0.0..=s.threshold + 1e-5).contains(&(pixel[c] - pixel[4 + c]))), "{pixel:?}");
            }
        }
    }
}

#[test]
fn an_even_blur_flattens_the_highlights_too() {
    let found = drawn(Setup { deep: 1, uniform: 1, ..PLAIN });
    assert!(found.runs.len() == 2 && found.runs.iter().all(|run| run.count == 1.0 && run.pictures[0][10] == -1.0));
}

#[test]
fn views_have_no_layer_but_that_of_highlight_boost() {
    let overlay = drawn(Setup { output: OVERLAY_VIEW, ..PLAIN });
    assert!(!overlay.has_layer && overlay.runs.len() == 1);
    let s = Setup { output: BOOST_VIEW, boost: 0.6, ..PLAIN };
    let (view, plain) = (drawn(s), drawn(Setup { output: 0, ..s }));
    assert!(view.has_layer);
    for (view, plain) in view.pixels.iter().zip(&plain.pixels) {
        // The picture limits the layer, the view does not: the same but for rounding.
        for c in 4..7 {
            assert_close(view[c], plain[c], "view");
        }
    }
}

const WIDTH: usize = 200;
const HEIGHT: usize = 140;
const THRESHOLD: f32 = 0.7;

/// Blurs lamps far behind a card, through the engine: the picture, or only its light above the threshold. With `deep` the
/// pixels at the left edge of the card show both. `lens` changes the settings.
fn blurred(use_gpu: i32, mode: i32, deep: bool, highlights: bool, lens: fn(OpenBokehParams) -> OpenBokehParams) -> Vec<f32> {
    let pixels = WIDTH * HEIGHT;
    // The card is dark, so that every light in front of it would be a leak.
    let card = |x: usize, y: usize| (90..150).contains(&x) && (20..120).contains(&y);
    let half = |x: usize, y: usize| deep && (90..93).contains(&x) && (20..120).contains(&y);
    let far = |x: usize, y: usize| if x % 25 < 3 && y % 25 < 3 { [9.0, 6.0, 3.0] } else { [0.3, 0.4, 0.5] };
    let (mut image, mut depth) = (vec![1.0_f32; pixels * RGBA], vec![9.0_f32; pixels]);
    let (mut pixel, mut back) = (Vec::new(), Vec::new());
    let part = |value: f32| if highlights { ((value - THRESHOLD) / value).max(0.0) } else { 1.0 };
    for at in 0..pixels {
        let (x, y) = (at % WIDTH, at / WIDTH);
        let color = if half(x, y) {
            far(x, y).map(|value| 0.5 * value + 0.05)
        } else if card(x, y) {
            [0.1; 3]
        } else {
            far(x, y)
        };
        for c in 0..3 {
            image[at * RGBA + c] = color[c] * part(color[c]);
        }
        if card(x, y) {
            depth[at] = 1.2;
        }
        if half(x, y) {
            pixel.push(at as u32);
            let light = far(x, y);
            back.extend([0, 1, 2].map(|c| light[c] * part(color[c])));
            back.push(1.0);
        }
    }
    let (behind_depth, covered) = (vec![9.0_f32; pixel.len()], vec![0.5_f32; pixel.len()]);
    let behind = OpenBokehBehind {
        pixel: pixel.as_ptr(),
        depth: behind_depth.as_ptr(),
        front_coverage: covered.as_ptr(),
        color: back.as_ptr(),
        count: pixel.len(),
    };
    let picture = OpenBokehPicture {
        image: image.as_mut_ptr(),
        depth: depth.as_ptr(),
        behind: if deep { std::ptr::from_ref(&behind) } else { std::ptr::null() },
    };
    let area = [0, 0, WIDTH as i32, HEIGHT as i32];
    let mut message = [0; 200];
    let plain = OpenBokehParams { mode, lateral: 0.0, axial: 0.0, color_alphas: 0, size: 9.0, max_size: 30.0, ..params(use_gpu, 0.0, 0.0) };
    let params = lens(plain);
    // SAFETY: everything has the size it says.
    let status = unsafe {
        openbokeh_render_pictures(
            &params, &picture, 1, 4, area.as_ptr(), area.as_ptr(), std::ptr::null(), 0, 0, 4, None, std::ptr::null_mut(),
            message.as_mut_ptr(), 200,
        )
    };
    assert_eq!(status, 0);
    image
}

type Change = fn(OpenBokehParams) -> OpenBokehParams;

/// Barn doors that take the light they block.
fn doors(amount: f32, p: OpenBokehParams) -> OpenBokehParams {
    let sides = OpenBokehParams { barndoors_top: 1.0, barndoors_bottom: 1.0, barndoors_left: 1.0, barndoors_right: 1.0, ..p };
    OpenBokehParams { barndoors: amount, light_loss: 1.0, alpha_channel: 3, ..sides }
}

/// Everything that changes the lens and that the layer has to follow.
const LENSES: [(&str, Change); 9] = [
    ("plain", |p| p),
    ("field curvature 1", |p| OpenBokehParams { field_curvature: 1.0, ..p }),
    ("field curvature -1", |p| OpenBokehParams { field_curvature: -1.0, ..p }),
    ("barn doors 1", |p| doors(1.0, p)),
    ("barn doors -0.7", |p| doors(-0.7, p)),
    ("barn doors that keep the light", |p| OpenBokehParams { light_loss: 0.0, ..doors(1.0, p) }),
    ("coma", |p| OpenBokehParams { coma: 0.6, coma_color: 0.3, ..p }),
    ("coma and field curvature", |p| OpenBokehParams { coma: -0.45, field_curvature: 1.0, ..p }),
    ("all", |p| OpenBokehParams { field_curvature: 1.0, catseye: 0.5, ..doors(0.8, p) }),
];

/// The light of a layer or picture in the corners of the frame and in its middle, without the alpha.
fn light_in(image: &[f32], corners: bool) -> f32 {
    let inside = |at: usize| {
        let (x, y) = (at % WIDTH, at / WIDTH);
        if corners { !(40..WIDTH - 40).contains(&x) && !(30..HEIGHT - 30).contains(&y) } else { (95..105).contains(&x) && (10..18).contains(&y) }
    };
    image.chunks_exact(RGBA).enumerate().filter(|(at, _)| inside(*at)).map(|(_, pixel)| pixel[..3].iter().sum::<f32>()).sum()
}

#[test]
#[ignore = "needs a graphics card"]
fn the_light_loss_of_barn_doors_darkens_the_layer_as_the_picture() {
    let lenses: [(&str, Change); 2] =
        [("doors", |p| doors(1.0, p)), ("doors and field curvature", |p| OpenBokehParams { field_curvature: 0.5, ..doors(1.0, p) })];
    let kept: [Change; 2] = [
        |p| OpenBokehParams { light_loss: 0.0, ..doors(1.0, p) },
        |p| OpenBokehParams { light_loss: 0.0, field_curvature: 0.5, ..doors(1.0, p) },
    ];
    for ((name, lost), kept) in lenses.into_iter().zip(kept) {
        for (mode, deep) in [(0, false), (0, true), (2, false)] {
            for use_gpu in [1, 0] {
                let name = format!("{name} mode {mode} deep {deep} gpu {use_gpu}");
                let left = |highlights: bool| {
                    let (lost, kept) = (blurred(use_gpu, mode, deep, highlights, lost), blurred(use_gpu, mode, deep, highlights, kept));
                    let most = lost.iter().zip(&kept).map(|(lost, kept)| lost - kept).fold(0.0, f32::max);
                    assert!(most < 2e-3, "{name}: {most} more light than without the loss");
                    let (lost, kept) = (light_in(&lost, true), light_in(&kept, true));
                    (kept - lost, lost / kept)
                };
                // The lamps are all that loses light, and the layer holds them.
                let ((picture, _), (layer, part)) = (left(false), left(true));
                println!("{name}: picture loses {picture}, layer {layer}, which keeps {part}");
                assert!(part < 0.9, "{name}: the layer keeps {part} of its light in the corners");
                assert!((layer / picture - 1.0).abs() < 0.05, "{name}: the layer loses {layer}, the picture {picture}");
            }
        }
    }
}

#[test]
#[ignore = "needs a graphics card"]
fn the_blurred_layer_stays_within_the_picture_and_behind_the_card() {
    for (lens, change) in LENSES {
        for (mode, deep) in [(0, false), (0, true), (2, false)] {
            let (mut pictures, mut layers) = (Vec::new(), Vec::new());
            for use_gpu in [1, 0] {
                let name = format!("{lens} mode {mode} deep {deep} gpu {use_gpu}");
                let (picture, layer) = (blurred(use_gpu, mode, deep, false, change), blurred(use_gpu, mode, deep, true, change));
                let (mut bright, mut over) = (0.0_f32, 0.0_f32);
                for (at, (picture, layer)) in picture.chunks_exact(RGBA).zip(layer.chunks_exact(RGBA)).enumerate() {
                    assert!((picture[3] - layer[3]).abs() < 1e-4, "{name}: other alpha at {at}");
                    for c in 0..3 {
                        bright = bright.max(layer[c]);
                        over = over.max(layer[c] - picture[c]);
                    }
                    // The middle of the card, out of reach of its own blur.
                    if mode == 0 && (115..125).contains(&(at % WIDTH)) && (60..80).contains(&(at / WIDTH)) {
                        assert!(layer[..3].iter().all(|value| value.abs() < 1e-3), "{name}: light before the card, {layer:?}");
                    }
                }
                assert!(bright > 0.05, "{name}: {bright}");
                assert!(over < 2e-3, "{name}: {over} more than the picture");
                pictures.push(picture);
                layers.push(layer);
            }
            let apart = |both: &[Vec<f32>]| both[0].iter().zip(&both[1]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            // A blur that changes from pixel to pixel rounds a little differently on the GPU, in the picture as well.
            let (most, found) = (if lens == "plain" { 5e-3 } else { apart(&pictures).max(5e-3) }, apart(&layers));
            assert!(found <= most, "{lens} mode {mode} deep {deep}: GPU and CPU are {found} apart, over {most}");
        }
    }
}

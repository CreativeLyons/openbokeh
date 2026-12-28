//! Checks the alphas per colour of the lateral and axial aberration: what the engine gives for them, and what the node's own
//! C++ code makes of them, without Nuke.
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use super::node_tests::compile;
use super::{OpenBokehBehind, OpenBokehParams, OpenBokehPicture, RGBA, openbokeh_render_pictures};

const WIDTH: usize = 200;
const HEIGHT: usize = 140;
/// Alphas that the stand-in for the engine gives to red, green and blue, and the alpha of its picture.
const GIVEN: [f32; 3] = [0.2, 0.4, 0.8];
const ALPHA: f32 = 0.5;

/// Values of a pixel as the node draws it: the picture and the layer, with -1 for what was not asked for.
struct Drawn {
    runs: i32,
    wanted: i32,
    has_layer: bool,
    /// Whether the node asked Nuke for a layer by its name, which adds it to the script.
    makes_layer: bool,
    picture: [f32; 4],
    layer: [f32; 4],
}

/// What the node draws with these settings: lateral aberration, per-channel alpha, single alpha, its mode, and whether the
/// layer and the alpha are asked for.
fn drawn(lateral: f32, options: [i32; 5]) -> Drawn {
    drawn_with(lateral, options, 0, 0)
}

/// Like [`drawn`], with an apChroma layer of -2 in the image beside deep, or with another layer picked on the knob.
fn drawn_with(lateral: f32, options: [i32; 5], comes_in: i32, picks: i32) -> Drawn {
    drawn_through([lateral, 0.0], options, comes_in, picks)
}

/// The same with lateral and axial aberration.
fn drawn_through([lateral, axial]: [f32; 2], options: [i32; 5], comes_in: i32, picks: i32) -> Drawn {
    static PROGRAM: OnceLock<PathBuf> = OnceLock::new();
    let program = PROGRAM.get_or_init(|| compile("node_fringes"));
    let mut input = lateral.to_ne_bytes().to_vec();
    input.extend(options.iter().chain(&[comes_in, picks]).flat_map(|option| option.to_ne_bytes()));
    input.extend(axial.to_ne_bytes());
    let mut child = Command::new(program).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().expect("the program starts");
    child.stdin.take().expect("it reads").write_all(&input).expect("it takes the settings");
    let done = child.wait_with_output().expect("it ends");
    assert!(done.status.success(), "{:?}", done.status);
    let words: Vec<[u8; 4]> = done.stdout.chunks_exact(4).map(|word| [word[0], word[1], word[2], word[3]]).collect();
    let (whole, value) = (|i: usize| i32::from_ne_bytes(words[i]), |i: usize| f32::from_ne_bytes(words[i]));
    Drawn {
        runs: whole(0),
        wanted: whole(1),
        has_layer: whole(2) != 0,
        makes_layer: whole(3) != 0,
        picture: std::array::from_fn(|c| value(4 + c)),
        layer: std::array::from_fn(|c| value(8 + c)),
    }
}

#[test]
fn without_aberration_nothing_is_added() {
    let plain = drawn(0.0, [1, 1, 0, 1, 1]);
    assert!(!plain.has_layer && plain.wanted == 0 && plain.runs == 1);
    assert_eq!(plain.picture[3], ALPHA);
}

/// Nuke adds a layer to the script as soon as a node asks for its name, so the node only does that when it writes the layer.
#[test]
fn the_layer_is_only_made_when_it_is_used() {
    assert!(!drawn(0.0, [1, 1, 0, 1, 1]).makes_layer, "without aberration");
    assert!(!drawn(0.01, [0, 1, 0, 1, 1]).makes_layer, "without per-channel alpha");
    assert!(!drawn(0.01, [1, 1, 0, 1, 1]).makes_layer, "it has one from the start");
    let none = drawn_with(0.01, [1, 1, 0, 1, 1], 0, 2);
    assert!(none.makes_layer && none.has_layer && none.layer[..3] == GIVEN, "{:?}", none.layer);
    let picked = drawn_with(0.01, [1, 1, 0, 1, 1], 0, 1);
    assert!(!picked.makes_layer && picked.has_layer && picked.layer[..3] == GIVEN, "{:?}", picked.layer);
}

#[test]
fn a_layer_that_comes_in_passes_when_unused_and_is_replaced_when_used() {
    for (lateral, per_channel) in [(0.0, 1), (0.01, 0)] {
        let unused = drawn_with(lateral, [per_channel, 1, 0, 1, 1], 1, 0);
        assert!(unused.has_layer && !unused.makes_layer);
        assert_eq!(unused.layer, [-2.0; 4], "lateral {lateral}");
    }
    let used = drawn_with(0.01, [1, 1, 0, 1, 1], 1, 0);
    assert_eq!(used.layer[..3], GIVEN);
}

#[test]
fn the_layer_holds_the_alphas_and_the_single_one() {
    let luminance = 0.2125 * GIVEN[0] + 0.7154 * GIVEN[1] + 0.0721 * GIVEN[2];
    let average = GIVEN.iter().sum::<f32>() / 3.0;
    let ccir = 0.299 * GIVEN[0] + 0.587 * GIVEN[1] + 0.114 * GIVEN[2];
    for (mode, single) in [luminance, ccir, average, GIVEN[2]].into_iter().enumerate() {
        let full = drawn(0.01, [1, 1, mode as i32, 1, 1]);
        assert!(full.has_layer && full.wanted == 1);
        assert_eq!(full.layer[..3], GIVEN);
        assert!((full.picture[3] - single).abs() < 1e-6, "mode {mode}: {}", full.picture[3]);
        assert_eq!(full.layer[3], full.picture[3]);
        assert_eq!(full.picture[..3], [0.1, 0.2, 0.3].map(|v: f32| 0.1 * (v * 10.0).round()));
    }
}

#[test]
fn each_checkbox_works_alone() {
    let layer_only = drawn(0.01, [1, 0, 0, 1, 1]);
    assert_eq!((layer_only.picture[3], &layer_only.layer[..3], layer_only.layer[3]), (ALPHA, &GIVEN[..], ALPHA));
    let single_only = drawn(0.01, [0, 1, 3, 1, 1]);
    assert!(!single_only.has_layer && single_only.picture[3] == GIVEN[2]);
    let neither = drawn(0.01, [0, 0, 0, 1, 1]);
    assert!(!neither.has_layer && neither.wanted == 0 && neither.picture[3] == ALPHA);
}

/// The normal alpha covers the fringes from the start, so that a Merge works. The layer with the alphas per colour is off until
/// somebody turns it on.
#[test]
fn a_new_node_covers_the_fringes_and_writes_no_layer() {
    for aberration in [[0.01, 0.0], [0.0, 0.5], [0.01, 0.5]] {
        let new = drawn_through(aberration, [-1, -1, 0, 1, 1], 0, 0);
        assert!(!new.has_layer && !new.makes_layer && new.wanted == 1 && new.runs == 1, "{aberration:?}");
        assert_eq!(new.picture[3], drawn_through(aberration, [0, 1, 0, 1, 1], 0, 0).picture[3]);
        assert_ne!(new.picture[3], ALPHA);
        let off = drawn_through(aberration, [0, 0, 0, 1, 1], 0, 0);
        assert!(off.wanted == 0 && off.picture[3] == ALPHA, "{aberration:?}");
        let on = drawn_through(aberration, [1, 1, 0, 1, 1], 0, 0);
        assert!(on.has_layer && on.wanted == 1, "{aberration:?}");
    }
}

#[test]
fn only_what_is_asked_for_is_worked_out() {
    let colours = drawn(0.01, [1, 1, 0, 0, 0]);
    assert!(colours.has_layer && colours.wanted == 0 && colours.picture[3] == -1.0);
    let without_alpha = drawn(0.01, [1, 1, 0, 1, 0]);
    assert!(without_alpha.wanted == 1 && without_alpha.layer[..3] == GIVEN && without_alpha.picture[3] == -1.0);
}

pub(super) fn params(use_gpu: i32, lateral: f32, axial: f32) -> OpenBokehParams {
    // SAFETY: all settings are plain numbers, for which zero is valid.
    let zero = unsafe { std::mem::zeroed::<OpenBokehParams>() };
    OpenBokehParams {
        lens_model: 1,
        quality: 1,
        use_gpu,
        unit_mm: 1000.0,
        focal_length: 50.0,
        f_stop: 0.5,
        haperture: 36.0,
        focus: 2.0,
        size: 20.0,
        max_size: 40.0,
        front_mult: 1.0,
        back_mult: 1.0,
        pixel_scale: 1.0,
        pixel_aspect: 1.0,
        format_w: WIDTH as f32,
        format_h: HEIGHT as f32,
        center_x: WIDTH as f32 / 2.0,
        center_y: HEIGHT as f32 / 2.0,
        blades: 6,
        aspect: 1.0,
        lateral,
        axial,
        lateral_smooth: 1.0,
        lateral_swirl: 15.0,
        color_alphas: 1,
        ..zero
    }
}

/// A white cut-out as the engine draws it, and behind it the alphas that belong to its colours. With `split`, part of the
/// picture has a back.
fn cut_out(p: &OpenBokehParams, split: bool) -> Vec<f32> {
    cut_out_below(p, split, 1.0)
}

/// [`cut_out`] with a small lamp above it, whose colours are `lamp` times as bright as the cut-out. With 1 there is none.
fn cut_out_below(p: &OpenBokehParams, split: bool, lamp: f32) -> Vec<f32> {
    let pixels = WIDTH * HEIGHT;
    let mut image = vec![0.0f32; 2 * pixels * RGBA];
    let mut depth = vec![6.0f32; pixels];
    let (mut pixel, mut back) = (Vec::new(), Vec::new());
    for at in 0..pixels {
        let (x, y) = (at % WIDTH, at / WIDTH);
        if (130..180).contains(&x) && (30..100).contains(&y) {
            image[at * RGBA..][..RGBA].fill(1.0);
            depth[at] = 4.0;
        } else if split && (100..130).contains(&x) && (30..100).contains(&y) {
            image[at * RGBA..][..RGBA].fill(0.8);
            depth[at] = 1.2;
            pixel.push(at as u32);
            back.extend([0.6f32; RGBA]);
        } else if lamp > 1.0 && (150..153).contains(&x) && (10..13).contains(&y) {
            image[at * RGBA..][..RGBA].copy_from_slice(&[lamp, lamp, lamp, 1.0]);
            depth[at] = 1.2;
        }
    }
    let (far, covered) = (vec![4.0f32; pixel.len()], vec![0.5f32; pixel.len()]);
    let behind = OpenBokehBehind {
        pixel: pixel.as_ptr(),
        depth: far.as_ptr(),
        front_coverage: covered.as_ptr(),
        color: back.as_ptr(),
        count: pixel.len(),
    };
    let picture = OpenBokehPicture {
        image: image.as_mut_ptr(),
        depth: depth.as_ptr(),
        behind: if split { std::ptr::from_ref(&behind) } else { std::ptr::null() },
    };
    let area = [0, 0, WIDTH as i32, HEIGHT as i32];
    let mut message = [0; 200];
    // SAFETY: the image has room for two pictures, and everything else has the size it says.
    let status = unsafe {
        openbokeh_render_pictures(
            p, &picture, 1, 4, area.as_ptr(), area.as_ptr(), std::ptr::null(), 0, 0, 4, None, std::ptr::null_mut(),
            message.as_mut_ptr(), 200,
        )
    };
    assert_eq!(status, 0);
    image
}

/// The largest difference between the colours of a white cut-out and the alphas that belong to them, how far the alphas
/// differ from the one of the picture, and the largest of them. With `split`, part of the picture has a back.
fn compare(p: &OpenBokehParams, split: bool) -> [f32; 3] {
    let image = cut_out(p, split);
    let (colors, alphas) = image.split_at(image.len() / 2);
    let mut most = [0.0f32; 3];
    for (color, alpha) in colors.chunks_exact(RGBA).zip(alphas.chunks_exact(RGBA)) {
        for c in 0..3 {
            let found = [(color[c] - alpha[c]).abs(), (color[3] - alpha[c]).abs(), alpha[c]];
            most = std::array::from_fn(|i| most[i].max(found[i]));
        }
    }
    most
}

#[test]
#[ignore = "needs a graphics card"]
fn the_alphas_of_a_white_cut_out_are_its_colours() {
    for use_gpu in [1, 0] {
        for (lateral, axial) in [(0.04, 0.0), (0.0, 0.8), (0.04, 0.8)] {
            for split in [false, true] {
                let [off, moved, largest] = compare(&params(use_gpu, lateral, axial), split);
                let name = format!("gpu {use_gpu} lateral {lateral} axial {axial} split {split}");
                assert!(off < 1e-4, "{name}: off by {off}");
                assert!(moved > 0.05 && largest <= 1.0001, "{name}: moved {moved}, largest {largest}");
            }
        }
    }
}

/// Barn doors and cat's eye darken the colours of lamps. None of the alphas may lose light with them.
#[test]
#[ignore = "needs a graphics card"]
fn the_alphas_lose_no_light() {
    for use_gpu in [1, 0] {
        for (lateral, axial) in [(0.04, 0.0), (0.0, 0.8), (0.04, 0.8)] {
            let covered = OpenBokehParams {
                catseye: 0.5,
                barndoors: 0.5,
                barndoors_top: 1.0,
                barndoors_bottom: 1.0,
                barndoors_left: 1.0,
                barndoors_right: 1.0,
                alpha_channel: 3,
                ..params(use_gpu, lateral, axial)
            };
            let (kept, lost) = (cut_out_below(&covered, true, 30.0), cut_out_below(&OpenBokehParams { light_loss: 1.0, ..covered }, true, 30.0));
            let half = kept.len() / 2;
            let apart = |from: usize, channels: std::ops::Range<usize>| {
                let pairs = kept[from..from + half].chunks_exact(RGBA).zip(lost[from..from + half].chunks_exact(RGBA));
                pairs.flat_map(|(a, b)| channels.clone().map(move |c| (a[c] - b[c]).abs())).fold(0.0f32, f32::max)
            };
            let name = format!("gpu {use_gpu} lateral {lateral} axial {axial}");
            assert!(apart(0, 0..3) > 0.05, "{name}: the colours lose no light");
            assert!(apart(0, 3..4) < 1e-6, "{name}: the alpha loses {}", apart(0, 3..4));
            assert!(apart(half, 0..3) < 1e-6, "{name}: the alphas of the colours lose {}", apart(half, 0..3));
        }
    }
}

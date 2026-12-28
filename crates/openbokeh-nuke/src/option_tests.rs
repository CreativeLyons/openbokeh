//! Checks the options on the node's front tab, in its own C++ code and without Nuke: Expand Depth, premultiplied, add
//! pixels, overscan, Highlight Boost and the views. What the node hands to the engine has to be right, and the same whether Nuke asks for the
//! picture at once or in pieces.
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use super::node_tests::compile;

/// Size of the canvas that all pictures lie on, and the part of it with the picture: left, bottom, right and top. Nothing is
/// known outside that part.
const CANVAS: [i32; 2] = [48, 40];
const PICTURE: [i32; 4] = [9, 7, 41, 33];
/// Places on the output menu.
const BOOST_VIEW: i32 = 1;
const SHAPE_VIEW: i32 = 2;
const FOCUS_VIEW: i32 = 3;
/// Views that are no longer on it.
const DISTANCE_VIEW: i32 = 6;
const MATTE_VIEW: i32 = 7;
const OVERLAY_VIEW: i32 = 8;
/// Place of the filter input on the aperture menu.
const FILTER_INPUT: i32 = 2;

/// The settings and sizes, as `Setup` in `tests/node_options.cpp`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Setup {
    expand: i32,
    premultiplied: i32,
    inverse_z: i32,
    preview: i32,
    output: i32,
    kernel: i32,
    add_pixels: i32,
    deep: i32,
    padding: i32,
    grow: f32,
    overscan: f32,
    focus: f32,
    max_kernel: f32,
    boost: f32,
    boost_edges: f32,
    boost_threshold: f32,
    towards_edges: i32,
    canvas: [i32; 2],
    picture: [i32; 4],
    format: [i32; 4],
    filter: [i32; 2],
    layers: i32,
    pieces: i32,
    uniform: i32,
    size: f32,
    doors: [f32; 6],
    field_curvature: f32,
    lateral: f32,
}

const PLAIN: Setup = Setup {
    expand: 0,
    premultiplied: 0,
    inverse_z: 0,
    preview: 0,
    output: 0,
    kernel: 0,
    add_pixels: 0,
    deep: 0,
    padding: 3,
    grow: 4.0,
    overscan: 1.0,
    focus: 5.0,
    max_kernel: 400.0,
    boost: 0.0,
    boost_edges: 1.0,
    boost_threshold: 0.7,
    towards_edges: 1,
    canvas: CANVAS,
    picture: PICTURE,
    format: PICTURE,
    filter: [0; 2],
    layers: 0,
    pieces: 0,
    uniform: 0,
    size: 30.0,
    doors: [0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    field_curvature: 0.0,
    lateral: 0.0,
};

/// Red, green, blue, alpha and depth.
type Pixel = [f32; 5];
type Light = [f32; 4];

/// What the node hands to the engine for a piece of the picture. Boxes are left, top, right and bottom from here on, with rows
/// that count from the top of the canvas.
struct Handed {
    depth_math: i32,
    overlay: i32,
    mode: i32,
    /// Radius of the even blur.
    size: f32,
    haperture: f32,
    /// Centre of the lens on the canvas.
    center: [f32; 2],
    area: [i32; 4],
    /// The picture, and one of the clear surfaces behind the focus if there are any.
    pictures: Vec<Picture>,
    /// Barn doors, their top, bottom, left and right, and the light loss.
    doors: Vec<f32>,
    lateral: f32,
    /// The channel that loses no light.
    alpha_channel: i32,
}

/// Light and distance per pixel, and for a pixel that is split the distance of its back, the coverage of its front and the
/// light of its back.
struct Picture {
    light: Vec<Light>,
    depth: Vec<f32>,
    back: Vec<Option<(f32, f32, Light)>>,
}

/// A piece of the picture: what the engine got, if it ran, and what the node drew. The engine that the tests use blurs
/// nothing.
struct Piece {
    handed: Option<Handed>,
    area: [i32; 4],
    drawn: Vec<Light>,
}

fn index(area: &[i32; 4], x: i32, y: i32) -> Option<usize> {
    let inside = (area[0]..area[2]).contains(&x) && (area[1]..area[3]).contains(&y);
    inside.then(|| ((y - area[1]) * (area[2] - area[0]) + x - area[0]) as usize)
}

impl Piece {
    fn drawn(&self, x: i32, y: i32) -> Light {
        self.drawn[index(&self.area, x, y).expect("a pixel of the piece")]
    }
    fn handed(&self) -> &Handed {
        self.handed.as_ref().expect("the engine runs")
    }
}

impl Handed {
    fn at(&self, x: i32, y: i32) -> Option<(Light, f32)> {
        index(&self.area, x, y).map(|i| (self.pictures[0].light[i], self.pictures[0].depth[i]))
    }
    /// Everything that the engine gets for a pixel.
    fn all(&self, x: i32, y: i32) -> Vec<(Light, f32, Option<(f32, f32, Light)>)> {
        let i = index(&self.area, x, y).expect("a pixel that the engine gets");
        self.pictures.iter().map(|picture| (picture.light[i], picture.depth[i], picture.back[i])).collect()
    }
    fn depth(&self, x: i32, y: i32) -> f32 {
        self.at(x, y).expect("a pixel that the engine gets").1
    }
}

/// Every pixel of a box, column and row.
fn places(area: [i32; 4]) -> impl Iterator<Item = (i32, i32)> {
    (area[1]..area[3]).flat_map(move |y| (area[0]..area[2]).map(move |x| (x, y)))
}

/// Turns a box with rows that count from the bottom into one with rows that count from the top, and back.
fn turned([left, bottom, right, top]: [i32; 4]) -> [i32; 4] {
    [left, CANVAS[1] - top, right, CANVAS[1] - bottom]
}

fn grown([left, top, right, bottom]: [i32; 4], by: i32) -> [i32; 4] {
    [left - by, top - by, right + by, bottom + by]
}

/// Makes a layer of the picture from the colour and depth at a column and row, and nonsense where nothing is known.
fn layer(pixel: impl Fn(i32, i32) -> Pixel) -> Vec<Pixel> {
    let known = turned(PICTURE);
    places([0, 0, CANVAS[0], CANVAS[1]]).map(|(x, y)| if index(&known, x, y).is_some() { pixel(x, y) } else { [f32::NAN; 5] }).collect()
}

/// Runs the node on layers of a picture, the nearest first. Without deep only the first counts.
fn run(setup: &Setup, layers: &[Vec<Pixel>], filter: &[Light], pieces: &[[i32; 4]]) -> Vec<Piece> {
    static PROGRAM: OnceLock<PathBuf> = OnceLock::new();
    let setup = Setup { layers: layers.len() as i32, pieces: pieces.len() as i32, ..*setup };
    // SAFETY: the settings are plain numbers without gaps, laid out as in C.
    let mut input = unsafe { std::slice::from_raw_parts(std::ptr::from_ref(&setup).cast::<u8>(), size_of::<Setup>()) }.to_vec();
    input.extend(pieces.iter().flat_map(|&piece| turned(piece)).flat_map(i32::to_ne_bytes));
    input.extend(layers.iter().flatten().flatten().chain(filter.iter().flatten()).flat_map(|value| value.to_ne_bytes()));
    let program = PROGRAM.get_or_init(|| compile("node_options"));
    let mut child = Command::new(program).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().expect("the program starts");
    child.stdin.take().expect("it reads").write_all(&input).expect("it takes the picture");
    let done = child.wait_with_output().expect("it ends");
    assert!(done.status.success(), "{}", String::from_utf8_lossy(&done.stderr));

    let mut values = done.stdout.chunks_exact(4).map(|bytes| u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
    let mut take = |count: usize| values.by_ref().take(count).collect::<Vec<u32>>();
    let whole = |values: &[u32]| values.iter().map(|&value| value as i32).collect::<Vec<i32>>();
    let floats = |values: Vec<u32>| values.into_iter().map(f32::from_bits).collect::<Vec<f32>>();
    let lights = |values: Vec<u32>| floats(values).chunks_exact(4).map(|v| [v[0], v[1], v[2], v[3]]).collect::<Vec<Light>>();
    // The corner that the areas of the engine and the centre of the lens count from.
    let size = whole(&take(4));
    let (left, top) = (size[0], CANVAS[1] - size[3]);
    let pixels = |area: &[i32; 4]| ((area[2] - area[0]) * (area[3] - area[1])) as usize;
    let mut found = Vec::new();
    for &area in pieces {
        let handed = (take(1)[0] == 1).then(|| {
            let options = whole(&take(3));
            let lens = floats(take(4));
            let at = whole(&take(8));
            let place = |at: &[i32]| [at[0] + left, at[1] + top, at[2] + left, at[3] + top];
            assert_eq!(place(&at[4..]), area, "another piece is rendered");
            let area = place(&at[..4]);
            let pictures = (0..take(1)[0]).map(|_| {
                let (light, depth) = (lights(take(pixels(&area) * 4)), floats(take(pixels(&area))));
                let count = take(1)[0] as usize;
                let split = take(count);
                assert!(split.windows(2).all(|pair| pair[0] < pair[1]), "the split pixels are not in order");
                let (distance, coverage, color) = (floats(take(count)), floats(take(count)), lights(take(count * 4)));
                let mut back = vec![None; depth.len()];
                for (i, &pixel) in split.iter().enumerate() {
                    back[pixel as usize] = Some((distance[i], coverage[i], color[i]));
                }
                Picture { light, depth, back }
            });
            // The doors come after the pictures.
            let pictures = pictures.collect();
            Handed {
                pictures,
                doors: floats(take(6)),
                lateral: floats(take(1))[0],
                alpha_channel: whole(&take(1))[0],
                depth_math: options[0],
                overlay: options[1],
                mode: options[2],
                size: lens[3],
                haperture: lens[0],
                center: [lens[1] + left as f32, lens[2] + top as f32],
                area,
            }
        });
        found.push(Piece { handed, area, drawn: lights(take(pixels(&area) * 4)) });
    }
    assert!(take(1).is_empty(), "more than expected");
    found
}

/// Runs the node on the whole picture at once, with the pixels that are added around it.
fn run_whole(setup: &Setup, layers: &[Vec<Pixel>]) -> Piece {
    run(setup, layers, &[], &[grown(turned(PICTURE), setup.add_pixels)]).remove(0)
}

/// An object from left to right and top to bottom, with one more pixel on every side that it half covers.
const OBJECT: [i32; 4] = [19, 15, 28, 24];

/// The object, not quite at the same distance everywhere, on a background without alpha that is far behind it.
fn object(x: i32, y: i32) -> Pixel {
    let alpha = if index(&OBJECT, x, y).is_some() { 1.0 } else if index(&grown(OBJECT, 1), x, y).is_some() { 0.5 } else { 0.0 };
    let depth = if alpha > 0.0 { 2.0 + 0.01 * (x + y) as f32 } else { 20.0 };
    [0.8 * alpha, 0.01 * x as f32, 0.01 * y as f32, alpha, depth]
}

/// Different light, alpha and distance in every pixel, from numbers that only look random.
fn mixed(x: i32, y: i32) -> Pixel {
    let number = |of: i32| ((x * 7919 + y * 104_729 + of * 1299 + x * y * 31) % 997) as f32 / 997.0;
    [number(1), number(2), number(3), number(4), 1.0 + 20.0 * number(5)]
}

fn is_close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-5 * b.abs()
}

#[test]
fn expand_depth_carries_the_object_on_past_its_edge() {
    let piece = run_whole(&Setup { expand: 1, ..PLAIN }, &[layer(object)]);
    let (soft, reached) = (grown(OBJECT, 1), grown(OBJECT, 1 + 6)); // One and a half times the size of 4.
    let mut beyond = 0;
    for (x, y) in places(piece.area) {
        let (light, depth) = piece.handed().at(x, y).expect("the whole picture");
        let from = object(x, y);
        assert_eq!(light, from[..4], "the light at {x} {y}");
        if index(&OBJECT, x, y).is_some() {
            assert!(is_close(depth, from[4]), "{depth} inside, at {x} {y}");
        } else if index(&reached, x, y).is_some() {
            assert!((2.3..2.6).contains(&depth), "{depth} at the edge, at {x} {y}, {}", index(&soft, x, y).is_some());
        } else {
            assert_eq!(depth, 20.0, "beyond the reach, at {x} {y}");
            beyond += 1;
        }
    }
    assert!(beyond > 100);
}

#[test]
fn expand_depth_reaches_into_an_infinite_background() {
    let on = |background: f32| {
        let picture = move |x, y| {
            let [r, g, b, a, depth] = object(x, y);
            [r, g, b, a, if a > 0.0 { depth } else { background }]
        };
        [0, 1].map(|preview| run_whole(&Setup { expand: 1, preview, ..PLAIN }, &[layer(picture)]))
    };
    let ([infinite, shown], [far, _]) = (on(f32::INFINITY), on(1e10));
    let reached = grown(OBJECT, 1 + 6);
    for (x, y) in places(infinite.area) {
        let depth = infinite.handed().depth(x, y);
        let right = if index(&reached, x, y).is_some() { far.handed().depth(x, y) } else { f32::INFINITY };
        assert_eq!(depth, right, "at {x} {y}");
        // The preview shows 0 for what is infinitely far.
        assert_eq!(shown.drawn(x, y)[0], if depth.is_finite() { depth } else { 0.0 }, "the preview at {x} {y}");
    }
    // What is there itself and infinitely far, such as a sky, stays there beside an object.
    let sky = |x, y| {
        let [r, g, b, a, depth] = object(x, y);
        if a > 0.0 { [r, g, b, a, depth] } else { [r, g, b, 1.0, f32::INFINITY] }
    };
    let piece = run_whole(&Setup { expand: 1, ..PLAIN }, &[layer(sky)]);
    for (x, y) in places(piece.area).filter(|&(x, y)| object(x, y)[3] == 0.0) {
        assert_eq!(piece.handed().depth(x, y), f32::INFINITY, "the sky at {x} {y}");
    }
}

#[test]
fn expand_depth_takes_inverse_depth_and_hands_over_distances() {
    let inverse = |x, y| {
        let [r, g, b, a, depth] = object(x, y);
        [r, g, b, a, 1.0 / depth]
    };
    let setup = Setup { inverse_z: 1, ..PLAIN };
    let (plain, expanded) = (run_whole(&setup, &[layer(inverse)]), run_whole(&Setup { expand: 1, ..setup }, &[layer(inverse)]));
    let distance = run_whole(&Setup { expand: 1, ..PLAIN }, &[layer(object)]);
    assert_eq!((plain.handed().depth_math, expanded.handed().depth_math, distance.handed().depth_math), (1, 0, 0));
    for (x, y) in places(plain.area) {
        assert_eq!(plain.handed().depth(x, y), inverse(x, y)[4]);
        let (found, right) = (expanded.handed().depth(x, y), distance.handed().depth(x, y));
        assert!(is_close(found, right), "{found} instead of {right} at {x} {y}");
    }
}

#[test]
fn premultiplied_depth_is_divided_by_the_alpha() {
    let times_alpha = |x, y| {
        let [r, g, b, a, depth] = object(x, y);
        [r, g, b, a, depth * a]
    };
    for (expand, reach) in [(0, 1), (1, 7)] {
        let setup = Setup { expand, ..PLAIN };
        let right = run_whole(&setup, &[layer(object)]);
        let found = run_whole(&Setup { premultiplied: 1, ..setup }, &[layer(times_alpha)]);
        for (x, y) in places(found.area) {
            // Where the alpha is 0 the depth is lost, and only Expand Depth brings one there.
            let right = if index(&grown(OBJECT, reach), x, y).is_some() { right.handed().depth(x, y) } else { 0.0 };
            let found = found.handed().depth(x, y);
            assert!(is_close(found, right), "{found} instead of {right} at {x} {y}, expand {expand}");
        }
    }
}

/// The pixel of the picture that is nearest to a place.
fn nearest(x: i32, y: i32) -> (i32, i32) {
    let [left, top, right, bottom] = turned(PICTURE);
    (x.clamp(left, right - 1), y.clamp(top, bottom - 1))
}

#[test]
fn added_pixels_repeat_the_edge_of_the_picture() {
    let solid = |x, y| {
        let [r, g, b, _, depth] = mixed(x, y);
        [r, g, b, 1.0, depth]
    };
    for deep in [0, 1] {
        let setup = Setup { add_pixels: 6, deep, ..PLAIN };
        let piece = run_whole(&setup, &[layer(solid)]);
        assert_eq!(piece.handed().area, grown(turned(PICTURE), 6), "the picture is as large as before");
        for (x, y) in places(piece.area) {
            let (u, v) = nearest(x, y);
            let from = solid(u, v);
            let (light, depth) = piece.handed().at(x, y).expect("the whole picture");
            assert_eq!((&light[..], depth), (&from[..4], from[4]), "at {x} {y}, deep {deep}");
            assert_eq!(piece.drawn(x, y), light, "drawn at {x} {y}, deep {deep}");
        }
    }
}

/// However many pixels are asked for, the picture grows by 2000 on a side at most, so that it still fits the memory.
#[test]
fn pixels_are_added_up_to_a_limit() {
    let known = turned(PICTURE);
    for (asked, added) in [(1999, 1999), (2000, 2000), (2001, 2000), (1_000_000_000, 2000), (-5, 0)] {
        let [left, top, ..] = grown(known, added);
        let corner = [left, top, left + 4, top + 4];
        let piece = run(&Setup { add_pixels: asked, ..PLAIN }, &[layer(mixed)], &[], &[corner]).remove(0);
        // The engine gets more than the piece on its other sides, but nothing lies past the edge.
        assert_eq!(piece.handed().area[..2], [left, top], "{asked}");
    }
}

/// A size of Expand Depth past its limit gives what the limit gives, without a table for every pixel of its reach.
#[test]
fn expand_depth_grows_up_to_a_limit() {
    let depths = |grow: f32| {
        let piece = run_whole(&Setup { expand: 1, grow, ..PLAIN }, &[layer(object)]);
        places(piece.area).map(|(x, y)| piece.handed().depth(x, y).to_bits()).collect::<Vec<_>>()
    };
    let most = depths(500.0);
    assert!(depths(4.0) != most);
    for grow in [501.0, 5000.0, 1e30, f32::INFINITY] {
        assert!(depths(grow) == most, "{grow}");
    }
}

/// A clear pane at a distance before an opaque wall at 40.
fn pane(distance: f32) -> [Vec<Pixel>; 2] {
    let wall = |x, y| {
        let [r, g, b, ..] = mixed(x, y);
        [r, g, b, 1.0, 40.0]
    };
    [layer(move |_, _| [0.1, 0.1, 0.1, 0.3, distance]), layer(wall)]
}

/// Strips and patches of glass behind the focus and before it, some of them at the edges of the picture and in its corners,
/// before a wall with steps in it.
fn panes() -> [Vec<Pixel>; 3] {
    let near = |x: i32, y: i32| [0.2, 0.1, 0.0, if (x / 3 + y / 5) % 3 == 0 { 0.6 } else { 0.0 }, 2.0];
    let far = |x: i32, y: i32| [0.0, 0.1, 0.1, if (x / 7 + y / 4) % 2 == 0 { 0.3 } else { 0.0 }, 8.0];
    let wall = |x: i32, y: i32| {
        let [r, g, b, ..] = mixed(x, y);
        [r, g, b, 1.0, if (x + y) / 11 % 2 == 0 { 40.0 } else { 15.0 }]
    };
    [layer(near), layer(far), layer(wall)]
}

#[test]
fn added_pixels_repeat_the_glass_at_the_edge() {
    let setup = Setup { add_pixels: 6, deep: 1, ..PLAIN };
    for (name, layers, pictures) in [("behind", pane(8.0).to_vec(), 2), ("before", pane(2.0).to_vec(), 1), ("panes", panes().to_vec(), 2)] {
        let (piece, plain) = (run_whole(&setup, &layers), run_whole(&Setup { add_pixels: 0, ..setup }, &layers));
        assert_eq!((piece.handed().pictures.len(), plain.handed().pictures.len()), (pictures, pictures), "{name}: the glass is not split off");
        assert!(plain.handed().pictures.iter().any(|picture| picture.back.iter().any(Option::is_some)), "{name}: nothing is split");
        for (x, y) in places(piece.area) {
            let (u, v) = nearest(x, y);
            assert_eq!(piece.drawn(x, y), plain.drawn(u, v), "{name}: drawn at {x} {y}");
            assert_eq!(piece.handed().all(x, y), plain.handed().all(u, v), "{name}: at {x} {y}");
        }
    }
}

#[test]
fn glass_in_pieces_is_the_same_as_the_whole() {
    // Whether glass is split off depends on up to 12 pixels around it, so a piece needs at least those.
    const REACH: i32 = 12;
    for add_pixels in [3, 7] {
        let setup = Setup { add_pixels, deep: 1, padding: REACH + 1, ..PLAIN };
        let whole = run_whole(&setup, &panes());
        let [left, top, right, bottom] = whole.area;
        for (width, height) in [(5, 4), (right - left, 3)] {
            let pieces: Vec<[i32; 4]> = (top..bottom)
                .step_by(height)
                .flat_map(|y| (left..right).step_by(width as usize).map(move |x| [x, y, (x + width).min(right), (y + height as i32).min(bottom)]))
                .collect();
            for piece in run(&setup, &panes(), &[], &pieces) {
                let sure = grown(piece.area, 1);
                for (x, y) in places(whole.area).filter(|&(x, y)| index(&sure, x, y).is_some()) {
                    // A piece without any glass has no picture of it.
                    let (found, right) = (piece.handed().all(x, y), whole.handed().all(x, y));
                    assert_eq!(found[0], right[0], "{:?}, at {x} {y}", piece.area);
                    let glass = |all: &[(Light, f32, Option<(f32, f32, Light)>)]| all.get(1).map_or([0.0; 4], |glass| glass.0);
                    assert_eq!(glass(&found), glass(&right), "glass of {:?}, at {x} {y}", piece.area);
                    if found.len() == right.len() {
                        assert_eq!(found, right, "{:?}, at {x} {y}", piece.area);
                    }
                }
                assert!(places(piece.area).all(|(x, y)| piece.drawn(x, y) == whole.drawn(x, y)), "drawn in {:?}", piece.area);
            }
        }
    }
}

#[test]
fn a_picture_in_pieces_is_the_same_as_the_whole() {
    let options = [
        ("plain", PLAIN),
        ("expand", Setup { expand: 1, ..PLAIN }),
        ("expand, premultiplied, 1/z", Setup { expand: 1, premultiplied: 1, inverse_z: 1, ..PLAIN }),
        ("add pixels", Setup { add_pixels: 6, ..PLAIN }),
        ("add pixels, premultiplied", Setup { add_pixels: 6, premultiplied: 1, ..PLAIN }),
        ("add pixels, expand", Setup { add_pixels: 6, expand: 1, ..PLAIN }),
        ("add pixels, deep", Setup { add_pixels: 6, deep: 1, ..PLAIN }),
        ("depth preview", Setup { add_pixels: 6, expand: 1, preview: 1, ..PLAIN }),
        ("add pixels, deep, field curvature", Setup { add_pixels: 6, deep: 1, field_curvature: 0.7, ..PLAIN }),
        ("field curvature view", Setup { add_pixels: 6, output: DISTANCE_VIEW, field_curvature: -0.7, ..PLAIN }),
        ("focus view", Setup { add_pixels: 6, output: FOCUS_VIEW, field_curvature: -0.7, ..PLAIN }),
        ("distance view", Setup { add_pixels: 6, expand: 1, output: DISTANCE_VIEW, ..PLAIN }),
    ];
    for (name, setup) in options {
        // Deep pixels that are not opaque would be split by what lies around them.
        let picture = layer(|x, y| {
            let [r, g, b, a, depth] = mixed(x, y);
            [r, g, b, if setup.deep == 1 { 1.0 } else { a }, depth]
        });
        let picture = [picture];
        let whole = run_whole(&setup, &picture);
        // Pieces of 5 by 4 pixels, so that some lie in the added pixels alone, and rows.
        let [left, top, right, bottom] = whole.area;
        for (width, height) in [(5, 4), (right - left, 3)] {
            let pieces: Vec<[i32; 4]> = (top..bottom)
                .step_by(height)
                .flat_map(|y| (left..right).step_by(width as usize).map(move |x| [x, y, (x + width).min(right), (y + height as i32).min(bottom)]))
                .collect();
            for piece in run(&setup, &picture, &[], &pieces) {
                for (x, y) in places(piece.area) {
                    let (found, expected) = (piece.drawn(x, y), whole.drawn(x, y));
                    assert!(found.iter().zip(expected).all(|(&a, b)| is_close(a, b)), "{name}: drawn at {x} {y}: {found:?}, whole {expected:?}");
                }
                assert_eq!(piece.handed.is_some(), whole.handed.is_some(), "{name}");
                let Some(handed) = &piece.handed else { continue };
                assert_eq!((handed.center, handed.haperture), (whole.handed().center, whole.handed().haperture), "{name}: the lens");
                // The padding comes along, but for what lies outside the picture.
                let wanted = grown(piece.area, setup.padding);
                for (x, y) in places(whole.area).filter(|&(x, y)| index(&wanted, x, y).is_some()) {
                    assert!(handed.at(x, y).is_some(), "{name}: {x} {y} is missing for {:?}", piece.area);
                }
                for (x, y) in places(handed.area) {
                    let ((light, depth), (right_light, right_depth)) = (handed.at(x, y).expect("inside"), whole.handed().at(x, y).expect("inside"));
                    assert!(light == right_light && is_close(depth, right_depth), "{name}: {light:?} {depth} at {x} {y}, whole {right_light:?} {right_depth}");
                }
            }
        }
    }
}

#[test]
fn overscan_and_added_pixels_keep_the_lens_on_the_format() {
    // A format that is not the picture.
    let setup = Setup { format: [5, 3, 45, 27], ..PLAIN };
    let center = [25.0, CANVAS[1] as f32 - 15.0];
    for (overscan, add_pixels) in [(1.0, 0), (1.25, 0), (1.0, 6), (1.25, 6)] {
        let piece = run_whole(&Setup { overscan, add_pixels, ..setup }, &[layer(mixed)]);
        assert!(is_close(piece.handed().haperture, 36.0 / overscan), "{}", piece.handed().haperture);
        assert_eq!(piece.handed().center, center, "overscan {overscan}, {add_pixels} pixels added");
    }
}

/// Light that goes far above the threshold in some channels and pixels and stays below it in others.
fn bright(x: i32, y: i32) -> Pixel {
    let [r, g, b, a, depth] = mixed(x, y);
    [3.0 * r, 1.5 * g, 0.9 * b, a, depth]
}

/// What the bloom of Nuke's Bokeh node makes of a value at a pixel, with the sums in the order of the node.
fn nukes_bloom(value: f32, x: i32, y: i32, amount: f32, overscan: f32) -> f32 {
    let [left, top, right, bottom] = turned(PICTURE);
    let from_centre = |at: i32, low: i32, high: i32| (at - low) as f32 - 0.5 * (high - low) as f32;
    let u = from_centre(x, left, right) * (2.0 / ((right - left) as f32 * overscan));
    // Rows count from the top here, and the node measures to their lower side.
    let v = (from_centre(y, top, bottom) + 1.0) * (2.0 / ((bottom - top) as f32 * overscan));
    let share = amount * (u * u + v * v).min(1.0);
    value * (1.0 + if value > 0.7 { share * (value - 0.7) / value } else { 0.0 })
}

#[test]
fn highlight_boost_is_the_bloom_of_nukes_bokeh_by_default() {
    for (boost, overscan) in [(0.0, 1.0), (0.4, 1.0), (1.0, 1.0), (1.0, 1.25), (3.0, 1.0)] {
        let piece = run_whole(&Setup { boost, overscan, ..PLAIN }, &[layer(bright)]);
        let mut brighter = 0;
        for (x, y) in places(piece.area) {
            let from = bright(x, y);
            let light = piece.handed().at(x, y).expect("the whole picture").0;
            for c in 0..3 {
                let right = nukes_bloom(from[c], x, y, boost, overscan);
                assert!(is_close(light[c], right), "{} instead of {right} at {x} {y}, boost {boost}", light[c]);
                assert!(from[c] > 0.7 || light[c] == from[c], "light below the threshold changes at {x} {y}");
                brighter += i32::from(light[c] > from[c]);
            }
            assert_eq!(light[3], from[3], "the alpha at {x} {y}");
        }
        assert_eq!(brighter > 100, boost > 0.0, "{brighter} values are brighter with boost {boost}");
    }
}

#[test]
fn highlight_boost_away_from_the_edges_is_the_same_everywhere() {
    const BOOST: f32 = 2.0;
    for (name, threshold, setup) in [
        ("off", 0.7, Setup { towards_edges: 0, ..PLAIN }),
        ("off, whatever the slider says", 0.7, Setup { towards_edges: 0, boost_edges: 0.5, ..PLAIN }),
        ("at 0", 0.7, Setup { boost_edges: 0.0, ..PLAIN }),
        ("below 0", 0.7, Setup { boost_edges: -1.0, ..PLAIN }),
        ("another threshold", 1.2, Setup { towards_edges: 0, boost_threshold: 1.2, ..PLAIN }),
        ("no threshold", 0.0, Setup { towards_edges: 0, boost_threshold: 0.0, ..PLAIN }),
        ("a threshold below 0", 0.0, Setup { towards_edges: 0, boost_threshold: -1.0, ..PLAIN }),
    ] {
        let piece = run_whole(&Setup { boost: BOOST, ..setup }, &[layer(bright)]);
        for (x, y) in places(piece.area) {
            let from = bright(x, y);
            let light = piece.handed().at(x, y).expect("the whole picture").0;
            for c in 0..3 {
                let right = from[c] + BOOST * (from[c] - threshold).max(0.0);
                assert!(is_close(light[c], right), "{name}: {} instead of {right} at {x} {y}", light[c]);
            }
            assert_eq!(light[3], from[3], "{name}: the alpha at {x} {y}");
        }
    }
}

#[test]
fn highlight_boost_goes_evenly_from_everywhere_to_the_edges() {
    let on = |boost_edges| run_whole(&Setup { boost: 1.0, boost_edges, ..PLAIN }, &[layer(bright)]);
    let (everywhere, half, edges, beyond) = (on(0.0), on(0.5), on(1.0), on(7.0));
    for (x, y) in places(half.area) {
        let [all, middle, outside, past] = [&everywhere, &half, &edges, &beyond].map(|piece| piece.handed().at(x, y).expect("inside").0);
        assert_eq!(past, outside, "past the end of the slider at {x} {y}");
        for c in 0..3 {
            assert!(is_close(middle[c], 0.5 * (all[c] + outside[c])), "{} between {} and {} at {x} {y}", middle[c], all[c], outside[c]);
        }
    }
}

#[test]
fn highlight_boost_keeps_split_pixels_together() {
    // Bright glass before a bright wall. The front is what the back leaves of the whole pixel, so both gain by the same part.
    let lit = panes().map(|layer| layer.into_iter().map(|[r, g, b, a, depth]| [4.0 * r, 4.0 * g, 4.0 * b, a, depth]).collect::<Vec<Pixel>>());
    let deep = Setup { deep: 1, ..PLAIN };
    let plain = run_whole(&deep, &lit);
    for towards_edges in [0, 1] {
        let boosted = run_whole(&Setup { boost: 1.5, towards_edges, ..deep }, &lit);
        let mut split = 0;
        for (x, y) in places(plain.area) {
            let (before, after) = (&plain.handed().all(x, y)[0], &boosted.handed().all(x, y)[0]);
            assert_eq!((before.1, before.2.map(|back| (back.0, back.1))), (after.1, after.2.map(|back| (back.0, back.1))), "another split at {x} {y}");
            let (Some((.., back)), Some((.., back_after))) = (before.2, after.2) else { continue };
            for c in 0..3 {
                if before.0[c] > 0.0 {
                    let gain = after.0[c] / before.0[c];
                    assert!(is_close(back_after[c], back[c] * gain), "the back at {x} {y} gains {} and its pixel {gain}", back_after[c] / back[c]);
                    split += i32::from(gain > 1.01);
                }
            }
        }
        assert!(split > 100, "hardly a split pixel is bright");
    }
}

#[test]
fn the_view_of_highlight_boost_shows_the_added_light_alone() {
    for (towards_edges, deep) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        let setup = Setup { towards_edges, deep, ..PLAIN };
        let picture = [layer(|x, y| { let [r, g, b, _, depth] = bright(x, y); [r, g, b, 1.0, depth] })];
        let [plain, boosted, added] = [setup, Setup { boost: 1.0, ..setup }, Setup { boost: 1.0, output: BOOST_VIEW, ..setup }].map(|setup| run_whole(&setup, &picture));
        let none = run_whole(&Setup { output: BOOST_VIEW, ..setup }, &picture);
        for (x, y) in places(plain.area) {
            let [plain, boosted, added, none] = [&plain, &boosted, &added, &none].map(|piece| piece.handed().at(x, y).expect("inside").0);
            for c in 0..3 {
                assert!((plain[c] + added[c] - boosted[c]).abs() < 1e-5, "{} and {} are not {} at {x} {y}", plain[c], added[c], boosted[c]);
                assert_eq!(none[c], 0.0, "light without a boost at {x} {y}");
            }
        }
    }
}

#[test]
fn the_views_show_distance_blur_and_sides_of_the_focus() {
    // Distances from 1 to 9 around a focus of 5, and one that is exactly in focus.
    let picture = |x: i32, _| [0.1, 0.2, 0.3, 0.4, 1.0 + ((x - PICTURE[0]) % 17) as f32 * 0.5];
    let inverse = |x, y| {
        let [r, g, b, a, depth] = picture(x, y);
        [r, g, b, a, 1.0 / depth]
    };
    // The largest blur has a radius of 2, and a pixel of blur for each unit of distance. The values go on past 1.
    let setup = Setup { max_kernel: 4.0, ..PLAIN };
    let view = |setup: Setup, layers: &[Vec<Pixel>]| {
        let piece = run_whole(&setup, layers);
        assert!(piece.handed.is_none(), "a view is blurred");
        piece
    };
    let distance = view(Setup { output: DISTANCE_VIEW, ..setup }, &[layer(picture)]);
    let matte = view(Setup { output: MATTE_VIEW, ..setup }, &[layer(picture)]);
    let preview = view(Setup { preview: 1, output: MATTE_VIEW, ..setup }, &[layer(picture)]);
    let preview_inverse = view(Setup { preview: 1, inverse_z: 1, ..setup }, &[layer(inverse)]);
    for (x, y) in places(distance.area) {
        let depth = picture(x, y)[4];
        let blur = 5.0 - depth;
        let focus = f32::from(blur == 0.0);
        assert_eq!(distance.drawn(x, y), [focus, blur.max(0.0) / 2.0, (-blur).max(0.0) / 2.0, 0.0], "distance at {x} {y}");
        assert_eq!(matte.drawn(x, y), [0.0, f32::from(blur > 0.0), f32::from(blur <= 0.0), 0.0], "matte at {x} {y}");
        for (found, name) in [(preview.drawn(x, y), "z"), (preview_inverse.drawn(x, y), "1/z")] {
            assert!(found[..3].iter().all(|&value| is_close(value, depth)) && found[3] == 0.4, "preview of {name} at {x} {y}: {found:?}");
        }
    }
    let grown = view(Setup { preview: 1, expand: 1, ..PLAIN }, &[layer(object)]);
    let handed = run_whole(&Setup { expand: 1, ..PLAIN }, &[layer(object)]);
    assert!(places(grown.area).all(|(x, y)| grown.drawn(x, y)[0] == handed.handed().depth(x, y)), "the preview shows another depth than is used");

    let overlay = run_whole(&Setup { output: OVERLAY_VIEW, ..setup }, &[layer(picture)]);
    assert_eq!((overlay.handed().overlay, handed.handed().overlay), (1, 0));
}

#[test]
fn the_views_show_where_the_bent_focus_lies() {
    let picture = |x: i32, _| [0.1, 0.2, 0.3, 0.4, 1.0 + ((x - PICTURE[0]) % 17) as f32 * 0.5];
    let [left, top, right, bottom] = turned(PICTURE);
    let half = [(right - left) as f32 / 2.0, (bottom - top) as f32 / 2.0];
    for field_curvature in [0.8, -0.8] {
        let setup = Setup { max_kernel: 4.0, field_curvature, ..PLAIN };
        let [distance, matte] = [DISTANCE_VIEW, MATTE_VIEW].map(|output| run_whole(&Setup { output, ..setup }, &[layer(picture)]));
        for (x, y) in places(distance.area) {
            let from = [(x - left) as f32 + 0.5 - half[0], (y - top) as f32 + 0.5 - half[1]];
            let part = 0.8 * (from[0].powi(2) + from[1].powi(2)) / (half[0].powi(2) + half[1].powi(2));
            let bend = if field_curvature > 0.0 { 1.0 + part } else { 1.0 / (1.0 + part) };
            // The stand-in for the engine has a pixel of blur for each unit of distance.
            let blur = (5.0 - picture(x, y)[4] * bend) * bend;
            let [_, near, far, _] = distance.drawn(x, y);
            assert!((near - blur.max(0.0) / 2.0).abs() < 1e-4 && (far - (-blur).max(0.0) / 2.0).abs() < 1e-4, "{near} and {far} at {x} {y}, blur {blur}");
            assert!(blur.abs() < 1e-4 || matte.drawn(x, y) == [0.0, f32::from(blur > 0.0), f32::from(blur <= 0.0), 0.0], "matte at {x} {y}");
        }
    }
}

/// What the focus view draws.
const RED: Light = [1.0, 0.0, 0.0, 0.0];
const GREEN: Light = [0.0, 1.0, 0.0, 0.0];
const BLUE: Light = [0.0, 0.0, 1.0, 0.0];
const NOTHING: Light = [0.0; 4];

#[test]
fn the_focus_view_is_green_in_focus_red_in_front_and_blue_behind() {
    // Every column lies a little farther away, with the focus in the middle one.
    let picture = |x: i32, y: i32| [0.5, 0.5, 0.5, if y % 2 == 0 { 1.0 } else { 0.0 }, 5.0 + (x - 25) as f32 * 0.02];
    let setup = Setup { output: FOCUS_VIEW, ..PLAIN };
    let view = run_whole(&setup, &[layer(picture)]);
    assert!(view.handed.is_none(), "a view is blurred");
    // Pure colours, whatever the picture: red up to somewhere before the focus, green around it, then blue.
    let of_column = |x: i32| view.drawn(x, view.area[1]);
    let columns: Vec<_> = (view.area[0]..view.area[2]).map(of_column).collect();
    let [red, green, blue] = [RED, GREEN, BLUE].map(|colour| columns.iter().filter(|&&found| found == colour).count());
    assert!(red > 0 && green > 0 && blue > 0 && red + green + blue == columns.len(), "{columns:?}");
    assert!(columns[..red].iter().all(|&found| found == RED) && columns[red + green..].iter().all(|&found| found == BLUE));
    assert_eq!(of_column(25), GREEN);
    assert!(places(view.area).all(|(x, y)| view.drawn(x, y) == of_column(x)));
    let known = turned(PICTURE);
    let halves = run(&setup, &[layer(picture)], &[], &[[known[0], known[1], 20, known[3]], [20, known[1], known[2], known[3]]]);
    for (x, y) in places(view.area) {
        assert_eq!(halves[usize::from(x >= 20)].drawn(x, y), view.drawn(x, y));
    }
    let even = run_whole(&Setup { uniform: 1, ..setup }, &[layer(picture)]);
    assert!(places(even.area).all(|(x, y)| even.drawn(x, y) == RED), "in Uniform");
}

#[test]
fn the_focus_view_has_the_colour_that_covers_most_of_a_pixel() {
    // Glass or a hair that covers a part of the pixel, before something solid behind the focus, and nothing below that.
    let front = |covers: f32| layer(move |x, _| if x < 25 { [0.5 * covers, 0.5 * covers, 0.5 * covers, covers, 2.0] } else { [0.0; 5] });
    let back = layer(|_, y| if y < 20 { [0.5, 0.5, 0.5, 1.0, 9.0] } else { [0.0; 5] });
    let setup = Setup { output: FOCUS_VIEW, deep: 1, ..PLAIN };
    let alone = [front(0.3), back.clone()].map(|only| run_whole(&setup, &[only]));
    for (covers, add_pixels) in [(0.05, 0), (0.3, 0), (0.6, 0), (0.9, 6)] {
        let mixed = run_whole(&Setup { add_pixels, ..setup }, &[front(covers), back.clone()]);
        for (x, y) in places(alone[0].area) {
            let [before, behind] = [&alone[0], &alone[1]].map(|view| view.drawn(x, y));
            assert!([RED, NOTHING].contains(&before) && [BLUE, NOTHING].contains(&behind), "{before:?} {behind:?} at {x} {y}");
            let most = if before == RED && (covers > 0.5 || behind == NOTHING) { RED } else { behind };
            assert_eq!(mixed.drawn(x, y), most, "at {x} {y}, covers {covers}");
        }
        // The pixels that are added repeat the edge.
        let [left, top, ..] = alone[0].area;
        assert_eq!(mixed.drawn(left - add_pixels, top), mixed.drawn(left, top));
    }
}

#[test]
fn the_filter_view_shows_the_aperture_in_the_middle_of_the_format() {
    // 24 pixels high and 32 wide, so there are 4 pixels on both sides of the aperture.
    let format = [9, 8, 41, 32];
    let setup = Setup { output: SHAPE_VIEW, format, ..PLAIN };
    let [left, top, ..] = turned(format);
    let piece = run_whole(&setup, &[layer(mixed)]);
    for (x, y) in places(piece.area) {
        let (u, v) = (x - left - 4, y - top);
        let shape = if index(&[0, 0, 24, 24], u, v).is_some() { [(u + 1) as f32, (v + 1) as f32, 0.0, 1.0] } else { [0.0; 4] };
        assert_eq!(piece.drawn(x, y), shape, "at {x} {y}");
    }

    // An image of 4 by 2 pixels on the filter input fills the width, with a quarter of the height left on both sides.
    let filter: Vec<Light> = (0..8).map(|i| [i as f32 + 1.0, 0.5, 0.25, 1.0]).collect();
    let setup = Setup { kernel: FILTER_INPUT, filter: [4, 2], ..setup };
    let piece = run(&setup, &[layer(mixed)], &filter, &[turned(PICTURE)]).remove(0);
    for (x, y) in places(piece.area) {
        let (u, v) = (x - left - 4, y - top - 6);
        let shape = index(&[0, 0, 24, 12], u, v).map_or([0.0; 4], |_| filter[(v / 6 * 4 + u / 6) as usize]);
        assert_eq!(piece.drawn(x, y), shape, "of the input, at {x} {y}");
    }
}

/// In Uniform the test program gives the image no depth channel, and stops when the node asks for one.
#[test]
fn an_even_blur_needs_no_depth() {
    let uniform = Setup { uniform: 1, ..PLAIN };
    // Options that would read the depth or the alpha for it do nothing.
    for setup in [uniform, Setup { expand: 1, premultiplied: 1, preview: 1, ..uniform }, Setup { add_pixels: 6, ..uniform }] {
        let piece = run_whole(&setup, &[layer(mixed)]);
        assert_eq!((piece.handed().mode, piece.handed().size, piece.handed().pictures.len()), (2, 15.0, 1));
        for (x, y) in places(piece.area) {
            let (u, v) = nearest(x, y);
            assert_eq!(piece.handed().at(x, y).expect("the whole picture").0, mixed(u, v)[..4], "at {x} {y}");
        }
    }
    assert_eq!(run_whole(&PLAIN, &[layer(mixed)]).handed().mode, 0);
}

#[test]
fn an_even_blur_flattens_the_deep() {
    let setup = Setup { deep: 1, ..PLAIN };
    let (depth, uniform) = (run_whole(&setup, &panes()), run_whole(&Setup { uniform: 1, ..setup }, &panes()));
    assert!(depth.handed().pictures.len() == 2 && depth.handed().pictures[0].back.iter().any(Option::is_some), "nothing to flatten");
    assert_eq!(uniform.handed().pictures.len(), 1, "the glass is split off");
    assert!(uniform.handed().pictures[0].back.iter().all(Option::is_none), "pixels are split");
    let layers = panes();
    for (i, (x, y)) in places([0, 0, CANVAS[0], CANVAS[1]]).enumerate().filter(|&(_, (x, y))| index(&uniform.area, x, y).is_some()) {
        let (mut light, mut through) = ([0.0; 4], 1.0);
        for pixel in layers.iter().map(|layer| layer[i]).filter(|pixel| pixel[3] > 0.0) {
            light.iter_mut().zip(pixel).for_each(|(sum, value)| *sum += through * value);
            through *= 1.0 - pixel[3];
        }
        let found = uniform.handed().at(x, y).expect("the whole picture").0;
        assert!(found.iter().zip(light).all(|(a, b)| (a - b).abs() < 1e-5), "{found:?} instead of {light:?} at {x} {y}");
    }
}

#[test]
fn the_barn_doors_and_the_light_loss_reach_the_engine() {
    let doors = [0.5, 0.1, 0.2, 0.3, 0.4, 0.6];
    let piece = run_whole(&Setup { doors, ..PLAIN }, &[layer(object)]);
    assert_eq!(piece.handed().doors, doors);
    // The alpha is the last of the four channels, and stays as it is.
    assert_eq!(piece.handed().alpha_channel, 3);
}

#[test]
fn the_lateral_aberration_goes_from_minus_one_to_one() {
    let most = opendefocus::limits::LATERAL;
    for (slider, amount) in [(1.0, most), (-1.0, -most), (0.4, 0.4 * most), (0.0, 0.0)] {
        let piece = run_whole(&Setup { lateral: slider, ..PLAIN }, &[layer(object)]);
        assert!((piece.handed().lateral - amount).abs() < 1e-8, "{} at {slider}", piece.handed().lateral);
    }
}

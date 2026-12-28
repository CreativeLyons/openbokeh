//! Steadies what a deep image tells about the surfaces behind a narrow blurred one, such as the wires of a fence.
//!
//! Renderers build a pixel from samples that lie up to two pixels around it. In a pixel that a wire nearly fills, the few
//! samples that got past the wire all lie to its side, so the back they give belongs a pixel or two away: straight edges
//! behind the wire get notches and bright dashes. Here such a back is made again from the backs around it, each put where
//! its samples lie, and averaged along the edge that runs through them and hardly across it. Where the wire fills a pixel
//! completely, the back is filled in between those on either side.
use crate::parallel::{map_bands, run_all, thread_count};
use crate::runners::adaptive::{
    AROUND_WHITE, DOUBT_STEPS, FRONT_ALONE, FRONT_DOUBTED, FRONT_FADED, LightAround, SurfaceBehind,
};
use ndarray::{Array2, Array3};
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};

/// Largest blur radius in pixels of a back that is steadied. More blur hides the notches by itself.
const MOST_BLUR: f32 = 7.0;
/// A back that shows less than this part of what the most open pixel around it shows is replaced, and one above
/// [`OPEN_ABOVE`] stays as it is. Behind an even veil all samples lie where they should, however little shows.
const OPEN_BELOW: f32 = 0.25;
/// See [`OPEN_BELOW`].
const OPEN_ABOVE: f32 = 0.6;
/// Reach in pixels of the average that replaces a back.
const REACH: isize = 3;
/// Farthest a missing back may be from the known ones on either side of it.
const FILL_SPAN: isize = 12;
/// Directions in which the known backs on either side of a missing one are compared.
const FILL_DIRECTIONS: usize = 8;
/// Squared difference in colour between the two sides that counts as none.
const FILL_EVEN: f32 = 0.03 * 0.03;
/// Weight of the squared difference in blur radius between the two sides beside that in colour.
const FILL_BLUR: f32 = 0.0004;
/// A surface that is blurred this many times less than the front, but more than [`MOST_BLUR`], lies between the front and
/// the backs, and may be what the front hides.
const FILL_BETWEEN: f32 = 1.5;
/// Blur radius in pixels from which a back that lies on both sides of a missing one starts to be taken for a surface that runs
/// on there, so that sharper backs are not filled in over it, and from which it is surely. And how many pixels less blurred such
/// a back is from which it counts less, and from which not at all. All at once, the edge of a desk changed its colour from one
/// frame of a focus pull to the next.
const FILL_NEARER: [f32; 2] = [3.0, 6.0];
const FILL_SHARPER: [f32; 2] = [1.0, 3.0];
/// Blur radius in pixels of a wide front from which what it hides is filled in, more and more until it is entirely. In a focus
/// pull every blur changes by the same number of pixels, so a limit has to be a way of some pixels, or all that a front hides
/// comes and goes with one frame.
const FILL_FRONT: [f32; 2] = [6.0, 8.0];
/// Width in pixels of a front up to which it is a thin one, for which that begins at [`MOST_BLUR`], and from which it is a wide
/// one. Filled in sooner, bright specks lit up between hairs for a frame.
const FILL_WIDE: [f32; 2] = [4.0, 6.0];
/// Blur radius in pixels of the backs around a missing one from which it is handed over to `adaptive_prepare.wgsl`, bit by bit
/// until [`MOST_BLUR`].
const DOUBT_BLUR: f32 = 5.0;
/// Difference in CoC between two known backs near a missing one from which that starts to be handed over behind a wide front,
/// and from which it is entirely. In pixels, as a focus pull hardly changes it: the leg of a chair ended in the wall behind it
/// for a few frames.
const DOUBT_APART: [f32; 2] = [1.0, 3.0];
/// Pixels past the nearest known back up to which another one tells that, and from which not at all. With only the nearest, the
/// wall was filled in here and there beside the end of the leg, as dark specks.
const DOUBT_REACH: [f32; 2] = [4.0, 9.0];
/// Width in pixels of a front up to which the backs filled in behind it stay sharp, and from which they are blurred fully.
/// What runs on behind a narrow front is seen on both sides of it. The same as in `adaptive_prepare.wgsl`.
const GUESS_WIDTH: [f32; 2] = [20.0, 32.0];
/// Distances in pixels to the nearest known back from which that blur starts, and from which it grows as fast as the
/// distance, so that the fill joins what is seen without a seam. A pixel less than in `adaptive_prepare.wgsl`, whose seeds
/// lie a pixel before the edge.
const GUESS_START: [f32; 2] = [1.0, 7.0];
/// Blur radius in pixels that the added blur nears deep inside. That is enough to hide the scraps, and with more a long edge
/// that runs on behind a very wide front got a bulge. The same as in `adaptive_prepare.wgsl`.
const GUESS_MOST: f32 = 12.0;
/// Blur radius in pixels of the back up to which the fill behind a wide front is led over to what is seen beside it, and from
/// which not at all. Sharp, a fill that misses that colour showed the outline of the front as a hard, stepped line. The same
/// as in `adaptive_prepare.wgsl`.
const GUESS_SHARP: [f32; 2] = [1.0, 3.0];
/// Blur radius in pixels of a known back up to which it counts fully as seen beside a front, and from which not at all, well
/// below [`MOST_BLUR`], where it stops being known. In a focus pull the smooth colour jumped as that dropped out.
const SEEN_SHARP: [f32; 2] = [1.0, 5.0];
/// Part of a pixel that shows its back from which this counts for the backs beside it, and from which fully.
const HELD_OPEN: [f32; 2] = [0.5, 0.95];
/// Reach in pixels of the average of those that a split pixel's back is led over to, and how far.
const HELD_REACH: isize = 1;
const HELD_SHARE: f32 = 0.25;
/// Change that this makes, as a part of the light, from which it counts less, and from which not at all. So a bright dot is
/// held down, and a dark back is not lit up by a bright railing beside it.
const HELD_CHANGE: [f32; 2] = [0.2, 0.5];
/// Radius in pixels of the ring that tells whether a front is wide, how deep inside the front its centre lies, and the share of
/// the ring on the front up to which it counts as narrow, and from which as wide. The same as in `adaptive_prepare.wgsl`.
const RING: f32 = 8.0;
const RING_DEPTH: f32 = 13.0;
const RING_SHARE: [f32; 2] = [0.65, 0.95];
/// Points on the ring, and directions to each side in which it is tried, 30 degrees apart.
const RING_POINTS: usize = 12;
const RING_TURNS: isize = 2;
/// Where the CoC of a pixel lies between that of a hidden surface, at 0, and that of the front which hides it, at 1, from which
/// it starts to belong to that front, and from which it does entirely.
const ON_FRONT: [f32; 2] = [0.3, 0.6];
/// All steps of 30 degrees around.
const ALL_TURNS: std::ops::RangeInclusive<isize> = -5..=6;
/// Pixels past the nearest known back that count for the smooth colour.
const SEEN_PAST: f32 = 4.0;
/// Light, as a multiple of what is usual around it, from which a known back hardly counts for the smooth colour. A thin bright
/// rim that ends at a front lit up all that is filled in along the edge of the front.
const SEEN_LIMIT: f32 = 3.5;
/// Distance in pixels to the nearest known back up to which the smooth colour counts fully, and from which not at all.
const SEEN_DEPTH: [f32; 2] = [3.0, 7.0];
/// Difference between the two sides of a front, as a share of the light, up to which what is filled in between them is sure,
/// and from which it is not.
const SURE_APART: [f32; 2] = [0.1, 0.4];
/// Average sureness around a pixel up to which the smooth colour counts fully, and from which not at all. A line that runs on
/// behind the front, sure along all of it, got a gap in the smooth colour.
const SURE_KEEPS: [f32; 2] = [0.3, 0.7];
/// Reach in pixels of that average, and the filled pixels in it below which the sureness counts less.
const SURE_REACH: isize = 2;
const SURE_COUNT: f32 = 12.0;
/// Distance in pixels to the nearest known back up to which the sureness does not count, and from which fully. Right at the
/// front what is seen beside it says more than two sides that happen to agree.
const SURE_DEPTH: [f32; 2] = [1.0, 3.0];
/// Coverage of the front in a pixel whose back is filled in: just not opaque.
const FILL_COVERAGE: f32 = 0.998;
/// Reach in pixels of the search for the direction of the edge.
const EDGE_REACH: isize = 3;
/// Widths of the average in pixels along a clear edge, across it, and in every direction where there is no edge.
const ALONG: f32 = 2.0;
/// See [`ALONG`].
const ACROSS: f32 = 0.35;
/// See [`ALONG`].
const EVEN: f32 = 1.1;
/// Weight of every known back on top of how open its pixel is. Once a back is put in its place it is nearly as good as
/// an open one.
const KNOWN: f32 = 2.0;
/// Part of a pixel that has to be open from which its back counts as known, and from which entirely. One that hardly any sample
/// got past comes and goes from one frame to the next, and took all that was filled in from it along.
const KNOWN_OPEN: [f32; 2] = [0.0005, 0.01];
/// How far the blur of another pixel may be on the way from that of a back to that of the front before it shows more of the
/// front than of the back, and from where on it shows only the front. A front blurred by less than [`MOST_BLUR`] counted as
/// its own back: the back beside a red post got the post's colour and blur, and as a hidden surface with such a blur it drew
/// the light of a plank beside it over the post.
const BACK_PART: [f32; 2] = [0.5, 0.8];
/// Pixels of blur between a back and the front from which the two can be told apart, and from which surely. Where hairs cross
/// they are nearly the same.
const BACK_APART: [f32; 2] = [0.5, 1.5];
/// Width in pixels of a front up to which it may count as its own back, and from which it does not. What a hair hides is
/// close by on both sides of it, and is better taken from there than from the few samples that got past.
const BACK_WIDTH: [f32; 2] = [6.0, 11.0];
/// Total weight of the backs along the edge below which those nearest to the pixel count too, up to so many times.
const FEW: f32 = 0.7;
const NEAREST: f32 = 4.0;
/// Reach in pixels of the samples of a pixel.
const SAMPLE_REACH: isize = 2;

/// Smallest and largest blur radius in pixels of a hidden surface that is laid over the sharper one behind it, and the
/// radius from which that counts fully.
const VEIL_BLUR: [f32; 3] = [1.5, 2.5, 10.0];
/// How many times the blur of the surface behind it such a surface has at least, and from where on it counts fully.
const VEIL_TIMES: [f32; 2] = [2.3, 3.0];
/// Blur radius relative to that of a surface up to which another pixel belongs to it.
const VEIL_ALIKE: f32 = 1.35;
/// Part of the lens that a surface leaves open from which what lies behind it shows, and from which entirely. Inside a
/// wider surface nothing does.
const VEIL_OPEN: [f32; 2] = [0.08, 0.25];
/// Farthest a pixel of the surface in front may be from a hidden one to be told what lies behind it, in pixels. Left
/// alone, it takes the colour of the nearest hidden pixel for that.
const VEIL_SIDE: isize = 12;
/// Least part of the lens that the hidden part of a surface covers to matter.
const VEIL_LEAST: f32 = 0.003;
/// How much farther behind than a sharper surface, in pixels of blur, what shows on the way from it to a hidden pixel is from
/// which that surface starts to count as ended there, and from which it has.
const ENDED: [f32; 2] = [1.5, 3.0];
/// Part of a pixel that has to show that for it to count, and from which it counts fully. Above what [`FILL_COVERAGE`] leaves
/// open: a filled in back is a guess.
const ENDED_OPEN: [f32; 2] = [0.003, 0.05];

/// What is known about the back at one pixel, zero where nothing is.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Known {
    /// Part of the pixel that shows its back, or 0 where the back is not known or too blurred to matter.
    open: f32,
    /// Middle of the samples the back is made of, from the middle of the pixel.
    shift: [f32; 2],
    /// Squared colour steps from this pixel to the next ones: along x, along both, along y.
    steps: [f32; 3],
}

/// Offsets of the pixels passed on the way out, for each direction and its opposite.
type Walks = [[[[isize; 2]; FILL_SPAN as usize]; 2]; FILL_DIRECTIONS];

/// Returns the step of one pixel along the walk to `side`.
fn walks_step(sides: &[[[isize; 2]; FILL_SPAN as usize]; 2], side: usize) -> [f32; 2] {
    let end = sides[side][FILL_SPAN as usize - 1].map(|part| part as f32);
    end.map(|part| part / end[0].hypot(end[1]))
}

/// Returns the ways out from a missing back.
fn walks() -> Walks {
    std::array::from_fn(|direction| {
        let angle = direction as f32 * std::f32::consts::PI / FILL_DIRECTIONS as f32;
        [1.0, -1.0].map(|sign| {
            std::array::from_fn(|step| {
                let length = sign * (step as f32 + 1.0);
                [angle.cos(), angle.sin()].map(|part| (part * length).round() as isize)
            })
        })
    })
}

/// The frame and its backs, looked up by pixel.
struct Backs<'a> {
    /// Source image as RGBA.
    rgba: &'a [f32],
    /// CoC of the front of every pixel.
    coc: &'a [f32],
    /// Backs of the split pixels.
    behind: &'a [SurfaceBehind],
    /// Index in `behind` plus one for every pixel, or 0.
    slots: &'a [u32],
    /// Width and height of the frame.
    size: [isize; 2],
}

impl Backs<'_> {
    /// Returns the index of the pixel `offset` away from the one at `position`, if that is in the frame.
    fn index(&self, position: [isize; 2], offset: [isize; 2]) -> Option<usize> {
        let (x, y) = (position[0] + offset[0], position[1] + offset[1]);
        (x >= 0 && y >= 0 && x < self.size[0] && y < self.size[1])
            .then(|| (y * self.size[0] + x) as usize)
    }

    /// Returns the pixels in the square that reaches `R` pixels from `pixel`, with their offsets.
    fn around<const R: isize>(&self, pixel: usize) -> impl Iterator<Item = (usize, isize, isize)> {
        let ([x, y], [width, height]) = (self.position(pixel), self.size);
        let columns = (-R).max(-x)..=R.min(width - 1 - x);
        ((-R).max(-y)..=R.min(height - 1 - y)).flat_map(move |dy| {
            let row = (y + dy) * width + x;
            columns.clone().map(move |dx| ((row + dx) as usize, dx, dy))
        })
    }

    /// Returns the column and row of `pixel`.
    fn position(&self, pixel: usize) -> [isize; 2] {
        [pixel as isize % self.size[0], pixel as isize / self.size[0]]
    }

    /// Returns the colour and CoC of the back at `pixel`, which is the pixel itself when it is not split.
    fn back(&self, pixel: usize) -> ([f32; 4], f32) {
        match self.slots[pixel] {
            0 => {
                let color = &self.rgba[pixel * 4..pixel * 4 + 4];
                ([color[0], color[1], color[2], color[3]], self.coc[pixel])
            }
            slot => {
                let surface = &self.behind[slot as usize - 1];
                (surface.color, surface.coc)
            }
        }
    }

    /// Returns how much of what lies behind it the front at `pixel` hides.
    fn hides(&self, pixel: usize) -> f32 {
        match self.slots[pixel] {
            0 => 1.0,
            slot => self.behind[slot as usize - 1].front_coverage,
        }
    }

    /// Returns how much of `pixel` shows its back, or 0 where that is too blurred to matter.
    fn open(&self, pixel: usize) -> f32 {
        let (coc, open) = match self.slots[pixel] {
            0 => (self.coc[pixel], 1.0),
            slot => {
                let surface = &self.behind[slot as usize - 1];
                if surface.front_is_far == FRONT_FADED {
                    return 0.0;
                }
                (surface.coc, 1.0 - surface.front_coverage)
            }
        };
        if coc.abs() <= MOST_BLUR { open } else { 0.0 }
    }

    /// Returns whether `pixel` shows a surface past the focal plane that is too blurred to be known.
    fn shows_unknown(&self, pixel: usize) -> bool {
        self.back(pixel).1 < -MOST_BLUR
            && match self.slots[pixel] {
                0 => true,
                slot => {
                    let surface = &self.behind[slot as usize - 1];
                    surface.front_is_far != FRONT_FADED
                        && known_part(1.0 - surface.front_coverage) > 0.0
                }
            }
    }

    /// Returns the CoC of the back at `pixel` when it is known, and otherwise that of the hidden front, above [`MOST_BLUR`],
    /// or [`f32::MAX`] when neither is of use.
    fn reached(&self, pixel: usize) -> f32 {
        let coc = self.back(pixel).1;
        if coc > MOST_BLUR || self.open(pixel) > 0.0 {
            coc
        } else {
            f32::MAX
        }
    }

    /// Returns how much the front at `pixel` is so wide that nobody can know what it hides, from 0 to 1, measured straight
    /// across. The nearest known back is `nearest` pixels away, and `inwards` is the step of one pixel away from it.
    fn guess_width(&self, reached: &[f32], pixel: usize, nearest: f32, inwards: [f32; 2]) -> f32 {
        let position = self.position(pixel);
        let is_front = |steps: f32| {
            let offset = inwards.map(|part| (part * steps).round() as isize);
            self.index(position, offset)
                .is_none_or(|other| reached[other] * FILL_BETWEEN >= self.coc[pixel])
        };
        let (mut width, mut steps) = (nearest, 1.0);
        while width < GUESS_WIDTH[1] && is_front(steps) {
            width = nearest + steps;
            steps += 1.0;
        }
        step(GUESS_WIDTH[0], GUESS_WIDTH[1], width)
    }

    /// Returns how much a whole ring fits into the front at `pixel`, from 0 to 1. It fits at the corner of a cube too, where the
    /// way straight across is short, and not where two hairs cross, where that way may run along one of them. A background with
    /// so much blur that no back is known there is no front, and a pane that shows what is behind it is one only in part.
    fn ring_width(&self, pixel: usize, nearest: f32, inwards: [f32; 2]) -> f32 {
        let on_front = |other: usize| {
            if self.coc[pixel] <= 2.0 * self.coc[other] + 0.5 {
                self.hides(other)
            } else {
                0.0
            }
        };
        self.ring_share(pixel, nearest, inwards, -RING_TURNS..=RING_TURNS, |other| {
            other.map_or(1.0, on_front)
        })
    }

    /// Returns how narrow the front at `pixel` is that hides a surface with a CoC of `back`, from 0 to 1. A pixel belongs to
    /// that front by where its CoC lies between the two, which a focus pull does not change: with a ratio to that of the front, a
    /// whole desk stopped being one front with its edge from one frame to the next.
    fn narrow(&self, pixel: usize, back: f32) -> f32 {
        let apart = (self.coc[pixel] - back).max(1.0e-3);
        let on_front = |other: usize| {
            step(ON_FRONT[0], ON_FRONT[1], (self.coc[other] - back) / apart) * self.hides(other)
        };
        1.0 - self.ring_share(pixel, 0.0, [1.0, 0.0], ALL_TURNS, |other| {
            other.map_or(0.0, on_front)
        })
    }

    /// Returns how much a ring fits into a front, tried at each of `turns` steps of 30 degrees from `inwards`. `on_front` tells
    /// how much a pixel belongs to that front, or what lies outside the frame.
    fn ring_share(
        &self,
        pixel: usize,
        nearest: f32,
        inwards: [f32; 2],
        turns: std::ops::RangeInclusive<isize>,
        on_front: impl Fn(Option<usize>) -> f32,
    ) -> f32 {
        let position = self.position(pixel);
        let inwards = inwards[1].atan2(inwards[0]);
        let depth = (RING_DEPTH - nearest).max(0.0);
        let share = |turn: isize| {
            let (sin, cos) = (inwards + turn as f32 * std::f32::consts::FRAC_PI_6).sin_cos();
            let at = |point: usize| {
                let angle = point as f32 * (std::f32::consts::TAU / RING_POINTS as f32);
                let offset = [
                    cos * depth + angle.cos() * RING,
                    sin * depth + angle.sin() * RING,
                ];
                on_front(self.index(position, offset.map(|part| part.round() as isize)))
            };
            (0..RING_POINTS).map(at).sum::<f32>()
        };
        let mut most = 0.0_f32;
        for turn in turns {
            most = most.max(share(turn));
            if most >= RING_SHARE[1] * RING_POINTS as f32 {
                break;
            }
        }
        step(RING_SHARE[0], RING_SHARE[1], most / RING_POINTS as f32)
    }

    /// Returns how much the back at `pixel` counts as seen, from 0 to 1, by how sharp it is.
    fn seen_sharp(&self, reached: &[f32], pixel: usize) -> f32 {
        1.0 - step(SEEN_SHARP[0], SEEN_SHARP[1], reached[pixel].abs())
    }

    /// Returns the colour of the split `pixel`'s back, led over to the average of those that are seen around it. The few samples
    /// past the edge of a front may be the only ones that hit a bright tile: true, but a lone dot in the smooth colour that is
    /// filled in beside it. With it comes the step of one pixel away from those. An average moves evenly: held between the
    /// darkest and the brightest of them, the back switched as a railing passed from pixel to pixel, and blinked in motion.
    fn held(&self, reached: &[f32], pixel: usize) -> Option<([f32; 4], [f32; 2])> {
        let (mut mean, mut sum, mut away) = ([0.0_f32; 4], 0.0_f32, [0.0_f32; 2]);
        for (other, dx, dy) in self.around::<HELD_REACH>(pixel) {
            if other == pixel {
                continue;
            }
            let weight = self.seen_sharp(reached, other)
                * step(HELD_OPEN[0], HELD_OPEN[1], self.open(other));
            if weight > 0.0 {
                away[0] -= weight * dx as f32;
                away[1] -= weight * dy as f32;
                for (total, value) in mean.iter_mut().zip(self.back(other).0) {
                    *total += weight * value;
                }
                sum += weight;
            }
        }
        let far = away[0].hypot(away[1]);
        if sum <= 0.0 || far <= 0.0 {
            return None;
        }
        let own = self.back(pixel).0;
        let step_to: [f32; 4] =
            std::array::from_fn(|channel| (mean[channel] / sum - own[channel]) * HELD_SHARE);
        let (mut change, mut light) = (0.0_f32, 1.0e-6_f32);
        for (own, step) in own.iter().zip(step_to).take(3) {
            change = change.max(step.abs());
            light = light.max(*own).max(own + step);
        }
        let kept = 1.0 - step(HELD_CHANGE[0], HELD_CHANGE[1], change / light);
        let held = std::array::from_fn(|channel| own[channel] + step_to[channel] * kept);
        (kept > 0.0).then(|| (held, away.map(|part| part / far)))
    }

    /// Returns `guess`, the colour behind `pixel`, led over to the average of the known backs around it. The nearest, which is
    /// `nearest` pixels away, counts most, and one that is far brighter than the others and the guess leaves the guess as it is.
    fn seen_beside(
        &self,
        reached: &[f32],
        pixel: usize,
        nearest: f32,
        guess: [f32; 4],
    ) -> [f32; 4] {
        let light = |color: &[f32; 4]| color[0].max(color[1]).max(color[2]).max(0.0).sqrt();
        let (position, far) = (self.position(pixel), nearest + SEEN_PAST);
        let reach = far as isize;
        let (mut seen, mut total, mut area) = (Vec::new(), 0.0_f32, 0.0_f32);
        for dy in -reach..=reach {
            let half = (far * far - (dy * dy) as f32).max(0.0).sqrt() as isize;
            for dx in -half..=half {
                let square = (dx * dx + dy * dy) as f32;
                let fade = 1.0 - square / (far * far);
                if square <= 0.0 || fade <= 0.0 {
                    continue;
                }
                let Some(other) = self.index(position, [dx, dy]) else {
                    continue;
                };
                if reached[other].abs() >= SEEN_SHARP[1] {
                    continue;
                }
                let share = self.open(other) * self.seen_sharp(reached, other) * fade * fade;
                if share > 0.0 {
                    let color = self.back(other).0;
                    let bright = light(&color);
                    total += share * bright;
                    area += share;
                    seen.push((color, bright, share, square));
                }
            }
        }
        if area <= 0.0 {
            return guess;
        }
        let limit = (SEEN_LIMIT * total / area * light(&guess)).max(1.0e-12);
        // Averaged as square roots, in which a bright one counts for less.
        let roots = guess.map(|value| value.max(0.0).sqrt());
        let (mut change, mut sum) = ([0.0_f32; 4], 0.0_f32);
        for (color, bright, share, square) in seen {
            let weight = share / (square * square);
            let kept = weight / (1.0 + (bright.powi(2) / limit).powi(8));
            for ((change, value), root) in change.iter_mut().zip(color).zip(roots) {
                *change += kept * (value.max(0.0).sqrt() - root);
            }
            sum += weight;
        }
        std::array::from_fn(|channel| (roots[channel] + change[channel] / sum).powi(2))
    }

    /// Returns the missing back at `pixel`, between the known ones on either side. Directions in which
    /// the two sides look alike and lie close count most, so that what crosses the front runs on behind it. `None` when
    /// no direction has a known back on both sides, or when a surface between the front and the back may run on there.
    fn between(
        &self,
        walks: &Walks,
        reached: &[f32],
        around: &LightAround,
        pixel: usize,
    ) -> Option<Guess> {
        let position = self.position(pixel);
        let white = white_at(around, position);
        let is_inner =
            (0..2).all(|axis| (FILL_SPAN..self.size[axis] - FILL_SPAN).contains(&position[axis]));
        // The nearest known back along a walk, `Some(None)` when there is none, or `None` past a surface in between. With it
        // how far away something is seen past the focal plane that is too blurred to be known.
        let look = |walk: &[[isize; 2]; FILL_SPAN as usize]| {
            let mut unknown = f32::MAX;
            for (step, &offset) in walk.iter().enumerate() {
                let other = if is_inner {
                    pixel.checked_add_signed(offset[1] * self.size[0] + offset[0])
                } else {
                    self.index(position, offset)
                };
                let Some(other) = other else {
                    break;
                };
                let coc = reached[other];
                if coc == f32::MAX && self.back(other).1 < -MOST_BLUR {
                    unknown = unknown.min(step as f32 + 1.0);
                    // What shows first is what may run on here, also where it is not known. Past it, hairs before a wall found
                    // nothing but a lamp farther off, and each had a dot of its light, elsewhere as soon as the wall was known.
                    if self.shows_unknown(other) {
                        break;
                    }
                }
                // A blur close to that of the front is more of the front, which can change along it.
                if coc * FILL_BETWEEN >= self.coc[pixel] {
                    continue;
                }
                if coc <= MOST_BLUR && known_part(self.open(other)) <= 0.0 {
                    continue;
                }
                if coc <= MOST_BLUR {
                    return Some((Some((other, step as f32 + 1.0)), unknown));
                }
                return None;
            }
            Some((None, unknown))
        };
        let (mut color, mut sum, mut most, mut coc) = ([0.0_f32; 4], 0.0_f32, 0.0_f32, 0.0_f32);
        let mut ends = [None; FILL_DIRECTIONS];
        let (mut nearer, mut unsure) = (0.0_f32, 0.0_f32);
        // The most that one of the pairs is known.
        let mut most_known = 0.0_f32;
        let (mut nearest, mut inwards) = (f32::MAX, [0.0_f32; 2]);
        // CoC of the known backs and how far they are, how far the nearest too blurred one is, and the largest CoC.
        let (mut seen, mut unknown) = ([(0.0_f32, f32::MAX); 2 * FILL_DIRECTIONS], f32::MAX);
        let mut largest = 0.0_f32;
        for (index, (end, sides)) in ends.iter_mut().zip(walks).enumerate() {
            let [(first, past_first), (second, past_second)] = [look(&sides[0])?, look(&sides[1])?];
            unknown = unknown.min(past_first).min(past_second);
            let found = [first, second];
            for (side, end) in found.into_iter().enumerate() {
                let Some((other, steps)) = end else {
                    continue;
                };
                seen[2 * index + side] = (reached[other], steps);
                largest = largest.max(reached[other]);
                if steps < nearest {
                    nearest = steps;
                    inwards = walks_step(sides, 1 - side);
                }
            }
            if let [Some(a), Some(b)] = found {
                let blur = reached[a.0].min(reached[b.0]);
                nearer = nearer.max(blur);
                *end = Some((a, b, blur));
            }
        }
        for ((a, near), (b, far), blur) in ends.into_iter().flatten() {
            let runs_on = step(FILL_NEARER[0], FILL_NEARER[1], nearer);
            let ((color_a, coc_a), (color_b, coc_b)) = (self.back(a), self.back(b));
            // It comes to be known bit by bit as the focus nears it.
            let known =
                [coc_a, coc_b].map(|coc| 1.0 - step(DOUBT_BLUR, MOST_BLUR, -coc)).iter().product::<f32>();
            most_known = most_known.max(known);
            let kept = known
                * (1.0 - runs_on * step(FILL_SHARPER[0], FILL_SHARPER[1], nearer - blur));
            if kept <= 0.0 {
                continue;
            }
            let (toned_a, toned_b) = (self.toned(a, white), self.toned(b, white));
            let apart: f32 = (0..3).map(|c| (toned_a[c] - toned_b[c]).powi(2)).sum();
            let span = near + far;
            let blur = FILL_BLUR * (coc_a - coc_b).powi(2);
            let weight = kept / ((apart + blur + FILL_EVEN) * span * span);
            for channel in 0..4 {
                let step = (color_b[channel] - color_a[channel]) * near / span;
                color[channel] += weight * (color_a[channel] + step);
            }
            sum += weight;
            unsure += weight * apart.sqrt();
            if weight > most {
                most = weight;
                coc = if near <= far { coc_a } else { coc_b };
            }
        }
        if sum <= 0.0 {
            return None;
        }
        let color = color.map(|total| total / sum);
        let light = color[0].max(color[1]).max(color[2]).max(1.0e-6);
        let sure = 1.0 - step(SURE_APART[0], SURE_APART[1], unsure / sum * white / light);
        let mut calm = 1.0 - step(GUESS_SHARP[0], GUESS_SHARP[1], coc.abs());
        calm *= 1.0 - step(SEEN_DEPTH[0], SEEN_DEPTH[1], nearest);
        let mut apart = Self::apart(&seen, unknown, nearest);
        if calm > 0.0 || apart > 0.0 {
            let ring = self.ring_width(pixel, nearest, inwards);
            calm *= ring;
            apart *= ring;
        }
        let doubt = apart
            .max(step(DOUBT_BLUR, MOST_BLUR, largest))
            .max(1.0 - most_known)
            .max(1.0 - self.fills(pixel));
        if doubt >= 1.0 {
            return None;
        }
        let grown = nearest * step(GUESS_START[0], GUESS_START[1], nearest);
        let wide = self.guess_width(reached, pixel, nearest, inwards);
        Some(Guess {
            color,
            coc,
            width: grown * GUESS_MOST / (grown + GUESS_MOST) * wide,
            calm,
            sure,
            nearest,
            doubt,
        })
    }

    /// Returns how much the backs near a missing one leave open which of them runs on there, from 0 to 1. `seen` has the CoC and
    /// the distance of the known ones, `unknown` is how far one is that is too blurred to be known, and `nearest` the least
    /// distance of a known one.
    fn apart(seen: &[(f32, f32)], unknown: f32, nearest: f32) -> f32 {
        let near = |steps: f32| 1.0 - step(DOUBT_REACH[0], DOUBT_REACH[1], steps - nearest);
        let mut apart = near(unknown);
        for (index, &(coc, steps)) in seen.iter().enumerate() {
            let near_one = near(steps);
            if near_one <= apart {
                continue;
            }
            // Past the focal plane it has to fade in: a wall came to be known all at once as the focus neared it.
            apart = apart.max(near_one * step(DOUBT_BLUR, MOST_BLUR, -coc));
            for &(other, steps) in &seen[..index] {
                let differs = step(DOUBT_APART[0], DOUBT_APART[1], (coc - other).abs());
                if differs > apart {
                    apart = apart.max(near_one.min(near(steps)) * differs);
                }
            }
        }
        apart
    }

    /// Returns what `pixel` gets when the hidden surfaces around it are laid over what lies behind them, or `None` when it
    /// stays as it is. `blur` is the CoC of the back of every pixel, and `narrow` how narrow the front is that hides it.
    fn veiled(
        &self,
        blur: &impl Fn(usize) -> f32,
        narrow: &[f32],
        pixel: usize,
    ) -> Option<Veiled> {
        const REACH: isize = VEIL_BLUR[2] as isize;
        let own = blur(pixel);
        if own > VEIL_BLUR[2] {
            return None;
        }
        let ([x, y], [width, height]) = (self.position(pixel), self.size);
        let around = |reach: isize| {
            ((-reach).max(-y)..=reach.min(height - 1 - y)).flat_map(move |dy| {
                ((-reach).max(-x)..=reach.min(width - 1 - x)).map(move |dx| {
                    let square = (dx * dx + dy * dy) as f32;
                    (((y + dy) * width + x + dx) as usize, square)
                })
            })
        };
        // The surface behind: that of the pixel, or the one beside it that is much sharper.
        let (mut back, mut back_coc, mut sum, mut most) = ([0.0_f32; 4], own, 0.0_f32, 0.0_f32);
        // What shows where that one is seen to end before it gets here: colour, CoC, weight, and how much it counts at most.
        let mut past = ([0.0_f32; 4], 0.0_f32, 0.0_f32, 0.0_f32);
        if veils(own, 0.0) > 0.0 {
            for (other, square) in around(own.ceil() as isize + 1) {
                let coc = blur(other);
                let weight = veils(own, coc) / (square * square).max(1.0);
                if weight <= 0.0 {
                    continue;
                }
                let mut weight = weight;
                if let Some((ended, end)) = self.seen_end(blur, pixel, other, coc) {
                    let part = weight * ended;
                    for (total, value) in past.0.iter_mut().zip(self.back(end).0) {
                        *total += part * value;
                    }
                    past.1 += part * blur(end);
                    past.2 += part;
                    past.3 = past.3.max(ended * veils(own, coc));
                    weight = (weight - part).max(weight * 1.0e-3);
                }
                for (total, value) in back.iter_mut().zip(self.back(other).0) {
                    *total += weight * value;
                }
                sum += weight;
                if weight > most {
                    most = weight;
                    back_coc = coc;
                }
            }
        }
        let is_front = sum > 0.0;
        let back = if is_front {
            back.map(|total| total / sum)
        } else {
            self.back(pixel).0
        };
        // The surface in front: that of the pixel, or the nearest hidden one whose light reaches it.
        let mut front = own;
        if !is_front {
            let mut nearest = f32::MAX;
            for (other, square) in around(REACH) {
                if self.slots[other] == 0 || square >= nearest {
                    continue;
                }
                let coc = blur(other);
                if square < (coc + 0.5) * (coc + 0.5) && veils(coc, own) > 0.0 {
                    nearest = square;
                    front = coc;
                }
            }
            if nearest == f32::MAX {
                return None;
            }
        }
        // The parts of the lens that its hidden and its visible pixels cover.
        let (mut color, mut hidden, mut open) = ([0.0_f32; 4], 0.0_f32, 0.0_f32);
        let mut thin = 0.0_f32;
        for (other, square) in around(front.ceil() as isize) {
            let coc = blur(other);
            if coc * VEIL_ALIKE < front || coc > front * VEIL_ALIKE {
                continue;
            }
            let weight = (coc + 0.5 - square.sqrt()).clamp(0.0, 1.0)
                / (std::f32::consts::PI * (coc * coc + 1.0 / 12.0));
            if self.slots[other] == 0 {
                open += weight;
                continue;
            }
            hidden += weight;
            thin += weight * narrow[other];
            for (total, value) in color.iter_mut().zip(self.back(other).0) {
                *total += weight * value;
            }
        }
        let mut share = veils(front, back_coc) * step(VEIL_OPEN[0], VEIL_OPEN[1], 1.0 - hidden - open);
        if share <= 0.0 || (!is_front && hidden < VEIL_LEAST) {
            return None;
        }
        // Behind a wide front nobody sees where the hidden surface ends, and its nearest known part has to run on there.
        share *= if is_front {
            let mut most = 0.0_f32;
            for (other, square) in around(VEIL_SIDE) {
                let is_alike = |coc: f32| coc * VEIL_ALIKE >= front && coc <= front * VEIL_ALIKE;
                if narrow[other] > most && self.slots[other] != 0 && is_alike(blur(other)) {
                    let side = VEIL_SIDE as f32;
                    most = most.max(narrow[other] * (1.0 - step(side - 2.0, side + 0.5, square.sqrt())));
                }
            }
            most
        } else {
            thin / hidden
        };
        if share <= 0.0 {
            return None;
        }
        // A pixel that gets a back here has nothing that its colour could be mixed with: how much the surface counts goes to
        // `adaptive_prepare.wgsl` as a doubt.
        let doubt = if is_front && self.slots[pixel] == 0 { 1.0 - share } else { 0.0 };
        let share = share + doubt;
        // The front layer covers the part `open`, and this one has to cover the rest of what both do together.
        let cover = (hidden / (1.0 - open)).min(1.0);
        let own_color = self.back(pixel).0;
        // Where the sharper surface is seen to end, the light is laid over what shows there instead.
        let ended = past.2 / (past.2 + sum).max(1.0e-12);
        let farther = past.0.map(|total| total / past.2.max(1.0e-12));
        let lay =
            |back: f32, channel: usize| back + (color[channel] / hidden.max(1.0e-6) - back) * cover;
        let mix = |one: f32, other: f32, part: f32| one + (other - one) * part;
        // A hidden pixel keeps the blur it has. One that shows the surface in front gets that of what shows beside it.
        let farther_coc = match self.slots[pixel] {
            0 => past.1 / past.2.max(1.0e-12),
            _ => own,
        };
        // The hidden pixel goes over to that as the sharper surface comes to count, and not at once. One that shows the surface in
        // front has no back until then, and must not get the light of that surface with the blur of what lies far behind.
        let sure = match self.slots[pixel] {
            0 => 1.0,
            _ => (2.0 * past.3).min(1.0),
        };
        Some(Veiled {
            color: std::array::from_fn(|channel| {
                let own = own_color[channel];
                let veiled = mix(own, lay(back[channel], channel), share);
                mix(veiled, mix(own, lay(farther[channel], channel), sure), ended)
            }),
            coc: mix(mix(own, back_coc, share), farther_coc, ended),
            is_front,
            doubt,
        })
    }

    /// Returns how surely the surface at `other`, with the blur `coc`, is seen to end on the way to `pixel`, and the pixel that
    /// shows it: one that is open to something farther behind.
    fn seen_end(
        &self,
        blur: &impl Fn(usize) -> f32,
        pixel: usize,
        other: usize,
        coc: f32,
    ) -> Option<(f32, usize)> {
        let (to, from) = (self.position(pixel), self.position(other));
        let away = [to[0] - from[0], to[1] - from[1]];
        let steps = away[0].abs().max(away[1].abs());
        let mut found: Option<(f32, usize)> = None;
        for step_out in 1..steps {
            let part = step_out as f32 / steps as f32;
            let offset = away.map(|side| (side as f32 * part).round() as isize);
            let Some(between) = self.index(from, offset) else {
                continue;
            };
            let farther = step(ENDED[0], ENDED[1], coc - blur(between));
            let open = match self.slots[between] {
                0 => 1.0,
                slot => {
                    let open = 1.0 - self.behind[slot as usize - 1].front_coverage;
                    step(ENDED_OPEN[0], ENDED_OPEN[1], open)
                }
            };
            let ended = farther * open;
            if ended > found.map_or(0.0, |(most, _)| most) {
                found = Some((ended, between));
            }
        }
        found
    }

    /// Returns a back's colour on a scale where highlights, well above `white`, do not drown the edges beside them.
    fn toned(&self, pixel: usize, white: f32) -> [f32; 3] {
        let color = self.back(pixel).0;
        let scale = 1.0 / (white + color[0].max(color[1]).max(color[2]).max(0.0));
        [color[0] * scale, color[1] * scale, color[2] * scale]
    }

    /// Returns what is known about the back at `pixel`.
    fn known(&self, opens: &[f32], around: &LightAround, pixel: usize) -> Known {
        let position = self.position(pixel);
        let mut known = Known {
            open: opens[pixel],
            shift: [0.0; 2],
            steps: [0.0; 3],
        };
        // Nothing else is read of a pixel whose back is not known.
        if known.open <= 0.0 {
            return known;
        }
        let mut sum = 1.0e-6;
        for (other, dx, dy) in self.around::<SAMPLE_REACH>(pixel) {
            let weight = opens[other] * SAMPLE_WEIGHTS[(dx * dx + dy * dy) as usize];
            sum += weight;
            known.shift[0] += weight * dx as f32;
            known.shift[1] += weight * dy as f32;
        }
        known.shift = known.shift.map(|shift| shift / sum);
        let corners = [[1, 0], [0, 1], [1, 1]].map(|offset| self.index(position, offset));
        if let [Some(right), Some(below), Some(both)] = corners {
            let open = [right, below, both]
                .into_iter()
                .fold(known.open, |open, other| open.min(opens[other]));
            if open > 0.0 {
                let white = white_at(around, position);
                let [here, right, below, both] =
                    [pixel, right, below, both].map(|other| self.toned(other, white));
                for channel in 0..3 {
                    let x = 0.5 * (right[channel] - here[channel] + both[channel] - below[channel]);
                    let y = 0.5 * (below[channel] - here[channel] + both[channel] - right[channel]);
                    known.steps[0] += open * x * x;
                    known.steps[1] += open * x * y;
                    known.steps[2] += open * y * y;
                }
            }
        }
        known
    }

    /// Returns how wide the front at `pixel` is where it is narrowest, up to [`BACK_WIDTH`]. Edge pixels count as far as it
    /// covers them, so that the width does not jump when the front moves.
    fn front_width(&self, pixel: usize) -> f32 {
        let (front, position) = (self.coc[pixel], self.position(pixel));
        let covered = |other: usize| match self.slots[other] {
            _ if self.coc[other] * FILL_BETWEEN < front => 0.0,
            0 => 1.0,
            slot => self.behind[slot as usize - 1].front_coverage,
        };
        let along = |[x, y]: [isize; 2]| {
            let length = (x as f32).hypot(y as f32);
            let mut width = covered(pixel) * length;
            for side in [1, -1] {
                for steps in 1.. {
                    let other = self.index(position, [x * side * steps, y * side * steps]);
                    let part = other.map_or(1.0, covered);
                    width += part * length;
                    if part < 0.5 || width >= BACK_WIDTH[1] {
                        break;
                    }
                }
            }
            width
        };
        [[1, 0], [0, 1], [1, 1], [1, -1]]
            .into_iter()
            .map(along)
            .fold(BACK_WIDTH[1], f32::min)
    }

    /// Returns how much of what the front at `pixel` hides is filled in, from 0 to 1.
    fn fills(&self, pixel: usize) -> f32 {
        let front = self.coc[pixel];
        let share = step(FILL_FRONT[0], FILL_FRONT[1], front);
        if share <= 0.0 || share >= 1.0 {
            return share;
        }
        let thin = if front > MOST_BLUR { 1.0 } else { 0.0 };
        thin + (share - thin) * step(FILL_WIDE[0], FILL_WIDE[1], self.front_width(pixel))
    }

    /// Returns how much what is known at `other` is a back of the front at `pixel`, and not more of that front, which is
    /// told apart as far as `sure`.
    fn backing(&self, pixel: usize, other: usize, sure: f32) -> f32 {
        let (front, own, coc) = (self.coc[pixel], self.back(pixel).1, self.back(other).1);
        let towards = step(
            BACK_PART[0],
            BACK_PART[1],
            (coc - own) / (front - own).max(1.0e-6),
        );
        1.0 - towards * sure
    }

    /// Returns the colour and CoC of the back at `pixel` as those around it tell, and the part of its own colour to keep.
    /// `None` when it stays as it is.
    fn steadied(&self, known: &[Known], pixel: usize) -> Option<([f32; 4], f32, f32)> {
        // Behind the focal plane nothing is a front here.
        let front = self.coc[pixel];
        let mut sure = step(BACK_APART[0], BACK_APART[1], front - self.back(pixel).1);
        if front > 0.0 && sure > 0.0 {
            sure *= step(BACK_WIDTH[0], BACK_WIDTH[1], self.front_width(pixel));
        } else {
            sure = 0.0;
        }
        let most_open = self
            .around::<REACH>(pixel)
            .fold(0.0_f32, |most, (other, ..)| {
                most.max(known[other].open * self.backing(pixel, other, sure))
            });
        let open = known[pixel].open / most_open.max(1.0e-6);
        let own = ((open - OPEN_BELOW) / (OPEN_ABOVE - OPEN_BELOW)).clamp(0.0, 1.0);
        let own = own * own * (3.0 - 2.0 * own);
        if own >= 1.0 {
            return None;
        }
        let [mut xx, mut xy, mut yy] = [0.0_f32; 3];
        for (other, ..) in self.around::<EDGE_REACH>(pixel) {
            let steps = known[other].steps;
            xx += steps[0];
            xy += steps[1];
            yy += steps[2];
        }
        // How much the colour steps agree on one direction, and that direction, which is across the edge.
        let clear = ((xx - yy).hypot(2.0 * xy) / (xx + yy + EVEN_STEPS)).min(1.0);
        let (sin, cos) = (0.5 * (2.0 * xy).atan2(xx - yy)).sin_cos();
        let along = EVEN + (ALONG - EVEN) * clear;
        let across = EVEN + (ACROSS - EVEN) * clear;
        // An eighth of the exponent of a Gaussian: the power of eight below comes close to one.
        let (along, across) = (0.0625 / (along * along), 0.0625 / (across * across));
        let (mut color, mut sum, mut most, mut coc) = ([0.0_f32; 4], 0.0_f32, 0.0_f32, 0.0_f32);
        let (mut nearest, mut nearest_sum) = ([0.0_f32; 4], 0.0_f32);
        for (other, dx, dy) in self.around::<REACH>(pixel) {
            let at = &known[other];
            if at.open <= 0.0 {
                continue;
            }
            let backing = self.backing(pixel, other, sure);
            if backing <= 0.0 {
                continue;
            }
            let (x, y) = (dx as f32 + at.shift[0], dy as f32 + at.shift[1]);
            let (u, v) = (y * cos - x * sin, x * cos + y * sin);
            let near = 1.0 / (1.0 + u * u * along + v * v * across);
            let weight = backing * near.powi(8) * (at.open + KNOWN * known_part(at.open));
            let (other_color, other_coc) = self.back(other);
            for (total, value) in color.iter_mut().zip(other_color) {
                *total += weight * value;
            }
            sum += weight;
            if weight > most {
                most = weight;
                coc = other_coc;
            }
            let near = 1.0 / (1.0 + (x * x + y * y) * (0.0625 / (EVEN * EVEN)));
            let weight = backing * near.powi(8) * (at.open + KNOWN * known_part(at.open));
            for (total, value) in nearest.iter_mut().zip(other_color) {
                *total += weight * value;
            }
            nearest_sum += weight;
        }
        // With hardly any back along the edge, one far along it would decide alone: a bright line leaves a speck beside
        // it. There the nearest backs damp what is brighter than they are. They never brighten, which would widen the line.
        if sum < FEW && nearest_sum > 0.0 {
            let light =
                |color: &[f32; 4], sum: f32| (color[0] + color[1] + color[2]) / sum.max(1.0e-12);
            let (found, around) = (light(&color, sum), light(&nearest, nearest_sum));
            let lacks = 1.0 - sum / FEW;
            let times =
                NEAREST * lacks * lacks * (1.0 - around / found.max(1.0e-6)).clamp(0.0, 1.0);
            for (total, value) in color.iter_mut().zip(nearest) {
                *total += times * value;
            }
            sum += times * nearest_sum;
        }
        (sum > 1.0e-12).then(|| (color.map(|total| total / sum), coc, own))
    }
}

/// Returns the light that counts as white in the pixel at `position`.
fn white_at(around: &LightAround, [x, y]: [isize; 2]) -> f32 {
    AROUND_WHITE * around.at(x as usize, y as usize)
}

/// Colour steps so small that they count as no edge.
const EVEN_STEPS: f32 = 1.0e-7 * 49.0;
/// Weight of the samples in a pixel at each squared distance up to twice [`SAMPLE_REACH`] squared: a Gaussian of one pixel.
const SAMPLE_WEIGHTS: [f32; 9] = [
    1.0, 0.606_53, 0.367_88, 0.0, 0.135_34, 0.082_08, 0.0, 0.0, 0.018_32,
];
/// Edge length in pixels of the tiles that are looked at together.
const TILE: usize = 16;

/// What is filled in behind a front from both sides of it.
struct Guess {
    color: [f32; 4],
    coc: f32,
    /// Blur radius that [`soften`] adds.
    width: f32,
    /// How much the smooth colour of what is seen beside the front counts.
    calm: f32,
    /// How much the two sides look alike, 0 to 1.
    sure: f32,
    /// Distance in pixels to the nearest known back.
    nearest: f32,
    /// How much of the pixel is left to `adaptive_prepare.wgsl`, from 0 to 1.
    doubt: f32,
}

/// Backs that a thread takes at a time.
const SHARE: usize = 4096;

/// Runs `work` on `0..count` and returns what it gives. The work lies together in a part of the frame, so the threads take
/// it one by one.
fn take_turns<R: Send>(count: usize, work: impl Fn(usize) -> Vec<R> + Sync) -> Vec<R> {
    let (next, work) = (AtomicUsize::new(0), &work);
    let task = || {
        std::iter::from_fn(|| Some(next.fetch_add(1, Ordering::Relaxed)))
            .take_while(|index| *index < count)
            .flat_map(work)
            .collect::<Vec<_>>()
    };
    let mut parts = run_all(vec![&task; thread_count().min(count)]).into_iter();
    let mut all = parts.next().unwrap_or_default();
    parts.for_each(|part| all.extend(part));
    all
}

/// Fills `plane`, which is `width` pixels wide, with `value` of each pixel. The threads take rows of tiles one by one.
fn fill_plane<T: Send>(plane: &mut [T], width: usize, value: impl Fn(usize) -> Option<T> + Sync) {
    let (bands, value) = (
        Mutex::new(plane.chunks_mut(width * TILE).enumerate()),
        &value,
    );
    let task = || {
        while let Some((band, pixels)) = bands.lock().ok().and_then(|mut bands| bands.next()) {
            for (offset, pixel) in pixels.iter_mut().enumerate() {
                if let Some(value) = value(band * width * TILE + offset) {
                    *pixel = value;
                }
            }
        }
    };
    run_all(vec![&task; thread_count()]);
}

/// Returns whether each tile of the image `rgba` holds anything but zeros.
fn lit_tiles(rgba: &[f32], width: usize, height: usize) -> Vec<bool> {
    let columns = width.div_ceil(TILE);
    map_bands(columns * height.div_ceil(TILE), 1, |band| {
        band.map(|tile| {
            let (left, top) = (tile % columns * TILE, tile / columns * TILE);
            (top..(top + TILE).min(height)).any(|y| {
                rgba[(y * width + left) * 4..(y * width + (left + TILE).min(width)) * 4]
                    .iter()
                    .any(|value| *value != 0.0)
            })
        })
        .collect::<Vec<_>>()
    })
    .concat()
}

/// Sets the `tiles` that `mark` sets for any of `surfaces`.
fn mark_tiles(
    surfaces: &[SurfaceBehind],
    tiles: &mut [bool],
    mark: impl Fn(&SurfaceBehind, &mut [bool]) + Sync,
) {
    let count = tiles.len();
    let parts = map_bands(surfaces.len(), 1, |band| {
        let mut marked = vec![false; count];
        for surface in &surfaces[band] {
            mark(surface, &mut marked);
        }
        marked
    });
    for part in parts {
        for (tile, is_marked) in tiles.iter_mut().zip(part) {
            *tile |= is_marked;
        }
    }
}

/// Makes the backs in `behind` ready for the gathers: [`repair`], then [`lay_over`], then [`soften`].
///
/// A pixel whose front lies behind the focal plane hides nothing here: it counts as the surface that shows there, with the blur
/// of that. Its split only softens the edge. With what a half split one keeps for its back, the light of a plank went on
/// behind a rod past the end of the plank.
pub(super) fn steady(behind: &mut Vec<SurfaceBehind>, rgba: &mut Array3<f32>, coc: &Array2<f32>) {
    let (height, width) = coc.dim();
    let mut signed = std::borrow::Cow::Borrowed(coc);
    if behind
        .iter()
        .any(|surface| surface.front_is_far == FRONT_ALONE)
    {
        let signed = signed.to_mut();
        for surface in behind
            .iter()
            .filter(|surface| surface.front_is_far == FRONT_ALONE)
        {
            let pixel = surface.pixel as usize;
            signed[[pixel / width, pixel % width]] *= -1.0;
        }
    }
    let coc = signed.as_ref();
    let Some((slots, guesses)) = repair(behind, rgba, coc) else {
        return;
    };
    if let (Some(rgba), Some(coc)) = (rgba.as_slice_mut(), coc.as_slice()) {
        lay_over(behind, rgba, coc, &slots, [width, height]);
        soften(behind, coc, &guesses);
    }
}

/// Blurs the backs in `behind` that were filled in behind a wide front, each by the radius given with its index, and marks
/// how much each is in doubt. Nobody can know what lies there: sharp, the guess drew scraps of detail that are not there. This
/// comes after [`lay_over`], which would take a back that is more blurred than those beside it for a surface of its own, and
/// spread its light. None gets more blurred than the front that hides it: a region of the frame is rendered with a border only
/// as wide as the largest blur.
fn soften(behind: &mut [SurfaceBehind], coc: &[f32], guesses: &[(usize, f32, f32)]) {
    for &(index, blur, doubt) in guesses {
        let surface = &mut behind[index];
        let most = coc[surface.pixel as usize].abs().max(surface.coc.abs());
        surface.coc = surface.coc.hypot(blur).min(most).copysign(surface.coc);
        surface.front_is_far = doubted(doubt);
    }
}

/// Returns `front_is_far` for a back that was filled in, with how much it is in doubt from 0 to 1. One without any doubt is marked
/// as well: it does not turn into a split pixel, whose back the pixels around it continue. When the doubt about what the leg of a
/// chair hides was gone, the leg no longer ran on below the desk in front of it, all in one step of a focus pull.
fn doubted(doubt: f32) -> u32 {
    FRONT_DOUBTED + (doubt.clamp(0.0, 1.0) * DOUBT_STEPS) as u32
}

/// Returns how much the back of a pixel of which `open` shows it counts as known, from 0 to 1.
fn known_part(open: f32) -> f32 {
    step(KNOWN_OPEN[0], KNOWN_OPEN[1], open)
}

/// Steadies the backs of nearly covered pixels in `behind` and fills in those that a narrow front hides completely.
/// The front of a split pixel is what `rgba` holds beyond its back, so `rgba` follows each back that changes. Otherwise the
/// light of a bright rail would stay in the front of the post beside it and spread with the blur of the post.
/// Returns the index in `behind` plus one for every pixel, or 0, and what [`soften`] needs, unless there is nothing to do.
fn repair(
    behind: &mut Vec<SurfaceBehind>,
    rgba: &mut Array3<f32>,
    coc: &Array2<f32>,
) -> Option<(Vec<u32>, Vec<(usize, f32, f32)>)> {
    let (height, width) = coc.dim();
    let wants = |surface: &SurfaceBehind| {
        surface.front_is_far < FRONT_ALONE
            && 1.0 - surface.front_coverage < OPEN_ABOVE
            && surface.coc.abs() <= MOST_BLUR
    };
    if !behind.iter().any(wants) {
        return None;
    }
    let (Some(rgba), Some(coc)) = (rgba.as_slice_mut(), coc.as_slice()) else {
        return None;
    };
    let mut slots: Vec<u32> = bytemuck::zeroed_vec(width * height);
    for (index, surface) in behind.iter().enumerate() {
        if surface.front_is_far != FRONT_ALONE {
            slots[surface.pixel as usize] = index as u32 + 1;
        }
    }
    let backs = Backs {
        rgba,
        coc,
        behind,
        slots: &slots,
        size: [width as isize, height as isize],
    };
    // Most frames need this in a small part only, so the rest of the frame is left alone. So is what holds no light: the
    // glass of a shot comes on a layer of its own, which is empty elsewhere.
    let columns = width.div_ceil(TILE);
    let mut lit = lit_tiles(rgba, width, height);
    let tile_of = |pixel: usize| pixel / width / TILE * columns + pixel % width / TILE;
    mark_tiles(behind, &mut lit, |surface, tiles| {
        if surface.color.iter().any(|value| *value != 0.0) {
            tiles[tile_of(surface.pixel as usize)] = true;
        }
    });
    let wants = |surface: &SurfaceBehind| wants(surface) && lit[tile_of(surface.pixel as usize)];
    let mut tiles = vec![false; columns * height.div_ceil(TILE)];
    let reach = REACH as usize;
    mark_tiles(behind, &mut tiles, |surface, tiles| {
        if !wants(surface) {
            return;
        }
        let pixel = surface.pixel as usize;
        let (x, y) = (pixel % width, pixel / width);
        for row in [y.saturating_sub(reach), (y + reach).min(height - 1)] {
            for column in [x.saturating_sub(reach), (x + reach).min(width - 1)] {
                tiles[row / TILE * columns + column / TILE] = true;
            }
        }
    });
    if !tiles.contains(&true) {
        return None;
    }
    let around = LightAround::new(rgba, (width, height, 4));
    let mut opens: Vec<f32> = bytemuck::zeroed_vec(width * height);
    fill_plane(&mut opens, width, |pixel| Some(backs.open(pixel)));
    let mut known: Vec<Known> = bytemuck::zeroed_vec(width * height);
    fill_plane(&mut known, width, |pixel| {
        tiles[tile_of(pixel)].then(|| backs.known(&opens, &around, pixel))
    });
    let steadied = take_turns(behind.len().div_ceil(SHARE), |share| {
        let first = share * SHARE;
        let surfaces = &behind[first..(first + SHARE).min(behind.len())];
        let steady = |(offset, surface): (usize, &SurfaceBehind)| {
            if !wants(surface) {
                return None;
            }
            let (color, coc, own) = backs.steadied(&known, surface.pixel as usize)?;
            let mix =
                |channel: usize| color[channel] + (surface.color[channel] - color[channel]) * own;
            let coc = if own < 0.5 { coc } else { surface.coc };
            Some((first + offset, std::array::from_fn(mix), coc))
        };
        surfaces.iter().enumerate().filter_map(steady).collect()
    });
    for (index, color, coc) in steadied {
        replace(&mut behind[index], rgba, color, coc);
    }
    let backs = Backs {
        rgba,
        coc,
        behind,
        slots: &slots,
        size: [width as isize, height as isize],
    };
    let mut reached: Vec<f32> = bytemuck::zeroed_vec(width * height);
    fill_plane(&mut reached, width, |pixel| Some(backs.reached(pixel)));
    let held = take_turns(behind.len().div_ceil(SHARE), |share| {
        let first = share * SHARE;
        let surfaces = &behind[first..(first + SHARE).min(behind.len())];
        let hold = |(offset, surface): (usize, &SurfaceBehind)| {
            let pixel = surface.pixel as usize;
            let sharp = 1.0 - step(GUESS_SHARP[0], GUESS_SHARP[1], surface.coc.abs());
            if surface.front_is_far >= FRONT_ALONE || sharp <= 0.0 || coc[pixel] <= FILL_FRONT[0] {
                return None;
            }
            let (color, inwards) = backs.held(&reached, pixel)?;
            let calm = sharp * backs.ring_width(pixel, 1.0, inwards) * backs.fills(pixel);
            let mix = |channel: usize| {
                surface.color[channel] + (color[channel] - surface.color[channel]) * calm
            };
            (calm > 0.0).then(|| (first + offset, std::array::from_fn(mix), surface.coc))
        };
        surfaces.iter().enumerate().filter_map(hold).collect()
    });
    for (index, color, coc) in held {
        replace(&mut behind[index], rgba, color, coc);
    }
    let backs = Backs {
        rgba,
        coc,
        behind,
        slots: &slots,
        size: [width as isize, height as isize],
    };
    let filled = fill_missing(&backs, &around, &reached);
    let mut guesses = Vec::new();
    for (surface, blur, doubt) in filled {
        guesses.push((behind.len(), blur, doubt));
        behind.push(surface);
        slots[surface.pixel as usize] = behind.len() as u32;
    }
    Some((slots, guesses))
}

/// Gives `surface` another colour and CoC, and `rgba` the light that this adds to its pixel.
fn replace(surface: &mut SurfaceBehind, rgba: &mut [f32], color: [f32; 4], coc: f32) {
    let (open, start) = (1.0 - surface.front_coverage, surface.pixel as usize * 4);
    for (channel, mixed) in rgba[start..start + 4].iter_mut().enumerate() {
        *mixed += (color[channel] - surface.color[channel]) * open;
    }
    surface.color = color;
    surface.coc = coc;
}

/// Returns 0 up to `from`, 1 from `to` on and a smooth step in between.
fn step(from: f32, to: f32, value: f32) -> f32 {
    let share = ((value - from) / (to - from)).clamp(0.0, 1.0);
    share * share * (3.0 - 2.0 * share)
}

/// Returns how much a surface with the blur `front` counts as one that lies in front of one with the blur `back`.
fn veils(front: f32, back: f32) -> f32 {
    if front <= VEIL_BLUR[0] || front > VEIL_BLUR[2] || front <= VEIL_TIMES[0] * back.abs() {
        return 0.0;
    }
    step(VEIL_BLUR[0], VEIL_BLUR[1], front)
        * step(VEIL_TIMES[0], VEIL_TIMES[1], front / back.abs().max(0.01))
}

/// What a pixel gets under everything that covers it.
struct Veiled {
    /// Colour with the light of the hidden surface laid over the one behind it.
    color: [f32; 4],
    /// CoC of the one behind it.
    coc: f32,
    /// Whether the pixel shows the surface in front itself.
    is_front: bool,
    /// How much is in doubt that it hides anything, from 0 to 1.
    doubt: f32,
}

/// Lays a hidden surface in front of the focus over a sharper one behind it, both behind the same front.
///
/// The gathers have one layer for all that is hidden, and it takes the more blurred of two surfaces for the farther one,
/// as is right behind the focus. In front of it, that cut a soft bar off at its edges and left a hard dash of it behind
/// every wire. So the light of the hidden part is spread here, and the pixel gets the blur of what it is laid over. The
/// part of the surface that is not hidden stays in the front layer, which covers a part of the lens by itself.
fn lay_over(
    behind: &mut Vec<SurfaceBehind>,
    rgba: &mut [f32],
    coc: &[f32],
    slots: &[u32],
    [width, height]: [usize; 2],
) {
    let backs = Backs {
        rgba,
        coc,
        behind,
        slots,
        size: [width as isize, height as isize],
    };
    let blur = |pixel: usize| match slots[pixel] {
        0 => coc[pixel],
        slot => behind[slot as usize - 1].coc,
    };
    // The tiles that the light of a hidden surface with a sharper one beside it reaches.
    let columns = width.div_ceil(TILE);
    let mut tiles = vec![false; columns * height.div_ceil(TILE)];
    mark_tiles(behind, &mut tiles, |surface, tiles| {
        if veils(surface.coc, 0.0) <= 0.0 {
            return;
        }
        let position = backs.position(surface.pixel as usize);
        let reach = surface.coc.ceil() as isize;
        let is_edge = [reach, (reach + 1) / 2].into_iter().any(|far| {
            [[far, 0], [-far, 0], [0, far], [0, -far]]
                .into_iter()
                .filter_map(|offset| backs.index(position, offset))
                .any(|other| veils(surface.coc, blur(other)) > 0.0)
        });
        if !is_edge {
            return;
        }
        let far = VEIL_SIDE.max(reach);
        let [from, to] = [-far, far].map(|far| {
            [
                (position[0] + far).clamp(0, width as isize - 1) as usize / TILE,
                (position[1] + far).clamp(0, height as isize - 1) as usize / TILE,
            ]
        });
        for row in from[1]..=to[1] {
            tiles[row * columns + from[0]..=row * columns + to[0]].fill(true);
        }
    });
    let marked: Vec<usize> = (0..tiles.len()).filter(|tile| tiles[*tile]).collect();
    if marked.is_empty() {
        return;
    }
    // How narrow the front is that hides each of these surfaces, from 0 to 1.
    let mut narrow = vec![0.0_f32; width * height];
    let is_near = |pixel: usize| {
        let (column, row) = (pixel % width / TILE, pixel / width / TILE);
        (row.saturating_sub(1)..(row + 2).min(height.div_ceil(TILE))).any(|row| {
            (column.saturating_sub(1)..(column + 2).min(columns))
                .any(|column| tiles[row * columns + column])
        })
    };
    fill_plane(&mut narrow, width, |pixel| {
        let is_hidden = slots[pixel] != 0 && veils(blur(pixel), 0.0) > 0.0 && is_near(pixel);
        is_hidden.then(|| backs.narrow(pixel, blur(pixel)))
    });
    let veiled = take_turns(marked.len(), |index| {
        let (left, top) = (
            marked[index] % columns * TILE,
            marked[index] / columns * TILE,
        );
        (top..(top + TILE).min(height))
            .flat_map(|y| (left..(left + TILE).min(width)).map(move |x| y * width + x))
            .filter_map(|pixel| Some((pixel, backs.veiled(&blur, &narrow, pixel)?)))
            .collect()
    });
    for (pixel, veiled) in veiled {
        match slots[pixel] {
            0 if veiled.is_front => behind.push(SurfaceBehind {
                color: veiled.color,
                coc: veiled.coc,
                front_coverage: FILL_COVERAGE,
                pixel: pixel as u32,
                front_is_far: doubted(veiled.doubt),
            }),
            0 => rgba[pixel * 4..pixel * 4 + 4].copy_from_slice(&veiled.color),
            slot => replace(
                &mut behind[slot as usize - 1],
                rgba,
                veiled.color,
                veiled.coc,
            ),
        }
    }
}

/// Returns backs for the pixels that a narrow blurred front covers completely, each with the blur radius that [`soften`]
/// adds to it and its doubt.
fn fill_missing(
    backs: &Backs<'_>,
    around: &LightAround,
    reached: &[f32],
) -> Vec<(SurfaceBehind, f32, f32)> {
    let [width, height] = backs.size.map(|side| side as usize);
    // Whether each tile has a known back. Deep inside a wide front there is nothing to fill from.
    let (columns, rows) = (width.div_ceil(TILE), height.div_ceil(TILE));
    let is_known = map_bands(columns * rows, 1, |band| {
        band.map(|tile| {
            let (left, top) = (tile % columns * TILE, tile / columns * TILE);
            (top..(top + TILE).min(height)).any(|y| {
                reached[y * width + left..y * width + (left + TILE).min(width)]
                    .iter()
                    .any(|coc| *coc <= MOST_BLUR)
            })
        })
        .collect::<Vec<_>>()
    })
    .concat();
    let is_near = |tile: usize| {
        let (column, row) = (tile % columns, tile / columns);
        (row.saturating_sub(1)..(row + 2).min(rows)).any(|row| {
            (column.saturating_sub(1)..(column + 2).min(columns))
                .any(|column| is_known[row * columns + column])
        })
    };
    let walks = walks();
    let fill = |pixel: usize| {
        if backs.slots[pixel] != 0 || backs.coc[pixel] <= FILL_FRONT[0] {
            return None;
        }
        Some((pixel, backs.between(&walks, reached, around, pixel)?))
    };
    let mut filled = take_turns(columns * rows, |tile| {
        if !is_near(tile) {
            return Vec::new();
        }
        let (left, top) = (tile % columns * TILE, tile / columns * TILE);
        (top..(top + TILE).min(height))
            .flat_map(|y| (left..(left + TILE).min(width)).map(move |x| y * width + x))
            .filter_map(fill)
            .collect()
    });
    // Sureness of each filled pixel, and 1 where there is one.
    let mut sure = vec![[0.0_f32; 2]; width * height];
    for (pixel, guess) in &filled {
        sure[*pixel] = [guess.sure, 1.0];
    }
    let led = take_turns(filled.len().div_ceil(SHARE), |share| {
        let from = share * SHARE;
        (from..(from + SHARE).min(filled.len()))
            .filter_map(|index| {
                let (pixel, guess) = &filled[index];
                if guess.calm <= 0.0 {
                    return None;
                }
                let position = backs.position(*pixel);
                let (mut total, mut count) = (0.0_f32, 0.0_f32);
                for dy in -SURE_REACH..=SURE_REACH {
                    for dx in -SURE_REACH..=SURE_REACH {
                        if let Some(other) = backs.index(position, [dx, dy]) {
                            total += sure[other][0];
                            count += sure[other][1];
                        }
                    }
                }
                let kept = step(SURE_KEEPS[0], SURE_KEEPS[1], total / count.max(SURE_COUNT))
                    * step(SURE_DEPTH[0], SURE_DEPTH[1], guess.nearest);
                let calm = guess.calm * (1.0 - kept);
                if calm <= 0.0 {
                    return None;
                }
                let mut color = guess.color;
                let seen = backs.seen_beside(reached, *pixel, guess.nearest, color);
                for (value, seen) in color.iter_mut().zip(seen) {
                    *value += (seen - *value) * calm;
                }
                Some((index, color))
            })
            .collect()
    });
    for (index, color) in led {
        filled[index].1.color = color;
    }
    filled
        .into_iter()
        .map(|(pixel, guess)| {
            let surface = SurfaceBehind {
                color: guess.color,
                coc: guess.coc,
                front_coverage: FILL_COVERAGE,
                pixel: pixel as u32,
                front_is_far: 0,
            };
            (surface, guess.width, guess.doubt)
        })
        .collect()
}

#[cfg(test)]
/// Tests on a slanted bright rail behind a blurred wire that runs down the frame.
mod tests {
    use super::*;

    /// Width and height of the test frame.
    const SIZE: [usize; 2] = [48, 32];
    /// First and last column of the wire.
    const WIRE: [usize; 2] = [21, 26];

    /// Colour of the rail and what is around it at a point.
    fn rail(x: f32, y: f32) -> [f32; 4] {
        let light = (2.5 - (y - 16.0 - (x - 24.0) * 0.4).abs()).clamp(0.0, 1.0);
        [0.1 + 0.7 * light, 0.2, 0.3, 1.0]
    }

    /// Returns the frame, its CoC and the backs behind the wire. Each back is read from beside the wire, like the samples
    /// that get past it, and is blurred by `back_coc`. Columns in `closed` are covered completely and have no back.
    fn wire(
        back_coc: f32,
        closed: std::ops::Range<usize>,
    ) -> (Array3<f32>, Array2<f32>, Vec<SurfaceBehind>) {
        let [width, height] = SIZE;
        let is_wire = |x: usize| (WIRE[0]..=WIRE[1]).contains(&x);
        let coc = Array2::from_shape_fn(
            (height, width),
            |(_, x)| {
                if is_wire(x) { 12.0 } else { back_coc }
            },
        );
        let coverage = 0.95;
        let mut behind = Vec::new();
        let mut rgba = Array3::from_shape_fn((height, width, 4), |(y, x, channel)| {
            rail(x as f32, y as f32)[channel]
        });
        for y in 0..height {
            for x in (WIRE[0]..=WIRE[1]).filter(|x| !closed.contains(x)) {
                let past = if x < 24 { -1.5 } else { 1.5 };
                let color = rail(x as f32 + past, y as f32);
                behind.push(SurfaceBehind {
                    color,
                    coc: back_coc,
                    front_coverage: coverage,
                    pixel: (y * width + x) as u32,
                    front_is_far: 0,
                });
                for channel in 0..4 {
                    rgba[[y, x, channel]] =
                        color[channel] * (1.0 - coverage) + f32::from(channel == 3) * coverage;
                }
            }
            for x in closed.clone() {
                for channel in 0..4 {
                    rgba[[y, x, channel]] = f32::from(channel == 3);
                }
            }
        }
        (rgba, coc, behind)
    }

    /// Returns the mean squared difference in red between the backs and the rail, away from the edge of the frame.
    fn error(behind: &[SurfaceBehind]) -> f32 {
        let squares: Vec<f32> = behind
            .iter()
            .map(|surface| {
                (
                    surface.pixel as usize % SIZE[0],
                    surface.pixel as usize / SIZE[0],
                    surface.color[0],
                )
            })
            .filter(|(_, y, _)| (6..SIZE[1] - 6).contains(y))
            .map(|(x, y, red)| (red - rail(x as f32, y as f32)[0]).powi(2))
            .collect();
        squares.iter().sum::<f32>() / squares.len() as f32
    }

    /// Returns the back at the edge of a post that is `width` pixels wide and blurred by less than [`MOST_BLUR`], once
    /// steadied. Beside the post lies a dark surface nearly in focus.
    fn beside_a_post(width: usize) -> SurfaceBehind {
        const SIDE: usize = 48;
        let (from, color) = (16, [0.05, 0.05, 0.05, 1.0]);
        let is_post = |x: usize| (from..from + width).contains(&x);
        let coc = Array2::from_shape_fn((SIDE, SIDE), |(_, x)| if is_post(x) { 5.8 } else { -1.2 });
        let post = [0.6, 0.05, 0.03, 1.0];
        let mut rgba = Array3::from_shape_fn((SIDE, SIDE, 4), |(_, x, channel)| {
            if is_post(x) {
                post[channel]
            } else {
                color[channel]
            }
        });
        let mut behind: Vec<_> = (0..SIDE)
            .map(|y| SurfaceBehind {
                color,
                coc: -1.2,
                front_coverage: 0.95,
                pixel: (y * SIDE + from) as u32,
                front_is_far: 0,
            })
            .collect();
        steady(&mut behind, &mut rgba, &coc);
        behind[SIDE / 2]
    }

    #[test]
    fn a_wide_front_is_not_its_own_back() {
        let back = beside_a_post(14);
        assert!((back.coc + 1.2).abs() < 1.0e-6, "blur {}", back.coc);
        assert!(
            (back.color[0] - 0.05).abs() < 1.0e-4,
            "red {}",
            back.color[0]
        );
        // Growing wider, a front leaves it bit by bit.
        let reds: Vec<_> = (4..14).map(|width| beside_a_post(width).color[0]).collect();
        assert!(
            reds.windows(2).all(|pair| pair[1] <= pair[0] + 1.0e-4),
            "{reds:?}"
        );
    }

    /// Returns the backs filled in behind a front that covers the frame from `from` to `to` on both axes, by pixel.
    fn behind_a_square(from: usize, to: usize) -> Vec<([usize; 2], SurfaceBehind)> {
        const SIDE: usize = 64;
        let is_front = |x: usize, y: usize| (from..to).contains(&x) && (from..to).contains(&y);
        let coc = Array2::from_shape_fn(
            (SIDE, SIDE),
            |(y, x)| {
                if is_front(x, y) { 12.0 } else { -0.5 }
            },
        );
        let mut rgba = Array3::from_elem((SIDE, SIDE, 4), 0.5);
        let split = SurfaceBehind {
            color: [0.5; 4],
            coc: -0.5,
            front_coverage: 0.95,
            pixel: (from * SIDE + from) as u32,
            front_is_far: 0,
        };
        let mut behind = vec![split];
        steady(&mut behind, &mut rgba, &coc);
        behind[1..]
            .iter()
            .map(|surface| {
                let pixel = surface.pixel as usize;
                ([pixel % SIDE, pixel / SIDE], *surface)
            })
            .collect()
    }

    #[test]
    /// Verifies that the fill behind a wide front gets softer the farther in it lies, and starts without a seam.
    fn fill_behind_a_wide_front_softens_inwards() {
        let filled = behind_a_square(16, 64);
        let at = |side: usize| {
            let found = filled.iter().find(|(position, _)| *position == [side; 2]);
            found.expect("the corner is filled").1.coc
        };
        assert!((-0.8..=-0.5).contains(&at(17)), "{}", at(17));
        assert!(at(20) < at(17) && at(23) < at(20), "{}", at(23));
        assert!(at(23) < -3.0, "{}", at(23));
    }

    #[test]
    /// Verifies that what runs on behind a narrow front stays as sharp as it is beside it.
    fn fill_behind_a_narrow_front_stays_sharp() {
        let filled = behind_a_square(16, 28);
        assert!(filled.len() > 50, "{}", filled.len());
        assert!(filled.iter().all(|(_, surface)| surface.coc == -0.5));
    }

    #[test]
    /// Verifies that a sharp stripe ending at a wide front goes over into the fill without a step, and that the fill gets calmer
    /// inwards. Behind a front as narrow as [`fill_behind_a_narrow_front_stays_sharp`] it runs on as it is.
    fn fill_behind_a_wide_front_meets_what_is_seen() {
        const SIDE: usize = 64;
        // Stripes of 4 pixels across a corner that covers the frame from 16 on.
        let stripe = |x: usize| if x / 4 % 2 == 0 { 0.8_f32 } else { 0.2 };
        let coc = Array2::from_shape_fn(
            (SIDE, SIDE),
            |(y, x)| {
                if x >= 16 && y >= 16 { 12.0 } else { -0.5 }
            },
        );
        let mut rgba = Array3::from_shape_fn((SIDE, SIDE, 4), |(_, x, _)| stripe(x));
        let mut behind = vec![SurfaceBehind {
            color: [0.2; 4],
            coc: -0.5,
            front_coverage: 0.95,
            pixel: (16 * SIDE + 15) as u32,
            front_is_far: 0,
        }];
        steady(&mut behind, &mut rgba, &coc);
        let red = |x: usize, y: usize| {
            let pixel = (y * SIDE + x) as u32;
            behind
                .iter()
                .find(|surface| surface.pixel == pixel)
                .map(|surface| surface.color[0])
        };
        let contrast = |y: usize| {
            let row: Vec<f32> = (18..24).filter_map(|x| red(x, y)).collect();
            assert!(row.len() > 3, "row {y}: {}", row.len());
            row.iter().fold(0.0_f32, |most, value| most.max(*value))
                - row.iter().fold(1.0_f32, |least, value| least.min(*value))
        };
        let beside = red(18, 16).expect("the pixel beside the edge is filled");
        assert!((beside - stripe(18)).abs() < 0.15, "{beside}");
        assert!(
            contrast(20) < 0.7 * contrast(16),
            "{} {}",
            contrast(16),
            contrast(20)
        );
    }

    #[test]
    /// Verifies that a dark back beside a wide front does not light up and go dark again as a bright railing passes by in parts
    /// of a pixel. It blinked on and off as a tick on the railing.
    fn railing_that_moves_by_does_not_blink_beside_a_wide_front() {
        const SIDE: usize = 64;
        let coc = Array2::from_shape_fn(
            (SIDE, SIDE),
            |(y, x)| {
                if x >= 16 && y >= 16 { 12.0 } else { -0.5 }
            },
        );
        // The back at the edge of the front, with a railing that is 5 pixels high and `moved` pixels past the middle.
        let back = |moved: f32| {
            let covered = |y: usize| {
                let (top, bottom) = (28.0 + moved, 33.0 + moved);
                ((y as f32 + 1.0).min(bottom) - (y as f32).max(top)).clamp(0.0, 1.0)
            };
            let mut rgba = Array3::from_shape_fn((SIDE, SIDE, 4), |(y, _, channel)| {
                if channel == 3 {
                    1.0
                } else {
                    0.02 + 0.98 * covered(y)
                }
            });
            let pixel = (30 * SIDE + 16) as u32;
            let mut behind = vec![SurfaceBehind {
                color: [0.02, 0.02, 0.02, 1.0],
                coc: -0.5,
                front_coverage: 0.9,
                pixel,
                front_is_far: 0,
            }];
            steady(&mut behind, &mut rgba, &coc);
            let surface = behind.iter().find(|surface| surface.pixel == pixel);
            surface.expect("the back stays").color[0]
        };
        let seen: Vec<f32> = (-20..=20).map(|step| back(step as f32 * 0.1)).collect();
        let jump = seen
            .windows(2)
            .fold(0.0_f32, |most, pair| most.max((pair[1] - pair[0]).abs()));
        assert!(jump < 0.03, "{jump}: {seen:?}");
    }

    #[test]
    /// Verifies that a thin bright rim that ends at a wide front does not light up what is filled in beside it. Its colour ran
    /// along the edge of the front as a hook.
    fn thin_rim_does_not_spread_along_a_wide_front() {
        const SIDE: usize = 64;
        let coc = Array2::from_shape_fn(
            (SIDE, SIDE),
            |(y, x)| {
                if x >= 16 && y >= 16 { 12.0 } else { -0.5 }
            },
        );
        let fill = |rim: f32| {
            let mut rgba = Array3::from_shape_fn((SIDE, SIDE, 4), |(_, x, channel)| {
                if channel == 3 {
                    1.0
                } else if x == 20 {
                    rim
                } else {
                    0.02
                }
            });
            let mut behind = vec![SurfaceBehind {
                color: [0.02, 0.02, 0.02, 1.0],
                coc: -0.5,
                front_coverage: 0.95,
                pixel: (16 * SIDE + 15) as u32,
                front_is_far: 0,
            }];
            steady(&mut behind, &mut rgba, &coc);
            behind
        };
        let (plain, lit) = (fill(0.02), fill(0.3));
        let mut beside = 0;
        for (plain, lit) in plain.iter().zip(&lit) {
            let (x, y) = (lit.pixel as usize % SIDE, lit.pixel as usize / SIDE);
            assert_eq!(plain.pixel, lit.pixel);
            if y < 16 || !(17..=23).contains(&x) || x.abs_diff(20) < 2 {
                continue;
            }
            beside += 1;
            let added = lit.color[0] - plain.color[0];
            assert!(added < 0.02, "{x}, {y}: the rim adds {added}");
        }
        assert!(beside > 8, "{beside}");
    }

    #[test]
    /// Verifies that a rail whose backs were read beside the wire runs on straight behind it.
    fn rail_runs_on_straight_behind_a_wire() {
        let (mut rgba, coc, mut behind) = wire(1.0, 0..0);
        let before = error(&behind);
        let count = behind.len();
        steady(&mut behind, &mut rgba, &coc);
        assert_eq!(behind.len(), count);
        let after = error(&behind);
        assert!(after < 0.25 * before, "{before} -> {after}");
    }

    #[test]
    /// Verifies that a line far along the edge does not light up a back that has next to nothing around it.
    fn far_line_leaves_no_speck() {
        let size = [9_usize, 9];
        let center = 4 * size[0] + 4;
        let at = |x: isize, y: isize| (center as isize + y * size[0] as isize + x) as usize;
        // Openness, middle of the samples and light, as they were around the speck.
        let found = [
            (at(0, 0), 0.004, [-1.03, -0.92], 0.104),
            (at(0, -1), 0.038, [-0.71, -0.47], 0.112),
            (at(1, -1), 0.005, [-0.07, -1.23], 0.096),
            (at(3, -2), 0.092, [0.27, -1.03], 1.165),
            (at(3, -3), 0.664, [0.14, -0.54], 0.617),
        ];
        let steadied = |light: [f32; 5]| {
            let mut known = vec![<Known as bytemuck::Zeroable>::zeroed(); size[0] * size[1]];
            let mut rgba = vec![0.0; known.len() * 4];
            for ((pixel, open, shift, _), light) in found.iter().zip(light) {
                known[*pixel] = Known {
                    open: *open,
                    shift: *shift,
                    steps: [0.0; 3],
                };
                rgba[pixel * 4..pixel * 4 + 4].copy_from_slice(&[light, light, light, 1.0]);
            }
            let (sin, cos) = 55.0_f32.to_radians().sin_cos();
            known[center].steps = [cos * cos, cos * sin, sin * sin];
            let backs = Backs {
                rgba: &rgba,
                coc: &vec![0.0; known.len()],
                behind: &[],
                slots: &vec![0; known.len()],
                size: size.map(|length| length as isize),
            };
            backs.steadied(&known, center).unwrap().0[0]
        };
        let light = found.map(|(.., light)| light);
        let speck = steadied(light);
        assert!(speck < 0.25, "{speck}");
        // The other way round, light near the pixel does not reach further than before.
        let near = steadied(light.map(|light| 1.2 - light));
        assert!(near < 0.7, "{near}");
    }

    #[test]
    /// Verifies that no light of the rail is left in the wire, or taken from it, where the backs change.
    fn wire_keeps_its_own_light() {
        let (mut rgba, coc, mut behind) = wire(1.0, 0..0);
        let before: Vec<_> = behind.iter().map(|surface| surface.color).collect();
        steady(&mut behind, &mut rgba, &coc);
        assert!(!behind.iter().map(|surface| surface.color).eq(before));
        for surface in &behind {
            let (x, y) = (
                surface.pixel as usize % SIZE[0],
                surface.pixel as usize / SIZE[0],
            );
            for channel in 0..4 {
                let back = surface.color[channel] * (1.0 - surface.front_coverage);
                let own = if channel == 3 { 0.95 } else { 0.0 };
                let front = rgba[[y, x, channel]] - back;
                assert!((front - own).abs() < 1.0e-5, "({x}, {y}): {front} != {own}");
            }
        }
    }

    #[test]
    /// Verifies that the rail also runs on where the wire covers the pixels completely, and nowhere else.
    fn rail_is_filled_in_behind_a_solid_core() {
        let (mut rgba, coc, mut behind) = wire(1.0, 23..25);
        let before = error(&behind);
        let count = behind.len();
        steady(&mut behind, &mut rgba, &coc);
        assert_eq!(behind.len(), count + 2 * SIZE[1]);
        assert!(
            behind[count..]
                .iter()
                .all(|s| (23..25).contains(&(s.pixel as usize % SIZE[0]))
                    && s.coc.abs() <= MOST_BLUR)
        );
        let after = error(&behind);
        assert!(after < 0.5 * before, "{before} -> {after}");
    }

    #[test]
    /// Verifies that a rail with some blur of its own is steadied and filled in as well.
    fn blurred_rail_runs_on_behind_a_wire() {
        let (mut rgba, coc, mut behind) = wire(6.1, 23..25);
        let before = error(&behind);
        let count = behind.len();
        steady(&mut behind, &mut rgba, &coc);
        assert_eq!(behind.len(), count + 2 * SIZE[1]);
        let after = error(&behind);
        assert!(after < 0.5 * before, "{before} -> {after}");
    }

    #[test]
    /// Verifies that nothing is filled in where a surface between the wire and the backs may run on behind the wire.
    fn surface_between_is_not_filled_over() {
        let (mut rgba, mut coc, mut behind) = wire(1.0, 23..25);
        // A bar across the frame, in front of the backs and behind the wire.
        let bar = 14..18;
        behind.retain(|surface| !bar.contains(&(surface.pixel as usize / SIZE[0])));
        for y in bar.clone() {
            for x in (0..SIZE[0]).filter(|x| !(WIRE[0]..=WIRE[1]).contains(x)) {
                coc[[y, x]] = 7.5;
            }
        }
        steady(&mut behind, &mut rgba, &coc);
        let is_wire = |x: usize| (WIRE[0]..=WIRE[1]).contains(&x);
        assert!(behind.iter().all(|surface| {
            let (x, y) = (
                surface.pixel as usize % SIZE[0],
                surface.pixel as usize / SIZE[0],
            );
            !is_wire(x) || !bar.contains(&y)
        }));
        assert!(
            behind
                .iter()
                .any(|surface| surface.pixel as usize == 4 * SIZE[0] + 23)
        );
    }

    #[test]
    /// Verifies that a surface between the wire and the backs that is itself steadied runs on behind the wire, and that
    /// nothing of the backs around it is filled in over it.
    fn blurred_surface_between_is_not_filled_over() {
        let (mut rgba, mut coc, mut behind) = wire(1.0, 23..25);
        let (bar, bar_coc, bar_color) = (14..18, 6.0, [0.0, 0.9, 0.0, 1.0]);
        behind.retain(|surface| !bar.contains(&(surface.pixel as usize / SIZE[0])));
        for y in bar.clone() {
            for x in (0..SIZE[0]).filter(|x| !(WIRE[0]..=WIRE[1]).contains(x)) {
                coc[[y, x]] = bar_coc;
                for channel in 0..4 {
                    rgba[[y, x, channel]] = bar_color[channel];
                }
            }
        }
        repair(&mut behind, &mut rgba, &coc);
        let mut count = 0;
        for surface in &behind {
            let (x, y) = (
                surface.pixel as usize % SIZE[0],
                surface.pixel as usize / SIZE[0],
            );
            if bar.contains(&y) {
                count += 1;
                let (color, coc) = (surface.color, surface.coc);
                let is_bar = (coc - bar_coc).abs() < 0.01
                    && (0..4).all(|channel| (color[channel] - bar_color[channel]).abs() < 0.02);
                assert!(is_bar, "({x}, {y}): {color:?}, CoC {coc}");
            }
        }
        assert_eq!(count, bar.len() * (WIRE[1] - WIRE[0] + 1));
    }

    #[test]
    /// Verifies that a front whose blur changes along it is not taken for something that lies behind itself.
    fn slanted_front_is_not_behind_itself() {
        let [width, height] = SIZE;
        let coc = Array2::from_shape_fn((height, width), |(y, x)| {
            if (20..28).contains(&x) {
                MOST_BLUR - 0.5 + y as f32 / height as f32
            } else {
                -15.0
            }
        });
        let mut rgba = Array3::from_elem((height, width, 4), 0.5);
        // One pixel at the edge has a back, so that there is something to steady.
        let mut behind = vec![SurfaceBehind {
            color: [0.1; 4],
            coc: 1.0,
            front_coverage: 0.9,
            pixel: 20,
            front_is_far: 0,
        }];
        steady(&mut behind, &mut rgba, &coc);
        assert!(behind.iter().all(|surface| surface.coc < 4.0));
    }

    /// Returns the frame of a bar with 6 px of blur between a wire and a sharper wall, after [`steady`]: the backs, the
    /// colours and the CoC of the bar's rows.
    fn bar_behind_a_wire(rows: std::ops::Range<usize>) -> (Vec<SurfaceBehind>, Array3<f32>) {
        let (mut rgba, mut coc, mut behind) = wire(1.0, 23..25);
        let [width, height] = SIZE;
        for y in 0..height {
            for x in 0..width {
                let color = if rows.contains(&y) { 0.0 } else { 0.8 };
                if !(WIRE[0]..=WIRE[1]).contains(&x) {
                    rgba[[y, x, 0]] = color;
                    if rows.contains(&y) {
                        coc[[y, x]] = 6.0;
                    }
                }
            }
        }
        for surface in &mut behind {
            let is_bar = rows.contains(&(surface.pixel as usize / width));
            surface.color[0] = if is_bar { 0.0 } else { 0.8 };
            surface.coc = if is_bar { 6.0 } else { 1.0 };
        }
        steady(&mut behind, &mut rgba, &coc);
        (behind, rgba)
    }

    #[test]
    /// Verifies that a thin soft bar is spread over the wall behind it where a wire hides both, with the wall's blur.
    fn thin_soft_bar_is_laid_over_the_wall() {
        let (behind, _) = bar_behind_a_wire(14..18);
        let red = |x: usize, y: usize| {
            let surface = behind
                .iter()
                .find(|surface| surface.pixel as usize == y * SIZE[0] + x);
            surface.map(|surface| (surface.color[0], surface.coc))
        };
        let (middle, coc) = red(23, 16).unwrap();
        assert!(coc < 1.5, "{coc}");
        assert!((0.3..0.75).contains(&middle), "{middle}");
        let (above, _) = red(23, 11).unwrap();
        assert!(above > middle && above < 0.79, "{above}");
        let (far, _) = red(23, 4).unwrap();
        assert!((far - 0.8).abs() < 0.02, "{far}");
    }

    #[test]
    /// Verifies that nothing shows through the inside of a surface that is wider than its blur.
    fn wide_soft_surface_stays_closed() {
        let (behind, _) = bar_behind_a_wire(4..28);
        let inside = behind
            .iter()
            .filter(|surface| (12..20).contains(&(surface.pixel as usize / SIZE[0])));
        assert!(
            inside
                .clone()
                .all(|surface| surface.color[0] < 0.02 && surface.coc > 5.0)
        );
        assert!(inside.count() > 0);
    }

    /// Returns the backs behind the corner of a wide front after [`steady`], by pixel. A soft leg in front of a sharper wall goes
    /// behind the front from above, and the leg has a blur radius of `coc`.
    fn leg_behind_a_corner(coc: f32) -> Vec<([usize; 2], SurfaceBehind)> {
        const SIDE: usize = 64;
        const WALL: f32 = 2.0;
        let is_front = |x: usize, y: usize| y >= 32 && x < 40;
        let is_leg = |x: usize| (28..36).contains(&x);
        let mut rgba = Array3::zeros((SIDE, SIDE, 4));
        let mut depth = Array2::from_elem((SIDE, SIDE), WALL);
        let mut behind = Vec::new();
        for y in 0..SIDE {
            for x in 0..SIDE {
                let shown = is_leg(x) && y < 40;
                let back = [if shown { 0.8 } else { 0.1 }, 0.1, 0.1, 1.0];
                let blur = if shown { coc } else { WALL };
                let front = [0.3, 0.2, 0.1, 1.0];
                let is_edge = is_front(x, y) && (y == 32 || x == 39);
                let cover = if is_edge { 0.9 } else { 1.0 };
                for channel in 0..4 {
                    rgba[[y, x, channel]] = if is_front(x, y) {
                        front[channel] * cover + back[channel] * (1.0 - cover)
                    } else {
                        back[channel]
                    };
                }
                depth[[y, x]] = if is_front(x, y) { 16.0 } else { blur };
                if is_edge {
                    behind.push(SurfaceBehind {
                        color: back,
                        coc: blur,
                        front_coverage: cover,
                        pixel: (y * SIDE + x) as u32,
                        front_is_far: 0,
                    });
                }
            }
        }
        steady(&mut behind, &mut rgba, &depth);
        let at = |pixel: usize| [pixel % SIDE, pixel / SIDE];
        behind
            .iter()
            .map(|surface| (at(surface.pixel as usize), *surface))
            .collect()
    }

    #[test]
    /// Verifies that the last that shows of a leg stays the leg where a wide front hides its end. With the wall laid under it, the
    /// hidden part of the leg vanished for a few frames of a focus pull.
    fn leg_behind_a_wide_front_is_not_laid_over_the_wall() {
        for coc in [5.0, 6.0, 6.8] {
            for (_, surface) in leg_behind_a_corner(coc)
                .iter()
                .filter(|(at, _)| at[1] == 32 && (30..34).contains(&at[0]))
            {
                assert!((surface.coc - coc).abs() < 0.1, "{coc}: {}", surface.coc);
                assert!(surface.color[0] > 0.7, "{coc}: {:?}", surface.color);
            }
        }
    }

    #[test]
    /// Verifies that a front stays one front while a focus pull changes the blur of its parts. By the ratio of their blurs, half
    /// of a desk stopped belonging to the other half from one frame to the next.
    fn wide_front_does_not_get_narrow_at_once() {
        const SIDE: usize = 64;
        let narrow = |coc: f32| {
            let coc: Vec<f32> = (0..SIDE * SIDE)
                .map(|pixel| if pixel % SIDE < 32 { 20.0 } else { coc })
                .collect();
            let backs = Backs {
                rgba: &vec![0.5; SIDE * SIDE * 4],
                coc: &coc,
                behind: &[],
                slots: &vec![0; SIDE * SIDE],
                size: [SIDE as isize; 2],
            };
            backs.narrow(32 * SIDE + 31, 2.0)
        };
        let steps: Vec<f32> = (0..=40).map(|step| narrow(8.0 + step as f32 * 0.1)).collect();
        for pair in steps.windows(2) {
            assert!((pair[0] - pair[1]).abs() < 0.1, "{} to {}", pair[0], pair[1]);
        }
        assert!(narrow(16.0) < 0.01);
    }

    #[test]
    /// Verifies that the wall is hardly filled in right behind the end of the leg, and that this does not change at once when the
    /// leg gets too blurred to be filled in itself.
    fn wall_is_in_doubt_behind_the_end_of_a_leg() {
        // Pixels right behind the end of the leg that are filled with the wall, and how much they count together.
        let walls = |coc: f32| {
            let (mut filled, mut counted) = (0.0_f32, 0.0_f32);
            for (at, surface) in leg_behind_a_corner(coc) {
                let is_below = (30..34).contains(&at[0]) && (33..37).contains(&at[1]);
                if is_below && surface.color[0] < 0.4 {
                    let doubt = surface.front_is_far.saturating_sub(FRONT_DOUBTED) as f32;
                    filled += 1.0;
                    counted += 1.0 - doubt / DOUBT_STEPS;
                }
            }
            (filled, counted)
        };
        // All of it may be left out: it is the shader that continues the leg there.
        let (filled, counted) = walls(5.0);
        assert!(counted <= 0.2 * filled, "{counted} of {filled}");
        // Beside the leg, away from the corner, the wall is nearer than the leg, and still in doubt.
        for (at, surface) in leg_behind_a_corner(5.0) {
            if (25..28).contains(&at[0]) && (33..36).contains(&at[1]) {
                let doubt = surface.front_is_far.saturating_sub(FRONT_DOUBTED) as f32;
                assert!(doubt > 0.8 * DOUBT_STEPS, "{at:?}: {}", doubt / DOUBT_STEPS);
            }
        }
        let (_, before) = walls(MOST_BLUR - 0.05);
        let (_, after) = walls(MOST_BLUR + 0.05);
        assert!((before - after).abs() < 0.1, "{before} to {after}");
    }

    #[test]
    /// Verifies that what a wide front hides is filled in bit by bit while a focus pull blurs the front, and that no such pixel
    /// turns into a split one when there is no more doubt. The leg of a chair stopped below a desk from one frame to the next.
    fn fill_comes_bit_by_bit_in_a_focus_pull() {
        // How much of the backs behind the closed middle of the wire counts, for a wire with the blur `front`.
        let counted = |front: f32| {
            let (mut rgba, mut coc, mut behind) = wire(1.0, 23..25);
            // One column wider on both sides, as this is about a front that is wide everywhere.
            for x in WIRE[0] - 1..=WIRE[1] + 1 {
                coc.column_mut(x).fill(front);
            }
            let measured = behind.len();
            steady(&mut behind, &mut rgba, &coc);
            let filled = &behind[measured..];
            for surface in filled {
                assert!(surface.front_is_far >= FRONT_DOUBTED, "split at a blur of {front}");
            }
            let certain = |surface: &SurfaceBehind| {
                1.0 - (surface.front_is_far - FRONT_DOUBTED) as f32 / DOUBT_STEPS
            };
            filled.iter().map(certain).sum::<f32>() / (4 * SIZE[1]) as f32
        };
        let steps: Vec<f32> = (0..=40).map(|step| counted(5.5 + step as f32 * 0.1)).collect();
        for (index, pair) in steps.windows(2).enumerate() {
            let front = 5.5 + index as f32 * 0.1;
            assert!((pair[1] - pair[0]).abs() < 0.1, "{front}: {} to {}", pair[0], pair[1]);
        }
        assert!(steps[0] < 0.01 && steps[40] > 0.9, "{} to {}", steps[0], steps[40]);
    }

    #[test]
    /// Verifies that nothing is filled in behind a surface that is hardly more blurred than the backs beside it, on either
    /// side of the blur from which backs count as known: a window post would flash as the focus moves.
    fn front_close_to_its_backs_is_not_filled() {
        for front in [MOST_BLUR - 0.1, MOST_BLUR + 0.1, MOST_BLUR + 1.0] {
            let (mut rgba, mut coc, mut behind) = wire(MOST_BLUR - 1.5, 23..25);
            for value in coc.iter_mut().filter(|value| **value > MOST_BLUR) {
                *value = front;
            }
            let count = behind.len();
            steady(&mut behind, &mut rgba, &coc);
            assert_eq!(behind.len(), count, "front blur {front}");
        }
    }

    #[test]
    /// Verifies that a hair before a wall does not take the light of the lamps farther off, neither while the wall is too blurred
    /// to be known nor as it comes to be: a ghost of the lamp showed beside it, elsewhere with every frame.
    fn hair_before_an_unknown_wall_does_not_take_a_lamp() {
        let [width, height] = SIZE;
        const HAIR: std::ops::Range<usize> = 23..25;
        for step in 0..=20 {
            let wall = -8.0 + 0.1 * step as f32;
            let is_lamp = |x: usize| (14..18).contains(&x) || (30..34).contains(&x);
            let surface = |x: usize| match x {
                _ if HAIR.contains(&x) => ([0.0, 0.0, 0.0, 1.0], 12.0),
                _ if is_lamp(x) => ([50.0, 50.0, 50.0, 1.0], -1.0),
                _ => ([0.1, 0.1, 0.1, 1.0], wall),
            };
            let coc = Array2::from_shape_fn((height, width), |(_, x)| surface(x).1);
            let mut rgba =
                Array3::from_shape_fn((height, width, 4), |(_, x, channel)| surface(x).0[channel]);
            // One split pixel at the end of the hair, with a back that is known: nothing is done far from any.
            let mut behind = vec![SurfaceBehind {
                color: [0.1, 0.1, 0.1, 1.0],
                coc: -1.0,
                front_coverage: 0.95,
                pixel: HAIR.start as u32,
                front_is_far: 0,
            }];
            steady(&mut behind, &mut rgba, &coc);
            let most = behind.iter().map(|back| back.color[0]).fold(0.0, f32::max);
            assert!(most < 0.2, "wall {wall}: {most}");
        }
    }

    #[test]
    /// Verifies that detail behind an even veil stays, however little of it shows.
    fn detail_behind_an_even_veil_stays() {
        let (mut rgba, mut coc, _) = wire(0.0, 0..0);
        coc.fill(12.0);
        let mut behind: Vec<_> = (0..SIZE[0] * SIZE[1])
            .map(|pixel| SurfaceBehind {
                color: rail((pixel % SIZE[0]) as f32, (pixel / SIZE[0]) as f32),
                coc: 0.0,
                front_coverage: 0.95,
                pixel: pixel as u32,
                front_is_far: 0,
            })
            .collect();
        steady(&mut behind, &mut rgba, &coc);
        assert_eq!(behind.len(), SIZE[0] * SIZE[1]);
        assert!(error(&behind) <= 0.0);
    }

    #[test]
    /// Verifies that backs with a wide blur of their own, which hides any notch, stay as they are.
    fn blurred_backs_stay() {
        let (mut rgba, coc, mut behind) = wire(-8.0, 0..0);
        let before: Vec<_> = behind.iter().map(|surface| surface.color).collect();
        steady(&mut behind, &mut rgba, &coc);
        assert!(behind.iter().map(|surface| surface.color).eq(before));
    }

    /// Column of a soft line that a wire crosses beside a sharp one, with the wall far behind showing between the two.
    const SOFT_LINE: usize = 30;
    /// The rows of that wire.
    const CROSSED: std::ops::Range<usize> = 20..24;

    /// Returns the backs after [`steady`] of these lines, `apart` pixels from each other, with the blurs `sharp` and `soft`.
    fn lines_behind_a_wire(apart: usize, sharp: f32, soft: f32) -> Vec<SurfaceBehind> {
        let [width, height] = SIZE;
        let surface = |x: usize| match x {
            _ if x + apart == SOFT_LINE => ([0.5, 0.4, 0.3, 1.0], sharp),
            SOFT_LINE => ([0.8, 0.6, 0.4, 1.0], soft),
            _ => ([0.1, 0.1, 0.1, 1.0], -7.5),
        };
        let mut coc = Array2::from_shape_fn((height, width), |(_, x)| surface(x).1);
        let mut rgba =
            Array3::from_shape_fn((height, width, 4), |(_, x, channel)| surface(x).0[channel]);
        let mut behind = Vec::new();
        for y in CROSSED {
            for x in 0..width {
                let (color, back_coc) = surface(x);
                coc[[y, x]] = 12.0;
                for channel in 0..4 {
                    rgba[[y, x, channel]] = 0.05 * color[channel];
                }
                rgba[[y, x, 3]] = 1.0;
                behind.push(SurfaceBehind {
                    color,
                    coc: back_coc,
                    front_coverage: 0.95,
                    pixel: (y * width + x) as u32,
                    front_is_far: 0,
                });
            }
        }
        steady(&mut behind, &mut rgba, &coc);
        behind
    }

    #[test]
    /// Verifies that a sharp line beside a soft one is not taken for what lies behind that, where the wall farther back shows
    /// between the two. It left a dash of the soft line's own colour in the picture.
    fn line_that_ends_before_a_soft_one_is_not_behind_it() {
        let width = SIZE[0];
        let behind = lines_behind_a_wire(3, -0.5, 5.0);
        let backs: Vec<_> = behind
            .iter()
            .filter(|back| {
                let pixel = back.pixel as usize;
                pixel % width == SOFT_LINE && !CROSSED.contains(&(pixel / width))
            })
            .collect();
        assert!(!backs.is_empty());
        for back in backs {
            assert!(
                back.coc < -7.0,
                "{} {}",
                back.pixel as usize / width,
                back.coc
            );
            // The wall, and a little light of the part of the soft line that the wire hides.
            assert!(back.color[0] < 0.15, "{:?}", back.color);
        }
    }

    #[test]
    /// Verifies that what lies behind a hidden soft line changes little by little while a sharp line beside it comes into
    /// focus, and while it gets blurred itself. It went over to the wall at once when the sharp line began to count.
    fn wall_behind_a_soft_line_does_not_come_at_once() {
        let hidden = |apart: usize, sharp: f32, soft: f32| {
            let pixel = (CROSSED.start * SIZE[0] + SOFT_LINE) as u32;
            let behind = lines_behind_a_wire(apart, sharp, soft);
            behind.iter().find(|back| back.pixel == pixel).unwrap().color[0]
        };
        let sweeps = [
            (0..90).map(|index| hidden(3, -2.4 + index as f32 * 0.01, 5.0)).collect::<Vec<_>>(),
            // Near enough for the line to be looked at with every one of these blurs.
            (0..130).map(|index| hidden(2, -0.5, 1.4 + index as f32 * 0.01)).collect(),
        ];
        for sweep in sweeps {
            let most = sweep
                .windows(2)
                .map(|pair| (pair[1] - pair[0]).abs())
                .fold(0.0, f32::max);
            assert!(most < 0.05, "{most} {sweep:?}");
            assert!(sweep[0] > 0.7 && sweep[sweep.len() - 1] < 0.45, "{sweep:?}");
        }
    }
}

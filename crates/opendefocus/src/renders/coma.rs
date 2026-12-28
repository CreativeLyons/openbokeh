//! The shapes of defocused lights under coma, as a table for the gather. Each ring of a lens with coma draws its own
//! circle, larger and farther out for larger rings. A strong one folds the disc over itself, so the gather cannot find
//! the lens point of a pixel by a warp; it reads finished shapes instead, one per step of the way from the middle of
//! the lens to the corner of the frame. The other round effects of the lens are drawn into the shapes: astigmatism,
//! cat's eye and spherical aberration.
use crate::datamodel::{Settings, non_uniform};
use crate::error::Result;
use crate::renders::resize::{MipmapBuffer, create_mipmaps};
use crate::spherical;
use glam::{FloatExt, Vec2, Vec4, Vec4Swizzles};
use ndarray::Array3;

/// Steps from the middle of the lens to the corner of the frame; `COMA_STEPS` in the gather shader.
pub(crate) const COMA_STEPS: usize = 32;
/// Side of a shape in texels.
const SIDE: usize = 128;
/// Lens points thrown into a shape, which is mirrored as well. Fewer leave ripples in its soft parts.
const POINTS: usize = 250_000;
/// Rings, and spokes in one half of the lens, of the points that a shape is measured with. The other half is the same.
const BOX_POINTS: (usize, usize) = (24, 36);
/// Turn between two neighbours of the points in a sunflower, which cover the lens evenly.
const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653;
/// Largest coma, as a share of the blur radius in the corner.
pub(crate) const MOST_COMA: f32 = 3.0;
/// Narrowest box, as a share of the blur radius. A thinner one would flicker between the pixels.
const THINNEST: f32 = 0.12;
/// Rings at the rim of the lens that the box is measured with as well: the light ends somewhere between them.
const RIM_RINGS: [f32; 6] = [0.999, 0.995, 0.99, 0.982, 0.972, 0.94];
/// Light of a lens point that the box of a shape need not hold.
const FAINTEST: f32 = 0.01;
/// Share of the light that is left of a tail where the box may end: it goes to nothing over the last part.
const FAINTEST_TAIL: f32 = 0.04;
/// Sigmas of the softness of the tail that the box of a shape has room for.
const BLUR_ROOM: f32 = 0.9;
/// The same for the softness of the front, which does not fade.
const FRONT_ROOM: f32 = 2.0;
/// Share of the ellipse of a box that the light goes to nothing in, on the side of the tail.
const FADE: f32 = 0.7;
/// Softness of the head where a shape folds along and across on the same spot.
const FOLD_FRONT: f32 = 0.06;
/// Steps of the softness from the tip to the end of the tail.
const SOFT_STEPS: usize = 7;
/// Steps on the way from the tip to the end of the tail that its light is worked out for.
const WAY_STEPS: usize = 512;
/// Light that a shape need not hold, as a share of the light of an even disc of the same blur. Nearly half of the room of a
/// faded tail holds no more than that, and only a thousandth of all light.
const DIMMEST: f32 = 0.005;
/// Share of the ellipse of the read box over which light up to `DIM_EDGE` goes to nothing, so that no edge is left.
const DIM_ROOM: f32 = 0.3;
const DIM_EDGE: f32 = 0.008;
/// Directions that the farthest places of a shape are looked for in, over half a turn.
const HULL: usize = 24;
/// Radius in full-size pixels that spherical aberration is drawn for: large enough for all of it.
const SPHERICAL_RADIUS: f32 = 64.0;

/// Whether `lens` asks for coma.
pub(crate) fn is_active(lens: &non_uniform::Settings) -> bool {
    lens.coma.enable && lens.coma.amount != 0.0
}

/// Whether the shapes differ in front of and behind the focus. Those of coma and astigmatism alone do not.
fn has_two_sides(lens: &non_uniform::Settings) -> bool {
    lens.catseye.enable
        || (lens.spherical_aberration.enable && lens.spherical_aberration.amount != 0.0)
}

/// Rises smoothly from 0 at `from` to 1 at `to`.
fn smooth(from: f32, to: f32, value: f32) -> f32 {
    let share = ((value - from) / (to - from)).clamp(0.0, 1.0);
    share * share * (3.0 - 2.0 * share)
}

/// The lens as a source sees it at one distance from the middle, in front of or behind the focus. Shapes are in shares
/// of the blur radius, with x pointing away from the middle of the lens.
struct Shape {
    /// Size along and across the direction of the middle, before coma.
    size: Vec2,
    /// Coma along and across.
    coma: Vec2,
    /// How far coma alone would move the middle of the light, which is taken off: otherwise all that is out of focus
    /// moves away from the middle of the lens, and even areas get thin in one place and thick in another.
    shift: f32,
    /// How far the head of a wing is bent, which gives it two pointed corners, and how far those are swept back.
    head: Vec2,
    /// Width of the soft rim of the lens.
    rim: f32,
    /// How much larger red is than green, which changes sides with the coma: a comet ends in red and a teardrop in green.
    color: f32,
    /// Where cat's eye moves the second opening, and its softness, or none.
    eye: Option<(f32, f32)>,
    /// Coefficient of the spherical aberration.
    spherical: f32,
    /// How the shape fades and softens towards the end of its tail.
    tail: Tail,
    /// Softness of the front, as the sigma of a Gaussian.
    front: f32,
    /// Where the light of the tip and of the end of the tail lands along x, before `shift`.
    span: Vec2,
}

/// How a shape gets fainter and softer from its crisp front to the end of its tail, which has no edge.
#[derive(Clone, Copy)]
struct Tail {
    /// Share of the way from the tip to the end that stays as it is.
    start: f32,
    /// How much light is lost on the rest of the way, as a power of e, and the power of the way that it goes by.
    fall: f32,
    bow: f32,
    /// Share of the rest of the way after which the light goes to nothing.
    late: f32,
    /// Sigma of the Gaussian at the end, as a share of the length, and the power of the way that it grows by.
    blur: f32,
    grow: f32,
    /// How much fainter the tip is, where the light gathers, and the share of the way that this fades over.
    calm: Vec2,
    /// Softness of the front in shares of the blur radius, as the sigma of a Gaussian.
    front: f32,
    /// How much of all this a weak coma has, which is nearly a disc.
    share: f32,
}

impl Tail {
    const NONE: Self =
        Self { start: 0.0, fall: 0.0, bow: 1.0, late: 0.5, blur: 0.0, grow: 1.0, calm: Vec2::Y, front: 0.0, share: 0.0 };
    /// Fades about half as much as the other two, nearer to a disc.
    const COMET: Self =
        Self { start: 0.0, fall: 1.1, bow: 0.9, late: 0.4, blur: 0.06, grow: 1.05, calm: Vec2::new(0.4, 0.42), front: 0.045, share: 1.0 };
    const TEARDROP: Self =
        Self { start: 0.3, fall: 1.6, bow: 1.2, late: 0.35, blur: 0.087, grow: 1.5, calm: Vec2::new(0.6, 0.42), front: 0.016, share: 1.0 };
    const WING: Self =
        Self { start: 0.34, fall: 2.1, bow: 1.0, late: 0.4, blur: 0.063, grow: 1.6, calm: Vec2::new(0.0, 0.42), front: 0.035, share: 1.0 };

    /// Returns the tail at the share `share` of the way to `other`.
    fn towards(&self, other: &Self, share: f32) -> Self {
        Self {
            start: self.start.lerp(other.start, share),
            fall: self.fall.lerp(other.fall, share),
            bow: self.bow.lerp(other.bow, share),
            late: self.late.lerp(other.late, share),
            blur: self.blur.lerp(other.blur, share),
            grow: self.grow.lerp(other.grow, share),
            calm: self.calm.lerp(other.calm, share),
            front: self.front.lerp(other.front, share),
            share: self.share.lerp(other.share, share),
        }
    }

    /// Returns how far the place at the share `way` from the tip to the end lies behind the crisp front.
    fn behind(&self, way: f32) -> f32 {
        ((way - self.start) / (1.0 - self.start)).clamp(0.0, 1.0)
    }

    /// Returns the light that is left at the share `way` from the tip to the end.
    fn light(&self, way: f32) -> f32 {
        let behind = self.behind(way);
        let calm = 1.0 - self.share * self.calm.x * (-way / self.calm.y).exp();
        calm * (-self.share * self.fall * behind.powf(self.bow)).exp() * (1.0 - self.share * smooth(self.late, 1.0, behind))
    }

    /// Returns the sigma of the softness there, as a share of the length.
    fn softness(&self, way: f32) -> f32 {
        self.share * self.blur * self.behind(way).powf(self.grow)
    }
}

impl Shape {
    /// Returns the shape at the share `field` of the way to the corner.
    fn new(lens: &non_uniform::Settings, field: f32, near: bool) -> Self {
        // The screen position counts from the middle of a side, so the corner lies at the root of two.
        let powered = |gamma: f32| (field * std::f32::consts::SQRT_2).powf(1.0 / gamma);
        let mut size = Vec2::ONE;
        if lens.astigmatism.enable && lens.astigmatism.amount != 0.0 {
            // The same axis and size as the warp of a disc without coma (`astigmatic_warp` in the gather shader), so that
            // the first bit of coma does not turn the light round.
            let share = crate::convolve_settings::ASTIGMATIC_WARP
                * lens.astigmatism.amount.abs()
                * powered(lens.astigmatism.gamma);
            let narrower = 1.0 / (1.0 + share);
            if lens.astigmatism.amount < 0.0 {
                size.x = narrower;
            } else {
                size.y = narrower;
            }
        }
        let full = lens.coma.amount.clamp(-MOST_COMA, MOST_COMA);
        let amount = full * field;
        let strength = amount.abs();
        // A wing with a tail: the width across the direction of the middle passes through zero between the two, and the
        // tail is stretched. A weak coma has none, it would be a thin line.
        let most = full.abs().min(1.0);
        let whole_wing = lens.coma.wing.clamp(0.0, 1.0) * smooth(0.0, 0.5, most);
        let wing = whole_wing * smooth(0.0, 0.6, field);
        // The coma across sets in first: with both at once the shape would collapse to a line on the way.
        let early = whole_wing * smooth(0.0, 0.5, field);
        let winged = |plain: f32, wing_only: f32| plain + (wing_only - plain) * wing;
        let turned = most.copysign(full);
        // Towards the middle the light gathers in a tip, which a longer shape keeps slender.
        let slender = if amount < 0.0 { 0.95 * strength } else { 0.0 };
        // The coma of a teardrop ends before the shape folds over itself, which would draw a star into its tip.
        let plain = if amount < 0.0 {
            let ends = |most: f32, over: f32| -most * (1.0 - (-strength / over).exp());
            Vec2::new(ends(0.36, 0.36), ends(0.5, 0.4))
        } else {
            // A little narrower than its length: the soft sides of the tail add to the width.
            Vec2::new(amount, amount - 0.08 * amount.min(1.0).powi(2))
        };
        // The length and the coma of a full wing.
        let wing_size = Vec2::new(1.92 * (0.67 + 0.45 * field), 1.0);
        let wing_coma = Vec2::new(0.52 * (0.5 + 0.5 * field), 0.8 * (0.8 + 0.35 * field));
        size *= Vec2::new(
            1.0 + winged(slender, most * (wing_size.x - 1.0)),
            winged(1.0, 0.02),
        );
        let eye = lens.catseye.enable.then(|| {
            let flips = lens.catseye.inverse != lens.catseye.inverse_foreground;
            // Behind the focus the light lies on the side of the lens that it came through, in front on the other.
            let side = if near && !flips { -1.0 } else { 1.0 };
            (
                side * lens.catseye.amount * powered(lens.catseye.gamma),
                lens.catseye.softness.max(0.02),
            )
        });
        let tail = if amount < 0.0 { Tail::TEARDROP } else { Tail::COMET }.towards(&Tail::WING, wing);
        let mut shape = Self {
            size,
            shift: 0.0,
            coma: Vec2::new(
                winged(plain.x, turned * wing_coma.x),
                plain.y + (turned * wing_coma.y - plain.y) * early,
            ),
            head: wing * turned * Vec2::new(2.0 * wing_coma.x - 0.707 * wing_size.x + 0.25, 0.75),
            rim: 0.05 + 0.07 * amount.clamp(0.0, 1.0),
            color: 0.04 * lens.coma.color.clamp(0.0, 1.0) * smooth(0.0, 0.3, strength).copysign(amount),
            eye,
            tail: Tail { share: smooth(0.0, 0.4, strength), ..tail },
            // A comet and a wing fold over themselves in front, which would draw bright lines. Real ones have a soft head.
            front: tail.front * smooth(0.0, 0.3, strength),
            span: Vec2::ZERO,
            spherical: if lens.spherical_aberration.enable {
                let radius = if near {
                    SPHERICAL_RADIUS
                } else {
                    -SPHERICAL_RADIUS
                };
                spherical::coefficient(
                    lens.spherical_aberration.amount.clamp(-1.0, 1.0),
                    radius,
                    1.0,
                )
            } else {
                0.0
            },
        };
        let plain = Self {
            coma: Vec2::ZERO,
            head: Vec2::ZERO,
            tail: Tail::NONE,
            ..shape
        };
        shape.front = shape.front.hypot(FOLD_FRONT * smooth(0.0, 0.3, wing) * shape.folds_together());
        shape.span = shape.ends();
        let plain = plain.middle_of_light(None);
        shape.shift = shape.middle_of_light(None) - plain;
        if shape.tail.share > 0.0 {
            // The light that the end of the tail loses moves the middle once more, and the box along with it.
            shape.shift += shape.middle_of_light(Some(shape.bounds())) - plain;
        }
        shape
    }

    /// Returns how close together the shape folds along and across the direction of the middle, 1 for on the same spot.
    /// There most of the light would gather in one point, on the way from a comet or a teardrop to a wing.
    fn folds_together(&self) -> f32 {
        if self.coma.x == 0.0 || self.coma.y == 0.0 { return 0.0; }
        let (along, across) = (self.size.x / (6.0 * self.coma.x), self.size.y / (2.0 * self.coma.y));
        (-((along - across) / 0.4).powi(2)).exp()
    }

    /// Returns `span`: a comet and a wing have their tail on the outside, a teardrop on the inside.
    fn ends(&self) -> Vec2 {
        let (mut low, mut high) = (f32::MAX, f32::MIN);
        for (_, point) in even_points() {
            if self.lens_light(point.x, point.y) > 0.0 {
                let along = self.place(point.x, point.y).x;
                (low, high) = (low.min(along), high.max(along));
            }
        }
        if self.coma.y < 0.0 { Vec2::new(high, low) } else { Vec2::new(low, high) }
    }

    /// Returns how far on the way from the tip to the end of the tail the light at `along` lies.
    fn way(&self, along: f32) -> f32 {
        let length = self.span.y - self.span.x;
        if length == 0.0 { return 0.0; }
        ((along + self.shift - self.span.x) / length).clamp(0.0, 1.0)
    }

    /// Returns the sigma of the softness of the tail at the share `way` from the tip to the end.
    fn softness(&self, way: f32) -> f32 {
        (self.span.y - self.span.x).abs() * self.tail.softness(way)
    }

    /// Returns how far away from the source the light lands in the mean, faded out in the box `bounds`.
    fn middle_of_light(&self, bounds: Option<Vec4>) -> f32 {
        let (mut all, mut along) = (0.0, 0.0);
        for (radius, point) in even_points() {
            let place = self.place(point.x, point.y);
            let left = bounds.map_or(1.0, |bounds| self.faded(Vec2::new((place.x - bounds.x) / bounds.y, place.y / bounds.z)));
            let light = radius * self.light(point.x, point.y) * left;
            all += light;
            along += light * place.x;
        }
        along / all.max(f32::MIN_POSITIVE)
    }

    /// Returns where the light through the lens point (`u`, `v`) lands.
    fn place(&self, u: f32, v: f32) -> Vec2 {
        let x = self.size.x * u + self.coma.x * (3.0 * u * u + v * v) - self.shift;
        let y = self.size.y * v + self.coma.y * 2.0 * u * v;
        // The head of a wing lies on the side of the lens away from its tail.
        let front = -u * self.coma.y.signum();
        let corners = self.head.x * smooth(0.0, 0.7, front) * v * v + self.head.y * smooth(0.0, 0.5, front) * y * y;
        Vec2::new(x + corners, y)
    }

    /// Returns how much light comes through the lens point (`u`, `v`) and lands.
    fn light(&self, u: f32, v: f32) -> f32 {
        let light = self.lens_light(u, v);
        if self.tail.share == 0.0 || light <= 0.0 { return light; }
        light * self.tail.light(self.way(self.place(u, v).x))
    }

    /// Returns how much light comes through the lens point (`u`, `v`).
    fn lens_light(&self, u: f32, v: f32) -> f32 {
        let radius = (u * u + v * v).sqrt();
        let mut light = smooth(0.0, self.rim, 1.0 - radius);
        if let Some((shift, softness)) = self.eye {
            let away = Vec2::new(2.0 * u + shift, 2.0 * v).length_squared();
            light *= ((1.0 - 0.25 * away) / (0.5 * softness)).clamp(0.0, 1.0);
        }
        if self.spherical != 0.0 {
            light *= spherical::profile(radius, self.spherical);
        }
        light
    }

    /// Returns the box of the shape: its middle along x, half its length, half its width, and the farthest that light
    /// lands. The whole shape lies in the ellipse of the box.
    ///
    /// The box ends where the tail gets faint. A weak coma has little of a tail, so its box goes over to that by and by.
    fn bounds(&self) -> Vec4 {
        let share = self.tail.share.powi(4);
        let part = |cut: bool, share: f32| if share > 0.0 { share * self.measured_box(cut) } else { Vec4::ZERO };
        let bounds = part(false, 1.0 - share) + part(true, share);
        with_reach(bounds)
    }

    /// Returns the box of the shape, all of it or only up to where a full tail gets faint when `cut`.
    fn measured_box(&self, cut: bool) -> Vec4 {
        let tail = Tail { share: 1.0, ..self.tail };
        let larger = 1.0 + self.color.abs();
        let rings = BOX_POINTS.0;
        let mut radii: Vec<f32> = (1..rings).map(|ring| ring as f32 / rings as f32).chain(RIM_RINGS).collect();
        radii.sort_by(f32::total_cmp);
        // The light at a lens point, 1 where the box may end, and where it lands.
        let measured = |point: Vec2| {
            let place = larger * self.place(point.x, point.y);
            let tail = if cut { tail.light(self.way(place.x)) / FAINTEST_TAIL } else { f32::MAX };
            ((self.lens_light(point.x, point.y) / FAINTEST).min(tail), place)
        };
        let mut lit = Vec::new();
        for spoke in spokes() {
            let points: Vec<_> = radii.iter().map(|radius| measured(*radius * *spoke)).collect();
            lit.extend(points.iter().filter(|(light, _)| *light > 1.0).map(|(_, place)| *place));
            // Between two points the box ends where the light does. Kept to whole points, it would jump with the settings.
            lit.extend(points.windows(2).filter(|pair| (pair[0].0 > 1.0) != (pair[1].0 > 1.0)).map(|pair| {
                let share = (1.0 - pair[0].0) / (pair[1].0 - pair[0].0);
                pair[0].1.lerp(pair[1].1, share)
            }));
        }
        let places: Vec<Vec2> = lit
            .into_iter()
            .flat_map(|place| {
                let room = (BLUR_ROOM * self.softness(self.way(place.x))).hypot(FRONT_ROOM * self.front);
                const SLANT: f32 = std::f32::consts::FRAC_1_SQRT_2;
                [(1.0, 0.0), (SLANT, SLANT), (0.0, 1.0), (-SLANT, SLANT), (-1.0, 0.0)]
                    .map(|(along, up)| Vec2::new(place.x, place.y.abs()) + room * Vec2::new(along, up))
            })
            .collect();
        let low = places.iter().fold(0.0_f32, |low, place| low.min(place.x));
        let high = places.iter().fold(0.0_f32, |high, place| high.max(place.x));
        let wide = places
            .iter()
            .fold(0.0_f32, |wide, place| wide.max(place.y.abs()));
        let middle = 0.5 * (low + high);
        let half = Vec2::new(0.5 * (high - low), wide).max(Vec2::splat(THINNEST));
        let corner = places
            .iter()
            .map(|place| ((*place - Vec2::new(middle, 0.0)) / half).length())
            .fold(1.0_f32, f32::max);
        // Room for the texels that the rim is spread over, and for what lies between the measured points.
        let half = half * corner * (1.0 + 5.0 / SIDE as f32);
        Vec4::new(middle, half.x, half.y, 0.0)
    }

    /// Returns the box that the gather reads, as `bounds` does it for `look`, the box that the shape fades out in. This one
    /// ends where the light gets too dim to see: the time of the gather grows with the size of the box.
    fn read_box(&self, look: Vec4) -> Vec4 {
        let larger = 1.0 + self.color.abs();
        let rings = BOX_POINTS.0;
        let mut radii: Vec<f32> = (1..rings).map(|ring| ring as f32 / rings as f32).chain(RIM_RINGS).collect();
        radii.sort_by(f32::total_cmp);
        // Where the light through each lens point lands, one row per spoke, and how much it is.
        let (spokes, row) = (spokes(), radii.len());
        let landed: Vec<(Vec2, f32)> = spokes
            .iter()
            .flat_map(|spoke| radii.iter().map(move |radius| *radius * *spoke))
            .map(|point| {
                let place = self.place(point.x, point.y);
                let light = self.lens_light(point.x, point.y);
                if self.tail.share == 0.0 || light <= 0.0 { return (place, light); }
                (place, light * self.tail.light(self.way(place.x)) * self.faded(in_box(place, look)))
            })
            .collect();
        // The mean over the lens: a ring stands for the part of it halfway to its neighbours.
        let edge = |ring: usize| if ring == 0 { 0.0 } else if ring == row { 1.0 } else { 0.5 * (radii[ring - 1] + radii[ring]) };
        let mean = landed.iter().enumerate().map(|(at, (_, light))| light * (edge(at % row + 1).powi(2) - edge(at % row).powi(2))).sum::<f32>() / spokes.len() as f32;
        if mean <= 0.0 { return look; }
        // How bright that light is, in shares of `DIMMEST`: what is spread over a larger area is dimmer by as much.
        let turn = std::f32::consts::PI / (spokes.len() - 1) as f32;
        let bright = |spoke: usize, ring: usize| {
            let at = |spoke: usize, ring: usize| landed[spoke * row + ring].0;
            let (inner, outer) = (ring.saturating_sub(1), (ring + 1).min(row - 1));
            let (left, right) = (spoke.saturating_sub(1), (spoke + 1).min(spokes.len() - 1));
            let along = (at(spoke, outer) - at(spoke, inner)) / (radii[outer] - radii[inner]);
            let across = (at(right, ring) - at(left, ring)) / ((right - left) as f32 * turn * radii[ring]);
            let area = along.perp_dot(across).abs().max(1.0e-3);
            landed[spoke * row + ring].1 / (mean * area * DIMMEST)
        };
        let mut lit: Vec<(f32, Vec2)> = Vec::new();
        for spoke in 0..spokes.len() {
            let points: Vec<_> = (0..row).map(|ring| (bright(spoke, ring), larger * landed[spoke * row + ring].0)).collect();
            lit.extend(points.iter().filter(|(light, _)| *light > 1.0));
            lit.extend(points.windows(2).filter(|pair| (pair[0].0 > 1.0) != (pair[1].0 > 1.0)).map(|pair| {
                (1.0, pair[0].1.lerp(pair[1].1, (1.0 - pair[0].0) / (pair[1].0 - pair[0].0)))
            }));
        }
        if lit.is_empty() { return look; }
        // The farthest place in every direction. What is soft reaches farther, the more so the brighter it is.
        let mut farthest = [(f32::MIN, Vec2::ZERO); HULL];
        for (light, place) in lit {
            let place = Vec2::new(place.x, place.y.abs());
            let deep = (0.6 * (0.5 * light).ln()).clamp(0.0, 2.7);
            let room = if deep > 0.0 { deep * self.softness(self.way(place.x / larger)).hypot(self.front) } else { 0.0 };
            for (most, direction) in farthest.iter_mut().zip(hull_directions()) {
                let far = place.dot(*direction) + room;
                if far > most.0 { *most = (far, place + room * *direction); }
            }
        }
        let places = farthest.map(|(_, place)| place);
        let (middle, half) = smallest_ellipse(&places);
        // Room for the texels that the rim is spread over, and for what lies between the measured points.
        let half = half.max(Vec2::splat(THINNEST)) * (1.0 + 5.0 / SIDE as f32);
        with_reach(Vec4::new(middle, half.x, half.y, 0.0))
    }

    /// Returns the light that is left at `place`, in shares of the box: it goes to nothing before the ellipse ends on the
    /// side of the tail, which leaves no edge there. That keeps the boxes small, and with them the time of the gather.
    fn faded(&self, place: Vec2) -> f32 {
        1.0 - self.tail.share * smooth(1.0 - FADE, 1.0, place.length()) * smooth(-0.1, 0.4, self.coma.y.signum() * place.x)
    }

    /// Lets the light of `plane`, which fills the box `bounds`, go to nothing towards the end of the tail.
    fn fade_out(&self, plane: &mut [f32], bounds: Vec4) {
        let look = self.bounds();
        for (at, light) in plane.iter_mut().enumerate() {
            let place = box_place(at);
            *light *= self.faded(in_box(Vec2::new(bounds.x + place.x * bounds.y, place.y * bounds.z), look));
        }
    }

    /// Draws the shape into its box `bounds`. Every channel holds the light of an even disc of one in the box.
    fn draw(&self, bounds: Vec4, points: &[Vec2]) -> Array3<f32> {
        // Without coloured rims all channels are the green one.
        // Blue never reaches beyond green, or the rim of a teardrop would be blue.
        let scales = [1.0, 1.0 + self.color, 1.0 + 0.5 * self.color.min(0.0)];
        let scales = if self.color == 0.0 {
            &scales[..1]
        } else {
            &scales[..]
        };
        // One plane per step of the softness: they are blurred by different amounts and then added up.
        let softest = self.softness(1.0);
        let steps = if softest > 0.0 { SOFT_STEPS } else { 1 };
        // The light and the step for places on the way, which are slow to work out for every point.
        let along: Vec<Vec2> = (0..=WAY_STEPS + 1)
            .map(|at| {
                let way = at as f32 / WAY_STEPS as f32;
                // The steps lie closer together where the shape is crisp.
                let step = if steps > 1 { (self.softness(way) / softest).sqrt() * (steps - 1) as f32 } else { 0.0 };
                Vec2::new(self.tail.light(way.min(1.0)), step)
            })
            .collect();
        let mut planes = vec![vec![vec![0.0_f32; SIDE * SIDE]; steps]; scales.len()];
        for point in points {
            let light = self.lens_light(point.x, point.y);
            if light <= 0.0 {
                continue;
            }
            let place = self.place(point.x, point.y);
            let way = self.way(place.x) * WAY_STEPS as f32;
            let at = way as usize;
            let here = along[at].lerp(along[at + 1], way - at as f32);
            let (light, step) = (light * here.x, here.y);
            let first = (step as usize).min(steps.saturating_sub(2));
            for (plane, scale) in planes.iter_mut().zip(scales) {
                let place = *scale * place;
                let share = Vec2::new((place.x - bounds.x) / bounds.y, place.y / bounds.z);
                let texel = (share * 0.5 + 0.5) * SIDE as f32 - 0.5;
                let corner = texel
                    .floor()
                    .clamp(Vec2::ZERO, Vec2::splat((SIDE - 2) as f32));
                let share = (texel - corner).clamp(Vec2::ZERO, Vec2::ONE);
                let at = corner.y as usize * SIDE + corner.x as usize;
                for (index, part) in [(first, 1.0 - (step - first as f32)), (first + 1, step - first as f32)] {
                    if part <= 0.0 { continue; }
                    let (plane, light) = (&mut plane[index], light * part);
                    plane[at] += light * (1.0 - share.x) * (1.0 - share.y);
                    plane[at + 1] += light * share.x * (1.0 - share.y);
                    plane[at + SIDE] += light * (1.0 - share.x) * share.y;
                    plane[at + SIDE + 1] += light * share.x * share.y;
                }
            }
        }
        let texels = 0.5 * SIDE as f32 / Vec2::new(bounds.y, bounds.z);
        let planes: Vec<_> = planes.iter().map(|plane| {
            let mut all = vec![0.0_f32; SIDE * SIDE];
            for (index, plane) in plane.iter().enumerate() {
                let sigma = (softest * (index as f32 / (steps - 1).max(1) as f32).powi(2)).hypot(self.front);
                let soft = blurred_down(&blurred_along(plane, sigma * texels.x), sigma * texels.y);
                all.iter_mut().zip(soft).for_each(|(all, light)| *all += light);
            }
            let mut all = mirrored(&soften(&all));
            if steps > 1 { self.fade_out(&mut all, bounds); }
            let mut all = with_even_light(all);
            if self.tail.share > 0.0 {
                let dim = self.tail.share * DIM_EDGE * bounds.y * bounds.z;
                for (at, light) in all.iter_mut().enumerate() {
                    *light = (*light - dim * smooth(1.0 - DIM_ROOM, 1.0, box_place(at).length())).max(0.0);
                }
                all = with_even_light(all);
            }
            all
        }).collect();
        Array3::from_shape_fn((SIDE, SIDE, 4), |(y, x, channel)| {
            let plane = match channel {
                0 => planes.get(1),
                2 => planes.get(2),
                _ => None,
            };
            plane.unwrap_or(&planes[0])[y * SIDE + x]
        })
    }
}

/// Returns the place of a texel of a shape in its box, from -1 to 1.
fn box_place(texel: usize) -> Vec2 {
    let centred = |texel: usize| (texel as f32 + 0.5) / SIDE as f32 * 2.0 - 1.0;
    Vec2::new(centred(texel % SIDE), centred(texel / SIDE))
}

/// Returns `place` in shares of the box `bounds`, from -1 to 1.
fn in_box(place: Vec2, bounds: Vec4) -> Vec2 {
    Vec2::new((place.x - bounds.x) / bounds.y, place.y / bounds.z)
}

/// Returns the box `bounds` with the farthest that light lands in its ellipse.
fn with_reach(bounds: Vec4) -> Vec4 {
    let (middle, half) = (bounds.x.abs(), bounds.yz());
    let reach = (Vec2::new(middle, 0.0) + half).length().min(middle + half.max_element());
    bounds.xyz().extend(reach)
}

/// Returns the directions in the upper half that the farthest places of a shape are looked for in.
fn hull_directions() -> &'static [Vec2; HULL] {
    static DIRECTIONS: std::sync::OnceLock<[Vec2; HULL]> = std::sync::OnceLock::new();
    DIRECTIONS.get_or_init(|| {
        std::array::from_fn(|step| {
            let (up, along) = (step as f32 / (HULL - 1) as f32 * std::f32::consts::PI).sin_cos();
            Vec2::new(along, up)
        })
    })
}

/// Returns the middle along x and the half axes of the smallest ellipse around `places` and their mirror images below. It
/// has no second best, so it follows places that move without a jump.
fn smallest_ellipse(places: &[Vec2]) -> (f32, Vec2) {
    // The area of the ellipse around `middle` that is `share` times as wide as long, over that of a circle of one.
    let area = |middle: f32, share: f32| {
        places.iter().map(|place| share * (place.x - middle).powi(2) + place.y * place.y / share).fold(0.0_f32, f32::max)
    };
    let share_at = |middle: f32| lowest(-1.6, 1.6, |power: f32| area(middle, power.exp())).exp();
    let (low, high) = places.iter().fold((f32::MAX, f32::MIN), |(low, high), place| (low.min(place.x), high.max(place.x)));
    let middle = lowest(low, high, |middle| area(middle, share_at(middle)));
    let share = share_at(middle);
    let length = (area(middle, share) / share).sqrt();
    (middle, Vec2::new(length, share * length))
}

/// Returns where `value` is lowest between `low` and `high`. It has to fall up to there and to rise from there on.
fn lowest(mut low: f32, mut high: f32, value: impl Fn(f32) -> f32) -> f32 {
    const GOLDEN: f32 = 0.618_034;
    let (mut left, mut right) = (high - GOLDEN * (high - low), low + GOLDEN * (high - low));
    let (mut at_left, mut at_right) = (value(left), value(right));
    for _ in 0..18 {
        if at_left < at_right {
            (high, right, at_right) = (right, left, at_left);
            left = high - GOLDEN * (high - low);
            at_left = value(left);
        } else {
            (low, left, at_left) = (left, right, at_right);
            right = low + GOLDEN * (high - low);
            at_right = value(right);
        }
    }
    0.5 * (low + high)
}

/// Returns the spokes in one half of the lens that the shapes are measured with.
fn spokes() -> &'static [Vec2] {
    static SPOKES: std::sync::OnceLock<Vec<Vec2>> = std::sync::OnceLock::new();
    SPOKES.get_or_init(|| {
        let spokes = BOX_POINTS.1;
        (0..=spokes)
            .map(|spoke| {
                let (v, u) = (spoke as f32 / spokes as f32 * std::f32::consts::PI).sin_cos();
                Vec2::new(u, v)
            })
            .collect()
    })
}

/// Returns the radius and the place of points in one half of the lens, in even rings.
fn even_points() -> impl Iterator<Item = (f32, Vec2)> {
    let rings = BOX_POINTS.0;
    (0..rings)
        .map(move |ring| (ring as f32 + 0.5) / rings as f32)
        .flat_map(|radius| spokes().iter().map(move |spoke| (radius, radius * *spoke)))
}

/// Spreads the points in `plane`, which lie a little unevenly between the texels.
fn soften(plane: &[f32]) -> Vec<f32> {
    let at = |y: usize, x: usize| if y < SIDE && x < SIDE { plane[y * SIDE + x] } else { 0.0 };
    let mut soft = Vec::with_capacity(SIDE * SIDE);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let row = |y: usize| 0.25 * at(y, x.wrapping_sub(1)) + 0.5 * at(y, x) + 0.25 * at(y, x + 1);
            soft.push(0.25 * row(y.wrapping_sub(1)) + 0.5 * row(y) + 0.25 * row(y + 1));
        }
    }
    soft
}

/// Adds the light of `plane` to its mirror image on the other side of the direction of the middle.
fn mirrored(plane: &[f32]) -> Vec<f32> {
    (0..SIDE)
        .flat_map(|y| {
            let rows = plane[y * SIDE..][..SIDE].iter().zip(&plane[(SIDE - 1 - y) * SIDE..][..SIDE]);
            rows.map(|(here, there)| here + there)
        })
        .collect()
}

/// Scales `soft` to the light of an even disc.
fn with_even_light(mut soft: Vec<f32>) -> Vec<f32> {
    let total: f64 = soft.iter().map(|value| f64::from(*value)).sum();
    let even = std::f64::consts::FRAC_PI_4 * (SIDE * SIDE) as f64;
    let scale = (even / total.max(1.0e-9)) as f32;
    soft.iter_mut().for_each(|value| *value *= scale);
    soft
}

/// Returns the weights of a Gaussian of `sigma` texels, which add up to 1: the parts of a shape are blurred by different
/// sigmas and have to keep their light.
fn gaussian(sigma: f32) -> Vec<f32> {
    let reach = (3.0 * sigma).ceil() as isize;
    let weights = (-reach..=reach).map(|away| (-0.5 * (away as f32 / sigma.max(1.0e-6)).powi(2)).exp());
    let all: f32 = weights.clone().sum();
    weights.map(|weight| weight / all).collect()
}

/// Returns `plane` blurred by a Gaussian of `sigma` texels along x.
fn blurred_along(plane: &[f32], sigma: f32) -> Vec<f32> {
    let weights = gaussian(sigma);
    let reach = weights.len() / 2;
    let mut soft = vec![0.0; SIDE * SIDE];
    let mut row = vec![0.0; SIDE + 2 * reach];
    for (from, to) in plane.chunks_exact(SIDE).zip(soft.chunks_exact_mut(SIDE)) {
        row[reach..reach + SIDE].copy_from_slice(from);
        for (away, weight) in weights.iter().enumerate() {
            to.iter_mut().zip(&row[away..]).for_each(|(to, from)| *to += weight * from);
        }
    }
    soft
}

/// Returns `plane` blurred by a Gaussian of `sigma` texels along y.
fn blurred_down(plane: &[f32], sigma: f32) -> Vec<f32> {
    let weights = gaussian(sigma);
    let reach = weights.len() / 2;
    let mut soft = vec![0.0; SIDE * SIDE];
    for (y, to) in soft.chunks_exact_mut(SIDE).enumerate() {
        for (away, weight) in weights.iter().enumerate() {
            let from = (y + away).wrapping_sub(reach);
            if from < SIDE {
                to.iter_mut().zip(&plane[from * SIDE..]).for_each(|(to, from)| *to += weight * from);
            }
        }
    }
    soft
}

/// Returns lens points that cover the lens evenly, as the seeds of a sunflower do.
fn sunflower() -> Vec<Vec2> {
    (0..POINTS)
        .map(|point| {
            let radius = ((point as f32 + 0.5) / POINTS as f32).sqrt();
            let (v, u) = (point as f64 * GOLDEN_ANGLE % std::f64::consts::TAU).sin_cos();
            radius * Vec2::new(u as f32, v as f32)
        })
        .collect()
}

/// Returns the shape of step `index` of the table: first those behind the focus, then those in front of it.
fn shape_at(lens: &non_uniform::Settings, index: usize) -> Shape {
    let field = (index % COMA_STEPS) as f32 / (COMA_STEPS - 1) as f32;
    Shape::new(lens, field, index >= COMA_STEPS)
}

/// Returns the boxes of all shapes behind and in front of the focus for the gather, zero without coma. The last component holds the farthest reach of
/// the shape and of all those nearer to the middle.
pub(crate) fn boxes(lens: &non_uniform::Settings) -> Boxes {
    /// Boxes of the last lenses. A frame asks for them many times, and a rack focus for the same ones in every frame.
    static LAST: std::sync::Mutex<Vec<(non_uniform::Settings, Boxes)>> = std::sync::Mutex::new(Vec::new());
    /// Lenses that are kept.
    const KEPT: usize = 4;
    if !is_active(lens) {
        return [[Vec4::ZERO; COMA_STEPS]; 2];
    }
    let last = || LAST.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((_, boxes)) = last().iter().find(|(kept, _)| kept == lens) {
        return *boxes;
    }
    let boxes = measured_boxes(lens);
    let mut last = last();
    last.truncate(KEPT - 1);
    last.insert(0, (*lens, boxes));
    boxes
}

/// Boxes of the shapes behind and in front of the focus.
type Boxes = [[Vec4; COMA_STEPS]; 2];

/// Measures the shapes for `boxes`.
fn measured_boxes(lens: &non_uniform::Settings) -> Boxes {
    let mut sides = [[Vec4::ZERO; COMA_STEPS]; 2];
    let different = if has_two_sides(lens) { 2 } else { 1 };
    let boxes = sides.as_flattened_mut();
    for index in 0..different * COMA_STEPS {
        let shape = shape_at(lens, index);
        boxes[index] = shape.read_box(shape.bounds());
        if index % COMA_STEPS == 0 {
            // The middle has no direction to point away from.
            let half = boxes[index].y.max(boxes[index].z);
            boxes[index] = Vec4::new(0.0, half, half, half);
        } else {
            boxes[index].w = boxes[index].w.max(boxes[index - 1].w);
        }
    }
    if different == 1 {
        sides[1] = sides[0];
    }
    sides
}

/// Returns how many times the blur radius the shapes reach at most, 1 without coma.
pub(crate) fn reach(lens: &non_uniform::Settings) -> f32 {
    boxes(lens)
        .as_flattened()
        .iter()
        .fold(1.0, |reach: f32, shape| reach.max(shape.w))
}

/// Returns how many times the blur radius the strongest shape reaches with the dim end of its tail, which the gather does
/// not read. The largest blur is held by that.
pub(crate) fn whole_reach(lens: &non_uniform::Settings) -> f32 {
    if !is_active(lens) { return 1.0; }
    let sides = if has_two_sides(lens) { 2 } else { 1 };
    (1..=sides).map(|side| shape_at(lens, side * COMA_STEPS - 1).bounds().w).fold(1.0, f32::max)
}

/// Scales the mip level `mip` of a shape so that the ellipse in its box, which is all that the gather reads, holds the
/// light of an even disc. A smaller level spreads the light over the edge, and a small blur would lose up to a fifth of
/// it: the blur of a surface then covered less than the surface did, and what lies behind it shone through.
fn keep_light(mip: &mut Array3<f32>) {
    /// Places along a side that the ellipse is measured at.
    const PLACES: usize = 64;
    let (height, width, channels) = mip.dim();
    // The texels on both sides of a place and the share of the second one, as a sampler reads them.
    let around = |place: usize, size: usize| {
        let at = ((place as f32 + 0.5) / PLACES as f32 * size as f32 - 0.5).clamp(0.0, (size - 1) as f32);
        let first = at as usize;
        (first, (first + 1).min(size - 1), at - first as f32)
    };
    let centred = |place: usize| (place as f32 + 0.5) / PLACES as f32 * 2.0 - 1.0;
    let mut light = vec![0.0_f32; channels];
    let mut places = 0;
    for y in 0..PLACES {
        let (top, bottom, down) = around(y, height);
        for x in 0..PLACES {
            if centred(x).hypot(centred(y)) >= 1.0 {
                continue;
            }
            let (left, right, over) = around(x, width);
            places += 1;
            for (channel, light) in light.iter_mut().enumerate() {
                let row = |y: usize| mip[[y, left, channel]] * (1.0 - over) + mip[[y, right, channel]] * over;
                *light += row(top) * (1.0 - down) + row(bottom) * down;
            }
        }
    }
    for ((_, _, channel), value) in mip.indexed_iter_mut() {
        if light[channel] > 0.0 {
            *value *= places as f32 / light[channel];
        }
    }
}

/// Draws the table of shapes of `settings` as an aperture with one step per shape.
///
/// # Errors
/// Returns an error when a mip chain cannot be built.
pub(crate) fn build(settings: &Settings) -> Result<MipmapBuffer> {
    let lens = &settings.non_uniform;
    let boxes = boxes(lens);
    let sides = if has_two_sides(lens) { 2 } else { 1 };
    let points = sunflower();
    let points = points.as_slice();
    let tasks: Vec<_> = (0..sides * COMA_STEPS)
        .map(|index| {
            let bounds = boxes.as_flattened()[index];
            move || {
                let mut mips = create_mipmaps(&shape_at(lens, index).draw(bounds, points))?;
                mips.iter_mut().skip(1).for_each(keep_light);
                Ok(mips)
            }
        })
        .collect();
    let steps = crate::parallel::run_all(tasks)
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    MipmapBuffer::from_steps(steps)
}

/// What a table is drawn from: renders with equal keys draw the same one.
pub(crate) fn key(lens: &non_uniform::Settings) -> Option<non_uniform::Settings> {
    is_active(lens).then_some(*lens)
}

#[cfg(test)]
/// Tests of the shapes, without a GPU.
mod tests {
    use super::*;
    use crate::convolve_settings::{GlobalFlags, NonUniformFlags};
    use crate::datamodel::{IVector4, render::RenderSpecs, settings_to_convolve_settings};

    /// Amounts of coma and wing from the egg to the strongest shapes, and with the other effects of the lens.
    fn lenses() -> Vec<non_uniform::Settings> {
        let mut lenses = Vec::new();
        for (amount, wing) in [(0.15, 0.0), (1.0, 0.0), (3.0, 0.0), (-0.4, 0.0), (-1.0, 0.0), (1.0, 1.0), (-1.0, 1.0), (0.6, 0.5)] {
            for effects in [false, true] {
                let mut lens = non_uniform::Settings::default();
                lens.coma.enable = true;
                lens.coma.amount = amount;
                lens.coma.wing = wing;
                lens.coma.color = 1.0;
                lens.catseye.enable = effects;
                lens.astigmatism.enable = effects;
                lens.spherical_aberration.enable = effects;
                lens.spherical_aberration.amount = 0.5;
                lenses.push(lens);
            }
        }
        lenses
    }

    #[test]
    /// Every shape holds the light of an even disc, all of it in the ellipse that the gather reads, and none of it lands
    /// farther away than the reach.
    fn shapes_keep_their_light_in_their_boxes() {
        let points = sunflower();
        for lens in lenses() {
            let boxes = boxes(&lens);
            for index in [1, 8, 18, COMA_STEPS - 1, COMA_STEPS + 10, 2 * COMA_STEPS - 1] {
                let bounds = boxes.as_flattened()[index];
                let image = shape_at(&lens, index).draw(bounds, &points);
                let even = std::f32::consts::FRAC_PI_4 * (SIDE * SIDE) as f32;
                for channel in 0..4 {
                    let (mut all, mut outside) = (0.0, 0.0);
                    for ((y, x), light) in image.index_axis(ndarray::Axis(2), channel).indexed_iter() {
                        let place = (Vec2::new(x as f32, y as f32) + 0.5) / (0.5 * SIDE as f32) - 1.0;
                        let lands = Vec2::new(bounds.x + place.x * bounds.y, place.y * bounds.z);
                        all += light;
                        if place.length() >= 1.0 || lands.length() > bounds.w {
                            outside += light;
                        }
                    }
                    let name = format!("{:?} shape {index} channel {channel}", lens.coma);
                    assert!((all / even - 1.0).abs() < 1.0e-3, "{name}: light {}", all / even);
                    assert!(outside / even < 1.0e-3, "{name}: {} lies outside", outside / even);
                }
            }
        }
    }

    #[test]
    /// Shapes without coloured rims are read as one channel, those with them are not. The shape in the middle of the lens
    /// has no colour of its own.
    fn only_shapes_without_colour_are_monochrome() {
        let mut settings = Settings::default();
        settings.non_uniform.coma = non_uniform::Coma { enable: true, amount: 0.6, wing: 0.5, color: 0.0 };
        assert!(build(&settings).unwrap().is_monochrome());
        settings.non_uniform.coma.color = 1.0;
        assert!(!build(&settings).unwrap().is_monochrome());
    }

    #[test]
    /// The reach never falls on the way to the corner, so the largest one of a tile is that of its farthest pixel.
    fn the_reach_never_falls() {
        for lens in lenses() {
            let boxes = boxes(&lens);
            for side in boxes {
                assert!(side.windows(2).all(|pair| pair[0].w <= pair[1].w), "{:?}", lens.coma);
            }
        }
    }

    #[test]
    /// Without an amount, or switched off, the gather gets the same settings as without coma.
    fn no_coma_leaves_the_gather_as_it_is() {
        let settings = Settings::default();
        let gather_with = |settings: &Settings| {
            let region = IVector4 { x: 0, y: 0, z: 64, w: 48 };
            let specs = RenderSpecs { full_region: region, render_region: region };
            settings_to_convolve_settings(settings, &specs, glam::UVec2::splat(256), 64 * 48)
        };
        let plain = gather_with(&settings);
        for (enable, amount) in [(true, 0.0), (false, 1.0)] {
            let mut without = settings.clone();
            without.non_uniform.coma = non_uniform::Coma { enable, amount, wing: 1.0, color: 1.0 };
            let gather = gather_with(&without);
            assert_eq!(bytemuck::bytes_of(&gather), bytemuck::bytes_of(&plain));
            assert!(GlobalFlags::from_bits_retain(gather.flags).contains(GlobalFlags::SIMPLE_DISC));
            assert!(!NonUniformFlags::from_bits_retain(gather.non_uniform_flags).contains(NonUniformFlags::COMA_ENABLED));
            assert!(key(&without.non_uniform).is_none());
        }
    }
}

//! Edges in front of something far brighter, such as a beam before a lamp, all of it behind the focal plane.
//!
//! The renderer has one layer for all that lies behind the focal plane, and gets by with small errors in how much one surface
//! there hides of the next. A lamp is hundreds of times brighter than the beam before it: the two percent of it that came through
//! by mistake were white, and drew steps and spikes along the edge. Here such an edge is put in front as a whole, what a
//! nearer surface hides of it goes on underneath, and nothing is left open where two such edges meet.

use std::collections::BTreeMap;

use opendefocus::{FRONT_ALONE, LightAround, SurfaceBehind};

use crate::{SOLID_ALIKE, SOLID_MARGIN, SPLIT_TIMES, smoothstep};

/// How many times brighter something is than what lies before it, from which that counts as an edge before a glare, and from
/// which it does so fully.
const GLARE_TIMES: [f32; 2] = [48.0, 144.0];
/// The same for the back of a single pixel, if a glare is close by. The rim of a lamp is far less bright than its middle, and
/// changes from one pixel to the next.
const LIGHT_TIMES: [f32; 2] = [4.0, 16.0];
/// Side in pixels of the squares of the image of which the light is looked at.
const LAMP_SQUARE: usize = 8;
/// Side in pixels of the tiles that know the lamps which reach them.
const LAMP_TILE: usize = 64;
/// Distance from a lamp, as a part of its blur, from which it counts less, and from which it does not count. It is past
/// what its light reaches, so nothing changes in the picture where it stops.
const LAMP_REACH: [f32; 2] = [1.0, 1.5];
/// Pixels that a lamp counts as nearer than the middle of its light in its square.
const LAMP_MARGIN: f32 = 12.0;
/// How much the blur of an edge may grow from one pixel to the next, starting at a less blurred surface before it. Side by
/// side, a sharp and a blurred front covered more than there was of them, and the edge had a notch there.
const BLUR_SLOPE: f32 = 0.5;
/// Farthest a less blurred surface changes the blur of such an edge, in pixels.
const BLUR_REACH: f32 = 12.0;

/// Blur in pixels of an edge from which it counts less as one before a glare, and from which it does not count. An edge this
/// soft shows no steps, and whole it cut scraps and a stripe into the discs of the lights behind it.
const SOFT_EDGE: [f32; 2] = [6.0, 12.0];

/// How surely `light` is a glare next to something as bright as `other`, from 0 to 1. `dark` is what black counts for.
fn glare(light: f32, other: f32, dark: f32) -> f32 {
    is_brighter(GLARE_TIMES, light, other, dark)
}

/// How surely the back of a split pixel is a part of a light next to its front, however dim a part, from 0 to 1.
pub fn is_light(back: f32, front: f32, dark: f32) -> f32 {
    is_brighter(LIGHT_TIMES, back, front, dark)
}

fn is_brighter(times: [f32; 2], light: f32, other: f32, dark: f32) -> f32 {
    smoothstep(times.map(f32::ln), (light.max(f32::MIN_POSITIVE) / (other.max(0.0) + dark)).ln())
}

/// How far an edge with this signed blur is sharp enough to show what a glare lets through, from 0 to 1.
pub fn is_sharp(blur: f32) -> f32 {
    1.0 - smoothstep(SOFT_EDGE, blur.abs())
}

/// The light of the front and of the back of a split pixel of the colour `mixed`, each by its brightest channel.
pub fn lights(mixed: [f32; 4], surface: &SurfaceBehind) -> [f32; 2] {
    let (covered, open) = (surface.front_coverage, 1.0 - surface.front_coverage);
    let (mut front, mut back) = (0.0_f32, 0.0_f32);
    for (value, mixed) in surface.color.iter().zip(mixed).take(3) {
        front = front.max((mixed - value * open) / covered);
        back = back.max(*value);
    }
    [front, back]
}

/// The light of a square of the image: its mean, and the place and the blur of its middle. The mean, for one bright pixel is no
/// lamp: blurred it is spread thin, and noise made such pixels come and go.
struct Lamp {
    x: f32,
    y: f32,
    light: f32,
    blur: f32,
}

/// All that is bright behind the focal plane.
pub struct Lamps {
    lamps: Vec<Lamp>,
    /// Indices in `lamps` of those that reach each tile, row by row.
    tiles: Vec<Vec<u32>>,
    columns: usize,
}

impl Lamps {
    /// Finds them in an image of `width` with the colours `color_at` and the signed blur `radius`. `dark` is what black counts
    /// for at a pixel, as a part of the light around it.
    pub fn new(color_at: impl Fn(usize) -> [f32; 4], radius: &[f32], width: usize, around: &LightAround, dark: f32) -> Self {
        let height = radius.len() / width;
        let (columns, rows) = (width.div_ceil(LAMP_TILE), height.div_ceil(LAMP_TILE));
        let (mut lamps, mut tiles) = (Vec::new(), vec![Vec::new(); columns * rows]);
        for top in (0..height).step_by(LAMP_SQUARE) {
            for left in (0..width).step_by(LAMP_SQUARE) {
                let mut lamp = Lamp { x: 0.0, y: 0.0, light: 0.0, blur: 0.0 };
                let (bottom, right) = ((top + LAMP_SQUARE).min(height), (left + LAMP_SQUARE).min(width));
                for (y, x) in (top..bottom).flat_map(|y| (left..right).map(move |x| (y, x))) {
                    let blur = -radius[y * width + x];
                    if blur > 0.0 {
                        let [r, g, b, _] = color_at(y * width + x);
                        let light = r.max(g).max(b).max(0.0);
                        lamp.light += light;
                        lamp.x += x as f32 * light;
                        lamp.y += y as f32 * light;
                        lamp.blur += blur * light;
                    }
                }
                if lamp.light > 0.0 {
                    lamp.x /= lamp.light;
                    lamp.y /= lamp.light;
                    lamp.blur /= lamp.light;
                    lamp.light /= ((bottom - top) * (right - left)) as f32;
                }
                // Less bright than this it is no glare even next to black.
                if lamp.light <= GLARE_TIMES[0] * dark * around.at(left, top) {
                    continue;
                }
                let reach = lamp.blur * LAMP_REACH[1] + LAMP_MARGIN;
                let tile = |place: f32, count: usize| ((place.max(0.0) as usize) / LAMP_TILE).min(count - 1);
                for row in tile(lamp.y - reach, rows)..=tile(lamp.y + reach, rows) {
                    for column in tile(lamp.x - reach, columns)..=tile(lamp.x + reach, columns) {
                        tiles[row * columns + column].push(lamps.len() as u32);
                    }
                }
                lamps.push(lamp);
            }
        }
        Self { lamps, tiles, columns }
    }

    /// How surely the pixel in column `x` and row `y` lies in the glare of something behind a surface as bright as `other`
    /// with the blur `blur`, from 0 to 1.
    pub fn behind(&self, (x, y): (usize, usize), other: f32, blur: f32, dark: f32) -> f32 {
        let mut most = 0.0_f32;
        for &lamp in &self.tiles[y / LAMP_TILE * self.columns + x / LAMP_TILE] {
            let lamp = &self.lamps[lamp as usize];
            let apart = smoothstep(SPLIT_TIMES, lamp.blur / blur);
            if apart > most {
                let distance = ((lamp.x - x as f32).hypot(lamp.y - y as f32) - LAMP_MARGIN).max(0.0);
                let near = 1.0 - smoothstep(LAMP_REACH, distance / lamp.blur);
                most = most.max(near * apart * glare(lamp.light, other, dark));
            }
        }
        most
    }

    /// The light of all the lamps close enough to the place `(x, y)`, each counted by `weight`.
    fn around(&self, (x, y): (usize, usize), weight: impl Fn(&Lamp) -> f32) -> f32 {
        let tile = &self.tiles[y / LAMP_TILE * self.columns + x / LAMP_TILE];
        let light = tile.iter().map(|&lamp| &self.lamps[lamp as usize]).map(|lamp| lamp.light * weight(lamp)).sum::<f32>();
        light * (LAMP_SQUARE * LAMP_SQUARE) as f32
    }
}

/// The most light that may go on below the edges before a glare, as a part of what shows of that glare close by. A front has the
/// blur for it only for a step or two of a focus pull. Below the long edge of a dial it was more light than all that showed of the
/// lamp behind it, and the lamp flashed up.
const EXTRA_LIGHT: f32 = 0.2;
/// Side in pixels of the squares of the image in which that light is summed.
const EXTRA_SQUARE: usize = 8;

/// Lets no more of a glare go on below `edges` than [`EXTRA_LIGHT`] of what `lamps` show of it as far as its blur reaches.
pub fn limit_light(edges: &mut [HiddenEdge], lamps: &Lamps, width: usize) {
    // The light that the edges of each square add, and the middle of it.
    let mut squares: BTreeMap<(usize, usize), [f32; 3]> = BTreeMap::new();
    for edge in edges.iter() {
        let (x, y) = (edge.edge.pixel % width, edge.edge.pixel / width);
        let light = edge.edge.share * edge.goes_on * edge.color[0].max(edge.color[1]).max(edge.color[2]).max(0.0);
        let square = squares.entry((y / EXTRA_SQUARE, x / EXTRA_SQUARE)).or_default();
        for (sum, value) in square.iter_mut().zip([x as f32 * light, y as f32 * light, light]) {
            *sum += value;
        }
    }
    let squares: Vec<[f32; 3]> =
        squares.into_values().filter(|sum| sum[2] > 0.0).map(|[x, y, light]| [x / light, y / light, light]).collect();
    for edge in edges.iter_mut() {
        let place = (edge.edge.pixel % width, edge.edge.pixel / width);
        let blur = edge.coc.abs().max(1.0);
        let near = |x: f32, y: f32| 1.0 - smoothstep(LAMP_REACH, (x - place.0 as f32).hypot(y - place.1 as f32) / blur);
        let added: f32 = squares.iter().map(|&[x, y, light]| light * near(x, y)).sum();
        let shown = lamps.around(place, |lamp| near(lamp.x, lamp.y));
        edge.edge.share *= (EXTRA_LIGHT * shown / added.max(f32::MIN_POSITIVE)).min(1.0);
    }
}

/// A split pixel at an edge before a glare.
#[derive(Clone, Copy)]
pub struct GlareEdge {
    pub pixel: usize,
    /// Blur of its front.
    pub front: f32,
    /// How far it counts, from 0 to 1.
    pub share: f32,
}

/// A split pixel whose front hides a surface that itself lies before a glare.
pub struct HiddenEdge {
    pub edge: GlareEdge,
    /// Colour and signed blur of what the front hides.
    pub color: [f32; 4],
    pub coc: f32,
    /// How far it goes on below the front, and how much farther the front stays whole, in pixels.
    pub goes_on: f32,
    pub whole: f32,
}

/// Calls `body` with every pixel within `reach` of `pixel` and a pixel more, and its distance.
fn around_pixel(pixel: usize, reach: f32, (width, height): (usize, usize), mut body: impl FnMut(usize, f32)) {
    let (x, y, steps) = (pixel % width, pixel / width, (reach + 1.0) as usize);
    for v in y.saturating_sub(steps)..=(y + steps).min(height - 1) {
        for u in x.saturating_sub(steps)..=(x + steps).min(width - 1) {
            body(v * width + u, (u.abs_diff(x) as f32).hypot(v.abs_diff(y) as f32));
        }
    }
}

/// How surely a pixel with the blur `own` belongs to the surface with the blur `blur`, as in `solid_fronts`.
fn alike(own: f32, blur: f32) -> f32 {
    (2.0 - (own - blur).abs() / (SOLID_ALIKE[0] * blur + SOLID_ALIKE[1])).clamp(0.0, 1.0)
}

/// How much sharper than a front something beside it is, as a part of its blur, to count as fully and not as a sharper front.
const SHARPER: [f32; 2] = [0.5, 0.8];
/// Distance from a sharper front, as a part of the blur of a glare, up to which the glare does not go on below its own front,
/// and from which it does so fully. Two fronts of different blur do not fill the lens where they meet, and it left holes.
const APART: [f32; 2] = [0.75, 1.0];
/// Farthest a sharper front counts, in pixels.
const APART_REACH: f32 = 24.0;

/// How far the edge at `pixel` of a front with the blur `front` is from anything sharper than it, from 0 to 1, before a glare
/// with the blur `back`.
pub fn apart_from_sharper(pixel: usize, front: f32, back: f32, radius: &[f32], width: usize) -> f32 {
    let reach = back.abs().min(APART_REACH);
    let mut least = reach;
    around_pixel(pixel, reach, (width, radius.len() / width), |at, distance| {
        if distance < least {
            least = least.min(distance + reach * smoothstep(SHARPER, radius[at].abs() / front));
        }
    });
    smoothstep(APART, least / reach.max(f32::MIN_POSITIVE))
}

/// Lets what the fronts of `edges` hide go on below them as far as its blur reaches. The lens looked half empty there and let the
/// glare in, which hung down as a spike where the two edges meet. `solid` has the pixels that the fronts fill, see `solid_fronts`.
///
/// The glare itself goes on below an edge before it in the same way: what it lit there was darkened by the front, and by the same
/// surface once more in the far layer.
pub fn go_on_below(
    edges: &[HiddenEdge],
    solid: &mut Vec<SurfaceBehind>,
    radius: &mut [f32],
    width: usize,
    color_at: impl Fn(usize) -> [f32; 4],
) {
    struct Below {
        /// How far the front covers the pixel, and how far the hidden surface goes on in it.
        covered: f32,
        goes_on: f32,
        distance: f32,
        color: [f32; 4],
        coc: f32,
    }
    if edges.is_empty() {
        return;
    }
    let mut slots: BTreeMap<usize, usize> = solid.iter().enumerate().map(|(slot, surface)| (surface.pixel as usize, slot)).collect();
    let mut below: BTreeMap<usize, Below> = BTreeMap::new();
    let size = (width, radius.len() / width);
    for HiddenEdge { edge, color, coc, goes_on, whole } in edges {
        let hidden = goes_on + SOLID_MARGIN;
        // The front is whole for as far again as it blurs, or its own soft end would show what is below.
        let reach = hidden + whole + SOLID_MARGIN;
        around_pixel(edge.pixel, reach, size, |at, distance| {
            if radius[at] >= 0.0 && !slots.contains_key(&at) {
                return;
            }
            let share = edge.share * alike(radius[at].abs(), edge.front);
            // The front is whole first, and only then something goes on below: half of each let the glare through.
            let (whole_share, below_share) = ((2.0 * share).min(1.0), (2.0 * share - 1.0).max(0.0));
            let covered = whole_share * (reach + 1.0 - distance).clamp(0.0, 1.0);
            if covered <= 0.0 {
                return;
            }
            let entry = below.entry(at).or_insert(Below { covered: 0.0, goes_on: 0.0, distance: f32::MAX, color: *color, coc: *coc });
            entry.covered = entry.covered.max(covered);
            entry.goes_on = entry.goes_on.max(below_share * (hidden + 1.0 - distance).clamp(0.0, 1.0));
            if distance < entry.distance {
                (entry.distance, entry.color, entry.coc) = (distance, *color, *coc);
            }
        });
    }
    for (at, below) in below {
        let slot = *slots.entry(at).or_insert_with(|| {
            let coc = radius[at];
            radius[at] = -coc;
            solid.push(SurfaceBehind { color: color_at(at), coc, front_coverage: 0.0, pixel: at as u32, front_is_far: FRONT_ALONE });
            solid.len() - 1
        });
        let surface = &mut solid[slot];
        surface.front_coverage = surface.front_coverage.max(below.covered);
        for (value, hidden) in surface.color.iter_mut().zip(below.color) {
            *value += (hidden - *value) * below.goes_on;
        }
        surface.coc += (below.coc - surface.coc) * below.goes_on;
    }
}

/// Puts the back of the split pixels `behind` in front as well where it belongs to the front of one of `edges`. Each layer
/// covered a part of such a pixel on its own there, and the glare came through both.
pub fn close(edges: &[GlareEdge], behind: &mut [SurfaceBehind], radius: &mut [f32], width: usize) {
    if edges.is_empty() {
        return;
    }
    let slots: BTreeMap<usize, usize> = behind.iter().enumerate().map(|(slot, surface)| (surface.pixel as usize, slot)).collect();
    let mut closed: BTreeMap<usize, f32> = BTreeMap::new();
    for edge in edges {
        let reach = edge.front + SOLID_MARGIN;
        around_pixel(edge.pixel, reach, (width, radius.len() / width), |at, distance| {
            let near = edge.share * (reach + 1.0 - distance).clamp(0.0, 1.0);
            let Some(&slot) = slots.get(&at).filter(|_| near > 0.0) else { return };
            let part = near * alike(behind[slot].coc.abs(), edge.front);
            if part > 0.0 && behind[slot].front_is_far != 0 {
                let most = closed.entry(slot).or_insert(0.0);
                *most = most.max(part);
            }
        });
    }
    for (slot, part) in closed {
        let surface = &mut behind[slot];
        let (at, open) = (surface.pixel as usize, (1.0 - surface.front_coverage) * part);
        radius[at] += (surface.coc.abs() - radius[at]) * open;
        surface.front_coverage += open;
    }
}

/// Lets the blur of `edges`, and of the pixels in front beside them, grow evenly from that of a less blurred surface close by.
pub fn even_out(edges: &[GlareEdge], behind: &[SurfaceBehind], radius: &mut [f32], width: usize) {
    if edges.is_empty() {
        return;
    }
    let size = (width, radius.len() / width);
    let mut parts: BTreeMap<usize, f32> = BTreeMap::new();
    for edge in edges {
        let reach = edge.front + SOLID_MARGIN;
        around_pixel(edge.pixel, reach, size, |at, distance| {
            let part = edge.share * (reach + 1.0 - distance).clamp(0.0, 1.0);
            if radius[at] > 0.0 && part > 0.0 {
                let most = parts.entry(at).or_insert(0.0);
                *most = most.max(part);
            }
        });
    }
    let covered: BTreeMap<usize, f32> = behind.iter().map(|surface| (surface.pixel as usize, surface.front_coverage)).collect();
    let evened: Vec<(usize, f32)> = parts
        .into_iter()
        .map(|(at, part)| {
            let own = radius[at];
            let slope = BLUR_SLOPE.max(own / BLUR_REACH);
            let mut least = own;
            around_pixel(at, own / slope, size, |other, distance| {
                let blur = radius[other].abs();
                if blur + slope * distance < least {
                    let covered = if radius[other] > 0.0 { covered.get(&other).copied().unwrap_or(1.0) } else { 1.0 };
                    least = least.min(blur + (own - blur) * (1.0 - covered) + slope * distance);
                }
            });
            (at, own + (least - own) * part)
        })
        .collect();
    for (at, blur) in evened {
        radius[at] = blur;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Width and height of the test image.
    const SIZE: usize = 64;

    #[test]
    fn a_glare_starts_without_a_jump() {
        let mut last = glare(1.0, 1.0, 0.01);
        assert_eq!(last, 0.0);
        for step in 1..=1000 {
            let now = glare(1.0 + step as f32 * 0.2, 1.0, 0.01);
            assert!(now >= last && now - last < 0.01, "{last} {now}");
            last = now;
        }
        assert_eq!(last, 1.0);
        assert_eq!(glare(0.0, 0.0, 0.01), 0.0);
    }

    #[test]
    fn a_lamp_is_a_glare_only_as_far_as_its_blur_and_only_behind_something_sharper() {
        let is_lit = |pixel: usize| (16..24).contains(&(pixel % SIZE)) && (32..40).contains(&(pixel / SIZE));
        let color = |pixel: usize| if is_lit(pixel) { [40.0, 40.0, 40.0, 1.0] } else { [0.1, 0.1, 0.1, 1.0] };
        let pixels: Vec<f32> = (0..SIZE * SIZE).flat_map(color).collect();
        let around = LightAround::new(&pixels, (SIZE, SIZE, 4));
        let radius = vec![-10.0; SIZE * SIZE];
        let lamps = Lamps::new(color, &radius, SIZE, &around, 0.1);
        assert_eq!(lamps.behind((24, 32), 0.1, 2.0, 0.01), 1.0);
        assert_eq!(lamps.behind((24, 32), 0.1, 8.0, 0.01), 0.0);
        assert_eq!(lamps.behind((24, 32), 10.0, 2.0, 0.01), 0.0);
        let mut last = 1.0;
        for x in 20..SIZE {
            let now = lamps.behind((x, 32), 0.1, 2.0, 0.01);
            assert!(now <= last && last - now < 0.35, "{x} {last} {now}");
            last = now;
        }
        assert_eq!(last, 0.0);
        // One bright pixel in the dark is none.
        let sparkle = |pixel: usize| if pixel == 32 * SIZE + 20 { [40.0, 40.0, 40.0, 1.0] } else { [0.1, 0.1, 0.1, 1.0] };
        assert_eq!(Lamps::new(sparkle, &radius, SIZE, &around, 0.1).behind((24, 32), 0.1, 2.0, 0.01), 0.0);
        // In front of the focal plane nothing is a lamp.
        let lamps = Lamps::new(color, &vec![10.0; SIZE * SIZE], SIZE, &around, 0.1);
        assert_eq!(lamps.behind((24, 32), 0.1, 2.0, 0.01), 0.0);
    }

    #[test]
    fn what_a_front_hides_goes_on_only_where_the_front_is_whole() {
        // A front with a blur of 2 from column 32 on, over a surface with a blur of 5.
        let mut radius: Vec<f32> = (0..SIZE * SIZE).map(|pixel| if pixel % SIZE < 32 { -5.0 } else { -2.0 }).collect();
        let edges: Vec<HiddenEdge> = (0..SIZE)
            .map(|y| {
                radius[y * SIZE + 32] = 2.0;
                HiddenEdge { edge: GlareEdge { pixel: y * SIZE + 32, front: 2.0, share: 1.0 }, color: [0.3; 4], coc: -5.0, goes_on: 5.0, whole: 2.0 }
            })
            .collect();
        let mut solid = Vec::new();
        go_on_below(&edges, &mut solid, &mut radius, SIZE, |_| [0.1; 4]);
        let row: Vec<&SurfaceBehind> = solid.iter().filter(|surface| surface.pixel as usize / SIZE == 30).collect();
        assert!(row.iter().all(|surface| surface.pixel as usize % SIZE > 32));
        let mut most_hidden = 0.0_f32;
        for surface in row {
            let hidden = (surface.coc + 2.0) / -3.0;
            assert!(hidden <= 0.0 || surface.front_coverage == 1.0, "{surface:?}");
            most_hidden = most_hidden.max(hidden);
            assert_eq!(radius[surface.pixel as usize], 2.0);
        }
        assert_eq!(most_hidden, 1.0);
    }

    #[test]
    fn a_glare_does_not_go_on_below_a_front_beside_a_sharper_one() {
        // A front with a blur of 5, and a sharper one in the first rows.
        let radius: Vec<f32> = (0..SIZE * SIZE).map(|pixel| if pixel / SIZE < 10 { -1.0 } else { -5.0 }).collect();
        let apart = |y: usize| apart_from_sharper(y * SIZE + 32, 5.0, -16.0, &radius, SIZE);
        assert_eq!((apart(12), apart(30)), (0.0, 1.0));
        assert!((10..40).all(|y| (0.0..0.4).contains(&(apart(y + 1) - apart(y)))));
        // The sharper of the two has none beside it.
        assert_eq!(apart_from_sharper(9 * SIZE + 32, 1.0, -16.0, &radius, SIZE), 1.0);
    }

    #[test]
    fn below_a_front_nothing_goes_on_before_it_is_whole() {
        for step in 0..=10 {
            let mut radius = vec![-2.0; SIZE * SIZE];
            let edge = GlareEdge { pixel: 32 * SIZE + 32, front: 2.0, share: step as f32 * 0.1 };
            let mut solid = Vec::new();
            let edges = [HiddenEdge { edge, color: [40.0; 4], coc: -16.0, goes_on: 2.0, whole: 3.0 }];
            go_on_below(&edges, &mut solid, &mut radius, SIZE, |_| [0.1; 4]);
            assert!(solid.iter().all(|surface| surface.color[0] <= 0.1 || surface.front_coverage == 1.0));
            assert_eq!(solid.iter().any(|surface| surface.color[0] > 0.1), step > 5);
        }
    }

    #[test]
    fn a_long_edge_lets_only_a_part_of_a_glare_go_on_below_it() {
        // A lamp to the left of column 32, whose blur of 10 reaches the edge there.
        let light = |from: usize| move |pixel: usize| if (from..32).contains(&(pixel % SIZE)) { [40.0, 40.0, 40.0, 1.0] } else { [0.1, 0.1, 0.1, 1.0] };
        let added = |from: usize, goes_on: f32| {
            let pixels: Vec<f32> = (0..SIZE * SIZE).flat_map(light(from)).collect();
            let around = LightAround::new(&pixels, (SIZE, SIZE, 4));
            let lamps = Lamps::new(light(from), &vec![-10.0; SIZE * SIZE], SIZE, &around, 0.1);
            let edge = |y: usize| GlareEdge { pixel: y * SIZE + 32, front: 2.0, share: 1.0 };
            let mut edges: Vec<HiddenEdge> =
                (0..SIZE).map(|y| HiddenEdge { edge: edge(y), color: [40.0; 4], coc: -10.0, goes_on, whole: 3.0 }).collect();
            limit_light(&mut edges, &lamps, SIZE);
            edges[SIZE / 2].edge.share * goes_on
        };
        // Beside a wide lamp a little light goes on as it is, and as the front gets more blurred it stops growing.
        assert_eq!(added(8, 0.5), 0.5);
        let mut last = 0.0;
        for step in 1..=40 {
            let now = added(8, step as f32 * 0.25);
            assert!(now >= last - 1e-3 && now - last < 0.26, "{step} {last} {now}");
            last = now;
        }
        assert!((1.0..5.0).contains(&last), "{last}");
        // Beside a narrow one it is less, and none without a lamp.
        assert!(added(24, 4.0) < added(8, 4.0));
        assert_eq!(added(32, 4.0), 0.0);
    }

    #[test]
    fn a_blurred_edge_takes_its_blur_slowly_from_a_sharper_front() {
        let mut radius: Vec<f32> = (0..SIZE * SIZE).map(|pixel| if pixel / SIZE < 32 { -2.0 } else { 6.0 }).collect();
        let edges: Vec<GlareEdge> =
            (32..SIZE).map(|y| GlareEdge { pixel: y * SIZE + 32, front: 6.0, share: 1.0 }).collect();
        even_out(&edges, &[], &mut radius, SIZE);
        let column: Vec<f32> = (32..SIZE).map(|y| radius[y * SIZE + 32]).collect();
        assert!(column[0] < 3.0 && column[20] == 6.0, "{column:?}");
        assert!(column.windows(2).all(|pair| pair[1] >= pair[0] && pair[1] - pair[0] <= BLUR_SLOPE + 1e-4), "{column:?}");
    }
}

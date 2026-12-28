//! C interface used by the Nuke node in `cpp/node.cpp`.
//!
//! The defocus size of every pixel is worked out here and handed to the engine as pixels, so the node can offer
//! lens models and front and back multipliers that the engine itself does not have.
use std::cell::Cell;
use std::ffi::{c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Duration;

mod dot_grid;
mod glare;
#[cfg(test)]
mod curvature_tests;
#[cfg(test)]
mod fringe_tests;
#[cfg(test)]
mod grid_tests;
#[cfg(test)]
mod highlight_tests;
#[cfg(test)]
mod node_tests;
#[cfg(test)]
mod option_tests;

use glare::{GlareEdge, HiddenEdge, Lamps};
use ndarray::{Array2, Array3, ArrayViewMut3};
use opendefocus::{AROUND_DARK, FRONT_ALONE, FRONT_FADED, LightAround, OpenDefocusRenderer, SurfaceBehind};
use opendefocus::datamodel::{
    IVector4, Settings, UVector2, Vector2,
    defocus::DefocusMode,
    render::{FilterMode, Quality, RenderSpecs, ResultMode},
};

/// Node settings. Mirrors `OpenBokehParams` in `cpp/openbokeh.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[allow(missing_docs, reason = "documented in cpp/openbokeh.h")]
pub struct OpenBokehParams {
    pub mode: i32,
    pub depth_math: i32,
    pub lens_model: i32,
    pub quality: i32,
    pub kernel: i32,
    pub output: i32,
    pub use_gpu: i32,
    pub threads: i32,
    pub unit_mm: f32,
    pub focal_length: f32,
    pub f_stop: f32,
    pub haperture: f32,
    pub focus: f32,
    pub focus_range: f32,
    pub size: f32,
    pub max_size: f32,
    pub front_mult: f32,
    pub back_mult: f32,
    pub pixel_scale: f32,
    pub pixel_aspect: f32,
    pub format_w: f32,
    pub format_h: f32,
    pub center_x: f32,
    pub center_y: f32,
    pub blades: i32,
    pub blade_angle: f32,
    pub blade_curvature: f32,
    pub ring: f32,
    pub aspect: f32,
    pub catseye: f32,
    pub axial: f32,
    pub axial_type: i32,
    pub spherical: f32,
    pub astigmatism: f32,
    pub lateral: f32,
    pub bloom: f32,
    pub bloom_size: f32,
    pub bloom_threshold: f32,
    pub diffusion: f32,
    pub lateral_smooth: f32,
    pub lateral_swirl: f32,
    pub lateral_protect: f32,
    pub lateral_own: i32,
    pub lateral_red: f32,
    pub lateral_green: f32,
    pub lateral_blue: f32,
    pub lateral_x: f32,
    pub lateral_y: f32,
    pub color_alphas: i32,
    pub barndoors: f32,
    pub barndoors_top: f32,
    pub barndoors_bottom: f32,
    pub barndoors_left: f32,
    pub barndoors_right: f32,
    pub light_loss: f32,
    pub alpha_channel: i32,
    pub field_curvature: f32,
    pub coma: f32,
    pub coma_wing: f32,
    pub coma_color: f32,
}

/// The back of the pixels that hold two surfaces with a different blur, the first in front of the focal plane. Mirrors
/// `OpenBokehBehind` in `cpp/openbokeh.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[allow(missing_docs, reason = "documented in cpp/openbokeh.h")]
pub struct OpenBokehBehind {
    pub pixel: *const u32,
    pub depth: *const f32,
    pub front_coverage: *const f32,
    pub color: *const f32,
    pub count: usize,
}

impl OpenBokehBehind {
    /// Reads the surfaces, whose colours have `channels` channels, and gives them the blur of `lens`.
    ///
    /// # Safety
    /// The pointers must hold `count` values, and `color` as many times `channels`.
    unsafe fn read(&self, channels: usize, lens: &Lens) -> Vec<SurfaceBehind> {
        if self.count == 0 {
            return Vec::new();
        }
        // SAFETY: forwarded from the caller.
        let (pixels, depths, coverages, colors) = unsafe {
            (
                std::slice::from_raw_parts(self.pixel, self.count),
                std::slice::from_raw_parts(self.depth, self.count),
                std::slice::from_raw_parts(self.front_coverage, self.count),
                std::slice::from_raw_parts(self.color, self.count * channels),
            )
        };
        let surface = |index: usize| {
            // An image without alpha counts as opaque, as in the engine.
            let mut color = [0.0, 0.0, 0.0, if channels == 4 { 0.0 } else { 1.0 }];
            color[..channels].copy_from_slice(&colors[index * channels..(index + 1) * channels]);
            SurfaceBehind {
                color,
                coc: lens.radius_in(pixels[index] as usize, depths[index]),
                front_coverage: coverages[index],
                pixel: pixels[index],
                front_is_far: 0,
            }
        };
        (0..self.count).map(surface).collect()
    }
}

/// One picture to render. Mirrors `OpenBokehPicture` in `cpp/openbokeh.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[allow(missing_docs, reason = "documented in cpp/openbokeh.h")]
pub struct OpenBokehPicture {
    pub image: *mut f32,
    pub depth: *const f32,
    pub behind: *const OpenBokehBehind,
}

/// A picture with its defocus sizes worked out, ready for the engine.
struct Prepared<'a> {
    pixels: ArrayViewMut3<'a, f32>,
    radius: Option<Array2<f32>>,
    behind: Option<Vec<SurfaceBehind>>,
}

/// Pixels added to the left, top, right and bottom of a picture.
type Border = [usize; 4];

/// Most times its size that a blur is taken to reach over the edge. What lies further out hardly weighs anything, while
/// the padding of a strongly bent lens would double the picture.
const BORDER_STRETCH: f32 = 3.0;

/// How far a picture has to go on past each edge of `full` for the blur at `region`: as far as what lies on that edge
/// reaches back in. Edges that `region` is far from get nothing, because no blur from there arrives.
fn border(radius: &Array2<f32>, full: [i32; 4], region: [i32; 4], padding: usize, max_radius: f32) -> Border {
    let (height, width) = radius.dim();
    if height == 0 || width == 0 || max_radius <= 0.0 {
        return [0; 4];
    }
    // Lens effects can stretch a blur beyond its size, and the padding counts that in, for the worst pixel of any frame.
    let stretch = (padding as f32 / max_radius).min(BORDER_STRETCH);
    let gaps = [region[0] - full[0], region[1] - full[1], full[2] - region[2], full[3] - region[3]];
    let edges = [radius.column(0), radius.row(0), radius.column(width - 1), radius.row(height - 1)];
    std::array::from_fn(|side| {
        let blur = edges[side].iter().fold(0.0_f32, |most, r| most.max(r.abs()));
        let reach = ((blur * stretch).ceil() as usize).min(padding);
        reach.saturating_sub(gaps[side].max(0) as usize)
    })
}

/// `source` with its edge pixels repeated over `border`, by a copy per row on `threads` threads.
fn extend(source: &[f32], (width, channels): (usize, usize), border: Border, threads: usize) -> Vec<f32> {
    let [left, top, right, bottom] = border;
    let (row, wide) = (width * channels, (left + width + right) * channels);
    let height = source.len() / row;
    let rows = top + height + bottom;
    let mut out = vec![0.0; rows * wide];
    let block = rows.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|scope| {
        for (index, part) in out.chunks_mut(block * wide).enumerate() {
            scope.spawn(move || {
                for (y, to) in part.chunks_exact_mut(wide).enumerate() {
                    let from = (index * block + y).saturating_sub(top).min(height - 1) * row;
                    let from = &source[from..from + row];
                    let (before, rest) = to.split_at_mut(left * channels);
                    let (middle, after) = rest.split_at_mut(row);
                    before.chunks_exact_mut(channels).for_each(|pixel| pixel.copy_from_slice(&from[..channels]));
                    middle.copy_from_slice(from);
                    after.chunks_exact_mut(channels).for_each(|pixel| pixel.copy_from_slice(&from[row - channels..]));
                }
            });
        }
    });
    out
}

/// Pixels along the edge, to each side, and into the picture that a repeated edge pixel is compared with: as many as its
/// blur, within these limits.
const LIGHT_REACH: [f32; 2] = [4.0, 32.0];
/// Every how many pixels that area is read.
const LIGHT_STEP: usize = 2;
/// Most pixels to each side that are searched for light like that of a pixel. It is as many as its blur, so that a coarse
/// mesh shows more than one wire.
const LIGHT_SIDE_REACH: f32 = 96.0;
/// Most times what the limit takes on one side of a pixel that comes back, from the side where it takes less. A mesh has
/// wires on both sides. Beside a single light, or where a bright stripe ends a surface, there is nothing on one of them.
const LIGHT_SIDES: f32 = 100.0;

/// Light that goes on past an edge pixel: of the whole pixel, and of what lies behind its front as if nothing was in front.
#[derive(Clone, Copy, Default)]
struct EdgeLight {
    pixel: [f32; 3],
    behind: [f32; 3],
}

/// One of the surfaces in a pixel: its light, the part of the pixel that shows it, and its signed blur.
#[derive(Clone, Copy, Default)]
struct Layer {
    light: [f32; 3],
    share: f32,
    blur: f32,
}

/// Adds up the light of layers that are blurred alike.
#[derive(Default)]
struct LightSum {
    light: [f32; 3],
    share: f32,
}

impl LightSum {
    fn add(&mut self, light: [f32; 3], share: f32, weight: f32) {
        if weight > 0.0 && light.iter().all(|v| v.is_finite()) {
            self.light.iter_mut().zip(light).for_each(|(sum, v)| *sum += v * weight);
            self.share += share * weight;
        }
    }

    /// The light where such a layer fills the pixel.
    fn mean(&self) -> Option<[f32; 3]> {
        (self.share > 1e-6).then(|| self.light.map(|v| v / self.share))
    }
}

/// `light` made no brighter than `most`, in the same colour.
fn capped(light: [f32; 3], most: f32) -> [f32; 3] {
    let bright = light.into_iter().fold(0.0, f32::max);
    if bright > most { light.map(|v| v * most / bright) } else { light }
}

/// Light of the repeated edge pixels, for the pixels of the left, top, right and bottom edge. None may be much brighter
/// than its surroundings with a similar blur: a small light on the edge would otherwise go on as a bright bar. What that
/// takes away is spread along the edge where it takes some on both sides, up to the average of the surroundings. Without
/// it, a mesh of bright wires and dark gaps lost its wires and kept its gaps, and got darker towards the edge.
///
/// The surfaces of a split pixel are worked out one by one. The edges are done in parts on `threads` threads.
fn edge_light(
    pixels: &[f32],
    radii: &[f32],
    behind: &[SurfaceBehind],
    (width, height, channels): (usize, usize, usize),
    border: Border,
    threads: usize,
) -> [Vec<EdgeLight>; 4] {
    // One more than the place in `behind` of each split pixel, 0 for the others.
    let mut split = vec![0_u32; if behind.is_empty() { 0 } else { width * height }];
    for (surface, place) in behind.iter().zip(1..) {
        split[surface.pixel as usize] = place;
    }
    let hidden = |index: usize| split.get(index).and_then(|place| behind.get((*place as usize).checked_sub(1)?));
    // The front of a pixel, and what lies behind it with a share of 0 when it is not split.
    let layers = |index: usize| -> [Layer; 2] {
        let mut light = [0.0; 3];
        light.iter_mut().zip(&pixels[index * channels..(index + 1) * channels]).for_each(|(to, from)| *to = *from);
        let Some(surface) = hidden(index) else {
            return [Layer { light, share: 1.0, blur: radii[index] }, Layer::default()];
        };
        let open = 1.0 - surface.front_coverage;
        let back = [0, 1, 2].map(|c| surface.color[c] * open);
        let front = [0, 1, 2].map(|c| (light[c] - back[c]).max(0.0));
        let blur = if surface.front_is_far != 0 { -radii[index] } else { radii[index] };
        [Layer { light: front, share: surface.front_coverage, blur }, Layer { light: back, share: open, blur: surface.coc }]
    };
    // The light, where it fills the pixel, of a surface in the edge pixel at `x`, `y`.
    let even = |light: [f32; 3], blur: f32, (x, y): (usize, usize), along_x: bool| {
        if !light.iter().all(|v| v.is_finite()) {
            return light;
        }
        let reach = blur.abs().clamp(LIGHT_REACH[0], LIGHT_REACH[1]);
        let near = 0.25 * blur.abs() + 2.0;
        // Both limits are soft, so that nothing jumps while the focus moves.
        let weight = |other: f32, away: usize, reach: f32| {
            (2.0 - 2.0 * (other - blur).abs() / near).clamp(0.0, 1.0) * (reach + 1.0 - away as f32).clamp(0.0, 1.0)
        };
        let whole = reach.ceil() as usize;
        let (columns, rows) = (x.saturating_sub(whole)..=(x + whole).min(width - 1), y.saturating_sub(whole)..=(y + whole).min(height - 1));
        let mut around = LightSum::default();
        for v in rows.clone().filter(|v| v.abs_diff(y) % LIGHT_STEP == 0) {
            for u in columns.clone().filter(|u| u.abs_diff(x) % LIGHT_STEP == 0) {
                for layer in layers(v * width + u) {
                    around.add(layer.light, layer.share, weight(layer.blur, u.abs_diff(x).max(v.abs_diff(y)), reach));
                }
            }
        }
        let Some(around) = around.mean() else { return light };
        let most = around.into_iter().fold(0.0, f32::max);
        // What the limit takes from the edge before and after the pixel, where the picture ends from the other side instead.
        // Then all of the edge that is there, as it is and without its peaks: counted twice, a side brought its brighter
        // parts into a dark corner.
        let mut sides = [LightSum::default(), LightSum::default()];
        let (mut line, mut low) = (LightSum::default(), LightSum::default());
        let (own, length) = if along_x { (x, width) } else { (y, height) };
        let far = blur.abs().clamp(LIGHT_REACH[0], LIGHT_SIDE_REACH);
        for away in 0..=far.ceil() as usize {
            let (before, after) = (own.checked_sub(away), Some(own + away).filter(|along| *along < length));
            for (side, (there, instead)) in sides.iter_mut().zip([(before, after), (after, before)]) {
                let Some(along) = there.or(instead) else { continue };
                let index = if along_x { y * width + along } else { along * width + x };
                for layer in layers(index).into_iter().filter(|layer| layer.share > 1e-6) {
                    let half = if away == 0 { 0.5 } else { 1.0 };
                    let limited = capped(layer.light, most * layer.share);
                    side.add([0, 1, 2].map(|c| layer.light[c] - limited[c]), layer.share, weight(layer.blur, away, far) * half);
                    if there.is_some() {
                        let weight = weight(layer.blur, away, reach) * half;
                        line.add(layer.light, layer.share, weight);
                        low.add(limited, layer.share, weight);
                    }
                }
            }
        }
        let mut out = capped(light, most);
        if let ([Some(before), Some(after)], Some(line), Some(low)) = (sides.map(|side| side.mean()), line.mean(), low.mean()) {
            for (channel, value) in out.iter_mut().enumerate() {
                let taken = LIGHT_SIDES * before[channel].min(after[channel]);
                *value += (line[channel].min(around[channel]) - low[channel]).min(taken).max(0.0);
            }
        }
        out
    };
    let edge = |x: usize, y: usize, along_x: bool| {
        let index = y * width + x;
        let [front, back] = layers(index);
        let mut pixel = [0.0; 3];
        if front.share > 1e-6 {
            pixel = even(front.light.map(|v| v / front.share), front.blur, (x, y), along_x).map(|v| v * front.share);
        }
        // Also where the front hides all of it: the blur of the front may let it show.
        let behind = hidden(index).map_or([0.0; 3], |s| even([s.color[0], s.color[1], s.color[2]], s.coc, (x, y), along_x));
        pixel.iter_mut().zip(behind).for_each(|(v, b)| *v += b * back.share);
        EdgeLight { pixel, behind }
    };
    let at = |side: usize, along: usize| match side {
        0 => edge(0, along, false),
        1 => edge(along, 0, true),
        2 => edge(width - 1, along, false),
        _ => edge(along, height - 1, true),
    };
    let lengths = [height, width, height, width];
    let mut light: [Vec<EdgeLight>; 4] =
        std::array::from_fn(|side| vec![EdgeLight::default(); if border[side] > 0 { lengths[side] } else { 0 }]);
    let part = light.iter().map(Vec::len).sum::<usize>().div_ceil(threads.max(1)).max(1);
    let at = &at;
    std::thread::scope(|scope| {
        for (side, line) in light.iter_mut().enumerate() {
            for (index, values) in line.chunks_mut(part).enumerate() {
                scope.spawn(move || {
                    for (offset, value) in values.iter_mut().enumerate() {
                        *value = at(side, index * part + offset);
                    }
                });
            }
        }
    });
    light
}

/// The light of `edge_light` for the pixel at `x`, `y` of `extend`'s picture, none for the pixels of the picture itself.
fn light_at(light: &[Vec<EdgeLight>; 4], (width, height): (usize, usize), border: Border, (x, y): (usize, usize)) -> Option<EdgeLight> {
    let [left, top, ..] = border;
    if x < left || x >= left + width {
        Some(light[if x < left { 0 } else { 2 }][y.saturating_sub(top).min(height - 1)])
    } else if y < top || y >= top + height {
        Some(light[if y < top { 1 } else { 3 }][x - left])
    } else {
        None
    }
}

/// Gives the border of `extend`'s picture the light of `edge_light`.
fn light_border(colors: &mut [f32], (width, height, channels): (usize, usize, usize), border: Border, light: &[Vec<EdgeLight>; 4]) {
    let [left, top, right, _] = border;
    let wide = left + width + right;
    let row_length = wide * channels;
    opendefocus::fill_bands(colors, row_length, |start, band| {
        for (index, row) in band.chunks_exact_mut(row_length).enumerate() {
            let y = start / row_length + index;
            let inside = (top..top + height).contains(&y);
            let mut set = |x: usize| {
                if let Some(light) = light_at(light, (width, height), border, (x, y)) {
                    row[x * channels..(x + 1) * channels].iter_mut().zip(light.pixel).for_each(|(v, new)| *v = new);
                }
            };
            if inside {
                (0..left).chain(left + width..wide).for_each(&mut set);
            } else {
                (0..wide).for_each(&mut set);
            }
        }
    });
}

/// The surfaces of `extend`'s picture, for `behind` of a picture of `width` by `height`, both in the order of the pixels.
fn extend_behind(
    behind: &[SurfaceBehind],
    (width, height): (usize, usize),
    border: Border,
    light: &[Vec<EdgeLight>; 4],
) -> Vec<SurfaceBehind> {
    let [left, top, right, bottom] = border;
    let wide = left + width + right;
    let mut out = Vec::with_capacity(behind.len());
    for y in 0..top + height + bottom {
        let row = y.saturating_sub(top).min(height - 1) * width;
        let start = behind.partition_point(|surface| (surface.pixel as usize) < row);
        let end = behind.partition_point(|surface| (surface.pixel as usize) < row + width);
        for surface in &behind[start..end] {
            let x = surface.pixel as usize - row;
            let first = if x == 0 { 0 } else { left + x };
            let last = if x + 1 == width { wide } else { left + x + 1 };
            out.extend((first..last).map(|at| {
                let mut color = surface.color;
                if let Some(light) = light_at(light, (width, height), border, (at, y)) {
                    color[..3].copy_from_slice(&light.behind);
                }
                SurfaceBehind { color, pixel: (y * wide + at) as u32, ..*surface }
            }));
        }
    }
    out
}

/// Most pixels for which several pictures are rendered at the same time. Larger ones follow one another, because each
/// render holds its own copy of the frame on the GPU.
const SIDE_BY_SIDE_PIXELS: usize = 4 << 20;
/// Fewest depths worth a thread of their own.
const LEAST_DEPTHS: usize = 1 << 16;

const MODE_LENS: i32 = 0;
const MODE_UNIFORM: i32 = 2;
const LENS_BLENDER: i32 = 1;
const DONE: i32 = 0;
const ABORTED: i32 = 1;
const FAILED: i32 = 2;

/// A renderer and the name of its GPU, or no name when it runs on the CPU.
struct Device {
    renderer: OpenDefocusRenderer,
    gpu: Option<String>,
}

/// The CPU renderer and the GPU renderer of the process, made on first use. Without a GPU both run on the CPU.
static DEVICES: [OnceLock<Result<Device, String>>; 2] = [OnceLock::new(), OnceLock::new()];
/// The engine's abort flag is shared by the process, so only one render runs at a time.
static RENDER_LOCK: Mutex<()> = Mutex::new(());

fn device(use_gpu: bool) -> Result<&'static Device, String> {
    DEVICES[usize::from(use_gpu)]
        .get_or_init(|| {
            let mut settings = Settings::default();
            settings.render.use_gpu_if_available = use_gpu;
            let renderer = pollster::block_on(OpenDefocusRenderer::new(&mut settings)).map_err(|e| e.to_string())?;
            let gpu = (!renderer.runs_on_cpu()).then(|| settings.render.device_name.unwrap_or_default());
            Ok(Device { renderer, gpu })
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn renderer(p: &OpenBokehParams) -> Result<&'static OpenDefocusRenderer, String> {
    opendefocus::set_thread_limit(p.threads.max(0) as usize);
    device(p.use_gpu != 0).map(|device| &device.renderer)
}

/// The threads to use for a limit of `limit`, where 0 is one per core.
fn thread_count(limit: usize) -> usize {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    if limit == 0 { cores } else { limit.min(cores) }
}

/// Inverse distance of a depth sample. Empty depth (0, infinite or not a number) counts as infinitely far.
fn inverse_distance(depth: f32, math: i32) -> f32 {
    let depth = depth.abs();
    let inverse = if math == 1 { depth } else { 1.0 / depth };
    if depth == 0.0 || !inverse.is_finite() { 0.0 } else { inverse }
}

/// Turns depth into a signed defocus radius in pixels, positive in front of the focus plane.
struct Lens {
    math: i32,
    near: f32,
    far: f32,
    /// Radius of an infinitely far point when focused on `near` and on `far`.
    near_scale: f32,
    far_scale: f32,
    max: f32,
    /// How the focus bends over the picture, or nothing when it is flat.
    bend: Option<Bend>,
}

/// How field curvature bends the focus: closer or farther with the square of the distance from the lens centre, up to the
/// corners of the format. `bend_at` in `cpp/node.cpp` works out the same.
#[derive(Clone, Copy)]
struct Bend {
    amount: f32,
    /// Pixels in a row of the picture.
    width: usize,
    /// Place of the middle of the first pixel, from the lens centre.
    first: [f32; 2],
    pixel_aspect: f32,
    /// Square of the distance to the corners.
    corner: f32,
}

impl Bend {
    /// For a picture that covers `full`, or nothing when the focus is flat.
    fn new(p: &OpenBokehParams, full: [i32; 4]) -> Option<Self> {
        let corner = 0.25 * ((p.format_w * p.pixel_aspect).powi(2) + p.format_h.powi(2));
        (p.field_curvature != 0.0 && p.mode != MODE_UNIFORM && corner > 0.0).then(|| Self {
            amount: p.field_curvature,
            width: (full[2] - full[0]).max(1) as usize,
            first: [full[0] as f32 + 0.5 - p.center_x, full[1] as f32 + 0.5 - p.center_y],
            pixel_aspect: p.pixel_aspect,
            corner,
        })
    }

    /// How many times closer than in the lens centre the focus is in a pixel, counted along the rows.
    fn at(&self, pixel: usize) -> f32 {
        self.at_place((pixel % self.width) as f32, (pixel / self.width) as f32)
    }

    /// The same for a place in pixels from the first one.
    fn at_place(&self, column: f32, row: f32) -> f32 {
        let x = (self.first[0] + column) * self.pixel_aspect;
        let y = self.first[1] + row;
        let bent = self.amount * ((x * x + y * y) / self.corner).min(1.0);
        if bent < 0.0 { 1.0 / (1.0 - bent) } else { 1.0 + bent }
    }
}

impl Lens {
    fn new(p: &OpenBokehParams) -> Result<Self, String> {
        if p.mode == MODE_UNIFORM {
            // Everything is infinitely far behind the focus. The engine blurs that exactly, and what lies in front only nearly.
            let size = max_radius(p);
            return Ok(Self { math: 0, near: 0.0, far: 0.0, near_scale: 0.0, far_scale: size, max: size, bend: None });
        }
        let half = (p.focus_range * 0.5).max(0.0);
        // A wide range can reach the lens itself. Stop just beyond the focal length, where focus is still possible.
        let closest = if p.mode == MODE_LENS { p.focal_length / p.unit_mm.max(1e-6) * 1.01 } else { 0.0 };
        let near = (p.focus - half).max(closest).max(p.focus * 1e-3).min(p.focus);
        let far = p.focus + half;
        if !(p.focus > 0.0 && p.focus.is_finite()) {
            return Err("focus plane must be larger than 0".into());
        }
        let scale = |focus: f32| -> Result<f32, String> {
            if p.mode != MODE_LENS {
                return Ok(p.size * p.pixel_scale);
            }
            if !(p.focal_length > 0.0 && p.f_stop > 0.0 && p.haperture > 0.0) {
                return Err("focal length, f-stop and aperture width must be larger than 0".into());
            }
            let focus = focus * p.unit_mm;
            if focus <= p.focal_length {
                return Err("focus plane is closer than the focal length: check the world scale".into());
            }
            let extension = if p.lens_model == LENS_BLENDER { focus } else { focus - p.focal_length };
            let radius_mm = p.focal_length * p.focal_length / (2.0 * p.f_stop * extension);
            Ok(radius_mm / p.haperture * p.format_w)
        };
        Ok(Self {
            math: p.depth_math,
            near,
            far,
            near_scale: scale(near)? * p.front_mult.max(0.0) * p.pixel_aspect,
            far_scale: scale(far)? * p.back_mult.max(0.0) * p.pixel_aspect,
            max: max_radius(p),
            bend: None,
        })
    }

    /// The lens over a picture that covers `full`, where the focus can be bent.
    fn over(p: &OpenBokehParams, full: [i32; 4]) -> Result<Self, String> {
        Ok(Self { bend: Bend::new(p, full), ..Self::new(p)? })
    }

    /// The radius of every depth of a picture, worked out on up to `threads` threads, or one per core for 0.
    fn radii(&self, depths: &[f32], threads: usize) -> Vec<f32> {
        let threads = thread_count(threads);
        let band = depths.len().div_ceil(threads).max(LEAST_DEPTHS);
        let mut radii = vec![0.0; depths.len()];
        std::thread::scope(|scope| {
            for (part, (radii, depths)) in radii.chunks_mut(band).zip(depths.chunks(band)).enumerate() {
                scope.spawn(move || match &self.bend {
                    None => {
                        for (radius, &depth) in radii.iter_mut().zip(depths) {
                            *radius = self.radius(depth);
                        }
                    }
                    Some(bend) => {
                        for (pixel, (radius, &depth)) in (part * band..).zip(radii.iter_mut().zip(depths)) {
                            *radius = self.bent_radius(depth, bend.at(pixel));
                        }
                    }
                });
            }
        });
        radii
    }

    /// The radius in the lens centre.
    fn radius(&self, depth: f32) -> f32 {
        self.bent_radius(depth, 1.0)
    }

    /// The radius in a pixel of the picture.
    fn radius_in(&self, pixel: usize, depth: f32) -> f32 {
        self.bend.as_ref().map_or_else(|| self.radius(depth), |bend| self.bent_radius(depth, bend.at(pixel)))
    }

    /// The radius where the focus is `bend` times closer. The aperture stays the same, so a closer focus also blurs what is
    /// infinitely far by as much more.
    #[inline(always)]
    fn bent_radius(&self, depth: f32, bend: f32) -> f32 {
        let inverse = inverse_distance(depth, self.math) / bend;
        let (near, far) = (self.near * inverse, self.far * inverse);
        let radius = if near > 1.0 {
            (near - 1.0) * self.near_scale
        } else if far < 1.0 {
            (far - 1.0) * self.far_scale
        } else {
            0.0
        };
        (radius * bend).clamp(-self.max, self.max)
    }
}

fn max_radius(p: &OpenBokehParams) -> f32 {
    largest(p) * p.pixel_scale * p.pixel_aspect
}

/// Radius of the largest blur, before the proxy scale and the pixel aspect, held as the engine holds it.
fn largest(p: &OpenBokehParams) -> f32 {
    let radius = if p.mode == MODE_UNIFORM { p.size } else { p.max_size }.max(0.0);
    radius.min(opendefocus::limits::blur_radius(&lens_effects(p)))
}

fn settings(p: &OpenBokehParams) -> Settings {
    let mut s = Settings::default();
    s.defocus.set_defocus_mode(DefocusMode::Depth);
    s.defocus.use_direct_math = true;
    s.defocus.proxy_scale = Some(p.pixel_scale);
    s.defocus.circle_of_confusion.pixel_aspect = p.pixel_aspect;
    s.defocus.circle_of_confusion.size = p.size;
    s.defocus.circle_of_confusion.max_size = largest(p);

    let quality = if p.quality == 1 { Quality::Accurate } else { Quality::Unified };
    s.render.quality = quality as i32;
    s.render.farm_quality = quality as i32;
    let overlay = p.output == 1 && p.mode != MODE_UNIFORM;
    s.render.set_result_mode(if overlay { ResultMode::FocalPlaneSetup } else { ResultMode::Result });
    s.render.resolution = UVector2 { x: p.format_w.max(1.0) as u32, y: p.format_h.max(1.0) as u32 };
    s.render.center = Vector2 { x: p.center_x, y: p.center_y };
    s.render.filter.set_mode(match p.kernel {
        1 => FilterMode::BokehCreator,
        2 => FilterMode::Image,
        // The plain disc is round, so a squeezed one is drawn as a picture.
        _ if p.aspect != 1.0 => FilterMode::BokehCreator,
        _ => FilterMode::Simple,
    });
    s.bokeh.filter_type = i32::from(p.kernel == 1);
    s.bokeh.blades = p.blades.clamp(3, 32) as u32;
    s.bokeh.angle = p.blade_angle;
    s.bokeh.curvature = p.blade_curvature;
    s.bokeh.inner_color = 1.0 - p.ring.clamp(0.0, 1.0);
    s.bokeh.aspect_ratio = p.aspect.max(0.0);
    if p.kernel != 1 {
        // An even disc with a clean edge, as the plain one.
        (s.bokeh.inner_color, s.bokeh.outer_blur, s.bokeh.inner_blur) = (1.0, 0.0, 0.0);
    }

    s.non_uniform = lens_effects(p);
    let post = &mut s.post;
    post.lateral_chromatic_aberration.enable = p.lateral != 0.0;
    post.lateral_chromatic_aberration.amount = p.lateral;
    post.lateral_chromatic_aberration.smooth = p.lateral_smooth;
    post.lateral_chromatic_aberration.swirl = p.lateral_swirl;
    post.lateral_chromatic_aberration.protect = p.lateral_protect;
    if p.lateral_own != 0 {
        let places = [p.lateral_red, p.lateral_green, p.lateral_blue];
        post.lateral_chromatic_aberration.places = places;
        post.lateral_chromatic_aberration.centre = Some([p.lateral_x, p.lateral_y]);
    }
    post.bloom.enable = p.bloom > 0.0;
    post.bloom.amount = p.bloom;
    post.bloom.size = p.bloom_size;
    post.bloom.threshold = p.bloom_threshold;
    post.diffusion.enable = p.diffusion > 0.0;
    post.diffusion.amount = p.diffusion;
    s
}

/// The effects of the lens on the shape of the bokeh.
fn lens_effects(p: &OpenBokehParams) -> opendefocus::datamodel::non_uniform::Settings {
    let mut lens = opendefocus::datamodel::non_uniform::Settings::default();
    lens.catseye.enable = p.catseye != 0.0;
    lens.catseye.amount = p.catseye;
    let doors = [p.barndoors_top, p.barndoors_bottom, p.barndoors_left, p.barndoors_right].map(|side| side.max(0.0) * 100.0);
    lens.barndoors.enable = p.barndoors != 0.0 && doors != [0.0; 4];
    lens.barndoors.amount = p.barndoors;
    // A door in front of the lens takes the outer side of the discs behind the focus, as cat's eye does.
    lens.barndoors.inverse = true;
    [lens.barndoors.top, lens.barndoors.bottom, lens.barndoors.left, lens.barndoors.right] = doors;
    lens.light_loss = std::array::from_fn(|channel| if channel as i32 == p.alpha_channel { 0.0 } else { p.light_loss.clamp(0.0, 1.0) });
    lens.axial_aberration.enable = p.axial != 0.0;
    lens.axial_aberration.amount = p.axial;
    lens.axial_aberration.color_type = p.axial_type;
    lens.spherical_aberration.enable = p.spherical != 0.0;
    lens.spherical_aberration.amount = p.spherical;
    lens.astigmatism.enable = p.astigmatism != 0.0;
    lens.astigmatism.amount = p.astigmatism;
    lens.coma.enable = p.coma != 0.0;
    lens.coma.amount = p.coma;
    lens.coma.wing = p.coma_wing;
    lens.coma.color = p.coma_color;
    lens
}

/// Copies `message` into the caller's buffer as a C string.
unsafe fn write_text(message: &str, out: *mut c_char, len: i32) {
    if out.is_null() || len <= 0 {
        return;
    }
    let count = message.len().min(len as usize - 1);
    // SAFETY: the caller gives a buffer of `len` bytes and `count` is below `len`.
    unsafe {
        std::ptr::copy_nonoverlapping(message.as_ptr().cast(), out, count);
        *out.add(count) = 0;
    }
}

/// Runs `body`, turning errors and panics into a message, so nothing unwinds into Nuke.
fn guarded<T>(body: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(body)).unwrap_or_else(|panic| {
        let text = panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(ToString::to_string));
        Err(format!("internal error: {}", text.unwrap_or_default()))
    })
}

/// See `cpp/openbokeh.h`.
///
/// # Safety
/// `name` must hold `name_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn openbokeh_gpu_name(name: *mut c_char, name_len: i32) -> bool {
    let gpu = guarded(|| Ok(device(true)?.gpu.clone())).ok().flatten();
    // SAFETY: forwarded from the caller.
    unsafe { write_text(gpu.as_deref().unwrap_or_default(), name, name_len) };
    gpu.is_some()
}

/// See `cpp/openbokeh.h`.
#[unsafe(no_mangle)]
pub extern "C" fn openbokeh_distance(depth: f32, depth_math: i32) -> f32 {
    let inverse = inverse_distance(depth, depth_math);
    if inverse == 0.0 { 0.0 } else { 1.0 / inverse }
}

/// See `cpp/openbokeh.h`.
///
/// # Safety
/// `params` must be valid, and `depth` and `radii` must hold `count` values each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn openbokeh_radii(params: *const OpenBokehParams, depth: *const f32, count: usize, radii: *mut f32) -> bool {
    // SAFETY: the caller passes valid pointers.
    let (p, depth, radii) = unsafe { (*params, std::slice::from_raw_parts(depth, count), std::slice::from_raw_parts_mut(radii, count)) };
    guarded(|| {
        radii.copy_from_slice(&Lens::new(&p)?.radii(depth, p.threads.max(0) as usize));
        Ok(())
    })
    .is_ok()
}

/// See `cpp/openbokeh.h`.
///
/// # Safety
/// `params` must be valid and `image` must hold `size` * `size` * 4 values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn openbokeh_filter_shape(params: *const OpenBokehParams, image: *mut f32, size: i32) -> bool {
    let size = size.max(0) as usize;
    // SAFETY: the caller passes valid pointers.
    let (p, image) = unsafe { (*params, std::slice::from_raw_parts_mut(image, size * size * 4)) };
    guarded(|| {
        let mut image = ArrayViewMut3::from_shape((size, size, 4), image).map_err(|e| e.to_string())?;
        let mut bokeh = settings(&p).bokeh;
        bokeh.noise.intensity = 0.0; // The plugin is built without grain in the aperture.
        bokeh_creator::Renderer::render_to_array_f32(bokeh, &mut image);
        Ok(())
    })
    .is_ok()
}

/// See `cpp/openbokeh.h`.
///
/// # Safety
/// `params` must be valid and `error` must hold `error_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn openbokeh_padding(params: *const OpenBokehParams, error: *mut c_char, error_len: i32) -> i32 {
    // SAFETY: the caller passes a valid pointer.
    let p = unsafe { *params };
    match guarded(|| {
        Lens::new(&p)?;
        Ok(renderer(&p)?.padding(&settings(&p)) as i32)
    }) {
        Ok(padding) => padding,
        Err(message) => {
            // SAFETY: forwarded from the caller.
            unsafe { write_text(&message, error, error_len) };
            -1
        }
    }
}

/// See `cpp/openbokeh.h`.
///
/// # Safety
/// All pointers must be valid for the sizes given by the regions and channel counts.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments, reason = "plain C interface")]
pub unsafe extern "C" fn openbokeh_render(
    params: *const OpenBokehParams,
    image: *mut f32,
    channels: i32,
    depth: *const f32,
    full: *const i32,
    region: *const i32,
    filter: *const f32,
    filter_w: i32,
    filter_h: i32,
    filter_channels: i32,
    aborted: Option<extern "C" fn(*mut c_void) -> bool>,
    user: *mut c_void,
    error: *mut c_char,
    error_len: i32,
) -> i32 {
    // SAFETY: forwarded from the caller.
    unsafe {
        openbokeh_render_deep(
            params,
            image,
            channels,
            depth,
            std::ptr::null(),
            full,
            region,
            filter,
            filter_w,
            filter_h,
            filter_channels,
            aborted,
            user,
            error,
            error_len,
        )
    }
}

/// See `cpp/openbokeh.h`.
///
/// # Safety
/// As for [`openbokeh_render`], and `behind` must be null or valid for its count and the channel count.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments, reason = "plain C interface")]
pub unsafe extern "C" fn openbokeh_render_deep(
    params: *const OpenBokehParams,
    image: *mut f32,
    channels: i32,
    depth: *const f32,
    behind: *const OpenBokehBehind,
    full: *const i32,
    region: *const i32,
    filter: *const f32,
    filter_w: i32,
    filter_h: i32,
    filter_channels: i32,
    aborted: Option<extern "C" fn(*mut c_void) -> bool>,
    user: *mut c_void,
    error: *mut c_char,
    error_len: i32,
) -> i32 {
    let picture = OpenBokehPicture { image, depth, behind };
    // SAFETY: forwarded from the caller.
    unsafe {
        openbokeh_render_pictures(
            params,
            &picture,
            1,
            channels,
            full,
            region,
            filter,
            filter_w,
            filter_h,
            filter_channels,
            aborted,
            user,
            error,
            error_len,
        )
    }
}

/// Blur radius in pixels of a front behind the focal plane up to which its pixel is split like one in front of it, and
/// from which it is not. It fades soon: a disc of one pixel already softens the edge by itself, and split fully there as well,
/// the left edge of a chair leg in focus came out harder than it is.
const SPLIT_FAR_FRONT: [f32; 2] = [0.5, 3.0];
/// The same for a narrow front, such as a wire. The background shows on both sides of it and needs the whole split: with less,
/// the holes of a fence got a grey halo along every wire.
const SPLIT_FAR_NARROW: [f32; 2] = [2.0, 3.0];
/// Part of the light of such a pixel that comes from its back, from which it is split, and from which it is split fully. The
/// pixels beside it that the front fills lie behind the focal plane and do not blur into a split one: split for a sliver of
/// wall, single pixels along a chair leg missed the light of the leg next to them and turned into black dots.
const SPLIT_FAR_SHOWN: [f32; 2] = [0.05, 0.2];
/// Blur radius in pixels of the front up to which such a sliver is split all the same, and from which it is not. Within its
/// pixel the disc brings no light to the pixels beside it, so none is missed: bright blinds left white dots in dark slots.
const SPLIT_FAR_SHARP: [f32; 2] = [0.25, 0.5];
/// How much darker than the front the back is, as a part of the front's light, from which a sliver is split all the same, and
/// split fully. Left whole, a bright edge stays bright where the dark behind it belongs.
const SPLIT_FAR_DARKER: [f32; 2] = [0.5, 0.8];
/// How firmly what a partly split pixel leaves in the far layer keeps the blur of the part that most of its light comes from. At 1
/// it is the mean by light: a bright rim took on a little of the large blur of dark gears behind it, which smeared its edge.
const SPLIT_FAR_KEEP: i32 = 2;
/// Reach in pixels of the samples of a pixel: how far beside the edge of a surface its pixels are partly covered.
const EDGE_REACH: isize = 2;
/// Part of a pixel within that reach that shows what lies behind the front, from which a partly covered pixel counts as the edge
/// of the front, and from which it does so fully. Where the front covers all pixels alike it is a veil, such as a dark glass.
const EDGE_OPEN: [f32; 2] = [0.5, 0.75];
/// Distance in pixels from a surface in front of the focal plane, from which such an edge starts to count, and from which it does
/// so fully. What the front hides is made up from the pixels beside it, and with a mixed blur there an edge ran on under the front.
const EDGE_CLEAR: [f32; 2] = [1.5, 4.5];
/// Blur of that surface from which it hides something, and from which it does so fully.
const EDGE_HIDER: [f32; 2] = [0.5, 2.0];
/// How many times the blur of one part the other needs on the same side of the focal plane for the pixel to be split, and
/// to be split fully. `HIDES_TIMES` in `node.cpp` is the first.
const SPLIT_TIMES: [f32; 2] = [1.5, 2.4];
/// The same for a front and a back that both lie in front of the focal plane. `HIDES_NEAR_TIMES` in `node.cpp` is the first.
/// Split sooner, the edge of one blurred desk before another got a bumpy crease.
const SPLIT_NEAR_TIMES: [f32; 2] = [2.3, 2.5];
/// The same where the front is narrow, such as a wire. `NARROW_TIMES` in `node.cpp` is the first.
const SPLIT_NARROW_TIMES: [f32; 2] = [2.0, 2.2];
/// Blur radius in pixels of the back up to which a narrow front counts as such, and from which it does not. Along the edge of
/// a wide front single pixels stick out that look narrow; with a large blur, that showed as a light seam.
const SPLIT_NARROW_BLUR: [f32; 2] = [8.0, 10.0];
/// Farthest the sides of a narrow front are from a pixel in it. As in `node.cpp`.
const NARROW_REACH: isize = 12;
/// The same behind the focal plane, where a chair leg not much wider than that has to count as wide.
const NARROW_FAR_REACH: isize = 8;

/// Whether the front of the pixel `at`, which has the blur `front`, ends within a few pixels on both sides in some
/// direction. `back` is the blur of what lies behind it, `radius` that of every pixel in rows of `width`.
fn is_narrow(radius: &[f32], width: usize, at: usize, front: f32, back: f32) -> bool {
    let (x, y, width) = ((at % width) as isize, (at / width) as isize, width as isize);
    let height = radius.len() as isize / width;
    let least = 0.5 * (front + back);
    let ends = |dx: isize, dy: isize| {
        (1..=if front < 0.0 { NARROW_FAR_REACH } else { NARROW_REACH })
            .map(|step| (x + dx * step, y + dy * step))
            .take_while(|(u, v)| (0..width).contains(u) && (0..height).contains(v))
            .any(|(u, v)| radius[(v * width + u) as usize] < least)
    };
    [(1, 0), (0, 1), (1, 1), (1, -1)].into_iter().any(|(dx, dy)| ends(dx, dy) && ends(-dx, -dy))
}

/// How surely the split pixel `at`, whose front has the blur `front` behind the focal plane, lies at the edge of that front, from 0
/// to 1: a pixel beside it then shows what lies behind, and nothing in front of the focal plane is close by. `radius` has the signed blur of every pixel in rows of `width`, `slots`
/// the index in `behind` plus one of those that are split, or 0.
fn at_edge(radius: &[f32], width: usize, slots: &[u32], behind: &[SurfaceBehind], at: usize, front: f32) -> f32 {
    let (x, y, width) = ((at % width) as isize, (at / width) as isize, width as isize);
    let height = radius.len() as isize / width;
    let mut open = 0.0_f32;
    for v in (y - EDGE_REACH).max(0)..=(y + EDGE_REACH).min(height - 1) {
        for u in (x - EDGE_REACH).max(0)..=(x + EDGE_REACH).min(width - 1) {
            let other = (v * width + u) as usize;
            let (coc, shown) = match slots[other] {
                0 => (radius[other], 1.0),
                slot => {
                    let surface = &behind[slot as usize - 1];
                    (surface.coc, 1.0 - surface.front_coverage)
                }
            };
            open = open.max(shown * smoothstep(SPLIT_TIMES, -coc / front.abs()));
        }
    }
    if open <= EDGE_OPEN[0] {
        return 0.0;
    }
    let (mut hidden, reach) = (0.0_f32, EDGE_CLEAR[1] as isize);
    for v in (y - reach).max(0)..=(y + reach).min(height - 1) {
        for u in (x - reach).max(0)..=(x + reach).min(width - 1) {
            let other = (v * width + u) as usize;
            if radius[other] > EDGE_HIDER[0] {
                let covered = if slots[other] == 0 { 1.0 } else { behind[slots[other] as usize - 1].front_coverage };
                let near = 1.0 - smoothstep(EDGE_CLEAR, ((u - x) as f32).hypot((v - y) as f32));
                hidden = hidden.max(covered * near * smoothstep(EDGE_HIDER, radius[other]));
            }
        }
    }
    smoothstep(EDGE_OPEN, open) * (1.0 - hidden)
}

/// Smooth step from 0 at the first value of `range` to 1 at the second.
fn smoothstep([from, to]: [f32; 2], value: f32) -> f32 {
    let t = ((value - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Part of the light of a split pixel of the colour `mixed` that comes from its back. `dark` is what black counts for.
fn light_behind(mixed: [f32; 4], surface: &SurfaceBehind, dark: f32) -> f32 {
    let (covered, open) = (surface.front_coverage, 1.0 - surface.front_coverage);
    let (mut front, mut back) = (0.0_f32, 0.0_f32);
    for (value, mixed) in surface.color.iter().zip(mixed).take(3) {
        front = front.max(mixed - value * open);
        back = back.max(value * open);
    }
    let of_back = dark * open + back;
    of_back / (dark * covered + front + of_back)
}

/// How much darker the back of a split pixel of the colour `mixed` is than its front, as a part of the front's light. `dark` is
/// what black counts for.
fn darker_behind(mixed: [f32; 4], surface: &SurfaceBehind, dark: f32) -> f32 {
    let (covered, open) = (surface.front_coverage, 1.0 - surface.front_coverage);
    let (mut front, mut back) = (0.0_f32, 0.0_f32);
    for (value, mixed) in surface.color.iter().zip(mixed).take(3) {
        front = front.max((mixed - value * open) / covered);
        back = back.max(*value);
    }
    1.0 - (back + dark) / (front + dark)
}

/// Fits a split pixel of the colour `mixed`, whose front has the signed blur `front`, to an engine that expects every
/// front in front of the focal plane. Returns whether the pixel stays split.
///
/// A front just behind the focal plane keeps the size of its blur; a disc this small looks the same on either side. The
/// more blurred it is, the more of it goes to the back, until all of the pixel is there, with `front` changed at an
/// edge to the blur of the part that most of its light comes from. Leaving it in front as a whole made the pixel jump there from behind the focal plane.
///
/// `light_behind` is the part of its light that comes from the back, see [`light_behind`], and `dark` the light that black
/// counts for where the blur of two surfaces is mixed. `at_edge` is how surely the pixel lies at the edge of the front, see
/// [`at_edge`], and `glare` how surely it lies before something far brighter, see [`glare`]. `is_narrow` tells whether a front
/// with this signed blur, before a back with that one, is narrow.
fn split_front_before(
    mixed: [f32; 4],
    front: &mut f32,
    surface: &mut SurfaceBehind,
    light_behind: f32,
    dark: f32,
    at_edge: f32,
    glare: f32,
    is_narrow: impl Fn(f32, f32) -> bool,
) -> bool {
    let covered = surface.front_coverage;
    if covered <= 0.0 {
        return false;
    }
    let (blur, back) = (front.abs(), surface.coc.abs());
    if *front < 0.0 {
        // Even in the ratio of the blurs, so most of it happens early and yet none of it at once.
        let near = 1.0 - smoothstep(SPLIT_FAR_FRONT.map(f32::ln), blur.ln());
        let shown = smoothstep(SPLIT_FAR_SHOWN, light_behind)
            .max(1.0 - smoothstep(SPLIT_FAR_SHARP, blur))
            .max(smoothstep(SPLIT_FAR_DARKER, darker_behind(mixed, surface, dark)));
        let mut share = near * shown;
        let narrow = 1.0 - smoothstep(SPLIT_FAR_NARROW, blur);
        if narrow != share && blur < SPLIT_FAR_FRONT[1] && is_narrow(*front, surface.coc) {
            share = narrow;
        }
        // However blurred the front is: what is left of it in the far layer lets a part of a glare through, which is white.
        share = share.max(glare);
        let apart = smoothstep(SPLIT_TIMES, back / blur);
        share *= apart;
        // How far the back decides about the blur of what is not split. An even veil keeps its own blur: with some of that of a
        // bright wall behind it, a dark glass dissolved.
        let told = share.max(apart * at_edge);
        // Part of the back layer that the front takes over. It grows evenly with the fade however much the front covers:
        // sharing out the light by area alone, a pixel that the front nearly fills passed all of it on at once.
        let taken = (1.0 - share) * covered;
        if taken > 0.0 && taken < 1.0 {
            // What is left there gets the blur of the part that most of its light comes from. By area alone, the edge of a
            // bright panel took on some of the blur of the wall behind it and got a fringe.
            let mut brightest = [0.0_f32; 2];
            for (channel, (value, mixed)) in surface.color.iter_mut().zip(mixed).enumerate() {
                let in_front = (mixed - *value * (1.0 - covered)).max(0.0) / covered;
                if channel < 3 {
                    brightest = [brightest[0].max(in_front), brightest[1].max(*value)];
                }
                *value += (in_front - *value) * taken;
            }
            let of_front = (dark + brightest[0]) * taken;
            let of_back = (dark + brightest[1]) * (1.0 - taken) * told;
            // A bright back does not take over sooner than its blur is told apart from the front's: its highlights jumped.
            let (of_front, of_back) = (of_front.powi(SPLIT_FAR_KEEP), of_back.powi(SPLIT_FAR_KEEP));
            let back_share = (of_back / (of_front + of_back).max(f32::MIN_POSITIVE)).min(told);
            surface.coc = -(blur + (back - blur) * back_share);
        }
        if share <= 0.0 {
            // All of the pixel is in the far layer, with its colour as it was. With the blur of the front whatever its light
            // comes from, each bright rail that goes behind a beam ended in a bead as large as the blur of the beam.
            *front = surface.coc;
            return false;
        }
        surface.front_coverage = (covered - taken) / (1.0 - taken).max(f32::MIN_POSITIVE);
        surface.front_is_far = if taken > 0.0 { FRONT_FADED } else { 1 };
        *front = blur;
    } else if surface.coc > 0.0 {
        let mut share = smoothstep(SPLIT_NEAR_TIMES, blur / back);
        let narrow = smoothstep(SPLIT_NARROW_TIMES, blur / back) * (1.0 - smoothstep(SPLIT_NARROW_BLUR, back));
        if narrow > share && is_narrow(blur, back) {
            share = narrow;
        }
        if share <= 0.0 {
            return false;
        }
        surface.front_coverage = 1.0 - (1.0 - covered) * share;
    }
    true
}

/// [`split_front_before`] where nothing far brighter is near.
#[cfg(test)]
fn split_front(
    mixed: [f32; 4],
    front: &mut f32,
    surface: &mut SurfaceBehind,
    light_behind: f32,
    dark: f32,
    at_edge: f32,
    is_narrow: impl Fn(f32, f32) -> bool,
) -> bool {
    split_front_before(mixed, front, surface, light_behind, dark, at_edge, 0.0, is_narrow)
}

/// How far a glare goes on below the front of an edge before it, as a part of the blur of that front, and how much farther the
/// front stays whole.
const LIGHT_GOES_ON: f32 = 1.0;
const FRONT_WHOLE: f32 = 1.5;
/// Blur in pixels of a front from which what it hides of a surface before a glare goes on below it, and from which it does so
/// fully. In focus nothing of it shows.
const HIDDEN_BLUR: [f32; 2] = [0.1, 0.3];
/// Blur in pixels of such a front from which the glare goes on below it, and from which it does so fully. A sharper one hardly
/// darkens the glare a second time, and it would show.
const LIGHT_BLUR: [f32; 2] = [1.0, 1.5];
/// The same from which it goes on less, and from which it does not. A soft edge is calm without it.
const LIGHT_SOFT: [f32; 2] = [3.0, 4.0];
/// How surely an edge has to be one before a glare for that, and from where it goes on fully. Even a small part of it moves the
/// pixels below to the front.
const LIGHT_SHARE: [f32; 2] = [0.25, 0.75];

/// How far beside the split `edges` behind the focal plane the pixels that their front fills go in front as well, past the
/// blur of that front, in pixels.
const SOLID_MARGIN: f32 = 1.0;
/// How far the blur of such a pixel may differ from that of the edge, as a part of it and in pixels.
const SOLID_ALIKE: [f32; 2] = [0.25, 0.25];
/// Blur radius of the edge in pixels from which they go in front, and from which they do so fully. A smaller disc stays within
/// its pixel, and nothing shines in; bright blinds left white dots in the dark slots beside them.
const SOLID_BLUR: [f32; 2] = [0.5, 1.0];

/// The pixels that the fronts of the split `edges` fill next to them, given to the near layer like the edges, with their own
/// colour behind them. `edges` holds the pixel, the blur of its front and the part of it that is split; `radius` has the
/// blur of every pixel in rows of `width`.
///
/// Behind the focal plane these pixels are in the far layer, where the wall behind the split edge of a chair leg shone into
/// the leg, more in one row than in the next, and what blurs out of the leg was missing from its edge.
fn solid_fronts(
    edges: &[(usize, f32, f32)],
    radius: &mut [f32],
    width: usize,
    color_at: impl Fn(usize) -> [f32; 4],
) -> Vec<SurfaceBehind> {
    let height = radius.len() / width;
    // How much of each pixel goes in front, and the pixels of which some does.
    let (mut parts, mut solid) = (vec![0.0_f32; if edges.is_empty() { 0 } else { radius.len() }], Vec::new());
    for &(pixel, blur, share) in edges {
        let share = share * ((blur - SOLID_BLUR[0]) / (SOLID_BLUR[1] - SOLID_BLUR[0])).clamp(0.0, 1.0);
        let (x, y) = (pixel % width, pixel / width);
        let reach = blur + SOLID_MARGIN;
        let steps = (reach + 1.0) as usize;
        for v in y.saturating_sub(steps)..=(y + steps).min(height - 1) {
            for u in x.saturating_sub(steps)..=(x + steps).min(width - 1) {
                let distance = ((u.abs_diff(x).pow(2) + v.abs_diff(y).pow(2)) as f32).sqrt();
                let own = -radius[v * width + u];
                let unlike = (own - blur).abs() / (SOLID_ALIKE[0] * blur + SOLID_ALIKE[1]);
                let part = share * (reach + 1.0 - distance).clamp(0.0, 1.0) * (2.0 - unlike).clamp(0.0, 1.0);
                if own > 0.0 && part > 0.0 {
                    let most = &mut parts[v * width + u];
                    if *most == 0.0 {
                        solid.push(v * width + u);
                    }
                    *most = part.max(*most);
                }
            }
        }
    }
    let solid = solid.into_iter().map(|pixel| {
        let coc = radius[pixel];
        radius[pixel] = -coc;
        SurfaceBehind { color: color_at(pixel), coc, front_coverage: parts[pixel], pixel: pixel as u32, front_is_far: FRONT_ALONE }
    });
    solid.collect()
}

/// Reads `picture`, whose image covers `width` by `height` pixels in the area `full`, and works out its defocus sizes.
///
/// # Safety
/// The pointers must be valid for that size and `channels`, and `behind` may be null.
unsafe fn prepare<'a>(
    p: &OpenBokehParams,
    picture: &OpenBokehPicture,
    (width, height, channels): (usize, usize, usize),
    full: [i32; 4],
    shown: Option<&[f32]>,
) -> Result<Prepared<'a>, String> {
    // SAFETY: `image` covers the frame with `channels` values per pixel.
    let pixels = unsafe { std::slice::from_raw_parts_mut(picture.image, width * height * channels) };
    let mut pixels = ArrayViewMut3::from_shape((height, width, channels), pixels).map_err(|e| e.to_string())?;
    let lens = Lens::over(p, full)?;
    if p.mode == MODE_UNIFORM {
        return Ok(Prepared { pixels, radius: Some(Array2::from_elem((height, width), lens.radius(0.0))), behind: None });
    }
    // SAFETY: `depth` covers the frame with one value per pixel in the depth modes.
    let depth = unsafe { std::slice::from_raw_parts(picture.depth, width * height) };
    let mut radius = lens.radii(depth, p.threads.max(0) as usize);
    // SAFETY: the caller passes null or valid surfaces.
    let mut behind = unsafe { picture.behind.as_ref().map(|b| b.read(channels, &lens)) };
    if behind.iter().flatten().any(|surface| surface.pixel as usize >= radius.len()) {
        return Err("a deep pixel lies outside the image".into());
    }
    if let Some(shown) = shown {
        let behind = behind.as_deref_mut().unwrap_or_default();
        go_on_below_fronts(pixels.as_slice().ok_or("the image has gaps")?, &radius, behind, (width, height, channels));
        opendefocus::fill_bands(pixels.as_slice_mut().ok_or("the image has gaps")?, width * channels, |start, band| {
            for (pixel, shown) in band.chunks_exact_mut(channels).zip(&shown[start / channels..]) {
                pixel.iter_mut().for_each(|value| *value *= shown);
            }
        });
        // The fronts have no light here and hide nothing any more, so the glass takes their place in the picture. With their own
        // blur, which is often much wider, the engine looked for them all over the picture.
        let colors = pixels.as_slice_mut().ok_or("the image has gaps")?;
        for surface in behind.iter() {
            let at = surface.pixel as usize;
            let color = surface.color.map(|value| value * shown[at]);
            let part = smoothstep(BELOW_LEAST, color.into_iter().fold(0.0, f32::max));
            colors[at * channels..(at + 1) * channels].iter_mut().zip(color).for_each(|(to, value)| *to = value * part);
            radius[at] = surface.coc;
        }
        let radius = Array2::from_shape_vec((height, width), radius).map_err(|e| e.to_string())?;
        return Ok(Prepared { pixels, radius: Some(radius), behind: None });
    }
    if let Some(behind) = &mut behind {
        let color_at = |pixel: usize| {
            let mut color = [0.0, 0.0, 0.0, 1.0];
            for (channel, value) in color.iter_mut().enumerate().take(channels) {
                *value = pixels[[pixel / width, pixel % width, channel]];
            }
            color
        };
        let around = LightAround::new(pixels.as_slice().ok_or("the image has gaps")?, (width, height, channels));
        // How surely each pixel lies at the edge of a front behind the focal plane. Worked out before any blur below is changed.
        let mut slots = vec![0_u32; radius.len()];
        for (index, surface) in behind.iter().enumerate() {
            slots[surface.pixel as usize] = index as u32 + 1;
        }
        let at_edges: Vec<f32> = behind.iter().map(|surface| {
            let (pixel, front) = (surface.pixel as usize, radius[surface.pixel as usize]);
            if front < 0.0 && surface.coc < 0.0 { at_edge(&radius, width, &slots, behind, pixel, front) } else { 0.0 }
        }).collect();
        let mut at_edges = at_edges.into_iter();
        // The split pixels behind the focal plane, with the part of each that is split.
        let mut edges = Vec::new();
        // Those before a glare, and those whose front hides a surface before one.
        let (mut before_glare, mut over_glare) = (Vec::new(), Vec::new());
        // The glare behind those before it.
        let mut lights = Vec::new();
        let has_far = behind.iter().any(|surface| surface.coc < 0.0 && radius[surface.pixel as usize] < 0.0);
        let lamps = has_far.then(|| Lamps::new(color_at, &radius, width, &around, AROUND_DARK));
        behind.retain_mut(|surface| {
            let pixel = surface.pixel as usize;
            let at_edge = at_edges.next().unwrap_or(0.0);
            let mixed = color_at(pixel);
            let mut front = radius[pixel];
            let dark = AROUND_DARK * around.at(pixel % width, pixel / width);
            let light = light_behind(mixed, surface, dark);
            let narrow = |front: f32, back: f32| is_narrow(&radius, width, pixel, front, back);
            let covered = surface.front_coverage;
            let (blur, back) = (front, surface.coc);
            // How surely its back is a glare next to its front, and how surely there is one behind both.
            let (own_glare, glare_behind) = match &lamps {
                Some(lamps) if front < 0.0 && surface.coc < 0.0 && covered > 0.0 => {
                    let [in_front, in_back] = glare::lights(mixed, surface);
                    let place = (pixel % width, pixel / width);
                    // Where the front is soft, or what it hides, a glare that comes through shows no steps.
                    let (sharp, hidden_sharp) = (glare::is_sharp(front), glare::is_sharp(front).min(glare::is_sharp(back)));
                    let light = glare::is_light(in_back, in_front, dark);
                    let own = if sharp * light > 0.0 { light * lamps.behind(place, in_front, front.abs(), dark) } else { 0.0 };
                    // What is itself a glare next to the front must not go on below it: a bright rod shone through a gear.
                    let hidden = hidden_sharp * (1.0 - light) * smoothstep(HIDDEN_BLUR, front.abs());
                    let behind = if hidden > 0.0 {
                        hidden * lamps.behind(place, in_front, back.abs(), dark)
                    } else {
                        0.0
                    };
                    (sharp * own, behind)
                }
                _ => (0.0, 0.0),
            };
            let (hidden_color, whole) = (surface.color, own_glare.max(glare_behind));
            let is_split = split_front_before(mixed, &mut front, surface, light, dark, at_edge, whole, narrow);
            // A wire has no inside that the wall behind its edges could shine into.
            if is_split && surface.front_is_far != 0 && !narrow(blur, back) {
                let kept = surface.front_coverage;
                let share = (kept * (1.0 - covered) / (covered * (1.0 - kept)).max(f32::MIN_POSITIVE)).min(1.0);
                edges.push((pixel, front, share));
                if own_glare > 0.0 {
                    let edge = GlareEdge { pixel, front, share: share * own_glare };
                    let goes_on = (LIGHT_GOES_ON * front).min(back.abs());
                    before_glare.push(edge);
                    // Below an almost sharp front it would show: a bright rod shone through a gear.
                    let edge = GlareEdge { share: smoothstep(LIGHT_SHARE, edge.share) * smoothstep(LIGHT_BLUR, front) * (1.0 - smoothstep(LIGHT_SOFT, front)), ..edge };
                    lights.push(HiddenEdge { edge, color: hidden_color, coc: back, goes_on, whole: FRONT_WHOLE * front });
                }
                if glare_behind > 0.0 {
                    let edge = GlareEdge { pixel, front, share: share * glare_behind };
                    over_glare.push(HiddenEdge { edge, color: hidden_color, coc: back, goes_on: back.abs(), whole: front });
                }
            }
            radius[pixel] = front;
            is_split
        });
        let mut solid = solid_fronts(&edges, &mut radius, width, color_at);
        lights.retain_mut(|HiddenEdge { edge, coc, .. }| {
            if edge.share > 0.0 {
                edge.share *= glare::apart_from_sharper(edge.pixel, edge.front, *coc, &radius, width);
            }
            edge.share > 0.0
        });
        if let Some(lamps) = &lamps {
            glare::limit_light(&mut lights, lamps, width);
        }
        over_glare.append(&mut lights);
        glare::go_on_below(&over_glare, &mut solid, &mut radius, width, color_at);
        glare::close(&before_glare, behind, &mut radius, width);
        behind.extend(solid);
        glare::even_out(&before_glare, behind, &mut radius, width);
        behind.sort_unstable_by_key(|surface| surface.pixel);
    }
    let radius = Array2::from_shape_vec((height, width), radius).map_err(|e| e.to_string())?;
    Ok(Prepared { pixels, radius: Some(radius), behind })
}

/// The colours, blur sizes and surfaces of `picture` with a border of `sides` around it, that goes on as its edges do.
#[allow(clippy::type_complexity, reason = "the parts of a `Prepared`")]
fn on_canvas(
    picture: &Prepared<'_>,
    sides: Border,
    threads: usize,
) -> Result<(Vec<f32>, Option<Array2<f32>>, Option<Vec<SurfaceBehind>>), String> {
    let [left, top, right, bottom] = sides;
    let (height, width, channels) = picture.pixels.dim();
    let source = picture.pixels.as_slice().ok_or("the picture is not in one piece")?;
    let mut colors = extend(source, (width, channels), sides, threads);
    let Some(radius) = &picture.radius else {
        return Ok((colors, None, None));
    };
    let radii = radius.as_slice().ok_or("the depth is not in one piece")?;
    let depths = extend(radii, (width, 1), sides, threads);
    let surfaces = picture.behind.as_deref().unwrap_or_default();
    let light = edge_light(source, radii, surfaces, (width, height, channels), sides, threads);
    light_border(&mut colors, (width, height, channels), sides, &light);
    let radius = Array2::from_shape_vec((top + height + bottom, left + width + right), depths).map_err(|e| e.to_string())?;
    let behind = picture.behind.as_ref().map(|b| extend_behind(b, (width, height), sides, &light));
    Ok((colors, Some(radius), behind))
}

/// Copies the pixels `[left, top, right, bottom]` of a picture `width` wide from its `canvas` with a border of `sides`.
fn from_canvas(target: &mut [f32], canvas: &[f32], (width, channels): (usize, usize), sides: Border, [l, t, r, b]: [usize; 4]) {
    let (row_length, wide) = (width * channels, sides[0] + width + sides[2]);
    opendefocus::fill_bands(&mut target[t * row_length..b * row_length], row_length, |start, band| {
        for (index, row) in band.chunks_exact_mut(row_length).enumerate() {
            let y = t + start / row_length + index;
            let at = ((y + sides[1]) * wide + sides[0] + l) * channels;
            row[l * channels..r * channels].copy_from_slice(&canvas[at..at + (r - l) * channels]);
        }
    });
}

/// Alpha that the scene may lack in a pixel before the pixel counts as open there.
const OPEN_LEAST: f32 = 1e-3;
/// How many times the open part around a pixel its blurred alpha is taken to lack at most.
const OPEN_TIMES: f32 = 4.0;
/// How many times the evenly spread part that clear surfaces hide may be missing around them at most. More than once, as
/// the lens may see only a narrow strip of what lies behind them.
const HIDDEN_TIMES: f32 = 4.0;
/// Least alpha that is filled up to a whole pixel by its light. With less there is too little to go by.
const FILL_LEAST: f32 = 0.25;

/// Sums over rectangles of a picture, four reads each.
struct Sums {
    sums: Vec<f64>,
    width: usize,
    height: usize,
}

impl Sums {
    /// Adds up `values`, `width` in each of `height` rows.
    fn new(values: &[f32], width: usize, height: usize) -> Self {
        let wide = width + 1;
        let mut sums = vec![0.0; wide * (height + 1)];
        for y in 0..height {
            let mut row = 0.0;
            for x in 0..width {
                row += f64::from(values[y * width + x]);
                sums[(y + 1) * wide + x + 1] = sums[y * wide + x + 1] + row;
            }
        }
        Self { sums, width, height }
    }

    /// The mean within `reach` pixels of `x`, `y` to each side. It changes evenly with the reach, so that nothing jumps when
    /// the focus moves.
    fn mean(&self, x: usize, y: usize, reach: f32) -> f32 {
        let (whole, wide) = (reach.floor(), self.width + 1);
        let mean = |reach: usize| {
            let (l, r) = (x.saturating_sub(reach), (x + reach + 1).min(self.width));
            let (t, b) = (y.saturating_sub(reach), (y + reach + 1).min(self.height));
            let at = |x: usize, y: usize| self.sums[y * wide + x];
            (at(r, b) - at(r, t) - at(l, b) + at(l, t)).max(0.0) as f32 / ((r - l) * (b - t)) as f32
        };
        let (near, far) = (mean(whole as usize), mean(whole as usize + 1));
        near + (far - near) * (reach - whole)
    }
}

/// The parts of the pixels that the clear surfaces of a scene hide, each spread evenly as far as what lies behind it is
/// blurred: about what the main picture lacks around them.
fn hidden_part(hidden: &[(usize, f32, f32)], (width, height): (usize, usize)) -> Vec<f32> {
    // Each square is noted at its corners only, and adding up from the top left fills all of them at once.
    let wide = width + 1;
    let mut corners = vec![0.0_f64; wide * (height + 1)];
    for &(pixel, alpha, blur) in hidden {
        let (x, y, whole) = (pixel % width, pixel / width, blur.floor());
        for (reach, share) in [(whole as usize, 1.0 - blur + whole), (whole as usize + 1, blur - whole)] {
            let side = (2 * reach + 1) as f64;
            let part = f64::from(alpha * share) / (side * side);
            let (l, r) = (x.saturating_sub(reach), (x + reach + 1).min(width));
            let (t, b) = (y.saturating_sub(reach), (y + reach + 1).min(height));
            corners[t * wide + l] += part;
            corners[t * wide + r] -= part;
            corners[b * wide + l] -= part;
            corners[b * wide + r] += part;
        }
    }
    let mut above = vec![0.0_f64; width];
    let mut part = vec![0.0; width * height];
    for (y, row) in part.chunks_exact_mut(width).enumerate() {
        let mut sum = 0.0;
        for (x, part) in row.iter_mut().enumerate() {
            sum += corners[y * wide + x];
            above[x] += sum;
            *part = above[x].max(0.0) as f32;
        }
    }
    part
}

/// Half the side of a square that covers as much as a disc of radius 1.
const DISC_SIDE: f32 = 0.886_226_9;

/// How much of the clear surfaces in `picture` shows in each pixel past what blurs in front of the focus. The engine hides a
/// picture only behind its own light, and these fronts are in the main picture. By the part of its own pixel that a front
/// covers, sharp hairs were left in the alpha where the hairs themselves are blurred away.
///
/// # Safety
/// As for [`openbokeh_render_pictures`], with `lens` for the depths.
unsafe fn shown_past_fronts(picture: &OpenBokehPicture, (width, height, channels): (usize, usize, usize), lens: &Lens) -> Option<Vec<f32>> {
    // SAFETY: null or valid surfaces, and a depth for each pixel.
    let (surfaces, depth) =
        unsafe { (picture.behind.as_ref()?.read(channels, lens), std::slice::from_raw_parts(picture.depth, width * height)) };
    let fronts: Vec<_> = surfaces
        .iter()
        .filter(|surface| (surface.pixel as usize) < depth.len())
        .map(|surface| {
            let pixel = surface.pixel as usize;
            (pixel, surface.front_coverage, lens.radius_in(pixel, depth[pixel]).abs() * DISC_SIDE)
        })
        .collect();
    if fronts.is_empty() {
        return None;
    }
    // Where fronts with a different blur meet, they reach across each other and would hide more than either of them.
    let whole: Vec<_> = fronts.iter().map(|&(pixel, _, blur)| (pixel, 1.0, blur)).collect();
    let (layers, mut shown) = std::thread::scope(|scope| {
        let layers = scope.spawn(|| hidden_part(&whole, (width, height)));
        let shown = hidden_part(&fronts, (width, height));
        (layers.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)), shown)
    });
    opendefocus::fill_bands(&mut shown, width, |start, band| {
        for (part, layers) in band.iter_mut().zip(&layers[start..]) {
            *part = (1.0 - *part / layers.max(1.0)).clamp(0.0, 1.0);
        }
    });
    Some(shown)
}

/// Part of a pixel that has to show past a front before what is seen there is trusted altogether. A render has only a few
/// samples there, and one that hits a glass says that it is solid. From less, the light of a lamp seen in the gap of two hairs went
/// out at once as the gap closed; from more, the pattern of a glass ran on below another one.
const SEEN_MOST: f32 = 0.3;
/// Part that a front leaves open in the pixels that it covers altogether, see `find_clear` in `node.cpp`.
const SEEN_LEAST: f32 = 0.003;

/// Lets the clear surfaces of `pixels`, with the blur `radius`, go on below the fronts of `behind` as they are around them, the
/// more the less of them shows there. Left empty, a wall behind a glass got holes along the hairs in front of the glass.
///
/// Halves the picture again and again, each time by how much shows, and fills what is hidden from the next smaller one. So it
/// reaches across fronts of any width and changes evenly.
fn go_on_below_fronts(pixels: &[f32], radius: &[f32], behind: &mut [SurfaceBehind], (width, height, channels): (usize, usize, usize)) {
    let places = || behind.iter().map(|surface| (surface.pixel as usize % width, surface.pixel as usize / width));
    let Some(first) = places().next() else {
        return;
    };
    let [l, t, r, b] = places().fold([first.0, first.1, first.0, first.1], |[l, t, r, b], (x, y)| [l.min(x), t.min(y), r.max(x), b.max(y)]);
    // What lies around the fronts counts as well.
    let (l, t, r, b) = (l.saturating_sub(BELOW_EDGE), t.saturating_sub(BELOW_EDGE), (r + BELOW_EDGE + 1).min(width), (b + BELOW_EDGE + 1).min(height));
    let (wide, tall) = (r - l, b - t);
    let seen = |color: [f32; 4], coc: f32, shows: f32| -> Seen {
        let [red, green, blue, alpha] = color.map(|value| value * shows);
        [red, green, blue, alpha, coc * alpha, shows]
    };
    let mut level = vec![[0.0; 6]; wide * tall];
    opendefocus::fill_bands(&mut level, wide, |start, band| {
        for (index, to) in band.iter_mut().enumerate() {
            let at = ((start + index) / wide + t) * width + (start + index) % wide + l;
            let mut color = [0.0, 0.0, 0.0, 1.0];
            color[..channels].copy_from_slice(&pixels[at * channels..(at + 1) * channels]);
            *to = seen(color, radius[at], 1.0);
        }
    });
    let slot = |pixel: usize| (pixel / width - t) * wide + pixel % width - l;
    for surface in behind.iter() {
        level[slot(surface.pixel as usize)] = seen(surface.color, surface.coc, (1.0 - surface.front_coverage - SEEN_LEAST).max(0.0));
    }
    let mut levels = vec![(level, wide, tall)];
    while let Some((level, wide, tall)) = levels.last().filter(|(_, wide, tall)| wide.max(tall) > &1) {
        let (half_wide, half_tall) = (wide.div_ceil(2), tall.div_ceil(2));
        let is_held = levels.len() == BELOW_NARROW;
        let mut half = vec![[0.0; 6]; half_wide * half_tall];
        opendefocus::fill_bands(&mut half, half_wide, |start, band| {
            for (index, to) in band.iter_mut().enumerate() {
                let (x, y) = ((start + index) % half_wide * 2, (start + index) / half_wide * 2);
                for at in [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)] {
                    let from = &level[at.1.min(tall - 1) * wide + at.0.min(wide - 1)];
                    let part = if is_held { 0.25 / (1.0 + from[0].max(from[1]).max(from[2]) / BELOW_BRIGHT) } else { 0.25 };
                    to.iter_mut().zip(from).for_each(|(to, from)| *to += part * from);
                }
            }
        });
        levels.push((half, half_wide, half_tall));
    }
    // From the smallest one up, each place becomes what is seen there, as far as that is enough, and what lies around it.
    for number in (0..levels.len()).rev() {
        let (lower, upper) = levels.split_at_mut(number + 1);
        let (level, wide, _) = &mut lower[number];
        let wide = *wide;
        // At full size only the pixels with a front are needed.
        if number == 0 {
            break;
        }
        let around = upper.first();
        opendefocus::fill_bands(level, wide, |start, band| {
            for (index, to) in band.iter_mut().enumerate() {
                let (x, y) = ((start + index) % wide, (start + index) / wide);
                *to = seen_or_around(to, around.map(|(level, wide, tall)| between(level, (*wide, *tall), x, y)));
            }
        });
    }
    let (level, wide, _) = &levels[0];
    let around = levels.get(1);
    opendefocus::fill_bands(behind, 1, |_, band| {
        for surface in band {
            let at = slot(surface.pixel as usize);
            let [red, green, blue, alpha, blur, _] =
                seen_or_around(&level[at], around.map(|(level, wide_half, tall)| between(level, (*wide_half, *tall), at % wide, at / wide)));
            surface.color = [red, green, blue, alpha];
            if alpha > OPEN_LEAST {
                surface.coc = blur / alpha;
            }
        }
    });
}

/// The colour and the blur times the alpha of what is seen in a place, all times the part of it that shows, and that part.
type Seen = [f32; 6];

/// Pixels around the fronts that are looked at for what goes on below them.
const BELOW_EDGE: usize = 64;
/// Light at which a place counts half as much for what goes on below the wide fronts around it, and less and less above. A few
/// pixels of a lamp, a hundred times as bright as white, lit up all that a wide front hides.
const BELOW_BRIGHT: f32 = 0.25;
/// Times that the picture is halved before that holds. Below hairs and other narrow fronts, a light goes on as bright as it is.
const BELOW_NARROW: usize = 4;
/// Light and alpha up to which what is left of it past the fronts is left out, and from which it is not. A few pixels of glass left a trace nobody
/// can see behind every front of the picture, and each of them had to be blurred: a third of the time in a large scene.
const BELOW_LEAST: [f32; 2] = [0.001, 0.002];

/// What is seen in a place, for one whole pixel, as far as enough of it shows, and for the rest what is `around` it.
fn seen_or_around(own: &Seen, around: Option<Seen>) -> Seen {
    let shows = own[5];
    let sure = if around.is_none() { 1.0 } else { (shows / SEEN_MOST).min(1.0) };
    let around = around.unwrap_or_default();
    std::array::from_fn(|at| if shows > 0.0 { own[at] / shows * sure + around[at] * (1.0 - sure) } else { around[at] })
}

/// The value of a picture of half the size at the pixel `x`, `y`, in a straight line between its own.
fn between(half: &[Seen], (wide, tall): (usize, usize), x: usize, y: usize) -> Seen {
    let (u, v) = ((x as f32 - 0.5).max(0.0) * 0.5, (y as f32 - 0.5).max(0.0) * 0.5);
    let (left, top) = (u as usize, v as usize);
    let (across, down) = (u - left as f32, v - top as f32);
    let at = |x: usize, y: usize| &half[y.min(tall - 1) * wide + x.min(wide - 1)];
    let corners = [at(left, top), at(left + 1, top), at(left, top + 1), at(left + 1, top + 1)];
    let parts = [(1.0 - across) * (1.0 - down), across * (1.0 - down), (1.0 - across) * down, across * down];
    std::array::from_fn(|channel| corners.iter().zip(parts).map(|(corner, part)| corner[channel] * part).sum())
}

/// What a scene of several pictures should add up to around its clear surfaces.
struct Missing {
    /// The most alpha that each pixel can lack because of the clear surfaces.
    most: Vec<f32>,
    /// The alpha that each pixel has at least by what is open around it, or nothing where the scene covers everything.
    least: Option<Vec<f32>>,
}

impl Missing {
    /// Works it out for the `pictures` of a scene, the main one first and its clear surfaces after it.
    ///
    /// # Safety
    /// As for [`openbokeh_render_pictures`], with four channels, more than one picture, and `lens` for the depths.
    unsafe fn new(pictures: &[OpenBokehPicture], (width, height): (usize, usize), lens: &Lens) -> Self {
        let count = width * height;
        // SAFETY: each image covers the frame with four values per pixel, and the main picture has a depth for each.
        let image = |picture: &OpenBokehPicture| unsafe { std::slice::from_raw_parts(picture.image, count * 4) };
        // SAFETY: null or valid surfaces.
        let surfaces = |picture: &OpenBokehPicture| unsafe { picture.behind.as_ref().map(|b| b.read(4, lens)) }.unwrap_or_default();
        // SAFETY: as above.
        let depth = unsafe { std::slice::from_raw_parts(pictures[0].depth, count) };
        let (main, backs) = (image(&pictures[0]), surfaces(&pictures[0]));
        let mut hidden = Vec::new();
        for picture in &pictures[1..] {
            let pixels = image(picture).chunks_exact(4).enumerate();
            hidden.extend(pixels.filter(|(_, pixel)| pixel[3] > 0.0).map(|(at, pixel)| (at, pixel[3], lens.radius_in(at, depth[at]).abs())));
            // Those behind something near are not in the image, and what lies behind them is the back of the pixel.
            hidden.extend(surfaces(picture).iter().filter(|surface| surface.color[3] > 0.0 && (surface.pixel as usize) < count).map(
                |surface| {
                    let back = backs.binary_search_by_key(&surface.pixel, |back| back.pixel).map_or(0.0, |at| backs[at].coc.abs());
                    // Its colour is that without anything in front, which leaves only a part of the pixel to it.
                    (surface.pixel as usize, surface.color[3] * (1.0 - surface.front_coverage), back)
                },
            ));
        }
        let mut open: Vec<f32> = main.chunks_exact(4).map(|pixel| 1.0 - pixel[3]).collect();
        hidden.iter().for_each(|&(at, alpha, _)| open[at] -= alpha);
        open.iter_mut().for_each(|open| *open = if *open > OPEN_LEAST { open.min(1.0) } else { 0.0 });
        let mut most = hidden_part(&hidden, (width, height));
        most.iter_mut().for_each(|part| *part *= HIDDEN_TIMES);
        if open.iter().all(|&open| open == 0.0) {
            return Self { most, least: None };
        }
        let sums = Sums::new(&open, width, height);
        // What is open lies infinitely far away and spreads as far as that is blurred. The edge of a surface beside it lets
        // through as much as the surface is blurred itself.
        opendefocus::fill_bands(&mut open, width, |start, band| {
            for (index, alpha) in band.iter_mut().enumerate() {
                let at = start + index;
                if most[at] <= 0.0 {
                    continue;
                }
                let (x, y) = (at % width, at / width);
                let reach = |depth: f32| lens.radius_in(at, depth).abs();
                let lacks = sums.mean(x, y, reach(0.0)).max(sums.mean(x, y, reach(depth[at])));
                *alpha = (1.0 - OPEN_TIMES * lacks).max(0.0);
            }
        });
        Self { most, least: Some(open) }
    }

    /// The alpha that pixel `at` should have where the pictures add up to `alpha`.
    fn filled(&self, at: usize, alpha: f32) -> f32 {
        let least = self.least.as_ref().map_or(1.0, |least| least[at]);
        least.min(alpha + self.most[at]).max(alpha).min(1.0)
    }
}

/// Adds the light of all `images`, `width` wide, up in the first one, within the pixels `[left, top, right, bottom]`.
/// Where two overlap at an edge they can cover more than the whole pixel by the alpha, the fourth channel, and get less
/// light then. Beside a clear surface or the edge of a slat they cover less: what lies behind it lacks the part that was
/// hidden and is blurred further than the surface that hid it. `filled` gives the alpha for a pixel, its position and its
/// alpha so far, and the light is raised with it.
fn add_up(
    images: &mut [&mut [f32]],
    (width, channels): (usize, usize),
    [l, t, r, b]: [usize; 4],
    filled: impl Fn(usize, usize, f32) -> f32 + Sync,
) {
    let Some((sum, others)) = images.split_first_mut() else {
        return;
    };
    let others: &[&mut [f32]] = others;
    let row_length = width * channels;
    opendefocus::fill_bands(&mut sum[t * row_length..b * row_length], row_length, |start, band| {
        for (index, row) in band.chunks_exact_mut(row_length).enumerate() {
            let y = t + start / row_length + index;
            for x in l..r {
                let pixel = &mut row[x * channels..(x + 1) * channels];
                for other in others {
                    let at = y * row_length + x * channels;
                    pixel.iter_mut().zip(&other[at..at + channels]).for_each(|(sum, value)| *sum += value);
                }
                let Some(&alpha) = pixel.get(3) else {
                    continue;
                };
                if alpha > 1.0 {
                    pixel.iter_mut().for_each(|value| *value /= alpha);
                    continue;
                }
                // An open pixel can be a rounding error below nothing.
                let filled = filled(x, y, alpha);
                if alpha > 0.0 && alpha < filled {
                    let factor = filled / alpha.max(FILL_LEAST * filled);
                    pixel.iter_mut().for_each(|value| *value *= factor);
                }
            }
        }
    });
}

/// `settings` without the lens effects that act on the blurred picture.
fn without_effects(settings: &Settings) -> Settings {
    let mut plain = settings.clone();
    plain.post.lateral_chromatic_aberration.enable = false;
    plain.post.bloom.enable = false;
    plain.post.diffusion.enable = false;
    plain
}

/// The channels of a picture with alpha.
const RGBA: usize = 4;

/// Colours in which every channel is the alpha of `colors`. Blurred like the scene itself, their red, green and blue are the
/// alphas that belong to those colours.
fn alpha_as_color(colors: &[f32]) -> Vec<f32> {
    let mut spread = vec![0.0; colors.len()];
    opendefocus::fill_bands(&mut spread, RGBA, |start, band| {
        let from = colors[start..].chunks_exact(RGBA);
        band.chunks_exact_mut(RGBA).zip(from).for_each(|(to, from)| to.fill(from[3]));
    });
    spread
}

/// The colours of `picture`, which has `pixels`, and those of its surfaces behind the focus.
///
/// # Safety
/// As for [`openbokeh_render_pictures`], with four channels.
unsafe fn colors_of(picture: &OpenBokehPicture, pixels: usize) -> (&[f32], &[f32]) {
    // SAFETY: the image covers the frame with four values per pixel, and the surfaces are null or have a colour each.
    unsafe {
        let back = match picture.behind.as_ref() {
            Some(behind) if behind.count > 0 => std::slice::from_raw_parts(behind.color, behind.count * RGBA),
            _ => &[],
        };
        (std::slice::from_raw_parts(picture.image, pixels * RGBA), back)
    }
}

/// See `cpp/openbokeh.h`.
///
/// # Safety
/// As for [`openbokeh_render_deep`], for each of the `count` pictures. Their images must not overlap. With `color_alphas`,
/// the first image has room for a second one behind it.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments, reason = "plain C interface")]
pub unsafe extern "C" fn openbokeh_render_pictures(
    params: *const OpenBokehParams,
    pictures: *const OpenBokehPicture,
    count: i32,
    channels: i32,
    full: *const i32,
    region: *const i32,
    filter: *const f32,
    filter_w: i32,
    filter_h: i32,
    filter_channels: i32,
    aborted: Option<extern "C" fn(*mut c_void) -> bool>,
    user: *mut c_void,
    error: *mut c_char,
    error_len: i32,
) -> i32 {
    // SAFETY: the caller passes valid pointers, and `full` holds four values.
    let (p, area) = unsafe { (*params, *full.cast::<[i32; 4]>()) };
    let render = |p: &OpenBokehParams, pictures: *const OpenBokehPicture, alphas: Option<&mut [f32]>, is_matte: bool| {
        // SAFETY: forwarded from the caller, or pictures of the same sizes.
        unsafe {
            render_pictures(
                p, pictures, count, channels, full, region, filter, filter_w, filter_h, filter_channels, aborted, user, error,
                error_len, alphas, is_matte,
            )
        }
    };
    if p.color_alphas == 0 || channels != RGBA as i32 || count < 1 {
        return render(&p, pictures, None, false);
    }
    let pixels = (area[2] - area[0]).max(0) as usize * (area[3] - area[1]).max(0) as usize;
    // SAFETY: forwarded from the caller.
    let list = unsafe { std::slice::from_raw_parts(pictures, count as usize) };
    // SAFETY: the first image has room for a second one behind it, which nothing else refers to.
    let alphas = unsafe { std::slice::from_raw_parts_mut(list[0].image.add(pixels * RGBA), pixels * RGBA) };
    // Where every pixel is one solid surface, the alpha is 1 wherever the colours go.
    let is_solid = || {
        // SAFETY: forwarded from the caller.
        let (image, back) = unsafe { colors_of(&list[0], pixels) };
        list.len() == 1 && image.iter().chain(back).skip(3).step_by(RGBA).all(|&alpha| alpha == 1.0)
    };
    if (p.axial == 0.0 && p.lateral == 0.0) || is_solid() {
        let status = render(&p, pictures, None, false);
        // SAFETY: the render is done with the image.
        let picture = unsafe { std::slice::from_raw_parts(list[0].image, pixels * RGBA) };
        alphas.copy_from_slice(&alpha_as_color(picture));
        return status;
    }
    if p.axial == 0.0 {
        return render(&p, pictures, Some(alphas), false);
    }
    // Axial aberration blurs each colour by its own amount, so the alphas need a blur of their own. No alpha loses light.
    let mut images = Vec::new();
    let mut backs = Vec::new();
    for picture in list {
        // SAFETY: forwarded from the caller.
        let (image, back) = unsafe { colors_of(picture, pixels) };
        images.push(alpha_as_color(image));
        backs.push(alpha_as_color(back));
    }
    let status = render(&p, pictures, None, false);
    if status != DONE {
        return status;
    }
    let behind: Vec<_> = list
        .iter()
        .zip(&backs)
        // SAFETY: null or valid surfaces.
        .map(|(picture, back)| unsafe { picture.behind.as_ref() }.map(|behind| OpenBokehBehind { color: back.as_ptr(), ..*behind }))
        .collect();
    let copies: Vec<_> = list
        .iter()
        .zip(&mut images)
        .zip(&behind)
        .map(|((picture, image), behind)| OpenBokehPicture {
            image: image.as_mut_ptr(),
            depth: picture.depth,
            behind: behind.as_ref().map_or(std::ptr::null(), std::ptr::from_ref),
        })
        .collect();
    let status = render(&OpenBokehParams { bloom: 0.0, diffusion: 0.0, light_loss: 0.0, ..p }, copies.as_ptr(), None, true);
    alphas.copy_from_slice(&images[0]);
    status
}

/// Renders for [`openbokeh_render_pictures`]. `alphas` has the size of a picture and gets the alpha that belongs to each colour
/// after the lateral aberration. With `is_matte`, the pictures hold an alpha in every channel.
///
/// # Safety
/// As for [`openbokeh_render_pictures`].
#[allow(clippy::too_many_arguments, reason = "the C interface's arguments pass through unchanged")]
unsafe fn render_pictures(
    params: *const OpenBokehParams,
    pictures: *const OpenBokehPicture,
    count: i32,
    channels: i32,
    full: *const i32,
    region: *const i32,
    filter: *const f32,
    filter_w: i32,
    filter_h: i32,
    filter_channels: i32,
    aborted: Option<extern "C" fn(*mut c_void) -> bool>,
    user: *mut c_void,
    error: *mut c_char,
    error_len: i32,
    alphas: Option<&mut [f32]>,
    is_matte: bool,
) -> i32 {
    // SAFETY: the caller passes valid pointers, and `full` and `region` hold four values each.
    let (p, full, region, pictures) = unsafe {
        (
            *params,
            *full.cast::<[i32; 4]>(),
            *region.cast::<[i32; 4]>(),
            std::slice::from_raw_parts(pictures, count.max(0) as usize),
        )
    };
    let is_aborted = || aborted.is_some_and(|check| check(user));
    let stopped = Cell::new(false);
    let result = guarded(|| {
        let (width, height) = ((full[2] - full[0]).max(0) as usize, (full[3] - full[1]).max(0) as usize);
        let kernel = if p.kernel == 2 {
            if filter.is_null() {
                return Err("connect an image to the filter input, or pick another aperture".into());
            }
            let shape = (filter_h as usize, filter_w as usize, filter_channels as usize);
            // SAFETY: `filter` holds a full image of the given size.
            let data = unsafe { std::slice::from_raw_parts(filter, shape.0 * shape.1 * shape.2) };
            Some(Array3::from_shape_vec(shape, data.to_vec()).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let size = (width, height, channels as usize);
        // Several pictures are added here when the fourth channel is there to tell how much of a pixel they cover.
        let is_added = pictures.len() > 1 && size.2 == 4 && p.mode != MODE_UNIFORM;
        // SAFETY: forwarded from the caller.
        let missing = if is_added { Some(unsafe { Missing::new(pictures, (width, height), &Lens::over(&p, full)?) }) } else { None };
        let filled = |x: usize, y: usize, alpha: f32| {
            missing.as_ref().map_or(alpha, |missing| missing.filled(y.min(height - 1) * width + x.min(width - 1), alpha))
        };
        // SAFETY: forwarded from the caller.
        let mut prepared = pictures
            .iter()
            .enumerate()
            .map(|(index, picture)| unsafe {
                let is_clear = index > 0 && p.mode != MODE_UNIFORM;
                let shown = if is_clear { shown_past_fronts(picture, size, &Lens::over(&p, full)?) } else { None };
                prepare(&p, picture, size, full, shown.as_deref())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let area = |r: [i32; 4]| IVector4 { x: r[0], y: r[1], z: r[2], w: r[3] };
        let specs = RenderSpecs { full_region: area(full), render_region: area(region) };
        let mut settings = settings(&p);
        settings.render.is_matte = is_matte;
        let renderer = renderer(&p)?;
        let (padding, threads) = (renderer.padding(&settings) as usize, thread_count(p.threads.max(0) as usize));
        let run = |Prepared { pixels, radius, behind }: Prepared<'_>, specs: RenderSpecs, settings: &Settings| {
            let (settings, kernel) = (settings.clone(), kernel.clone());
            let result = match (radius, behind) {
                (Some(radius), Some(behind)) => {
                    pollster::block_on(renderer.render_surfaces(specs, settings, pixels, radius, behind, kernel))
                }
                _ if p.mode == MODE_UNIFORM => pollster::block_on(renderer.render_even(specs, settings, pixels, -max_radius(&p), kernel)),
                (radius, _) => pollster::block_on(renderer.render_stripe(specs, settings, pixels, radius, kernel)),
            };
            result.map_err(|e| e.to_string())
        };
        // Bloom asks how bright the light is that arrives in all, so with several pictures the lens effects come after
        // their sum. The alphas of the colours come from the same step. Each is blurred without them until then, on a canvas with the border that they can reach into.
        let mut canvases = Vec::new();
        let together = if (prepared.len() > 1 || alphas.is_some()) && renderer.effects_region(&specs, &settings).is_some() {
            let sides = prepared
                .iter()
                .filter_map(|picture| picture.radius.as_ref())
                .map(|radius| border(radius, full, region, padding, max_radius(&p)))
                .fold([0; 4], |most, sides| std::array::from_fn(|side| most[side].max(sides[side])));
            let [l, t, r, b] = sides.map(|side| side as i32);
            let outer = area([full[0] - l, full[1] - t, full[2] + r, full[3] + b]);
            let wanted = RenderSpecs { full_region: outer, render_region: area(region) };
            let blurred = renderer.effects_region(&wanted, &settings).unwrap_or(wanted.render_region);
            Some((sides, wanted, blurred))
        } else {
            None
        };
        if let Some((sides, ..)) = together {
            for picture in &mut prepared {
                let (colors, radius, behind) = on_canvas(picture, sides, threads)?;
                canvases.push(colors);
                (picture.radius, picture.behind) = (radius, behind);
            }
            let (wide, tall) = (sides[0] + width + sides[2], sides[1] + height + sides[3]);
            for (picture, canvas) in prepared.iter_mut().zip(&mut canvases) {
                picture.pixels = ArrayViewMut3::from_shape((tall, wide, size.2), canvas).map_err(|e| e.to_string())?;
            }
        }
        let inside = [region[0] - full[0], region[1] - full[1], region[2] - full[0], region[3] - full[1]].map(|at| at.max(0) as usize);
        // What the picture does not show still blurs into it. Without that part, the lens at the edge would see only
        // what lies further in, and a near object that the frame cuts would lose its share there.
        let render = |mut picture: Prepared<'_>| {
            if let Some((_, wanted, blurred)) = together {
                return run(picture, RenderSpecs { render_region: blurred, ..wanted }, &without_effects(&settings));
            }
            let sides = picture.radius.as_ref().map_or([0; 4], |r| border(r, full, region, padding, max_radius(&p)));
            if sides == [0; 4] {
                return run(picture, specs, &settings);
            };
            let (wide, tall) = (sides[0] + width + sides[2], sides[1] + height + sides[3]);
            let (mut colors, radius, behind) = on_canvas(&picture, sides, threads)?;
            let extended = Prepared {
                pixels: ArrayViewMut3::from_shape((tall, wide, size.2), &mut colors).map_err(|e| e.to_string())?,
                radius,
                behind,
            };
            let [l, t, r, b] = sides.map(|side| side as i32);
            let outer = area([full[0] - l, full[1] - t, full[2] + r, full[3] + b]);
            run(extended, RenderSpecs { full_region: outer, render_region: area(region) }, &settings)?;
            let target = picture.pixels.as_slice_mut().ok_or("the picture is not in one piece")?;
            from_canvas(target, &colors, (width, size.2), sides, inside);
            Ok(())
        };
        // The pictures of each step are rendered at the same time.
        let mut steps: Vec<Vec<Prepared<'_>>> = Vec::new();
        for picture in prepared {
            match steps.last_mut() {
                Some(step) if width * height <= SIDE_BY_SIDE_PIXELS => step.push(picture),
                _ => steps.push(vec![picture]),
            }
        }

        // One lock and one abort flag serve all pictures of the call, so stopping it stops them together.
        let _one_at_a_time = RENDER_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        opendefocus::abort::set_aborted(false);
        let mut result = Ok(());
        for step in steps {
            // Render on workers so that this thread, which Nuke knows about, can keep asking Nuke whether to stop.
            result = std::thread::scope(|scope| {
                let (done, finished) = channel::<()>();
                let workers: Vec<_> = step
                    .into_iter()
                    .map(|picture| {
                        let (done, render) = (done.clone(), &render);
                        scope.spawn(move || {
                            // Dropped at the end, also after a panic, and that ends the wait below.
                            let _done = done;
                            render(picture)
                        })
                    })
                    .collect();
                drop(done);
                while finished.recv_timeout(Duration::from_millis(2)) == Err(RecvTimeoutError::Timeout) {
                    if is_aborted() {
                        opendefocus::abort::set_aborted(true);
                    }
                }
                let results: Vec<_> = workers.into_iter().map(std::thread::ScopedJoinHandle::join).collect();
                results.into_iter().try_for_each(|result| {
                    result.unwrap_or_else(|_| Err("the renderer stopped unexpectedly".into()))
                })
            });
            if result.is_err() || opendefocus::abort::get_aborted() {
                break;
            }
        }
        // A cancelled CPU render is incomplete, so note it here, before another render can clear the flag.
        stopped.set(opendefocus::abort::get_aborted());
        result?;
        if stopped.get() || (together.is_none() && !is_added) {
            return Ok(());
        }
        let length = width * height * size.2;
        // SAFETY: the images cover the frame and do not overlap, and the render no longer uses them.
        let images = pictures.iter().map(|picture| unsafe { std::slice::from_raw_parts_mut(picture.image, length) });
        let mut images: Vec<_> = images.collect();
        let Some((sides, wanted, blurred)) = together else {
            add_up(&mut images, (width, size.2), inside, filled);
            images[1..].iter_mut().for_each(|other| opendefocus::fill_bands(other, width * size.2, |_, band| band.fill(0.0)));
            return Ok(());
        };
        let (wide, tall) = (sides[0] + width + sides[2], sides[1] + height + sides[3]);
        let outer = wanted.full_region;
        let blurred = [blurred.x - outer.x, blurred.y - outer.y, blurred.z - outer.x, blurred.w - outer.y].map(|at| at as usize);
        let mut sums: Vec<_> = canvases.iter_mut().map(Vec::as_mut_slice).collect();
        if sums.len() > 1 {
            add_up(&mut sums, (wide, size.2), blurred, |x, y, alpha| {
                filled(x.saturating_sub(sides[0]), y.saturating_sub(sides[1]), alpha)
            });
        }
        let mut fringes = alphas.as_ref().map(|_| vec![0.0; tall * wide * 3]);
        let view = fringes.as_mut().map(|fringes| ArrayViewMut3::from_shape((tall, wide, 3), fringes)).transpose().map_err(|e| e.to_string())?;
        let sum = ArrayViewMut3::from_shape((tall, wide, size.2), &mut *sums[0]).map_err(|e| e.to_string())?;
        let result = pollster::block_on(renderer.add_effects(&wanted, &settings, sum, view)).map_err(|e| e.to_string());
        stopped.set(opendefocus::abort::get_aborted());
        result?;
        if let Some((first, others)) = images.split_first_mut() {
            from_canvas(first, sums[0], (width, size.2), sides, inside);
            if let (Some(alphas), Some(fringes)) = (alphas, &fringes) {
                let [l, t, r, b] = inside;
                let row_length = width * RGBA;
                opendefocus::fill_bands(&mut alphas[t * row_length..b * row_length], row_length, |start, band| {
                    for (index, row) in band.chunks_exact_mut(row_length).enumerate() {
                        let from = &fringes[((t + sides[1] + start / row_length + index) * wide + l + sides[0]) * 3..];
                        let pixels = row[l * RGBA..r * RGBA].chunks_exact_mut(RGBA);
                        pixels.zip(from.chunks_exact(3)).for_each(|(to, from)| to[..3].copy_from_slice(from));
                    }
                });
            }
            others.iter_mut().for_each(|other| opendefocus::fill_bands(other, width * size.2, |_, band| band.fill(0.0)));
        }
        Ok(())
    });
    match result {
        _ if stopped.get() => ABORTED,
        Ok(()) => DONE,
        Err(message) => {
            // SAFETY: forwarded from the caller.
            unsafe { write_text(&message, error, error_len) };
            FAILED
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DONE, FRONT_ALONE, FRONT_FADED, Lens, MODE_UNIFORM, Missing, OpenBokehBehind, OpenBokehParams, OpenBokehPicture, SPLIT_FAR_FRONT, SPLIT_TIMES, SurfaceBehind,
        add_up, c_char, edge_light, go_on_below_fronts, is_narrow, light_behind, openbokeh_filter_shape, openbokeh_padding, openbokeh_radii, openbokeh_render_pictures, settings, shown_past_fronts, solid_fronts,
        split_front,
    };

    const BACK: f32 = 12.0;
    /// Light that black counts for, in a picture with a light of 0.2 around.
    const DARK: f32 = 0.02;

    /// Splits a pixel whose front, `front` bright, lies `blur` behind the focal plane before a back `back` bright, and
    /// returns its near light and coverage, and the light and CoC of its far layer.
    fn split(blur: f32, covered: f32, front: f32, back: f32) -> [f32; 4] {
        let mixed = front * covered + back * (1.0 - covered);
        let mut surface = SurfaceBehind {
            color: [back, back, back, 1.0],
            coc: -BACK,
            front_coverage: covered,
            pixel: 0,
            front_is_far: 0,
        };
        let mut coc = -blur;
        if !split_front([mixed, mixed, mixed, 1.0], &mut coc, &mut surface, 1.0, DARK, 1.0, |_, _| false) {
            assert!((-BACK..=-blur).contains(&coc), "{coc}");
            return [0.0, 0.0, mixed, coc];
        }
        // Where part of the front is taken, its back holds some of it and is not what lies behind.
        let is_far = if surface.front_coverage < covered { FRONT_FADED } else { 1 };
        assert_eq!((coc, surface.front_is_far), (blur, is_far));
        let open = 1.0 - surface.front_coverage;
        // As `split_pixels` in the shader.
        let near = mixed - surface.color[0] * open;
        assert!((near + surface.color[0] * open - mixed).abs() < 1e-5);
        [near, surface.front_coverage, surface.color[0], surface.coc]
    }

    #[test]
    fn a_split_behind_the_focal_plane_fades_without_a_jump() {
        for (covered, front, back) in [(0.05, 0.1, 5.0), (0.5, 5.0, 0.1), (0.5, 1.0, 1.0), (0.99, 2.0, 0.1), (0.9, 0.0, 0.0)] {
            let whole = split(0.5, covered, front, back);
            let expected = [front * covered, covered, back, -BACK];
            assert!(whole.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-4), "{whole:?}");
            let last = split(SPLIT_FAR_FRONT[1] - 1e-3, covered, front, back);
            let none = split(SPLIT_FAR_FRONT[1] + 1e-3, covered, front, back);
            assert!(last.iter().zip(none).all(|(a, b)| (a - b).abs() < 0.01 * (front + back).max(1.0)), "{last:?} {none:?}");
            // The CoC moves by up to 10 px over a fade of 2 px, in steps of a hundredth.
            let mut before = split(SPLIT_FAR_FRONT[0], covered, front, back);
            for step in 1..=200u8 {
                let blur = SPLIT_FAR_FRONT[0] + f32::from(step) * 0.01;
                let now = split(blur, covered, front, back);
                assert!((now[2] - before[2]).abs() <= 0.02 * (front + back) + 1e-5, "light at {blur}: {before:?} {now:?}");
                assert!((now[3] - before[3]).abs() <= 1.0, "CoC at {blur}: {before:?} {now:?}");
                before = now;
            }
        }
    }

    /// A bright rail goes behind the soft edge of a blurred beam. With the beam's blur, its light there made a bead.
    #[test]
    fn an_edge_that_is_not_split_gets_the_blur_of_its_light() {
        let blur = SPLIT_FAR_FRONT[1] + 1.0;
        let coc = |covered: f32, front: f32, back: f32| split(blur, covered, front, back)[3];
        assert!(coc(0.8, 0.1, 1.5) < -0.9 * BACK);
        assert!(coc(0.3, 1.5, 0.1) > -1.1 * blur);
        // The more the front covers, the closer to its blur, and nowhere at once.
        let mut before = -BACK;
        for step in 1..=199u8 {
            let now = coc(f32::from(step) * 0.005, 0.1, 1.5);
            assert!(now >= before - 1e-4 && now - before < 0.1 * BACK, "step {step}: {before} {now}");
            before = now;
        }
        // Two blurs that are hardly told apart leave the pixel the blur of its front.
        let mut surface = SurfaceBehind { color: [1.5; 4], coc: -SPLIT_TIMES[0] * blur, front_coverage: 0.5, pixel: 0, front_is_far: 0 };
        let mut front = -blur;
        assert!(!split_front([0.8; 4], &mut front, &mut surface, 1.0, DARK, 1.0, |_, _| false));
        assert_eq!(front, -blur);
    }

    /// Pixels at the edge of a chair leg in focus, split for the sliver of wall beside it, turned into black dots.
    #[test]
    fn a_front_just_behind_the_focal_plane_is_not_split_for_a_sliver_of_a_dim_back() {
        let covered_after = |covered: f32, front: f32, back: f32| {
            let mixed = [front * covered + back * (1.0 - covered); 4];
            let mut surface = SurfaceBehind { color: [back; 4], coc: -BACK, front_coverage: covered, pixel: 0, front_is_far: 0 };
            let light = light_behind(mixed, &surface, DARK);
            split_front(mixed, &mut -SPLIT_FAR_FRONT[0], &mut surface, light, DARK, 1.0, |_, _| false).then_some(surface.front_coverage)
        };
        assert_eq!(covered_after(0.98, 0.13, 0.13), None);
        assert_eq!(covered_after(0.99, 0.01, 0.01), None);
        // Half a pixel of wall, and a highlight that a sliver shows, keep their own blur.
        assert_eq!(covered_after(0.5, 0.13, 0.13), Some(0.5));
        assert_eq!(covered_after(0.98, 0.1, 5.0), Some(0.98));
        // Between the two it fades: no pixel jumps when an edge moves a little.
        let mut before = 0.0;
        for step in 0..=200u8 {
            let covered = 0.98 - f32::from(step) * 0.001;
            let now = covered_after(covered, 0.13, 0.13).unwrap_or(0.0);
            assert!((now - before).abs() < 0.03, "covered {covered}: {before} {now}");
            before = now;
        }
        assert!(before > 0.77);
    }

    /// A sliver of a dark slot in the edge of a bright blind, or behind a sharp one, is split at any brightness: left whole, the
    /// edge showed as white dots in the slot.
    #[test]
    fn a_sliver_behind_a_bright_or_sharp_front_is_split() {
        for exposure in [0.125, 1.0, 8.0] {
            let is_split = |blur: f32, front: f32, back: f32| {
                let (covered, dark) = (0.98, DARK * exposure);
                let mixed = [(front * covered + back * (1.0 - covered)) * exposure; 4];
                let color = [back * exposure; 4];
                let mut surface = SurfaceBehind { color, coc: -BACK, front_coverage: covered, pixel: 0, front_is_far: 0 };
                let light = light_behind(mixed, &surface, dark);
                split_front(mixed, &mut -blur, &mut surface, light, dark, 1.0, |_, _| false)
            };
            assert!(is_split(1.0, 1.0, 0.0));
            assert!(is_split(0.2, 0.13, 0.13));
            assert!(!is_split(1.0, 0.13, 0.13));
        }
    }

    #[test]
    fn a_wire_is_split_from_a_nearer_blur_than_a_wide_front() {
        let width = 64;
        let split = |sides: std::ops::Range<usize>| {
            let radius: Vec<f32> = (0..width * 32).map(|at| if sides.contains(&(at % width)) { 14.0 } else { 6.1 }).collect();
            let mut surface = SurfaceBehind { color: [1.0; 4], coc: 6.1, front_coverage: 0.9, pixel: 0, front_is_far: 0 };
            let at = 16 * width + sides.start;
            split_front([1.0; 4], &mut 14.0, &mut surface, 1.0, DARK, 1.0, |front, back| is_narrow(&radius, width, at, front, back))
                .then_some(surface.front_coverage)
        };
        assert_eq!(split(20..28), Some(0.9));
        assert!(split(20..64).is_none_or(|covered| covered > 0.98));
    }

    /// A wire behind the focal plane is split fully, the edge of a chair leg only in part. Split like the leg, the wires of a fence
    /// put a grey halo into its holes.
    #[test]
    fn a_wire_behind_the_focal_plane_is_split_fully() {
        let width = 64;
        let split = |sides: std::ops::Range<usize>| {
            let radius: Vec<f32> = (0..width * 32).map(|at| if sides.contains(&(at % width)) { -1.5 } else { -BACK }).collect();
            let color = [1.0; 4];
            let mut surface = SurfaceBehind { color, coc: -BACK, front_coverage: 0.5, pixel: 0, front_is_far: 0 };
            let at = 16 * width + sides.start;
            split_front([1.0; 4], &mut -1.5, &mut surface, 1.0, DARK, 1.0, |front, back| is_narrow(&radius, width, at, front, back));
            surface.coc
        };
        assert_eq!(split(20..26), -BACK);
        assert!(split(20..35) > -0.9 * BACK);
    }

    /// What a bright edge leaves in the far layer keeps its own small blur before a dark back.
    #[test]
    fn a_bright_edge_does_not_take_on_the_blur_of_the_dark_behind_it() {
        for step in 0..=20u8 {
            let blur = 0.8 + 0.1 * f32::from(step);
            assert!(split(blur, 0.9, 1.0, 0.02)[3] > -(blur + 0.6), "{blur}: {:?}", split(blur, 0.9, 1.0, 0.02));
        }
    }

    /// Light past the bottom edge of a picture of `bright` pixels that are all blurred by 20 px.
    fn below(bright: impl Fn(usize, usize) -> f32) -> (Vec<f32>, Vec<f32>) {
        let (width, height) = (160, 80);
        let pixels: Vec<f32> = (0..width * height).flat_map(|at| [bright(at % width, at / width); 3]).collect();
        let radii = vec![20.0; width * height];
        let light = edge_light(&pixels, &radii, &[], (width, height, 3), [0, 0, 0, 20], 2);
        let own = (0..width).map(|x| bright(x, height - 1)).collect();
        (own, light[3].iter().map(|light| light.pixel[1]).collect())
    }

    #[test]
    fn a_mesh_keeps_its_light_past_the_edge() {
        let (own, now) = below(|x, y| if x % 8 < 2 || y % 8 < 2 { 0.5 } else { 0.01 });
        let sum = |light: &[f32]| light[40..120].iter().sum::<f32>();
        // The last row of the picture lies between two wires, the whole mesh is brighter.
        assert!((sum(&now) / sum(&own) - 1.0).abs() < 0.05, "{} {}", sum(&now), sum(&own));
    }

    #[test]
    fn a_small_light_does_not_go_on_past_the_edge() {
        let (_, now) = below(|x, y| if (78..82).contains(&x) && y >= 76 { 50.0 } else { 0.1 });
        // Its average over the 41 by 21 pixels around it is 1.
        assert!(now.iter().all(|v| (0.09..2.5).contains(v)), "{now:?}");
    }

    #[test]
    fn a_bright_stripe_at_the_end_of_a_surface_keeps_its_light() {
        // Even light with one bright stripe. What the limit takes from the stripe does not go to its neighbours.
        let (own, now) = below(|x, _| if (100..104).contains(&x) { 1.3 } else { 0.3 });
        assert!((60..98).chain(106..140).all(|x| (now[x] - own[x]).abs() < 0.01), "{now:?}");
    }

    #[test]
    fn a_dark_corner_takes_no_light_twice() {
        // Bright wires that end 15 pixels before the right corner, below a bright area.
        let (_, now) = below(|x, y| if y < 76 { 1.2 } else if x % 4 == 0 && x < 145 { 2.0 } else { 0.0 });
        // Three of the 25 pixels around this one are wires, and what the limit takes from them comes back.
        let around = 1.2 * 9.0 / 11.0;
        let expected = (2.0 - around) * 3.0 / 25.0;
        assert!((now[155] / expected - 1.0).abs() < 0.12, "{} {expected}", now[155]);
    }

    #[test]
    fn an_even_picture_goes_on_unchanged() {
        let (own, now) = below(|_, _| 0.3);
        assert!(own.iter().zip(now).all(|(a, b)| (a - b).abs() < 1e-5));
    }

    /// What a scene of 64 by 64 pixels may lack, whose main picture and clear surfaces cover that much of each column.
    fn missing(focus: f32, main: impl Fn(usize) -> f32, clear: impl Fn(usize) -> f32) -> Missing {
        let picture = |alpha: &dyn Fn(usize) -> f32| -> Vec<f32> { (0..64 * 64).flat_map(|at| [0.5, 0.5, 0.5, alpha(at % 64)]).collect() };
        let (mut main, mut clear, depth) = (picture(&main), picture(&clear), vec![10.0; 64 * 64]);
        let lens = Lens { math: 0, near: focus, far: focus, near_scale: 8.0, far_scale: 8.0, max: 50.0, bend: None };
        let pictures = [&mut main, &mut clear].map(|image| OpenBokehPicture {
            image: image.as_mut_ptr(),
            depth: depth.as_ptr(),
            behind: std::ptr::null(),
        });
        // SAFETY: the images and the depth cover 64 by 64 pixels.
        unsafe { Missing::new(&pictures, (64, 64), &lens) }
    }

    const ROW: usize = 32 * 64;

    /// Two glasses in front that meet, the right one blurred much more, hide what lies behind as much as one of them at most.
    #[test]
    fn fronts_that_meet_do_not_hide_more_than_each_of_them() {
        let pixel: Vec<u32> = (0..64 * 64).collect();
        let near = |at: usize| at % 64 >= 32;
        let depth: Vec<f32> = (0..64 * 64).map(|at| if near(at) { 0.5 } else { 1.0 }).collect();
        let coverage: Vec<f32> = (0..64 * 64).map(|at| if near(at) { 0.9 } else { 0.6 }).collect();
        let (far, color) = (vec![10.0; pixel.len()], vec![0.5; pixel.len() * 4]);
        let behind = OpenBokehBehind {
            pixel: pixel.as_ptr(),
            depth: far.as_ptr(),
            front_coverage: coverage.as_ptr(),
            color: color.as_ptr(),
            count: pixel.len(),
        };
        let picture = OpenBokehPicture { image: std::ptr::null_mut(), depth: depth.as_ptr(), behind: &behind };
        let lens = Lens { math: 0, near: 2.0, far: 2.0, near_scale: 4.0, far_scale: 8.0, max: 50.0, bend: None };
        // SAFETY: the surfaces and the depth are those of 64 by 64 pixels, and the image is not read.
        let shown = unsafe { shown_past_fronts(&picture, (64, 64, 4), &lens) }.unwrap();
        let row = &shown[ROW + 16..ROW + 48];
        assert!(row.iter().all(|shown| (0.099..0.401).contains(shown)), "{row:?}");
        assert!(row.windows(2).all(|pair| (pair[0] - pair[1]).abs() < 0.06), "{row:?}");
    }

    /// A glass of alpha 0.5 behind upright hairs that take `cover` of each column, in a picture of 64 by 64 pixels.
    fn glass_behind(cover: impl Fn(usize) -> f32) -> (Vec<f32>, Vec<SurfaceBehind>) {
        let pixels = (0..64 * 64).flat_map(|at| [if cover(at % 64) > 0.0 { 0.0 } else { 0.5 }; 4]).collect();
        let hairs = (0..64 * 64).filter(|at| cover(at % 64) > 0.0).map(|at| {
            let front_coverage = cover(at % 64);
            // Nothing is seen behind a full cover.
            let color = [if front_coverage < 0.99 { 0.5 } else { 0.0 }; 4];
            SurfaceBehind { color, coc: -3.0, front_coverage, pixel: at as u32, front_is_far: 0 }
        });
        (pixels, hairs.collect())
    }

    #[test]
    fn a_glass_goes_on_below_hairs_of_any_width() {
        for wide in [1, 3, 12, 30] {
            let (pixels, mut behind) = glass_behind(|x| if (20..20 + wide).contains(&x) { 0.997 } else { 0.0 });
            go_on_below_fronts(&pixels, &vec![-3.0; 64 * 64], &mut behind, (64, 64, 4));
            for surface in &behind {
                assert!((surface.color[3] - 0.5).abs() < 1e-3 && (surface.coc + 3.0).abs() < 1e-2, "{wide} wide: {surface:?}");
            }
        }
    }

    /// A lamp beside a front goes on as bright as it is below a hair, and hardly lights up what a wide front hides.
    #[test]
    fn a_lamp_does_not_light_up_what_a_wide_front_hides() {
        let below = |wide: usize| {
            let (mut pixels, mut behind) = glass_behind(|x| if (20..20 + wide).contains(&x) { 0.997 } else { 0.0 });
            for y in 30..34 {
                pixels[(y * 64 + 17) * 4..(y * 64 + 20) * 4].fill(100.0);
                pixels[(y * 64 + 20 + wide) * 4..(y * 64 + 23 + wide) * 4].fill(100.0);
            }
            go_on_below_fronts(&pixels, &vec![-3.0; 64 * 64], &mut behind, (64, 64, 4));
            let at = 32 * 64 + 20 + wide / 2;
            behind.iter().find(|surface| surface.pixel as usize == at).unwrap().color[0]
        };
        let (hair, wide) = (below(1), below(40));
        assert!(hair > 20.0 && wide < 1.0, "{hair} below a hair, {wide} below a wide front");
    }

    /// One sample that hits a glass in a pixel that a hair covers nearly says that the glass is solid.
    #[test]
    fn hardly_anything_that_shows_does_not_decide_about_a_glass() {
        let (pixels, mut behind) = glass_behind(|x| if x == 20 { 0.984 } else { 0.0 });
        behind.iter_mut().for_each(|surface| surface.color = [1.0; 4]);
        go_on_below_fronts(&pixels, &vec![-3.0; 64 * 64], &mut behind, (64, 64, 4));
        assert!(behind.iter().all(|surface| surface.color[3] < 0.6), "{:?}", behind[32]);
    }

    /// The hairs hide the glass where they are blurred to, and leave no line of their own.
    #[test]
    fn hairs_hide_a_glass_as_far_as_they_are_blurred() {
        let pixel: Vec<u32> = (0..64 * 64).filter(|at| at % 8 == 0).collect();
        let (depth, far) = (vec![1.0; 64 * 64], vec![10.0; pixel.len()]);
        let (coverage, color) = (vec![0.8; pixel.len()], vec![0.5; pixel.len() * 4]);
        let behind = OpenBokehBehind {
            pixel: pixel.as_ptr(),
            depth: far.as_ptr(),
            front_coverage: coverage.as_ptr(),
            color: color.as_ptr(),
            count: pixel.len(),
        };
        let picture = OpenBokehPicture { image: std::ptr::null_mut(), depth: depth.as_ptr(), behind: &behind };
        let shown = |near_scale: f32| {
            let lens = Lens { math: 0, near: 2.0, far: 2.0, near_scale, far_scale: 8.0, max: 50.0, bend: None };
            // SAFETY: the surfaces and the depth are those of 64 by 64 pixels, and the image is not read.
            unsafe { shown_past_fronts(&picture, (64, 64, 4), &lens) }.unwrap()
        };
        // Sharp hairs hide only their own pixels.
        let sharp = shown(0.0);
        assert!((sharp[ROW + 32] - 0.2).abs() < 1e-4 && (sharp[ROW + 33] - 1.0).abs() < 1e-4, "{:?}", &sharp[ROW + 28..ROW + 37]);
        let blurred = shown(18.0);
        assert!(blurred[ROW + 24..ROW + 40].iter().all(|shown| (shown - 0.9).abs() < 0.03), "{:?}", &blurred[ROW + 24..ROW + 40]);
        // Evenly with the focus.
        for step in 0..100_u8 {
            let (now, next) = (shown(f32::from(step) * 0.01), shown(f32::from(step + 1) * 0.01));
            assert!(now.iter().zip(next).all(|(a, b)| (a - b).abs() < 0.02), "at step {step}");
        }
    }

    #[test]
    fn a_covered_scene_is_filled_around_its_slats_only() {
        let slat = |x: usize| if x == 20 { 0.6 } else { 0.0 };
        let missing = missing(5.0, |x| 1.0 - slat(x), slat);
        // The back is blurred by 4 pixels, so the slat takes 0.6 / 9 of the light around it.
        assert_eq!(missing.filled(ROW + 22, 0.92), 1.0);
        assert!((missing.filled(ROW + 22, 0.5) - 0.5 - 4.0 * 0.6 / 9.0).abs() < 1e-4);
        assert_eq!(missing.filled(ROW + 40, 0.92), 0.92);
    }

    #[test]
    fn an_opening_stays_open_and_its_edge_moves_softly_with_the_focus() {
        let slat = |x: usize| if x == 28 { 0.6 } else { 0.0 };
        let filled = |focus: f32| {
            let missing = missing(focus, |x| if x < 32 { 1.0 - slat(x) } else { 0.0 }, slat);
            (0..64).map(|x| missing.filled(ROW + x, 0.4)).collect::<Vec<_>>()
        };
        let still = filled(5.0);
        assert!(still[24] > 0.5 && still[32..].iter().all(|&alpha| alpha == 0.4), "{still:?}");
        for step in 0..100_u8 {
            let focus = 5.0 + f32::from(step) * 0.01;
            let largest = filled(focus).iter().zip(filled(focus + 0.01)).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(largest < 0.03, "a step of {largest} at {focus}");
        }
    }

    #[test]
    fn pictures_that_add_up_to_less_than_the_scene_covers_are_raised() {
        let sum = |main: f32, clear: f32, filled: f32| {
            let (mut main, mut clear) = ([main; 4], [clear; 4]);
            add_up(&mut [&mut main, &mut clear], (1, 4), [0, 0, 1, 1], |_, _, _| filled);
            main
        };
        assert_eq!(sum(0.5, 0.25, 1.0), [1.0; 4]);
        assert_eq!(sum(1.0, 0.25, 1.0), [1.0; 4]);
        assert_eq!(sum(0.5, 0.25, 0.5), [0.75; 4]);
        // Hardly any light is not blown up.
        assert_eq!(sum(0.0625, 0.0, 1.0), [0.25; 4]);
        assert_eq!(sum(-1e-10, 0.0, 0.0), [-1e-10; 4]);
        assert_eq!(sum(0.0, 0.0, 0.0), [0.0; 4]);
    }

    #[test]
    fn the_blur_has_the_size_and_side_that_nuke_measures() {
        // Nuke's Bokeh node blurs a point at 10 m to 57 pixels across with this lens, focused at 2 m.
        // SAFETY: every field is a number, for which 0 is a valid value.
        let mut p: OpenBokehParams = unsafe { std::mem::zeroed() };
        (p.unit_mm, p.focal_length, p.f_stop, p.haperture, p.focus) = (1000.0, 50.0, 0.2, 36.0, 2.0);
        (p.max_size, p.front_mult, p.back_mult, p.pixel_scale, p.pixel_aspect) = (200.0, 1.0, 1.0, 1.0, 1.0);
        (p.format_w, p.format_h) = (400.0, 400.0);
        let (depth, mut radii) = ([10.0, 2.0, 1.0], [0.0; 3]);
        // SAFETY: both arrays hold three values.
        assert!(unsafe { openbokeh_radii(&p, depth.as_ptr(), 3, radii.as_mut_ptr()) });
        assert!((radii[0] * 2.0 + 56.98).abs() < 0.01 && radii[1] == 0.0 && radii[2] > 0.0, "{radii:?}");
        p.focus = 0.0;
        // SAFETY: as above.
        assert!(!unsafe { openbokeh_radii(&p, depth.as_ptr(), 3, radii.as_mut_ptr()) });
    }

    /// Blurs a picture of 96 by 72 pixels evenly by a radius of `size`, without any depth.
    fn even(picture: impl Fn(usize, usize) -> f32, size: f32, use_gpu: bool, change: impl Fn(&mut OpenBokehParams)) -> Vec<f32> {
        // SAFETY: every field is a number, for which 0 is a valid value.
        let mut p: OpenBokehParams = unsafe { std::mem::zeroed() };
        (p.mode, p.quality, p.size, p.use_gpu, p.aspect) = (MODE_UNIFORM, 1, size, i32::from(use_gpu), 1.0);
        (p.pixel_scale, p.pixel_aspect, p.format_w, p.format_h) = (1.0, 1.0, 96.0, 72.0);
        (p.center_x, p.center_y, p.blades) = (48.0, 36.0, 6);
        change(&mut p);
        let mut image: Vec<f32> = (0..96 * 72).flat_map(|at| [picture(at % 96, at / 96), 0.5, 0.25, 1.0]).collect();
        let (picture, area) = (OpenBokehPicture { image: image.as_mut_ptr(), depth: std::ptr::null(), behind: std::ptr::null() }, [0, 0, 96, 72]);
        let mut error: [c_char; 512] = [0; 512];
        // SAFETY: the image covers the area with four channels, and this mode reads neither depth nor surfaces.
        let status = unsafe {
            openbokeh_render_pictures(&p, &picture, 1, 4, area.as_ptr(), area.as_ptr(), std::ptr::null(), 0, 0, 4, None, std::ptr::null_mut(), error.as_mut_ptr(), 512)
        };
        // SAFETY: the message ends with a 0.
        assert_eq!(status, DONE, "{:?}", unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) });
        image
    }

    fn assert_even_blur(use_gpu: bool) {
        // A light becomes a disc of the radius that is asked for, and none of its light is lost.
        let image = even(|x, y| if (x, y) == (48, 36) { 1000.0 } else { 0.0 }, 10.0, use_gpu, |_| ());
        let at = |x: usize, y: usize| image[(y * 96 + x) * 4];
        assert!((image.iter().step_by(4).sum::<f32>() / 1000.0 - 1.0).abs() < 0.01);
        let even_light = 1000.0 / (std::f32::consts::PI * 100.0);
        for (x, y) in [(48, 36), (40, 36), (48, 44), (54, 42)] {
            assert!((at(x, y) / even_light - 1.0).abs() < 0.03, "{} at {x} {y}", at(x, y));
        }
        assert_eq!((at(60, 36), at(48, 24)), (0.0, 0.0));
        // The edge goes on past the picture, so an even picture stays as it is, also in its corners.
        let image = even(|_, _| 0.7, 20.0, use_gpu, |_| ());
        assert!(image.chunks_exact(4).all(|p| p.iter().zip([0.7, 0.5, 0.25, 1.0]).all(|(a, b)| (a - b).abs() < 1e-4)));
        // A size of 0 leaves every pixel alone.
        let detail = |x: usize, y: usize| ((x * 31 + y * 17) % 23) as f32 * 0.1;
        let image = even(detail, 0.0, use_gpu, |_| ());
        assert!(image.chunks_exact(4).enumerate().all(|(at, p)| p == [detail(at % 96, at / 96), 0.5, 0.25, 1.0]));
    }

    #[test]
    fn an_even_blur_is_a_disc_of_its_size_on_the_cpu() {
        assert_even_blur(false);
    }

    #[test]
    #[ignore = "requires a hardware GPU"]
    fn an_even_blur_is_the_same_on_the_gpu() {
        assert_even_blur(true);
        let detail = |x: usize, y: usize| ((x * 31 + y * 17) % 23) as f32 * 0.1;
        let changes: [fn(&mut OpenBokehParams); 4] = [|_| (), |p| p.kernel = 1, |p| p.catseye = 0.5, |p| p.axial = 0.5];
        for (number, change) in changes.into_iter().enumerate() {
            let (cpu, gpu) = (even(detail, 9.0, false, change), even(detail, 9.0, true, change));
            assert!(cpu.iter().zip(gpu).all(|(a, b)| (a - b).abs() < 2e-3), "change {number}");
        }
    }

    /// Every slider of the lens, the aperture and the blur, with a value from which on nothing may change any more.
    const SLIDERS: [(&str, f32, fn(&mut OpenBokehParams) -> &mut f32); 25] = [
        ("cat's eye", 2.0, |p| &mut p.catseye),
        ("barn doors", 2.0, |p| &mut p.barndoors),
        ("top door", 2.0, |p| &mut p.barndoors_top),
        ("bottom door", 2.0, |p| &mut p.barndoors_bottom),
        ("left door", 2.0, |p| &mut p.barndoors_left),
        ("right door", 2.0, |p| &mut p.barndoors_right),
        ("light loss", 1.0, |p| &mut p.light_loss),
        ("spherical", 1.0, |p| &mut p.spherical),
        ("astigmatism", 1.0, |p| &mut p.astigmatism),
        ("coma", 3.0, |p| &mut p.coma),
        ("coma wing", 1.0, |p| &mut p.coma_wing),
        ("coma colour", 1.0, |p| &mut p.coma_color),
        ("axial", 3.0, |p| &mut p.axial),
        ("lateral", 0.05, |p| &mut p.lateral),
        ("smooth", 1.0, |p| &mut p.lateral_smooth),
        ("protect", 0.99, |p| &mut p.lateral_protect),
        ("red", 2.0, |p| &mut p.lateral_red),
        ("green", 2.0, |p| &mut p.lateral_green),
        ("blue", 2.0, |p| &mut p.lateral_blue),
        ("curvature", 1.0, |p| &mut p.blade_curvature),
        ("ring", 1.0, |p| &mut p.ring),
        ("maximum kernel", 1000.0, |p| &mut p.max_size),
        ("size", 1000.0, |p| &mut p.size),
        // These have no limit: they cost nothing.
        ("field curvature", f32::INFINITY, |p| &mut p.field_curvature),
        ("swirl", f32::INFINITY, |p| &mut p.lateral_swirl),
    ];

    /// Blurs a small picture with depth and with every effect on, after `change`.
    fn with_all_effects(use_gpu: bool, change: impl Fn(&mut OpenBokehParams)) -> Vec<f32> {
        // SAFETY: every field is a number, for which 0 is a valid value.
        let mut p: OpenBokehParams = unsafe { std::mem::zeroed() };
        (p.unit_mm, p.focal_length, p.f_stop, p.haperture, p.focus) = (1000.0, 50.0, 0.2, 36.0, 2.0);
        // The proxy scale keeps the largest blur, and with it the border, small.
        (p.max_size, p.size, p.front_mult, p.back_mult, p.pixel_scale, p.pixel_aspect) = (400.0, 400.0, 1.0, 1.0, 0.02, 1.0);
        (p.format_w, p.format_h, p.center_x, p.center_y) = (48.0, 36.0, 24.0, 18.0);
        (p.quality, p.use_gpu, p.kernel, p.blades, p.aspect, p.alpha_channel) = (1, i32::from(use_gpu), 1, 6, 1.0, 3);
        (p.catseye, p.spherical, p.astigmatism, p.axial, p.lateral, p.light_loss) = (0.3, 0.3, 0.3, 0.3, 0.02, 1.0);
        (p.barndoors, p.barndoors_top, p.barndoors_bottom, p.barndoors_left, p.barndoors_right) = (0.3, 1.0, 1.0, 1.0, 1.0);
        (p.lateral_own, p.lateral_red, p.lateral_blue, p.lateral_x, p.lateral_y) = (1, 1.0, -1.0, 24.0, 18.0);
        change(&mut p);
        let mut image: Vec<f32> = (0..48 * 36).flat_map(|at| [((at * 31) % 23) as f32 * 0.1, 0.5, if at % 97 == 0 { 9.0 } else { 0.1 }, 1.0]).collect();
        let depth: Vec<f32> = (0..48 * 36).map(|at| if at % 48 < 20 { 1.2 } else { 2.0 + (at / 48) as f32 }).collect();
        let (picture, area) = (OpenBokehPicture { image: image.as_mut_ptr(), depth: depth.as_ptr(), behind: std::ptr::null() }, [0, 0, 48, 36]);
        let mut error: [c_char; 512] = [0; 512];
        // SAFETY: `error` holds 512 characters.
        let padding = unsafe { openbokeh_padding(&p, error.as_mut_ptr(), 512) };
        assert!((0..200).contains(&padding), "a border of {padding}");
        // SAFETY: the image covers the area with four channels, and the depth with one.
        let status = unsafe {
            openbokeh_render_pictures(&p, &picture, 1, 4, area.as_ptr(), area.as_ptr(), std::ptr::null(), 0, 0, 4, None, std::ptr::null_mut(), error.as_mut_ptr(), 512)
        };
        // SAFETY: the message ends with a 0.
        assert_eq!(status, DONE, "{:?}", unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) });
        assert!(image.iter().all(|value| value.is_finite()));
        image
    }

    /// No slider, however far it goes, costs more than at its limit: past that the picture stays the same.
    fn assert_sliders_are_held(use_gpu: bool) {
        for mode in [0, MODE_UNIFORM] {
            // The effects are held alike in both modes.
            for (name, most, field) in SLIDERS.into_iter().filter(|(name, ..)| mode == 0 || *name == "size") {
                let at = |value: f32| {
                    with_all_effects(use_gpu, |p| {
                        // Coma leaves no room for the shapes of the others.
                        (p.mode, p.coma) = (mode, if name.starts_with("coma") { 1.0 } else { 0.0 });
                        *field(p) = value;
                    })
                };
                if most == f32::INFINITY || name == "curvature" {
                    [2.0, -10.0, 1e30, -1e30].into_iter().for_each(|value| drop(at(value)));
                }
                // Below a curvature of 0 the blades bend inwards.
                let limits: &[f32] = if most == f32::INFINITY { &[] } else if name == "curvature" { &[most] } else { &[most, -most] };
                for &limit in limits {
                    let held = at(limit);
                    for times in [2.0, 10.0] {
                        assert!(at(limit * times) == held, "{name} at {}, mode {mode}", limit * times);
                    }
                }
            }
            // All of them at their ends together, and far past them.
            for coma in [0.0, 1.0] {
                for sign in [1.0, -1.0] {
                    let all = |times: f32| {
                        with_all_effects(use_gpu, |p| {
                            for (name, most, field) in SLIDERS {
                                let side = if ["maximum kernel", "size", "curvature"].contains(&name) { 1.0 } else { sign };
                                *field(p) = if most == f32::INFINITY { side } else { most * times * side };
                            }
                            (p.mode, p.coma) = (mode, p.coma * coma);
                        })
                    };
                    assert!(all(1.0) == all(50.0), "all together, mode {mode}, side {sign}, coma {coma}");
                }
            }
        }
    }

    #[test]
    fn sliders_past_their_limits_act_like_the_limit_on_the_cpu() {
        assert_sliders_are_held(false);
    }

    #[test]
    #[ignore = "requires a hardware GPU"]
    fn sliders_past_their_limits_act_like_the_limit_on_the_gpu() {
        assert_sliders_are_held(true);
    }

    #[test]
    fn the_disc_is_drawn_round_and_full() {
        // SAFETY: every field is a number, for which 0 is a valid value.
        let mut p: OpenBokehParams = unsafe { std::mem::zeroed() };
        (p.aspect, p.blades) = (1.0, 6);
        let mut image = vec![0.0; 64 * 64 * 4];
        // SAFETY: the image holds 64 by 64 pixels of four channels.
        assert!(unsafe { openbokeh_filter_shape(&p, image.as_mut_ptr(), 64) });
        let at = |x: usize, y: usize| image[(y * 64 + x) * 4];
        assert_eq!((at(32, 32), at(0, 0), at(63, 63)), (1.0, 0.0, 0.0));
        let covered: f32 = image.iter().step_by(4).sum::<f32>() / (64.0 * 64.0);
        // The drawing leaves a margin of one pixel.
        assert!((covered - std::f32::consts::FRAC_PI_4 * (31.0_f32 / 32.0).powi(2)).abs() < 0.01, "{covered}");
    }

    #[test]
    fn a_pixel_with_nothing_in_front_is_not_split() {
        assert_eq!(split(0.5, 0.0, 1.0, 1.0), [0.0, 0.0, 1.0, -0.5]);
    }

    /// The pixels that a front fills beside its split edge behind the focal plane go in front with it, and nothing else does:
    /// left in the far layer, the wall behind the edge of a chair leg shone into the leg.
    #[test]
    fn solid_pixels_go_in_front_with_the_edge_beside_them() {
        const WIDTH: usize = 9;
        // A wall, the split edge at x = 3 (in front by now), the front from there on, and another wall from x = 7.
        let row = [-12.0, -12.0, -12.0, 1.0, -1.0, -1.0, -1.05, -12.0, -12.0];
        let mut radius = [row; 5].concat();
        let edges: Vec<_> = (0..5).map(|y| (y * WIDTH + 3, 1.0, 0.8)).collect();
        let mut solid = solid_fronts(&edges, &mut radius, WIDTH, |pixel| [(pixel % WIDTH) as f32; 4]);
        solid.sort_unstable_by_key(|surface| surface.pixel);
        let columns: Vec<_> = solid.iter().take(2).map(|surface| surface.pixel).collect();
        assert_eq!((columns, solid.len()), (vec![4, 5], 10));
        for surface in &solid {
            let column = surface.pixel as usize % WIDTH;
            assert!((surface.front_coverage - 0.8).abs() < 1e-6 && surface.front_is_far == FRONT_ALONE, "{surface:?}");
            assert_eq!((surface.color, surface.coc, radius[surface.pixel as usize]), ([column as f32; 4], -1.0, 1.0));
        }
        assert_eq!((radius[2], radius[6], radius[7]), (-12.0, -1.05, -12.0));
    }

    /// Barn doors with every side at 0 are off, and only the colours lose light.
    #[test]
    fn barn_doors_without_a_side_are_off_and_the_alpha_loses_no_light() {
        // SAFETY: every field is a number, for which 0 is a valid value.
        let zero: OpenBokehParams = unsafe { std::mem::zeroed() };
        let shut_off = settings(&OpenBokehParams { barndoors: 1.0, light_loss: 1.0, alpha_channel: 3, ..zero }).non_uniform;
        assert!(!shut_off.barndoors.enable);
        assert_eq!(shut_off.light_loss, [1.0, 1.0, 1.0, 0.0]);
        let one = settings(&OpenBokehParams { barndoors: 0.5, barndoors_left: 0.25, light_loss: 2.0, alpha_channel: -1, ..zero }).non_uniform;
        let doors = &one.barndoors;
        assert!(doors.enable && doors.inverse);
        assert_eq!((doors.amount, [doors.top, doors.bottom, doors.left, doors.right]), (0.5, [0.0, 0.0, 25.0, 0.0]));
        assert_eq!(one.light_loss, [1.0; 4]);
    }
}

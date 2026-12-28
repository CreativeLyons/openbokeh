//! The test views of the lens, which need no picture: dots with the same blur everywhere, or a grid of dots and lines on a
//! tilted plane, far away at the top and close at the bottom, whose middle row is in focus.
use super::{
    DONE, FAILED, Lens, MODE_UNIFORM, OpenBokehParams, RENDER_LOCK, guarded, renderer, settings, without_effects, write_text,
};
use ndarray::{Array3, ArrayViewMut3};
use opendefocus::datamodel::{IVector4, render::RenderSpecs};
use opendefocus::{GridLine, GridPoint, LightGrid};
use std::ffi::c_char;
use std::sync::PoisonError;

/// What to draw. Mirrors `OpenBokehGrid` in `cpp/openbokeh.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[allow(missing_docs, reason = "documented in cpp/openbokeh.h")]
pub struct OpenBokehGrid {
    pub flat: i32,
    pub lines: i32,
    pub boost: f32,
    pub boost_edges: f32,
    pub boost_threshold: f32,
    pub boost_width: f32,
    pub boost_height: f32,
}

/// Light of a disc and of the middle of a line, in linear light.
const DOT_LEVEL: f32 = 0.3;
const LINE_LEVEL: f32 = 0.09;
/// Pixels across a dot and a line in focus, in a picture of this height.
const DOT_WIDTH: f32 = 4.0;
const LINE_WIDTH: f32 = 3.0;
const POINT_HEIGHT: f32 = 1080.0;
/// Rows of dots. The grid never moves: a larger blur lets the discs run into each other, as in a render.
const ROWS: f32 = 7.0;
/// Width of a square in the middle of the picture as part of its height, and how much of that is left at the top and
/// added at the bottom.
const SQUARE: f32 = 1.36;
const PERSPECTIVE: f32 = 0.29;
/// Least room between a dot and the sides of the picture, as part of its height.
const EDGE: f32 = 0.04;
/// Most of the way to where the columns meet, far above the picture, that the lines go.
const TO_THE_HORIZON: f32 = 0.6;
/// Pixels that a picture is searched beyond its edge for light that lateral aberration brings in.
const AROUND: i32 = 1 << 14;

/// The grid in the format, in pixels from the top left of the image.
pub(super) struct Plane {
    lens: Lens,
    /// Middle and half the size of the format.
    middle: [f32; 2],
    half: [f32; 2],
    math: i32,
    focus: f32,
    pixel_aspect: f32,
    /// Whether the dots fill the picture evenly, and whether all of them have the same blur.
    flat: bool,
    even: bool,
}

/// Dots and lines.
pub(super) struct Sources {
    pub(super) dots: Vec<GridPoint>,
    pub(super) lines: Vec<GridLine>,
}

impl Plane {
    pub(super) fn new(p: &OpenBokehParams, flat: bool) -> Result<Self, String> {
        let (width, height) = (p.format_w.max(1.0), p.format_h.max(1.0));
        let area = [0, 0, width as i32, height as i32];
        Ok(Self {
            lens: Lens::over(p, area)?,
            middle: [p.center_x, p.center_y],
            half: [0.5 * width, 0.5 * height],
            math: p.depth_math,
            focus: p.focus.max(1e-6),
            pixel_aspect: p.pixel_aspect.max(1e-3),
            flat,
            even: flat || p.mode == MODE_UNIFORM,
        })
    }

    /// The signed blur at a place. The top of the plane is infinitely far, and even steps of 1/distance down the picture make
    /// the blur grow evenly to both sides of the focus.
    fn point(&self, x: f32, y: f32) -> GridPoint {
        let down = ((y - self.middle[1]) / self.half[1]).clamp(-1.0, 1.0);
        let inverse = if self.even { 0.0 } else { (1.0 + down) / self.focus };
        let depth = if self.math == 1 || inverse == 0.0 { inverse } else { 1.0 / inverse };
        let bend = self.lens.bend.as_ref().map_or(1.0, |bend| bend.at_place(x, y));
        GridPoint { place: [x, y], coc: self.lens.bent_radius(depth, bend) }
    }

    /// The largest blur in the picture.
    fn largest(&self) -> f32 {
        let places = [-1.0, -0.5, 0.0, 0.5, 1.0];
        places
            .iter()
            .flat_map(|down| places.iter().map(move |right| (right, down)))
            .map(|(right, down)| self.point(self.middle[0] + right * self.half[0], self.middle[1] + down * self.half[1]).coc.abs())
            .fold(0.0, f32::max)
    }

    /// Pixels between two columns at the height `y`. The flat ones fill the width evenly, about as far from each other as
    /// the rows, with an odd number of them, so that one is in the middle.
    fn column(&self, spacing: f32, y: f32) -> f32 {
        if self.flat {
            let width = 2.0 * self.half[0];
            let pairs = (0.5 * (width * self.pixel_aspect / spacing - 1.0)).round().max(0.0);
            return width / (2.0 * pairs + 1.0);
        }
        spacing * SQUARE * (1.0 + PERSPECTIVE * (y - self.middle[1]) / self.half[1]) / self.pixel_aspect
    }

    pub(super) fn sources(&self, lines: bool) -> Sources {
        let ([x, y], [half_x, half_y]) = (self.middle, self.half);
        let spacing = 2.0 * half_y / ROWS;
        let rows = (0.5 * ROWS) as i32;
        let mut dots = Vec::new();
        for row in -rows..=rows {
            let down = (y + row as f32 * spacing).round();
            let column = self.column(spacing, down);
            let columns = ((half_x - 2.0 * EDGE * half_y / self.pixel_aspect) / column).max(0.0) as i32;
            dots.extend((-columns..=columns).map(|at| self.point((x + at as f32 * column).round(), down)));
        }
        let mut grid = Vec::new();
        if lines && !self.flat {
            // The lines go on past the picture, as far as their light reaches back in.
            let past = ((1.5 * self.largest()).ceil() + 8.0).min(8.0 * half_y);
            let line = |from: [f32; 2], to: [f32; 2]| {
                let steps = (to[0] - from[0]).hypot(to[1] - from[1]).ceil().max(1.0);
                let points = (0..=steps as usize).map(|step| {
                    let on = step as f32 / steps;
                    self.point(from[0] + (to[0] - from[0]) * on, from[1] + (to[1] - from[1]) * on)
                });
                GridLine(points.collect())
            };
            for row in -rows - 1..=rows {
                let down = y + (row as f32 + 0.5) * spacing;
                grid.push(line([x - half_x - past, down], [x + half_x + past, down]));
            }
            let horizon = (1.0 / PERSPECTIVE - 1.0) * half_y;
            let (top, bottom) = (y - half_y - past.min(TO_THE_HORIZON * horizon), y + half_y + past);
            let count = ((half_x + past) / self.column(spacing, y - half_y) + 0.5) as i32;
            for at in -count..count {
                let at = at as f32 + 0.5;
                grid.push(line([x + at * self.column(spacing, top), top], [x + at * self.column(spacing, bottom), bottom]));
            }
        }
        Sources { dots, lines: grid }
    }
}

/// See `cpp/openbokeh.h`.
///
/// # Safety
/// `params` and `grid` must be valid, `region` must hold four values, `image` the pixels of the region with four channels,
/// `filter` a picture of the given size or be null, and `error` `error_len` bytes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments, reason = "plain C interface")]
pub unsafe extern "C" fn openbokeh_dot_grid(
    params: *const OpenBokehParams,
    grid: *const OpenBokehGrid,
    image: *mut f32,
    region: *const i32,
    filter: *const f32,
    filter_w: i32,
    filter_h: i32,
    filter_channels: i32,
    error: *mut c_char,
    error_len: i32,
) -> i32 {
    // SAFETY: the caller passes valid pointers.
    let (mut p, grid, region) = unsafe { (*params, *grid, *region.cast::<[i32; 4]>()) };
    let result = guarded(|| {
        let (width, height) = ((region[2] - region[0]).max(0) as usize, (region[3] - region[1]).max(0) as usize);
        if width == 0 || height == 0 {
            return Ok(());
        }
        // SAFETY: the image covers the region.
        let image = unsafe { std::slice::from_raw_parts_mut(image, width * height * 4) };
        let filter = if p.kernel == 2 {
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
        (p.alpha_channel, p.output, p.bloom, p.diffusion) = (3, 0, 0.0, 0.0);
        let settings = settings(&p);
        let renderer = renderer(&p)?;
        let Sources { dots, lines } = Plane::new(&p, grid.flat != 0)?.sources(grid.lines != 0);
        let area = |r: [i32; 4]| IVector4 { x: r[0], y: r[1], z: r[2], w: r[3] };
        let around = RenderSpecs {
            full_region: area([region[0] - AROUND, region[1] - AROUND, region[2] + AROUND, region[3] + AROUND]),
            render_region: area(region),
        };
        let shifted = renderer.effects_region(&around, &settings);
        let outer = shifted.clone().unwrap_or(area(region));
        let (wide, tall) = ((outer.z - outer.x) as usize, (outer.w - outer.y) as usize);
        // As `add_boost` in `cpp/node.cpp`.
        let boost = |light: f32, [x, y]: [f32; 2]| {
            let (x, y) = ((x - p.center_x) * grid.boost_width, (y + 1.0 - p.center_y) * grid.boost_height);
            let share = grid.boost * ((1.0 - grid.boost_edges) + grid.boost_edges * (x * x + y * y).min(1.0));
            light + share * (light - grid.boost_threshold).max(0.0)
        };
        let size = |width: f32| (width * p.format_h / POINT_HEIGHT).max(1.0);
        let sources = LightGrid {
            dots: &dots,
            lines: &lines,
            dot_level: DOT_LEVEL,
            line_level: LINE_LEVEL,
            dot_width: size(DOT_WIDTH),
            line_width: size(LINE_WIDTH),
            boost: &boost,
        };
        let mut canvas = if shifted.is_some() { vec![0.0; wide * tall * 4] } else { Vec::new() };
        let _one_at_a_time = RENDER_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        opendefocus::abort::set_aborted(false);
        let specs = RenderSpecs { full_region: outer.clone(), render_region: outer.clone() };
        let target = if shifted.is_some() { &mut canvas[..] } else { &mut image[..] };
        let view = ArrayViewMut3::from_shape((tall, wide, 4), &mut *target).map_err(|e| e.to_string())?;
        pollster::block_on(renderer.draw_light_grid(&specs, &without_effects(&settings), view, &sources, filter)).map_err(|e| e.to_string())?;
        if shifted.is_some() {
            let specs = RenderSpecs { full_region: outer.clone(), render_region: area(region) };
            let view = ArrayViewMut3::from_shape((tall, wide, 4), &mut *target).map_err(|e| e.to_string())?;
            pollster::block_on(renderer.add_effects(&specs, &settings, view, None)).map_err(|e| e.to_string())?;
            let (left, top) = ((region[0] - outer.x) as usize, (region[1] - outer.y) as usize);
            opendefocus::fill_bands(image, width * 4, |start, band| {
                for (index, row) in band.chunks_exact_mut(width * 4).enumerate() {
                    let from = ((top + start / (width * 4) + index) * wide + left) * 4;
                    row.copy_from_slice(&canvas[from..from + width * 4]);
                }
            });
        }
        opendefocus::fill_bands(image, width * 4, |_, band| band.chunks_exact_mut(4).for_each(|pixel| pixel[3] = 1.0));
        Ok(())
    });
    match result {
        Ok(()) => DONE,
        Err(message) => {
            // SAFETY: forwarded from the caller.
            unsafe { write_text(&message, error, error_len) };
            FAILED
        }
    }
}

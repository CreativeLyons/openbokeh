// The pass between the two gathers of a sparse frame. The first gather has written the pixels at even coordinates of the
// blocks with BLOCK_EVEN. This pass fills in the others of every 8 px cell that is smooth, and marks what the second
// gather still has to do. The marks are those of `sparse_block` in `adaptive_convolution.wgsl`.
struct RefineSettings {
    // Frame size in pixels, then in blocks.
    frame: vec4<u32>,
    // Index of the first mark in `classes`.
    first_mark: u32,
    // Largest difference between two ways to interpolate a pixel of a smooth cell, in steps of 1 / 255 as on a screen.
    tolerance: f32,
};

@group(0) @binding(0) var<uniform> settings: RefineSettings;
@group(0) @binding(1) var<storage, read_write> gathered: array<f32>;
@group(0) @binding(2) var<storage, read_write> classes: array<u32>;

const BLOCK_SIDE: u32 = 16u;
const BLOCK_EVEN: u32 = 1u;
const BLOCK_REST: u32 = 2u;
const BLOCK_DONE: u32 = 4u;
const BLOCK_CELLS_SHIFT: u32 = 4u;
// Floats per pixel of the gather output.
const CHANNELS: u32 = 5u;
// Even pixels along one side of what the interpolation of a block reads, from 2 px before the block.
const TAPS: u32 = 11u;
// Odd pixels of a cell: three for each of its 4 by 4 even ones, right of it, below it and across.
const CELL_PIXELS: u32 = 48u;
// Darkest light that a difference is compared with.
const DARKEST: f32 = 0.05;
// Difference in light, relative to the brightest channel, that counts as one step. It decides where the picture is
// brighter than white, where the steps of a screen say little.
const LIGHT_STEP: f32 = 0.01;

var<private> taps: array<vec4<f32>, 121>;

fn tap(x: u32, y: u32) -> vec4<f32> { return taps[y * TAPS + x]; }

fn cubic(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>) -> vec4<f32> { return (9.0 * (b + c) - a - d) / 16.0; }

fn cubic_row(x: u32, y: u32) -> vec4<f32> { return cubic(tap(x - 1u, y), tap(x, y), tap(x + 1u, y), tap(x + 2u, y)); }

// The pixel right of the even pixel `x`, `y` for part 0, below it for part 1 and across for part 2.
fn smooth_guess(x: u32, y: u32, part: u32) -> vec4<f32> {
    if part == 0u { return cubic_row(x, y); }
    if part == 1u { return cubic(tap(x, y - 1u), tap(x, y), tap(x, y + 1u), tap(x, y + 2u)); }
    return cubic(cubic_row(x, y - 1u), cubic_row(x, y), cubic_row(x, y + 1u), cubic_row(x, y + 2u));
}

fn straight_guess(x: u32, y: u32, part: u32) -> vec4<f32> {
    if part == 0u { return (tap(x, y) + tap(x + 1u, y)) * 0.5; }
    if part == 1u { return (tap(x, y) + tap(x, y + 1u)) * 0.5; }
    return (tap(x, y) + tap(x + 1u, y) + tap(x, y + 1u) + tap(x + 1u, y + 1u)) * 0.25;
}

// The sRGB curve.
fn shown(light: vec3<f32>) -> vec3<f32> {
    let v = max(light, vec3<f32>(0.0));
    return select(1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - 0.055, v * 12.92, v <= vec3<f32>(0.0031308));
}

fn largest(v: vec3<f32>) -> f32 { return max(max(v.x, v.y), v.z); }

// Difference of two pixels in steps.
fn difference(a: vec4<f32>, b: vec4<f32>) -> f32 {
    let on_screen = largest(abs(shown(a.rgb) - shown(b.rgb))) * 255.0;
    let in_light = largest(abs(a.rgb - b.rgb)) / max(largest(abs(a.rgb)), DARKEST) / LIGHT_STEP;
    return max(max(on_screen, in_light), abs(a.a - b.a) * 255.0);
}

@compute @workgroup_size(4, 4, 1)
fn refine_blocks(@builtin(global_invocation_id) gid: vec3<u32>) {
    if any(gid.xy >= settings.frame.zw) { return; }
    let slot = settings.first_mark + gid.y * settings.frame.z + gid.x;
    if (classes[slot] & BLOCK_EVEN) == 0u {
        classes[slot] = BLOCK_DONE;
        return;
    }
    // Such a block lies inside the frame.
    let start = vec2<i32>(gid.xy * BLOCK_SIDE);
    let last = vec2<i32>(settings.frame.xy) - vec2<i32>(1);
    for (var y = 0u; y < TAPS; y++) {
        for (var x = 0u; x < TAPS; x++) {
            // Outside the frame the nearest even pixel stands in.
            var at = max(start + vec2<i32>(vec2<u32>(x, y) * 2u) - vec2<i32>(2), vec2<i32>(0));
            at = min(at, last / 2 * 2);
            let index = (u32(at.y) * settings.frame.x + u32(at.x)) * CHANNELS;
            taps[y * TAPS + x] = vec4<f32>(gathered[index], gathered[index + 1u], gathered[index + 2u], gathered[index + 3u]);
        }
    }
    var mark = BLOCK_REST;
    for (var cell = 0u; cell < 4u; cell++) {
        let corner = vec2<u32>(cell % 2u, cell / 2u) * 4u + vec2<u32>(1u);
        var is_smooth = true;
        for (var i = 0u; i < CELL_PIXELS && is_smooth; i++) {
            let at = corner + vec2<u32>(i / 3u % 4u, i / 12u);
            is_smooth = difference(smooth_guess(at.x, at.y, i % 3u), straight_guess(at.x, at.y, i % 3u)) < settings.tolerance;
        }
        if !is_smooth { continue; }
        mark |= 1u << (BLOCK_CELLS_SHIFT + cell);
        for (var i = 0u; i < CELL_PIXELS; i++) {
            let at = corner + vec2<u32>(i / 3u % 4u, i / 12u);
            let part = i % 3u;
            let value = smooth_guess(at.x, at.y, part);
            let pixel = vec2<u32>(start) + (at - vec2<u32>(1u)) * 2u + vec2<u32>(u32(part != 1u), u32(part != 0u));
            let index = (pixel.y * settings.frame.x + pixel.x) * CHANNELS;
            gathered[index] = value.r;
            gathered[index + 1u] = value.g;
            gathered[index + 2u] = value.b;
            gathered[index + 3u] = value.a;
            gathered[index + 4u] = value.a;
        }
    }
    classes[slot] = mark;
}

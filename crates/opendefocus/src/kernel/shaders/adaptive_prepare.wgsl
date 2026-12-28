struct Params {
    width: u32,
    height: u32,
    jump_step: u32,
    foreground_positive: u32,
    max_radius: f32,
    // One when every pixel's surfaces are known, as from a deep image: `behind` then holds what lies behind the focal
    // plane in the pixels that also hold something in front of it, and nothing about an edge has to be guessed.
    measured: u32,
    behind_count: u32,
    // Places in a row of `around`, and the first pixel's column and row in the frame that it was measured in.
    around_columns: u32,
    around_x: u32,
    around_y: u32,
    _pad0: u32,
    _pad1: u32,
};

// What a pixel holds behind the focal plane, where it also holds something in front of it: premultiplied colour over
// nothing else, CoC, and how much of the pixel the surfaces in front cover. Matches `SurfaceBehind`.
struct Behind {
    color: vec4<f32>,
    coc: f32,
    front_coverage: f32,
    pixel: u32,
    // One where the surfaces in front lie behind the focal plane as well. The pixel's CoC is positive all the same.
    front_is_far: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read> coc: array<f32>;
@group(0) @binding(3) var<storage, read> seeds_in: array<u32>;
@group(0) @binding(4) var<storage, read_write> seeds_out: array<u32>;
@group(0) @binding(5) var<storage, read_write> prepared: array<f32>;
@group(0) @binding(6) var<storage, read> behind: array<Behind>;
// Light around the places of the whole frame, `AROUND_CELL` pixels apart, row by row. See `LightAround` in the runner.
@group(0) @binding(7) var<storage, read> around_places: array<f32>;
// Edges that were found already, for the pixels that look from the same place. See `span_edges_kept`.
@group(0) @binding(8) var<storage, read_write> kept_edges: array<atomic<u32>>;

fn pixel_index(x: u32, y: u32) -> u32 { return y * params.width + x; }

// A pixel holds two seeds, far then focused, each a position packed into one word: x in the low half, y in the high
// half. Frames are at most 16384 pixels on a side. The jump flood reads nine pixels' seeds per pass and is bound by
// memory: as four 32-bit coordinates they cost twice the time.
const SEEDS_PER_PIXEL: u32 = 2u;
const NO_SEED: u32 = 0x3fff7fffu;
// Bit of a pixel's focused seed that marks the pixel as lying beside a more blurred surface.
const BESIDE_BLUR: u32 = 0x8000u;
// Bit of a seed that stands for the back of its pixel, a surface that a more blurred one hides in part: of a focused seed
// a back in front of the focal plane, of a far seed one that has just come to its front. How much such a seed counts
// follows `back_share`. No position reaches this bit.
const BACK_SEED: u32 = 0x40000000u;
// Bit of a pixel's focused seed that marks the pixel as a seed itself, whatever seed it holds by now. A surface that hides
// another one holds that one's seed, and what is in front of both still has to find it: chair legs dropped out from
// under a blurred desk for as long as they hid the floor.
const IS_SEED: u32 = 0x80000000u;

// Packs `seed`, or no seed when its x is negative.
fn pack_seed(seed: vec2<i32>) -> u32 {
    if (seed.x < 0) { return NO_SEED; }
    return u32(seed.x) | (u32(seed.y) << 16u);
}

// Unpacks a seed that `pack_seed` wrote; no seed is (-1, -1).
fn unpack_seed(packed: u32) -> vec2<i32> {
    let seed = packed & ~(BESIDE_BLUR | BACK_SEED | IS_SEED);
    if (seed == NO_SEED) { return vec2<i32>(-1); }
    return vec2<i32>(i32(seed & 0xffffu), i32(seed >> 16u));
}

// CoC of the surface that the focused seed `packed` at `position` stands for.
fn focused_coc(packed: u32, position: vec2<i32>) -> f32 {
    let pixel = pixel_index(u32(position.x), u32(position.y));
    if ((packed & BACK_SEED) != 0u && !is_whole_seed(pixel)) { return abs(prepared[pixel * 12u + 9u]); }
    return coc[pixel];
}

// Whether a seed with `BACK_SEED` is a pixel of a single surface beside a front, and not one that shows its back past a front.
fn is_whole_seed(pixel: u32) -> bool { return prepared[params.width * params.height * 12u + pixel] > SPLIT_PIXEL; }

// How much a surface with a CoC of `coc` counts as a focused seed: one far behind the focal plane does not.
fn focused_share(coc: f32) -> f32 { return select(1.0, 1.0 - far_alone(coc), !foreground(coc)); }

// Pixels by which a seed that counts by `share` is taken for farther away than it is. See `BACK_DETOUR`.
fn detour_of(share: f32) -> f32 { return BACK_DETOUR * (1.0 / max(share, 1.0e-3) - 1.0); }

// Pixels that the seed `packed` at `seed`, far or `focused`, counts as farther away than it is.
fn seed_detour(packed: u32, seed: vec2<i32>, focused: bool) -> f32 {
    let pixel = pixel_index(u32(seed.x), u32(seed.y));
    // A far surface leaves the focused seeds bit by bit. The search keeps only the nearest one: with its full place there until
    // the end, a wall that counted for nothing yet pushed out the one farther away that counted fully, from one frame to the next.
    if (focused && ((packed & BACK_SEED) == 0u || is_whole_seed(pixel))) {
        return detour_of(focused_share(signed_coc(pixel)));
    }
    if ((packed & BACK_SEED) == 0u) { return 0.0; }
    if (focused) { return detour_of(back_share(abs(prepared[pixel * 12u + 9u]), coc[pixel], true)); }
    return detour_of(far_seed_share(pixel));
}

// How much a far seed with `BACK_SEED` counts: a pixel that shows a far surface past a front, or beside one. With a limit on how
// much the front covers, a lamp behind a brush lit up all that the hairs hide through a single pixel, and went out with it.
fn far_seed_share(pixel: u32) -> f32 {
    // The search does not know whether surfaces are known, as `is_split` does. Only where they are there are such seeds.
    let kind = prepared[params.width * params.height * 12u + pixel];
    if (kind > SPLIT_PIXEL) { return EDGE_SEED; }
    let back = abs(prepared[pixel * 12u + 9u]);
    let open = 1.0 - smoothstep(OPEN_SEED.x, OPEN_SEED.y, prepared[pixel * 12u + 10u]);
    if (kind == SPLIT_IN_FRONT) { return open * back_share(back, coc[pixel], false); }
    if (kind == SPLIT_FAR_FRONT) { return open * GLASS_SEED * smoothstep(FAR_SEED.x, FAR_SEED.y, back / max(coc[pixel], PIXEL_DISC)); }
    return open;
}

// Squared distance from `position` to the far seed `packed` at `seed`, with its detour.
fn far_distance2(packed: u32, seed: vec2<i32>, position: vec2<i32>) -> f32 {
    let away = vec2<f32>(seed - position);
    let square = dot(away, away);
    if ((packed & BACK_SEED) == 0u) { return square; }
    let place = pixel_index(u32(seed.x), u32(seed.y));
    var most = SEARCH_SEED_MOST;
    if (prepared[params.width * params.height * 12u + place] <= SPLIT_PIXEL) {
        most = mix(1.0, most, smoothstep(SEARCH_SEED_COVER.x, SEARCH_SEED_COVER.y, prepared[place * 12u + 10u]));
    }
    let distance = sqrt(square) + detour_of(min(far_seed_share(place), most));
    return distance * distance;
}

// Squared distances from `position` to the focused seed `packed` at `seed`: as it counts beside a surface that shows, and as it
// counts beside another back. See `BACK_BLUR_AMONG`.
fn focused_distances2(packed: u32, seed: vec2<i32>, position: vec2<i32>) -> vec2<f32> {
    let away = vec2<f32>(seed - position);
    let square = dot(away, away);
    let pixel = pixel_index(u32(seed.x), u32(seed.y));
    if ((packed & BACK_SEED) == 0u || is_whole_seed(pixel)) {
        let distance = sqrt(square) + seed_detour(packed, seed, true);
        return vec2<f32>(distance * distance);
    }
    let share = back_share_among(abs(prepared[pixel * 12u + 9u]), coc[pixel]);
    let distances = sqrt(square) + vec2<f32>(seed_detour(packed, seed, true), detour_of(share));
    return distances * distances;
}

// Smallest CoC of a surface that can hide one with a CoC of `coc` in front of the focal plane. Closer than that, the two
// are taken for one slanted surface.
fn hides_from(coc: f32) -> f32 { return 2.0 * coc + 0.5; }

// CoC of the surface in front, as a multiple of that of the one behind it, from which the one behind counts fully.
const HIDES_FULLY: f32 = 2.3;
// Least that a surface counts for that is only just hidden.
const HIDDEN_LEAST: f32 = 1e-3;

// How much a surface with a CoC of `coc` counts as one behind a pixel with a CoC of `own`. At once, the leg of a chair filled
// all that a slanted desk hides from one row of pixels on, and showed there as a ledge.
fn hidden_share(coc: f32, own: f32) -> f32 {
    // One behind the focal plane is hidden by all that is in front of it.
    if (coc <= 0.0) { return 1.0; }
    return max(smoothstep(hides_from(coc), HIDES_FULLY * coc + 0.5 + 1e-3, own), HIDDEN_LEAST);
}

// Whether a surface with a CoC of `coc` can lie behind a pixel with a CoC of `own`, or be the pixel's own surface when
// `beside` a more blurred one.
fn is_hidden_by(coc: f32, own: f32, beside: bool) -> bool {
    if (beside) { return coc <= hides_from(own); }
    return own > hides_from(coc);
}

fn foreground(value: f32) -> bool {
    // Treat the focal plane as an occluding near surface. Its zero CoC must
    // stay sharp at the output, while keeping it out of the blurred far layer
    // prevents that layer's mip chain from bleeding across focused silhouettes.
    if (params.foreground_positive != 0u) { return value >= 0.0; }
    return value <= 0.0;
}

// CoC at `position`, or zero outside the frame, with `inside` telling them apart.
fn coc_at(position: vec2<i32>, inside: ptr<function, bool>) -> f32 {
    if (any(position < vec2<i32>(0)) || position.x >= i32(params.width) || position.y >= i32(params.height)) {
        *inside = false;
        return 0.0;
    }
    return coc[pixel_index(u32(position.x), u32(position.y))];
}

fn source_at(position: vec2<i32>) -> vec4<f32> {
    let inside = clamp(position, vec2<i32>(0), vec2<i32>(i32(params.width), i32(params.height)) - vec2<i32>(1));
    let i = pixel_index(u32(inside.x), u32(inside.y)) * 4u;
    return vec4<f32>(source[i], source[i + 1u], source[i + 2u], source[i + 3u]);
}

// Pixels on the far side of a silhouette whose colour may still hold the surface in front: an antialiased or soft
// edge, or a depth that misses the edge of the colour.
const EDGE_BAND: i32 = 3;
// CoC step across a silhouette that is required per pixel of distance to the surface in front. A smaller step blurs
// the far side too little to hide that its detail was replaced, and may be one slanted surface.
const EDGE_COC_STEP: f32 = 4.0;
// Smallest CoC rise per pixel that is followed towards the surface in front.
const EDGE_OWN_STEP: f32 = 0.25;
// CoC up to which a pixel beside a front in focus belongs to that front whatever its colour, and from which its colour alone
// tells its share. The smallest blur is half a pixel, right behind the focal plane. Judged by its colour there, a textured
// pixel of a focused surface jumped to the colour of the background as soon as the focus had passed it.
const EDGE_IN_FOCUS: vec2<f32> = vec2<f32>(0.5, 1.0);
// CoC change per pixel, relative to the rise at the silhouette, below which the depth has levelled off. A slanted
// surface rises evenly, also through the focal plane, and never does.
const EDGE_LEVEL_RATIO: f32 = 0.25;
// Coverage at which a far pixel starts to count as mixed, and from which its far colour is replaced entirely.
const EDGE_MIN_COVERAGE: f32 = 0.02;
const EDGE_FULL_COVERAGE: f32 = 0.1;
// Squared distance from the line between both colours, relative to the squared length of the line or of the colour,
// whichever is smaller, up to which a colour is a mixture of the two, and from which it is another colour. Relative
// to the line alone, every colour beside a bright light passed as a mixture with it, which repeated the light. A
// single limit left holes in textured edges.
const EDGE_MIN_RESIDUAL: f32 = 0.02;
const EDGE_MAX_RESIDUAL: f32 = 0.1;
// Smallest opening of the background that its alpha is trusted for: below it the rounding of two solid pixels decides.
const EDGE_LEAST_OPEN: f32 = 1.0e-3;
// Pixels from a mixed pixel within which the depth has to level off on both sides.
const EDGE_LEVEL_REACH: i32 = 2 * EDGE_BAND + 1;
// Directions in which the surface in front is searched.
const EDGE_DIRECTIONS = array<vec2<i32>, 8>(
    vec2<i32>(1, 0), vec2<i32>(-1, 0), vec2<i32>(0, 1), vec2<i32>(0, -1),
    vec2<i32>(1, 1), vec2<i32>(-1, -1), vec2<i32>(1, -1), vec2<i32>(-1, 1),
);

// A far pixel's share of the surface in front of it, with the colour and CoC of the background beside it, the colour of
// that surface right at the edge and its CoC. Coverage is zero for a pixel that is not mixed.
struct EdgeMixture { coverage: f32, back: vec4<f32>, back_coc: f32, front: vec4<f32>, front_coc: f32 };

// Share of `front` in `color`, which is zero unless `color` is a mixture of `front` and `back`.
fn mixture_coverage(color: vec4<f32>, front: vec4<f32>, back: vec4<f32>) -> f32 {
    let line = front - back;
    let length_squared = dot(line, line);
    if (length_squared <= 1e-6) { return 0.0; }
    let delta = color - back;
    let coverage = clamp(dot(delta, line) / length_squared, 0.0, 1.0);
    let residual = delta - line * coverage;
    let scale = max(min(length_squared, dot(color.rgb, color.rgb)), 1e-6);
    return coverage * (1.0 - smoothstep(EDGE_MIN_RESIDUAL, EDGE_MAX_RESIDUAL, dot(residual, residual) / scale));
}

// Where the depth levels off on one side of a silhouette, if it does within reach.
struct EdgeSide { position: vec2<i32>, coc: f32, levelled: bool };

// Follows the depth from `start` along `direction`, in which the CoC rises (`rise_sign` 1) or falls (-1) by about
// `slope` per pixel, to one pixel past where it levels off, as the first pixel there may still be mixed. Takes at
// least `least_steps` steps while the CoC does not turn back, and at most `most_steps`.
fn edge_side(start: vec2<i32>, direction: vec2<i32>, rise_sign: f32, slope: f32, least_steps: i32, most_steps: i32) -> EdgeSide {
    var inside = true;
    var side = EdgeSide(start, coc_at(start, &inside), false);
    var steepest = slope;
    for (var step = 1; step <= most_steps; step += 1) {
        let next = side.position + direction;
        let next_coc = coc_at(next, &inside);
        let rise = (next_coc - side.coc) * rise_sign;
        steepest = max(steepest, rise);
        // The frame ends here, or another surface starts.
        if (!inside || rise < -EDGE_LEVEL_RATIO * steepest) {
            side.levelled = true;
            return side;
        }
        side.position = next;
        side.coc = next_coc;
        side.levelled = rise < EDGE_LEVEL_RATIO * steepest;
        if (side.levelled && step >= least_steps) { return side; }
    }
    return side;
}

// Mixture of the far pixel at `pixel` with a less blurred surface up to EDGE_BAND pixels away. Every pixel between
// that surface and `pixel` has to be mixed at least as much, so background detail of a similar colour stays.
// For a seed (`is_seed`) the colours alone decide: with the pixels in focus left out, only those one pixel farther out were seeds
// beside the background, and what a focused front hides became a mixture of both, which spread around it as a dark halo.
fn edge_mixture(pixel: vec2<i32>, is_seed: bool) -> EdgeMixture {
    var result = EdgeMixture(0.0, vec4<f32>(0.0), 0.0, vec4<f32>(0.0), 0.0);
    let own_coc = coc[pixel_index(u32(pixel.x), u32(pixel.y))];
    // Steepest rise in every direction, and the sum of the rises. The sum leads across the silhouette, also out of a
    // notch, whose sides are as steep as its end.
    var slopes = array<f32, 8>();
    var slope_steps = array<i32, 8>();
    var gradient = vec2<f32>(0.0);
    for (var k = 0; k < 8; k += 1) {
        let unit = length(vec2<f32>(EDGE_DIRECTIONS[k]));
        slopes[k] = EDGE_OWN_STEP;
        for (var step = 1; step <= EDGE_BAND; step += 1) {
            let distance = f32(step) * unit;
            var inside = true;
            let front_coc = coc_at(pixel + EDGE_DIRECTIONS[k] * step, &inside);
            if (!inside || distance > f32(EDGE_BAND)) { break; }
            let slope = (front_coc - own_coc) / distance;
            gradient += vec2<f32>(EDGE_DIRECTIONS[k]) * (max(slope, 0.0) / unit);
            if (slope > slopes[k]) {
                slopes[k] = slope;
                slope_steps[k] = step;
            }
        }
    }
    var direction = vec2<i32>(0);
    var steps = 0;
    var steepest = 0.0;
    var front_distance = 0.0;
    var alignment = 0.0;
    for (var k = 0; k < 8; k += 1) {
        let unit = length(vec2<f32>(EDGE_DIRECTIONS[k]));
        let along = dot(vec2<f32>(EDGE_DIRECTIONS[k]), gradient) / unit;
        if (slope_steps[k] > 0 && along > alignment) {
            alignment = along;
            direction = EDGE_DIRECTIONS[k];
            steps = slope_steps[k];
            steepest = slopes[k];
            front_distance = f32(steps) * unit;
        }
    }
    if (steps == 0) { return result; }
    let front = edge_side(pixel + direction * steps, direction, 1.0, steepest, 1, EDGE_LEVEL_REACH - steps);
    let back = edge_side(pixel, -direction, -1.0, steepest, EDGE_BAND + 1 - steps, EDGE_LEVEL_REACH);
    if (!front.levelled || !back.levelled || all(back.position == pixel)) { return result; }
    // A filtered depth puts the pixel between both sides, about halfway at the silhouette.
    let coc_step = max(front.coc - own_coc, 0.5 * (front.coc - back.coc));
    if (coc_step < EDGE_COC_STEP * front_distance) { return result; }
    result.front_coc = front.coc;
    result.back_coc = back.coc;
    result.back = source_at(back.position);
    let front_color = source_at(front.position);
    result.front = source_at(pixel + direction * steps);
    // Only a surface brighter than the background glows. A darker one next to a brighter object further back would
    // pull that object to the silhouette, so there only the antialiased pixel itself is split.
    let brightest = max(dot(front_color.rgb, vec3<f32>(1.0)), dot(source_at(pixel).rgb, vec3<f32>(1.0)));
    let glows = brightest > dot(result.back.rgb, vec3<f32>(1.0));
    if (!glows && front_distance > 1.5) { return result; }
    var coverage = 1.0;
    for (var step = 0; step < steps; step += 1) {
        coverage = min(coverage, mixture_coverage(source_at(pixel + direction * step), front_color, result.back));
    }
    if (!glows && own_coc - coc[pixel_index(u32(pixel.x - direction.x), u32(pixel.y - direction.y))] < EDGE_LEVEL_RATIO * steepest) {
        // Where the depth is not filtered, an antialiased pixel is the last mixed one. The same colour further out is
        // an object of the background. Its edge may cross the silhouette, so straight outward is not enough.
        var outward = 0.0;
        for (var k = 0; k < 8; k += 1) {
            let turn = dot(vec2<f32>(EDGE_DIRECTIONS[k]), vec2<f32>(-direction));
            if (turn <= 0.0) { continue; }
            outward = max(outward, mixture_coverage(source_at(pixel + EDGE_DIRECTIONS[k]), front_color, result.back));
        }
        coverage -= outward;
    }
    let in_focus = (1.0 - smoothstep(EDGE_IN_FOCUS.x, EDGE_IN_FOCUS.y, abs(own_coc))) * (1.0 - smoothstep(1.0, f32(EDGE_BAND), abs(front.coc)));
    if (!is_seed) { coverage = mix(max(coverage, 0.0), 1.0, in_focus); }
    if (coverage <= EDGE_MIN_COVERAGE) { return result; }
    // The colours alone put too little of the front into a solid pixel beside a hole: that part would need an alpha over 1.
    let least = clamp((source_at(pixel).w - result.back.w) / max(1.0 - result.back.w, EDGE_LEAST_OPEN), 0.0, 1.0);
    result.coverage = mix(coverage, max(coverage, least), smoothstep(EDGE_MIN_COVERAGE, EDGE_FULL_COVERAGE, coverage));
    return result;
}

// CoC step to a neighbour in front of the focal plane from which the two are a silhouette. One surface that passes through
// the focal plane has no edge there: leaving out its pixels dropped its colour from what continues behind the foreground
// for as long as the crossing lay at the silhouette, which flickered while the focus moved.
const SEED_EDGE_STEP: f32 = 0.5;
// CoC up to which the smallest blurs are raised before they get here: half a pixel, and more under astigmatism. See
// `grow_small_blurs` in the worker.
const LEAST_COC: f32 = 1.0;
// CoC of the largest disc that stays within its own pixel in the gathers. Matches `GATHER_MIN_COC` there.
const PIXEL_DISC: f32 = 0.5;
// CoC from which a far surface starts to leave the focused seeds for the far ones, and from which it is only there. Near the
// focal plane it has to be a focused seed: a surface that passes through must not change what is filled in.
const FAR_ALONE: vec2<f32> = vec2<f32>(2.0, 6.0);

// How much of a far surface with a CoC of `value` counts as a far seed. The rest counts as a focused one.
fn far_alone(value: f32) -> f32 { return smoothstep(FAR_ALONE.x, FAR_ALONE.y, abs(value)); }

// Whether surfaces with the CoCs `a` and `b` are too far apart to be one that runs on. Across the focal plane only what
// both have above the smallest blur counts: just in front of it and just behind it differ by twice that one already.
// Taken for a silhouette, the rows on both sides of the crossing were no seeds, and a bright line behind them filled all that
// a blurred surface hides for as long as they lay beside it.
fn is_step(a: f32, b: f32) -> bool {
    if (a * b >= 0.0) { return abs(a - b) > SEED_EDGE_STEP; }
    return max(abs(a) - LEAST_COC, 0.0) + max(abs(b) - LEAST_COC, 0.0) > SEED_EDGE_STEP;
}

// CoC by which a pixel has to be more blurred than the one beside it for that to lie at its edge. In pixels, as a focus pull
// hardly changes it: with a ratio, the pixels along a desk became seeds all at once, and the end of a chair leg behind it a
// skirt.
const BESIDE_STEP: f32 = 2.0;

// Pixels to either side within which a far pixel has to find the foreground to lie in a narrow gap.
const NARROW_GAP: i32 = 4;
// Largest CoC of that foreground. With more blur a pixel behind it sees many gaps, and the colour of a single one left a
// speck around it.
const NARROW_GAP_COC: f32 = 16.0;

// Whether a foreground of little blur lies on two opposite sides of the far pixel at `position`. The soft edge of the
// pixel's own surface is none: a bright rail under a desk was taken for a gap, and lit all that the desk hides.
fn is_narrow_gap(position: vec2<i32>) -> bool {
    let own = signed_coc(pixel_index(u32(position.x), u32(position.y)));
    for (var k = 0; k < 4; k += 1) {
        let direction = EDGE_DIRECTIONS[k];
        var ahead = false;
        var behind = false;
        for (var step = 1; step <= NARROW_GAP; step += 1) {
            var inside = true;
            let one = signed_coc_at(position + direction * step, &inside);
            ahead = ahead || (inside && foreground(one) && is_step(one, own) && abs(one) <= NARROW_GAP_COC);
            inside = true;
            let other = signed_coc_at(position - direction * step, &inside);
            behind = behind || (inside && foreground(other) && is_step(other, own) && abs(other) <= NARROW_GAP_COC);
        }
        if (ahead && behind) { return true; }
    }
    return false;
}

@compute @workgroup_size(8, 8, 1)
fn initialize(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let pixel = pixel_index(gid.x, gid.y);
    let i = pixel * SEEDS_PER_PIXEL;
    let pixel_coc = signed_coc(pixel);
    var near_edge = false;
    var near_defocus_edge = false;
    for (var oy = -1; oy <= 1; oy += 1) {
        for (var ox = -1; ox <= 1; ox += 1) {
            if (ox == 0 && oy == 0) { continue; }
            let nx = i32(gid.x) + ox;
            let ny = i32(gid.y) + oy;
            if (nx < 0 || ny < 0 || nx >= i32(params.width) || ny >= i32(params.height)) { continue; }
            let neighbor_coc = signed_coc(u32(ny) * params.width + u32(nx));
            if (foreground(neighbor_coc) && is_step(neighbor_coc, pixel_coc)) { near_edge = true; }
            if (neighbor_coc > max(pixel_coc, 0.0) + BESIDE_STEP) { near_defocus_edge = true; }
        }
    }
    // Edge pixels can contain foreground matte color even when the depth
    // already classifies them as far. Seed the far plate from one pixel into
    // the background so this color is not spread into the defocused halo.
    // A gap too narrow to hold a cleaner pixel keeps them: emptied, the gaps of
    // a blind filled with the light of the panes beside it.
    let own = vec2<i32>(gid.xy);
    var seeds_far = !foreground(pixel_coc) && (!near_edge || (params.measured != 0u && is_narrow_gap(own)));
    if (seeds_far && params.measured == 0u) { seeds_far = edge_mixture(own, true).coverage <= 0.0; }
    var far_back = 0u;
    // A split pixel that shows nearly all of its back is the nearest known part of what the solid pixels beside it hide.
    // Behind a wide object the nearest far surface shows, not the one in front of the focal plane beside it.
    if (is_split(pixel)) {
        // One whose front lies behind the focal plane as well is an edge pixel like any other: its split fades in from
        // nothing, and beside a desk it was a seed with the desk's colour until its front covered enough, for one frame.
        let kind = prepared[params.width * params.height * 12u + pixel];
        let is_whole = prepared[pixel * 12u + 10u] <= SPLIT_SEED_COVERAGE && kind != SPLIT_IN_FRONT && !(kind == SPLIT_FAR_FRONT && near_edge);
        // One whose back has just passed through the focal plane still counts, less and less, as it did right before.
        if (!is_whole && !seeds_far && far_seed_share(pixel) > LEAST_SEED) { far_back = BACK_SEED; }
        seeds_far = seeds_far || is_whole || far_back != 0u;
    } else if (!seeds_far && params.measured != 0u && !foreground(pixel_coc)) {
        // Beside a front, but all of one far surface.
        far_back = BACK_SEED;
        seeds_far = true;
    }
    seeds_out[i] = pack_seed(select(vec2<i32>(-1), own, seeds_far)) | far_back;
    // A second nearest-seed field carries exact-focus color for local opaque
    // background continuation beneath defocused near layers. Keep its seeds
    // one pixel inside the focus region at positive-defocus boundaries.
    // It holds the far ones as well: what a blurred surface hides must not change when that passes
    // through the focal plane. The leg of a chair behind a desk was the only colour there while it was a far surface, and
    // half of it as soon as it was not, with the floor for the rest.
    // Without known surfaces only the clean ones, as the edge may hold the colours of both sides.
    let is_far = !foreground(pixel_coc);
    let is_only_far = is_far && abs(pixel_coc) >= FAR_ALONE.y;
    // A surface about to pass through the focal plane is no gap, as it is none once it has: the leg of a chair shone through
    // the one before it until then.
    let seeds_beside = select(seeds_far, !near_defocus_edge || (pixel_coc < -LEAST_COC && is_narrow_gap(own)), params.measured != 0u);
    let seeds_focus = select(pixel_coc >= 0.0 && !near_defocus_edge, seeds_beside, is_far) && !is_only_far;
    seeds_out[i + 1u] = pack_seed(select(vec2<i32>(-1), own, seeds_focus)) | select(0u, IS_SEED, seeds_focus);
    // Beside a front, but all of one surface: one in front of the focal plane is hidden by a more blurred one as well. Behind the
    // plane such a pixel is a far seed. Without this, hair let the lamp behind a board shine through as soon as the board had
    // passed the plane.
    if (params.measured != 0u && pixel_coc >= 0.0 && near_defocus_edge && !is_split(pixel)) {
        seeds_out[i + 1u] = pack_seed(own) | BACK_SEED;
    }
    if (pixel_coc > 0.0 && near_defocus_edge) { seeds_out[i + 1u] |= BESIDE_BLUR; }
    if (is_split(pixel) && prepared[params.width * params.height * 12u + pixel] == SPLIT_IN_FRONT) {
        let far_i = pixel * 12u + 4u;
        let back_coc = abs(prepared[pixel * 12u + 9u]);
        let light = max(max(prepared[far_i], prepared[far_i + 1u]), max(prepared[far_i + 2u], 0.0)) / (AROUND_WHITE * light_around(own));
        let most_covered = max(SPLIT_FOCUS_COVERAGE.x / (1.0 + SPLIT_FOCUS_LIGHT * light), SPLIT_FOCUS_COVERAGE.y);
        if (prepared[pixel * 12u + 10u] <= most_covered && back_share(back_coc, coc[pixel], true) > 0.0) {
            seeds_out[i + 1u] = pack_seed(own) | BACK_SEED;
        }
    }
}

@compute @workgroup_size(8, 8, 1)
fn jump_flood(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let out_i = pixel_index(gid.x, gid.y) * SEEDS_PER_PIXEL;
    let own_best = unpack_seed(seeds_in[out_i]);
    var best_back = seeds_in[out_i] & BACK_SEED;
    var best_x = own_best.x;
    var best_y = own_best.y;
    var best_dist2 = 3.402823e+38;
    if (best_x >= 0) { best_dist2 = far_distance2(best_back, own_best, vec2<i32>(gid.xy)); }
    let own_packed = seeds_in[out_i + 1u];
    let own_focus = unpack_seed(own_packed);
    var focus_best_back = own_packed & BACK_SEED;
    var focus_best_x = own_focus.x;
    var focus_best_y = own_focus.y;
    var focus_best_dist2 = vec2<f32>(3.402823e+38);
    // A pixel in front of the focal plane looks for a surface that it can hide. The seed that it holds may be itself.
    let own_coc = coc[pixel_index(gid.x, gid.y)];
    let hides = own_coc > 0.5;
    // Beside a more blurred surface it passes on its own surface, which that one hides.
    let beside = (seeds_in[out_i + 1u] & BESIDE_BLUR) != 0u;
    let holds_itself = own_focus.x == i32(gid.x) && own_focus.y == i32(gid.y)
        && (focus_best_back == 0u || is_whole_seed(pixel_index(gid.x, gid.y)));
    if (focus_best_x >= 0 && !(hides && holds_itself)) {
        focus_best_dist2 = focused_distances2(own_packed, own_focus, vec2<i32>(gid.xy));
    }
    let step = i32(params.jump_step);
    for (var oy = -1; oy <= 1; oy += 1) {
        for (var ox = -1; ox <= 1; ox += 1) {
            if (ox == 0 && oy == 0) { continue; }
            let sx = i32(gid.x) + ox * step;
            let sy = i32(gid.y) + oy * step;
            if (sx < 0 || sy < 0 || sx >= i32(params.width) || sy >= i32(params.height)) { continue; }
            let source_i = (u32(sy) * params.width + u32(sx)) * SEEDS_PER_PIXEL;
            let candidate = unpack_seed(seeds_in[source_i]);
            let candidate_x = candidate.x;
            let candidate_y = candidate.y;
            if (candidate_x >= 0) {
                let candidate_back = seeds_in[source_i] & BACK_SEED;
                let dist2 = far_distance2(candidate_back, candidate, vec2<i32>(gid.xy));
                if (dist2 < best_dist2) {
                    best_dist2 = dist2;
                    best_back = candidate_back;
                    best_x = candidate_x;
                    best_y = candidate_y;
                }
            }
            let packed = seeds_in[source_i + 1u];
            let held = unpack_seed(packed);
            for (var k = 0; k < 2; k += 1) {
                // What the neighbour holds, then the neighbour itself.
                var focus_candidate = held;
                var back = packed & BACK_SEED;
                if (k == 1) {
                    if ((packed & IS_SEED) == 0u || (held.x == sx && held.y == sy)) { break; }
                    focus_candidate = vec2<i32>(sx, sy);
                    back = 0u;
                }
                if (focus_candidate.x < 0) { continue; }
                if ((hides || beside) && !is_hidden_by(focused_coc(back, focus_candidate), own_coc, beside)) { continue; }
                let dist2 = focused_distances2(back, focus_candidate, vec2<i32>(gid.xy));
                let both_backs = (back & focus_best_back) != 0u
                    && !is_whole_seed(pixel_index(u32(focus_candidate.x), u32(focus_candidate.y)))
                    && !is_whole_seed(pixel_index(u32(focus_best_x), u32(focus_best_y)));
                if (select(dist2.x < focus_best_dist2.x, dist2.y < focus_best_dist2.y, both_backs)) {
                    focus_best_dist2 = dist2;
                    focus_best_x = focus_candidate.x;
                    focus_best_y = focus_candidate.y;
                    focus_best_back = back;
                }
            }
        }
    }
    seeds_out[out_i] = pack_seed(vec2<i32>(best_x, best_y)) | best_back;
    seeds_out[out_i + 1u] = pack_seed(vec2<i32>(focus_best_x, focus_best_y)) | focus_best_back | (own_packed & (BESIDE_BLUR | IS_SEED));
}

// Pixels to either side of a seed at which the CoC is compared. Seeds keep one
// pixel of distance to the foreground, so this reaches past an antialiased edge.
const RAMP_PROBE: f32 = 3.0;
// Curvature of the CoC across a seed, relative to its change, up to which one
// surface passes through the focal plane and from which it is a silhouette. A
// plane has a CoC that is linear in screen space; a step has a ratio near one.
const RAMP_RATIO: f32 = 0.25;
const SILHOUETTE_RATIO: f32 = 0.5;

// Edge distance that marks a pixel split by its measured surfaces. Matches `SPLIT_PIXEL` in the runner.
const SPLIT_PIXEL: f32 = -2.0;
// The same where the back lies in front of the focal plane as well.
const SPLIT_IN_FRONT: f32 = -3.0;
// The same where the front lies behind the focal plane as well.
const SPLIT_FAR_FRONT: f32 = -4.0;
// Edge distance that marks a solid pixel with a guess of what it hides that counts only in part. It lies where the far part
// of a split pixel does, and `compose_layers` takes the rest from its own.
const DOUBTED: f32 = -0.5;
// `front_is_far` of such a guess, plus how little it counts in these steps. Match the values in the runner.
const FRONT_DOUBTED: u32 = 256u;
const DOUBT_STEPS: f32 = 4096.0;

// True for a pixel that `split_pixels` has already given its two parts.
fn is_split(pixel: u32) -> bool {
    return params.measured != 0u && prepared[params.width * params.height * 12u + pixel] <= SPLIT_PIXEL;
}

// CoC of `pixel`, negative wherever its front lies behind the focal plane.
fn signed_coc(pixel: u32) -> f32 {
    let is_far = params.measured != 0u && prepared[params.width * params.height * 12u + pixel] == SPLIT_FAR_FRONT;
    return select(coc[pixel], -coc[pixel], is_far);
}

// `coc_at` with the sign of `signed_coc`.
fn signed_coc_at(position: vec2<i32>, inside: ptr<function, bool>) -> f32 {
    let value = coc_at(position, inside);
    if (!*inside) { return value; }
    return signed_coc(pixel_index(u32(position.x), u32(position.y)));
}

// `coc_at` of what lies behind the focal plane in a split pixel. Its own CoC is that of the surface in front, which
// made the hairs beside a split seed look like a ramp and left specks of them in the lights behind.
fn back_coc_at(position: vec2<i32>, inside: ptr<function, bool>) -> f32 {
    let value = coc_at(position, inside);
    if (!*inside) { return value; }
    let pixel = pixel_index(u32(position.x), u32(position.y));
    if (is_split(pixel)) { return prepared[pixel * 12u + 9u]; }
    return value;
}

// The CoC that the worker raised to `value` (`grow_small_blurs`), as far as it is known here: under astigmatism it raises some more.
// A slope is even only in these. In the raised ones the pixel that crosses the focal plane lies half a pixel of blur off its
// slope, was taken for a silhouette, and jumped: what continues behind it took on the colour of the pixel beside it.
// With measured surfaces the raised ones stay: next to nothing would change there.
fn lowered(value: f32) -> f32 {
    if (params.measured != 0u) { return value; }
    let size = abs(value);
    return select(value, sign(value) * max(3.0 * (size - PIXEL_DISC), 0.0), size < 1.5 * PIXEL_DISC);
}

// CoC step from `seed`, whose own is `center`, to the next pixel along `axis`: the smaller one of both sides, and zero where
// it rises on one side and falls on the other. An edge on one side alone is no slope.
fn even_rise(seed: vec2<i32>, axis: vec2<i32>, center: f32) -> f32 {
    var inside = true;
    let after = lowered(back_coc_at(seed + axis, &inside)) - center;
    let before = center - lowered(back_coc_at(seed - axis, &inside));
    if (!inside || after * before <= 0.0) { return 0.0; }
    return sign(after) * min(abs(after), abs(before));
}

// One where the surface at `seed` runs on through the focal plane as the
// foreground at `pixel`, zero where `pixel` belongs to a silhouette in front of
// it: the CoC is linear across the seed and extrapolates to the pixel's own.
fn ramp_weight(seed: vec2<i32>, pixel: vec2<i32>) -> f32 {
    let direction = vec2<f32>(pixel - seed);
    let distance = length(direction);
    if (distance < 1.0) { return 0.0; }
    let step = vec2<i32>(round(direction * (RAMP_PROBE / distance)));
    var inside = true;
    let ahead = lowered(back_coc_at(seed + step, &inside));
    let center = lowered(back_coc_at(seed, &inside));
    let behind = lowered(back_coc_at(seed - step, &inside));
    let change = abs(ahead - behind);
    if (!inside || change <= 0.0) { return 0.0; }
    let curvature = abs(ahead - 2.0 * center + behind) / change;
    let pixel_coc = lowered(coc[pixel_index(u32(pixel.x), u32(pixel.y))]);
    let expected = min(center + (ahead - behind) * (0.5 * distance / length(vec2<f32>(step))), params.max_radius);
    let mismatch = abs(pixel_coc - expected) / max(max(pixel_coc, expected), 1.0);
    let weight = 1.0 - smoothstep(RAMP_RATIO, SILHOUETTE_RATIO, max(curvature, mismatch));
    if (weight <= 0.0) { return 0.0; }
    // Three surfaces behind each other can lie on a line by chance: the leg of a chair, halfway between the floor and a
    // desk, passed for one surface, and the edge of the desk continued nearly sharp under its own blur. A real slope
    // also rises right beside the seed, and as much on one side as on the other.
    let slope = vec2<f32>(even_rise(seed, vec2<i32>(1, 0), center), even_rise(seed, vec2<i32>(0, 1), center));
    let rise = 2.0 * dot(slope, vec2<f32>(step));
    return weight * (1.0 - smoothstep(RAMP_RATIO, SILHOUETTE_RATIO, abs(rise / (ahead - behind) - 1.0)));
}

// Colour with which a ramp continues as itself at `pixel`: its own, without
// highlights smaller than `radius`. The front layer already carries those;
// repeating them under it would draw a second, smaller bokeh.
fn ramp_color(pixel: vec2<i32>, radius: f32) -> vec4<f32> {
    let reach = max(i32(ceil(radius)), 1);
    var surround = vec4<f32>(0.0);
    for (var oy = -1; oy <= 1; oy += 1) {
        for (var ox = -1; ox <= 1; ox += 1) {
            if (ox != 0 || oy != 0) {
                surround = max(surround, source_at(pixel + vec2<i32>(ox, oy) * reach));
            }
        }
    }
    return min(source_at(pixel), surround);
}

// Continuation colour and CoC for a hidden pixel, or their weighted sums while they are gathered.
struct Continuation { color: vec4<f32>, coc: f32 };

// Directions around a hidden pixel in which the seeds of its neighbours are read.
const BLEND_DIRECTIONS = array<vec2<f32>, 8>(
    vec2<f32>(1.0, 0.0), vec2<f32>(0.7071, 0.7071), vec2<f32>(0.0, 1.0), vec2<f32>(-0.7071, 0.7071),
    vec2<f32>(-1.0, 0.0), vec2<f32>(-0.7071, -0.7071), vec2<f32>(0.0, -1.0), vec2<f32>(0.7071, -0.7071),
);
// Neighbours whose seeds are blended, and the radius of the disc that they fill, relative to the nearest seed's distance.
const BLEND_TAPS: i32 = 32;
const BLEND_SPREAD: f32 = 1.25;
// Light that counts as white and light that black counts for, both as a multiple of the light around. Against fixed ones, the
// same shot showed other edges behind a blurred surface when it was darker. Match `AROUND_WHITE` and `AROUND_DARK` in the runner.
const AROUND_WHITE: f32 = 8.0;
const AROUND_DARK: f32 = 0.1;
// Pixels between the places where the light around was measured. Matches `AROUND_CELL` in the runner.
const AROUND_CELL: u32 = 32u;

// Brightest channel of `color`.
fn brightest(color: vec4<f32>) -> f32 { return max(max(color.x, color.y), max(color.z, 0.0)); }

// Light around `position`, measured in places of the whole frame and even in between, as `LightAround::at` in the runner does.
// Measured here, a frame rendered in blocks came out different: its disc reached past the pixels that a block has.
fn light_around(position: vec2<i32>) -> f32 {
    let at = vec2<u32>(position) + vec2<u32>(params.around_x, params.around_y);
    let place = at.y / AROUND_CELL * params.around_columns + at.x / AROUND_CELL;
    let part = vec2<f32>(at % vec2<u32>(AROUND_CELL)) / f32(AROUND_CELL);
    let below = place + params.around_columns;
    return mix(
        mix(around_places[place], around_places[place + 1u], part.x),
        mix(around_places[below], around_places[below + 1u], part.x),
        part.y,
    );
}

// `turn` turned on by the golden angle, which spreads points evenly over a disc.
fn golden_turn(turn: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(dot(turn, vec2<f32>(-0.73736888, -0.67549029)), dot(turn, vec2<f32>(0.67549029, -0.73736888)));
}

// Weight of `color` in the blend of the CoCs, with the light `around`.
fn color_light(color: vec4<f32>, around: f32) -> f32 { return brightest(color) + AROUND_DARK * around; }
// Fraction of its reach from which a seed fades out, so the continuation does not end in a line.
const BLEND_FADE_START: f32 = 0.75;
// Smallest weight of a seed within reach, so a pixel whose seeds all lie in the fade keeps a colour.
const BLEND_MIN_WEIGHT: f32 = 1e-4;
// Distance, relative to the nearest seed, at which a seed has faded out of the blend. A surface several times as
// far away as the nearest one is not what the foreground hides; blending it in fully drew its colour as a faint
// band. A shorter reach brought back the hard cells between far and focused seeds.
const BLEND_RELATIVE_REACH: f32 = 3.0;

// Nearest far seed, or nearest exactly focused seed when `focused`, that the jump flood found for `position`.
fn seed_at(position: vec2<i32>, focused: bool) -> vec2<i32> {
    let inside = clamp(position, vec2<i32>(0), vec2<i32>(i32(params.width), i32(params.height)) - vec2<i32>(1));
    return unpack_seed(seeds_in[pixel_index(u32(inside.x), u32(inside.y)) * SEEDS_PER_PIXEL + select(0u, 1u, focused)]);
}

// `seed_at`, still packed.
fn packed_seed_at(position: vec2<i32>, focused: bool) -> u32 {
    let inside = clamp(position, vec2<i32>(0), vec2<i32>(i32(params.width), i32(params.height)) - vec2<i32>(1));
    return seeds_in[pixel_index(u32(inside.x), u32(inside.y)) * SEEDS_PER_PIXEL + select(0u, 1u, focused)];
}

// How much a surface with a CoC of `coc` behind the focal plane is another one than that of a pixel with a CoC of `own` in
// front of it. Where both have little more than the smallest blur, one surface runs through the focal plane.
fn beyond(coc: f32, own: f32) -> f32 {
    return max(smoothstep(0.0, SEED_EDGE_STEP, max(abs(coc) - LEAST_COC, 0.0) + max(own - LEAST_COC, 0.0)), HIDDEN_LEAST);
}

// Pixels past its seed up to which the surface behind a silhouette is looked at, at most, and how much its CoC may change on
// the way, in pixels and for each pixel of the way: up to that it counts fully, from twice as much on it is another one.
const STRIP_MOST: i32 = 8;
const STRIP_STEP: f32 = 0.5;
// Depth in pixels from which the strip begins: behind thin things such as the wires of a fence the seeds on both sides are
// close by, and a strip would only draw in more of what crosses there.
const STRIP_FROM: f32 = 4.0;
// Behind a wide surface it begins at once: one is wide if it is still there this many pixels further in.
const STRIP_INWARDS: f32 = 12.0;
const STRIP_SLOPE: f32 = 0.15;
// Times as bright as the seed that the rest of the strip counts at most: it thins out a bright line at the edge, and does not
// bring in a light from farther off.
const STRIP_BRIGHTEST: f32 = 2.0;

// Distance from `position` to its nearest seed, or very far if it has none.
fn seed_distance(position: vec2<i32>, focused: bool) -> f32 {
    let seed = seed_at(position, focused);
    return select(length(vec2<f32>(seed - position)), 1.0e6, seed.x < 0);
}

// 1 if the surface at `pixel`, which hides what is behind it, goes on for `STRIP_INWARDS` against `step`, away from the seed
// that is `depth` pixels off, and 0 if it is as thin as a wire: past a wire the CoC is another, along it the seeds stay close.
fn wide_surface(pixel: vec2<i32>, step: vec2<f32>, depth: f32) -> f32 {
    let own = coc[pixel_index(u32(pixel.x), u32(pixel.y))];
    // No farther than the blend looks for seeds: a frame rendered in pieces has no more around each piece.
    let inwards = min(STRIP_INWARDS, params.max_radius + 2.5);
    var wide = 1.0;
    for (var part = 1; part <= 3; part += 1) {
        let position = pixel - vec2<i32>(round(step * inwards * f32(part) / 3.0));
        if (any(position < vec2<i32>(0)) || any(position >= vec2<i32>(i32(params.width), i32(params.height)))) { break; }
        let other = coc[pixel_index(u32(position.x), u32(position.y))];
        wide = min(wide, 1.0 - smoothstep(0.15, 0.3, abs(other - own) / max(abs(own), 1.0)));
        if (part == 3) {
            let farther = min(seed_distance(position, false), seed_distance(position, true)) - depth;
            wide = min(wide, smoothstep(0.6, 0.9, farther / inwards));
        }
    }
    return wide;
}

// Colour that the surface with `seed` has behind the silhouette, as deep as `pixel` lies in it: the mean of the strip on the
// seed's other side that is as wide as the pixel is deep, less up to `STRIP_FROM`. By the seed alone, a bright line one pixel high right beside the edge
// filled all that is hidden there, and its cells drew hard steps. Known surfaces keep the seed.
fn strip_color(pixel: vec2<i32>, seed: vec2<i32>) -> vec4<f32> {
    var sum = source_at(seed);
    if (params.measured != 0u) { return sum; }
    let most = STRIP_BRIGHTEST * max(brightest(sum), 0.0);
    var weight = 1.0;
    let away = vec2<f32>(seed - pixel);
    let depth = length(away);
    let step = away / max(depth, 1.0);
    let seed_coc = coc[pixel_index(u32(seed.x), u32(seed.y))];
    // From so deep in, all of the strip counts, wherever it begins.
    var begin = 0.0;
    if (depth < STRIP_FROM + f32(STRIP_MOST)) { begin = STRIP_FROM * (1.0 - wide_surface(pixel, step, depth)); }
    for (var n = 1; n <= STRIP_MOST; n += 1) {
        let share = min(depth - begin + 1.0 - f32(n), 1.0);
        if (share <= 0.0) { break; }
        let position = seed + vec2<i32>(round(step * f32(n)));
        if (any(position < vec2<i32>(0)) || any(position >= vec2<i32>(i32(params.width), i32(params.height)))) { break; }
        // Only what is a seed itself: beside another silhouette the edge may hold the colours of both sides.
        let place = pixel_index(u32(position.x), u32(position.y));
        if ((seeds_in[place * SEEDS_PER_PIXEL + 1u] & IS_SEED) == 0u && any(seed_at(position, false) != position)) { continue; }
        let least = STRIP_STEP + STRIP_SLOPE * f32(n);
        let same = share * (1.0 - smoothstep(least, 2.0 * least, abs(coc[place] - seed_coc)));
        let color = source_at(position);
        // Only its light: with its alpha thinned out as well, a solid surface went on see-through beside a dark seed.
        sum += same * vec4<f32>(color.rgb * min(most / max(brightest(color), 1.0e-6), 1.0), color.a);
        weight += same;
    }
    return sum / weight;
}

// Pixels from a seed towards the silhouette in which its surface is still known, at most.
const VERGE_REACH: i32 = 3;

// `color` of a visible surface with a CoC of `blur` at `start`, run on towards the pixel that a foreground with a CoC of `own`
// hides, `depth` pixels further in the direction `step`, over what still shows of that surface. Seeds keep a pixel of distance
// to the silhouette, but where the surfaces are known the pixels between hold the last that shows of what goes on behind it. A
// light plank that ends right there went on as a pale streak in the post before it. Each pixel counts as far as it is open,
// and the less the more it brightens: a single bright one lit up all that is hidden.
fn verge_color(color: vec4<f32>, blur: f32, start: vec2<f32>, step: vec2<f32>, depth: f32, own: f32) -> vec4<f32> {
    if (params.measured == 0u) { return color; }
    var shown = color;
    var seen = 1.0;
    for (var n = 1; n <= min(VERGE_REACH, i32(depth)); n += 1) {
        let position = vec2<i32>(round(start + step * f32(n)));
        var inside = true;
        let found = coc_at(position, &inside);
        if (!inside) { break; }
        let place = pixel_index(u32(position.x), u32(position.y));
        var other = source_at(position);
        var other_coc = abs(found);
        var open = seen;
        if (is_split(place)) {
            let far_i = place * 12u + 4u;
            other = vec4<f32>(prepared[far_i], prepared[far_i + 1u], prepared[far_i + 2u], prepared[far_i + 3u]);
            other_coc = abs(prepared[place * 12u + 9u]);
            open *= 1.0 - prepared[place * 12u + 10u];
        } else {
            // Bit by bit no longer the surface behind but the foreground itself.
            open *= hidden_share(found, own);
            seen = open;
            if (own <= hides_from(found)) { break; }
        }
        let least = STRIP_STEP + STRIP_SLOPE * f32(n);
        let same = open * (1.0 - smoothstep(least, 2.0 * least, abs(other_coc - abs(blur))));
        let rise = max(brightest(other) / max(brightest(shown), 1.0e-6), 1.0);
        shown = mix(shown, other, same / rise);
    }
    return shown;
}

// Pixels to the nearest seed from which a bright one is held down, and from which fully. Behind the bars of a grid a lamp runs on.
const BRIGHT_DEPTH: vec2<f32> = vec2<f32>(6.0, 16.0);

// Adds `seed` to the sums for `pixel` with an inverse-square weight when it lies within `reach` and not much
// farther than the `nearest` seed distance, `share` of it. `blur` sums up the blurs as if all counted that is hidden at all, by
// light, and by area with those behind the focal plane negative.
// A focused seed continues sharp, so it adds a CoC of zero.
fn add_continuation_seed(pixel: vec2<i32>, seed: vec2<i32>, focused: bool, detour: f32, share: f32, reach: f32, nearest: f32, around: f32, sums: ptr<function, Continuation>, weight_sum: ptr<function, f32>, light_sum: ptr<function, f32>, blur: ptr<function, vec4<f32>>) {
    if (seed.x < 0) { return; }
    let distance = length(vec2<f32>(seed - pixel)) + detour;
    if (distance > reach) { return; }
    let fade = max(1.0 - smoothstep(BLEND_FADE_START * reach, reach, distance), BLEND_MIN_WEIGHT);
    let relative = 1.0 - smoothstep(1.0, BLEND_RELATIVE_REACH, distance / nearest);
    var weight = share * fade * relative / max(distance * distance, 1.0);
    if (weight <= 0.0) { return; }
    let seed_pixel = pixel_index(u32(seed.x), u32(seed.y));
    let in_front = focused && coc[seed_pixel] >= 0.0;
    let is_back = is_split(seed_pixel) && (!in_front || prepared[params.width * params.height * 12u + seed_pixel] == SPLIT_IN_FRONT);
    let hidden_coc = select(coc[seed_pixel], abs(prepared[seed_pixel * 12u + 9u]), is_back);
    // A surface that runs through the focal plane is not behind itself. Counted fully, a slat nearly in focus lit the dark space
    // farther behind it with its own colour.
    var shown = 1.0;
    if (hidden_coc < 0.0 && params.measured != 0u) { shown = beyond(hidden_coc, coc[pixel_index(u32(pixel.x), u32(pixel.y))]); }
    if (in_front) {
        let own = coc[pixel_index(u32(pixel.x), u32(pixel.y))];
        if (own <= hides_from(hidden_coc)) { return; }
        shown = hidden_share(hidden_coc, own);
    }
    var color = vec4<f32>(0.0);
    var seed_coc = 0.0;
    if (is_back) {
        let far_i = seed_pixel * 12u + 4u;
        color = vec4<f32>(prepared[far_i], prepared[far_i + 1u], prepared[far_i + 2u], prepared[far_i + 3u]);
        seed_coc = prepared[seed_pixel * 12u + 9u];
    } else {
        color = verge_color(strip_color(pixel, seed), coc[seed_pixel], vec2<f32>(seed), vec2<f32>(pixel - seed) / max(distance, 1.0), distance, coc[pixel_index(u32(pixel.x), u32(pixel.y))]);
        seed_coc = select(coc[seed_pixel], -coc[seed_pixel], in_front);
    }
    // A bright spot at the edge, such as a small lamp, lit up all that a wide front hides, for as long as it was among the nearest.
    // Where all that is near is as bright it stays as bright. Of a back in front of the focal plane only a few samples got past the
    // front: a bright one, as at the end of a chrome tube, fanned out behind it from the edge on.
    if (params.measured != 0u) {
        let held = select(smoothstep(BRIGHT_DEPTH.x, BRIGHT_DEPTH.y, nearest), 1.0, in_front && is_back);
        weight /= 1.0 + held * brightest(color) / (AROUND_WHITE * around);
    }
    // Light keeps the blur of the surface that it comes from: by area alone, a bright pane beside the sky took on half of
    // the sky's blur and glowed into it.
    let light = shown * weight * color_light(color, around);
    *blur += weight * vec4<f32>(color_light(color, around) * vec2<f32>(abs(seed_coc), 1.0), select(-1.0, 1.0, in_front) * abs(seed_coc), 1.0);
    weight *= shown;
    (*sums).color += weight * color;
    (*sums).coc += light * seed_coc;
    *light_sum += light;
    *weight_sum += weight;
}

// How far behind a pixel in front of the focal plane another surface continues, in pixels: a multiple of the pixel's
// CoC, a multiple of the other surface's and a margin. Their blur shows nothing from further away, and a continuation
// that faded out there left see-through colour beside the edges of a nearly sharp surface.
const REVEALED_REACH: f32 = 4.0;
const REVEALED_BEHIND: f32 = 2.0;
const REVEALED_MARGIN: f32 = 8.0;

// Pixels on each side in which the two ends of a surface that a foreground crosses are looked for, at most, and as a
// multiple of the distance to the nearest visible pixel.
const BRIDGE_MAX_REACH: f32 = 24.0;
const BRIDGE_RELATIVE_REACH: f32 = 4.0;
// Directions, over half a turn, in which they are looked for.
const BRIDGE_DIRECTIONS = array<vec2<f32>, 12>(
    vec2<f32>(1.00000, 0.00000), vec2<f32>(0.96593, 0.25882), vec2<f32>(0.86603, 0.50000),
    vec2<f32>(0.70711, 0.70711), vec2<f32>(0.50000, 0.86603), vec2<f32>(0.25882, 0.96593),
    vec2<f32>(0.00000, 1.00000), vec2<f32>(-0.25882, 0.96593), vec2<f32>(-0.50000, 0.86603),
    vec2<f32>(-0.70711, 0.70711), vec2<f32>(-0.86603, 0.50000), vec2<f32>(-0.96593, 0.25882),
);

// First pixel along `direction` from `pixel` that a foreground with a CoC of `own` can hide, and its distance; zero
// when there is none within `reach`. One pixel further in, clear of the antialiased edge.
fn visible_end(pixel: vec2<i32>, direction: vec2<f32>, own: f32, reach: f32) -> vec3<f32> {
    var inside = true;
    for (var step = 1.0; step <= reach; step += 1.0) {
        let position = pixel + vec2<i32>(round(direction * step));
        let other = coc_at(position, &inside);
        if (!inside) { return vec3<f32>(0.0); }
        if (own > hides_from(other)) {
            let deeper = pixel + vec2<i32>(round(direction * (step + 1.0)));
            let clear = coc_at(deeper, &inside);
            if (inside && own > hides_from(clear)) { return vec3<f32>(vec2<f32>(deeper), step + 1.0); }
        }
    }
    return vec3<f32>(0.0);
}

// `fill` with the surfaces that continue on both sides of the foreground at `pixel` joined behind it where they lie in
// front of what surrounds them: the nearest visible colour cut a thin rail wherever a wire crossed it.
fn bridged_continuation(pixel: vec2<i32>, nearest: f32, fill: Continuation) -> Continuation {
    let reach = nearest * BRIDGE_RELATIVE_REACH + 2.0;
    if (nearest > BRIDGE_MAX_REACH * 0.5) { return fill; }
    let own = coc[pixel_index(u32(pixel.x), u32(pixel.y))];
    var cocs = array<f32, 12>();
    var weights = array<f32, 12>();
    var colors = array<vec4<f32>, 12>();
    var front = -3.402823e+38;
    var back = 3.402823e+38;
    for (var k = 0; k < 12; k += 1) {
        let direction = BRIDGE_DIRECTIONS[k];
        let a = visible_end(pixel, direction, own, min(reach, BRIDGE_MAX_REACH));
        if (a.z <= 0.0) { continue; }
        let b = visible_end(pixel, -direction, own, min(reach, BRIDGE_MAX_REACH));
        if (b.z <= 0.0) { continue; }
        // In front of everything there, the edge of a bright rail just behind the focal plane filled all that a desk hides.
        let coc_a = signed_coc(pixel_index(u32(a.x), u32(a.y)));
        let coc_b = signed_coc(pixel_index(u32(b.x), u32(b.y)));
        back = min(back, min(coc_a, coc_b));
        let color_a = source_at(vec2<i32>(a.xy));
        let color_b = source_at(vec2<i32>(b.xy));
        let same_depth = 1.0 - smoothstep(0.25, 0.5 + 0.1 * abs(coc_a + coc_b), abs(coc_a - coc_b));
        let same_color = 1.0 - smoothstep(0.2, 0.6, length(color_a.xyz - color_b.xyz) / (max(length(color_a.xyz), length(color_b.xyz)) + 0.02));
        let length_total = a.z + b.z;
        weights[k] = same_depth * same_color;
        cocs[k] = mix(coc_a, coc_b, a.z / length_total);
        colors[k] = mix(color_a, color_b, a.z / length_total);
        if (weights[k] > 0.1) { front = max(front, cocs[k]); }
    }
    var sum = Continuation(vec4<f32>(0.0), 0.0);
    var weight_sum = 0.0;
    var match_best = 0.0;
    for (var k = 0; k < 12; k += 1) {
        let weight = weights[k] * (1.0 - smoothstep(0.25, 0.75, front - cocs[k]));
        if (weight <= 0.0) { continue; }
        sum.color += weight * colors[k];
        sum.coc += weight * -abs(cocs[k]);
        weight_sum += weight;
        match_best = max(match_best, weight);
    }
    if (weight_sum <= 0.0) { return fill; }
    let share = smoothstep(0.0, 0.5, match_best) * smoothstep(0.25, 1.0, front - back);
    return Continuation(mix(fill.color, sum.color / weight_sum, share), mix(fill.coc, sum.coc / weight_sum, share));
}

// Blur of what an open split pixel shows, as a part of the blur in front of it, from which its colour counts beside the
// focused seeds, and from which it counts fully.
const OPEN_BLUR: vec2<f32> = vec2<f32>(0.5, 1.0);
// The same for how many times as far away the nearest focused seed is.
const OPEN_ALONE: vec2<f32> = vec2<f32>(1.5, 3.0);

// How much the far `seed` counts beside the `focused` one behind `position`, a pixel with a CoC of `own`. Focused seeds hold the far
// surfaces too, but not the pixels split so that they show nearly all of their back past a front that lies before the focal plane.
// Behind the wires of a mesh there is nothing else, and the lamps there got black holes. A back of little blur fades out,
// because it is no far seed any more once it passes through the focal plane: what a desk hides jumped there.
fn open_share(position: vec2<i32>, seed: vec2<i32>, focused: vec2<i32>, detours: vec2<f32>, own: f32) -> f32 {
    if (seed.x < 0) { return 0.0; }
    let seed_pixel = pixel_index(u32(seed.x), u32(seed.y));
    if (focused.x < 0) { return 1.0; }
    if (!is_split(seed_pixel) || !foreground(signed_coc(seed_pixel))) { return far_alone(coc[seed_pixel]); }
    let farther = (length(vec2<f32>(focused - position)) + detours.y) / (length(vec2<f32>(seed - position)) + detours.x + 1.0);
    let alone = smoothstep(OPEN_ALONE.x, OPEN_ALONE.y, farther);
    // One that has passed through the focal plane counts by its distance alone, as it did right before: with its blur it is a
    // focused seed by itself.
    if (prepared[params.width * params.height * 12u + seed_pixel] == SPLIT_IN_FRONT) { return alone; }
    let blurred = smoothstep(OPEN_BLUR.x * own, OPEN_BLUR.y * own, abs(prepared[seed_pixel * 12u + 9u]));
    return max(max(blurred, far_alone(prepared[seed_pixel * 12u + 9u])), alone);
}

// Continuation behind a foreground `pixel`, blended from the seeds that it and its neighbours at
// `ring` pixels found, far and, with `use_focus`, exactly focused. Copying only the nearest seed
// drew its Voronoi cells as hard blocks, sharp where the seed is focused, under a blurred foreground.
fn blended_continuation(pixel: vec2<i32>, ring: f32, use_focus: bool, far_reach: f32, focus_reach: f32, around: f32, blur: ptr<function, vec2<f32>>) -> Continuation {
    var sums = Continuation(vec4<f32>(0.0), 0.0);
    var weight_sum = 0.0;
    var light_sum = 0.0;
    var blurs = vec4<f32>(0.0);
    var turn = vec2<f32>(1.0, 0.0);
    let own = coc[pixel_index(u32(pixel.x), u32(pixel.y))];
    for (var k = 0; k <= BLEND_TAPS; k += 1) {
        var position = pixel;
        if (k > 0) {
            // Evenly over the disc, by the golden angle: a ring of eight drew a thin surface that ends at the
            // silhouette as a fan of eight rays.
            turn = golden_turn(turn);
            let distance = ring * BLEND_SPREAD * sqrt((f32(k) - 0.5) / f32(BLEND_TAPS));
            position = pixel + vec2<i32>(round(turn * distance));
        }
        let packed_far = packed_seed_at(position, false);
        let packed_focused = packed_seed_at(position, true);
        let far = unpack_seed(packed_far);
        let focused = unpack_seed(packed_focused);
        let far_detour = seed_detour(packed_far, far, false);
        let detour = seed_detour(packed_focused, focused, true);
        let far_share = select(1.0, open_share(position, far, focused, vec2<f32>(far_detour, detour), own), use_focus);
        if (far_share > 0.0) { add_continuation_seed(pixel, far, false, far_detour, far_share, far_reach, ring, around, &sums, &weight_sum, &light_sum, &blurs); }
        var focus_share = 1.0;
        if (focused.x >= 0) {
            let focused_pixel = pixel_index(u32(focused.x), u32(focused.y));
            focus_share = focused_share(signed_coc(focused_pixel));
        }
        if (use_focus && focus_share > 0.0) { add_continuation_seed(pixel, focused, true, detour, focus_share, focus_reach, ring, around, &sums, &weight_sum, &light_sum, &blurs); }
    }
    if (weight_sum <= 0.0) { return sums; }
    *blur = blurs.xz / blurs.yw;
    return Continuation(sums.color / weight_sum, sums.coc / light_sum);
}

// Directions in which the visible side of the edge is read for a hidden pixel, 9 degrees apart, over half a turn. They are
// the same for every pixel, so that a line continues evenly.
const LINE_DIRECTIONS: i32 = 20;
const LINE_TURNS = array<vec2<f32>, 20>(
    vec2<f32>(1.00000, 0.00000), vec2<f32>(0.98769, 0.15643), vec2<f32>(0.95106, 0.30902),
    vec2<f32>(0.89101, 0.45399), vec2<f32>(0.80902, 0.58779), vec2<f32>(0.70711, 0.70711),
    vec2<f32>(0.58779, 0.80902), vec2<f32>(0.45399, 0.89101), vec2<f32>(0.30902, 0.95106),
    vec2<f32>(0.15643, 0.98769), vec2<f32>(0.00000, 1.00000), vec2<f32>(-0.15643, 0.98769),
    vec2<f32>(-0.30902, 0.95106), vec2<f32>(-0.45399, 0.89101), vec2<f32>(-0.58779, 0.80902),
    vec2<f32>(-0.70711, 0.70711), vec2<f32>(-0.80902, 0.58779), vec2<f32>(-0.89101, 0.45399),
    vec2<f32>(-0.95106, 0.30902), vec2<f32>(-0.98769, 0.15643),
);
// How far a direction may be off the line that the picture shows where it leads, as the part across, and still count for it.
const LINE_OFF: f32 = 0.16;
// Agreement of the directions on a line from which it is continued as one, and from which it is entirely. Below that, the
// even directions are averaged.
const LINE_UNSURE: f32 = 0.1;
const LINE_SURE: f32 = 0.4;
// Third of the angle between two directions.
const LINE_GAP: f32 = 0.052;
// Part of the pixels along a direction that has to be visible to tell anything, and from which all is told. Between the
// wires of a fence any bright bit would pass for a line.
const LINE_COVERED: f32 = 0.5;
const LINE_SEEN: f32 = 0.9;
// Distance along a direction to where the visible side starts, as a multiple of that to the nearest visible pixel, from which
// it counts less, and from which not at all.
const LINE_SLANTED: f32 = 2.2;
const LINE_PAST: f32 = 3.3;
// Distance from the edge, in pixels, from which lines are continued less, and from which not at all.
const LINE_NEAR: f32 = 24.0;
const LINE_FAR: f32 = 36.0;
// The same for where a line is lost among the even directions: the error of its direction grows with the distance.
const LINE_CLEAR: f32 = 22.0;
const LINE_LOST: f32 = 34.0;
// The same for the blur radius of what continues: its own blur hides how it was continued.
const LINE_SHARP: f32 = 4.0;
const LINE_BLURRED: f32 = 10.0;
// Pixels of blur by which all around the end of a line may lie behind it, by area, from which it fades out, and from which it is
// not continued. What is so far behind is another surface: a mark at the edge of a plank does not run on over what lies past it.
// A difference, as a focus pull hardly changes it: with a ratio, the leg of a chair lost its end while it passed through focus.
const LINE_OTHER: vec2<f32> = vec2<f32>(8.0, 14.0);
// Half the edge in pixels of the window in which the direction of the picture is measured, and how far past the edge its middle
// lies. Hidden pixels beside each other look at nearly the same window and so agree on the line and its direction: each
// choosing the best of the fixed directions for itself drew a line as a row of dots.
const LINE_WINDOW: i32 = 3;
const LINE_DEPTH: f32 = 4.5;
// Squared step in colour from pixel to pixel that counts as none.
const LINE_EVEN: f32 = 0.0005;
// Squared difference along a direction from which what is read there counts less, and the pixels that are compared.
const LINE_BROKEN: f32 = 0.01;
const LINE_ALONG: i32 = 4;
const LINE_ALONG_SPACING: f32 = 3.0;
// Pixels along a line whose colours are averaged, and how far apart they are.
const LINE_SAMPLES: i32 = 3;
const LINE_SPACING: f32 = 2.0;
// Width of the foreground in pixels up to which nothing is continued as a line, and from which all of it is. The two
// ends of a line behind a narrow foreground are joined by `bridged_continuation`.
const LINE_THIN: f32 = 10.0;
const LINE_WIDE: f32 = 18.0;
// Squared difference in colour along the edge, up to which the edge is even, and from which it is not.
const LINE_LEAST: f32 = 0.004;
const LINE_MOST: f32 = 0.02;

// Colour in which a highlight counts little more than `white`.
fn toned(color: vec4<f32>, white: f32) -> vec3<f32> { return max(color.rgb, vec3<f32>(0.0)) / (white + brightest(color)); }

// Whether a line can run on in the back of `pixel`. Behind an edge with nothing behind it there is none, and the edge stays what
// shows there: with the blur of the empty space instead, a window frame beside it glowed as soon as the focus had passed the edge.
fn shows_back(pixel: u32) -> bool { return is_split(pixel) && prepared[pixel * 12u + 7u] > 0.0; }

// Colour and CoC at `position`, between the four pixels around it that a foreground with a CoC of `own` can hide. One of
// them has to be.
fn line_surface(position: vec2<f32>, own: f32) -> Continuation {
    let first = floor(position);
    let part = position - first;
    var sum = Continuation(vec4<f32>(0.0), 0.0);
    var weight_sum = 0.0;
    for (var corner = 0; corner < 4; corner += 1) {
        let offset = vec2<i32>(corner & 1, corner >> 1u);
        let at = vec2<i32>(first) + offset;
        var inside = true;
        let found = coc_at(at, &inside);
        if (!inside || own <= hides_from(found)) { continue; }
        let share = select(1.0 - part, part, offset == vec2<i32>(1));
        let weight = max(share.x * share.y, 1e-4);
        let pixel = pixel_index(u32(at.x), u32(at.y));
        if (shows_back(pixel)) {
            let far_i = pixel * 12u + 4u;
            sum.color += weight * vec4<f32>(prepared[far_i], prepared[far_i + 1u], prepared[far_i + 2u], prepared[far_i + 3u]);
            sum.coc += weight * prepared[pixel * 12u + 9u];
        } else {
            sum.color += weight * source_at(at);
            sum.coc += weight * -abs(found);
        }
        weight_sum += weight;
    }
    return Continuation(sum.color / weight_sum, sum.coc / weight_sum);
}

// CoC of what a foreground can hide at `position`, negative behind the focal plane.
fn line_coc(position: vec2<f32>) -> f32 {
    var inside = true;
    let at = vec2<i32>(round(position));
    let found = coc_at(at, &inside);
    if (!inside) { return 0.0; }
    let pixel = pixel_index(u32(at.x), u32(at.y));
    if (!shows_back(pixel)) { return found; }
    let is_near = prepared[params.width * params.height * 12u + pixel] == SPLIT_IN_FRONT;
    return select(-1.0, 1.0, is_near) * abs(prepared[pixel * 12u + 9u]);
}

// Where the visible side starts from `pixel` along `direction`, `nearest` away or further, or -1 when it does not. Looked for
// step by step: taken from the direction of the nearest visible pixel, it jumped wherever the edge is jagged, and cut lines.
fn line_end(pixel: vec2<i32>, direction: vec2<f32>, nearest: f32, own: f32) -> vec2<f32> {
    let stride = max(nearest * 0.125, 1.0);
    var hidden = max(nearest - 2.0, 0.0);
    var inside = true;
    for (var distance = hidden + stride; distance <= nearest * LINE_PAST + 1.0; distance += stride) {
        let found = coc_at(vec2<i32>(round(vec2<f32>(pixel) + direction * distance)), &inside);
        if (!inside) { break; }
        if (own <= hides_from(found)) {
            hidden = distance;
            continue;
        }
        var visible = distance;
        for (var halving = stride; halving > 0.5; halving *= 0.5) {
            let middle = 0.5 * (hidden + visible);
            let between = coc_at(vec2<i32>(round(vec2<f32>(pixel) + direction * middle)), &inside);
            if (own > hides_from(between)) { visible = middle; } else { hidden = middle; }
        }
        return vec2<f32>(pixel) + direction * visible;
    }
    return vec2<f32>(-1.0);
}

// Direction of the picture around `center` that a foreground with a CoC of `own` can hide: the squared steps in colour
// across the columns, across the rows and their product, and in w the part of the window that is visible.
fn line_steps(center: vec2<f32>, own: f32, white: f32) -> vec4<f32> {
    let first = vec2<i32>(floor(center)) - vec2<i32>(LINE_WINDOW + 1);
    var above = array<vec4<f32>, 10>();
    var middle = array<vec4<f32>, 10>();
    var steps = vec4<f32>(0.0);
    var weight_sum = 0.0;
    for (var y = 0; y <= 2 * LINE_WINDOW + 3; y += 1) {
        var before = vec4<f32>(0.0);
        var older = vec4<f32>(0.0);
        for (var x = 0; x <= 2 * LINE_WINDOW + 3; x += 1) {
            let at = first + vec2<i32>(x, y);
            var inside = true;
            let found = coc_at(at, &inside);
            var here = vec4<f32>(0.0);
            if (inside && own > hides_from(found)) { here = vec4<f32>(toned(source_at(at), white), 1.0); }
            // Between the neighbours on both sides of the pixel up and to the left: from one pixel to the next, the stairs of
            // a line without soft edges have no direction, and over blocks of pixels a thin line fades.
            if (x > 1 && y > 1) {
                let offset = (vec2<f32>(at - vec2<i32>(1)) - center) / (f32(LINE_WINDOW) + 1.5);
                let falloff = max(1.0 - dot(offset, offset), 0.0);
                let weight = falloff * falloff;
                let visible = middle[x - 1].w;
                weight_sum += weight;
                steps.w += weight * visible;
                if (visible * middle[x].w * middle[x - 2].w * before.w * above[x - 1].w > 0.0) {
                    let across = 0.5 * (middle[x].rgb - middle[x - 2].rgb);
                    let down = 0.5 * (before.rgb - above[x - 1].rgb);
                    steps += weight * vec4<f32>(dot(across, across), dot(down, down), dot(across, down), 0.0);
                }
            }
            // This row is stored behind what still reads the rows before it.
            if (x > 1) {
                above[x - 2] = middle[x - 2];
                middle[x - 2] = older;
            }
            older = before;
            before = here;
        }
        above[2 * LINE_WINDOW + 2] = middle[2 * LINE_WINDOW + 2];
        middle[2 * LINE_WINDOW + 2] = older;
        above[2 * LINE_WINDOW + 3] = middle[2 * LINE_WINDOW + 3];
        middle[2 * LINE_WINDOW + 3] = before;
    }
    return steps / weight_sum;
}

// Weight of `color` in an average: a very bright one that hardly counts would still show as a speck.
fn line_calm(color: vec4<f32>, white: f32) -> f32 { return white / (white + brightest(color)); }

// `one` with the part `share` of `other`. Light keeps the blur of the surface that it comes from: by area alone, the end of a
// bright leg took on the blur of the dark floor beside it and broke off.
fn mixed_light(one: Continuation, other: Continuation, share: f32, around: f32) -> Continuation {
    let light = vec2<f32>(1.0 - share, share) * vec2<f32>(color_light(one.color, around), color_light(other.color, around));
    return Continuation(mix(one.color, other.color, share), (light.x * one.coc + light.y * other.coc) / (light.x + light.y));
}

// `fill` with the lines that end at the edge of the foreground, such as the leg of a chair, continued behind it in their
// own direction. The nearest colours alone drew a line as several rays. `blur` is that of all that is hidden there: the
// blur of the nearest surface changes from one pixel to the next, and that of `fill` with what only just counts as hidden.
// Going by those cut lines off and left bright posts. Its second value is that by area alone.
fn lined_continuation(pixel: vec2<i32>, seed: vec2<i32>, fill: Continuation, blurs: vec2<f32>, around: f32) -> Continuation {
    let blur = blurs.x;
    let white = AROUND_WHITE * around;
    let own = coc[pixel_index(u32(pixel.x), u32(pixel.y))];
    let outward = vec2<f32>(seed - pixel);
    let nearest = length(outward);
    if (nearest < 1.0 || nearest >= min(LINE_FAR, own + 4.0)) { return fill; }
    var in_frame = true;
    if (own <= 0.5 || blur >= LINE_BLURRED) { return fill; }
    let ahead = outward / nearest;
    var width = nearest;
    for (var step = 1.0; width < LINE_WIDE; step += 1.0) {
        let found = coc_at(pixel - vec2<i32>(round(ahead * step)), &in_frame);
        if (in_frame && own > hides_from(found)) { break; }
        width = nearest + step;
    }
    let wide = smoothstep(LINE_THIN, LINE_WIDE, width);
    if (wide <= 0.0) { return fill; }
    var ends = array<vec2<f32>, 20>();
    var low = vec3<f32>(1.0);
    var high = vec3<f32>(0.0);
    for (var k = 0; k < LINE_DIRECTIONS; k += 1) {
        let turn = LINE_TURNS[k];
        ends[k] = line_end(pixel, select(-turn, turn, dot(turn, ahead) >= 0.0), nearest, own);
        if (ends[k].x < 0.0) { continue; }
        // Between this direction and the next ones as well, or a thin line slips through.
        let gap = vec2<f32>(-turn.y, turn.x) * length(ends[k] - vec2<f32>(pixel)) * LINE_GAP;
        for (var side = -1.0; side <= 1.0; side += 1.0) {
            let at = vec2<i32>(round(ends[k] + gap * side));
            let found = coc_at(at, &in_frame);
            if (!in_frame || own <= hides_from(found)) { continue; }
            let tone = toned(source_at(at), white);
            low = min(low, tone);
            high = max(high, tone);
        }
    }
    let uneven = smoothstep(LINE_LEAST, LINE_MOST, dot(high - low, high - low));
    if (uneven <= 0.0) { return fill; }
    // The average of the even directions, and that of the lines.
    var even = Continuation(vec4<f32>(0.0), 0.0);
    var even_sum = 0.0;
    // The CoC of both, negative behind the focal plane.
    var signed_cocs = vec2<f32>(0.0);
    var sum = Continuation(vec4<f32>(0.0), 0.0);
    var weight_sum = 0.0;
    var agreement = 0.0;
    var runs = vec2<f32>(0.0);
    var runs_sum = 0.0;
    var clearest = vec2<f32>(0.0);
    for (var k = 0; k < LINE_DIRECTIONS; k += 1) {
        let end = ends[k];
        if (end.x < 0.0) { continue; }
        let direction = select(-LINE_TURNS[k], LINE_TURNS[k], dot(LINE_TURNS[k], ahead) >= 0.0);
        let distance = length(end - vec2<f32>(pixel)) / nearest;
        // So far off to the side a line has no say, whatever its direction.
        var steps = vec4<f32>(0.0);
        if (distance < LINE_PAST) { steps = line_steps(end + direction * LINE_DEPTH, own, white); }
        let clear = smoothstep(LINE_COVERED, LINE_SEEN, steps.w) * (1.0 - smoothstep(LINE_SLANTED, LINE_PAST, distance));
        clearest += vec2<f32>(clear, 1.0);
        let surface = line_surface(end, own);
        // Strength and direction of the steps: across a line they are large, along it there are none.
        let half_difference = 0.5 * (steps.x - steps.y);
        let spread = sqrt(half_difference * half_difference + steps.z * steps.z);
        let coherence = clear * 2.0 * spread / (steps.x + steps.y + LINE_EVEN);
        var line = vec2<f32>(-steps.z, spread + half_difference);
        if (half_difference < 0.0) { line = vec2<f32>(half_difference - spread, steps.z); }
        line /= max(length(line), 1e-12);
        line = select(-line, line, dot(line, ahead) >= 0.0);
        let off = (line.x * direction.y - line.y * direction.x) / LINE_OFF;
        var near_line = max(1.0 - 0.25 * off * off, 0.0);
        near_line *= near_line;
        near_line *= near_line;
        // Where two lines cross, the direction lies between them and belongs to neither; the steps are less alike there.
        let single = coherence * coherence;
        let weight = single * single * near_line;
        runs += weight * weight * line;
        runs_sum += weight * weight;
        agreement += weight;
        // The end of a line that leads elsewhere says nothing here; its colour fanned out from there.
        let elsewhere = max(1.0 - coherence * coherence * (1.0 - near_line), 0.01);
        let tone = toned(surface.color, white);
        var along = 0.0;
        for (var step = 1; step <= LINE_ALONG; step += 1) {
            let at = vec2<i32>(round(end + direction * (f32(step) * LINE_ALONG_SPACING)));
            var inside = true;
            let found = coc_at(at, &inside);
            if (!inside || own <= hides_from(found)) { continue; }
            let change = toned(source_at(at), white) - tone;
            along += dot(change, change) / f32(LINE_ALONG);
        }
        let calm = LINE_BROKEN / (along + LINE_BROKEN);
        let evenness = line_calm(surface.color, white) * max(clear, 0.01) * calm * calm * elsewhere * elsewhere / (distance * distance);
        even.color += evenness * verge_color(surface.color, surface.coc, end, -direction, distance * nearest, own);
        even.coc += evenness * surface.coc;
        signed_cocs.x += evenness * line_coc(end);
        even_sum += evenness;
    }
    if (runs_sum > 1e-6) {
        let line = runs / max(length(runs), 1e-12);
        // One pixel further in, clear of the antialiased edge.
        let start = line_end(pixel, line, nearest, own) + line;
        for (var step = 0; step < LINE_SAMPLES; step += 1) {
            let position = start + line * (f32(step) * LINE_SPACING);
            var inside = true;
            let found = coc_at(vec2<i32>(round(position)), &inside);
            if (start.x < 0.0 || !inside || own <= hides_from(found)) { continue; }
            let read = line_surface(position, own);
            let part = line_calm(read.color, white);
            sum.color += part * read.color;
            sum.coc += part * read.coc;
            signed_cocs.y += part * line_coc(position);
            weight_sum += part;
        }
    }
    if (even_sum <= 0.0) { return fill; }
    var lined = Continuation(even.color / even_sum, even.coc / even_sum);
    var lined_coc = signed_cocs.x / even_sum;
    if (weight_sum > 0.0) {
        let sure = smoothstep(LINE_UNSURE, LINE_SURE, agreement) * (1.0 - smoothstep(LINE_CLEAR, LINE_LOST, nearest));
        lined = Continuation(mix(lined.color, sum.color / weight_sum, sure), mix(lined.coc, sum.coc / weight_sum, sure));
        lined_coc = mix(lined_coc, signed_cocs.y / weight_sum, sure);
    }
    let open = smoothstep(0.2, 0.6, clearest.x / clearest.y);
    let other = smoothstep(LINE_OTHER.x, LINE_OTHER.y, lined_coc - blurs.y);
    let share = (1.0 - other) * open * uneven * wide * (1.0 - smoothstep(LINE_NEAR, LINE_FAR, nearest)) * (1.0 - smoothstep(LINE_SHARP, LINE_BLURRED, blur));
    return mixed_light(fill, lined, share, around);
}

// Directions over a full turn in which a hidden pixel looks for what shows around the foreground.
const SPAN_ENDS: i32 = 80;
// Cosine and sine of the angle between two of them, and of half of it.
const SPAN_TURN: vec2<f32> = vec2<f32>(0.99691733, 0.07845910);
const SPAN_HALF_TURN: vec2<f32> = vec2<f32>(0.99922904, 0.03925982);
// Pixels between the looks for a visible side, and the farthest that it is looked for.
const SPAN_STRIDE: f32 = 4.0;
const SPAN_REACH: f32 = 160.0;
// Width of the foreground in pixels from which its two sides are joined less, and from which not at all.
const SPAN_NARROW: f32 = 60.0;
const SPAN_BROAD: f32 = 80.0;
// Blur radius of what is joined, from which it is less, and from twice that not at all: its own blur hides how it continues. Behind a
// foreground that is blurred far more it goes on as far as a part of that blur. The nearest colours took over there, and the edge of a
// ruler got a dent in a focus pull. The same limit for all put a notch into a lamp far behind the rim of a clock nearly in focus.
const SPAN_SHARP: f32 = 10.0;
const SPAN_SHARP_PART: f32 = 0.4;
// Turns the join on.
const SPAN_JOINS: bool = true;
// Pixels of blur from which something lies in front of a surface or behind it.
const SPAN_OFF: f32 = 0.4;
// Step in the depth, in pixels of blur, from which there are two surfaces, and from which there surely are.
const SPAN_STEP: f32 = 0.5;
const SPAN_STEPPED: f32 = 0.7;
// Difference in colour between the two sides, as a part of their brightness, from which they are joined although their depth
// shows no step, and from which they surely are: continued each on its own, they would meet in a hard seam.
const SPAN_SEAM: f32 = 0.3;
const SPAN_SEAMED: f32 = 0.8;
// Places along the foreground from which both sides are looked at, and the pixels between them.
const SPAN_PLACES: i32 = 61;
const SPAN_SPACING: f32 = 8.0;
// Part of what shows on both sides that has to belong to two flat surfaces for the edge to count, and from which it fully does.
const SPAN_PLANE: vec2<f32> = vec2<f32>(0.85, 0.95);
// Part of it that has to lie on the right side of the edge, and from which it fully counts.
const SPAN_FIT: f32 = 0.78;
const SPAN_FITTED: f32 = 0.9;
// How much what is only guessed counts, and the part of the width of the foreground over which it comes in from
// each side: beside a visible side, the picture has to go on as it shows there.
const SPAN_FALLBACK: f32 = 1.0;
const SPAN_BORDER: vec2<f32> = vec2<f32>(0.2, 0.5);
// Pixels beside a visible side over which what is joined comes in: a line that runs nearly along the foreground met it in a step.
const SPAN_MEET: f32 = 6.0;
// Pixels of blur by which a visible pixel may be off the flat surface that it belongs to.
const SPAN_FLAT: f32 = 0.1;
// Places over which the slope along a side is taken, how many places of each side are paired to find the surface that goes on behind
// the foreground, how far apart those are, and the times that it is then fitted to all that belongs to it.
const SPAN_RUN: i32 = 9;
const SPAN_PAIRS: i32 = 10; // at most 10, see `span_edges`
const SPAN_PAIRED: i32 = 6;
const SPAN_ROUNDS: i32 = 3;
// Times that an edge is looked at, and pixels from one look to one beside it.
const SPAN_LOOKS: i32 = 3;
const SPAN_ASIDE: f32 = 90.0;
// How far a place may be off the two surfaces, as a part of the height between them.
const SPAN_NEAR: vec2<f32> = vec2<f32>(0.15, 0.3);
// Height of the edge between the two surfaces, as a part of the step: a surface ends where it turns down, and the slope below is
// already as dark as what lies there.
const SPAN_TOP: f32 = 0.85;
// Pixels between the two colours that are averaged on each side.
const SPAN_SAMPLE: f32 = 2.0;
// How soft everything is that is joined behind a foreground: turn it up for a calmer picture, 1 is the usual.
const SPAN_SOFTNESS: f32 = 1.0;
// Blur added for each pixel to the nearest visible side where the edge is known, and where it is not. What is guessed must not
// draw the eye.
const SPAN_SOFT: f32 = 0.08;
const SPAN_UNSURE: f32 = 0.5;
// Half the width of the edge, for each pixel to the nearest visible side.
const SPAN_EDGE: f32 = 0.2;

// Distance from `pixel` along `direction` to what a foreground with a CoC of `own` can hide, clear of the antialiased edge, or
// -1 when there is nothing within `reach`.
fn span_end(pixel: vec2<f32>, direction: vec2<f32>, own: f32, reach: f32) -> f32 {
    var inside = true;
    for (var distance = SPAN_STRIDE; distance <= reach; distance += SPAN_STRIDE) {
        let found = coc_at(vec2<i32>(round(pixel + direction * distance)), &inside);
        if (!inside) { return -1.0; }
        if (own <= hides_from(found)) { continue; }
        var visible = distance;
        var hidden = distance - SPAN_STRIDE;
        for (var halving = SPAN_STRIDE; halving > 0.5; halving *= 0.5) {
            let middle = 0.5 * (hidden + visible);
            if (own > hides_from(coc_at(vec2<i32>(round(pixel + direction * middle)), &inside))) { visible = middle; } else { hidden = middle; }
        }
        // An end that is hidden again there is a speck.
        if (own <= hides_from(coc_at(vec2<i32>(round(pixel + direction * (visible + 1.5))), &inside)) || !inside) { continue; }
        return visible + 1.5;
    }
    return -1.0;
}

// Colour at `position`, which a foreground with a CoC of `own` can hide, averaged with that a little further along `direction`.
fn span_color(position: vec2<f32>, direction: vec2<f32>, own: f32) -> vec4<f32> {
    let color = line_surface(position, own).color;
    let further = position + direction * SPAN_SAMPLE;
    var inside = true;
    let found = coc_at(vec2<i32>(round(further)), &inside);
    if (!inside || own <= hides_from(found)) { return color; }
    return 0.5 * (color + line_surface(further, own).color);
}

fn span_brightness(color: vec4<f32>) -> f32 { return max(color.r, max(color.g, color.b)); }

// Flat surface through a visible pixel: its CoC there and the slope of it.
struct SpanPlane { position: vec2<f32>, coc: f32, slope: vec2<f32> };

fn span_turned(direction: vec2<f32>, turn: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(direction.x * turn.x - direction.y * turn.y, direction.x * turn.y + direction.y * turn.x);
}

// Distance of `position` from the line through an edge on both sides, positive on the side of it that `ahead` points to.
fn span_beside(position: vec2<f32>, first: vec2<f32>, second: vec2<f32>, ahead: vec2<f32>) -> f32 {
    let along = first - second;
    let normal = vec2<f32>(-along.y, along.x) / max(length(along), 1e-3);
    return dot(position - second, normal) * select(-1.0, 1.0, dot(normal, ahead) >= 0.0);
}

// The edges of a surface that shows on both sides of a foreground, seen from inside it.
struct SpanEdges {
    // Where the surface in front begins and ends along the foreground, on the side that `outward` points to (0) and on the other
    // one (1), and how many times it does.
    starts: array<vec2<f32>, 2>,
    stops: array<vec2<f32>, 2>,
    counts: vec4<f32>,
    // Pixels of blur between the two surfaces.
    step: f32,
    // How far they can be trusted, 0 to 1.
    trust: f32,
};

// Distance of `position` from the edges, positive where the surface in front lies.
fn span_off(edges: SpanEdges, along: vec2<f32>, has_start: bool, has_stop: bool, position: vec2<f32>) -> f32 {
    var off = 1e3;
    if (has_start) { off = min(off, span_beside(position, edges.starts[0], edges.starts[1], along)); }
    if (has_stop) { off = min(off, span_beside(position, edges.stops[0], edges.stops[1], -along)); }
    return off;
}

// Direction along a foreground at `center` inside it, from where its two sides run, near `guess`. The direction to the nearest
// visible pixel is some degrees off, which leaves a slim foreground long before its reach.
fn span_along(center: vec2<f32>, guess: vec2<f32>, own: f32) -> vec2<f32> {
    var along = guess;
    for (var reach = 24.0; reach < 100.0; reach *= 3.0) {
        let outward = vec2<f32>(along.y, -along.x);
        var chord = vec2<f32>(0.0);
        for (var side = -1.0; side <= 1.0; side += 2.0) {
            var ends = array<vec2<f32>, 2>();
            var is_found = true;
            for (var way = 0; way < 2; way += 1) {
                let place = center + along * (f32(2 * way - 1) * reach);
                var inside = true;
                let covered = coc_at(vec2<i32>(round(place)), &inside);
                if (!inside || own > hides_from(covered)) { is_found = false; break; }
                let distance = span_end(place, outward * side, own, SPAN_BROAD);
                if (distance < 0.0 || distance > SPAN_BROAD) { is_found = false; break; }
                ends[way] = place + outward * (side * distance);
            }
            if (is_found) { chord += ends[1] - ends[0]; }
        }
        if (length(chord) < 1.0) { break; }
        along = chord / length(chord);
    }
    return along;
}

// What shows where the line along `direction` from `pixel` leaves the foreground, and how much it counts: less the farther it is.
struct SpanEnd { surface: Continuation, weight: f32 };

fn span_carried(pixel: vec2<f32>, direction: vec2<f32>, own: f32) -> SpanEnd {
    var carried = SpanEnd(Continuation(vec4<f32>(0.0), 0.0), 0.0);
    let distance = span_end(pixel, direction, own, SPAN_REACH);
    if (distance < 0.0) { return carried; }
    let across = vec2<f32>(-direction.y, direction.x);
    var count = 0.0;
    // Averaged along the edge, where nothing changes, and little across it.
    for (var step = 0; step < 4; step += 1) {
        for (var side = -1; side <= 1; side += 1) {
            let position = round(pixel + direction * (distance + SPAN_SAMPLE * f32(step)) + across * (1.5 * f32(side)));
            var inside = true;
            let covered = coc_at(vec2<i32>(position), &inside);
            if (!inside || own <= hides_from(covered)) { continue; }
            carried.surface.color += line_surface(position, own).color;
            carried.surface.coc += signed_coc_at(vec2<i32>(position), &inside);
            count += 1.0;
        }
    }
    if (count <= 0.0) { return carried; }
    carried.surface.color /= count;
    carried.surface.coc /= count;
    carried.weight = 1.0 / distance - 1.0 / (SPAN_REACH + SPAN_STRIDE);
    return carried;
}

// How much something at a distance of `height` from a flat surface, in pixels of blur, belongs to it.
fn on_plane(height: f32) -> f32 { return 1.0 - clamp((abs(height) - SPAN_FLAT) / SPAN_FLAT, 0.0, 1.0); }

// The same for four at once.
fn on_planes(height: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(1.0) - clamp((abs(height) - vec4<f32>(SPAN_FLAT)) / SPAN_FLAT, vec4<f32>(0.0), vec4<f32>(1.0));
}

// Four flat surfaces through one place, and what shows on them: how much on each, and how far the rest lies above and below it,
// in all and in number.
struct SpanTally {
    slope_x: vec4<f32>,
    slope_y: vec4<f32>,
    // 1 where there is a surface.
    is_pair: vec4<f32>,
    shown: vec4<f32>,
    above: vec4<f32>,
    above_count: vec4<f32>,
    below: vec4<f32>,
    below_count: vec4<f32>,
};

// Counts a place that is `away` from the common one, with `rise` more blur.
fn span_count(tally: ptr<function, SpanTally>, away: vec2<f32>, rise: f32) {
    let height = vec4<f32>(rise) - ((*tally).slope_x * away.x + (*tally).slope_y * away.y);
    let above = select(vec4<f32>(0.0), vec4<f32>(1.0), height > vec4<f32>(SPAN_OFF));
    let below = select(vec4<f32>(0.0), vec4<f32>(1.0), height < vec4<f32>(-SPAN_OFF));
    (*tally).shown += on_planes(height);
    (*tally).above += above * min(height, vec4<f32>(4.0));
    (*tally).above_count += above;
    (*tally).below += below * max(height, vec4<f32>(-4.0));
    (*tally).below_count += below;
}

// How far the other surface lies from each, on the side with more places.
fn span_other(tally: ptr<function, SpanTally>) -> vec4<f32> {
    return select((*tally).below / max((*tally).below_count, vec4<f32>(1.0)), (*tally).above / max((*tally).above_count, vec4<f32>(1.0)), (*tally).above_count >= (*tally).below_count);
}

// Counts a place on the `other` surfaces.
fn span_count_other(tally: ptr<function, SpanTally>, other: vec4<f32>, away: vec2<f32>, rise: f32) {
    let height = vec4<f32>(rise) - ((*tally).slope_x * away.x + (*tally).slope_y * away.y);
    (*tally).shown += select(vec4<f32>(0.0), on_planes(height - other), (abs(height) > vec4<f32>(SPAN_OFF)) & (other != vec4<f32>(0.0)));
}

// Unpacks the position of a place, 1 more than its column and, from the 17th bit on, its row.
fn span_position(packed: u32) -> vec2<f32> { return vec2<f32>(f32((packed - 1u) & 0xffffu), f32((packed - 1u) >> 16u)); }

// `coc_at` for four places at once, of which only those that are `inside` count.
fn cocs_at(x: vec4<f32>, y: vec4<f32>, inside: ptr<function, vec4<bool>>) -> vec4<f32> {
    let columns = vec4<i32>(round(x));
    let rows = vec4<i32>(round(y));
    let is_inside = *inside & (columns >= vec4<i32>(0)) & (rows >= vec4<i32>(0)) & (columns < vec4<i32>(i32(params.width))) & (rows < vec4<i32>(i32(params.height)));
    *inside = is_inside;
    let index = select(vec4<u32>(0u), vec4<u32>(rows) * params.width + vec4<u32>(columns), is_inside);
    return vec4<f32>(coc[index.x], coc[index.y], coc[index.z], coc[index.w]);
}

// Which of four surfaces one with a CoC of `own` can hide, as in `hides_from`.
fn are_hidden(found: vec4<f32>, own: f32) -> vec4<bool> { return vec4<f32>(own) > 2.0 * found + vec4<f32>(0.5); }

// `span_end` for the four places at `x` and `y` at once, as far as `SPAN_BROAD`, of those that are `open`. Most of the time went
// into waiting for one read after the other; four of them take hardly longer than one.
fn span_ends(x: vec4<f32>, y: vec4<f32>, dx: vec4<f32>, dy: vec4<f32>, own: f32, open: vec4<bool>) -> vec4<f32> {
    var ends = vec4<f32>(-1.0);
    var walking = open;
    for (var distance = SPAN_STRIDE; distance <= SPAN_BROAD && any(walking); distance += SPAN_STRIDE) {
        let found = cocs_at(x + dx * distance, y + dy * distance, &walking);
        var seen = walking & are_hidden(found, own);
        if (!any(seen)) { continue; }
        var visible = vec4<f32>(distance);
        var hidden = vec4<f32>(distance - SPAN_STRIDE);
        for (var halving = SPAN_STRIDE; halving > 0.5; halving *= 0.5) {
            let middle = 0.5 * (hidden + visible);
            var inside = seen;
            let is_visible = are_hidden(cocs_at(x + dx * middle, y + dy * middle, &inside), own);
            visible = select(visible, middle, is_visible);
            hidden = select(middle, hidden, is_visible);
        }
        // An end that is hidden again there is a speck.
        let past = visible + vec4<f32>(1.5);
        let beyond_end = cocs_at(x + dx * past, y + dy * past, &seen);
        seen = seen & are_hidden(beyond_end, own);
        ends = select(ends, past, seen);
        walking = walking & !seen;
    }
    return ends;
}

// The surface that joins both sides. How it goes on across the foreground is not to be seen: one place of each side, on the
// same surface, would tell. Of all such pairs the one counts whose surface, with one other that runs along with it, explains
// most of what shows. A tilted plane that joins one surface on this side to another one on that side leaves the rest on both
// sides of it.
fn span_plane(positions: ptr<function, array<u32, 122>>, blurs: ptr<function, array<f32, 122>>, shown: ptr<function, array<u32, 122>>, shown_blurs: ptr<function, array<f32, 122>>, shown_count: i32, step: vec2<f32>, rise: f32, most: ptr<function, f32>) -> SpanPlane {
    var plane = SpanPlane(vec2<f32>(0.0), 0.0, vec2<f32>(0.0));
    var starts = array<i32, 10>();
    var start_count = 0;
    var ends = array<i32, 12>();
    var end_count = 0;
    for (var pair = 0; pair < SPAN_PAIRS; pair += 1) {
        let first = SPAN_PAIRED / 2 + pair * SPAN_PAIRED;
        if ((*positions)[first] != 0u) { starts[start_count] = first; start_count += 1; }
        if ((*positions)[SPAN_PLACES + first] != 0u) { ends[end_count] = SPAN_PLACES + first; end_count += 1; }
    }
    // Four pairs with the same first place at once: every other place is then read once for all of them.
    let fours = (end_count + 3) / 4;
    for (var four = 0; four < start_count * fours; four += 1) {
        let first = starts[four / fours];
        let origin = span_position((*positions)[first]);
        let blur = (*blurs)[first];
        var tally = SpanTally(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
        for (var end = 0; end < 4; end += 1) {
            let at = 4 * (four % fours) + end;
            if (at >= end_count) { break; }
            let second = ends[at];
            let over = span_position((*positions)[second]) - origin;
            let area = step.x * over.y - step.y * over.x;
            if (abs(area) < 1.0) { continue; }
            let gain = (*blurs)[second] - blur;
            let slope = vec2<f32>(rise * over.y - step.y * gain, step.x * gain - rise * over.x) / area;
            tally.slope_x[end] = slope.x;
            tally.slope_y[end] = slope.y;
            tally.is_pair[end] = 1.0;
        }
        for (var k = 0; k < shown_count; k += 1) { span_count(&tally, span_position((*shown)[k]) - origin, (*shown_blurs)[k] - blur); }
        let other = span_other(&tally);
        for (var k = 0; k < shown_count; k += 1) { span_count_other(&tally, other, span_position((*shown)[k]) - origin, (*shown_blurs)[k] - blur); }
        // The first of the best ones.
        let explained = tally.shown * tally.is_pair;
        for (var end = 0; end < 4; end += 1) {
            if (explained[end] > *most) { *most = explained[end]; plane = SpanPlane(origin, blur, vec2<f32>(tally.slope_x[end], tally.slope_y[end])); }
        }
    }
    return plane;
}

// The edges seen from `center`, with the nearest visible side near `guess`. How far they can be trusted only if `is_judged`.
fn span_edges(center: vec2<f32>, guess: vec2<f32>, own: f32, is_judged: bool) -> SpanEdges {
    var edges = SpanEdges(array<vec2<f32>, 2>(), array<vec2<f32>, 2>(), vec4<f32>(0.0), 0.0, 0.0);
    // Straight out to both sides from places along the foreground: the ends of an edge that crosses it lie far apart.
    let along = span_along(center, vec2<f32>(-guess.y, guess.x), own);
    let outward = vec2<f32>(along.y, -along.x);
    // What shows from each place: where, packed and 0 where there is nothing, and its CoC.
    var positions = array<u32, 122>();
    var blurs = array<f32, 122>();
    // The same without the gaps: often more than half of the places show nothing.
    var shown = array<u32, 122>();
    var shown_blurs = array<f32, 122>();
    var shown_count = 0;
    for (var first = 0; first < 2 * SPAN_PLACES; first += 4) {
        let k = vec4<i32>(first) + vec4<i32>(0, 1, 2, 3);
        let is_second = k >= vec4<i32>(SPAN_PLACES);
        let at = vec4<f32>(k - select(vec4<i32>(0), vec4<i32>(SPAN_PLACES), is_second) - vec4<i32>(SPAN_PLACES / 2)) * SPAN_SPACING;
        let x = vec4<f32>(center.x) + along.x * at;
        let y = vec4<f32>(center.y) + along.y * at;
        var open = k < vec4<i32>(2 * SPAN_PLACES);
        let covered = cocs_at(x, y, &open);
        open = open & !are_hidden(covered, own);
        if (!any(open)) { continue; }
        let dx = select(vec4<f32>(outward.x), vec4<f32>(-outward.x), is_second);
        let dy = select(vec4<f32>(outward.y), vec4<f32>(-outward.y), is_second);
        let distance = span_ends(x, y, dx, dy, own, open);
        var is_shown = (distance >= vec4<f32>(0.0)) & (distance <= vec4<f32>(SPAN_BROAD));
        let columns = round(x + dx * distance);
        let rows = round(y + dy * distance);
        let there = cocs_at(columns, rows, &is_shown);
        is_shown = is_shown & are_hidden(there, own);
        for (var lane = 0; lane < 4; lane += 1) {
            if (!is_shown[lane]) { continue; }
            let position = vec2<u32>(u32(columns[lane]), u32(rows[lane]));
            let found = signed_coc(pixel_index(position.x, position.y));
            positions[first + lane] = (position.x | (position.y << 16u)) + 1u;
            blurs[first + lane] = found;
            shown[shown_count] = positions[first + lane];
            shown_blurs[shown_count] = found;
            shown_count += 1;
        }
    }
    // How steep the picture gets along each side: the middle one of many slopes over some distance, which an edge does not change.
    var steps = array<vec2<f32>, 2>();
    var rises = vec2<f32>(0.0);
    for (var half = 0; half < 2; half += 1) {
        var sorted = array<f32, 61>();
        var count = 0;
        for (var k = half * SPAN_PLACES; k < (half + 1) * SPAN_PLACES - SPAN_RUN; k += 1) {
            if (positions[k] == 0u || positions[k + SPAN_RUN] == 0u) { continue; }
            let step = span_position(positions[k + SPAN_RUN]) - span_position(positions[k]);
            let slope = (blurs[k + SPAN_RUN] - blurs[k]) / max(length(step), 1.0);
            var place = count;
            for (; place > 0 && sorted[place - 1] > slope; place -= 1) { sorted[place] = sorted[place - 1]; }
            sorted[place] = slope;
            steps[half] += step / max(length(step), 1.0);
            count += 1;
        }
        if (count < 3) { return edges; }
        rises[half] = 0.5 * (sorted[(count - 1) / 2] + sorted[count / 2]);
        steps[half] /= f32(count);
    }
    let step = 0.5 * (steps[0] + steps[1]);
    let rise = 0.5 * (rises[0] + rises[1]);
    var most = 0.0;
    var plane = span_plane(&positions, &blurs, &shown, &shown_blurs, shown_count, step, rise, &most);
    if (most <= 0.0) { return edges; }
    // Least squares for both surfaces, which share the slope: about the mean place of each, the slope is all that is left.
    for (var round = 0; round < SPAN_ROUNDS; round += 1) {
        var above = vec2<f32>(0.0);
        var below = vec2<f32>(0.0);
        for (var k = 0; k < shown_count; k += 1) {
            let height = shown_blurs[k] - plane.coc - dot(plane.slope, span_position(shown[k]) - plane.position);
            if (height > SPAN_OFF) { above += vec2<f32>(min(height, 4.0), 1.0); }
            if (height < -SPAN_OFF) { below += vec2<f32>(max(height, -4.0), 1.0); }
        }
        let other = select(below.x / max(below.y, 1.0), above.x / max(above.y, 1.0), above.y >= below.y);
        var sums = array<vec4<f32>, 2>();
        var pulls = array<vec2<f32>, 2>();
        var squares = array<vec3<f32>, 2>();
        for (var k = 0; k < shown_count; k += 1) {
            let away = span_position(shown[k]) - plane.position;
            let from_plane = shown_blurs[k] - plane.coc - dot(plane.slope, away);
            let is_other = abs(from_plane) > SPAN_OFF;
            if (is_other && other == 0.0) { continue; }
            let height = from_plane - select(0.0, other, is_other);
            let weight = on_plane(height);
            let which = select(0, 1, is_other);
            sums[which] += weight * vec4<f32>(away, height, 1.0);
            pulls[which] += weight * height * away;
            squares[which] += weight * vec3<f32>(away.x * away.x, away.x * away.y, away.y * away.y);
        }
        if (sums[0].w < 1.0) { break; }
        // Places in one line leave the slope across it as it was.
        let steady = sums[0].w + sums[1].w;
        var square = vec3<f32>(steady, 0.0, steady);
        var pull = vec2<f32>(0.0);
        for (var which = 0; which < 2; which += 1) {
            if (sums[which].w < 1.0) { continue; }
            let middle = sums[which].xy / sums[which].w;
            square += squares[which] - sums[which].w * vec3<f32>(middle.x * middle.x, middle.x * middle.y, middle.y * middle.y);
            pull += pulls[which] - sums[which].z * middle;
        }
        let turn = vec2<f32>(square.z * pull.x - square.y * pull.y, square.x * pull.y - square.y * pull.x) / (square.x * square.z - square.y * square.y);
        plane.coc += (sums[0].z - dot(turn, sums[0].xy)) / sums[0].w;
        plane.slope += turn;
    }
    // How far the others lie in front of it or behind it.
    var heights = array<f32, 122>();
    var above = vec2<f32>(0.0);
    var below = vec2<f32>(0.0);
    for (var k = 0; k < 2 * SPAN_PLACES; k += 1) {
        if (positions[k] == 0u) { continue; }
        heights[k] = blurs[k] - plane.coc - dot(plane.slope, span_position(positions[k]) - plane.position);
        if (heights[k] > SPAN_OFF) { above += vec2<f32>(min(heights[k], 4.0), 1.0); }
        if (heights[k] < -SPAN_OFF) { below += vec2<f32>(min(-heights[k], 4.0), 1.0); }
    }
    let is_above = above.y >= below.y;
    edges.step = select(below.x / max(below.y, 1.0), above.x / max(above.y, 1.0), is_above);
    if (edges.step <= 0.0) { return edges; }
    let front_height = select(0.0, edges.step, is_above);
    let back_height = front_height - edges.step;
    let level = mix(back_height, front_height, SPAN_TOP);
    var last = -1;
    var was_front = false;
    for (var k = 0; k < 2 * SPAN_PLACES; k += 1) {
        let half = k / SPAN_PLACES;
        if (k == SPAN_PLACES) { last = -1; }
        if (positions[k] == 0u) { continue; }
        // Most of the neighbours decide, so that a single wrong depth is no edge.
        var votes = 0.0;
        for (var other = max(k - 2, half * SPAN_PLACES); other <= min(k + 2, (half + 1) * SPAN_PLACES - 1); other += 1) {
            if (positions[other] != 0u) { votes += select(-1.0, 1.0, heights[other] > level) * select(1.0, 1.5, other == k); }
        }
        let is_front = votes > 0.0;
        if (last >= 0 && is_front != was_front) {
            let rise = heights[k] - heights[last];
            let part = clamp((level - heights[last]) / select(rise, 1.0, rise == 0.0), 0.0, 1.0);
            let corner = mix(span_position(positions[last]), span_position(positions[k]), part);
            if (is_front) { edges.starts[half] = corner; edges.counts[half] += 1.0; } else { edges.stops[half] = corner; edges.counts[2 + half] += 1.0; }
        }
        last = k;
        was_front = is_front;
    }
    // An edge has to be found once on both sides, and what shows has to be in front or behind as it says. A curved edge, or several
    // things at different depths, are no straight line.
    let has_start = edges.counts.x == 1.0 && edges.counts.y == 1.0;
    let has_stop = edges.counts.z == 1.0 && edges.counts.w == 1.0;
    if (!is_judged || (!has_start && !has_stop)) { return edges; }
    var fitting = 0.0;
    var agreeing = 0.0;
    var counted = 0.0;
    for (var k = 0; k < 2 * SPAN_PLACES; k += 1) {
        if (positions[k] == 0u) { continue; }
        let off = span_off(edges, along, has_start, has_stop, span_position(positions[k]));
        // The slope down from an edge is part of it.
        if (abs(off) < 2.0 * SPAN_SPACING) { continue; }
        counted += 1.0;
        fitting += 1.0 - smoothstep(SPAN_NEAR.x * edges.step, SPAN_NEAR.y * edges.step, min(abs(heights[k] - front_height), abs(heights[k] - back_height)));
        agreeing += select(0.0, 1.0, (off > 0.0) == (heights[k] > level));
    }
    edges.trust = smoothstep(SPAN_STEP, SPAN_STEPPED, edges.step) * smoothstep(SPAN_PLANE.x, SPAN_PLANE.y, fitting / max(counted, 1.0))
        * smoothstep(SPAN_FIT, SPAN_FITTED, agreeing / max(counted, 1.0));
    return edges;
}

// Edges that can be kept, and the words of each. Match `KEPT_EDGES` and `KEPT_WORDS` in the runner.
const KEPT_EDGES: u32 = 65536u;
const KEPT_WORDS: u32 = 14u;

fn span_mixed(hash: u32, word: u32) -> u32 {
    let mixed = (hash ^ word) * 0x9e3779b1u;
    return mixed ^ (mixed >> 15u);
}

// What `span_edges` finds and judges. Most pixels behind a foreground look from the same few places in the same direction, so
// what one of them found is kept for the others. Two of them may write to one entry at a time: its first word tells whether
// the others belong together. What is found does not depend on who found it, so it is the same picture every time.
// Only what is used of judged edges is kept, so not the step.
fn span_edges_kept(center: vec2<f32>, guess: vec2<f32>, own: f32) -> SpanEdges {
    let place = u32(center.x) | (u32(center.y) << 16u);
    let entry = (span_mixed(span_mixed(span_mixed(0u, place), bitcast<u32>(guess.x)), bitcast<u32>(guess.y)) % KEPT_EDGES) * KEPT_WORDS;
    var words = array<u32, 14>();
    var hash = 1u;
    for (var k = 1u; k < KEPT_WORDS; k += 1u) {
        words[k] = atomicLoad(&kept_edges[entry + k]);
        hash = span_mixed(hash, words[k]);
    }
    if (words[1] == place && words[2] == bitcast<u32>(guess.x) && words[3] == bitcast<u32>(guess.y) && atomicLoad(&kept_edges[entry]) == hash) {
        return SpanEdges(
            array<vec2<f32>, 2>(vec2<f32>(bitcast<f32>(words[4]), bitcast<f32>(words[5])), vec2<f32>(bitcast<f32>(words[6]), bitcast<f32>(words[7]))),
            array<vec2<f32>, 2>(vec2<f32>(bitcast<f32>(words[8]), bitcast<f32>(words[9])), vec2<f32>(bitcast<f32>(words[10]), bitcast<f32>(words[11]))),
            vec4<f32>(vec4<u32>(words[12], words[12] >> 8u, words[12] >> 16u, words[12] >> 24u) & vec4<u32>(255u)), 0.0, bitcast<f32>(words[13]));
    }
    let edges = span_edges(center, guess, own, true);
    words[1] = place;
    words[2] = bitcast<u32>(guess.x);
    words[3] = bitcast<u32>(guess.y);
    for (var half = 0u; half < 2u; half += 1u) {
        words[4u + 2u * half] = bitcast<u32>(edges.starts[half].x);
        words[5u + 2u * half] = bitcast<u32>(edges.starts[half].y);
        words[8u + 2u * half] = bitcast<u32>(edges.stops[half].x);
        words[9u + 2u * half] = bitcast<u32>(edges.stops[half].y);
    }
    let counts = vec4<u32>(edges.counts);
    words[12] = counts.x | (counts.y << 8u) | (counts.z << 16u) | (counts.w << 24u);
    words[13] = bitcast<u32>(edges.trust);
    hash = 1u;
    for (var k = 1u; k < KEPT_WORDS; k += 1u) {
        atomicStore(&kept_edges[entry + k], words[k]);
        hash = span_mixed(hash, words[k]);
    }
    atomicStore(&kept_edges[entry], hash);
    return edges;
}

// Whether an edge where the surface in front begins (0) or ends (1) was found once on both sides.
fn span_is_joined(edges: SpanEdges, kind: i32) -> bool { return edges.counts[2 * kind] == 1.0 && edges.counts[2 * kind + 1] == 1.0; }

// Where to look at the edge from next: half way between both ends of the nearest one, or beside the nearest end, `inward` from it.
fn span_middle(edges: SpanEdges, eye: vec2<f32>, inward: vec2<f32>) -> vec2<f32> {
    var closest = 1e6;
    var middle = vec2<f32>(-1e6);
    for (var kind = 0; kind < 2; kind += 1) {
        if (!span_is_joined(edges, kind)) { continue; }
        let half_way = select(0.5 * (edges.stops[0] + edges.stops[1]), 0.5 * (edges.starts[0] + edges.starts[1]), kind == 0);
        if (distance(eye, half_way) < closest) { closest = distance(eye, half_way); middle = half_way; }
    }
    if (closest < 1e6) { return middle; }
    for (var half = 0; half < 2; half += 1) {
        let towards = select(inward, -inward, half == 0);
        if (edges.counts[half] > 0.0 && distance(eye, edges.starts[half]) < closest) { closest = distance(eye, edges.starts[half]); middle = edges.starts[half] + towards; }
        if (edges.counts[2 + half] > 0.0 && distance(eye, edges.stops[half]) < closest) { closest = distance(eye, edges.stops[half]); middle = edges.stops[half] + towards; }
    }
    return middle;
}

// What a foreground of some width hides at `pixel`, from all that shows around it, and how much of that counts. Continued from
// the nearest side alone, the two sides met in a hard seam half way. Where the depth shows the edge of a surface on both sides,
// such as that of a ruler on a mat, one straight line joins the two, the same for all pixels. Elsewhere the sides run into each
// other, softer the farther they are.
// `sure` is how surely such a line joins them.
struct Span { surface: Continuation, share: f32, sure: f32 };

// Blur from which less is joined behind a foreground with a CoC of `own`.
fn span_sharp(own: f32) -> f32 { return max(SPAN_SHARP, SPAN_SHARP_PART * own); }

// How far a foreground of `width` pixels with a CoC of `own` is one that hides something to join, behind which there is a blur of `blur`.
fn span_fits(width: f32, blur: f32, own: f32) -> f32 {
    let sharp = span_sharp(own);
    return smoothstep(LINE_THIN, LINE_WIDE, width) * (1.0 - smoothstep(SPAN_NARROW, SPAN_BROAD, width)) * (1.0 - smoothstep(sharp, 2.0 * sharp, blur));
}

// What `compose_layers` leaves for `compose_beside` in the seeds that are no longer needed, two words per pixel: from where
// the pixel looked for a surface to join, 0 if it did not, and how sure it was, whatever the blur behind. A pixel whose near
// layer has yet to give way to a surface joined beside it has this in the first word.
const SPAN_BESIDE: u32 = 0xffffffffu;

fn span_key(seed: vec2<i32>) -> u32 { return (u32(seed.x) | (u32(seed.y) << 16u)) + 1u; }

struct SpanLine { edges: SpanEdges, sure: f32 };

// The middle of a foreground at `center`, which ends `nearest` pixels away along `outward` and `across` pixels away on the other side.
// The search for a line starts there. From right beside its border the direction to the nearest visible pixel is far off, the look along
// the foreground left it, and single pixels without a line drew barbs across the edge.
fn span_halfway(center: vec2<f32>, outward: vec2<f32>, nearest: f32, across: f32) -> vec2<f32> {
    return round(center + (0.5 * (nearest - across)) * outward);
}

// The line that joins the two sides of a foreground `width` pixels wide at `center`, and how surely there is one.
fn span_line(center: vec2<f32>, outward: vec2<f32>, own: f32, width: f32) -> SpanLine {
    let sideways = vec2<f32>(-outward.y, outward.x);
    var edges = span_edges(center, outward, own, false);
    var eye = center;
    var sure = 0.0;
    for (var look = 0; look < SPAN_LOOKS; look += 1) {
        let middle = round(span_middle(edges, eye, 0.5 * width * outward));
        if (look > 0 && distance(middle, eye) < 0.5) { break; }
        sure = 0.0;
        if (middle.x < -1e5) { break; }
        var inside = true;
        let there = signed_coc_at(vec2<i32>(middle), &inside);
        if (!inside || there <= 0.5) { break; }
        edges = span_edges_kept(middle, outward, there);
        eye = middle;
        sure = edges.trust;
        if (look > 0 || span_is_joined(edges, 0) || span_is_joined(edges, 1)) { continue; }
        for (var way = -1.0; way <= 1.0; way += 2.0) {
            let beside = round(middle + way * SPAN_ASIDE * sideways);
            let covered = signed_coc_at(vec2<i32>(beside), &inside);
            if (!inside || covered <= 0.5) { inside = true; continue; }
            let other = span_edges_kept(beside, outward, covered);
            if (other.trust > sure) { edges = other; eye = beside; sure = other.trust; }
        }
    }
    return SpanLine(edges, sure);
}

// Whether scouts look for joined lines first. One pixel in every cell of `SCOUT_CELL` by `SCOUT_CELL` does the whole search, and
// only the pixels around one that found a line search again. No pixel is surer than what many scouts around it allow, so that no
// single scout switches a line on or off from one frame to the next. That blinked in a focus pull.
const SPAN_SCOUTS: bool = true;
// Matches `SCOUT_CELL` in the runner.
const SCOUT_CELL: u32 = 4u;
// How far a scout counts, in cells, and how many times surer than the mean of the scouts around it a pixel can be.
const SCOUT_REACH: i32 = 8;
const SCOUT_GAIN: f32 = 16.0;

// Word of `kept_edges` for how sure the scout of a cell is, behind the kept edges.
fn scout_word(cell: vec2<u32>) -> u32 { return KEPT_EDGES * KEPT_WORDS + cell.y * ((params.width + SCOUT_CELL - 1u) / SCOUT_CELL) + cell.x; }

// How sure a line at `pixel` can be at most, from what the scouts around it found.
fn scouted(pixel: vec2<i32>) -> f32 {
    let cells = vec2<i32>((vec2<u32>(params.width, params.height) + SCOUT_CELL - 1u) / SCOUT_CELL);
    let place = (vec2<f32>(pixel) - f32(SCOUT_CELL / 2u)) / f32(SCOUT_CELL);
    let first = vec2<i32>(floor(place)) - SCOUT_REACH + 1;
    var sum = 0.0;
    for (var dy = 0; dy < 2 * SCOUT_REACH; dy += 1) {
        for (var dx = 0; dx < 2 * SCOUT_REACH; dx += 1) {
            let cell = first + vec2<i32>(dx, dy);
            if (any(cell < vec2<i32>(0)) || any(cell >= cells)) { continue; }
            let away = 1.0 - abs(vec2<f32>(cell) - place) / f32(SCOUT_REACH);
            sum += away.x * away.y * bitcast<f32>(atomicLoad(&kept_edges[scout_word(vec2<u32>(cell))]));
        }
    }
    return SCOUT_GAIN * sum / f32(SCOUT_REACH * SCOUT_REACH);
}

// Looks for a joined line from the middle of a cell, and keeps how sure it is.
@compute @workgroup_size(8, 8, 1)
fn scout_spans(@builtin(global_invocation_id) gid: vec3<u32>) {
    let place = gid.xy * SCOUT_CELL + SCOUT_CELL / 2u;
    if (!SPAN_JOINS || !SPAN_SCOUTS || place.x >= params.width || place.y >= params.height) { return; }
    let index = pixel_index(place.x, place.y);
    let own = coc[index];
    let pixel = vec2<i32>(place);
    if (own <= 0.5 || !foreground(own) || is_split(index) || reaches_under(pixel) >= 1.0) { return; }
    // The same seed as in `compose_layers`.
    let far_seed = unpack_seed(seeds_in[index * SEEDS_PER_PIXEL]).xy;
    let focus_seed = unpack_seed(seeds_in[index * SEEDS_PER_PIXEL + 1u]);
    var seed = vec2<i32>(far_seed);
    let far_distance = select(1e6, length(vec2<f32>(seed - pixel)), seed.x >= 0 && seed.y >= 0);
    if (focus_seed.x >= 0 && focus_seed.y >= 0) {
        let seed_coc = focused_coc(seeds_in[index * SEEDS_PER_PIXEL + 1u], focus_seed);
        let away = length(vec2<f32>(vec2<i32>(focus_seed.xy) - pixel));
        if (own > hides_from(seed_coc) && (seed_coc <= 0.0 || away <= REVEALED_REACH * own + REVEALED_MARGIN) && away <= far_distance && away <= params.max_radius + 2.5) { seed = vec2<i32>(focus_seed.xy); }
    }
    if (seed.x < 0 || seed.y < 0) { return; }
    let to_seed = vec2<f32>(seed - pixel);
    let nearest = length(to_seed);
    var inside = true;
    let behind = abs(back_coc_at(seed, &inside));
    if (nearest < 1.0 || nearest >= SPAN_BROAD || (source[index * 4u + 3u] >= 0.999 && nearest > REVEALED_REACH * own + REVEALED_BEHIND * behind + REVEALED_MARGIN)) { return; }
    let center = vec2<f32>(pixel);
    let outward = to_seed / nearest;
    let across = span_end(center, -outward, own, SPAN_BROAD);
    let width = nearest + across;
    if (across < 0.0 || width <= LINE_THIN || width >= SPAN_BROAD) { return; }
    atomicStore(&kept_edges[scout_word(gid.xy)], bitcast<u32>(span_line(span_halfway(center, outward, nearest, across), outward, own, width).sure));
}

// With `is_only_sure` only `sure` is worked out.
fn spanned_continuation(pixel: vec2<i32>, seed: vec2<i32>, blur: f32, is_only_sure: bool) -> Span {
    var span = Span(Continuation(vec4<f32>(0.0), 0.0), 0.0, 0.0);
    let place = pixel_index(u32(pixel.x), u32(pixel.y));
    let own = coc[place];
    let to_seed = vec2<f32>(seed - pixel);
    let nearest = length(to_seed);
    if (!SPAN_JOINS || own <= 0.5 || blur >= 2.0 * span_sharp(own) || nearest < 1.0 || nearest >= SPAN_BROAD) { return span; }
    // The other side of the foreground, straight across.
    let center = vec2<f32>(pixel);
    let outward = to_seed / nearest;
    let across = span_end(center, -outward, own, SPAN_BROAD);
    let width = nearest + across;
    if (across < 0.0 || width <= LINE_THIN || width >= SPAN_BROAD) { return span; }
    let fits = span_fits(width, blur, own);
    if (is_only_sure && seeds_out[place * SEEDS_PER_PIXEL] == span_key(seed)) {
        // It has done so itself.
        span.sure = bitcast<f32>(seeds_out[place * SEEDS_PER_PIXEL + 1u]) * fits;
        return span;
    }
    if (!is_only_sure) {
        seeds_out[place * SEEDS_PER_PIXEL] = span_key(seed);
        seeds_out[place * SEEDS_PER_PIXEL + 1u] = 0u;
    }
    // The line is taken again from half way between its two ends, so that all pixels follow the same one and none of them has an end
    // at the limit of what it looks at. Where only one end shows, from beside that one, and from a step to both sides: other things
    // further along may hide the second one.
    // Only where scouts found such a line: nearly all searches end without one.
    var most = 1.0;
    if (SPAN_SCOUTS) { most = scouted(pixel); }
    var found_line = SpanLine(SpanEdges(array<vec2<f32>, 2>(), array<vec2<f32>, 2>(), vec4<f32>(0.0), 0.0, 0.0), 0.0);
    if (most > 0.0) { found_line = span_line(span_halfway(center, outward, nearest, across), outward, own, width); }
    let edges = found_line.edges;
    let sure = min(found_line.sure, most);
    let near_side = min(nearest, across);
    // Beside a visible side, what is only guessed does not count.
    if (sure <= 0.0 && (is_only_sure || near_side <= SPAN_BORDER.x * width)) { return span; }
    let has_start = edges.counts.x == 1.0 && edges.counts.y == 1.0;
    let has_stop = edges.counts.z == 1.0 && edges.counts.w == 1.0;
    let along = vec2<f32>(-outward.y, outward.x);
    var side = array<Continuation, 2>();
    var side_weight = vec2<f32>(0.0);
    var front = Continuation(vec4<f32>(0.0), 0.0);
    var front_weight = 0.0;
    var back = Continuation(vec4<f32>(0.0), 0.0);
    var back_weight = 0.0;
    var turn = span_turned(vec2<f32>(outward.y, -outward.x), SPAN_HALF_TURN);
    var is_first_found = false;
    for (var k = 0; k < SPAN_ENDS; k += 1) {
        let direction = turn;
        turn = span_turned(turn, SPAN_TURN);
        if (is_first_found && k < SPAN_ENDS / 2) { continue; }
        let distance = span_end(center, direction, own, SPAN_REACH);
        if (distance < 0.0) { continue; }
        let position = round(center + direction * distance);
        var inside = true;
        let found = signed_coc_at(vec2<i32>(position), &inside);
        if (!inside) { continue; }
        let half = k / (SPAN_ENDS / 2);
        if (is_only_sure) {
            // Something has to show on both sides.
            if (half == 1) {
                if (is_first_found) { span.sure = sure * fits; }
                return span;
            }
            is_first_found = true;
            continue;
        }
        let color = verge_color(span_color(position, direction, own), found, position, -direction, distance, own);
        let weight = 1.0 / distance;
        side[half].color += weight * color;
        side[half].coc += weight * found;
        side_weight[half] += weight;
        if (sure > 0.0) {
            let off = span_off(edges, along, has_start, has_stop, position);
            let is_front = weight * smoothstep(0.0, 3.0, off);
            let is_back = weight * smoothstep(0.0, 3.0, -off);
            front.color += is_front * color;
            front.coc += is_front * found;
            front_weight += is_front;
            back.color += is_back * color;
            back.coc += is_back * found;
            back_weight += is_back;
        }
    }
    if (side_weight.x <= 0.0 || side_weight.y <= 0.0) { return span; }
    seeds_out[place * SEEDS_PER_PIXEL + 1u] = bitcast<u32>(sure);
    let first = side[0].color / side_weight.x;
    let second = side[1].color / side_weight.y;
    // The brighter side counts less: a window would shine through a dark gap beside it.
    let share = side_weight * vec2<f32>(span_brightness(second), span_brightness(first)) + 1e-12;
    let towards = share.y / (share.x + share.y);
    var surface = Continuation(mix(first, second, towards), mix(side[0].coc / side_weight.x, side[1].coc / side_weight.y, towards));
    if (sure > 0.0 && front_weight + back_weight > 0.0) {
        let half_edge = 1.0 + SPAN_SOFTNESS * SPAN_EDGE * near_side;
        let off = span_off(edges, along, has_start, has_stop, center);
        var part = smoothstep(-half_edge, half_edge, off);
        if (front_weight <= 0.0) { part = 0.0; }
        if (back_weight <= 0.0) { part = 1.0; }
        var joined = Continuation(mix(back.color / max(back_weight, 1e-6), front.color / max(front_weight, 1e-6), part),
            mix(back.coc / max(back_weight, 1e-6), front.coc / max(front_weight, 1e-6), part));
        // Carried along the edge from both ends, the picture runs into what shows there: its place, colour and softness.
        let is_start = has_start && (!has_stop || abs(span_beside(center, edges.starts[0], edges.starts[1], along)) < abs(span_beside(center, edges.stops[0], edges.stops[1], -along)));
        let line = select(edges.stops[0] - edges.stops[1], edges.starts[0] - edges.starts[1], is_start);
        let direction = line / max(length(line), 1e-3);
        let one = span_carried(center, direction, own);
        let other = span_carried(center, -direction, own);
        let weight = one.weight + other.weight;
        if (weight > 0.0) {
            joined.color = (one.surface.color * one.weight + other.surface.color * other.weight) / weight;
            joined.coc = (one.surface.coc * one.weight + other.surface.coc * other.weight) / weight;
        }
        surface.color = mix(surface.color, joined.color, sure);
        surface.coc = mix(surface.coc, joined.coc, sure);
    }
    span.surface = Continuation(surface.color, -abs(surface.coc) - SPAN_SOFTNESS * mix(SPAN_UNSURE, SPAN_SOFT, sure) * near_side);
    let seam = span_brightness(abs(first - second)) / max(0.5 * span_brightness(first + second), 1e-12);
    span.share = max(sure * smoothstep(0.0, SPAN_MEET, near_side), SPAN_FALLBACK * smoothstep(SPAN_SEAM, SPAN_SEAMED, seam) * smoothstep(SPAN_BORDER.x * width, SPAN_BORDER.y * width, near_side)) * fits;
    span.sure = sure * fits;
    return span;
}

// How surely the surface at `pixel`, in front of the focal plane, is joined behind the foreground that its blur reaches under.
// The far layer then holds all of it on both sides of the border. Held by the near layer as well, it counted twice there, without
// what is hidden, and cut a dark corner into the edge of a ruler.
// Looks as far as half the blur of the pixel, `first` to `last` times.
fn joined_beside(pixel: vec2<i32>, first: i32, last: i32) -> f32 {
    if (!SPAN_JOINS) { return 0.0; }
    let own = coc[pixel_index(u32(pixel.x), u32(pixel.y))];
    for (var ring = first; ring <= last; ring += 1) {
        let reach = max(own, 1.0) * 0.5 * f32(ring) + 1.0;
        for (var k = 0; k < 8; k += 1) {
            let other = pixel + vec2<i32>(round(BLEND_DIRECTIONS[k] * reach));
            var inside = true;
            let cover = coc_at(other, &inside);
            if (!inside || cover <= hides_from(own)) { continue; }
            // Straight across the foreground from there, not along the way from this pixel.
            let seed = unpack_seed(seeds_in[pixel_index(u32(other.x), u32(other.y)) * SEEDS_PER_PIXEL + 1u]);
            var beside = pixel;
            if (seed.x >= 0 && seed.y >= 0) { beside = vec2<i32>(seed.xy); }
            return spanned_continuation(other, beside, own, true).sure;
        }
    }
    return 0.0;
}

// Splits the far pixel at `pixel` into the surface in front of it and the background beside it, and writes both to its
// layers at `output_i`. Without this the mixed colour spread into a glow of the background's blur radius, and the
// silhouette kept only whole pixels.
fn compose_edge_mixture(pixel: vec2<i32>, output_i: u32) {
    let edge = edge_mixture(pixel, false);
    if (edge.coverage <= 0.0) { return; }
    let replaced = smoothstep(EDGE_MIN_COVERAGE, EDGE_FULL_COVERAGE, edge.coverage);
    // A blurred surface reaches this pixel with its own disc once that spans the band; until then its share stays here.
    let covered = edge.coverage * (1.0 - smoothstep(1.0, f32(EDGE_BAND), abs(edge.front_coc)));
    // What the background leaves of the pixel, over the share of the front, is the front's own colour. It lies between those
    // of the pixel and of the surface right beside it: the coverage may be less than the mixture shows, where the colour is
    // not quite a mixture or goes on further out, and all that light in a small share stood out as a single pixel. Beside a
    // hole that share would need an alpha over one: then all of the colour is scaled back with it first.
    let mixed = source_at(pixel);
    var own = (mixed - edge.back * (1.0 - edge.coverage)) / edge.coverage;
    own = clamp(own / max(own.w, 1.0), min(mixed, edge.front), max(mixed, edge.front));
    let front = own * covered;
    for (var c = 0u; c < 4u; c += 1u) {
        prepared[output_i + c] = front[c];
        prepared[output_i + 4u + c] = mix(prepared[output_i + 4u + c], edge.back[c], replaced);
    }
    prepared[output_i + 9u] = mix(prepared[output_i + 9u], edge.back_coc, replaced);
    prepared[output_i + 10u] = covered;
}

// Pixels past the seed in which the colour of a far pixel beside a silhouette is looked for.
const CLEAN_REACH: i32 = 4;
// Squared difference, relative to the pixel's own colour, up to which that is the same one, and from which it is another.
// Wide enough for grain, which left single bright pixels.
const CLEAN_SAME: vec2<f32> = vec2<f32>(0.1, 0.4);

// How surely the far pixel at `pixel`, beside a silhouette, holds nothing of the surface in front: 1 if the background just
// past its `seed` has the same colour. Given the seed's colour all the same, a dark row between a bright line and the
// silhouette turned bright for just as long as the two touched it, a thick piece of line with hard ends.
fn clean_share(pixel: vec2<i32>, seed: vec2<i32>) -> f32 {
    let own = source_at(pixel);
    let away = vec2<f32>(seed - pixel);
    let step = away / max(length(away), 1.0);
    let own_coc = coc[pixel_index(u32(pixel.x), u32(pixel.y))];
    var least = 1.0e6;
    for (var n = 1; n <= CLEAN_REACH; n += 1) {
        let position = seed + vec2<i32>(round(step * f32(n)));
        var inside = true;
        let other_coc = coc_at(position, &inside);
        if (!inside || abs(other_coc - own_coc) > STRIP_STEP + STRIP_SLOPE * f32(n + 2)) { break; }
        let delta = source_at(position) - own;
        least = min(least, dot(delta.rgb, delta.rgb));
    }
    return 1.0 - smoothstep(CLEAN_SAME.x, CLEAN_SAME.y, least / max(dot(own.rgb, own.rgb), 1.0e-6));
}

// Blur between the far pixel and the surface in front beside it, in CoC above the smallest blur of each, from which the
// pixel may hold the colour of that surface, and from which it takes that of the background beside it instead.
const FRONT_STEP: vec2<f32> = vec2<f32>(1.0, 4.0);

// How much of the colour of the far pixel at `pixel` is replaced by that of the background beside it. A surface that passes
// through the focal plane holds only its own colour there: replaced at once, a pixel of it jumped to the colour of the
// next one as soon as it lay behind that plane.
fn front_step(pixel: vec2<i32>) -> f32 {
    let own = coc[pixel_index(u32(pixel.x), u32(pixel.y))];
    var front = 0.0;
    for (var k = 0; k < 8; k += 1) {
        var inside = true;
        let beside = coc_at(pixel + EDGE_DIRECTIONS[k], &inside);
        if (inside && foreground(beside)) { front = max(front, abs(beside)); }
    }
    return smoothstep(FRONT_STEP.x, FRONT_STEP.y, max(abs(own) - LEAST_COC, 0.0) + max(front - LEAST_COC, 0.0));
}

// Reach in pixels in which a pixel looks for the blurred surfaces that cover its surroundings, and how many places it asks. After
// the first few without any it stops.
const SCRAP_REACH: f32 = 14.0;
const SCRAP_TAPS: i32 = 40;
const SCRAP_FIRST: i32 = 12;
// The same for light from far behind the focal plane.
const SCRAP_LIGHT_REACH: f32 = 24.0;
const SCRAP_LIGHT_TAPS: i32 = 48;
// CoC from which what shows starts to count as such light, and from which it does.
const SCRAP_FAR: vec2<f32> = vec2<f32>(8.0, 16.0);
// Part of what shows that has to be such light to change anything, and to do so fully. A scrap stands alone in it. With less, a
// real sharp surface behind glass or hairs got blurred as well.
const SCRAP_LIGHT: vec2<f32> = vec2<f32>(0.5, 0.8);
// Its own light, as a part of white in what lies around it, up to which it is a scrap and from which it is none. A lamp in focus
// itself swelled to a wide disc otherwise, and the corner of a table before a dark wall lost its shape.
const SCRAP_DARK: vec2<f32> = vec2<f32>(0.2, 0.8);
// Part of the surroundings that is covered from which what lies behind counts as a scrap, and from which fully.
const SCRAP_COVER: vec2<f32> = vec2<f32>(0.2, 0.5);
// Blur radius in pixels of that cover from which the same holds, and the largest that a scrap gets.
const SCRAP_BLUR: vec2<f32> = vec2<f32>(1.5, 5.0);
const SCRAP_MOST: f32 = 16.0;
// Mark in `seeds_out` of a split pixel whose back gets such a blur. The next value holds the blur.
const SCRAP: u32 = 0xfffffffeu;

// The CoC and the coverage of what covers the pixel at `position`, and the CoC of what shows past it, or the largest one where
// nothing is known to.
fn scrap_at(position: vec2<i32>, inside: ptr<function, bool>) -> vec3<f32> {
    let found = coc_at(position, inside);
    if (!*inside) { return vec3<f32>(0.0); }
    let place = pixel_index(u32(position.x), u32(position.y));
    if (is_split(place)) { return vec3<f32>(max(found, 0.0), prepared[place * 12u + 10u], prepared[place * 12u + 9u]); }
    let covers = smoothstep(SCRAP_BLUR.x, SCRAP_BLUR.y, found);
    return vec3<f32>(max(found, 0.0), covers, min(found, 0.0));
}

// Blur of a scrap behind surfaces that are blurred by `blur` and cover it to the part `covered`.
fn scrap_least(blur: f32, covered: f32) -> f32 {
    return min(blur, SCRAP_MOST) * smoothstep(SCRAP_BLUR.x, SCRAP_BLUR.y, blur) * covered;
}

// Blur radius in pixels that what lies behind blurred surfaces at `pixel` gets at least. Between the hairs of a brush only scraps
// of the sharp ones behind it show, and a hidden pixel beside a scrap knows only of the light far behind. A sharp surface hides all
// of that light at its own pixels, so the disc of a lamp behind the brush was full of holes. Blurred as much as what covers them,
// the scraps dim the light together. It is nothing where no such light shows, or hardly anything covers it.
fn scrap_blur(pixel: vec2<i32>) -> f32 {
    if (params.measured == 0u) { return 0.0; }
    let output_i = pixel_index(u32(pixel.x), u32(pixel.y)) * 12u;
    if (prepared[output_i + 11u] <= 0.0 || abs(prepared[output_i + 9u]) >= SCRAP_MOST) { return 0.0; }
    var covered = 0.0;
    var blur = 0.0;
    var all = 0.0;
    var turn = vec2<f32>(1.0, 0.0);
    for (var k = 1; k <= SCRAP_TAPS; k += 1) {
        turn = golden_turn(turn);
        let away = sqrt((f32(k) - 0.5) / f32(SCRAP_TAPS));
        var inside = true;
        let found = scrap_at(pixel + vec2<i32>(round(turn * away * SCRAP_REACH)), &inside);
        if (!inside) { continue; }
        let weight = 1.0 - away * away;
        all += weight;
        covered += weight * found.y;
        blur += weight * found.y * found.x;
        if (k == SCRAP_FIRST && covered <= 0.0) { break; }
    }
    var least = 0.0;
    if (covered > 0.0) { least = scrap_least(blur / covered, smoothstep(SCRAP_COVER.x, SCRAP_COVER.y, covered / all)); }
    // A thin hair alone covers little around it, and yet all of its own pixels.
    var inside = true;
    let own = scrap_at(pixel, &inside);
    least = max(least, scrap_least(own.x, smoothstep(0.0, SCRAP_COVER.y, own.y)));
    if (least <= abs(prepared[output_i + 9u])) { return 0.0; }
    var light = 0.0;
    var shown = 0.0;
    for (var k = 1; k <= SCRAP_LIGHT_TAPS; k += 1) {
        turn = golden_turn(turn);
        let away = sqrt((f32(k) - 0.5) / f32(SCRAP_LIGHT_TAPS));
        var inside = true;
        let found = scrap_at(pixel + vec2<i32>(round(turn * away * SCRAP_LIGHT_REACH)), &inside);
        if (!inside) { continue; }
        let weight = (1.0 - away * away) * (1.0 - found.y);
        shown += weight;
        light += weight * smoothstep(SCRAP_FAR.x, SCRAP_FAR.y, -found.z);
    }
    if (light <= 0.0) { return 0.0; }
    let own_light = max(max(prepared[output_i + 4u], prepared[output_i + 5u]), prepared[output_i + 6u]) / prepared[output_i + 11u];
    let dark = 1.0 - smoothstep(SCRAP_DARK.x, SCRAP_DARK.y, own_light / (AROUND_WHITE * light_around(pixel)));
    return least * smoothstep(SCRAP_LIGHT.x, SCRAP_LIGHT.y, light / shown) * dark;
}

// CoC of a hidden surface with the CoC `background`, blurred by at least `blur`.
fn scrap_coc(background: f32, blur: f32) -> f32 { return -max(abs(background), blur); }

// Way from `position` to the seed `packed` at `seed`, far or `focused`, as long as it is with the seed's detour.
fn seed_offset(packed: u32, seed: vec2<i32>, focused: bool, position: vec2<i32>) -> vec2<f32> {
    let away = vec2<f32>(seed - position);
    let detour = seed_detour(packed, seed, focused);
    if (detour <= 0.0) { return away; }
    return away * (1.0 + detour / max(length(away), 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn compose_layers(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let output_i = pixel_index(gid.x, gid.y) * 12u;
    if (params.measured == 0u || prepared[params.width * params.height * 12u + output_i / 12u] != DOUBTED) {
        compose_pixel(gid);
        soften_scrap(vec2<i32>(gid.xy));
        return;
    }
    let far_i = output_i + 4u;
    let color = vec4<f32>(prepared[far_i], prepared[far_i + 1u], prepared[far_i + 2u], prepared[far_i + 3u]);
    let guess = Continuation(color, prepared[output_i + 9u]);
    let doubt = prepared[output_i + 10u];
    compose_pixel(gid);
    let own = Continuation(vec4<f32>(prepared[far_i], prepared[far_i + 1u], prepared[far_i + 2u], prepared[far_i + 3u]), prepared[output_i + 9u]);
    let mixed = mixed_light(guess, own, doubt * prepared[output_i + 11u], light_around(vec2<i32>(gid.xy)));
    for (var c = 0u; c < 4u; c += 1u) { prepared[far_i + c] = mixed.color[c]; }
    prepared[output_i + 9u] = mixed.coc;
    prepared[output_i + 11u] = 1.0;
    soften_scrap(vec2<i32>(gid.xy));
}

// Gives what `pixel` hides the blur of a scrap. The pixels beside a split one still look at its back, so that one has to wait.
fn soften_scrap(pixel: vec2<i32>) {
    let blur = scrap_blur(pixel);
    if (blur <= 0.0) { return; }
    let place = pixel_index(u32(pixel.x), u32(pixel.y));
    if (is_split(place)) {
        seeds_out[place * SEEDS_PER_PIXEL] = SCRAP;
        seeds_out[place * SEEDS_PER_PIXEL + 1u] = bitcast<u32>(blur);
    } else {
        prepared[place * 12u + 9u] = scrap_coc(prepared[place * 12u + 9u], blur);
    }
}

// Pixels within which a pixel beside a more blurred surface looks for one that knows what is hidden there.
const ASK_BESIDE: i32 = 2;

// The focused seed for what the pixel at `position` hides. Beside a more blurred surface a pixel holds its own surface, which that
// one hides, so it asks the pixels around it: a hair that crosses another one took the lamp behind a board for its back, as only
// the far seeds were left to it.
fn hidden_seed(position: vec2<i32>, own: f32) -> u32 {
    let packed = seeds_in[pixel_index(u32(position.x), u32(position.y)) * SEEDS_PER_PIXEL + 1u];
    if (params.measured == 0u || (packed & BESIDE_BLUR) == 0u) { return packed; }
    let held = unpack_seed(packed);
    if (held.x >= 0 && own > hides_from(focused_coc(packed, held))) { return packed; }
    var best = packed;
    var least = 3.402823e+38;
    for (var step = 1; step <= ASK_BESIDE; step += 1) {
        for (var k = 0; k < 8; k += 1) {
            let other = position + EDGE_DIRECTIONS[k] * step;
            if (any(other < vec2<i32>(0)) || other.x >= i32(params.width) || other.y >= i32(params.height)) { continue; }
            let candidate = seeds_in[pixel_index(u32(other.x), u32(other.y)) * SEEDS_PER_PIXEL + 1u];
            let seed = unpack_seed(candidate);
            if (seed.x < 0 || own <= hides_from(focused_coc(candidate, seed))) { continue; }
            let distance = length(vec2<f32>(seed - position)) + seed_detour(candidate, seed, true);
            if (distance < least) { least = distance; best = candidate; }
        }
    }
    return best;
}

fn compose_pixel(gid: vec3<u32>) {
    let pixel = pixel_index(gid.x, gid.y);
    let source_i = pixel * 4u;
    // Planar output: every layer record first, so the gather can bind them as its layer input, then the edge distances.
    let output_i = pixel * 12u;
    let edge_i = params.width * params.height * 12u + pixel;
    let is_foreground = foreground(coc[pixel]);
    let seed_i = pixel * SEEDS_PER_PIXEL;
    seeds_out[seed_i] = 0u;
    if (is_split(pixel)) { return; }
    prepared[edge_i] = -1.0;
    let far_seed = unpack_seed(seeds_in[seed_i]);
    let packed_focus = hidden_seed(vec2<i32>(gid.xy), coc[pixel]);
    let focus_seed = unpack_seed(packed_focus);
    let sx = far_seed.x;
    let sy = far_seed.y;
    let focus_sx = focus_seed.x;
    let focus_sy = focus_seed.y;
    var near_edge = false;
    if (is_foreground && params.measured == 0u && sx >= 0 && sy >= 0) {
        let dx = f32(sx - i32(gid.x));
        let dy = f32(sy - i32(gid.y));
        // Far seeds are kept one pixel away from the depth boundary. Reuse
        // the jump-flood result to identify the first foreground edge pixels
        // without another per-pixel neighborhood scan.
        near_edge = dx * dx + dy * dy <= 8.0;
    }
    var near_coverage = 1.0;
    var near_color = vec4<f32>(
        source[source_i],
        source[source_i + 1u],
        source[source_i + 2u],
        source[source_i + 3u],
    );
    // A focus crossing is a continuous depth ramp, so its color differences
    // must not be interpreted as a partially covered object silhouette.
    var focus_crossing = false;
    if (near_edge && abs(coc[pixel]) <= 0.25) {
        if (gid.x > 0u && gid.x + 1u < params.width) {
            focus_crossing = coc[pixel - 1u] * coc[pixel + 1u] < 0.0;
        }
        if (gid.y > 0u && gid.y + 1u < params.height) {
            focus_crossing = focus_crossing || coc[pixel - params.width] * coc[pixel + params.width] < 0.0;
        }
    }
    if (near_edge && !focus_crossing) {
        // The nearest clean far seed points away from the silhouette.
        // Sample one pixel inward for a constant-cost foreground estimate.
        if (sx >= 0 && sy >= 0) {
            let far_pixel = u32(sy) * params.width + u32(sx);
            let far_source_i = far_pixel * 4u;
            let far_color = vec4<f32>(
                source[far_source_i],
                source[far_source_i + 1u],
                source[far_source_i + 2u],
                source[far_source_i + 3u],
            );
            let dx = sx - i32(gid.x);
            let dy = sy - i32(gid.y);
            // Move exactly one pixel toward the foreground. Stepping on
            // both axes for a diagonal seed moved sqrt(2) pixels and could
            // pull a visibly different color across a curved silhouette.
            let horizontal = abs(dx) >= abs(dy);
            let step_x = select(0, select(-1, 1, dx > 0), horizontal);
            let step_y = select(select(-1, 1, dy > 0), 0, horizontal);
            let inner_x = clamp(i32(gid.x) - step_x, 0, i32(params.width) - 1);
            let inner_y = clamp(i32(gid.y) - step_y, 0, i32(params.height) - 1);
            let inner_pixel = u32(inner_y) * params.width + u32(inner_x);
            let edge_coc = coc[pixel];
            let inner_coc = coc[inner_pixel];
            // RGB alone cannot distinguish antialiasing from a legitimate
            // foreground color gradient. Only estimate matte coverage when
            // the edge also has an independent, sharp CoC discontinuity from
            // the interior foreground sample.
            let coc_step = abs(edge_coc - inner_coc);
            let coc_step_threshold = max(1.0, 0.25 * abs(inner_coc));
            if (foreground(inner_coc) && coc_step > coc_step_threshold) {
                let inner_source_i = inner_pixel * 4u;
                let inner_color = vec4<f32>(
                    source[inner_source_i],
                    source[inner_source_i + 1u],
                    source[inner_source_i + 2u],
                    source[inner_source_i + 3u],
                );
                let foreground_delta = inner_color.xyz - far_color.xyz;
                let foreground_length_squared = dot(foreground_delta, foreground_delta);
                if (foreground_length_squared > 1e-6) {
                    let source_delta = vec3<f32>(
                        source[source_i],
                        source[source_i + 1u],
                        source[source_i + 2u],
                    ) - far_color.xyz;
                    let estimated_coverage = clamp(
                        dot(source_delta, foreground_delta) / foreground_length_squared,
                        0.0,
                        1.0,
                    );
                    let residual = source_delta - foreground_delta * estimated_coverage;
                    // Fractional coverage requires a measured color mixture.
                    // An uncertain estimate or a focus crossing stays opaque.
                    if (estimated_coverage < 0.999 && dot(residual, residual) <= foreground_length_squared * 0.02) {
                        near_coverage = estimated_coverage;
                        near_color = inner_color;
                    }
                }
            }
        }
    }
    for (var c = 0u; c < 4u; c += 1u) {
        prepared[output_i + c] = select(0.0, near_color[c] * near_coverage, is_foreground);
        prepared[output_i + 4u + c] = 0.0;
    }
    prepared[output_i + 8u] = select(0.0, coc[pixel], is_foreground);
    prepared[output_i + 9u] = 0.0;
    // Validity records geometric layer support; alpha remains opacity in the
    // premultiplied color and must not shrink the filter's normalization area.
    prepared[output_i + 10u] = select(0.0, near_coverage, is_foreground);
    prepared[output_i + 11u] = 0.0;

    if (!is_foreground) {
        var far_source_i = source_i;
        if (params.measured == 0u && sx >= 0 && sy >= 0) {
            let dx = f32(sx - i32(gid.x));
            let dy = f32(sy - i32(gid.y));
            if (dx * dx + dy * dy <= 4.0) {
                far_source_i = (u32(sy) * params.width + u32(sx)) * 4u;
            }
        }
        var own_share = 1.0;
        if (far_source_i != source_i) {
            let own = vec2<i32>(gid.xy);
            own_share = 1.0 - front_step(own) * (1.0 - clean_share(own, far_seed));
        }
        for (var c = 0u; c < 4u; c += 1u) { prepared[output_i + 4u + c] = mix(source[far_source_i + c], source[source_i + c], own_share); }
        prepared[output_i + 9u] = coc[pixel];
        prepared[output_i + 11u] = 1.0;
        if (params.measured == 0u) { compose_edge_mixture(vec2<i32>(gid.xy), output_i); }
        return;
    }
    let under = reaches_under(vec2<i32>(gid.xy));
    if (under > 0.0) {
        // All that there is where nothing else is known to lie behind. Otherwise it is mixed with that below.
        for (var c = 0u; c < 4u; c += 1u) { prepared[output_i + 4u + c] = source[source_i + c] * under; }
        prepared[output_i + 9u] = -coc[pixel];
        prepared[output_i + 11u] = under;
        seeds_out[seed_i] = SPAN_BESIDE;
        seeds_out[seed_i + 1u] = bitcast<u32>(under);
        if (under >= 1.0) { return; }
    }
    // The defocused far plate continues behind focused occluders as before.
    // Exact-focus color is used only beneath a positive defocused near layer;
    // copying it into focused pixels would spread that silhouette through mips.
    // It must also be nearer than the far plate: preferring it over a closer far
    // surface switches plates at the reach and draws a line there.
    var continuation_x = sx;
    var continuation_y = sy;
    var continuation_is_focused = false;
    // Focus seeds exclude a one-pixel edge neighborhood; allow that inset
    // and the half-pixel aperture tent when deciding whether to fill the plate.
    let focus_reach = params.max_radius + 2.5;
    var use_focus = focus_sx >= 0 && focus_sy >= 0;
    let focus_offset = seed_offset(packed_focus, focus_seed, true, vec2<i32>(gid.xy));
    let far_offset = seed_offset(seeds_in[seed_i], far_seed, false, vec2<i32>(gid.xy));
    if (use_focus) {
        let seed_coc = focused_coc(packed_focus, focus_seed);
        let seed_distance = length(focus_offset);
        use_focus = coc[pixel] > hides_from(seed_coc)
            && (seed_coc <= 0.0 || seed_distance <= REVEALED_REACH * coc[pixel] + REVEALED_MARGIN);
    }
    if (use_focus) {
        let focus_dist2 = dot(focus_offset, focus_offset);
        let nearest = sx < 0 || sy < 0 || focus_dist2 <= dot(far_offset, far_offset);
        if (nearest && focus_dist2 <= focus_reach * focus_reach) {
            continuation_x = focus_sx;
            continuation_y = focus_sy;
            continuation_is_focused = true;
        }
    }
    if (continuation_x < 0 || continuation_y < 0) { return; }
    let dx = select(far_offset.x, focus_offset.x, continuation_is_focused);
    let dy = select(far_offset.y, focus_offset.y, continuation_is_focused);
    let distance_to_silhouette = max(sqrt(dx * dx + dy * dy) - 1.0, 0.0);
    var inside = true;
    let behind = abs(back_coc_at(vec2<i32>(continuation_x, continuation_y), &inside));
    let is_opaque = source[source_i + 3u] >= 0.999;
    let continuation_reach = select(params.max_radius, focus_reach, continuation_is_focused);
    if (dx * dx + dy * dy > continuation_reach * continuation_reach) { return; }
    // Under an opaque surface nothing shows but what its blur and that of the surface behind it uncover at its edges.
    if (is_opaque) {
        let revealed = REVEALED_REACH * abs(coc[pixel]) + REVEALED_BEHIND * behind + REVEALED_MARGIN;
        if (dx * dx + dy * dy > revealed * revealed) { return; }
    }
    // A surface that runs through the focal plane hides nothing. Copying its
    // focused row under its own blur draws that row's texture as sharp blocks,
    // so it continues as itself, blurred only as far as the crossing: a wider
    // disc would bleed the foreground into the focused row.
    var ramp = 0.0;
    if (coc[pixel] > 0.5 || params.measured == 0u) {
        ramp = ramp_weight(vec2<i32>(continuation_x, continuation_y), vec2<i32>(gid.xy));
    }
    let around = light_around(vec2<i32>(gid.xy));
    var blur = vec2<f32>(0.0);
    var blend = blended_continuation(vec2<i32>(gid.xy), max(sqrt(dx * dx + dy * dy), 1.0), use_focus, params.max_radius, focus_reach, around, &blur);
    let span = spanned_continuation(vec2<i32>(gid.xy), vec2<i32>(continuation_x, continuation_y), abs(blend.coc), false);
    let wide = guess_width(vec2<i32>(gid.xy), vec2<f32>(dx, dy));
    var calm = 1.0 - smoothstep(GUESS_SHARP.x, GUESS_SHARP.y, abs(blend.coc));
    // Farther in, only a very wide surface counts.
    let reaches = select(SEEN_NEAR.y, SEEN_FAR.y, wide > 0.0);
    if (calm > 0.0 && dx * dx + dy * dy < reaches * reaches) { calm *= ring_width(vec2<i32>(gid.xy), vec2<f32>(dx, dy)); } else { calm = 0.0; }
    if (span.share < 1.0) {
        let plain = blend.color.rgb;
        blend = lined_continuation(vec2<i32>(gid.xy), vec2<i32>(continuation_x, continuation_y), blend, blur, around);
        blend = bridged_continuation(vec2<i32>(gid.xy), sqrt(dx * dx + dy * dy), blend);
        if (calm > 0.0) {
            let change = abs(blend.color.rgb - plain);
            let light = max(blend.color.rgb, plain);
            let line = max(max(change.r, change.g), change.b) / max(max(max(light.r, light.g), light.b), 1.0e-6);
            // Late, so that a bar half as wide as a cube does not smear yet.
            let far = wide * wide * wide * (1.0 - smoothstep(SEEN_LINE.x, SEEN_LINE.y, line));
            blend.color = mix(blend.color, seen_beside(vec2<i32>(gid.xy), vec2<f32>(dx, dy), far, blend.color), calm);
        }
    }
    blend = mixed_light(blend, span.surface, span.share, around);
    // Where the nearest seed is the pixel's own surface, on the far side of the focal plane, it continues as itself and stays in
    // its pixel. With the blur of the space farther behind, the light of the slat filled the gap beside it, and with its own
    // blur that counted twice there. Mixed by light: by area alone it kept some of the blur of the dark space.
    if (params.measured != 0u && coc[pixel] < LEAST_COC + SEED_EDGE_STEP) {
        let nearest = pixel_index(u32(continuation_x), u32(continuation_y));
        if (coc[nearest] < 0.0 && !is_split(nearest)) {
            let same = 1.0 - beyond(coc[nearest], coc[pixel]);
            blend = mixed_light(blend, Continuation(source_at(vec2<i32>(gid.xy)), -PIXEL_DISC), same, around);
        }
    }
    if (under > 0.0) {
        blend = mixed_light(blend, Continuation(source_at(vec2<i32>(gid.xy)), -coc[pixel]), under, around);
        // The search for a span has written over the mark.
        seeds_out[seed_i] = SPAN_BESIDE;
        seeds_out[seed_i + 1u] = bitcast<u32>(under);
    }
    // Far seeds lie up to two pixels before the crossing; one of them is already subtracted.
    let ramp_coc = -min(coc[pixel], max(distance_to_silhouette - 1.0, 0.0));
    var ramp_plate = vec4<f32>(0.0);
    if (ramp > 0.0) { ramp_plate = ramp_color(vec2<i32>(gid.xy), -ramp_coc); }
    // The continuation fades out towards its reach rather than ending: seen through a thin, blurred near layer,
    // its end drew a hard line (a step of 0.5 in alpha on the alpha_edges fixture).
    // Under an opaque layer that end never shows, and fading it out left the lens empty beside the edges of the layer.
    let reach_fade = select(1.0 - smoothstep(BLEND_FADE_START * continuation_reach, continuation_reach, sqrt(dx * dx + dy * dy)), 1.0, is_opaque);
    for (var c = 0u; c < 4u; c += 1u) {
        prepared[output_i + 4u + c] = mix(blend.color[c] * reach_fade, ramp_plate[c], ramp);
    }
    blend.coc = soften_guess(vec2<i32>(gid.xy), length(vec2<f32>(dx, dy)), wide, blend.coc);
    prepared[output_i + 9u] = mix(blend.coc, ramp_coc, ramp);
    prepared[edge_i] = distance_to_silhouette;
    prepared[output_i + 11u] = 1.0;
}

// Takes from the near layer of a surface what is joined beside it, once all pixels have looked for something to join: those
// beside this one have mostly found it then.
@compute @workgroup_size(8, 8, 1)
fn compose_beside(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) { return; }
    let pixel = pixel_index(gid.x, gid.y);
    let output_i = pixel * 12u;
    if (seeds_out[pixel * SEEDS_PER_PIXEL] == SCRAP) {
        prepared[output_i + 9u] = scrap_coc(prepared[output_i + 9u], bitcast<f32>(seeds_out[pixel * SEEDS_PER_PIXEL + 1u]));
        return;
    }
    var under = 0.0;
    if (seeds_out[pixel * SEEDS_PER_PIXEL] == SPAN_BESIDE) { under = bitcast<f32>(seeds_out[pixel * SEEDS_PER_PIXEL + 1u]); }
    if (under > 0.0) {
        let kept = 1.0 - under * joined_beside(vec2<i32>(gid.xy), 1, 2);
        for (var c = 0u; c < 4u; c += 1u) { prepared[output_i + c] *= kept; }
        prepared[output_i + 10u] *= kept;
    }
    // The blur of the pixels that give way reaches as far again. There the far layer holds the surface itself as well, not what it
    // hides: the light of a ruler behind the mat showed as a pale streak beside it.
    let own = coc[pixel];
    if (under >= 1.0 || own <= 0.5 || !foreground(own) || is_split(pixel)) { return; }
    let share = (1.0 - under) * joined_beside(vec2<i32>(gid.xy), 3, 4);
    if (share <= 0.0) { return; }
    let color = source_at(vec2<i32>(gid.xy));
    for (var c = 0u; c < 4u; c += 1u) { prepared[output_i + 4u + c] = mix(prepared[output_i + 4u + c], color[c], share); }
    prepared[output_i + 9u] = mix(prepared[output_i + 9u], -own, share);
    prepared[output_i + 11u] = max(prepared[output_i + 11u], share);
}

// Width in pixels of a surface up to which what it hides stays as sharp as its guess, and from which the guess is softened
// fully. What runs on behind a narrow bar is seen on both sides of it. The same as in `backs.rs`.
const GUESS_WIDTH: vec2<f32> = vec2<f32>(20.0, 32.0);
// Distances in pixels to the nearest visible background from which the softening starts, and from which it grows as fast as
// the distance. The guess joins what is seen without a seam: up to 4 pixels from a background in focus it is blurred by
// less than a pixel. In `backs.rs` both are a pixel less, as the seeds here lie a pixel before the edge.
const GUESS_START: vec2<f32> = vec2<f32>(2.0, 8.0);
// Blur radius in pixels that the softening nears deep inside. That is enough to hide the scraps, and with more a long edge
// that runs on behind a very wide surface got a bulge. The same as in `backs.rs`.
const GUESS_MOST: f32 = 12.0;

// Blur radius in pixels of the background up to which its guess behind a wide surface is led over to what is seen beside it, and
// from which not at all. Where the background is sharp, a guess that misses that colour showed the outline of the surface as a
// hard, stepped line. The same as in `backs.rs`.
const GUESS_SHARP: vec2<f32> = vec2<f32>(1.0, 3.0);
// Reach in pixels past the nearest visible background of the average that joins the guess to what is seen right beside it, and
// distances in pixels to the background up to which it counts fully, and from which not at all.
const SEEN_REACH: f32 = 4.0;
const SEEN_NEAR: vec2<f32> = vec2<f32>(3.0, 6.0);
// The same behind a surface so wide that nobody can know what it hides, and how much it counts there at most: a line that ends
// at the surface has to run on, and what is seen of a thin one must not fill all that lies behind.
const SEEN_FAR: vec2<f32> = vec2<f32>(6.0, 18.0);
const SEEN_FAR_MOST: f32 = 0.5;
// Light, as a multiple of the guess and of what is usual around it, from which what is seen hardly counts for that average. A
// thin bright leg that ends at the edge of a desk lit up what the desk hides beside it, as a hook at its end. As in `backs.rs`.
const SEEN_LIMIT: f32 = 3.5;
// Share of what is seen beside the surface that is brighter than that from which it starts to count after all, and from which it
// counts entirely: so much of it is no thin leg but a broad surface, and it is really there.
const SEEN_BROAD: vec2<f32> = vec2<f32>(0.3, 0.6);
// Change that the lines which run on behind the surface make to the guess, as a part of its light, from which that starts to
// count less, and from which it does not count.
const SEEN_LINE: vec2<f32> = vec2<f32>(0.3, 0.6);
// Radius in pixels of the ring that tells whether a surface is wide, how deep inside the surface its centre lies, and the
// share of the ring on the surface up to which it counts as narrow, and from which as wide. The same as in `backs.rs`.
const RING: f32 = 8.0;
const RING_DEPTH: f32 = 13.0;
const RING_SHARE: vec2<f32> = vec2<f32>(0.65, 0.95);
// Points on the ring, and directions in which it is tried. Both are 30 degrees apart.
const RING_POINTS: i32 = 12;
const RING_TURNS: i32 = 5;
// Cosine and sine of these 30 degrees.
const RING_ANGLE: vec2<f32> = vec2<f32>(0.8660254, 0.5);

// Returns how much the surface at `pixel` is so wide that nobody can know what it hides, from 0 to 1, measured straight
// across from `nearest`, the offset to the nearest visible background.
fn guess_width(pixel: vec2<i32>, nearest: vec2<f32>) -> f32 {
    let away = length(nearest);
    if (away <= 0.0) { return 0.0; }
    let own = coc[pixel_index(u32(pixel.x), u32(pixel.y))];
    var width = away;
    for (var step = 1.0; width < GUESS_WIDTH.y; step += 1.0) {
        var inside = true;
        let other = coc_at(pixel - vec2<i32>(round(nearest / away * step)), &inside);
        if (inside && own > hides_from(other)) { break; }
        width = away + step;
    }
    return smoothstep(GUESS_WIDTH.x, GUESS_WIDTH.y, width);
}

// Returns `offset` turned by [`RING_ANGLE`].
fn turned(offset: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(offset.x * RING_ANGLE.x - offset.y * RING_ANGLE.y, offset.x * RING_ANGLE.y + offset.y * RING_ANGLE.x);
}

// Returns how much a whole ring fits into the surface at `pixel`, from 0 to 1. It fits at the corner of a cube too, where the
// way straight across is short, and not where two hairs cross, where that way may run along one of them.
fn ring_width(pixel: vec2<i32>, nearest: vec2<f32>) -> f32 {
    let away = length(nearest);
    if (away <= 0.0) { return 0.0; }
    let own = coc[pixel_index(u32(pixel.x), u32(pixel.y))];
    // From two turns to one side to two turns to the other.
    let inwards = nearest / -away * max(RING_DEPTH - away, 0.0);
    var centre = vec2<f32>(inwards.x * RING_ANGLE.y + inwards.y * RING_ANGLE.x, inwards.y * RING_ANGLE.y - inwards.x * RING_ANGLE.x);
    var most = 0.0;
    for (var turn = 0; turn < RING_TURNS; turn += 1) {
        var around = vec2<f32>(RING, 0.0);
        var count = 0.0;
        for (var point = 0; point < RING_POINTS; point += 1) {
            var inside = true;
            let position = pixel + vec2<i32>(round(centre + around));
            let other = coc_at(position, &inside);
            if (!inside) {
                count += 1.0;
            } else if (own <= hides_from(other)) {
                // A pane that shows what is behind it counts only in part.
                let index = pixel_index(u32(position.x), u32(position.y));
                count += select(1.0, prepared[index * 12u + 10u], is_split(index));
            }
            around = turned(around);
        }
        most = max(most, count);
        if (most >= RING_SHARE.y * f32(RING_POINTS)) { break; }
        centre = turned(centre);
    }
    return smoothstep(RING_SHARE.x, RING_SHARE.y, most / f32(RING_POINTS));
}

// Returns `guess`, the colour behind `pixel`, led over to what is seen around `nearest`, the offset to the nearest visible
// background, `deep` behind the surface from 0 to 1. The seeds lie a pixel before the edge, so the guess alone passed over a
// strip that is seen only there. The average is taken around the pixel and not around `nearest`, which jumps from one spot to
// another as the focus or the camera moves: the colour jumped along with it.
fn seen_beside(pixel: vec2<i32>, nearest: vec2<f32>, deep: f32, guess: vec4<f32>) -> vec4<f32> {
    let away = length(nearest);
    let far = SEEN_FAR_MOST * deep * (1.0 - smoothstep(SEEN_FAR.x, SEEN_FAR.y, away));
    let share = max(1.0 - smoothstep(SEEN_NEAR.x, SEEN_NEAR.y, away), far);
    if (share <= 0.0) { return guess; }
    let own = coc[pixel_index(u32(pixel.x), u32(pixel.y))];
    let radius = away + SEEN_REACH;
    let reach = i32(radius);
    let limit = max(SEEN_LIMIT * sqrt(brightest(guess) * max(light_around(pixel), 0.0)), 1.0e-6);
    let roots = sqrt(max(guess, vec4<f32>(0.0)));
    var all = vec4<f32>(0.0);
    var kept = 0.0;
    var sum = vec4<f32>(0.0);
    var weight_sum = 0.0;
    for (var dy = -reach; dy <= reach; dy += 1) {
        let half = i32(sqrt(max(radius * radius - f32(dy * dy), 0.0)));
        for (var dx = -half; dx <= half; dx += 1) {
            let position = pixel + vec2<i32>(dx, dy);
            if (any(position < vec2<i32>(0)) || position.x >= i32(params.width) || position.y >= i32(params.height)) { continue; }
            let square = f32(dx * dx + dy * dy);
            let fade = max(1.0 - square / (radius * radius), 0.0);
            if (square <= 0.0 || fade <= 0.0) { continue; }
            let other = pixel_index(u32(position.x), u32(position.y));
            var weight = fade * fade / (square * square);
            var color = vec4<f32>(0.0);
            if (is_split(other)) {
                let far_i = other * 12u + 4u;
                if (own <= hides_from(abs(prepared[far_i + 5u]))) { continue; }
                weight *= 1.0 - prepared[far_i + 6u];
                color = vec4<f32>(prepared[far_i], prepared[far_i + 1u], prepared[far_i + 2u], prepared[far_i + 3u]);
            } else {
                if (own <= hides_from(coc[other])) { continue; }
                color = source_at(position);
            }
            weight_sum += weight;
            // As square roots, in which a bright one counts for less.
            let change = sqrt(max(color, vec4<f32>(0.0))) - roots;
            all += weight * change;
            let counts = weight / (1.0 + pow(min(brightest(color) / limit, 10.0), 8.0));
            kept += counts;
            sum += counts * change;
        }
    }
    if (weight_sum <= 1.0e-6) { return guess; }
    let broad = smoothstep(SEEN_BROAD.x, SEEN_BROAD.y, 1.0 - kept / weight_sum);
    let joined = roots + mix(sum, all, broad) / weight_sum * share;
    return joined * joined;
}

// Returns the CoC of the hidden background at `pixel`, blurred more the farther the nearest visible background is, `away`
// pixels, behind a surface that is `wide`. Nobody can know what a wide surface hides: sharp, the guess drew scraps of detail
// that are not there.
fn soften_guess(pixel: vec2<i32>, away: f32, wide: f32, background: f32) -> f32 {
    if (away <= 0.0) { return background; }
    let own = coc[pixel_index(u32(pixel.x), u32(pixel.y))];
    let grown = away * smoothstep(GUESS_START.x, GUESS_START.y, away);
    let guess = grown * GUESS_MOST / (grown + GUESS_MOST) * wide;
    // Not more than what hides it: a region of the frame is rendered with a border only as wide as the largest blur.
    return -min(sqrt(background * background + guess * guess), max(abs(own), abs(background)));
}

// How surely the blur of the pixel at `position`, in front of the focal plane, reaches under a more blurred surface. Such a
// pixel is its own background as well: the part of its surface that continues there is only as wide as what hides it,
// and light from further behind showed around it, as notches where hairs cross an edge.
fn reaches_under(position: vec2<i32>) -> f32 {
    let own = coc[pixel_index(u32(position.x), u32(position.y))];
    if (own <= 0.5) { return 0.0; }
    var balance = 0;
    for (var ring = 1; ring <= 2; ring += 1) {
        let reach = max(own, 1.0) * 0.5 * f32(ring) + 1.0;
        for (var k = 0; k < 4; k += 1) {
            let offset = vec2<i32>(round(BLEND_DIRECTIONS[k] * reach));
            var inside = true;
            let ahead = coc_at(position + offset, &inside);
            let behind = coc_at(position - offset, &inside);
            // The two sides of a surface that recedes evenly differ by as much from the pixel; nothing hides it.
            if (!inside || abs(ahead + behind - 2.0 * own) <= RAMP_RATIO * abs(ahead - behind)) { continue; }
            if (own > hides_from(ahead)) { balance -= 1; }
            if (own > hides_from(behind)) { balance -= 1; }
            if (ahead > hides_from(own)) { balance += 1; }
            if (behind > hides_from(own)) { balance += 1; }
        }
    }
    if (balance > 0) { return 1.0; }
    return seen_behind_edge(position, own);
}

// Pixels past the reach of its blur in which a surface looks for its continuation: what hides it has soft edges. And those
// past that over which what it finds counts less and less.
const SEEN_MARGIN: f32 = 2.0;
const SEEN_FADE: f32 = 2.0;
// Largest blur that counts for that reach, as every pixel on the way is looked at.
const SEEN_BLUR: f32 = 14.0;
// Least distance in pixels at which it looks. Right beside a hair, the one that crosses behind it took itself for its own
// background, and grew.
const SEEN_LEAST: f32 = 2.5;
// How much one such pixel counts. With one alone being enough, the surface flickered with each that came and went at an edge.
const SEEN_ONE: f32 = 0.5;

// How surely the surface of the pixel at `position`, with the blur `own`, continues behind what is in front of it, from 0 to
// 1: whether split pixels within reach of that blur hold the same surface as their back. Two looks in each direction, at
// distances that grew with the blur and were rounded to whole pixels, missed a thin rail at one blur and found it at the
// next: in a focus pull it jumped along its whole length.
fn seen_behind_edge(position: vec2<i32>, own: f32) -> f32 {
    if (params.measured == 0u) { return 0.0; }
    let sure = clamp(own, 1.0, SEEN_BLUR) + SEEN_MARGIN;
    let reach = sure + SEEN_FADE;
    let alike = 0.5 + 0.1 * own;
    var share = 0.0;
    for (var k = 0; k < 8; k += 1) {
        let stride = vec2<i32>(round(BLEND_DIRECTIONS[k]));
        let long = length(vec2<f32>(stride));
        for (var i = i32(ceil(SEEN_LEAST / long)); f32(i) * long < reach; i += 1) {
            let other = position + i * stride;
            if (any(other < vec2<i32>(0)) || other.x >= i32(params.width) || other.y >= i32(params.height)) { break; }
            let pixel = pixel_index(u32(other.x), u32(other.y));
            if (prepared[params.width * params.height * 12u + pixel] != SPLIT_IN_FRONT) { continue; }
            // Two sheets of one surface lie close behind each other, and neither continues behind anything there: taken as
            // hidden, the slats of a blind filled the dark gaps between them for a few frames of a focus pull.
            if (coc[pixel] <= hides_from(own)) { continue; }
            let same = 1.0 - smoothstep(alike, 1.5 * alike, abs(prepared[pixel * 12u + 9u] + own));
            let near = 1.0 - smoothstep(sure, reach, f32(i) * long);
            share += SEEN_ONE * hidden_share(own, coc[pixel]) * same * near;
        }
    }
    return min(share, 1.0);
}

// Workgroups of 64 pixels in a row of `split_pixels`. Matches `SPLIT_ROW` in the runner.
const SPLIT_ROW: u32 = 1024u;
// Most that the front may cover of a split pixel whose back continues behind solid pixels. What shows past a larger
// front is often its own far side, which drew bright ragged lines beside blurred pipes.
const SPLIT_SEED_COVERAGE: f32 = 0.02;
// Part of a pixel that its front covers, from which its far back counts less as such a seed, and from which not at all.
const OPEN_SEED: vec2<f32> = vec2<f32>(0.2, 1.0);
// How much a far pixel counts that lies beside a front and shows one surface alone, and one whose front is far as well.
const EDGE_SEED: f32 = 1.0;
const GLASS_SEED: f32 = 1.0;
// How many times the blur of such a front that of the back is from which it starts to count, and from which it does so fully.
const FAR_SEED: vec2<f32> = vec2<f32>(1.5, 3.0);
const LEAST_SEED: f32 = 0.02;
// The most that such a seed counts in the search. A pixel that shows nothing but a far surface goes before it, unless it lies
// clearly farther away: counted in full, the seeds beside chrome legs pushed out better ones and smeared what the legs hide.
const SEARCH_SEED_MOST: f32 = 0.5;
// Part of a split pixel that its front covers from which that starts to hold, and from which it does so fully.
const SEARCH_SEED_COVER: vec2<f32> = vec2<f32>(0.02, 0.1);

// Most that the front may cover of a split pixel whose back, in front of the focal plane, continues behind the solid pixels
// beside it. Without these the nearest known pixel was a bright rail farther off, which lit up the edge of a dark post.
// Past a larger front too few samples are left to tell the colour. The brighter the back, the sooner it is passed over, down
// to the second value: the end of a chrome leg, half hidden, glowed far beyond the leg behind the wood in front of it.
const SPLIT_FOCUS_COVERAGE: vec2<f32> = vec2<f32>(0.7, 0.25);
const SPLIT_FOCUS_LIGHT: f32 = 2.4;
// Blur of the front of such a pixel, less half a pixel, relative to that of its back, from which the back starts to count, and
// from which it counts fully. Closer than that, such pixels left black specks on the leg of a chair.
const CLEARLY_BEHIND: vec2<f32> = vec2<f32>(2.6, 3.4);
// Blur of such a back, as a part of the blur in front of it, from which it starts to count beside the surfaces that show, and
// from which it counts fully. One that has only just passed through the focal plane gave all that a desk hides the colour of
// the end of a rail at once. Fully only from more blur on, a bright rail beside a wire lit up the edge of a post, where only
// the pixels behind the wire knew the dark seat.
const BACK_BLUR: vec2<f32> = vec2<f32>(0.05, 0.2);
// The most blur in pixels of the front that this and `BACK_BLUR_AMONG` go by. Behind hair blurred by 100 pixels a board counted from
// 5 pixels on, and among other backs from 10, but had stopped being a far seed at 4 and a fresh back at 3: in between, a lamp that
// the board hides filled all that is behind the hair.
const BACK_FRONT_MOST: f32 = 8.0;
// The same where the search weighs one back against another. These change places more slowly: as fast as beside the surfaces
// that show, the end of a rail behind a seat went out between two frames. Only the search: in the blend of what it finds, the
// slats of a blind flickered with it.
const BACK_BLUR_AMONG: vec2<f32> = vec2<f32>(0.1, 0.5);
// Blur in pixels up to which a back that has just passed through the focal plane still counts fully against the others, as it
// did right before, and from which only by `BACK_BLUR_AMONG`. Without it the light beside the leg of a chair lost a quarter of
// its brightness in one frame.
const BACK_FRESH: vec2<f32> = vec2<f32>(1.0, 3.0);
// Blur in pixels of a back that has just passed through the focal plane, up to which it fully stays the far seed that it was, and
// from which it is none. Gone at once, the light beside the leg of a chair lost a third of its width in one step. With more
// blur such seeds made the lamps behind a string brighter.
const BACK_LEFT: vec2<f32> = vec2<f32>(1.0, 4.0);
// Pixels that a back which counts half is taken for farther away than it is. The less it counts the farther, so that it gives
// way to the seeds around it bit by bit: with a limit, all that it fills changed in one frame of a focus pull.
const BACK_DETOUR: f32 = 4.0;

// How much the back of a split pixel, with a CoC of `back`, counts as a seed beside a surface with a CoC of `front`: as a
// `focused` one, or as the far one that it was until it passed through the focal plane. The smallest blurs are all raised to
// half a pixel and count as none.
fn back_share(back: f32, front: f32, focused: bool) -> f32 {
    let behind = clearly_behind(back, front);
    return behind * select(1.0 - smoothstep(BACK_LEFT.x, BACK_LEFT.y, back), risen_back(back, front, BACK_BLUR), focused);
}

// The same for a focused one beside other backs.
fn back_share_among(back: f32, front: f32) -> f32 {
    let fresh = 1.0 - smoothstep(BACK_FRESH.x, BACK_FRESH.y, back);
    return clearly_behind(back, front) * max(fresh, risen_back(back, front, BACK_BLUR_AMONG));
}

fn clearly_behind(back: f32, front: f32) -> f32 {
    return smoothstep(CLEARLY_BEHIND.x, CLEARLY_BEHIND.y, max(front - PIXEL_DISC, 0.0) / max(back, 1.0e-3));
}

fn risen_back(back: f32, front: f32, limits: vec2<f32>) -> f32 {
    return smoothstep(limits.x, limits.y, max(back - PIXEL_DISC, 0.0) / clamp(front, 1.0e-3, BACK_FRONT_MOST));
}

// Gives every pixel in `behind` its two real parts: what lies in front of the focal plane to the near layer, with the
// coverage it has, and the rest to the far layer, each with its own CoC. One CoC for the whole pixel left the bright
// background of a thinly covered pixel sharp in front of its own blur, or blurred a sharp rail behind a fence.
// Runs before everything else: where the seeds go depends on what is split.
@compute @workgroup_size(64, 1, 1)
fn split_pixels(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.y * SPLIT_ROW * 64u + gid.x;
    if (index >= params.behind_count) { return; }
    let back = behind[index];
    let pixel_count = params.width * params.height;
    if (back.pixel >= pixel_count) { return; }
    let source_i = back.pixel * 4u;
    let output_i = back.pixel * 12u;
    let mixed = vec4<f32>(source[source_i], source[source_i + 1u], source[source_i + 2u], source[source_i + 3u]);
    if (back.front_is_far >= FRONT_DOUBTED) {
        for (var c = 0u; c < 4u; c += 1u) { prepared[output_i + 4u + c] = back.color[c]; }
        prepared[output_i + 9u] = -abs(back.coc);
        prepared[output_i + 10u] = f32(back.front_is_far - FRONT_DOUBTED) / DOUBT_STEPS;
        prepared[pixel_count * 12u + back.pixel] = DOUBTED;
        return;
    }
    let front = max(mixed - back.color * (1.0 - back.front_coverage), vec4<f32>(0.0));
    for (var c = 0u; c < 4u; c += 1u) {
        prepared[output_i + c] = front[c];
        prepared[output_i + 4u + c] = back.color[c];
    }
    prepared[output_i + 8u] = max(coc[back.pixel], 0.0);
    // The far layer holds a surface in front of the focal plane, such as a seat behind a wire, with the blur of a far one.
    prepared[output_i + 9u] = -abs(back.coc);
    prepared[output_i + 10u] = back.front_coverage;
    prepared[output_i + 11u] = 1.0;
    prepared[pixel_count * 12u + back.pixel] = select(select(SPLIT_PIXEL, SPLIT_IN_FRONT, back.coc > 0.0), SPLIT_FAR_FRONT, back.front_is_far != 0u);
}

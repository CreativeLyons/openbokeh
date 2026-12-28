// Authored convolution for every Adaptive GPU quality tier.
// One explicit resource contract covers circular and spatial apertures.

struct AdaptiveGatherSettings {
    frame: vec4<u32>,
    tile_origin: vec2<u32>,
    source_opaque: u32,
    // Column and row of the first workgroup of a job, 16 bits each: one for a part of the frame starts at that part.
    first_group: u32,
    samples: vec4<u32>,
    radius: vec4<f32>,
};

struct ConvolveSettings {
    process_region: vec4<i32>,
    full_region: vec4<i32>,
    resolution: vec2<u32>,
    filter_resolution: vec2<u32>,
    center: vec2<f32>,
    flags: u32,
    non_uniform_flags: u32,
    samples: u32,
    pixel_aspect: f32,
    size: f32,
    max_size: f32,
    catseye_amount: f32,
    catseye_gamma: f32,
    catseye_softness: f32,
    astigmatism_amount: f32,
    astigmatism_gamma: f32,
    barndoors_amount: f32,
    barndoors_gamma: f32,
    barndoors_top: f32,
    barndoors_bottom: f32,
    barndoors_left: f32,
    barndoors_right: f32,
    filter_aspect_ratio_normalizer: f32,
    image_elements: u32,
    ring_distance: f32,
    filter_aspect_ratio: f32,
    pixel_aspect_normalizer: f32,
    full_size_scale: f32,
    axial_aberration_amount: f32,
    axial_aberration_type: i32,
    spherical_amount: f32,
    axial_near_scale: vec4<f32>,
    axial_far_scale: vec4<f32>,
    aperture_weight: vec4<f32>,
    coma_boxes: array<vec4<f32>, 64>,
};

// Stored sums of a tree node. Where it lies is in `topology`, which the near
// and far trees share and which depends on the frame size only; keeping it out
// of the nodes halves what a visit reads and measured 12% to 16% of a plain
// disc frame on Metal.
struct NodeSums {
    weighted_premul: vec4<f32>,
    coc_min: f32,
    coc_max: f32,
    weighted_valid: f32,
    occupied_area: f32,
};

// A node with its place: exclusive preorder end of its subtree, and the half
// size of its block with one flag per leaf child in the top four bits.
struct IntegralNode {
    weighted_premul: vec4<f32>,
    bounds: vec4<u32>,
    subtree_end: u32,
    leaves: u32,
    coc_min: f32,
    coc_max: f32,
    weighted_valid: f32,
    occupied_area: f32,
};

struct ApertureBounds {
    min: vec4<f32>,
    max: vec4<f32>,
};

struct LayerSample {
    color: vec4<f32>,
    coc: f32,
    valid: f32,
};

struct IntegralPixel {
    premul: vec4<f32>,
    coc: f32,
    valid: f32,
    occupied: f32,
};

struct LensIntegral {
    premul: vec4<f32>,
    valid: vec4<f32>,
    presence: vec4<f32>,
};

// What the nearer far surfaces leave visible at a pixel, as described at
// FAR_FILL_BINS. They fill the lens within the bin `full`, of whose sources the
// part `visible` is seen; nothing is hidden while `full` is FAR_FILL_BINS.
// `eclipse` is the CoC range of the near surfaces that cut rays (ECLIPSED).
struct FarOcclusion {
    full: f32,
    visible: f32,
    eclipse: vec2<f32>,
};

struct LocalIntegral {
    premul: vec4<f32>,
    local_weight: vec4<f32>,
    support_weight: vec4<f32>,
    occupied_support: vec4<f32>,
    // Weight that the front layer has of the surface that both layers share, see `split_share`.
    split_weight: vec4<f32>,
};

struct ApertureRange {
    min: vec4<f32>,
    max: vec4<f32>,
    valid: bool,
};

struct NodeClass {
    empty_mask: u32,
    accept_mask: u32,
    coefficient: vec4<f32>,
};

struct NonUniformValue {
    opacity: f32,
    offset: vec2<f32>,
};

struct Interval {
    lo: f32,
    hi: f32,
};

@group(0) @binding(0) var<uniform> settings: AdaptiveGatherSettings;
@group(0) @binding(1) var linear_sampler: sampler;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var source: texture_2d<f32>;
@group(0) @binding(4) var near_color: texture_2d<f32>;
@group(0) @binding(5) var far_color: texture_2d<f32>;
@group(0) @binding(6) var near_metadata: texture_2d<f32>;
@group(0) @binding(7) var far_metadata: texture_2d<f32>;
@group(0) @binding(8) var<storage, read> tile_classes: array<u32>;
@group(0) @binding(9) var<storage, read> sample_offsets: array<f32>;
@group(0) @binding(10) var<storage, read> near_search_radii: array<f32>;
@group(0) @binding(11) var<uniform> lens: ConvolveSettings;
@group(0) @binding(12) var<storage, read> near_nodes: array<NodeSums>;
@group(0) @binding(13) var<storage, read> far_nodes: array<NodeSums>;
@group(0) @binding(14) var aperture: texture_2d_array<f32>;
@group(0) @binding(15) var<storage, read> aperture_bounds: array<ApertureBounds>;
@group(0) @binding(16) var<storage, read> topology: array<vec4<u32>>;
// Foreground map of the whole frame, or a placeholder without ECLIPSED.
@group(0) @binding(19) var near_map: texture_2d<f32>;

override PLAIN_CIRCLE: bool = false;
override FUSED_CAPPED_CIRCLE: bool = false;
// Whether the far occlusion pass may gather a disc and add up its fill in one walk, see `far_disc_bins`. A CPU has
// walks of its own for both.
override FUSED_FAR: bool = false;
// Whether the exact gather runs twice, first for every second pixel and then for what `adaptive_refine.wgsl` left over;
// see `sparse_block`.
override SPARSE_GATHER: bool = false;
// Pipelines created with LENS_SPECIALIZED carry the flags that switch whole
// lens features as constants, so the paths of disabled features are compiled
// out; that measured 36% to 67% of an Accurate frame on Metal. The other flags,
// and every flag of other pipelines, are read from the uniform.
// The streamed gather binds one source chunk; `circle_tree` walks the whole
// frame and must not serve it.
override STREAMED: bool = false;
override LENS_SPECIALIZED: bool = false;
// Blurred foreground surfaces cut into the bokeh of far sources (`near_eclipse`).
override ECLIPSED: bool = false;
override LENS_FLAGS: u32 = 0u;
override NON_UNIFORM_FLAGS: u32 = 0u;

const CHANNEL_MASK: u32 = 0x0fu;
const GLOBAL_IS_2D: u32 = 0x01u;
const GLOBAL_SIMPLE_DISC: u32 = 0x02u;
const GLOBAL_USE_NON_UNIFORM: u32 = 0x08u;
const GLOBAL_INVERSE_FOREGROUND: u32 = 0x10u;
const GLOBAL_AXIAL_ABERRATION: u32 = 0x20u;
const GLOBAL_INVERSE_Y: u32 = 0x40u;
const GLOBAL_MONOCHROME_APERTURE: u32 = 0x100u;
const NON_UNIFORM_BARNDOORS: u32 = 0x20u;
const NON_UNIFORM_SPHERICAL: u32 = 0x200u;

// 2D mode, simple disc, non-uniform effects, axial aberration and monochrome apertures.
const SPECIALIZED_LENS_BITS: u32 = 0x12bu;
// Catseye, astigmatism, barndoors, spherical aberration and coma enabled, and astigmatism turned.
const SPECIALIZED_NON_UNIFORM_BITS: u32 = 0x731u;
const NON_UNIFORM_COMA: u32 = 0x400u;
const NON_UNIFORM_ASTIGMATISM_TURNED: u32 = 0x100u;

fn lens_flags() -> u32 {
    if LENS_SPECIALIZED { return (lens.flags & ~SPECIALIZED_LENS_BITS) | LENS_FLAGS; }
    return lens.flags;
}

fn non_uniform_flags() -> u32 {
    if LENS_SPECIALIZED { return (lens.non_uniform_flags & ~SPECIALIZED_NON_UNIFORM_BITS) | NON_UNIFORM_FLAGS; }
    return lens.non_uniform_flags;
}

fn component(value: vec4<f32>, channel: u32) -> f32 {
    if channel == 0u { return value.x; }
    if channel == 1u { return value.y; }
    if channel == 2u { return value.z; }
    return value.w;
}

fn set_component(value: ptr<function, vec4<f32>>, channel: u32, x: f32) {
    if channel == 0u { (*value).x = x; }
    else if channel == 1u { (*value).y = x; }
    else if channel == 2u { (*value).z = x; }
    else { (*value).w = x; }
}

fn add_component(value: ptr<function, vec4<f32>>, channel: u32, x: f32) {
    if channel == 0u { (*value).x += x; }
    else if channel == 1u { (*value).y += x; }
    else if channel == 2u { (*value).z += x; }
    else { (*value).w += x; }
}

// Returns `value` with one channel replaced. Used instead of `set_component` on a struct
// member: naga 30.0.1's SPIR-V writer panics on pointers to struct members passed as call
// arguments.
fn with_component(value: vec4<f32>, channel: u32, x: f32) -> vec4<f32> {
    var updated = value;
    set_component(&updated, channel, x);
    return updated;
}

// Returns `value` with `x` added to one channel; see `with_component` for why this exists.
fn with_added_component(value: vec4<f32>, channel: u32, x: f32) -> vec4<f32> {
    var updated = value;
    add_component(&updated, channel, x);
    return updated;
}

fn channel_mask_vec(mask: u32) -> vec4<f32> {
    return vec4<f32>(
        select(0.0, 1.0, (mask & 1u) != 0u),
        select(0.0, 1.0, (mask & 2u) != 0u),
        select(0.0, 1.0, (mask & 4u) != 0u),
        select(0.0, 1.0, (mask & 8u) != 0u),
    );
}

fn texture_uv(position: vec2<f32>) -> vec2<f32> {
    return position / vec2<f32>(settings.frame.xy);
}

// Coordinates of frame `position` in layer mip `level`. A mip texel is centred
// on the 2^level frame pixels from its corner on, and the last texel of an odd
// side reaches over the leftover row, so the mip spans its texels times 2^level
// pixels, not the frame: frame coordinates drifted up to 12 pixels off at the
// bottom of a 540-row frame's fourth mip.
fn level_uv(position: vec2<f32>, level: f32) -> vec2<f32> {
    let texels = vec2<f32>(textureDimensions(near_color, u32(level)));
    return position / (texels * exp2(level));
}

// Whether a sample position lies on a frame pixel. The whole pixel area
// counts: the clamping sampler returns the border pixel itself in its outer
// half, and dropping that half lost up to 13% of a blurred border strip.
fn inside_frame(position: vec2<f32>) -> bool {
    return all(position >= vec2<f32>(0.0)) && all(position < vec2<f32>(settings.frame.xy));
}

fn sample_layer(position: vec2<f32>, sample_radius: f32, sample_count: u32, near: bool) -> LayerSample {
    if !inside_frame(position) {
        return LayerSample(vec4<f32>(0.0), 0.0, 0.0);
    }
    let uv = texture_uv(position);
    let samples_per_axis = select(1.0, select(8.0, 16.0, sample_count >= 256u), sample_count >= 64u);
    let footprint = max(sample_radius / samples_per_axis, 1.0);
    let lod = clamp(log2(footprint), 0.0, settings.radius.y);
    let lower_lod = floor(lod);
    let upper_lod = min(ceil(lod), settings.radius.y);
    let lod_fraction = select(0.0, fract(lod), upper_lod > lower_lod);
    var base_meta: vec4<f32>;
    if near { base_meta = textureSampleLevel(near_metadata, linear_sampler, uv, 0.0); }
    else { base_meta = textureSampleLevel(far_metadata, linear_sampler, uv, 0.0); }
    if lower_lod == 0.0 && lod_fraction == 0.0 && clamp(base_meta.y, 0.0, 1.0) <= 0.0 {
        return LayerSample(vec4<f32>(0.0), 0.0, 0.0);
    }
    let lower_uv = level_uv(position, lower_lod);
    let upper_uv = level_uv(position, upper_lod);
    var lower_color: vec4<f32>;
    var upper_color: vec4<f32>;
    var lower_meta: vec4<f32>;
    var upper_meta: vec4<f32>;
    if near {
        lower_color = textureSampleLevel(near_color, linear_sampler, lower_uv, lower_lod);
        upper_color = textureSampleLevel(near_color, linear_sampler, upper_uv, upper_lod);
        lower_meta = textureSampleLevel(near_metadata, linear_sampler, lower_uv, lower_lod);
        upper_meta = textureSampleLevel(near_metadata, linear_sampler, upper_uv, upper_lod);
    } else {
        lower_color = textureSampleLevel(far_color, linear_sampler, lower_uv, lower_lod);
        upper_color = textureSampleLevel(far_color, linear_sampler, upper_uv, upper_lod);
        lower_meta = textureSampleLevel(far_metadata, linear_sampler, lower_uv, lower_lod);
        upper_meta = textureSampleLevel(far_metadata, linear_sampler, upper_uv, upper_lod);
    }
    let color_value = mix(lower_color, upper_color, lod_fraction);
    let metadata_value = mix(lower_meta, upper_meta, lod_fraction);
    let valid = clamp(metadata_value.y, 0.0, 1.0);
    if valid <= 0.0 { return LayerSample(vec4<f32>(0.0), 0.0, 0.0); }
    return LayerSample(color_value / valid, metadata_value.x / valid, valid);
}

// Radius of each channel of a disc of signed `coc` under axial aberration. The CPU derives the channel scales of
// each CoC sign once (`ConvolveSettings::axial_radii`): choosing the offsets here for every source cost a fifth of
// a unified frame with axial aberration.
fn axial_radii(coc: f32) -> vec4<f32> {
    if PLAIN_CIRCLE || (lens_flags() & GLOBAL_AXIAL_ABERRATION) == 0u {
        return vec4<f32>(coc);
    }
    return coc * select(lens.axial_near_scale, lens.axial_far_scale, coc < 0.0);
}

// The colour that blurs like the alpha for `scales`, or the alpha itself if none does. Its weights serve the alpha too.
fn alpha_twin(scales: vec4<f32>) -> u32 {
    return select(select(select(3u, 2u, scales.w == scales.z), 0u, scales.w == scales.x), 1u, scales.w == scales.y);
}

fn axial_scale(coc_sign: f32, channel: u32) -> f32 {
    return component(axial_radii(coc_sign), channel) / coc_sign;
}

fn signed_pow(value: f32, exponent: f32) -> f32 {
    return sign(value) * pow(abs(value), exponent);
}

// Scale from pixel offsets to the round lens space of the bokeh. The CoC is
// scaled by the pixel aspect on the host, and the bokeh squeezed back along
// the wide axis, so it looks round at that pixel aspect. The footprint stays
// inside the disc of the CoC, which keeps every search radius conservative.
// Plain circles have a pixel aspect of one: the host does not select them
// otherwise.
fn pixel_aspect_scale() -> vec2<f32> {
    if PLAIN_CIRCLE { return vec2<f32>(1.0); }
    return vec2<f32>(
        select(1.0, lens.pixel_aspect, lens.pixel_aspect > 1.0),
        select(1.0, lens.pixel_aspect_normalizer, lens.pixel_aspect < 1.0),
    );
}

fn non_uniform(position: vec2<u32>, distance: vec2<f32>, coc: f32) -> NonUniformValue {
    return non_uniform_parts(position, distance, coc, true);
}

// Pixels from the middle of the frame to its edge per axis. Not the lens centre:
// that counts from the corner of the image, which may be smaller or larger than
// the frame.
fn screen_normalizer() -> vec2<f32> {
    return vec2<f32>(lens.resolution) * 0.5;
}

// -1 where the screen position runs against the pixel rows, else 1.
fn screen_inverse_y() -> f32 {
    return select(1.0, -1.0, (lens_flags() & GLOBAL_INVERSE_Y) != 0u);
}

// Screen position of the lens effects of the pixel at `distance` pixels from
// `position`. The edge of the frame is one whatever the pixel aspect.
fn lens_screen(position: vec2<u32>, distance: vec2<f32>) -> vec2<f32> {
    let real_position = vec2<f32>(lens.full_region.xy) + vec2<f32>(position);
    return (real_position + distance - lens.center) / screen_normalizer() * screen_inverse_y();
}

// Whether the lens effects include barndoors.
fn has_barndoors() -> bool {
    return !PLAIN_CIRCLE && (lens_flags() & GLOBAL_USE_NON_UNIFORM) != 0u && (non_uniform_flags() & NON_UNIFORM_BARNDOORS) != 0u;
}

// Largest cut of the barndoors along an axis, in radii: doors from two sides that go further close the disc.
const BARNDOOR_MAX_CUT: f32 = 1.5;
// What the doors leave open at a pixel that this many pixels lie between it and the cut: it is as soft as the rim.
const BARNDOOR_OPEN: f32 = 0.5;

// How far the doors of each axis reach into a disc, in radii, for a source at `screen` whose CoC gives the effect the
// share `size_factor` of its full amount. None in the middle of the frame, and none at all from a side at zero.
fn barndoor_share(screen: vec2<f32>, size_factor: f32) -> vec2<f32> {
    let side = vec2<f32>(
        select(lens.barndoors_right, lens.barndoors_left, screen.x < 0.0),
        select(lens.barndoors_bottom, lens.barndoors_top, screen.y < 0.0),
    );
    var powered = abs(screen);
    if lens.barndoors_gamma != 1.0 { powered = pow(powered, vec2<f32>(1.0 / lens.barndoors_gamma)); }
    return size_factor * min(lens.barndoors_amount * 0.01 * side * powered, vec2<f32>(BARNDOOR_MAX_CUT));
}

// Pixels from the middle of a disc of `radius` to its cut, where the doors reach `share` radii into it. A cut of less
// than a pixel lies further out, so that the doors come in without a step.
fn barndoor_reach(radius: vec2<f32>, share: vec2<f32>) -> vec2<f32> {
    let depth = radius * share;
    return radius - depth + max(1.0 - depth, vec2<f32>(0.0));
}

// 1 where the doors cut the sources of a near (`sign_value` above zero) or far disc on the side away from the lens
// centre, -1 where they cut the other side.
fn barndoor_side(sign_value: f32) -> f32 {
    let flags = non_uniform_flags();
    let inverse = select(-1.0, 1.0, (flags & 0x40u) != 0u) * select(1.0, -1.0, sign_value > 0.0 && (flags & 0x80u) != 0u);
    return inverse * select(-1.0, 1.0, sign_value > 0.0);
}

// The barndoor cut of the pixel at `distance` from `position` per axis: `edge`
// is how many pixels it lies on the open side of the cut, and `toward` the
// direction in which the doors close. Each axis depends on that axis of the
// distance only. Axes that no door cuts are far from any.
struct BarndoorCut {
    edge: vec2<f32>,
    toward: vec2<f32>,
};

fn barndoor_cut(position: vec2<u32>, distance: vec2<f32>, coc: f32) -> BarndoorCut {
    let screen = lens_screen(position, distance);
    let share = barndoor_share(screen, clamp(abs(coc) * 0.2, 0.0, 1.0));
    let toward = barndoor_side(coc) * select(vec2<f32>(-1.0), vec2<f32>(1.0), screen >= vec2<f32>(0.0));
    let edge = barndoor_reach(abs(coc) / pixel_aspect_scale(), share) - toward * distance;
    return BarndoorCut(select(edge, vec2<f32>(1.0e6), share <= vec2<f32>(0.0)), toward);
}

// Share that the doors leave open of a pixel at `edge` pixels from the cut of each axis.
fn barndoor_opacity(edge: vec2<f32>) -> f32 {
    let open = clamp(edge + BARNDOOR_OPEN, vec2<f32>(0.0), vec2<f32>(1.0));
    return open.x * open.y;
}

// Lowest and highest `numerator` (low, high) divided by the length of a vector in the box `vector`, at most `limit`
// in size: the box of a quotient that cannot exceed `limit` where the length nears zero.
fn divide_by_length_box(numerator: vec2<f32>, vector: vec4<f32>, limit: f32) -> vec2<f32> {
    let lengths = sqrt(squared_box_range(vector));
    let low = select(numerator.x / lengths.x, numerator.x / lengths.y, numerator.x >= 0.0);
    let high = select(numerator.y / lengths.y, numerator.y / lengths.x, numerator.y >= 0.0);
    return clamp(vec2<f32>(low, high), vec2<f32>(-limit), vec2<f32>(limit));
}

// Whether the astigmatism squeezes along the radial axis instead of the tangential one. A negative amount warps as the
// positive one conjugated by a quarter turn (`astigmatic_warp`). Negating the warp instead stretched the disc, without
// bound towards the frame edge: past the max radius at -0.25, folded at -1.25.
fn astigmatism_turned() -> bool { return (non_uniform_flags() & NON_UNIFORM_ASTIGMATISM_TURNED) != 0u; }

// Share of a source's distance by which the astigmatic warp moves it per unit of amount: `0.4` times the kernel's `2`.
const ASTIGMATIC_WARP: f32 = 0.8;
// Smallest share of a source's distance the warp may leave before `astigmatic_reach` gives up.
const MIN_ASTIGMATIC_SQUEEZE: f32 = 0.1;

// `ConvolveSettings::astigmatic_reach`: how many times its CoC a source in the frame rectangle from `low` to `high`
// can reach through the astigmatic warp, or the largest float where the warp may fold distant sources in.
fn astigmatic_reach(low: vec2<f32>, high: vec2<f32>) -> f32 {
    if has_coma() { return coma_reach(low, high); }
    let screen = pow(max(abs(low - lens.center), abs(high - lens.center)) / screen_normalizer(), vec2<f32>(1.0 / lens.astigmatism_gamma));
    let squeeze = 1.0 - ASTIGMATIC_WARP * abs(lens.astigmatism_amount) * length(screen);
    return select(1.0 / squeeze, 3.402823e38, squeeze < MIN_ASTIGMATIC_SQUEEZE);
}

// Coma. A strong one folds the disc over itself, so no warp of a disc can draw it: the aperture is then a table of
// finished shapes, one per step of the way from the middle of the lens to the corner of the frame (`renders/coma.rs`).
// A shape points away from the middle and fills its own box, so the rims of two neighbours lie on each other where they
// are blended. The other effects of the lens are in the shapes already.
const COMA_STEPS: u32 = 32u;
// Layers of one shape where pixels are grouped: the shape itself, and the means and deviations of every group size.
const COMA_LAYERS: u32 = 11u;

// Whether the table holds the layers for groups of pixels. Without them it has one layer per shape.
fn has_coma_groups() -> bool { return textureNumLayers(aperture) > 2u * COMA_STEPS; }

fn coma_layers() -> u32 { return select(1u, COMA_LAYERS, has_coma_groups()); }

fn has_coma() -> bool { return !PLAIN_CIRCLE && (non_uniform_flags() & NON_UNIFORM_COMA) != 0u; }

// The shape of one source: its direction from the middle of the lens as shown, its box in shares of the CoC (middle
// along the direction, half the length, half the width and the farthest reach), and the two layers it lies between.
struct ComaShape {
    direction: vec2<f32>,
    box: vec4<f32>,
    layer: u32,
    blend: f32,
};

// Shape of a source at `from_centre` pixels from the middle of the lens, in front of the focus when `near`.
fn coma_shape(from_centre: vec2<f32>, near: bool) -> ComaShape {
    let scale = pixel_aspect_scale();
    let shown = from_centre * scale;
    let far = length(shown);
    let step = min(far / length(screen_normalizer() * scale), 1.0) * f32(COMA_STEPS - 1u);
    let index = min(u32(step), COMA_STEPS - 2u);
    let blend = step - f32(index);
    let first = index + select(0u, COMA_STEPS, near);
    var direction = vec2<f32>(1.0, 0.0);
    if far > 0.0 { direction = shown / far; }
    return ComaShape(direction, mix(lens.coma_boxes[first], lens.coma_boxes[first + 1u], blend), first, blend);
}

// Shape of the source at `distance` from the frame pixel `position`.
fn coma_shape_at(position: vec2<f32>, distance: vec2<f32>, near: bool) -> ComaShape {
    return coma_shape(vec2<f32>(lens.full_region.xy) + position + distance - lens.center, near);
}

// Place in the box of `shape` that a pixel sees its source through, from `distance` pixels away: from -1 to 1 over the
// box for a disc of `radius` one.
fn coma_place(shape: ComaShape, distance: vec2<f32>, radius: f32) -> vec2<f32> {
    let shown = distance * pixel_aspect_scale() / radius;
    let along = dot(shown, shape.direction) + shape.box.x;
    let across = shown.y * shape.direction.x - shown.x * shape.direction.y;
    return vec2<f32>(along, across) / shape.box.yz;
}

// Steps between two mip levels that a shape is blended in. A GPU has no finer ones, and the levels of a small blur differ
// so much that a bright light would be several steps off on the CPU if that did not take the same ones.
const COMA_LOD_STEPS: f32 = 256.0;

// Value of `shape` at `uv` of its group layer `level`. Every layer holds the light of an even disc in its box, so what
// the box is larger or smaller than the disc is taken off here.
fn coma_texel(shape: ComaShape, uv: vec2<f32>, level: u32, lod: f32) -> vec4<f32> {
    // Pure coma looks the same on both sides of the focus and comes with one set of shapes.
    let layer = (shape.layer * coma_layers() + level) % u32(textureNumLayers(aperture));
    let level_of_detail = round(lod * COMA_LOD_STEPS) / COMA_LOD_STEPS;
    let here = textureSampleLevel(aperture, linear_sampler, uv, layer, level_of_detail);
    let next = textureSampleLevel(aperture, linear_sampler, uv, layer + coma_layers(), level_of_detail);
    return mix(here, next, shape.blend) / (shape.box.y * shape.box.z);
}

// How many pixels of the box of `shape` lie on one pixel of the frame, along the narrower side and in the mean.
fn coma_shrink(shape: ComaShape) -> vec2<f32> {
    return vec2<f32>(1.0 / min(shape.box.y, shape.box.z), inverseSqrt(shape.box.y * shape.box.z));
}

// Half the length and width in pixels that a shape has at least: a thinner one would fall between the pixels.
const COMA_THIN: f32 = 0.5;

// Radii in pixels between which a disc turns into its shape. What is sharp takes over from a disc of half a pixel, and
// where that already was a moved and stretched shape, everything would jump on its way through the focus.
const COMA_FROM: f32 = 0.5;
const COMA_FULL: f32 = 3.0;
// Mip levels that a shape is softer by at `COMA_FROM`.
const COMA_FROM_SOFT: f32 = 2.0;

// Share of its shape that a disc of `radius` has.
fn coma_grown(radius: f32) -> f32 { return smoothstep(COMA_FROM, COMA_FULL, radius); }

// `shape` as it is drawn for a disc of `radius`.
fn coma_sized(shape: ComaShape, radius: f32) -> ComaShape {
    let grown = coma_grown(radius);
    let size = mix(vec2<f32>(1.0), shape.box.yz, grown);
    return ComaShape(shape.direction, vec4<f32>(shape.box.x * grown, max(size, vec2<f32>(COMA_THIN / radius)), shape.box.w), shape.layer, shape.blend);
}

// Share of a pixel at `place` that a shape for a disc of `radius` covers: its edge is as soft as that of a disc.
fn coma_coverage(shape: ComaShape, place: vec2<f32>, radius: f32) -> f32 {
    let far = length(place);
    let slope = length(place / (shape.box.yz * radius));
    return clamp((1.0 - far) * far / max(slope, 1.0e-20) + 0.5, 0.0, 1.0);
}

// Weight of the source at `distance` from `position` in a pixel, for a disc of the signed `radius`, as `aperture_sample`
// gives it.
fn coma_sample(position: vec2<u32>, distance: vec2<f32>, radius: f32) -> vec4<f32> {
    let size = max(abs(radius), 0.5);
    let shape = coma_sized(coma_shape_at(vec2<f32>(position), distance, radius > 0.0), size);
    let place = coma_place(shape, distance, size);
    var cover = 1.0;
    if any(place != vec2<f32>(0.0)) { cover = coma_coverage(shape, place, size); }
    if cover <= 0.0 { return vec4<f32>(0.0); }
    let texels = f32(lens.filter_resolution.x) / (2.0 * size) * coma_shrink(shape).x;
    return cover * coma_texel(shape, vec2<f32>(0.5) - 0.5 * place, 0u, max(log2(texels), 0.0) + COMA_FROM_SOFT * (1.0 - coma_grown(size)));
}

// `coma_sample` with the radius of each channel.
fn coma_samples(position: vec2<u32>, distance: vec2<f32>, radii: vec4<f32>) -> vec4<f32> {
    if all(radii == vec4<f32>(radii.x)) { return coma_sample(position, distance, radii.x); }
    return vec4<f32>(
        coma_sample(position, distance, radii.x).x, coma_sample(position, distance, radii.y).y,
        coma_sample(position, distance, radii.z).z, coma_sample(position, distance, radii.w).w,
    );
}

// Farthest that the light of a source in the frame rectangle from `low` to `high` lands, in shares of its CoC.
fn coma_reach(low: vec2<f32>, high: vec2<f32>) -> f32 {
    let scale = pixel_aspect_scale();
    let far = length(max(abs(low - lens.center), abs(high - lens.center)) * scale);
    let step = min(far / length(screen_normalizer() * scale), 1.0) * f32(COMA_STEPS - 1u);
    // The boxes hold the farthest reach of all shapes up to their own.
    let index = min(u32(ceil(step)), COMA_STEPS - 1u);
    return max(lens.coma_boxes[index].w, lens.coma_boxes[index + COMA_STEPS].w);
}

// Lowest and highest `coma_place`, times the radius, of the sources in `bounds` with a radius from `radius_min` to
// `radius_max`, seen from the pixels of a tile of `tile_side` around `center`.
fn coma_box(bounds: vec4<u32>, center: vec2<f32>, tile_side: u32, radius_min: f32, radius_max: f32, near: bool) -> vec4<f32> {
    let scale = pixel_aspect_scale();
    let middle = 0.5 * vec2<f32>(bounds.xy + bounds.zw - vec2<u32>(1u)) - center;
    let half = 0.5 * vec2<f32>(bounds.zw - bounds.xy - vec2<u32>(1u)) * scale;
    let tile = vec2<f32>(0.5 * f32(tile_side - 1u)) * scale;
    let from_centre = vec2<f32>(lens.full_region.xy) + center + middle - lens.center;
    if radius_min < COMA_FULL {
        // Shapes on their way out of the focus: only how far they reach is known, and a pixel for their soft edges.
        let corner = vec2<f32>(lens.full_region.xy) + vec2<f32>(bounds.xy);
        let reach = max(coma_reach(corner, corner + vec2<f32>(bounds.zw - bounds.xy)), 1.0);
        return widen_box(vec4<f32>(middle * scale - half - tile - 1.0, middle * scale + half + tile + 1.0) / reach);
    }
    let shape = coma_sized(coma_shape(from_centre, near), radius_min);
    let radius = 0.5 * (radius_min + radius_max);
    let place = coma_place(shape, middle, radius) * radius;
    // The pixels of the tile see the same shape from other places, and the sources lie apart as much.
    let turned = abs(shape.direction);
    let both = half + tile;
    var spread = vec2<f32>(dot(both, turned), dot(both, turned.yx)) / shape.box.yz;
    spread.x += abs(shape.box.x) / shape.box.y * 0.5 * (radius_max - radius_min);
    // The sources of the node also have shapes of their own: turned, and of another box.
    let size = length(half);
    let away = length(middle * scale) + length(tile) + size;
    let from_middle = max(length(from_centre * scale) - size, 1.0e-3);
    let after = lens.coma_boxes[shape.layer + 1u];
    let before = lens.coma_boxes[shape.layer];
    let slope = 2.0 * f32(COMA_STEPS - 1u) / length(screen_normalizer() * scale) * abs(after - before);
    let turn = min(away / from_middle, 2.0 * away / max(size, 1.0e-3)) * abs(shape.box.y - shape.box.z) / min(shape.box.y, shape.box.z)
        + min(radius_max / from_middle, 2.0 * radius_max / max(size, 1.0e-3)) * abs(shape.box.x);
    spread += size * (turn * vec2<f32>(1.0) + slope.yz * (abs(place) + spread) + vec2<f32>(slope.x * radius_max, 0.0)) / shape.box.yz;
    // Half a pixel of a soft edge, of which the callers know what a disc has.
    spread += max(0.5 / shape.box.yz - 0.5, vec2<f32>(0.0));
    return widen_box(vec4<f32>(place - spread, place + spread));
}

// `image_square_weight` of a shape. Reads outside the box give what lies at its edge, often a bright rim, so the weight
// falls off there with the part of the square that still lies over the box.
fn coma_square_weight(shape: ComaShape, uv: vec2<f32>, side: u32, texels: f32) -> vec4<f32> {
    let outside = max(abs(uv - vec2<f32>(0.5)) - vec2<f32>(0.5), vec2<f32>(0.0));
    let over = clamp(vec2<f32>(1.0) - outside * 2.0 * f32(lens.filter_resolution.x) / max(f32(side) * texels, 1.0), vec2<f32>(0.0), vec2<f32>(1.0));
    let part = over.x * over.y;
    if part <= 0.0 { return vec4<f32>(0.0); }
    let lod = log2(texels);
    if side == 1u { return part * coma_texel(shape, uv, 0u, max(lod, 0.0)); }
    if texels >= 1.0 { return part * coma_texel(shape, uv, firstTrailingBit(side), floor(lod) + (exp2(2.0 * fract(lod)) - 1.0) / 3.0); }
    let spread = (f32(side * side) - 1.0) * texels * texels + 1.0;
    let lower = u32(floor(0.5 * log2(spread)));
    let base = exp2(2.0 * f32(lower));
    return part * mix(coma_texel(shape, uv, lower, 0.0), coma_texel(shape, uv, min(lower + 1u, GROUP_LEVELS), 0.0), (spread - base) / (3.0 * base));
}

// Smallest weight that a node has in a shape. The table holds less than that beyond the edge of the shape, which is no
// light to see, but would tell that the node reaches the pixel.
const COMA_LEAST_WEIGHT: f32 = 1.0e-5;

// `weight` without what lies below `COMA_LEAST_WEIGHT`.
fn coma_reaching(weight: vec4<f32>) -> vec4<f32> { return select(vec4<f32>(0.0), weight, weight >= vec4<f32>(COMA_LEAST_WEIGHT)); }

// `image_mean_weight` of a shape, for a node whose middle lies at `distance` from `position`.
// Four quarters follow a rim that crosses the node; elsewhere the shape is smooth over it and one square does.
fn coma_mean_weight(position: vec2<f32>, distance: vec2<f32>, side: u32, radius: f32, near: bool, across_rim: bool) -> vec4<f32> {
    let shape = coma_shape_at(position, distance, near);
    let uv = vec2<f32>(0.5) - 0.5 * coma_place(shape, distance, radius);
    let texels = f32(lens.filter_resolution.x) / (2.0 * radius) * coma_shrink(shape).y;
    if !across_rim { return coma_reaching(coma_square_weight(shape, uv, side, texels)); }
    // The quarters lie turned in the shape.
    let along = 0.125 * f32(side) / radius * shape.direction * vec2<f32>(1.0, -1.0) / shape.box.yz;
    let across = 0.125 * f32(side) / radius * shape.direction.yx / shape.box.yz;
    return coma_reaching(0.25 * (coma_square_weight(shape, uv + along + across, side / 2u, texels) + coma_square_weight(shape, uv + along - across, side / 2u, texels)
        + coma_square_weight(shape, uv - along + across, side / 2u, texels) + coma_square_weight(shape, uv - along - across, side / 2u, texels)));
}

// Offset the astigmatism adds to the distance of a source at `distance` from `position`. It does not depend on the
// CoC, so a caller weighing one source at several radii takes it once. The warp turns and squeezes the picture as it is
// shown, so it works on aspect-corrected distances and its offset is turned back into pixels.
fn astigmatic_offset(position: vec2<u32>, distance: vec2<f32>) -> vec2<f32> {
    let real_position = vec2<f32>(lens.full_region.xy) + vec2<f32>(position);
    let screen = lens_screen(position, distance);
    if all(real_position - screen == vec2<f32>(0.0)) { return vec2<f32>(0.0); }
    let from_centre = real_position + distance - lens.center;
    let scale = pixel_aspect_scale();
    let shown = from_centre * scale;
    let warp = distance * scale * (ASTIGMATIC_WARP * abs(lens.astigmatism_amount));
    // At the default gamma the power is the screen position itself, which spares four transcendentals per sample.
    var powered = from_centre / screen_normalizer();
    if lens.astigmatism_gamma != 1.0 { powered = sign(from_centre) * pow(abs(screen), vec2<f32>(1.0 / lens.astigmatism_gamma)); }
    let inverse_length = select(inverseSqrt(dot(shown, shown)), 0.0, all(shown == vec2<f32>(0.0)));
    return astigmatic_warp(shown * inverse_length, warp, powered) * (1.0 / scale);
}

// Offset of a sample at the warp `warp` of a source in direction `direction` from the lens centre whose screen powers,
// signed by side, are `powered`. The warp squeezes along one axis only: the radial one for a negative amount (turned),
// else the tangential one, the positive amount's form (`astigmatism_turned`). Legacy rotated by the direction of the
// destination instead, which changed across a disc near the centre: discs there took a pinwheel shading, a seam along
// the centre row and a different bright centre pixel.
fn astigmatic_warp(direction: vec2<f32>, warp: vec2<f32>, powered: vec2<f32>) -> vec2<f32> {
    if astigmatism_turned() { return dot(direction, warp) * powered; }
    return dot(direction, vec2<f32>(-warp.y, warp.x)) * vec2<f32>(powered.y, -powered.x);
}

// Spherical aberration (`spherical.rs` repeats this maths): the brightness of a disc at the share `u` of its radius
// relative to its mean of one, from the coefficient `k`. `k` fades in with the radius in full-size pixels, since the
// rim of the profile is too thin for the pixels of a small disc.
const SPHERICAL_K_MAX: f32 = 0.15;
const SPHERICAL_FADE_FROM: f32 = 2.0;
const SPHERICAL_FADE_TO: f32 = 8.0;
// Largest error of weighing a node by its mean profile that the node's own colour variation can cause, relative to
// the weight; ARCHITECTURE.md has the measured error.
const SPHERICAL_NODE_TOLERANCE: f32 = 0.001;
// Light of a node, in units of `counted_spread`, from which that tolerance holds in full.
const SPHERICAL_NODE_LIGHT: f32 = 0.02;
// Largest second-order term of the mean profile over a node, relative to it.
const SPHERICAL_CURVATURE_LIMIT: f32 = 0.01;
// The same where nothing varies in the node. The foreground turns on whether a potential disc is fully covered to within
// a hundredth, which showed the terms that are left.
const SPHERICAL_EVEN_CURVATURE_LIMIT: f32 = 0.001;
// Largest change of the profile over a block of a disc edge, relative to it; steeper blocks descend to their pixels.
const SPHERICAL_EDGE_SLOPE: f32 = 0.3;

fn spherical_curvature_limit(spread: f32) -> f32 { return select(SPHERICAL_CURVATURE_LIMIT, SPHERICAL_EVEN_CURVATURE_LIMIT, spread == 0.0); }

fn has_spherical() -> bool { return !PLAIN_CIRCLE && (non_uniform_flags() & NON_UNIFORM_SPHERICAL) != 0u; }

fn spherical_k(radius: f32) -> f32 {
    let fade = smoothstep(SPHERICAL_FADE_FROM, SPHERICAL_FADE_TO, abs(radius) * lens.full_size_scale);
    return SPHERICAL_K_MAX * lens.spherical_amount * select(-1.0, 1.0, radius > 0.0) * fade;
}

// The pupil radius `rho` that lands at the share `t` (0 to 1) of the disc radius: the root of `rho + 2 k rho^3 = t c` with
// `c = 1 + 2 k`. With `d = 1 - rho` that is `(1 + 6 k) d - 2 k (2 + rho) d^2 = c (1 - t)`, a quadratic once the `rho` in
// it is guessed. Its root is right at the centre and at the rim, where the profile is steepest, so that one Newton step
// is enough; from `rho = t` it takes four.
fn spherical_pupil(t: f32, k: f32, c: f32) -> f32 {
    let guess = 2.0 + t + 2.5 * k * t * (1.0 - t * t);
    let rim = 1.0 + 6.0 * k;
    let rest = c * (1.0 - t);
    let rho = 1.0 - 2.0 * rest / (rim + sqrt(rim * rim - 8.0 * k * guess * rest));
    let rho2 = rho * rho;
    return rho - (rho * (1.0 + 2.0 * k * rho2) - t * c) / (1.0 + 6.0 * k * rho2);
}

fn spherical_profile(u: f32, k: f32) -> f32 {
    if k == 0.0 { return 1.0; }
    let rho = spherical_pupil(clamp(u, 0.0, 1.0), k, 1.0 + 2.0 * k);
    let rho2 = rho * rho;
    return (1.0 + 2.0 * k) * (1.0 + 2.0 * k) / ((1.0 + 2.0 * k * rho2) * (1.0 + 6.0 * k * rho2));
}

// The share of the radius at which the pixel weighs the profile: its centre `u`, or, where the pixel reaches past the
// rim, the middle of the part inside, since the rim is steeper than a pixel can show. `half` is half a pixel as a
// share of the radius.
fn spherical_pixel_share(u: f32, half: f32) -> f32 {
    return select(u, 0.5 * (u + 1.0 - half), u > 1.0 - half);
}

// Profile weight of a disc of signed `radius` at the distance `reach` from its centre in pixels.
fn spherical_weight(reach: f32, radius: f32) -> f32 {
    // Beyond the soft edge the disc has no weight, whatever the profile.
    let support = max(abs(radius), 0.5);
    if !has_spherical() || reach >= support + 0.5 { return 1.0; }
    return spherical_profile(spherical_pixel_share(reach / support, 0.5 / support), spherical_k(radius));
}

fn spherical_weights(reach: vec4<f32>, radius: vec4<f32>) -> vec4<f32> {
    if !has_spherical() { return vec4<f32>(1.0); }
    return vec4<f32>(
        spherical_weight(reach.x, radius.x), spherical_weight(reach.y, radius.y),
        spherical_weight(reach.z, radius.z), spherical_weight(reach.w, radius.w),
    );
}

// Power of the screen position of cat's eye along each axis, before its gamma.
fn catseye_division(flags: u32) -> vec2<f32> {
    let normalized_y = f32(lens.resolution.y) * lens.pixel_aspect_normalizer;
    let screen_relative = (flags & 0x08u) != 0u;
    return vec2<f32>(
        select(1.0, normalized_y / f32(lens.resolution.x), screen_relative && f32(lens.resolution.x) > normalized_y),
        select(1.0, f32(lens.resolution.x) / normalized_y, screen_relative && f32(lens.resolution.x) < normalized_y),
    );
}

// Radius at which cat's eye cuts a disc of `radius`. The edge of a small disc is as wide as a pixel, so a cut at the
// radius itself kept its light out of the pixels beside it until it was a whole pixel large, and then let it in at once.
// Discs of 4 pixels and more are cut at their radius.
fn catseye_reach(radius: f32) -> f32 { return radius + max(1.0 - 0.25 * radius, 0.0); }

// Share that cat's eye leaves of a sample at `kernel` in the disc of `coc`, from the source at `screen`.
fn catseye_opacity(screen: vec2<f32>, kernel: vec2<f32>, coc: f32) -> f32 {
    let flags = non_uniform_flags();
    var center = screen;
    var inverse = select(1.0, -1.0, coc > 0.0 && (flags & 0x02u) != 0u);
    inverse *= select(1.0, -1.0, coc > 0.0 && (flags & 0x04u) != 0u);
    center *= clamp(abs(coc * 0.2), 0.0, 1.0);
    let exponent = catseye_division(flags) / lens.catseye_gamma;
    if exponent.x != 1.0 { center.x = signed_pow(center.x, exponent.x); }
    if exponent.y != 1.0 { center.y = signed_pow(center.y, exponent.y); }
    let aperture_center = kernel + inverse * center * lens.catseye_amount;
    let mask = -(dot(aperture_center, aperture_center) * 0.25 - 1.0);
    if lens.catseye_softness == 0.0 { return select(0.0, 1.0, mask > 0.0); }
    return clamp(mask / (lens.catseye_softness * 0.5), 0.0, 1.0);
}

// `non_uniform`, with the barndoors only when `barndoors`: `edge_blocks` takes them for the whole node.
fn non_uniform_parts(position: vec2<u32>, distance: vec2<f32>, coc: f32, barndoors: bool) -> NonUniformValue {
    var result = NonUniformValue(1.0, vec2<f32>(0.0));
    if PLAIN_CIRCLE || (lens_flags() & GLOBAL_USE_NON_UNIFORM) == 0u { return result; }
    let flags = non_uniform_flags();
    let corrected_distance = distance * pixel_aspect_scale();
    let real_position = vec2<f32>(lens.full_region.xy) + vec2<f32>(position);
    let screen = lens_screen(position, distance);

    if barndoors && (flags & NON_UNIFORM_BARNDOORS) != 0u {
        result.opacity *= barndoor_opacity(barndoor_cut(position, distance, coc).edge);
    }

    if (flags & 0x10u) != 0u && !has_coma() {
        result.offset += astigmatic_offset(position, distance);
    }

    if (flags & 0x01u) != 0u {
        result.opacity *= catseye_opacity(screen, corrected_distance / (sign(coc) * catseye_reach(abs(coc))) * 2.0, coc);
    }
    return result;
}

// Share of the CoC diameter that an image aperture spans along each axis: a
// non-square aperture keeps its proportions in the ellipse inside the disc, so
// every search radius stays conservative. One for square apertures.
fn aperture_extent() -> vec2<f32> {
    if PLAIN_CIRCLE || (lens_flags() & GLOBAL_SIMPLE_DISC) != 0u { return vec2<f32>(1.0); }
    return vec2<f32>(min(lens.filter_aspect_ratio, 1.0), min(lens.filter_aspect_ratio_normalizer, 1.0));
}

// How much the disc of the CoC is stretched against the aperture along each axis, one for square apertures. A flat
// aperture has as many texels per pixel along both axes, so its groups of pixels stay squares of texels: only where they
// lie in the disc changes.
fn aperture_stretch() -> vec2<f32> { return 1.0 / aperture_extent(); }

// Distances in pixels times this are in the round space of the aperture.
fn aperture_squeeze() -> vec2<f32> { return pixel_aspect_scale() * aperture_stretch(); }

// Texels of the aperture per pixel of CoC diameter along its finer axis.
fn aperture_texel_density() -> f32 {
    let extent = aperture_extent();
    let scale = pixel_aspect_scale();
    return min(f32(lens.filter_resolution.x) * scale.x / extent.x, f32(lens.filter_resolution.y) * scale.y / extent.y);
}

// Share of the disc of the CoC that the bokeh spans along each pixel axis: the
// aperture extent squeezed by the pixel aspect. Fast squeezes its samples into it.
fn footprint_extent() -> vec2<f32> {
    return aperture_extent() / pixel_aspect_scale();
}

// Whether single pixels read the aperture at its full size whatever their blur, as 2D mode does. Its mips are there for
// groups of pixels alone.
fn is_sharp_aperture() -> bool { return (lens_flags() & GLOBAL_IS_2D) != 0u; }

// Aperture weight at `uv` of mip `level` and `lod`. A monochrome aperture gives every channel its alpha, so that the
// compiler weighs the channels once: read per channel, the walks of a generated aperture cost 7 % more.
fn aperture_texel(uv: vec2<f32>, level: u32, lod: f32) -> vec4<f32> {
    let texel = textureSampleLevel(aperture, linear_sampler, uv, level, select(lod, 0.0, level == 0u && is_sharp_aperture()));
    if (lens_flags() & GLOBAL_MONOCHROME_APERTURE) != 0u { return vec4<f32>(texel.w); }
    return texel;
}

// `texel` of a picture whose disc covers `coverage` of a pixel. The aperture ends at the disc over one pixel, as the
// plain disc does: cut off at the rim, whole pixels came and went as the blur changed, and small blurs jumped in a focus
// pull. A texel at the rim is partly open already, so what lies outside is taken off once: the smaller of the two counts.
// The colours keep their mix, and alpha goes on its own.
fn rim_texel(texel: vec4<f32>, coverage: f32) -> vec4<f32> {
    let open = clamp(vec2<f32>(max(max(texel.x, texel.y), texel.z), texel.w), vec2<f32>(1.0e-6), vec2<f32>(1.0));
    return texel * min(vec2<f32>(coverage) / open, vec2<f32>(1.0)).xxxy;
}
// Share of a pixel at `reach` pixels from the middle that a disc of `radius` covers.
fn rim_coverage(reach: f32, radius: f32) -> f32 { return clamp(radius - reach + 0.5, 0.0, 1.0); }

fn aperture_sample(radius: f32, distance: vec2<f32>, footprint: f32) -> vec4<f32> {
    if PLAIN_CIRCLE || (lens_flags() & GLOBAL_SIMPLE_DISC) != 0u {
        var sample_distance = distance * pixel_aspect_scale();
        let lens_disk = (lens_flags() & (GLOBAL_USE_NON_UNIFORM | GLOBAL_AXIAL_ABERRATION)) != 0u;
        let support_radius = max(abs(radius), 0.5);
        if radius > 0.0 && (lens_flags() & GLOBAL_INVERSE_FOREGROUND) != 0u &&
           lens.filter_resolution.x > 0u && lens.filter_resolution.y > 0u {
            let phase_radius = select(radius, support_radius, lens_disk);
            sample_distance += 2.0 * phase_radius / vec2<f32>(lens.filter_resolution);
        } else if !lens_disk && radius > 0.0 {
            sample_distance += settings.radius.zw * radius;
        }
        let reach = length(sample_distance);
        return vec4<f32>(clamp((support_radius - reach) / max(footprint, 1.0) + 0.5, 0.0, 1.0) * spherical_weight(reach, radius));
    }
    let resolution = vec2<f32>(lens.filter_resolution);
    let diameter = max(abs(radius) * 2.0, 1.0) * aperture_extent();
    let scale = pixel_aspect_scale();
    var coordinates = -(distance * scale) * (resolution / diameter) + resolution * 0.5;
    if radius > 0.0 && (lens_flags() & GLOBAL_INVERSE_FOREGROUND) != 0u {
        coordinates -= vec2<f32>(1.0);
    }
    let uv = coordinates / resolution;
    let normalized = (uv - vec2<f32>(0.5)) * 2.0;
    let support = max(abs(radius), 0.5);
    let reach = length(normalized) * support;
    let coverage = clamp((support - reach) / max(footprint, 1.0) + 0.5, 0.0, 1.0);
    if coverage <= 0.0 { return vec4<f32>(0.0); }
    let max_scale = max(diameter.x / (resolution.x * scale.x), diameter.y / (resolution.y * scale.y));
    let lod = max(log2(1.0 / max_scale), 0.0);
    return rim_texel(aperture_texel(uv, 0, lod), coverage) * spherical_weight(reach, radius);
}

// `aperture_sample` of a lens disc for each channel's radius in `radii` at once. The channels share the sample
// distance, so the disc of axial aberration measures it once: per channel, the samples cost 3 % of a frame.
fn disc_coverages(radii: vec4<f32>, distance: vec2<f32>, footprint: f32) -> vec4<f32> {
    let support = max(abs(radii), vec4<f32>(0.5));
    let base = distance * pixel_aspect_scale();
    var lengths = vec4<f32>(length(base));
    if (lens_flags() & GLOBAL_INVERSE_FOREGROUND) != 0u && lens.filter_resolution.x > 0u && lens.filter_resolution.y > 0u {
        let step = 2.0 / vec2<f32>(lens.filter_resolution);
        let phase = select(vec4<f32>(0.0), support, radii > vec4<f32>(0.0));
        lengths = vec4<f32>(
            length(base + phase.x * step), length(base + phase.y * step),
            length(base + phase.z * step), length(base + phase.w * step),
        );
    }
    return clamp((support - lengths) / max(footprint, 1.0) + vec4<f32>(0.5), vec4<f32>(0.0), vec4<f32>(1.0)) * spherical_weights(lengths, radii);
}

fn aperture_weight(position: vec2<u32>, distance: vec2<f32>, coc: f32, search_radius: f32) -> vec4<f32> {
    return aperture_weight_with_footprint(position, distance, coc, search_radius, 1.0);
}
fn aperture_weight_with_footprint(position: vec2<u32>, distance: vec2<f32>, coc: f32, search_radius: f32, footprint: f32) -> vec4<f32> {
    if PLAIN_CIRCLE {
        let kernel = aperture_sample(coc, distance, footprint).x;
        let weight = kernel * search_radius * search_radius / max(coc * coc, 0.25);
        return vec4<f32>(weight);
    }
    let non_uniform_value = non_uniform(position, distance, coc);
    let transformed_distance = distance + non_uniform_value.offset;
    let radii = axial_radii(coc);
    var kernels = vec4<f32>(0.0);
    if has_coma() {
        kernels = coma_samples(position, distance, radii);
    } else if all(radii == vec4<f32>(radii.x)) {
        kernels = aperture_sample(radii.x, transformed_distance, footprint);
    } else if (lens_flags() & GLOBAL_SIMPLE_DISC) != 0u {
        kernels = disc_coverages(radii, transformed_distance, footprint);
    } else {
        kernels.x = aperture_sample(radii.x, transformed_distance, footprint).x;
        kernels.y = aperture_sample(radii.y, transformed_distance, footprint).y;
        kernels.z = aperture_sample(radii.z, transformed_distance, footprint).z;
        kernels.w = aperture_sample(radii.w, transformed_distance, footprint).w;
    }
    // One vector expression: the same weights through `component` and `set_component` in a loop cost 15 % of a frame
    // with axial aberration and 12 % of an Accurate frame with catseye.
    let radius = abs(radii);
    return kernels * search_radius * search_radius / max(radius * radius, vec4<f32>(0.25)) * non_uniform_value.opacity;
}

// One channel of `aperture_weight` with a unit search radius, for callers
// whose CoC differs per channel.
fn aperture_weight_channel(position: vec2<u32>, distance: vec2<f32>, coc: f32, channel: u32) -> f32 {
    if PLAIN_CIRCLE { return aperture_weight(position, distance, coc, 1.0).x; }
    let non_uniform_value = non_uniform(position, distance, coc);
    let radius = component(axial_radii(coc), channel);
    if has_coma() { return component(coma_sample(position, distance, radius), channel) / max(radius * radius, 0.25) * non_uniform_value.opacity; }
    let kernel = component(aperture_sample(radius, distance + non_uniform_value.offset, 1.0), channel);
    return kernel / max(radius * radius, 0.25) * non_uniform_value.opacity;
}

fn ceil_log2(value: u32) -> u32 {
    if value <= 1u { return 0u; }
    return 32u - countLeadingZeros(value - 1u);
}

const APERTURE_LAYOUT_LEVELS: u32 = 16u;

fn filter_range(uv_min: vec2<f32>, uv_max: vec2<f32>, lod_min: f32, lod_max: f32) -> ApertureRange {
    let invalid = ApertureRange(vec4<f32>(0.0), vec4<f32>(0.0), false);
    if any(uv_min > uv_max) || lod_min > lod_max { return invalid; }
    let mip_count = textureNumLevels(aperture);
    if mip_count == 0u { return invalid; }
    let bounds_length = arrayLength(&aperture_bounds);
    let layout_length = mip_count * APERTURE_LAYOUT_LEVELS;
    if bounds_length < layout_length { return invalid; }
    let layout_base = bounds_length - layout_length;
    let coarsest = select(mip_count - 1u, 0u, is_sharp_aperture());
    let first_mip = min(u32(max(floor(lod_min), 0.0)), coarsest);
    let last_mip = min(u32(max(ceil(lod_max), 0.0)), coarsest);
    var range_min = vec4<f32>(3.402823e38);
    var range_max = vec4<f32>(-3.402823e38);
    var has_values = false;
    var mip = first_mip;
    loop {
        let resolution = textureDimensions(aperture, mip);
        let texel_min = uv_min * vec2<f32>(resolution) - vec2<f32>(0.5);
        let texel_max = uv_max * vec2<f32>(resolution) - vec2<f32>(0.5);
        let x0 = u32(clamp(i32(floor(texel_min.x)), 0, i32(resolution.x) - 1));
        let y0 = u32(clamp(i32(floor(texel_min.y)), 0, i32(resolution.y) - 1));
        let x1 = u32(clamp(i32(ceil(texel_max.x)), 0, i32(resolution.x) - 1));
        let y1 = u32(clamp(i32(ceil(texel_max.y)), 0, i32(resolution.y) - 1));
        let extent = max(x1 - x0 + 1u, y1 - y0 + 1u);
        let mip_layout_index = layout_base + mip * APERTURE_LAYOUT_LEVELS;
        let mip_layout = bitcast<vec4<u32>>(aperture_bounds[mip_layout_index].min);
        if mip_layout.w == 0u { return invalid; }
        let level = min(ceil_log2((extent + 1u) / 2u), mip_layout.w - 1u);
        let bounds_layout = bitcast<vec4<u32>>(aperture_bounds[mip_layout_index + level].min);
        let scale = bounds_layout.z;
        let min_x = x0 / scale;
        let min_y = y0 / scale;
        let max_x = x1 / scale;
        let max_y = y1 / scale;
        var y = min_y;
        while y <= max_y {
            var x = min_x;
            while x <= max_x {
                let index = bounds_layout.x + y * bounds_layout.y + x;
                if index >= layout_base { return invalid; }
                let bounds = aperture_bounds[index];
                range_min = min(range_min, bounds.min);
                range_max = max(range_max, bounds.max);
                has_values = true;
                x += 1u;
            }
            y += 1u;
        }
        if mip >= last_mip { break; }
        mip += 1u;
    }
    return ApertureRange(range_min, range_max, has_values);
}

fn ratio_interval(numerator: Interval, denominator: Interval) -> Interval {
    let a = numerator.lo / denominator.lo;
    let b = numerator.lo / denominator.hi;
    let c = numerator.hi / denominator.lo;
    let d = numerator.hi / denominator.hi;
    return Interval(min(min(a, b), min(c, d)), max(max(a, b), max(c, d)));
}

fn node_weight_scale(coc_min: f32, coc_max: f32, channel_scale: f32) -> f32 {
    if channel_scale == 0.0 { return 0.0; }
    let channel_min = coc_min * abs(channel_scale);
    if channel_min >= 0.5 { return 1.0 / (channel_scale * channel_scale); }
    if coc_min == coc_max {
        let channel_radius = coc_min * abs(channel_scale);
        return coc_min * coc_min / max(channel_radius * channel_radius, 0.25);
    }
    return 0.0;
}

struct LensBounds {
    distance: vec4<f32>,
    opacity: u32,
};

// What cat's eye leaves of the samples in the box `kernel` of their discs, from sources in the box `screen`: 0 for
// nothing, 1 for everything and 2 when it has to be asked per sample. `size_factor` bounds the share of the effect.
fn catseye_class(screen: vec4<f32>, kernel: vec4<f32>, size_factor: vec2<f32>, sign_value: f32) -> u32 {
    if lens.catseye_gamma <= 0.0 || lens.catseye_softness < 0.0 { return 2u; }
    let flags = non_uniform_flags();
    var inverse = select(1.0, -1.0, sign_value > 0.0 && (flags & 0x02u) != 0u);
    inverse *= select(1.0, -1.0, sign_value > 0.0 && (flags & 0x04u) != 0u);
    let powered = power_box(multiply_box(screen, vec4<f32>(vec2<f32>(size_factor.x), vec2<f32>(size_factor.y))), catseye_division(flags) / lens.catseye_gamma);
    let mask_center = add_box(kernel, scale_box(powered, vec2<f32>(inverse * lens.catseye_amount)));
    let squared = squared_box_range(mask_center);
    let margin = max(max(squared.x, squared.y), 1.0) * (16.0 * 1.1920929e-7);
    if squared.x >= 4.0 + margin { return 0u; }
    if squared.y < 4.0 - 2.0 * lens.catseye_softness - margin { return 1u; }
    return 2u;
}

// Interval arithmetic bounds a region; WGSL built-ins evaluate the leaf math.
fn widen_box(value: vec4<f32>) -> vec4<f32> {
    let margin = max(max(abs(value.xy), abs(value.zw)), vec2<f32>(1.0)) * (16.0 * 1.1920929e-7);
    return vec4<f32>(value.xy - margin, value.zw + margin);
}
fn scale_box(value: vec4<f32>, factor: vec2<f32>) -> vec4<f32> {
    return widen_box(vec4<f32>(min(value.xy * factor, value.zw * factor), max(value.xy * factor, value.zw * factor)));
}
fn multiply_box(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    let p00 = a.xy * b.xy;
    let p01 = a.xy * b.zw;
    let p10 = a.zw * b.xy;
    let p11 = a.zw * b.zw;
    return widen_box(vec4<f32>(min(min(p00, p01), min(p10, p11)), max(max(p00, p01), max(p10, p11))));
}
fn add_box(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return widen_box(a + b);
}
fn power_box(value: vec4<f32>, exponent: vec2<f32>) -> vec4<f32> {
    let lo = select(sign(value.xy) * pow(abs(value.xy), exponent), value.xy, exponent == vec2<f32>(1.0));
    let hi = select(sign(value.zw) * pow(abs(value.zw), exponent), value.zw, exponent == vec2<f32>(1.0));
    return widen_box(vec4<f32>(lo, hi));
}
fn squared_box_range(value: vec4<f32>) -> vec2<f32> {
    let closest = max(max(value.xy, vec2<f32>(0.0)), -value.zw);
    let farthest = max(abs(value.xy), abs(value.zw));
    return vec2<f32>(dot(closest, closest), dot(farthest, farthest));
}
fn combine_opacity(a: u32, b: u32) -> u32 {
    if a == 0u || b == 0u { return 0u; }
    if a == 1u && b == 1u { return 1u; }
    return 2u;
}
// Lowest and highest offset that astigmatism adds to sources whose distances to a position are in the box `corrected`,
// where the position lies at `center_delta` from the middle of the lens. All of them, `normalizer` and the result are
// aspect-corrected.
fn astigmatic_box(corrected: vec4<f32>, center_delta: vec2<f32>, normalizer: vec2<f32>) -> vec4<f32> {
    // With the source at `center_delta + d`, the warp's component along the source direction is
    // `k (center_delta + d) . d / |center_delta + d|`, across it `k (center_delta x d) / |center_delta + d|`: the
    // numerators keep the correlation that bounding the direction and the distance apart lost (10 % of a frame).
    let from_centre = add_box(corrected, vec4<f32>(center_delta, center_delta));
    let strength = ASTIGMATIC_WARP * abs(lens.astigmatism_amount);
    let limit = strength * sqrt(squared_box_range(corrected).y);
    let powered = power_box(scale_box(from_centre, 1.0 / normalizer), vec2<f32>(1.0 / lens.astigmatism_gamma));
    var offset: vec4<f32>;
    if astigmatism_turned() {
        let linear = scale_box(corrected, center_delta);
        let numerator = vec2<f32>(linear.x + linear.y, linear.z + linear.w) + squared_box_range(corrected);
        let along = divide_by_length_box(numerator * strength, from_centre, limit);
        offset = multiply_box(along.xxyy, powered);
    } else {
        let linear = scale_box(corrected, vec2<f32>(center_delta.y, -center_delta.x));
        let numerator = vec2<f32>(linear.x + linear.y, linear.z + linear.w);
        let along = divide_by_length_box(numerator * strength, from_centre, limit);
        offset = multiply_box(along.xxyy, vec4<f32>(powered.y, -powered.z, powered.w, -powered.x));
    }
    return offset;
}

// Whether the doors leave a node open (1), close it (0) or may do either (2). Its pixels lie at the distances `raw` and
// at the places `screen`, and its smallest and largest CoC are `radii`, with the shares `size_factor` of the effect.
fn barndoor_class(raw: vec4<f32>, screen: vec4<f32>, radii: vec2<f32>, size_factor: vec2<f32>, sign_value: f32) -> u32 {
    if lens.barndoors_gamma <= 0.0 { return 2u; }
    let scale = pixel_aspect_scale();
    // The doors reach furthest at the largest place on each side, and least at the smallest, which is none across the middle.
    let below = min(screen.xy, vec2<f32>(0.0));
    let above = max(screen.zw, vec2<f32>(0.0));
    let across = (screen.xy < vec2<f32>(0.0)) & (screen.zw >= vec2<f32>(0.0));
    let most = max(select(vec2<f32>(0.0), barndoor_share(min(below, vec2<f32>(-1.0e-30)), size_factor.y), screen.xy < vec2<f32>(0.0)),
        select(vec2<f32>(0.0), barndoor_share(above, size_factor.y), screen.zw >= vec2<f32>(0.0)));
    let nearest = select(max(screen.xy, vec2<f32>(0.0)), min(screen.zw, vec2<f32>(-1.0e-30)), screen.zw < vec2<f32>(0.0));
    let least = select(barndoor_share(nearest, size_factor.x), vec2<f32>(0.0), across);
    let ends = array<vec2<f32>, 2>(radii.x / scale, radii.y / scale);
    let low = min(ends[0] * (1.0 - most), ends[1] * (1.0 - most)) + max(1.0 - ends[1] * most, vec2<f32>(0.0));
    let high = max(ends[0] * (1.0 - least), ends[1] * (1.0 - least)) + max(1.0 - ends[0] * least, vec2<f32>(0.0));
    // Distances towards the side that the doors close.
    let furthest = max(abs(raw.xy), abs(raw.zw));
    let towards = (screen.xy >= vec2<f32>(0.0)) == vec2<bool>(barndoor_side(sign_value) > 0.0);
    let nearest_way = select(select(-raw.zw, raw.xy, towards), -furthest, across);
    let furthest_way = select(select(-raw.xy, raw.zw, towards), furthest, across);
    let margin = max(max(abs(low), abs(high)), max(furthest, vec2<f32>(1.0))) * (32.0 * 1.1920929e-7);
    if any((least > vec2<f32>(0.0)) & (nearest_way >= high + BARNDOOR_OPEN + margin)) { return 0u; }
    if all((most <= vec2<f32>(0.0)) | (furthest_way <= low - BARNDOOR_OPEN - margin)) { return 1u; }
    return 2u;
}

// `barndoor_class` of a node whose pixels all have the CoC `coc`.
fn barndoor_node(node: IntegralNode, destination: vec2<u32>, coc: f32, sign_value: f32) -> u32 {
    let raw = widen_box(vec4<f32>(vec2<f32>(node.bounds.xy) - vec2<f32>(destination), vec2<f32>(node.bounds.zw - vec2<u32>(1u)) - vec2<f32>(destination)));
    let center_delta = vec2<f32>(lens.full_region.xy) + vec2<f32>(destination) - lens.center;
    let screen = scale_box(add_box(raw, vec4<f32>(center_delta, center_delta)), vec2<f32>(screen_inverse_y()) / screen_normalizer());
    return barndoor_class(raw, screen, vec2<f32>(coc), vec2<f32>(clamp(coc * 0.2, 0.0, 1.0)), sign_value);
}

fn lens_bounds(bounds: vec4<u32>, destination: vec2<u32>, radius_min: f32, radius_max: f32, sign_value: f32) -> LensBounds {
    let raw = widen_box(vec4<f32>(vec2<f32>(bounds.xy) - vec2<f32>(destination), vec2<f32>(bounds.zw - vec2<u32>(1u)) - vec2<f32>(destination)));
    var result = LensBounds(raw, 1u);
    let flags = non_uniform_flags();
    let corrected = scale_box(raw, pixel_aspect_scale());
    let normalizer = screen_normalizer();
    if any(normalizer == vec2<f32>(0.0)) || radius_min <= 0.0 {
        return LensBounds(vec4<f32>(-3.402823e38, -3.402823e38, 3.402823e38, 3.402823e38), 2u);
    }
    let real_position = vec2<f32>(lens.full_region.xy) + vec2<f32>(destination);
    let center_delta = real_position - lens.center;
    let inverse_y = select(1.0, -1.0, (lens_flags() & GLOBAL_INVERSE_Y) != 0u);
    let screen = scale_box(add_box(raw, vec4<f32>(center_delta, center_delta)), vec2<f32>(inverse_y) / normalizer);
    let size_factor = vec2<f32>(clamp(radius_min * 0.2, 0.0, 1.0), clamp(radius_max * 0.2, 0.0, 1.0));
    if (flags & 0x01u) != 0u {
        result.opacity = combine_opacity(result.opacity, catseye_class(screen, scale_box(multiply_box(corrected, vec4<f32>(vec2<f32>(1.0 / catseye_reach(radius_max)), vec2<f32>(1.0 / catseye_reach(radius_min)))), vec2<f32>(2.0 * sign_value)), size_factor, sign_value));
    }
    if (flags & 0x20u) != 0u {
        result.opacity = combine_opacity(result.opacity, barndoor_class(raw, screen, vec2<f32>(radius_min, radius_max), size_factor, sign_value));
    }
    if (flags & 0x10u) != 0u {
        if lens.astigmatism_gamma <= 0.0 {
            result.distance = vec4<f32>(-3.402823e38, -3.402823e38, 3.402823e38, 3.402823e38);
        } else {
            let scale = pixel_aspect_scale();
            let offset = astigmatic_box(corrected, center_delta * scale, normalizer * scale) * (1.0 / scale).xyxy;
            // The leaf drops the offset where the destination's pixel position
            // equals the screen position, which only a node whose screen box
            // holds that position can reach.
            let suppressible = all((real_position >= screen.xy) & (real_position <= screen.zw));
            let lowest = select(offset.xy, min(offset.xy, vec2<f32>(0.0)), suppressible);
            let highest = select(offset.zw, max(offset.zw, vec2<f32>(0.0)), suppressible);
            result.distance = add_box(raw, vec4<f32>(lowest, highest));
        }
    }
    return result;
}

// Mask of the channels for which `chosen` holds.
fn channel_bits(chosen: vec4<bool>) -> u32 {
    return select(0u, 1u, chosen.x) | select(0u, 2u, chosen.y) | select(0u, 4u, chosen.z) | select(0u, 8u, chosen.w);
}

// `aperture_node_class_for` of discs with an axial radius per channel, for a
// node whose lowest and highest offsets to the destination are `offsets`. All
// channels are tested at once: one by one cost a quarter of an axial frame.
fn axial_disc_class(offsets: vec4<f32>, coc_min: f32, coc_max: f32, sign_value: f32, search_radius: f32, opacity: u32, channels: u32) -> NodeClass {
    return axial_discs_class(offsets, vec4<f32>(coc_min), vec4<f32>(coc_max), sign_value, search_radius, opacity, channels);
}

// `axial_disc_class` with a range of CoCs for each channel.
fn axial_discs_class(offsets: vec4<f32>, coc_min: vec4<f32>, coc_max: vec4<f32>, sign_value: f32, search_radius: f32, opacity: u32, channels: u32) -> NodeClass {
    var result = NodeClass(0u, 0u, vec4<f32>(0.0));
    let scales = axial_radii(sign_value) * sign_value;
    let lower_radius = max(coc_min * abs(scales), vec4<f32>(0.5));
    let upper_radius = max(coc_max * abs(scales), vec4<f32>(0.5));
    var shift_x = vec4<f32>(0.0);
    var shift_y = vec4<f32>(0.0);
    if (lens_flags() & GLOBAL_INVERSE_FOREGROUND) != 0u && lens.filter_resolution.x > 0u && lens.filter_resolution.y > 0u {
        let shift = 2.0 / vec2<f32>(lens.filter_resolution);
        shift_x = select(vec4<f32>(0.0), vec4<f32>(shift.x), sign_value * scales > vec4<f32>(0.0));
        shift_y = select(vec4<f32>(0.0), vec4<f32>(shift.y), sign_value * scales > vec4<f32>(0.0));
    }
    let x_lo = offsets.x + shift_x * lower_radius;
    let x_hi = offsets.z + shift_x * upper_radius;
    let y_lo = offsets.y + shift_y * lower_radius;
    let y_hi = offsets.w + shift_y * upper_radius;
    let x_padding = max(max(abs(x_lo), abs(x_hi)), vec4<f32>(1.0)) * (16.0 * 1.1920929e-7);
    let y_padding = max(max(abs(y_lo), abs(y_hi)), vec4<f32>(1.0)) * (16.0 * 1.1920929e-7);
    let x_closest = max(max(x_lo - x_padding, vec4<f32>(0.0)), -(x_hi + x_padding));
    let y_closest = max(max(y_lo - y_padding, vec4<f32>(0.0)), -(y_hi + y_padding));
    let x_farthest = max(abs(x_lo - x_padding), abs(x_hi + x_padding));
    let y_farthest = max(abs(y_lo - y_padding), abs(y_hi + y_padding));
    let outer = upper_radius + 0.5;
    let inner = max(lower_radius - 0.5, vec4<f32>(0.0));
    result.empty_mask = channel_bits(x_closest * x_closest + y_closest * y_closest >= outer * outer) & channels;
    if opacity == 1u {
        // Below half a pixel of radius `inner` is zero and nothing is inside.
        let inside = x_farthest * x_farthest + y_farthest * y_farthest <= inner * inner;
        result.accept_mask = channel_bits(inside) & channels;
        result.coefficient = select(vec4<f32>(0.0), search_radius * search_radius / (scales * scales), inside);
    }
    return result;
}

fn aperture_node_class(
    bounds: vec4<u32>, destination: vec2<u32>, coc_min: f32, coc_max: f32,
    sign_value: f32, search_radius: f32,
) -> NodeClass {
    return aperture_node_class_for(bounds, destination, coc_min, coc_max, sign_value, search_radius, CHANNEL_MASK, 1.0);
}

// `aperture_node_class` for the channels of `channels`. Apertures whose
// channels weigh differently classify each channel on its own, and a caller
// with one radius per channel needs one channel per call; the bits of the
// other channels are then left unset.
fn aperture_node_class_for(
    bounds: vec4<u32>, destination: vec2<u32>, coc_min: f32, coc_max: f32,
    sign_value: f32, search_radius: f32, channels: u32, spread: f32,
) -> NodeClass {
    let plain = aperture_node_class_unweighted(bounds, destination, coc_min, coc_max, sign_value, search_radius, channels);
    if !has_spherical() || plain.accept_mask == 0u { return plain; }
    return spherical_node_class(plain, bounds, destination, coc_min, coc_max, sign_value, spread);
}

// The spherical profile at the share `u` of the radius for `k`, with its first and second derivatives in `u` and the
// Laplacian of the profile as a function of the position, in (value, slope, laplacian) of the result. The slopes are
// closed forms in the pupil radius `rho`, so one solve serves all three.
fn spherical_derivatives(u: f32, k: f32) -> vec3<f32> {
    let t = clamp(u, 0.0, 1.0);
    let c = 1.0 + 2.0 * k;
    let rho = spherical_pupil(t, k, c);
    let rho2 = rho * rho;
    let a = 1.0 + 2.0 * k * rho2;
    let b = 1.0 + 6.0 * k * rho2;
    let product = a * b;
    let product_slope = 4.0 * k * rho * (b + 3.0 * a);
    let product_curve = 4.0 * k * (b + 3.0 * a) + 96.0 * k * k * rho2;
    let value = c * c / product;
    let slope_rho = -c * c * product_slope / (product * product);
    let curve_rho = c * c * (2.0 * product_slope * product_slope / (product * product * product) - product_curve / (product * product));
    let du = b / c;
    let ddu = 12.0 * k * rho / c;
    let slope = slope_rho / du;
    let curve = (curve_rho - slope * ddu) / (du * du);
    return vec3<f32>(value, slope, curve + slope / max(t, 1.0e-3));
}

// A node that `aperture_node_class_unweighted` accepts is weighed with the mean of the spherical profile over it:
// its value at the node's centre plus the second-order term, `h^2 / 12` times the Laplacian for a node of
// half-diagonal `h` in units of the radius. It keeps that only where the error stays small: the colour that varies
// across the node (`spread`, a share of its sum) times the slope and `h` must be below `SPHERICAL_NODE_TOLERANCE` of
// the weight, and the second-order term below `SPHERICAL_CURVATURE_LIMIT` of it, which bounds the terms that are
// left. Elsewhere, and where `k` fades in across the node's radii, the node descends.
fn spherical_node_class(plain: NodeClass, bounds: vec4<u32>, destination: vec2<u32>, coc_min: f32, coc_max: f32, sign_value: f32, spread: f32) -> NodeClass {
    var offsets = widen_box(vec4<f32>(vec2<f32>(bounds.xy) - vec2<f32>(destination), vec2<f32>(bounds.zw - vec2<u32>(1u)) - vec2<f32>(destination)));
    if (non_uniform_flags() & 0x10u) != 0u { offsets = lens_bounds(bounds, destination, coc_min, coc_max, sign_value).distance; }
    return spherical_discs_class(plain, offsets, vec4<f32>(coc_min), vec4<f32>(coc_max), sign_value, spread);
}

// `spherical_node_class` of a node whose pixels are seen at `distances`, with a range of CoCs for each channel.
fn spherical_discs_class(plain: NodeClass, distances: vec4<f32>, coc_min: vec4<f32>, coc_max: vec4<f32>, sign_value: f32, spread: f32) -> NodeClass {
    var result = plain;
    let offsets = scale_box(distances, aperture_squeeze());
    let centre = 0.5 * (offsets.xy + offsets.zw);
    let half_diagonal = 0.5 * length(offsets.zw - offsets.xy);
    let scales = axial_radii(sign_value) * sign_value;
    let lower = max(coc_min * abs(scales), vec4<f32>(0.5));
    let upper = max(coc_max * abs(scales), vec4<f32>(0.5));
    var shift = vec2<f32>(0.0);
    if (lens_flags() & GLOBAL_INVERSE_FOREGROUND) != 0u && lens.filter_resolution.x > 0u && lens.filter_resolution.y > 0u {
        shift = 2.0 / vec2<f32>(lens.filter_resolution);
    }
    let axial = (lens_flags() & GLOBAL_AXIAL_ABERRATION) != 0u;
    var twin = alpha_twin(scales);
    if component(upper, twin) != upper.w || component(lower, twin) != lower.w { twin = 3u; }
    var last = 0u;
    for (var channel = 0u; channel < select(1u, 4u, axial); channel++) {
        let bit = 1u << channel;
        if (result.accept_mask & bit) == 0u { continue; }
        if channel == 3u && twin != 3u && (plain.accept_mask & (1u << twin)) != 0u {
            // The alpha blurs like a colour whose profile is known.
            result.accept_mask &= ~select(bit, 0u, (result.accept_mask & (1u << twin)) != 0u);
            result.coefficient.w = component(result.coefficient, twin);
            continue;
        }
        let side = select(-1.0, 1.0, sign_value * component(scales, channel) > 0.0);
        let k = spherical_k(component(upper, channel) * side);
        let steady = k == spherical_k(component(lower, channel) * side);
        if k == 0.0 && steady { continue; }
        let radius = 0.5 * (component(lower, channel) + component(upper, channel));
        let profile = spherical_derivatives(length(centre + select(vec2<f32>(0.0), shift * radius, side > 0.0)) / radius, k);
        let reach = half_diagonal / radius;
        let second = reach * reach * profile.z / 12.0;
        let mean = profile.x + second;
        if !steady || spread * reach * abs(profile.y) > SPHERICAL_NODE_TOLERANCE * mean || abs(second) > spherical_curvature_limit(spread) * mean {
            result.accept_mask &= ~bit;
            result.coefficient = with_component(result.coefficient, channel, 0.0);
        } else {
            result.coefficient = with_component(result.coefficient, channel, component(result.coefficient, channel) * mean);
        }
        last = channel + 1u;
    }
    if !axial && last != 0u {
        // One channel stands for all of them without axial aberration.
        let accepted = (result.accept_mask & 1u) != 0u;
        result.accept_mask = select(0u, CHANNEL_MASK, accepted) | (result.accept_mask & ~CHANNEL_MASK);
        result.coefficient = vec4<f32>(select(0.0, result.coefficient.x, accepted));
    }
    return result;
}

// Share of the summed colour of `node` that varies across it, for `spherical_node_class`: its deviation over its
// sum, where the trees carry deviations and every pixel is valid; otherwise all of it.
fn node_spread(node: IntegralNode, index: u32, near_tree: bool) -> f32 {
    if !has_spherical() || arrayLength(&near_nodes) <= tree_length() { return 1.0; }
    let area = f32((node.bounds.z - node.bounds.x) * (node.bounds.w - node.bounds.y));
    if node.weighted_valid * node.coc_max * node.coc_max < 0.9999 * area { return 1.0; }
    let color = node.weighted_premul;
    let total = max(max(color.x, color.y), max(color.z, color.w));
    if total <= 0.0 { return 0.0; }
    return min(node_deviation(index, near_tree) / total, 1.0);
}

// `node_spread` for a potential disc, which reads occupancy only: nothing varies in a node that is all occupied or empty.
fn occupancy_spread(node: IntegralNode) -> f32 {
    return select(1.0, 0.0, node.occupied_area <= 0.0 || node.occupied_area >= f32((node.bounds.z - node.bounds.x) * (node.bounds.w - node.bounds.y)));
}

// The share `spread` of a node that adds `light` to the sums of a pixel, of which the whole lens gives about PI. What varies
// in a node that adds little can't be seen, so its spread counts less: it is weighed with its mean profile as long as its
// error stays below `SPHERICAL_NODE_LIGHT` times `SPHERICAL_NODE_TOLERANCE`.
fn counted_spread(spread: f32, light: f32) -> f32 { return spread * min(light / SPHERICAL_NODE_LIGHT, 1.0); }

// `node_spread` of a node in a disc walk, by the light that it adds.
fn disc_spread(node: IntegralNode, index: u32, near_tree: bool) -> f32 {
    if !has_spherical() { return 1.0; }
    let color = node.weighted_premul;
    return counted_spread(node_spread(node, index, near_tree), max(max(max(color.x, color.y), max(color.z, color.w)), node.weighted_valid));
}

// `occupancy_spread` of a node in the potential disc of `radius`.
fn potential_spread(node: IntegralNode, radius: f32) -> f32 {
    return counted_spread(occupancy_spread(node), f32((node.bounds.z - node.bounds.x) * (node.bounds.w - node.bounds.y)) / max(radius * radius, 0.25));
}

fn aperture_node_class_unweighted(
    bounds: vec4<u32>, destination: vec2<u32>, coc_min: f32, coc_max: f32,
    sign_value: f32, search_radius: f32, channels: u32,
) -> NodeClass {
    var result = NodeClass(0u, 0u, vec4<f32>(0.0));
    if has_coma() {
        // Only what lies outside the shape is settled for the whole node.
        let scales = abs(axial_radii(sign_value));
        let largest = max(max(max(scales.x, scales.y), max(scales.z, scales.w)), 1.0);
        let smallest = min(min(min(scales.x, scales.y), min(scales.z, scales.w)), 1.0);
        let upper = max(coc_max * largest, 0.5);
        let box = coma_box(bounds, vec2<f32>(destination), 1u, max(coc_min * smallest, 0.5), upper, sign_value > 0.0);
        let closest = max(max(box.xy, vec2<f32>(0.0)), -box.zw);
        if dot(closest, closest) >= (upper + 0.51) * (upper + 0.51) { result.empty_mask = channels; }
        return result;
    }
    var source_x = Interval(f32(bounds.x) - f32(destination.x), f32(bounds.z - 1u) - f32(destination.x));
    var source_y = Interval(f32(bounds.y) - f32(destination.y), f32(bounds.w - 1u) - f32(destination.y));
    var opacity = 1u;
    // What the lens effects clip is asked last for a disc: most nodes are settled by the disc alone. Only astigmatism moves it.
    // Astigmatism without axial aberration asks at once: that way it needs the bounds of the node once, not twice.
    let warps = (non_uniform_flags() & 0x10u) != 0u;
    let clips_later = !PLAIN_CIRCLE && (lens_flags() & (GLOBAL_SIMPLE_DISC | GLOBAL_USE_NON_UNIFORM)) == (GLOBAL_SIMPLE_DISC | GLOBAL_USE_NON_UNIFORM) &&
        (!warps || (lens_flags() & GLOBAL_AXIAL_ABERRATION) != 0u);
    if clips_later && warps {
        let distance = lens_bounds(bounds, destination, coc_min, coc_max, sign_value).distance;
        source_x = Interval(distance.x, distance.z);
        source_y = Interval(distance.y, distance.w);
    } else if !PLAIN_CIRCLE && (lens_flags() & GLOBAL_USE_NON_UNIFORM) != 0u && !clips_later {
        let bounded = lens_bounds(bounds, destination, coc_min, coc_max, sign_value);
        source_x = Interval(bounded.distance.x, bounded.distance.z);
        source_y = Interval(bounded.distance.y, bounded.distance.w);
        opacity = bounded.opacity;
        if opacity == 0u { return NodeClass(CHANNEL_MASK, 0u, vec4<f32>(0.0)); }
    }
    if !PLAIN_CIRCLE {
        let scale = pixel_aspect_scale();
        source_x = scale_interval(source_x, scale.x);
        source_y = scale_interval(source_y, scale.y);
    }
    if PLAIN_CIRCLE || (lens_flags() & (GLOBAL_SIMPLE_DISC | GLOBAL_AXIAL_ABERRATION)) == GLOBAL_SIMPLE_DISC {
        let radius = vec2<f32>(max(coc_min, 0.5), max(coc_max, 0.5));
        var shift = vec2<f32>(0.0);
        if sign_value > 0.0 {
            shift = settings.radius.zw;
            if (lens_flags() & GLOBAL_INVERSE_FOREGROUND) != 0u &&
               lens.filter_resolution.x > 0u && lens.filter_resolution.y > 0u {
                shift = 2.0 / vec2<f32>(lens.filter_resolution);
            }
        }
        // Bound source distance plus the radius-dependent aperture phase in
        // pixel space; squared distances avoid division and square roots.
        let phase_min = min(shift * radius.x, shift * radius.y);
        let phase_max = max(shift * radius.x, shift * radius.y);
        let lo = vec2<f32>(source_x.lo, source_y.lo) + phase_min;
        let hi = vec2<f32>(source_x.hi, source_y.hi) + phase_max;
        let padding = max(max(abs(lo), abs(hi)), vec2<f32>(1.0)) * (16.0 * 1.1920929e-7);
        let lower = lo - padding;
        let upper = hi + padding;
        let closest = max(max(lower, vec2<f32>(0.0)), -upper);
        let farthest = max(abs(lower), abs(upper));
        let outer = radius.y + 0.5;
        let inner = max(radius.x - 0.5, 0.0);
        if dot(closest, closest) >= outer * outer {
            result.empty_mask = CHANNEL_MASK;
            return result;
        }
        if clips_later {
            opacity = lens_bounds(bounds, destination, coc_min, coc_max, sign_value).opacity;
            if opacity == 0u { return NodeClass(CHANNEL_MASK, 0u, vec4<f32>(0.0)); }
        }
        if dot(farthest, farthest) <= inner * inner {
            let weight_scale = node_weight_scale(coc_min, coc_max, 1.0);
            if weight_scale > 0.0 && opacity == 1u {
                result.accept_mask = CHANNEL_MASK;
                result.coefficient = vec4<f32>(search_radius * search_radius * weight_scale);
            }
        }
        return result;
    }
    if !PLAIN_CIRCLE && (lens_flags() & (GLOBAL_USE_NON_UNIFORM | GLOBAL_AXIAL_ABERRATION)) == 0u {
        let radius = Interval(max(coc_min, 0.5), max(coc_max, 0.5));
        let diameter = Interval(max(radius.lo * 2.0, 1.0), max(radius.hi * 2.0, 1.0));
        let extent = aperture_extent();
        let ux = ratio_interval(source_x, scale_interval(diameter, extent.x));
        let uy = ratio_interval(source_y, scale_interval(diameter, extent.y));
        var uv_min = vec2<f32>(0.5 - ux.hi, 0.5 - uy.hi);
        var uv_max = vec2<f32>(0.5 - ux.lo, 0.5 - uy.lo);
        if (lens_flags() & GLOBAL_INVERSE_FOREGROUND) != 0u && sign_value > 0.0 {
            let shift = 1.0 / vec2<f32>(lens.filter_resolution);
            uv_min -= shift;
            uv_max -= shift;
        }
        let uv_padding = max(max(abs(uv_min), abs(uv_max)), vec2<f32>(1.0)) * (16.0 * 1.1920929e-7);
        uv_min -= uv_padding;
        uv_max += uv_padding;
        let closest = max(
            max(uv_min - vec2<f32>(0.5), vec2<f32>(0.0)),
            vec2<f32>(0.5) - uv_max,
        );
        // The rim is a pixel wide, half of it outside the disc.
        let rim = 0.5 + 0.5 / diameter.lo;
        if dot(closest, closest) >= rim * rim * (1.0 + 128.0 * 1.1920929e-7) {
            result.empty_mask = CHANNEL_MASK;
            return result;
        }
        // Nodes inside the disk descend to their pixels. Aggregating them needs
        // an aperture range per node and channel, which measured slower than
        // the pixels it saves, for flat apertures too.
        return result;
    }
    if (lens_flags() & GLOBAL_SIMPLE_DISC) != 0u {
        result = axial_disc_class(vec4<f32>(source_x.lo, source_y.lo, source_x.hi, source_y.hi), coc_min, coc_max, sign_value, search_radius, opacity, channels);
        if clips_later && result.empty_mask != channels {
            opacity = lens_bounds(bounds, destination, coc_min, coc_max, sign_value).opacity;
            if opacity == 0u { return NodeClass(CHANNEL_MASK, 0u, vec4<f32>(0.0)); }
            if opacity != 1u { return NodeClass(result.empty_mask, 0u, vec4<f32>(0.0)); }
        }
        return result;
    }
    for (var channel = 0u; channel < 4u; channel++) {
        let bit = 1u << channel;
        if (channels & bit) == 0u { continue; }
        let scale = select(1.0, axial_scale(sign_value, channel), (lens_flags() & GLOBAL_AXIAL_ABERRATION) != 0u);
        if scale != scale || abs(scale) > 3.402823e38 { continue; }
        let radius = Interval(max(coc_min * abs(scale), 0.5), max(coc_max * abs(scale), 0.5));
        if radius.lo <= 0.0 { continue; }

        let diameter = Interval(max(radius.lo * 2.0, 1.0), max(radius.hi * 2.0, 1.0));
        let extent = aperture_extent();
        var ux = ratio_interval(source_x, scale_interval(diameter, extent.x));
        var uy = ratio_interval(source_y, scale_interval(diameter, extent.y));
        var uv_min = vec2<f32>(0.5 - ux.hi, 0.5 - uy.hi);
        var uv_max = vec2<f32>(0.5 - ux.lo, 0.5 - uy.lo);
        if (lens_flags() & GLOBAL_INVERSE_FOREGROUND) != 0u && sign_value * scale > 0.0 {
            if lens.filter_resolution.x == 0u || lens.filter_resolution.y == 0u { continue; }
            let shift = 1.0 / vec2<f32>(lens.filter_resolution);
            uv_min -= shift;
            uv_max -= shift;
        }
        let uv_padding = max(max(abs(uv_min), abs(uv_max)), vec2<f32>(1.0)) * (16.0 * 1.1920929e-7);
        uv_min -= uv_padding;
        uv_max += uv_padding;
        let outside = max(max(uv_min - vec2<f32>(0.5), vec2<f32>(0.0)), vec2<f32>(0.5) - uv_max);
        let rim = 0.5 + 0.5 / diameter.lo;
        if dot(outside, outside) >= rim * rim * (1.0 + 128.0 * 1.1920929e-7) {
            result.empty_mask |= bit;
            continue;
        }
        let min_resolution = f32(min(lens.filter_resolution.x, lens.filter_resolution.y));
        if min_resolution <= 0.0 { continue; }
        let density = aperture_texel_density();
        let lod_min = max(log2(density / diameter.hi), 0.0);
        let lod_max = max(log2(density / diameter.lo), 0.0);
        let range = filter_range(uv_min, uv_max, lod_min, lod_max);
        if !range.valid { continue; }
        let minimum = component(range.min, channel);
        let maximum = component(range.max, channel);
        if minimum == 0.0 && maximum == 0.0 {
            result.empty_mask |= bit;
        } else if minimum == maximum {
            let farthest = max(
                max(length(uv_min - vec2<f32>(0.5)), length(uv_max - vec2<f32>(0.5))),
                max(length(vec2<f32>(uv_min.x, uv_max.y) - vec2<f32>(0.5)), length(vec2<f32>(uv_max.x, uv_min.y) - vec2<f32>(0.5))),
            );
            if farthest < 0.5 - 0.5 / diameter.lo {
                let weight_scale = node_weight_scale(coc_min, coc_max, scale);
                if weight_scale > 0.0 && opacity == 1u {
                    result.accept_mask |= bit;
                    result.coefficient = with_component(result.coefficient, channel, minimum * search_radius * search_radius * weight_scale);
                }
            }
        }
    }
    return result;
}

fn load_node(index: u32, near_tree: bool) -> IntegralNode {
    let place = topology[index];
    var sums: NodeSums;
    if near_tree { sums = near_nodes[index]; } else { sums = far_nodes[index]; }
    let bounds = vec4<u32>(place.x & 0xffffu, place.x >> 16u, place.y & 0xffffu, place.y >> 16u);
    return IntegralNode(sums.weighted_premul, bounds, place.z, place.w, sums.coc_min, sums.coc_max, sums.weighted_valid, sums.occupied_area);
}

// Whether child `child` of a node is a single pixel, which is visited here.
fn has_leaf(node: IntegralNode, child: u32) -> bool {
    return (node.leaves & (1u << (28u + child))) != 0u;
}

fn leaf_position(node: IntegralNode, child: u32) -> vec2<u32> {
    return node.bounds.xy + vec2<u32>(child & 1u, child >> 1u) * (node.leaves & 0x0fffffffu);
}

// The node buffers may hold deviation records after their nodes, so their own
// length is not the number of nodes.
fn tree_length() -> u32 { return topology[0].z; }

// Deviation of the summed colour in node `index`: the records after the nodes
// hold eight values each, in node order.
fn node_deviation(index: u32, near_tree: bool) -> f32 {
    let record = tree_length() + (index >> 3u);
    let slot = index & 7u;
    var values: NodeSums;
    if near_tree { values = near_nodes[record]; } else { values = far_nodes[record]; }
    if slot < 4u { return values.weighted_premul[slot]; }
    return vec4<f32>(values.coc_min, values.coc_max, values.weighted_valid, values.occupied_area)[slot - 4u];
}

// Prepared pixel without its colour: `premul` holds the factor that turns the
// stored premultiplied-by-validity colour into the pixel's own.
fn load_leaf_meta(position: vec2<u32>, near_front: bool) -> IntegralPixel {
    var metadata: vec4<f32>;
    if near_front { metadata = textureLoad(near_metadata, vec2<i32>(position), 0); }
    else { metadata = textureLoad(far_metadata, vec2<i32>(position), 0); }
    let valid = clamp(metadata.y, 0.0, 1.0);
    if valid <= 0.0 { return IntegralPixel(vec4<f32>(0.0), 0.0, 0.0, 0.0); }
    let coc = metadata.x / valid;
    let front = select(1.0, smoothstep(1.0, 2.0, max(coc, 0.0)), near_front);
    let occupied = valid * front;
    return IntegralPixel(vec4<f32>(1.0 / valid), select(abs(coc), max(coc, 0.0), near_front), occupied, occupied);
}

fn load_leaf_color(position: vec2<u32>, near_front: bool) -> vec4<f32> {
    if near_front { return textureLoad(near_color, vec2<i32>(position), 0); }
    return textureLoad(far_color, vec2<i32>(position), 0);
}

// Not composed of the two functions above: that cost the catseye gather 2.5%.
fn load_integral_pixel(position: vec2<u32>, near_front: bool) -> IntegralPixel {
    var metadata: vec4<f32>;
    var color: vec4<f32>;
    if near_front {
        metadata = textureLoad(near_metadata, vec2<i32>(position), 0);
        color = textureLoad(near_color, vec2<i32>(position), 0);
    } else {
        metadata = textureLoad(far_metadata, vec2<i32>(position), 0);
        color = textureLoad(far_color, vec2<i32>(position), 0);
    }
    let valid = clamp(metadata.y, 0.0, 1.0);
    if valid <= 0.0 { return IntegralPixel(vec4<f32>(0.0), 0.0, 0.0, 0.0); }
    let coc = metadata.x / valid;
    let front = select(1.0, smoothstep(1.0, 2.0, max(coc, 0.0)), near_front);
    let occupied = valid * front;
    return IntegralPixel(
        color / valid,
        select(abs(coc), max(coc, 0.0), near_front),
        occupied,
        occupied,
    );
}

// The four pixels of a 2x2 block of a disc walk, in the order of
// textureGather: pixel offsets to the destination, inverse stored validity,
// CoC and (front) validity. Reading and weighing the block at once instead of
// pixel by pixel measured 4% to 9% of a plain disc frame on Metal, and half of
// a frame with a lens effect.
struct LeafQuad {
    dx: vec4<f32>,
    dy: vec4<f32>,
    inverse_valid: vec4<f32>,
    coc: vec4<f32>,
    valid: vec4<f32>,
};

// Corner shared by the four pixels of `node`, from which a gather reads them.
fn quad_uv(node: IntegralNode) -> vec2<f32> {
    return vec2<f32>(node.bounds.xy + vec2<u32>(1u)) / vec2<f32>(settings.frame.xy);
}

fn load_quad(node: IntegralNode, destination: vec2<u32>, near_front: bool) -> LeafQuad {
    let uv = quad_uv(node);
    var coc_valid: vec4<f32>;
    var validity: vec4<f32>;
    if near_front {
        coc_valid = textureGather(0, near_metadata, linear_sampler, uv);
        validity = textureGather(1, near_metadata, linear_sampler, uv);
    } else {
        coc_valid = textureGather(0, far_metadata, linear_sampler, uv);
        validity = textureGather(1, far_metadata, linear_sampler, uv);
    }
    let offset = vec2<f32>(node.bounds.xy) - vec2<f32>(destination);
    let valid = clamp(validity, vec4<f32>(0.0), vec4<f32>(1.0));
    let inverse = select(vec4<f32>(0.0), 1.0 / valid, valid > vec4<f32>(0.0));
    let coc = coc_valid * inverse;
    let front = select(vec4<f32>(1.0), smoothstep(vec4<f32>(1.0), vec4<f32>(2.0), max(coc, vec4<f32>(0.0))), near_front);
    return LeafQuad(
        offset.x + vec4<f32>(0.0, 1.0, 1.0, 0.0), offset.y + vec4<f32>(1.0, 1.0, 0.0, 0.0),
        inverse, select(abs(coc), max(coc, vec4<f32>(0.0)), near_front), valid * front,
    );
}

// Lens effects on the block: the offsets its pixels are seen at and their
// opacity.
struct QuadLens {
    x: vec4<f32>,
    y: vec4<f32>,
    opacity: vec4<f32>,
};

fn quad_lens(quad: LeafQuad, coc: vec4<f32>, sign_value: f32, destination: vec2<u32>) -> QuadLens {
    return quad_lens_parts(quad, coc, sign_value, destination, true);
}

// `quad_lens`, with the barndoors only when `barndoors`, see `non_uniform_parts`.
fn quad_lens_parts(quad: LeafQuad, coc: vec4<f32>, sign_value: f32, destination: vec2<u32>, barndoors: bool) -> QuadLens {
    var result = QuadLens(quad.dx, quad.dy, vec4<f32>(1.0));
    if !PLAIN_CIRCLE && (lens_flags() & GLOBAL_USE_NON_UNIFORM) != 0u {
        let v0 = non_uniform_parts(destination, vec2<f32>(quad.dx.x, quad.dy.x), sign_value * coc.x, barndoors);
        let v1 = non_uniform_parts(destination, vec2<f32>(quad.dx.y, quad.dy.y), sign_value * coc.y, barndoors);
        let v2 = non_uniform_parts(destination, vec2<f32>(quad.dx.z, quad.dy.z), sign_value * coc.z, barndoors);
        let v3 = non_uniform_parts(destination, vec2<f32>(quad.dx.w, quad.dy.w), sign_value * coc.w, barndoors);
        result.x += vec4<f32>(v0.offset.x, v1.offset.x, v2.offset.x, v3.offset.x);
        result.y += vec4<f32>(v0.offset.y, v1.offset.y, v2.offset.y, v3.offset.y);
        result.opacity = vec4<f32>(v0.opacity, v1.opacity, v2.opacity, v3.opacity);
    }
    return result;
}

// Disc weights of the block for the CoC `radius`, like `aperture_weight` of a
// disc with the aperture phase `shift` per pixel of radius.
fn quad_weights(block: QuadLens, radius: vec4<f32>, shift: vec2<f32>, sign_value: f32) -> vec4<f32> {
    let support = max(radius, vec4<f32>(0.5));
    let scale = pixel_aspect_scale();
    let x = block.x * scale.x + shift.x * support;
    let y = block.y * scale.y + shift.y * support;
    let reach = sqrt(x * x + y * y);
    let kernel = clamp(support - reach + 0.5, vec4<f32>(0.0), vec4<f32>(1.0));
    // `sign_value` may carry the axial scale that `radius` already has: only its side counts.
    return kernel * block.opacity * spherical_weights(reach, radius * select(-1.0, 1.0, sign_value > 0.0)) / (support * support);
}

// Sum of the stored colours of the block, each channel weighted by its column
// of `weights`.
fn quad_color_channels(node: IntegralNode, weights: mat4x4<f32>, near_front: bool) -> vec4<f32> {
    let uv = quad_uv(node);
    if near_front {
        return vec4<f32>(
            dot(textureGather(0, near_color, linear_sampler, uv), weights[0]), dot(textureGather(1, near_color, linear_sampler, uv), weights[1]),
            dot(textureGather(2, near_color, linear_sampler, uv), weights[2]), dot(textureGather(3, near_color, linear_sampler, uv), weights[3]),
        );
    }
    return vec4<f32>(
        dot(textureGather(0, far_color, linear_sampler, uv), weights[0]), dot(textureGather(1, far_color, linear_sampler, uv), weights[1]),
        dot(textureGather(2, far_color, linear_sampler, uv), weights[2]), dot(textureGather(3, far_color, linear_sampler, uv), weights[3]),
    );
}

// Sum of the stored colours of the block weighted by `weights`.
fn quad_color(node: IntegralNode, weights: vec4<f32>, near_front: bool) -> vec4<f32> {
    return quad_color_channels(node, mat4x4<f32>(weights, weights, weights, weights), near_front);
}

// Aperture phase of a disc source per pixel of radius.
fn disc_phase(sign_value: f32) -> vec2<f32> {
    if sign_value <= 0.0 { return vec2<f32>(0.0); }
    if (lens_flags() & GLOBAL_INVERSE_FOREGROUND) != 0u && lens.filter_resolution.x > 0u && lens.filter_resolution.y > 0u {
        return 2.0 / vec2<f32>(lens.filter_resolution);
    }
    if !PLAIN_CIRCLE && (lens_flags() & (GLOBAL_USE_NON_UNIFORM | GLOBAL_AXIAL_ABERRATION)) != 0u { return vec2<f32>(0.0); }
    return settings.radius.zw;
}

// Four leaf children of one pixel each.
const QUAD_LEAVES: u32 = 0xf0000001u;

fn is_quad(node: IntegralNode) -> bool {
    return (PLAIN_CIRCLE || (!STREAMED && (lens_flags() & GLOBAL_SIMPLE_DISC) != 0u)) && node.leaves == QUAD_LEAVES;
}

// Weights of the block in the disk integral around `destination`.
fn quad_disk_weights(quad: LeafQuad, block: QuadLens, scale: f32, shift: vec2<f32>, sign_value: f32) -> vec4<f32> {
    let usable = (quad.valid > vec4<f32>(0.0)) & (quad.coc > vec4<f32>(GATHER_MIN_COC));
    return select(vec4<f32>(0.0), quad_weights(block, quad.coc * scale, shift, sign_value), usable) * quad.valid;
}

// Largest CoC of the block that has a weight.
fn quad_reach(quad: LeafQuad, weights: vec4<f32>) -> f32 {
    let reached = select(vec4<f32>(0.0), quad.coc, weights > vec4<f32>(0.0));
    return max(max(reached.x, reached.y), max(reached.z, reached.w));
}

// Contribution of the block to the disk integral around `destination`.
fn quad_disk(quad: LeafQuad, node: IntegralNode, near_tree: bool, destination: vec2<u32>, phase: vec2<f32>) -> LensIntegral {
    var result = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    let sign_value = select(-1.0, 1.0, near_tree);
    let weights = quad_disk_weights(quad, quad_lens(quad, quad.coc, sign_value, destination), 1.0, phase, sign_value);
    // The colours cost four gathers; most blocks at the disc edge need them.
    if any(weights > vec4<f32>(0.0)) {
        result.premul = quad_color(node, weights * quad.inverse_valid, near_tree);
        result.valid = vec4<f32>(dot(weights, vec4<f32>(1.0)));
        result.presence = vec4<f32>(quad_reach(quad, weights));
    }
    return result;
}

// Occupied and total weight of the block in the potential disc of `radius`.
fn quad_potential(quad: LeafQuad, radius: f32, phase: vec2<f32>, destination: vec2<u32>) -> vec2<f32> {
    let weights = quad_weights(quad_lens(quad, vec4<f32>(radius), 1.0, destination), vec4<f32>(radius), phase, 1.0);
    return vec2<f32>(dot(weights, quad.valid), dot(weights, vec4<f32>(1.0)));
}

// `quad_disk_weights` with the axial radius of each channel of `channels`, one column per channel.
fn quad_channel_weights(quad: LeafQuad, sign_value: f32, destination: vec2<u32>, channels: u32) -> mat4x4<f32> {
    let block = quad_lens(quad, quad.coc, sign_value, destination);
    let scales = axial_radii(sign_value) * sign_value;
    let twin = alpha_twin(scales);
    var red = vec4<f32>(0.0);
    var green = vec4<f32>(0.0);
    var blue = vec4<f32>(0.0);
    var alpha = vec4<f32>(0.0);
    if (channels & 1u) != 0u { red = quad_disk_weights(quad, block, abs(scales.x), disc_phase(sign_value * scales.x), sign_value * scales.x); }
    if (channels & 2u) != 0u { green = quad_disk_weights(quad, block, abs(scales.y), disc_phase(sign_value * scales.y), sign_value * scales.y); }
    if (channels & 4u) != 0u { blue = quad_disk_weights(quad, block, abs(scales.z), disc_phase(sign_value * scales.z), sign_value * scales.z); }
    if (channels & 8u) != 0u {
        if twin == 0u && (channels & 1u) != 0u { alpha = red; }
        else if twin == 1u && (channels & 2u) != 0u { alpha = green; }
        else if twin == 2u && (channels & 4u) != 0u { alpha = blue; }
        else { alpha = quad_disk_weights(quad, block, abs(scales.w), disc_phase(sign_value * scales.w), sign_value * scales.w); }
    }
    return mat4x4<f32>(red, green, blue, alpha);
}

// `quad_disk` with the axial radius of each channel of `channels`.
fn quad_disk_channels(quad: LeafQuad, node: IntegralNode, near_tree: bool, sign_value: f32, destination: vec2<u32>, channels: u32) -> LensIntegral {
    var result = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    let weights = quad_channel_weights(quad, sign_value, destination, channels);
    if any(weights[0] + weights[1] + weights[2] + weights[3] > vec4<f32>(0.0)) {
        let mask = channel_mask_vec(channels);
        result.premul = mask * quad_color_channels(node, mat4x4<f32>(
            weights[0] * quad.inverse_valid, weights[1] * quad.inverse_valid, weights[2] * quad.inverse_valid, weights[3] * quad.inverse_valid,
        ), near_tree);
        let one = vec4<f32>(1.0);
        result.valid = mask * vec4<f32>(dot(weights[0], one), dot(weights[1], one), dot(weights[2], one), dot(weights[3], one));
        result.presence = mask * vec4<f32>(quad_reach(quad, weights[0]), quad_reach(quad, weights[1]), quad_reach(quad, weights[2]), quad_reach(quad, weights[3]));
    }
    return result;
}

// `quad_potential` with the axial radius of `channel` for the CoC `coc`. `block` is `quad_lens` of the block at `coc`.
fn quad_potential_channel(quad: LeafQuad, block: QuadLens, coc: f32, channel: u32, sign_value: f32) -> vec2<f32> {
    let scale = axial_scale(sign_value, channel);
    let weights = quad_weights(block, vec4<f32>(coc * abs(scale)), disc_phase(sign_value * scale), sign_value * scale);
    return vec2<f32>(dot(weights, quad.valid), dot(weights, vec4<f32>(1.0)));
}

// Largest side of a node whose pixels a disc edge weighs in four blocks.
const EDGE_MAX_SIDE: u32 = 16u;
// Smallest radius in pixels of a disc whose edge is weighed in blocks:
// `EDGE_GROUP_MIN_RADIUS_PX` of the host, which adds the deviations to the
// trees. Smaller discs gain less than that costs.
const EDGE_MIN_RADIUS: f32 = 32.0;
// Smallest radius of the disc in sides of such a node, its longer ones where the pixels are squeezed, and that of the
// smallest axial channel. With fewer the blocks show as a grid in the error.
const EDGE_MIN_RADIUS_SIDES: f32 = 8.0;
const EDGE_MIN_CHANNEL_SIDES: f32 = 6.0;
// Largest CoC range in pixels of such a node. With barndoors it is smaller:
// they are placed at the mean CoC, and along a straight cut the nodes that the
// range moves it across show as lines in the error.
const EDGE_MAX_COC_RANGE: f32 = 0.25;
const EDGE_MAX_BARNDOOR_COC_RANGE: f32 = 0.05;
// Largest deviation of its colour, relative to the strongest channel.
const EDGE_MAX_VARIATION: f32 = 0.1;
// Largest stretch of such a node by astigmatism.
const EDGE_MAX_STRETCH: f32 = 3.0;
// Share of the pixels of such a node that must be valid.
const EDGE_MIN_VALID: f32 = 0.999;

fn node_side(node: IntegralNode) -> f32 { return f32(node.bounds.z - node.bounds.x); }

// Whether `node` is a square that is small for a disc of `coc`, of a frame whose
// trees carry deviations.
fn is_edge_square(node: IntegralNode, coc: f32, sign_value: f32) -> bool {
    if STREAMED || arrayLength(&near_nodes) <= tree_length() { return false; }
    let widest = max(pixel_aspect_scale().x, pixel_aspect_scale().y);
    // The lens effects weigh their blocks in square pixels.
    if widest != 1.0 && (lens_flags() & (GLOBAL_USE_NON_UNIFORM | GLOBAL_AXIAL_ABERRATION)) != 0u { return false; }
    var smallest = coc;
    if !PLAIN_CIRCLE {
        if (lens_flags() & GLOBAL_SIMPLE_DISC) == 0u { return false; }
        let channels = abs(axial_radii(sign_value));
        smallest *= min(min(channels.x, channels.y), channels.z);
    }
    let extent = node.bounds.zw - node.bounds.xy;
    return extent.x == extent.y && extent.x <= EDGE_MAX_SIDE && countOneBits(extent.x) == 1u
        && coc >= max(EDGE_MIN_RADIUS, EDGE_MIN_RADIUS_SIDES * f32(extent.x) * widest)
        && smallest >= EDGE_MIN_CHANNEL_SIDES * f32(extent.x);
}

// Whether a disc edge may weigh node `index` in blocks: its pixels are valid and
// have nearly one CoC and colour. Black nodes stay exact, as their alpha has no
// colour to compare with. Squeezed pixels take blocks for the potential disc only: in the colours they saved no time,
// and a bright node was off by up to 6 brightness steps.
fn is_edge_disk(node: IntegralNode, index: u32, near_tree: bool) -> bool {
    if any(pixel_aspect_scale() != vec2<f32>(1.0)) { return false; }
    let range = select(EDGE_MAX_COC_RANGE, EDGE_MAX_BARNDOOR_COC_RANGE, has_barndoors());
    if node.coc_max - node.coc_min > range || !is_edge_square(node, node.coc_min, select(-1.0, 1.0, near_tree)) { return false; }
    if node.occupied_area < EDGE_MIN_VALID * node_side(node) * node_side(node) { return false; }
    let color = node.weighted_premul.xyz;
    return node_deviation(index, near_tree) < EDGE_MAX_VARIATION * max(max(color.x, color.y), color.z);
}

// `is_edge_disk` for the potential disc of `radius`, which reads occupancy only.
fn is_edge_potential(node: IntegralNode, radius: f32) -> bool {
    return is_edge_square(node, radius, 1.0)
        && (node.occupied_area <= 0.0 || node.occupied_area >= EDGE_MIN_VALID * node_side(node) * node_side(node));
}

// Mean CoC of the node.
fn edge_coc(node: IntegralNode) -> f32 {
    return clamp(sqrt(node.occupied_area / node.weighted_valid), node.coc_min, node.coc_max);
}

// CoC that a node which the walk of an image aperture weighs as a whole counts with in `presence`, the largest CoC that
// reaches a pixel. Coma takes larger nodes than other lenses: their largest CoC may lie far from the pixel, and the lens
// that the front is measured against would grow and shrink with the nodes.
fn node_presence(node: IntegralNode) -> f32 {
    if has_coma() { return edge_coc(node); }
    return node.coc_max;
}

// The four blocks of the node, at their centres, through the lens effects.
// A node that the barndoors cut through is marked as not compact, see `are_compact`: the cut and the edge of the disc
// can share a block, and then the two weights do not multiply.
fn edge_blocks(node: IntegralNode, coc: f32, sign_value: f32, destination: vec2<u32>) -> QuadLens {
    let side = 0.5 * node_side(node);
    let offset = vec2<f32>(node.bounds.xy) - vec2<f32>(destination) + 0.5 * (side - 1.0);
    let quad = LeafQuad(
        offset.x + side * vec4<f32>(0.0, 1.0, 1.0, 0.0), offset.y + side * vec4<f32>(1.0, 1.0, 0.0, 0.0),
        vec4<f32>(1.0), vec4<f32>(coc), vec4<f32>(1.0),
    );
    var result = quad_lens_parts(quad, quad.coc, sign_value, destination, false);
    if has_barndoors() {
        let open = barndoor_node(node, destination, coc, sign_value);
        if open == 0u { result.opacity = vec4<f32>(0.0); }
        if open == 2u { result.opacity = vec4<f32>(-1.0); }
    }
    // With axial aberration each channel has a profile of its own: `edge_channel_weights`.
    if has_spherical() && (lens_flags() & GLOBAL_AXIAL_ABERRATION) == 0u { result = spherical_blocks(result, coc, sign_value, node_side(node)); }
    return result;
}

// `blocks` weighed by the spherical profile at their centres, or marked as not compact (see `are_compact`) where the
// profile changes over a block by more than `SPHERICAL_EDGE_SLOPE` of itself, as it does towards the rim.
fn spherical_blocks(blocks: QuadLens, coc: f32, sign_value: f32, side: f32) -> QuadLens {
    var result = blocks;
    let k = spherical_k(coc * select(-1.0, 1.0, sign_value > 0.0));
    if k == 0.0 || any(blocks.opacity < vec4<f32>(0.0)) { return result; }
    let shift = disc_phase(sign_value) * coc;
    var profile = vec4<f32>(1.0);
    var smooth_blocks = true;
    for (var block = 0u; block < 4u; block++) {
        let derivatives = spherical_derivatives(length(vec2<f32>(blocks.x[block], blocks.y[block]) + shift) / coc, k);
        smooth_blocks = smooth_blocks && 0.5 * side / coc * abs(derivatives.y) <= SPHERICAL_EDGE_SLOPE * derivatives.x;
        profile[block] = derivatives.x;
    }
    if smooth_blocks { result.opacity *= profile; } else { result.opacity = vec4<f32>(-1.0); }
    return result;
}

// Whether the lens effects keep the blocks of a node of `side` pixels together,
// and the barndoors do not cut through them.
fn are_compact(blocks: QuadLens, side: f32) -> bool {
    if PLAIN_CIRCLE || (lens_flags() & GLOBAL_USE_NON_UNIFORM) == 0u { return true; }
    if any(blocks.opacity < vec4<f32>(0.0)) { return false; }
    let a = vec2<f32>(blocks.x.x - blocks.x.z, blocks.y.x - blocks.y.z);
    let b = vec2<f32>(blocks.x.y - blocks.x.w, blocks.y.y - blocks.y.w);
    return max(dot(a, a), dot(b, b)) <= 0.5 * side * side * EDGE_MAX_STRETCH * EDGE_MAX_STRETCH;
}

// Mean weight of the blocks of a node of `side` pixels in a disc, before the
// division by its area. The edge ramps over a block instead of a pixel.
fn edge_weight(blocks: QuadLens, radius: f32, shift: vec2<f32>, side: f32) -> f32 {
    let scale = pixel_aspect_scale();
    let x = blocks.x * scale.x + shift.x * radius;
    let y = blocks.y * scale.y + shift.y * radius;
    let reach = sqrt(x * x + y * y);
    var ramp = vec4<f32>(0.5 * side);
    if any(scale != vec2<f32>(1.0)) {
        // A block of squeezed pixels is a rectangle of the lens: the ramp that varies as much as the distances of its
        // pixels do, each with a ramp of its own.
        let along = scale.x * scale.x * x * x + scale.y * scale.y * y * y;
        ramp = sqrt((0.25 * side * side - 1.0) * along / max(reach * reach, vec4<f32>(1.0e-6)) + 1.0);
    }
    let kernel = clamp((radius - reach) / ramp + 0.5, vec4<f32>(0.0), vec4<f32>(1.0));
    return 0.25 * dot(kernel, blocks.opacity);
}

// Contribution of the node, whose blocks are `blocks` at `coc`, to the disk
// integral.
fn edge_disk(node: IntegralNode, blocks: QuadLens, coc: f32, sign_value: f32) -> LensIntegral {
    let weight = edge_weight(blocks, coc, disc_phase(sign_value), node_side(node));
    return LensIntegral(node.weighted_premul * weight, vec4<f32>(node.weighted_valid * weight), vec4<f32>(select(0.0, node.coc_max, weight > 0.0)));
}

// Occupied and total weight of the node in the potential disc of `radius`.
fn edge_potential(node: IntegralNode, blocks: QuadLens, radius: f32) -> vec2<f32> {
    let side = node_side(node);
    let weight = edge_weight(blocks, radius, disc_phase(1.0), side) / (radius * radius);
    return vec2<f32>(node.occupied_area, side * side) * weight;
}

// Weights of a node per channel, and the channels that they hold for. The others go down to smaller nodes.
struct ChannelWeights {
    weights: vec4<f32>,
    settled: u32,
};

// `edge_weight` with the axial radius of each channel of `channels` for `coc`,
// relative to the area of the disc of `coc`. With spherical aberration, a
// channel whose profile is too steep for the blocks isn't settled.
fn edge_channel_weights(node: IntegralNode, blocks: QuadLens, coc: f32, sign_value: f32, channels: u32) -> ChannelWeights {
    let side = node_side(node);
    let scales = axial_radii(sign_value) * sign_value;
    let radii = max(abs(scales) * coc, vec4<f32>(0.5));
    var settled = channels;
    var weights = vec4<f32>(0.0);
    // Without axial aberration all channels share one profile, which `edge_blocks` has already applied.
    if has_spherical() && (lens_flags() & GLOBAL_AXIAL_ABERRATION) != 0u {
        let twin = alpha_twin(scales);
        for (var channel = 0u; channel < 4u; channel++) {
            let bit = 1u << channel;
            if (channels & bit) == 0u { continue; }
            if channel == 3u && twin != 3u && (channels & (1u << twin)) != 0u {
                settled &= ~select(bit, 0u, (settled & (1u << twin)) != 0u);
                weights.w = component(weights, twin);
                continue;
            }
            let radius = component(radii, channel);
            let shape = spherical_blocks(blocks, radius, sign_value * component(scales, channel), side);
            if shape.opacity.x < 0.0 { settled &= ~bit; }
            else { weights = with_component(weights, channel, edge_weight(shape, radius, disc_phase(sign_value * component(scales, channel)), side)); }
        }
    } else {
        weights = channel_mask_vec(channels) * vec4<f32>(
            edge_weight(blocks, radii.x, disc_phase(sign_value * scales.x), side),
            edge_weight(blocks, radii.y, disc_phase(sign_value * scales.y), side),
            edge_weight(blocks, radii.z, disc_phase(sign_value * scales.z), side),
            edge_weight(blocks, radii.w, disc_phase(sign_value * scales.w), side),
        );
    }
    return ChannelWeights(weights * (coc * coc) / (radii * radii), settled);
}

fn circle_tree(destination: vec2<u32>, sign_value: f32, near_tree: bool, potential_radius: f32) -> LensIntegral {
    var result = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    let potential = potential_radius > 0.5;
    if settings.frame.x == 1u && settings.frame.y == 1u {
        let pixel = load_integral_pixel(vec2<u32>(0u), near_tree);
        if potential {
            let weight = aperture_weight(destination, vec2<f32>(0.0), sign_value * potential_radius, 1.0).x;
            result.premul = vec4<f32>(pixel.valid * weight);
            result.valid = vec4<f32>(weight);
        } else if pixel.valid > 0.0 && pixel.coc > 0.5 {
            let weight = aperture_weight(destination, vec2<f32>(0.0), sign_value * pixel.coc, 1.0).x;
            result.premul = pixel.premul * (pixel.valid * weight);
            result.valid = vec4<f32>(pixel.valid * weight);
            if weight > 0.0 { result.presence = vec4<f32>(pixel.coc); }
        }
        return result;
    }
    circle_range(destination, 0u, tree_length(), sign_value, near_tree, potential_radius, &result);
    return result;
}

// `circle_tree` for the nodes from `first` up to `end`.
fn circle_range(destination: vec2<u32>, first: u32, end: u32, sign_value: f32, near_tree: bool, potential_radius: f32, sums: ptr<function, LensIntegral>) {
    let potential = potential_radius > 0.5;
    var result = *sums;
    var reference = first;
    while reference < end {
        let node = load_node(reference, near_tree);
        if !potential && node.weighted_valid <= 0.0 {
            reference = node.subtree_end;
            continue;
        }
        let minimum = select(node.coc_min, potential_radius, potential);
        let maximum = select(node.coc_max, potential_radius, potential);
        let classification = aperture_node_class_for(node.bounds, destination, minimum, maximum, sign_value, 1.0, CHANNEL_MASK, select(disc_spread(node, reference, near_tree), potential_spread(node, potential_radius), potential));
        if classification.empty_mask == CHANNEL_MASK {
            reference = node.subtree_end;
        } else if classification.accept_mask == CHANNEL_MASK {
            let coefficient = classification.coefficient.x;
            if potential {
                let weight = coefficient / max(potential_radius * potential_radius, 0.25);
                let area = f32((node.bounds.z - node.bounds.x) * (node.bounds.w - node.bounds.y));
                result.premul += vec4<f32>(node.occupied_area * weight);
                result.valid += vec4<f32>(area * weight);
            } else {
                result.premul += node.weighted_premul * coefficient;
                result.valid += vec4<f32>(node.weighted_valid * coefficient);
                result.presence = max(result.presence, vec4<f32>(node.coc_max));
            }
            reference = node.subtree_end;
        } else {
            var is_edge: bool;
            if potential { is_edge = is_edge_potential(node, potential_radius); }
            else { is_edge = is_edge_disk(node, reference, near_tree); }
            if is_edge {
                let coc = select(edge_coc(node), potential_radius, potential);
                let blocks = edge_blocks(node, coc, sign_value, destination);
                if are_compact(blocks, node_side(node)) {
                    if potential {
                        let weights = edge_potential(node, blocks, coc);
                        result.premul += vec4<f32>(weights.x);
                        result.valid += vec4<f32>(weights.y);
                    } else {
                        let group = edge_disk(node, blocks, coc, sign_value);
                        result.premul += group.premul;
                        result.valid += group.valid;
                        result.presence = max(result.presence, group.presence);
                    }
                    reference = node.subtree_end;
                    continue;
                }
            }
            // Nodes are preorder-contiguous. Evaluate pixel children here;
            // advancing visits the internal children exactly once.
            if is_quad(node) {
                let quad = load_quad(node, destination, near_tree);
                let phase = disc_phase(sign_value);
                if potential {
                    let weights = quad_potential(quad, potential_radius, phase, destination);
                    result.premul += vec4<f32>(weights.x);
                    result.valid += vec4<f32>(weights.y);
                } else {
                    let block = quad_disk(quad, node, near_tree, destination, phase);
                    result.premul += block.premul;
                    result.valid += block.valid;
                    result.presence = max(result.presence, block.presence);
                }
                reference += 1u;
                continue;
            }
            for (var child = 0u; child < 4u; child++) {
                if has_leaf(node, child) {
                    let position = leaf_position(node, child);
                    let distance = vec2<f32>(position) - vec2<f32>(destination);
                    if potential {
                        let weight = aperture_weight(destination, distance, sign_value * potential_radius, 1.0).x;
                        let metadata = textureLoad(near_metadata, vec2<i32>(position), 0);
                        let valid = clamp(metadata.y, 0.0, 1.0);
                        let coc = metadata.x / max(valid, 1.0e-6);
                        let occupied = valid * smoothstep(1.0, 2.0, max(coc, 0.0));
                        result.premul += vec4<f32>(occupied * weight);
                        result.valid += vec4<f32>(weight);
                    } else {
                        let pixel = load_leaf_meta(position, near_tree);
                        if pixel.valid > 0.0 && pixel.coc > 0.5 {
                            let weight = aperture_weight(destination, distance, sign_value * pixel.coc, 1.0).x;
                            if weight > 0.0 {
                                result.premul += load_leaf_color(position, near_tree) * pixel.premul * (pixel.valid * weight);
                                result.valid += vec4<f32>(pixel.valid * weight);
                                result.presence = max(result.presence, vec4<f32>(pixel.coc));
                            }
                        }
                    }
                }
            }
            reference += 1u;
        }
    }
    *sums = result;
}

struct FusedCircleIntegral {
    front: LensIntegral,
    potential: vec2<f32>,
};

// The ordinary near-front and potential gathers walk the same preorder tree.
// Walk it once while keeping independent subtree skip points for each term.
// The potential term uses the cap radius; the caller consumes it only when
// the exact front presence is that cap, matching the unfused path.
fn integrate_fused_capped_circle(destination: vec2<u32>) -> FusedCircleIntegral {
    var front = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    var potential = vec2<f32>(0.0);
    let cap = settings.radius.x;
    if settings.frame.x == 1u && settings.frame.y == 1u {
        let pixel = load_integral_pixel(vec2<u32>(0u), true);
        let weight = aperture_weight(destination, vec2<f32>(0.0), cap, 1.0).x;
        potential = vec2<f32>(pixel.valid * weight, weight);
        if pixel.valid > 0.0 && pixel.coc > 0.5 {
            let front_weight = aperture_weight(destination, vec2<f32>(0.0), pixel.coc, 1.0).x;
            front.premul = pixel.premul * (pixel.valid * front_weight);
            front.valid = vec4<f32>(pixel.valid * front_weight);
            if front_weight > 0.0 { front.presence = vec4<f32>(pixel.coc); }
        }
        return FusedCircleIntegral(front, potential);
    }

    let count = tree_length();
    var reference = 0u;
    var front_skip_end = 0u;
    var potential_skip_end = 0u;
    while reference < count {
        let node = load_node(reference, true);
        let subtree_end = node.subtree_end;
        var front_active = reference >= front_skip_end;
        var potential_active = reference >= potential_skip_end;
        var front_class = NodeClass(0u, 0u, vec4<f32>(0.0));
        var front_class_valid = false;

        if front_active && node.weighted_valid <= 0.0 {
            front_skip_end = subtree_end;
            front_active = false;
        }
        if front_active {
            front_class = aperture_node_class(
                node.bounds, destination, node.coc_min, node.coc_max, 1.0, 1.0,
            );
            front_class_valid = true;
            if front_class.empty_mask == CHANNEL_MASK {
                front_skip_end = subtree_end;
                front_active = false;
            } else if front_class.accept_mask == CHANNEL_MASK {
                let coefficient = front_class.coefficient.x;
                front.premul += node.weighted_premul * coefficient;
                front.valid += vec4<f32>(node.weighted_valid * coefficient);
                front.presence = max(front.presence, vec4<f32>(node.coc_max));
                front_skip_end = subtree_end;
                front_active = false;
            }
        }

        if potential_active {
            var potential_class = NodeClass(0u, 0u, vec4<f32>(0.0));
            if front_class_valid && node.coc_min == cap && node.coc_max == cap {
                potential_class = front_class;
            } else {
                potential_class = aperture_node_class(
                    node.bounds, destination, cap, cap, 1.0, 1.0,
                );
            }
            if potential_class.empty_mask == CHANNEL_MASK {
                potential_skip_end = subtree_end;
                potential_active = false;
            } else if potential_class.accept_mask == CHANNEL_MASK {
                let weight = potential_class.coefficient.x / max(cap * cap, 0.25);
                let area = f32((node.bounds.z - node.bounds.x) * (node.bounds.w - node.bounds.y));
                potential.x += node.occupied_area * weight;
                potential.y += area * weight;
                potential_skip_end = subtree_end;
                potential_active = false;
            }
        }

        if !front_active && !potential_active {
            reference = min(front_skip_end, potential_skip_end);
            continue;
        }

        if front_active && is_edge_disk(node, reference, true) {
            let coc = edge_coc(node);
            let group = edge_disk(node, edge_blocks(node, coc, 1.0, destination), coc, 1.0);
            front.premul += group.premul;
            front.valid += group.valid;
            front.presence = max(front.presence, group.presence);
            front_skip_end = subtree_end;
            front_active = false;
        }
        if potential_active && is_edge_potential(node, cap) {
            potential += edge_potential(node, edge_blocks(node, cap, 1.0, destination), cap);
            potential_skip_end = subtree_end;
            potential_active = false;
        }
        if !front_active && !potential_active {
            reference = min(front_skip_end, potential_skip_end);
            continue;
        }
        if is_quad(node) {
            let quad = load_quad(node, destination, true);
            let phase = disc_phase(1.0);
            if front_active {
                let block = quad_disk(quad, node, true, destination, phase);
                front.premul += block.premul;
                front.valid += block.valid;
                front.presence = max(front.presence, block.presence);
            }
            if potential_active { potential += quad_potential(quad, cap, phase, destination); }
            reference += 1u;
            continue;
        }
        for (var child = 0u; child < 4u; child++) {
            if has_leaf(node, child) {
                let position = leaf_position(node, child);
                let distance = vec2<f32>(position) - vec2<f32>(destination);
                let pixel = load_leaf_meta(position, true);
                var front_weight = 0.0;
                var have_front_weight = false;
                if front_active && pixel.valid > 0.0 && pixel.coc > 0.5 {
                    front_weight = aperture_weight(destination, distance, pixel.coc, 1.0).x;
                    have_front_weight = true;
                    if front_weight > 0.0 {
                        front.premul += load_leaf_color(position, true) * pixel.premul * (pixel.valid * front_weight);
                        front.valid += vec4<f32>(pixel.valid * front_weight);
                        front.presence = max(front.presence, vec4<f32>(pixel.coc));
                    }
                }
                if potential_active {
                    var weight = 0.0;
                    if have_front_weight && pixel.coc == cap {
                        weight = front_weight;
                    } else {
                        weight = aperture_weight(destination, distance, cap, 1.0).x;
                    }
                    potential.x += pixel.occupied * weight;
                    potential.y += weight;
                }
            }
        }
        reference += 1u;
    }
    return FusedCircleIntegral(front, potential);
}

// Whether cat's eye is the only effect that changes with the position in the disc.
fn has_only_catseye() -> bool {
    return (lens_flags() & GLOBAL_USE_NON_UNIFORM) != 0u && (non_uniform_flags() & SPECIALIZED_NON_UNIFORM_BITS & ~NON_UNIFORM_ASTIGMATISM_TURNED) == 0x01u;
}

fn has_catseye() -> bool { return !PLAIN_CIRCLE && (lens_flags() & GLOBAL_USE_NON_UNIFORM) != 0u && (non_uniform_flags() & 0x01u) != 0u; }
fn has_astigmatism() -> bool { return !PLAIN_CIRCLE && (lens_flags() & GLOBAL_USE_NON_UNIFORM) != 0u && (non_uniform_flags() & 0x10u) != 0u; }

// Whether the aperture has the means that `image_tree` weighs groups of pixels with. Squeezed pixels work up to
// `GROUP_MAX_SQUEEZE` and flat apertures up to `GROUP_MAX_STRETCH`.
fn has_image_groups() -> bool {
    let squeeze = pixel_aspect_scale();
    let widest = max(squeeze.x, squeeze.y);
    let stretch = aperture_stretch();
    return textureNumLayers(aperture) > select(2u * GROUP_LEVELS, 2u * COMA_STEPS, has_coma()) && max(stretch.x, stretch.y) <= GROUP_MAX_STRETCH
        && widest <= GROUP_MAX_SQUEEZE;
}

// Whether `image_tree` weighs the effects of the lens. Barndoors, spherical aberration and astigmatism go through the
// general walk where there are no groups: that one still takes the open middle of the aperture in blocks.
// So do barndoors of a negative amount, which the settings never give: the tests check the groups against that walk.
fn walks_effects() -> bool {
    return (lens_flags() & GLOBAL_USE_NON_UNIFORM) == 0u || has_only_catseye()
        || (has_image_groups() && !(has_barndoors() && lens.barndoors_amount < 0.0));
}

// Image apertures with effects that `image_tree` weighs.
fn is_image_aperture() -> bool {
    return !PLAIN_CIRCLE && (lens_flags() & (GLOBAL_SIMPLE_DISC | GLOBAL_AXIAL_ABERRATION)) == 0u && walks_effects();
}

// The same with axial aberration.
fn is_axial_image_aperture() -> bool {
    return !PLAIN_CIRCLE && (lens_flags() & (GLOBAL_SIMPLE_DISC | GLOBAL_AXIAL_ABERRATION)) == GLOBAL_AXIAL_ABERRATION && walks_effects();
}

// Scale of each channel's radius to the CoC on the side of `sign_value`.
fn image_scales(sign_value: f32) -> vec4<f32> {
    return axial_radii(sign_value) * sign_value;
}

// Whether `image_channels` integrates the side of `sign_value`. An axial scale
// below zero turns the aperture over, which the grouped weights do not.
fn walks_image(sign_value: f32) -> bool {
    return is_image_aperture() || (is_axial_image_aperture() && all(image_scales(sign_value) > vec4<f32>(0.0)));
}

// `image_tree` for the channels of `mask`, one walk per distinct axial scale:
// each channel is the image aperture at its own scale of the CoC.
fn image_channels(destination: vec2<u32>, sign_value: f32, near_tree: bool, potential_radius: f32, mask: u32) -> LensIntegral {
    if !is_axial_image_aperture() { return image_tree(destination, sign_value, near_tree, potential_radius, 1.0, mask); }
    var result = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    let scales = image_scales(sign_value);
    var pending = mask;
    while pending != 0u {
        let scale = component(scales, firstTrailingBit(pending));
        let same = channel_bits(scales == vec4<f32>(scale)) & pending;
        let walk = image_tree(destination, sign_value, near_tree, potential_radius, scale, same);
        result.premul += walk.premul;
        result.valid += walk.valid;
        result.presence = max(result.presence, walk.presence);
        pending &= ~same;
    }
    return result;
}

// Pixels of a tile take the same path through the tree, decided for the whole
// tile: pixels that each take their own path cost a third to a half more on
// Metal, without any difference in the output.
const IMAGE_TILE: u32 = 8u;
// Layers of `aperture` that hold the mean weight of a 2^n pixel square node,
// and after them the deviation of the weights in it.
const GROUP_LEVELS: u32 = 5u;
// Largest share of a result that aggregating one node may be off by.
const GROUP_TOLERANCE: f32 = 1.0e-5;
// Largest deviation of the weights in an aggregated node above 2x2 pixels,
// relative to the mean aperture weight: the mean weight of a 2x2 node is exact,
// that of larger nodes is interpolated and off most at hard aperture edges.
const GROUP_MAX_DEVIATION: f32 = 0.06;
// Largest shift in pixels of the aperture over a node that the CoC range of
// the node may cause: its pixels share one mean radius.
const GROUP_MAX_SKEW: f32 = 0.5;
// Darkest reference the relative tolerance applies to.
const GROUP_REFERENCE_FLOOR: f32 = 0.01;
// Largest squeeze of the pixels with which nodes are aggregated.
const GROUP_MAX_SQUEEZE: f32 = 4.0;
// Flattest aperture that nodes are aggregated with. Matches `MAX_GROUPED_STRETCH` in runners/wgpu/gather/aperture.rs.
const GROUP_MAX_STRETCH: f32 = 4.0;
// `EDGE_MAX_COC_RANGE` for image apertures. On a slope the range moves pixels across the rim: 0.25 was off by up to 0.9%
// of a pixel on steep near surfaces. Where a far surface hides part of another, less light is left for that to hide in:
// 0.1 was off by up to 1.1% of a pixel with cat's eye. A squeezed disc holds fewer pixels: 0.25 was off by up to 0.9% there.
const EDGE_MAX_IMAGE_COC_RANGE: f32 = 0.05;
// The same for the walk that sorts near surfaces by their blur: it splits the light between them, which a shift at the
// rim of either changes by several times as much. 0.05 was off by up to 0.54% of a pixel.
const EDGE_MAX_BIN_COC_RANGE: f32 = 0.02;

// `ImageWalk.ratio` of a walk that weighs a node whatever its CoCs.
const ANY_NODE_RATIO: f32 = 1.0e30;

// What one tile needs to decide whether nodes may be aggregated.
struct ImageGroups {
    enabled: bool,
    mean_weight: f32,
    last_lod: f32,
    reference: f32,
};

// Strongest channel of the mean colour around `position` at the scale of its
// blur.
fn image_reference(position: vec2<u32>, near_tree: bool) -> f32 {
    let count = tree_length();
    var index = 0u;
    while index < count {
        let node = load_node(index, near_tree);
        if any(position < node.bounds.xy) || any(position >= node.bounds.zw) {
            index = node.subtree_end;
            continue;
        }
        index += 1u;
        if f32(node.bounds.z - node.bounds.x) <= max(node.coc_max, 2.0) || node.subtree_end == index {
            let color = node.weighted_premul.xyz / max(node.weighted_valid, 1.0e-12);
            return max(max(max(color.x, color.y), color.z), GROUP_REFERENCE_FLOOR);
        }
    }
    return GROUP_REFERENCE_FLOOR;
}

fn image_groups(tile: vec2<u32>, near_tree: bool, potential: bool, tile_side: u32) -> ImageGroups {
    var groups = ImageGroups(false, 0.0, 0.0, 1.0);
    if !has_image_groups() { return groups; }
    let last_level = textureNumLevels(aperture) - 1u;
    // The mips end where one side is a single texel, which leaves a flat aperture a few along the other.
    let last_size = textureDimensions(aperture, i32(last_level));
    var mean = vec4<f32>(0.0);
    for (var y = 0u; y < last_size.y; y++) {
        for (var x = 0u; x < last_size.x; x++) { mean += textureLoad(aperture, vec2<i32>(vec2<u32>(x, y)), 0, i32(last_level)); }
    }
    mean /= f32(last_size.x * last_size.y);
    groups.mean_weight = max(max(mean.x, mean.y), max(mean.z, mean.w)) * 4.0 / PI;
    groups.last_lod = f32(last_level);
    groups.enabled = groups.mean_weight > 0.0;
    if !potential { groups.reference = image_reference(min(tile + vec2<u32>(tile_side / 2u), settings.frame.xy - vec2<u32>(1u)), near_tree); }
    return groups;
}

// Mean aperture weight of a square of `side` pixels around `uv`; `texels` is the
// size of a pixel in aperture texels.
fn image_square_weight(uv: vec2<f32>, side: u32, texels: f32) -> vec4<f32> {
    let lod = log2(texels);
    if side == 1u { return aperture_texel(uv, 0, max(lod, 0.0)); }
    let level = firstTrailingBit(side);
    if texels >= 1.0 && !is_sharp_aperture() {
        // Between two mips the averaged area grows with the square of the
        // scale, the mip blend linearly.
        return aperture_texel(uv, level, floor(lod) + (exp2(2.0 * fract(lod)) - 1.0) / 3.0);
    }
    // The aperture is magnified, or read sharp: blend the two squares around this one so that
    // the spread of the averaged positions is kept.
    let spread = (f32(side * side) - 1.0) * texels * texels + 1.0;
    let lower = u32(floor(0.5 * log2(spread)));
    let base = exp2(2.0 * f32(lower));
    return mix(
        aperture_texel(uv, lower, 0.0),
        aperture_texel(uv, min(lower + 1u, GROUP_LEVELS), 0.0),
        (spread - base) / (3.0 * base),
    );
}

// Mean aperture weight of a square node of `side` pixels of one radius whose
// centre lies at `uv`, from its four quarters: exact for 2x2 pixels. Squeezed
// pixels lie further apart along one axis of the aperture, `squeeze`: there a
// larger node is a row of squares, with the spread that its pixels have. `stretch` is `aperture_stretch`.
fn image_mean_weight(uv: vec2<f32>, side: u32, radius: f32, texels: f32, squeeze: vec2<f32>, stretch: vec2<f32>) -> vec4<f32> {
    let widest = max(squeeze.x, squeeze.y);
    if widest != 1.0 && side > 2u {
        let squares = u32(ceil(widest));
        let gap = sqrt((widest * widest - 1.0) * (f32(side * side) - 1.0) / (f32(squares * squares) - 1.0)) / (2.0 * radius);
        let along = select(vec2<f32>(0.0, gap), vec2<f32>(gap, 0.0), squeeze.x > 1.0) * stretch;
        var sum = vec4<f32>(0.0);
        for (var n = 0u; n < squares; n++) { sum += image_square_weight(uv + along * (f32(n) - 0.5 * f32(squares - 1u)), side, texels); }
        return sum / f32(squares);
    }
    let offset = 0.125 * f32(side) / radius * squeeze * stretch;
    return 0.25 * (image_square_weight(uv + vec2<f32>(-offset.x, -offset.y), side / 2u, texels)
        + image_square_weight(uv + vec2<f32>(offset.x, -offset.y), side / 2u, texels)
        + image_square_weight(uv + vec2<f32>(-offset.x, offset.y), side / 2u, texels)
        + image_square_weight(uv + vec2<f32>(offset.x, offset.y), side / 2u, texels));
}

// Deviation of the aperture weights in a node of `side` pixels seen from any
// pixel of a tile, or a negative value when the aperture has no bound for it.
// `uv` is the node centre seen from the tile centre and `skew` how far the CoC
// range of the node moves it. `widest` is the squeeze of the pixels: the square
// that is looked up covers the longer side of what they lie over. `sharp` is `is_sharp_aperture`.
fn image_weight_deviation(uv: vec2<f32>, side: f32, skew: f32, texels: f32, last_lod: f32, widest: f32, sharp: bool, tile_side: u32) -> f32 {
    // The coarser mip, where a group covers at least as many pixels. Pixels that read the aperture sharp vary by more than
    // a mip shows.
    let lod = select(ceil(max(log2(texels), 0.0)), 0.0, sharp);
    if lod > last_lod { return -1.0; }
    let covered = ((side + f32(tile_side - 1u)) * widest + skew) * select(min(texels, 1.0), texels, sharp);
    let level = max(u32(ceil(log2(covered) - 0.01)), 1u);
    if level > GROUP_LEVELS { return -1.0; }
    return textureSampleLevel(aperture, linear_sampler, uv, GROUP_LEVELS + level, lod).x;
}

// Share of the deviation of a shape in a node that its mean weight may be off by.
const COMA_MEAN_ERROR: f32 = 0.05;
// How much more than other apertures a shape may vary in a node that is weighed as a whole, and how much more of the
// result one node may be off by: the shapes are soft, so what is off lies in soft light. Bright lights in a node count
// by how far they stand out, and still go down to their pixels.
const COMA_MAX_DEVIATION: f32 = 0.25;
const COMA_TOLERANCE: f32 = 3.0;
// `EDGE_MIN_RADIUS_SIDES` of a shape.
const COMA_EDGE_SIDES: f32 = 16.0;

// `image_weight_deviation` of a shape: the larger one of its two layers.
fn coma_deviation(shape: ComaShape, uv: vec2<f32>, side: f32, skew: f32, texels: f32, last_lod: f32, tile_side: u32) -> f32 {
    let lod = ceil(max(log2(texels), 0.0));
    if lod > last_lod { return -1.0; }
    let covered = (side + f32(tile_side - 1u) + skew) * min(texels, 1.0);
    let level = max(u32(ceil(log2(covered) - 0.01)), 1u);
    if level > GROUP_LEVELS { return -1.0; }
    let layer = (shape.layer * COMA_LAYERS + GROUP_LEVELS + level) % u32(textureNumLayers(aperture));
    let here = textureSampleLevel(aperture, linear_sampler, uv, layer, lod).x;
    let next = textureSampleLevel(aperture, linear_sampler, uv, layer + COMA_LAYERS, lod).x;
    return max(here, next) / (shape.box.y * shape.box.z);
}

// How much brighter than an even disc the rim of a disc of `radius` is, at least one: an error in the radius moves that
// much more light.
fn spherical_rim(radius: f32, near_tree: bool) -> f32 {
    if !has_spherical() { return 1.0; }
    let k = spherical_k(radius * select(-1.0, 1.0, near_tree));
    return max((1.0 + 2.0 * k) / (1.0 + 6.0 * k), 1.0);
}

// Whether `image_tree` may weigh node `index`, which lies across the edge of
// the disc or of the aperture inside it, with its mean aperture weight, as the
// plain disc weighs such nodes in blocks: a small square whose pixels are valid
// and have nearly one CoC and colour, or for a potential disc of
// `potential_radius` are all occupied or none.
fn is_image_edge(node: IntegralNode, index: u32, near_tree: bool, potential_radius: f32, scale: f32, coc_range: f32) -> bool {
    let extent = node.bounds.zw - node.bounds.xy;
    let side = f32(extent.x);
    let area = side * side;
    let squeeze = aperture_squeeze();
    let widest = max(squeeze.x, squeeze.y);
    // A shape of coma weighs such a node with the means of its table instead of samples, so it has to be smaller.
    let sides = select(EDGE_MIN_RADIUS_SIDES, COMA_EDGE_SIDES, has_coma());
    if extent.x != extent.y || extent.x > EDGE_MAX_SIDE || countOneBits(extent.x) != 1u { return false; }
    if potential_radius > 0.5 {
        return potential_radius * scale >= sides * side * widest
            && (node.occupied_area <= 0.0 || node.occupied_area >= EDGE_MIN_VALID * area);
    }
    if (node.coc_max - node.coc_min) * scale * spherical_rim(node.coc_min * scale, near_tree) > coc_range || node.coc_min * scale < sides * side * widest { return false; }
    if node.occupied_area < EDGE_MIN_VALID * area { return false; }
    let color = node.weighted_premul.xyz;
    return node_deviation(index, near_tree) < EDGE_MAX_VARIATION * max(max(color.x, color.y), color.z);
}

// Mean aperture weight of the pixels of a square node of `side` pixels whose
// centre lies at `middle` from the destination, through a disc of `radius`:
// the samples the exact walk takes, in one loop that every pixel of a tile
// runs alike.
fn image_edge_weight(middle: vec2<f32>, side: u32, radius: f32, texels: f32) -> vec4<f32> {
    var sum = vec4<f32>(0.0);
    let lod = max(log2(texels), 0.0);
    let step = aperture_squeeze() * (1.0 / (2.0 * radius));
    let first = vec2<f32>(0.5) - (middle - 0.5 * f32(side - 1u)) * step;
    for (var y = 0u; y < side; y++) {
        for (var x = 0u; x < side; x++) {
            let uv = first - vec2<f32>(f32(x), f32(y)) * step;
            let normalized = 2.0 * uv - vec2<f32>(1.0);
            // The exact walk ends its samples at the disc; the aperture texture does not.
            let coverage = rim_coverage(length(normalized) * radius, radius);
            if coverage > 0.0 { sum += rim_texel(aperture_texel(uv, 0u, lod), coverage); }
        }
    }
    return sum / f32(side * side);
}

// `image_edge_weight` in 2D mode, with the share `across` cat's eye leaves: the samples are those of single pixels to the
// last bit. A 2D blur is often a whole number of pixels, so pixels lie right on the rim, where rounding decides whether
// they count. `radius` is signed.
fn sharp_edge_weight(destination: vec2<u32>, corner: vec2<f32>, side: u32, radius: f32, coc: f32, across: bool) -> vec4<f32> {
    var sum = vec4<f32>(0.0);
    for (var y = 0u; y < side; y++) {
        for (var x = 0u; x < side; x++) {
            let distance = corner + vec2<f32>(f32(x), f32(y));
            var weight = aperture_sample(radius, distance, 1.0);
            if across { weight *= non_uniform_parts(destination, distance, coc, false).opacity; }
            sum += weight;
        }
    }
    return sum / f32(side * side);
}

// `catseye_class` of the pixels in `bounds` seen from any pixel between `low` and `high`, with a CoC from `coc_min` to
// `coc_max`.
fn catseye_tile_class(bounds: vec4<u32>, low: vec2<f32>, high: vec2<f32>, coc_min: f32, coc_max: f32, sign_value: f32) -> u32 {
    if coc_min <= 0.0 { return 2u; }
    let raw = widen_box(vec4<f32>(vec2<f32>(bounds.xy) - high, vec2<f32>(bounds.zw - vec2<u32>(1u)) - low));
    let corrected = scale_box(raw, pixel_aspect_scale());
    let origin = vec2<f32>(lens.full_region.xy) - lens.center;
    let screen = scale_box(add_box(raw, vec4<f32>(origin + low, origin + high)), vec2<f32>(screen_inverse_y()) / screen_normalizer());
    let kernel = scale_box(multiply_box(corrected, vec4<f32>(vec2<f32>(1.0 / catseye_reach(coc_max)), vec2<f32>(1.0 / catseye_reach(coc_min)))), vec2<f32>(2.0 * sign_value));
    return catseye_class(screen, kernel, vec2<f32>(clamp(coc_min * 0.2, 0.0, 1.0), clamp(coc_max * 0.2, 0.0, 1.0)), sign_value);
}

// What cat's eye and the barndoors leave of the pixels in `bounds`, as `catseye_tile_class` has it: nothing (0), all (1), or
// a part that the edge of cat's eye (2) or a door (3) cuts off.
fn lens_tile_class(bounds: vec4<u32>, low: vec2<f32>, high: vec2<f32>, coc_min: f32, coc_max: f32, sign_value: f32) -> u32 {
    var opacity = 1u;
    if has_catseye() { opacity = catseye_tile_class(bounds, low, high, coc_min, coc_max, sign_value); }
    if !has_barndoors() || opacity == 0u { return opacity; }
    if coc_min <= 0.0 { return 3u; }
    let raw = widen_box(vec4<f32>(vec2<f32>(bounds.xy) - high, vec2<f32>(bounds.zw - vec2<u32>(1u)) - low));
    // The places of the pixels in the frame do not depend on where they are seen from.
    let origin = vec2<f32>(lens.full_region.xy) - lens.center;
    let places = widen_box(vec4<f32>(vec2<f32>(bounds.xy) + origin, vec2<f32>(bounds.zw - vec2<u32>(1u)) + origin));
    let screen = scale_box(places, vec2<f32>(screen_inverse_y()) / screen_normalizer());
    let doors = barndoor_class(raw, screen, vec2<f32>(coc_min, coc_max), vec2<f32>(clamp(coc_min * 0.2, 0.0, 1.0), clamp(coc_max * 0.2, 0.0, 1.0)), sign_value);
    if doors == 0u { return 0u; }
    return select(opacity, 3u, doors == 2u);
}

// Softness of cat's eye from which `image_tree` weighs a node across its edge with one CoC. A harder edge puts pixels on
// the wrong side of it, which came to 0.7% of a pixel, so those nodes are taken down to their pixels.
const CATSEYE_EDGE_SOFTNESS: f32 = 0.1;

// `image_edge_weight` of a node across the edge of cat's eye: each sample keeps the share that the effect leaves of a
// disc of `coc`. `corner` is the distance of the node's first pixel.
fn catseye_edge_weight(destination: vec2<u32>, corner: vec2<f32>, middle: vec2<f32>, side: u32, radius: f32, coc: f32, texels: f32) -> vec4<f32> {
    var sum = vec4<f32>(0.0);
    let lod = max(log2(texels), 0.0);
    let step = aperture_squeeze() * (1.0 / (2.0 * radius));
    let first = vec2<f32>(0.5) - (middle - 0.5 * f32(side - 1u)) * step;
    for (var y = 0u; y < side; y++) {
        for (var x = 0u; x < side; x++) {
            let uv = first - vec2<f32>(f32(x), f32(y)) * step;
            let normalized = 2.0 * uv - vec2<f32>(1.0);
            let coverage = rim_coverage(length(normalized) * radius, radius);
            if coverage > 0.0 {
                let distance = corner + vec2<f32>(f32(x), f32(y));
                sum += rim_texel(aperture_texel(uv, 0u, lod), coverage) * non_uniform_parts(destination, distance, coc, false).opacity;
            }
        }
    }
    return sum / f32(side * side);
}

// `astigmatic_offset` seen from `position`, which needn't be a pixel. The offset of a source is its distance times a
// matrix that depends on where the source lies alone.
fn astigmatic_move(position: vec2<f32>, distance: vec2<f32>) -> vec2<f32> {
    let from_centre = vec2<f32>(lens.full_region.xy) + position + distance - lens.center;
    let scale = pixel_aspect_scale();
    let shown = from_centre * scale;
    var powered = from_centre / screen_normalizer();
    if lens.astigmatism_gamma != 1.0 { powered = sign(from_centre) * pow(abs(powered), vec2<f32>(1.0 / lens.astigmatism_gamma)); }
    let inverse_length = select(inverseSqrt(dot(shown, shown)), 0.0, all(shown == vec2<f32>(0.0)));
    return astigmatic_warp(shown * inverse_length, distance * scale * (ASTIGMATIC_WARP * abs(lens.astigmatism_amount)), powered) * (1.0 / scale);
}

// Lowest and highest distance of the sources in `bounds` to the pixels of a tile around `center`, moved by the
// astigmatism.
fn astigmatic_tile_box(bounds: vec4<u32>, center: vec2<f32>, tile_side: u32) -> vec4<f32> {
    let raw = widen_box(vec4<f32>(vec2<f32>(bounds.xy) - center, vec2<f32>(bounds.zw - vec2<u32>(1u)) - center));
    if lens.astigmatism_gamma <= 0.0 { return vec4<f32>(-3.402823e38, -3.402823e38, 3.402823e38, 3.402823e38); }
    let normalizer = screen_normalizer();
    let center_delta = vec2<f32>(lens.full_region.xy) + center - lens.center;
    // What a source moves by is its shown distance times at most this much, so that is also how much more the pixels of
    // the tile can differ.
    let sources = add_box(raw, vec4<f32>(center_delta, center_delta));
    let powered = pow(max(abs(sources.xy), abs(sources.zw)) / normalizer, vec2<f32>(1.0 / lens.astigmatism_gamma));
    let half = 0.5 * f32(tile_side - 1u);
    let scale = pixel_aspect_scale();
    let diagonal = 1.4143 * sqrt(0.5 * dot(scale, scale)) / scale;
    let spread = half * (vec2<f32>(1.0) + diagonal * ASTIGMATIC_WARP * abs(lens.astigmatism_amount) * max(powered.x, powered.y));
    let offset = astigmatic_box(scale_box(raw, scale), center_delta * scale, normalizer * scale) * (1.0 / scale).xyxy;
    // The exact walk leaves one source where it is, see `lens_bounds`; none moves the other way for it.
    return add_box(raw, vec4<f32>(min(offset.xy, vec2<f32>(0.0)) - spread, max(offset.zw, vec2<f32>(0.0)) + spread));
}

// Mean of the spherical profile over a node of `half_diagonal` in a disc of `radius`, at `reach` pixels from its middle.
fn spherical_mean(reach: f32, half_diagonal: f32, radius: f32, k: f32) -> f32 {
    if k == 0.0 { return 1.0; }
    let profile = spherical_derivatives(reach / radius, k);
    let share = half_diagonal / radius;
    return profile.x + share * share * profile.z / 12.0;
}

// Whether `spherical_mean` is close enough for such a node, of which the share `spread` varies: the conditions of
// `spherical_node_class`.
fn is_spherical_smooth(reach: f32, half_diagonal: f32, radius: f32, k: f32, spread: f32) -> bool {
    if k == 0.0 { return true; }
    let profile = spherical_derivatives(reach / radius, k);
    let share = half_diagonal / radius;
    let second = share * share * profile.z / 12.0;
    let mean = profile.x + second;
    return spread * share * abs(profile.y) <= SPHERICAL_NODE_TOLERANCE * mean && abs(second) <= spherical_curvature_limit(spread) * mean;
}

// `image_edge_weight` with all effects of the lens. The first pixel lies at `corner` from the destination and each is
// moved by `phase`. The astigmatism is worked out at the corners of the node. `across` is whether cat's eye crosses
// the node, whose discs have `coc`.
fn lens_edge_weight(destination: vec2<u32>, corner: vec2<f32>, phase: vec2<f32>, side: u32, radius: f32, coc: f32, texels: f32, sign_value: f32, across: bool) -> vec4<f32> {
    var sum = vec4<f32>(0.0);
    let lod = max(log2(texels), 0.0);
    let step = 1.0 / radius;
    let half = 0.5 * step;
    let squeezed_step = aperture_squeeze() * step;
    var k = 0.0;
    if has_spherical() { k = spherical_k(sign_value * radius); }
    let last = f32(side - 1u);
    let warped = has_astigmatism();
    var left = vec2<f32>(0.0);
    var right = vec2<f32>(0.0);
    var left_step = vec2<f32>(0.0);
    var right_step = vec2<f32>(0.0);
    let along = 1.0 / max(last, 1.0);
    if warped {
        let origin = vec2<f32>(destination);
        left = astigmatic_move(origin, corner);
        right = astigmatic_move(origin, corner + vec2<f32>(last, 0.0));
        left_step = (astigmatic_move(origin, corner + vec2<f32>(0.0, last)) - left) * along;
        right_step = (astigmatic_move(origin, corner + vec2<f32>(last, last)) - right) * along;
    }
    for (var y = 0u; y < side; y++) {
        let row = left + left_step * f32(y);
        let row_step = (right + right_step * f32(y) - row) * along;
        for (var x = 0u; x < side; x++) {
            let distance = corner + vec2<f32>(f32(x), f32(y));
            var place = distance + phase;
            if warped { place += row + row_step * f32(x); }
            place *= squeezed_step;
            let reach = length(place);
            let coverage = rim_coverage(reach * radius, radius);
            if coverage > 0.0 {
                var weight = rim_texel(aperture_texel(vec2<f32>(0.5) - 0.5 * place, 0u, lod), coverage);
                if k != 0.0 { weight *= spherical_profile(spherical_pixel_share(reach, half), k); }
                if across { weight *= non_uniform_parts(destination, distance, coc, false).opacity; }
                sum += weight;
            }
        }
    }
    return sum / f32(side * side);
}

// Contribution of one pixel to `image_tree` for the channels of `mask`, whose
// radius is `scale` times the CoC.
fn image_leaf(position: vec2<u32>, destination: vec2<u32>, sign_value: f32, near_tree: bool, potential_radius: f32, scale: f32, mask: u32) -> LensIntegral {
    if potential_radius > 0.5 {
        return potential_leaf(position, vec2<u32>(0u), destination, vec4<f32>(potential_radius), sign_value, true, mask);
    }
    var result = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    let pixel = load_leaf_meta(position, near_tree);
    if pixel.valid > 0.0 && pixel.coc > 0.5 {
        let distance = vec2<f32>(position) - vec2<f32>(destination);
        var weights: vec4<f32>;
        if is_axial_image_aperture() {
            // One sample at the radius of these channels, where `aperture_weight` takes one per channel.
            let radius = sign_value * pixel.coc * scale;
            let effects = non_uniform(destination, distance, sign_value * pixel.coc);
            if has_coma() { weights = coma_sample(destination, distance, radius); }
            else { weights = aperture_sample(radius, distance + effects.offset, 1.0); }
            weights = weights / max(radius * radius, 0.25) * channel_mask_vec(mask) * effects.opacity * pixel.valid;
        } else {
            weights = aperture_weight(destination, distance, sign_value * pixel.coc, 1.0) * pixel.valid;
        }
        result.premul = load_leaf_color(position, near_tree) * pixel.premul * weights;
        result.valid = weights;
        result.presence = select(vec4<f32>(0.0), vec4<f32>(pixel.coc), weights > vec4<f32>(0.0));
    }
    return result;
}

// What `image_tree` knows of a walk before its first node.
struct ImageWalk {
    groups: ImageGroups,
    // Largest error that weighing one node as a whole may add.
    share: f32,
    // Largest ratio between the CoCs of a node that is weighed as a whole.
    ratio: f32,
    resolution: f32,
    // Side of the tile whose pixels share the walk.
    tile_side: u32,
    tile_low: vec2<f32>,
    tile_high: vec2<f32>,
    tile_center: vec2<f32>,
    // Squeeze of the pixels, and its larger side: distances in pixels times this are in equal steps of texels.
    squeeze: vec2<f32>,
    widest: f32,
    // `aperture_stretch`, and `aperture_squeeze`: distances in pixels times that are in the round space of the aperture.
    stretch: vec2<f32>,
    round: vec2<f32>,
    shift: vec2<f32>,
    // Whether cat's eye or barndoors cover a part of the disc.
    masked: bool,
    spherical: bool,
    warped: bool,
};

fn image_walk(destination: vec2<u32>, sign_value: f32, near_tree: bool, potential_radius: f32, scale: f32, ratio: f32) -> ImageWalk {
    let potential = potential_radius > 0.5;
    let tile = image_tile(destination);
    let tile_low = vec2<f32>(tile.xy);
    let tile_high = tile_low + f32(tile.z - 1u);
    let groups = image_groups(tile.xy, near_tree, potential, tile.z);
    let share = GROUP_TOLERANCE * PI * groups.mean_weight * select(1.0, potential_radius * potential_radius, potential) * scale * scale * aperture_extent().x * aperture_extent().y;
    let squeeze = pixel_aspect_scale();
    var shift = vec2<f32>(0.0);
    if sign_value > 0.0 && (lens_flags() & GLOBAL_INVERSE_FOREGROUND) != 0u && !has_coma() { shift = 2.0 * aperture_extent() / (vec2<f32>(lens.filter_resolution) * squeeze); }
    return ImageWalk(
        groups, share, ratio, f32(max(lens.filter_resolution.x, lens.filter_resolution.y)), tile.z, tile_low, tile_high, 0.5 * (tile_low + tile_high),
        squeeze, max(squeeze.x, squeeze.y), aperture_stretch(), aperture_squeeze(), shift, has_catseye() || has_barndoors(), has_spherical(), has_astigmatism(),
    );
}

// What a walk does with a node: pass over it, weigh it as a whole with `weight`, or ask its parts. `image_decide` also
// tells how to weigh it: with one mean weight, with samples of the aperture at its rim, or with those at the edge of cat's eye.
const IMAGE_SKIP: u32 = 0u;
const IMAGE_WHOLE: u32 = 1u;
const IMAGE_PARTS: u32 = 2u;
const IMAGE_RIM: u32 = 3u;
const IMAGE_ACROSS: u32 = 4u;
struct ImageStep {
    kind: u32,
    weight: vec4<f32>,
};

// What the walk does with `node`. The pixels of a tile all get the same answer: nothing in here depends on the pixel.
fn image_decide(walk: ImageWalk, node: IntegralNode, reference: u32, sign_value: f32, near_tree: bool, potential_radius: f32, scale: f32) -> u32 {
    let potential = potential_radius > 0.5;
    let whole = walk.groups.enabled && (potential || node.coc_max <= node.coc_min * walk.ratio);
    let coc_min = select(node.coc_min, potential_radius, potential) * scale;
    let coc_max = select(node.coc_max, potential_radius, potential) * scale;
    let node_low = vec2<f32>(node.bounds.xy) + walk.shift * coc_min;
    let node_high = vec2<f32>(node.bounds.zw - vec2<u32>(1u)) + walk.shift * coc_max;
    var lo = node_low - walk.tile_high;
    var hi = node_high - walk.tile_low;
    if has_coma() {
        if !potential && node.weighted_valid <= 0.0 { return IMAGE_SKIP; }
        let box = coma_box(node.bounds, walk.tile_center, walk.tile_side, max(coc_min, 0.5), max(coc_max, 0.5), sign_value > 0.0);
        lo = box.xy / walk.round;
        hi = box.zw / walk.round;
    } else if walk.warped {
        let box = astigmatic_tile_box(node.bounds, walk.tile_center, walk.tile_side);
        lo = box.xy + walk.shift * coc_min;
        hi = box.zw + walk.shift * coc_max;
    }
    let closest = max(max(lo, vec2<f32>(0.0)), -hi) * walk.round;
    let support = max(coc_max, 0.5) + 0.51;
    let inner = max(coc_min - 0.51, 0.0);
    if (!potential && node.weighted_valid <= 0.0) || dot(closest, closest) >= support * support {
        return IMAGE_SKIP;
    }
    var opacity = 1u;
    if walk.masked {
        opacity = lens_tile_class(node.bounds, walk.tile_low, walk.tile_high, select(node.coc_min, potential_radius, potential), select(node.coc_max, potential_radius, potential), sign_value);
        if opacity == 0u {
            return IMAGE_SKIP;
        }
    }
    let farthest = max(abs(lo), abs(hi)) * walk.round;
    let extent = node.bounds.zw - node.bounds.xy;
    // The shapes of coma end softly inside their boxes, and the means of the table know those rims.
    let inside = has_coma() || dot(farthest, farthest) < inner * inner;
    if whole && opacity == 1u && coc_min > 0.5 && inside && extent.x == extent.y && extent.x <= (1u << GROUP_LEVELS) && countOneBits(extent.x) == 1u {
        var radius = potential_radius * scale;
        if !potential { radius = clamp(sqrt(node.occupied_area / node.weighted_valid) * scale, coc_min, coc_max); }
        let texels = walk.resolution / (2.0 * radius);
        let node_center = 0.5 * (node_low + node_high);
        var offset = node_center - walk.tile_center;
        var side = f32(extent.x);
        var half_diagonal = 0.7071068 * (side - 1.0) * sqrt(0.5 * dot(walk.round, walk.round));
        if walk.warped {
            if !has_coma() { offset += astigmatic_move(walk.tile_center, 0.5 * vec2<f32>(node.bounds.xy + node.bounds.zw - vec2<u32>(1u)) - walk.tile_center); }
            // The part of the aperture that the node can lie over from the pixels of the tile.
            side = max(hi.x - lo.x, hi.y - lo.y) + 1.0 - f32(walk.tile_side - 1u);
            half_diagonal = 0.5 * length(max(hi - lo - f32(walk.tile_side - 1u), vec2<f32>(0.0)) * walk.round);
        }
        offset *= walk.squeeze;
        let skew = length(offset) * (coc_max - coc_min) / coc_min;
        offset *= walk.stretch;
        var deviation: f32;
        if has_coma() {
            let shape = coma_shape_at(walk.tile_center, offset / walk.squeeze, sign_value > 0.0);
            let uv = vec2<f32>(0.5) - 0.5 * coma_place(shape, offset / walk.squeeze, radius);
            deviation = coma_deviation(shape, uv, side, skew, texels, walk.groups.last_lod, walk.tile_side);
            // Nearly in focus a node and the tile are larger than the whole shape, and what varies in it is not known.
            if side + f32(walk.tile_side - 1u) > coc_min * min(shape.box.y, shape.box.z) { deviation = -1.0; }
        } else {
            deviation = image_weight_deviation(
                vec2<f32>(0.5) - offset / (2.0 * radius), side,
                skew, texels, walk.groups.last_lod, walk.widest, is_sharp_aperture(), walk.tile_side,
            );
        }
        var smooth_node = skew <= GROUP_MAX_SKEW && deviation >= 0.0 && ((extent.x == 2u && !walk.warped) || deviation <= select(GROUP_MAX_DEVIATION, COMA_MAX_DEVIATION, has_coma()) * walk.groups.mean_weight);
        var k = 0.0;
        if walk.spherical && smooth_node {
            k = spherical_k(sign_value * coc_max);
            // The colours that vary, and the aperture that varies with the profile.
            var varied = occupancy_spread(node);
            if !potential { varied = node_spread(node, reference, near_tree); }
            smooth_node = k == spherical_k(sign_value * coc_min) && is_spherical_smooth(length(offset), half_diagonal, radius, k, min(varied + deviation / walk.groups.mean_weight, 1.0));
        }
        if smooth_node {
            let area = f32(extent.x * extent.y);
            var spread: f32;
            if walk.warped && !has_coma() {
                // The mean weight is that of a square node, so all of the node counts rather than what varies in it.
                let color = node.weighted_premul.xyz;
                spread = select(node.weighted_valid + max(max(color.x, color.y), color.z) / walk.groups.reference, area, potential);
            } else if potential {
                spread = sqrt(max(node.occupied_area * (area - node.occupied_area), 0.0));
            } else {
                // Bhatia-Davis bound of the validity weights.
                let mean = node.weighted_valid / area;
                let high = 1.0 / (node.coc_min * node.coc_min);
                let covered = mean * node.coc_max * node.coc_max >= 0.9999;
                let low = select(0.0, 1.0 / (node.coc_max * node.coc_max), covered);
                spread = area * sqrt(max((high - mean) * (mean - low), 0.0)) + node_deviation(reference, near_tree) / walk.groups.reference;
                if has_coma() {
                    // The mean weight takes the node as four squares, which it is but for the turn and stretch of the shape.
                    let color = node.weighted_premul.xyz;
                    spread += COMA_MEAN_ERROR * (node.weighted_valid + max(max(color.x, color.y), color.z) / walk.groups.reference);
                }
            }
            if deviation * spread <= walk.share * select(1.0, COMA_TOLERANCE, has_coma()) {
                return IMAGE_WHOLE;
            }
        }
    }
    // Coma leaves the edge of cat's eye to the pixels.
    if whole && (opacity == 1u || (opacity == 2u && !has_coma() && lens.catseye_softness >= CATSEYE_EDGE_SOFTNESS)) && is_image_edge(node, reference, near_tree, potential_radius, scale, select(EDGE_MAX_BIN_COC_RANGE, EDGE_MAX_IMAGE_COC_RANGE, walk.ratio == ANY_NODE_RATIO)) {
        return select(IMAGE_ACROSS, IMAGE_RIM, opacity == 1u);
    }
    return IMAGE_PARTS;
}

// Weight at `destination` of a node that `image_decide` weighs as `kind`.
fn image_node_weight(kind: u32, walk: ImageWalk, node: IntegralNode, destination: vec2<u32>, sign_value: f32, potential_radius: f32, scale: f32, channels: vec4<f32>) -> vec4<f32> {
    let potential = potential_radius > 0.5;
    let coc_min = select(node.coc_min, potential_radius, potential) * scale;
    let coc_max = select(node.coc_max, potential_radius, potential) * scale;
    var radius = potential_radius * scale;
    if !potential { radius = clamp(sqrt(node.occupied_area / node.weighted_valid) * scale, coc_min, coc_max); }
    let node_low = vec2<f32>(node.bounds.xy) + walk.shift * coc_min;
    let node_high = vec2<f32>(node.bounds.zw - vec2<u32>(1u)) + walk.shift * coc_max;
    let side = node.bounds.z - node.bounds.x;
    let texels = walk.resolution / (2.0 * radius);
    var middle = 0.5 * (node_low + node_high) - vec2<f32>(destination);
    if has_coma() {
        return coma_mean_weight(vec2<f32>(destination), middle, side, radius, sign_value > 0.0, kind != IMAGE_WHOLE) * channels;
    }
    if kind == IMAGE_WHOLE {
        if walk.warped { middle += astigmatic_move(vec2<f32>(destination), 0.5 * vec2<f32>(node.bounds.xy + node.bounds.zw - vec2<u32>(1u)) - vec2<f32>(destination)); }
        middle *= walk.round;
        var weight = image_mean_weight(vec2<f32>(0.5) - middle / (2.0 * radius), side, radius, texels, walk.squeeze, walk.stretch) * channels;
        if walk.spherical {
            var half_diagonal = 0.7071068 * (f32(side) - 1.0) * sqrt(0.5 * dot(walk.round, walk.round));
            if walk.warped {
                let box = astigmatic_tile_box(node.bounds, walk.tile_center, walk.tile_side);
                half_diagonal = 0.5 * length(max(box.zw + walk.shift * coc_max - (box.xy + walk.shift * coc_min) - f32(walk.tile_side - 1u), vec2<f32>(0.0)) * walk.round);
            }
            weight *= spherical_mean(length(middle), half_diagonal, radius, spherical_k(sign_value * coc_max));
        }
        return weight;
    }
    let corner = vec2<f32>(node.bounds.xy) - vec2<f32>(destination);
    let across = kind == IMAGE_ACROSS;
    if walk.spherical || walk.warped {
        return lens_edge_weight(destination, corner, walk.shift * 0.5 * (coc_min + coc_max), side, radius, sign_value * radius / scale, texels, sign_value, across) * channels;
    }
    if is_sharp_aperture() { return sharp_edge_weight(destination, corner, side, sign_value * radius, sign_value * radius / scale, across) * channels; }
    if !across { return image_edge_weight(middle, side, radius, texels) * channels; }
    return catseye_edge_weight(destination, corner, middle, side, radius, sign_value * radius / scale, texels) * channels;
}

fn image_step(walk: ImageWalk, node: IntegralNode, reference: u32, destination: vec2<u32>, sign_value: f32, near_tree: bool, potential_radius: f32, scale: f32, channels: vec4<f32>) -> ImageStep {
    let kind = image_decide(walk, node, reference, sign_value, near_tree, potential_radius, scale);
    if kind == IMAGE_SKIP || kind == IMAGE_PARTS { return ImageStep(kind, vec4<f32>(0.0)); }
    return ImageStep(IMAGE_WHOLE, image_node_weight(kind, walk, node, destination, sign_value, potential_radius, scale, channels));
}

// `integrate_disk`, or with a potential radius `integrate_potential`, for image
// apertures. A node is aggregated with its mean aperture weight when the error
// of that, at most the deviation of its pixels times that of the weights, is
// below `GROUP_TOLERANCE` of the result, or when it lies across an edge of the
// aperture and `is_image_edge`: an aperture edge inside the disc, such as a
// blade's, took such nodes down to their pixels at three times the cost. Only the channels of `mask` are integrated, through
// an aperture of `scale` times the CoC; the node CoCs and `potential_radius`
// stay unscaled. A node that a barndoor cuts goes down to its pixels. Cat's eye skips the nodes that it shuts out, leaves those inside it as they are, and weighs the
// samples of the nodes across its edge. Spherical aberration weighs a node with the mean of its profile, or its samples
// where that is too steep. Astigmatism moves the nodes: those over an even part of the aperture keep one weight.
// A potential disc whose weight `known_lens` tells is only searched for what is not occupied, up to POTENTIAL_OPEN of it.
fn image_tree(destination: vec2<u32>, sign_value: f32, near_tree: bool, potential_radius: f32, scale: f32, mask: u32) -> LensIntegral {
    var result = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    let potential = potential_radius > 0.5;
    // The node weights hold one over the squared CoC; a channel's own radius divides by its square.
    let inverse_scale = 1.0 / (scale * scale);
    let walk = image_walk(destination, sign_value, near_tree, potential_radius, scale, ANY_NODE_RATIO);
    let count = tree_length();
    let channels = channel_mask_vec(mask);
    var known = vec4<f32>(0.0);
    if potential && !STREAMED { known = known_lens(destination, vec4<f32>(potential_radius)) * channels; }
    let searches = any(known > vec4<f32>(0.0));
    var reference = 0u;
    while reference < count {
        let node = load_node(reference, near_tree);
        if searches {
            if all(result.valid - result.premul >= known * POTENTIAL_OPEN) { break; }
            if node.occupied_area >= f32((node.bounds.z - node.bounds.x) * (node.bounds.w - node.bounds.y)) {
                reference = node.subtree_end;
                continue;
            }
        }
        let step = image_step(walk, node, reference, destination, sign_value, near_tree, potential_radius, scale, channels);
        if step.kind == IMAGE_WHOLE {
            if potential {
                let radius = potential_radius * scale;
                let inverse = 1.0 / (radius * radius);
                let extent = node.bounds.zw - node.bounds.xy;
                result.premul += node.occupied_area * inverse * step.weight;
                result.valid += f32(extent.x * extent.y) * inverse * step.weight;
            } else {
                result.premul += node.weighted_premul * step.weight * inverse_scale;
                result.valid += node.weighted_valid * step.weight * inverse_scale;
                result.presence = max(result.presence, select(vec4<f32>(0.0), vec4<f32>(node_presence(node)), step.weight > vec4<f32>(0.0)));
            }
        }
        if step.kind != IMAGE_PARTS {
            reference = node.subtree_end;
            continue;
        }
        for (var child = 0u; child < 4u; child++) {
            if has_leaf(node, child) {
                let leaf = image_leaf(leaf_position(node, child), destination, sign_value, near_tree, potential_radius, scale, mask);
                result.premul += leaf.premul;
                result.valid += leaf.valid;
                result.presence = max(result.presence, leaf.presence);
            }
        }
        reference += 1u;
    }
    if searches { return LensIntegral(max(known - (result.valid - result.premul), vec4<f32>(0.0)), known, result.presence); }
    return result;
}

// `origin` and `extent` place the bound tree and layer textures in the
// coordinates of `destination`: the whole frame for a block gather, one source
// chunk for a streamed one.
fn integrate_disk(destination: vec2<u32>, sign_value: f32, search_radius: f32, near_tree: bool, origin: vec2<u32>, extent: vec2<u32>) -> LensIntegral {
    var result = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    let frame = extent;
    if frame.x == 0u || frame.y == 0u { return result; }
    if PLAIN_CIRCLE || (!STREAMED && (lens_flags() & (GLOBAL_SIMPLE_DISC | GLOBAL_AXIAL_ABERRATION)) == GLOBAL_SIMPLE_DISC && (frame.x > 1u || frame.y > 1u)) {
        return circle_tree(destination, sign_value, near_tree, 0.0);
    }
    if frame.x == 1u && frame.y == 1u {
        return disk_leaf(vec2<u32>(0u), origin, destination, sign_value, search_radius, near_tree, CHANNEL_MASK);
    }
    if !STREAMED && walks_image(sign_value) { return image_channels(destination, sign_value, near_tree, 0.0, CHANNEL_MASK); }
    return disk_tree(destination, sign_value, search_radius, near_tree, origin);
}

// `integrate_disk` for the apertures that the other walks don't take.
fn disk_tree(destination: vec2<u32>, sign_value: f32, search_radius: f32, near_tree: bool, origin: vec2<u32>) -> LensIntegral {
    var result = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    // Stackless preorder walk: `skip` holds, per channel, the end of the
    // subtree that channel has already settled. A private stack costs every
    // pixel of the gather its register budget.
    let node_count = tree_length();
    var skip = vec4<u32>(0u);
    var reference = 0u;
    while reference < node_count {
        let node = load_node(reference, near_tree);
        let subtree_end = node.subtree_end;
        if node.weighted_valid <= 0.0 {
            reference = subtree_end;
            continue;
        }
        let active_mask = active_channels(reference, skip);
        let classification = aperture_node_class_for(node.bounds + vec4<u32>(origin, origin), destination, node.coc_min, node.coc_max, sign_value, search_radius, active_mask, disc_spread(node, reference, near_tree));
        let active_after_empty = active_mask & ~classification.empty_mask;
        var descend = active_after_empty & ~classification.accept_mask;
        let accepted = active_after_empty & classification.accept_mask;
        let accepted_weights = classification.coefficient * channel_mask_vec(accepted);
        result.premul += node.weighted_premul * accepted_weights;
        result.valid += vec4<f32>(node.weighted_valid) * accepted_weights;
        result.presence = max(result.presence, select(vec4<f32>(0.0), vec4<f32>(node.coc_max), accepted_weights > vec4<f32>(0.0)));
        if descend == 0u {
            reference = subtree_end;
            continue;
        }
        if is_edge_disk(node, reference, near_tree) {
            let coc = edge_coc(node);
            let blocks = edge_blocks(node, coc, sign_value, destination);
            if are_compact(blocks, node_side(node)) {
                let edge = edge_channel_weights(node, blocks, coc, sign_value, descend);
                result.premul += node.weighted_premul * edge.weights;
                result.valid += node.weighted_valid * edge.weights;
                result.presence = max(result.presence, select(vec4<f32>(0.0), vec4<f32>(node.coc_max), edge.weights > vec4<f32>(0.0)));
                descend &= ~edge.settled;
                if descend == 0u {
                    reference = subtree_end;
                    continue;
                }
            }
        }
        skip = settle_channels(skip, active_mask & ~descend, subtree_end);
        if is_quad(node) {
            let block = quad_disk_channels(load_quad(node, destination, near_tree), node, near_tree, sign_value, destination, descend);
            result.premul += block.premul;
            result.valid += block.valid;
            result.presence = max(result.presence, block.presence);
            reference += 1u;
            continue;
        }
        for (var child = 0u; child < 4u; child++) {
            if has_leaf(node, child) {
                let leaf_result = disk_leaf(leaf_position(node, child), origin, destination, sign_value, search_radius, near_tree, descend);
                result.premul += leaf_result.premul;
                result.valid += leaf_result.valid;
                result.presence = max(result.presence, leaf_result.presence);
            }
        }
        reference += 1u;
    }
    return result;
}

// Channels of `active_mask` order that have not settled the subtree holding
// the preorder node `reference`; see `settle_channels`.
fn active_channels(reference: u32, skip: vec4<u32>) -> u32 {
    let open = vec4<u32>(reference) >= skip;
    return channel_bits(open);
}

// Returns `skip` with the channels of `settled` skipping to `subtree_end`.
fn settle_channels(skip: vec4<u32>, settled: u32, subtree_end: u32) -> vec4<u32> {
    return select(skip, vec4<u32>(subtree_end), channel_mask_vec(settled) > vec4<f32>(0.0));
}

// Contribution of the prepared pixel at `position` of the tree at `origin` to the channels of
// `active_mask` of the disk integral around `destination`.
fn disk_leaf(position: vec2<u32>, origin: vec2<u32>, destination: vec2<u32>, sign_value: f32, search_radius: f32, near_tree: bool, active_mask: u32) -> LensIntegral {
    var result = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    let pixel = load_integral_pixel(position, near_tree);
    if pixel.valid > 0.0 && pixel.coc > 0.5 {
        let weights = aperture_weight(destination, vec2<f32>(position + origin) - vec2<f32>(destination), sign_value * pixel.coc, search_radius);
        let active_weights = weights * channel_mask_vec(active_mask);
        result.premul = pixel.premul * pixel.valid * active_weights;
        result.valid = vec4<f32>(pixel.valid) * active_weights;
        result.presence = select(vec4<f32>(0.0), vec4<f32>(pixel.coc), active_weights > vec4<f32>(0.0));
    }
    return result;
}

fn integrate_potential(destination: vec2<u32>, radii: vec4<f32>, sign_value: f32, origin: vec2<u32>, extent: vec2<u32>) -> LensIntegral {
    var result = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    let frame = extent;
    if frame.x == 0u || frame.y == 0u { return result; }
    let same_radius = all(radii == vec4<f32>(radii.x));
    if PLAIN_CIRCLE || (!STREAMED && same_radius && (lens_flags() & (GLOBAL_SIMPLE_DISC | GLOBAL_AXIAL_ABERRATION)) == GLOBAL_SIMPLE_DISC && (frame.x > 1u || frame.y > 1u)) {
        return circle_tree(destination, sign_value, true, radii.x);
    }
    var root_mask = 0u;
    for (var channel = 0u; channel < 4u; channel++) {
        if component(radii, channel) > 0.5 { root_mask |= 1u << channel; }
    }
    if root_mask == 0u { return result; }
    if same_radius || STREAMED || (frame.x == 1u && frame.y == 1u) {
        return potential_tree(destination, radii, sign_value, origin, extent, root_mask);
    }
    if weighs_discs() { return potential_discs(destination, radii, root_mask); }
    // One walk per radius classifies all of its channels at once: twice as fast
    // as classifying each channel of every node apart.
    var pending = root_mask;
    while pending != 0u {
        let radius = component(radii, firstTrailingBit(pending));
        var mask = 0u;
        for (var channel = 0u; channel < 4u; channel++) {
            if component(radii, channel) == radius { mask |= 1u << channel; }
        }
        mask &= pending;
        let walk = potential_tree(destination, vec4<f32>(radius), sign_value, origin, extent, mask);
        result.premul += walk.premul;
        result.valid += walk.valid;
        result.presence = max(result.presence, walk.presence);
        pending &= ~mask;
    }
    return result;
}

// Whether the potential disc of each channel's radius in `radii` weighs only
// fully occupied near pixels, so that its occupancy is one whatever the
// weights. With axial aberration the radii differ, and the proof covers every
// radius from the smallest to the largest; a channel without a radius has no
// potential disc.
fn potential_fully_occupied(destination: vec2<u32>, radii: vec4<f32>) -> bool {
    if (lens_flags() & GLOBAL_AXIAL_ABERRATION) == 0u {
        return all(radii == vec4<f32>(radii.x)) && occupied_within(destination, radii.x, radii.x);
    }
    return all(radii > vec4<f32>(0.5)) && occupied_within(
        destination, min(min(radii.x, radii.y), min(radii.z, radii.w)), max(max(radii.x, radii.y), max(radii.z, radii.w)),
    );
}

// Whether every near pixel that a potential disc with a radius from `smallest`
// to `largest` weighs is fully occupied. Walks the near tree without lens
// weights: occupied nodes and nodes outside the disc end their subtree; any
// other node it would weigh ends the walk.
fn occupied_within(destination: vec2<u32>, smallest: f32, largest: f32) -> bool {
    let count = tree_length();
    var reference = 0u;
    while reference < count {
        let node = load_node(reference, true);
        let area = f32((node.bounds.z - node.bounds.x) * (node.bounds.w - node.bounds.y));
        if node.occupied_area >= area {
            reference = node.subtree_end;
            continue;
        }
        let classification = aperture_node_class(node.bounds, destination, smallest, largest, 1.0, 1.0);
        if classification.empty_mask == CHANNEL_MASK {
            reference = node.subtree_end;
        } else if classification.accept_mask == CHANNEL_MASK || is_quad(node) || (node.leaves >> 28u) != 0u {
            return false;
        } else {
            reference += 1u;
        }
    }
    return true;
}

// `integrate_potential` for the channels of `root_mask`.
fn potential_tree(destination: vec2<u32>, radii: vec4<f32>, sign_value: f32, origin: vec2<u32>, extent: vec2<u32>, root_mask: u32) -> LensIntegral {
    var result = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    let frame = extent;
    let same_radius = all(radii == vec4<f32>(radii.x));
    if frame.x == 1u && frame.y == 1u {
        return potential_leaf(vec2<u32>(0u), origin, destination, radii, sign_value, same_radius, root_mask);
    }
    if !STREAMED && walks_image(sign_value) && same_radius {
        result = image_channels(destination, sign_value, true, radii.x, root_mask);
        result.presence = radii * channel_mask_vec(root_mask);
        return result;
    }
    // Stackless like `integrate_disk`; channels without a radius are settled
    // for the whole tree.
    let node_count = tree_length();
    var skip = settle_channels(vec4<u32>(0u), CHANNEL_MASK & ~root_mask, node_count);
    var reference = 0u;
    while reference < node_count {
        let node = load_node(reference, true);
        let bounds = node.bounds + vec4<u32>(origin, origin);
        let subtree_end = node.subtree_end;
        let active_mask = active_channels(reference, skip);
        var descend = active_mask;
        let area = f32((node.bounds.z - node.bounds.x) * (node.bounds.w - node.bounds.y));
        if same_radius {
            let classification = aperture_node_class_for(bounds, destination, radii.x, radii.x, sign_value, 1.0, active_mask, potential_spread(node, radii.x));
            descend &= ~classification.empty_mask;
            let accepted = descend & classification.accept_mask;
            let inverse_area = 1.0 / max(radii.x * radii.x, 0.25);
            let coefficients = classification.coefficient * inverse_area * channel_mask_vec(accepted);
            result.premul += vec4<f32>(node.occupied_area) * coefficients;
            result.valid += vec4<f32>(area) * coefficients;
            result.presence = max(result.presence, select(vec4<f32>(0.0), radii, coefficients > vec4<f32>(0.0)));
            descend &= ~classification.accept_mask;
        } else {
            for (var channel = 0u; channel < 4u; channel++) {
                let bit = 1u << channel;
                if (active_mask & bit) != 0u {
                    let radius = component(radii, channel);
                    let classification = aperture_node_class_for(bounds, destination, radius, radius, sign_value, 1.0, bit, potential_spread(node, radius));
                    if (classification.empty_mask & bit) != 0u { descend &= ~bit; }
                    else if (classification.accept_mask & bit) != 0u {
                        let coefficient = component(classification.coefficient, channel) / max(radius * radius, 0.25);
                        result.premul = with_added_component(result.premul, channel, node.occupied_area * coefficient);
                        result.valid = with_added_component(result.valid, channel, area * coefficient);
                        result.presence = with_component(result.presence, channel, radius);
                        descend &= ~bit;
                    }
                }
            }
        }
        if descend == 0u {
            reference = subtree_end;
            continue;
        }
        if same_radius && is_edge_potential(node, radii.x) {
            let blocks = edge_blocks(node, radii.x, sign_value, destination);
            if are_compact(blocks, node_side(node)) {
                let edge = edge_channel_weights(node, blocks, radii.x, sign_value, descend);
                let weights = edge.weights / (radii.x * radii.x);
                result.premul += node.occupied_area * weights;
                result.valid += area * weights;
                descend &= ~edge.settled;
                if descend == 0u {
                    reference = subtree_end;
                    continue;
                }
            }
        }
        skip = settle_channels(skip, active_mask & ~descend, subtree_end);
        if is_quad(node) {
            let quad = load_quad(node, destination, true);
            // Channels of one radius share the lens effects, and the alpha the weights of a colour that blurs like it.
            var twin = alpha_twin(axial_radii(sign_value));
            if component(radii, twin) != radii.w || (descend & (1u << twin)) == 0u { twin = 3u; }
            var block = quad_lens(quad, vec4<f32>(radii.x), sign_value, destination);
            var weights = vec2<f32>(0.0);
            var known = vec2<f32>(0.0);
            for (var channel = 0u; channel < 4u; channel++) {
                if (descend & (1u << channel)) != 0u {
                    if channel == 3u && twin != 3u {
                        weights = known;
                    } else {
                        if !same_radius { block = quad_lens(quad, vec4<f32>(component(radii, channel)), sign_value, destination); }
                        weights = quad_potential_channel(quad, block, component(radii, channel), channel, sign_value);
                    }
                    if channel == twin { known = weights; }
                    result.premul = with_added_component(result.premul, channel, weights.x);
                    result.valid = with_added_component(result.valid, channel, weights.y);
                }
            }
            reference += 1u;
            continue;
        }
        for (var child = 0u; child < 4u; child++) {
            if has_leaf(node, child) {
                let leaf_result = potential_leaf(leaf_position(node, child), origin, destination, radii, sign_value, same_radius, descend);
                result.premul += leaf_result.premul;
                result.valid += leaf_result.valid;
            }
        }
        reference += 1u;
    }
    return result;
}

// Whether the potential discs of channels with radii of their own take `potential_discs`.
fn weighs_discs() -> bool {
    return FUSED_FAR && !STREAMED && !PLAIN_CIRCLE && !has_coma()
        && (lens_flags() & (GLOBAL_SIMPLE_DISC | GLOBAL_AXIAL_ABERRATION)) == (GLOBAL_SIMPLE_DISC | GLOBAL_AXIAL_ABERRATION);
}

// `integrate_potential` for the channels of `root_mask`, each with its own of the `radii`, in one walk. The radii of a pixel
// are nearly the same, so its channels mostly ask the same nodes, and the astigmatism of a node is the same for all.
fn potential_discs(destination: vec2<u32>, radii: vec4<f32>, root_mask: u32) -> LensIntegral {
    var occupied = vec4<f32>(0.0);
    var valid = vec4<f32>(0.0);
    let wanted = channel_mask_vec(root_mask) > vec4<f32>(0.0);
    let least = select(vec4<f32>(1.0e30), radii, wanted);
    let most = select(vec4<f32>(0.0), radii, wanted);
    let smallest = min(min(least.x, least.y), min(least.z, least.w));
    let largest = max(max(most.x, most.y), max(most.z, most.w));
    // Radii of the channels that are not asked are only kept from dividing by zero.
    let discs = select(vec4<f32>(largest), radii, wanted);
    let inverse_area = 1.0 / max(discs * discs, vec4<f32>(0.25));
    let lit = (lens_flags() & GLOBAL_USE_NON_UNIFORM) != 0u;
    let warps = lit && has_astigmatism();
    let clips = lit && (has_catseye() || has_barndoors());
    var twin = alpha_twin(axial_radii(1.0));
    if component(discs, twin) != discs.w { twin = 3u; }
    let count = tree_length();
    var skip = settle_channels(vec4<u32>(0u), CHANNEL_MASK & ~root_mask, count);
    var reference = 0u;
    while reference < count {
        let node = load_node(reference, true);
        let subtree_end = node.subtree_end;
        let active_mask = active_channels(reference, skip);
        var distances = widen_box(vec4<f32>(vec2<f32>(node.bounds.xy) - vec2<f32>(destination), vec2<f32>(node.bounds.zw - vec2<u32>(1u)) - vec2<f32>(destination)));
        var opacity = 1u;
        if warps {
            let seen = lens_bounds(node.bounds, destination, smallest, largest, 1.0);
            distances = seen.distance;
            opacity = seen.opacity;
        }
        var classification = axial_discs_class(scale_box(distances, pixel_aspect_scale()), discs, discs, 1.0, 1.0, 1u, active_mask);
        var descend = active_mask & ~classification.empty_mask;
        if descend != 0u && clips && !warps { opacity = lens_bounds(node.bounds, destination, smallest, largest, 1.0).opacity; }
        if descend == 0u || opacity == 0u {
            reference = subtree_end;
            continue;
        }
        let area = f32((node.bounds.z - node.bounds.x) * (node.bounds.w - node.bounds.y));
        if opacity != 1u { classification.accept_mask = 0u; }
        if classification.accept_mask != 0u && has_spherical() {
            classification = spherical_discs_class(classification, distances, discs, discs, 1.0, potential_spread(node, smallest));
        }
        let accepted = descend & classification.accept_mask;
        if accepted != 0u {
            let weights = classification.coefficient * inverse_area * channel_mask_vec(accepted);
            occupied += node.occupied_area * weights;
            valid += area * weights;
            descend &= ~accepted;
        }
        // Only what the lens cuts is seen through another opening by each radius.
        let apart = clips && opacity != 1u;
        if descend != 0u && is_edge_potential(node, smallest) {
            var blocks = edge_blocks(node, largest, 1.0, destination);
            if are_compact(blocks, node_side(node)) {
                for (var channel = 0u; channel < 4u; channel++) {
                    let bit = 1u << channel;
                    if (descend & bit) == 0u { continue; }
                    let radius = component(discs, channel);
                    if apart {
                        blocks = edge_blocks(node, radius, 1.0, destination);
                        if !are_compact(blocks, node_side(node)) { continue; }
                    }
                    let edge = edge_channel_weights(node, blocks, radius, 1.0, bit);
                    let weight = component(edge.weights, channel) / (radius * radius);
                    if edge.settled == 0u { continue; }
                    add_component(&occupied, channel, node.occupied_area * weight);
                    add_component(&valid, channel, area * weight);
                    descend &= ~bit;
                }
            }
        }
        if descend == 0u {
            reference = subtree_end;
            continue;
        }
        skip = settle_channels(skip, active_mask & ~descend, subtree_end);
        reference += 1u;
        if node.leaves == QUAD_LEAVES {
            let quad = load_quad(node, destination, true);
            var block = quad_lens(quad, vec4<f32>(largest), 1.0, destination);
            var known = vec2<f32>(0.0);
            for (var channel = 0u; channel < 4u; channel++) {
                if (descend & (1u << channel)) == 0u { continue; }
                var weights = known;
                if channel != 3u || twin == 3u || (descend & (1u << twin)) == 0u {
                    if apart { block = quad_lens(quad, vec4<f32>(component(discs, channel)), 1.0, destination); }
                    weights = quad_potential_channel(quad, block, component(discs, channel), channel, 1.0);
                }
                if channel == twin { known = weights; }
                add_component(&occupied, channel, weights.x);
                add_component(&valid, channel, weights.y);
            }
            continue;
        }
        for (var child = 0u; child < 4u; child++) {
            if !has_leaf(node, child) { continue; }
            let leaf = potential_leaf(leaf_position(node, child), vec2<u32>(0u), destination, discs, 1.0, false, descend);
            occupied += leaf.premul;
            valid += leaf.valid;
        }
    }
    return LensIntegral(occupied, valid, radii * channel_mask_vec(root_mask));
}

// Potential-disc terms of the near pixel at `position` for the channels of
// `active_mask`: occupancy-weighted and plain aperture weight.
fn potential_leaf(position: vec2<u32>, origin: vec2<u32>, destination: vec2<u32>, radii: vec4<f32>, sign_value: f32, same_radius: bool, active_mask: u32) -> LensIntegral {
    var result = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    let occupancy = load_integral_pixel(position, true).valid;
    let distance = vec2<f32>(position + origin) - vec2<f32>(destination);
    if same_radius {
        let weights = aperture_weight(destination, distance, sign_value * radii.x, 1.0) * channel_mask_vec(active_mask);
        result.premul = weights * occupancy;
        result.valid = weights;
    } else {
        for (var channel = 0u; channel < 4u; channel++) {
            if (active_mask & (1u << channel)) != 0u {
                let weight = aperture_weight_channel(destination, distance, sign_value * component(radii, channel), channel);
                result.premul = with_added_component(result.premul, channel, occupancy * weight);
                result.valid = with_added_component(result.valid, channel, weight);
            }
        }
    }
    return result;
}

// How far from a pixel a source with a CoC of 2, the largest in the local layer, has any weight if it lies in the `extent`
// from `origin` on, or zero where a pixel has to ask the lens about every node. The other lens effects only take weight away.
fn local_reach(origin: vec2<u32>, extent: vec2<u32>) -> f32 {
    var phase = length(settings.radius.zw);
    if lens.filter_resolution.x > 0u && lens.filter_resolution.y > 0u { phase = max(phase, length(2.0 / vec2<f32>(lens.filter_resolution))); }
    if PLAIN_CIRCLE { return 2.5 + 2.0 * phase; }
    let radii = abs(axial_radii(2.0));
    let support = max(max(max(radii.x, radii.y), max(radii.z, radii.w)), 0.5);
    // The aperture may lie a texel off the middle, and it ends over one pixel.
    let plain = support * (1.0 + phase) + 0.51;
    if !has_astigmatism() { return plain; }
    if has_coma() {
        let corner = vec2<f32>(lens.full_region.xy) + vec2<f32>(origin);
        return support * coma_reach(corner, corner + vec2<f32>(extent)) + COMA_THIN + 0.51;
    }
    let normalizer = screen_normalizer();
    if lens.astigmatism_gamma != 1.0 || !all(normalizer > vec2<f32>(0.0)) { return 0.0; }
    // Astigmatism moves a source by `strength` times its distance at most, away from the pixel, but for the angle between
    // the way from the middle of the lens to the source and its screen position. A move at the cosine c of that angle leaves
    // at least sqrt(1 - strength * (1 - c)) of the distance, and c depends on the shape of the frame alone.
    let stretch = 1.0 / (normalizer * pixel_aspect_scale());
    let turned = 1.0 - 2.0 * sqrt(stretch.x * stretch.y) / (stretch.x + stretch.y);
    let first = vec2<f32>(lens.full_region.xy) + vec2<f32>(origin) - lens.center;
    let last = first + vec2<f32>(extent) - vec2<f32>(1.0);
    let left = 1.0 - ASTIGMATIC_WARP * abs(lens.astigmatism_amount) * length(max(abs(first), abs(last)) / normalizer) * turned;
    return select(0.0, plain / sqrt(max(left, 0.04)), left >= 0.04);
}

fn integrate_local(destination: vec2<u32>, origin: vec2<u32>, extent: vec2<u32>) -> LocalIntegral {
    var result = LocalIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    let frame = extent;
    if frame.x == 0u || frame.y == 0u { return result; }
    let reach = local_reach(origin, extent);
    if frame.x == 1u && frame.y == 1u { return local_leaf(vec2<u32>(0u), destination, origin); }
    let node_count = tree_length();
    var reference = 0u;
    while reference < node_count {
        let node = load_node(reference, true);
        let bounds = node.bounds + vec4<u32>(origin, origin);
        var include = false;
        if reach > 0.0 {
            let min_x = max(max(f32(bounds.x) - f32(destination.x), 0.0), f32(destination.x) - f32(bounds.z - 1u));
            let min_y = max(max(f32(bounds.y) - f32(destination.y), 0.0), f32(destination.y) - f32(bounds.w - 1u));
            include = dot(vec2<f32>(min_x, min_y), vec2<f32>(min_x, min_y)) <= reach * reach;
        } else {
            let support = aperture_node_class(bounds, destination, 0.5, 2.0, 1.0, 1.0);
            include = support.empty_mask != CHANNEL_MASK;
        }
        if !include {
            reference = node.subtree_end;
            continue;
        }
        for (var child = 0u; child < 4u; child++) {
            if has_leaf(node, child) {
                let leaf = local_leaf(leaf_position(node, child), destination, origin);
                result.premul += leaf.premul;
                result.local_weight += leaf.local_weight;
                result.support_weight += leaf.support_weight;
                result.occupied_support += leaf.occupied_support;
                result.split_weight += leaf.split_weight;
            }
        }
        reference += 1u;
    }
    return result;
}

// CoC up to which `local_share` corrects the local layer.
const LOCAL_SHARE_COC: f32 = 1.5;

// What the local layer's weights at `destination`, whose near surface has the CoC `coc`, are multiplied by so that one
// even surface weighs as much as its support `support`. A disc hardly larger than its pixel weighs up to a quarter more,
// or less where astigmatism squeezes it, and the front of a pixel that it fills in part covered that much too much. Up to a
// CoC of 2, the one of the support, it weighs too little by up to 6%, which lets light through a front that covers its
// pixel in part, `partly` from `partly_covered`.
fn local_share(destination: vec2<u32>, coc: f32, support: vec4<f32>, partly: f32) -> vec4<f32> {
    if coc <= GATHER_MIN_COC || coc >= select(LOCAL_SHARE_COC, 2.0, partly > 0.0) { return vec4<f32>(1.0); }
    var weight = vec4<f32>(0.0);
    // From LOCAL_SHARE_COC on the disc reaches the pixels beyond the eight around it.
    let reach = select(1, 2, coc > LOCAL_SHARE_COC);
    for (var y = -reach; y <= reach; y++) {
        for (var x = -reach; x <= reach; x++) { weight += aperture_weight(destination, vec2<f32>(f32(x), f32(y)), coc, 1.0); }
    }
    let share = clamp(support / max(weight, vec4<f32>(1.0e-6)), vec4<f32>(0.5), vec4<f32>(2.0));
    return mix(share, vec4<f32>(1.0), smoothstep(1.0, LOCAL_SHARE_COC, coc) * (1.0 - partly));
}

// Smallest weight of the local layer that its colour is divided by. Its last trace, before the front layer takes over
// entirely, weighs as little as 1e-7 under a bladed aperture and still closes the lens where near pixels lie all around:
// divided by more than its weight it did so with almost no colour, which left see-through specks.
const LOCAL_LEAST: f32 = 1.0e-12;

// CoC from which a front source counts less and less as part of the surface that the local layer holds too, and from which
// it is another one. Between 1 and 2 every source is in both layers.
const SPLIT_SAME_COC: f32 = 2.0;
const SPLIT_OTHER_COC: f32 = 3.0;
fn split_same(coc: f32) -> f32 { return 1.0 - smoothstep(SPLIT_SAME_COC, SPLIT_OTHER_COC, coc); }

// `weight` of a source with the CoC `coc` inside the disc with a CoC of 2, whose weight there is `support`: the walk of the
// local layer sees no further.
fn split_inside(weight: vec4<f32>, support: vec4<f32>, coc: f32) -> vec4<f32> {
    if coc <= 2.0 { return weight; }
    return min(weight, support * (4.0 / (coc * coc)));
}

// How far the centre holds a front that covers it in part, for which the front and the local layer count as one surface.
// Beside a front the lens looks past its edge, as if through two layers. A solid centre fills the gap between the layers
// with its own colour already (`under_front`). Neither end is a step: a hair that moves would flicker.
const SPLIT_COVER_FULL: f32 = 0.9;
fn partly_covered(center_near: LayerSample) -> f32 {
    let solid = center_solid(center_near);
    return smoothstep(0.0, SPLIT_COVER_FULL, center_near.valid) * (1.0 - solid * solid);
}

// Part of the lens that the front layer covers with the surface that the local layer holds too. The two are parts of one
// surface and not one behind the other: what covers 0.9 of the lens and is shared half and half leaves 0.1 open, not
// 0.55 * 0.55. The front layer covers `front_cover` in all.
fn split_share(split_weight: vec4<f32>, support_weight: vec4<f32>, front_cover: vec4<f32>) -> vec4<f32> {
    return clamp(split_weight / max(support_weight, vec4<f32>(1.0e-6)), vec4<f32>(0.0), clamp(front_cover, vec4<f32>(0.0), vec4<f32>(1.0)));
}

// Cover of the local layer under the front layer, which holds the part `split` of the same surface: seen through what the
// front leaves open, it is the cover `coverage` that the local layer has by itself.
fn split_coverage(coverage: vec4<f32>, split: vec4<f32>) -> vec4<f32> {
    return min(coverage / max(vec4<f32>(1.0) - split, vec4<f32>(1.0e-4)), vec4<f32>(1.0));
}

// Local-layer terms of the near pixel at `position` of the tree at `origin`.
fn local_leaf(position: vec2<u32>, destination: vec2<u32>, origin: vec2<u32>) -> LocalIntegral {
    var result = LocalIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    let metadata = textureLoad(near_metadata, vec2<i32>(position), 0);
    let valid = clamp(metadata.y, 0.0, 1.0);
    let distance = vec2<f32>(position + origin) - vec2<f32>(destination);
    let support = aperture_weight(destination, distance, 2.0, 1.0);
    result.support_weight += support;
    result.occupied_support += support * valid;
    if valid > 0.0 {
        let coc = metadata.x / valid;
        if coc > 0.5 {
            let t = clamp((coc - 1.0), 0.0, 1.0);
            let local_fraction = 1.0 - t * t * (3.0 - 2.0 * t);
            let in_front = (1.0 - local_fraction) * split_same(coc);
            if local_fraction > 0.0 || in_front > 0.0 {
                let whole = aperture_weight(destination, distance, coc, 1.0);
                if local_fraction > 0.0 {
                    let color = textureLoad(near_color, vec2<i32>(position), 0) / valid;
                    let weight = whole * (valid * local_fraction);
                    result.premul += color * weight;
                    result.local_weight += weight;
                }
                result.split_weight += split_inside(whole, support, coc) * (valid * in_front);
            }
        }
    }
    return result;
}

fn tile_radius(x: u32, y: u32, offset: u32) -> f32 {
    let tile_position = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(settings.tile_origin)) / 16.0 - vec2<f32>(0.46875);
    let base = floor(tile_position);
    let fraction = tile_position - base;
    let tile_max = vec2<f32>(settings.frame.zw) - vec2<f32>(1.0);
    let p00 = vec2<u32>(clamp(base, vec2<f32>(0.0), tile_max));
    let p10 = vec2<u32>(clamp(base + vec2<f32>(1.0, 0.0), vec2<f32>(0.0), tile_max));
    let p01 = vec2<u32>(clamp(base + vec2<f32>(0.0, 1.0), vec2<f32>(0.0), tile_max));
    let p11 = vec2<u32>(clamp(base + vec2<f32>(1.0), vec2<f32>(0.0), tile_max));
    let tiles_x = settings.frame.z;
    let r00 = near_search_radii[p00.y * tiles_x + p00.x + offset];
    let r10 = near_search_radii[p10.y * tiles_x + p10.x + offset];
    let r01 = near_search_radii[p01.y * tiles_x + p01.x + offset];
    let r11 = near_search_radii[p11.y * tiles_x + p11.x + offset];
    let top = mix(r00, r10, fraction.x);
    let bottom = mix(r01, r11, fraction.x);
    return mix(top, bottom, fraction.y);
}

// Gathers skip source pixels with |CoC| <= GATHER_MIN_COC, so such a centre is
// present only through its source value; a far centre hands its source to the
// far gather only above that radius, by FAR_CENTER_BLURRED_COC.
const GATHER_MIN_COC: f32 = 0.5;
const FAR_CENTER_BLURRED_COC: f32 = 0.55;
// A near centre is part of the opaque surface until it becomes a front pixel
// (the smoothstep(1, 2) front occupancy). Below that its own source, not the
// far continuation it occludes, lies under the local layer; the sampled local
// estimate is not exact enough to hide that far colour, which otherwise shows
// as a line where a receding surface crosses the focal plane.
const FRONT_MIN_COC: f32 = 1.0;
const FRONT_FULL_COC: f32 = 2.0;

// The front layer is normalised by the potential disc area at its silhouette,
// which gives its coverage, and by its own gathered validity inside the
// surface, where that coverage estimate is biased by front pixels whose CoC is
// below the potential radius. The hand-over ramps over the potential occupancy
// from FRONT_INTERIOR_FROM to one, which is the outer quarter of the potential
// radius, so it is as wide as the blur itself. A narrow ramp switches between
// two denominators that differ by several percent and draws a ring inside the
// blurred foreground.
const FRONT_INTERIOR_FROM: f32 = 0.9;
// Open part of a potential disc from which its occupancy is certainly below FRONT_INTERIOR_FROM, where the exact value no
// longer matters: the margin is more than `known_lens` may be off.
const POTENTIAL_OPEN: f32 = 0.105;

// Weight of the front layer's own validity in its normaliser at potential
// `occupancy`; see FRONT_INTERIOR_FROM.
fn front_interior_blend(occupancy: vec4<f32>) -> vec4<f32> {
    return smoothstep(vec4<f32>(FRONT_INTERIOR_FROM), vec4<f32>(1.0), occupancy);
}

fn center_blur_weight(center_near: LayerSample, center_far: LayerSample) -> f32 {
    let near_blur = smoothstep(FRONT_MIN_COC, FRONT_FULL_COC, abs(center_near.coc));
    let far_blur = smoothstep(GATHER_MIN_COC, FAR_CENTER_BLURRED_COC, abs(center_far.coc));
    return mix(far_blur, near_blur, center_solid(center_near));
}

// Part of a centre that one near surface fills. A pixel that holds two surfaces shows the one behind past the one in
// front, whatever the blur of the front is.
const CENTER_SOLID_FROM: f32 = 0.9;
fn center_solid(center_near: LayerSample) -> f32 {
    return smoothstep(CENTER_SOLID_FROM, 1.0, center_near.valid);
}

// What the front layer covers at a centre whose source is `source_value`: the local layer, the centre itself where it is
// sharp, and the blurred far layer. `hides` is what the local layer hides and `gap` what it leaves for the centre.
// In a pixel of two surfaces only the one behind is left for that, as the local layer gathers the one in front. With the
// mixed colour of both, the front counted twice until it or what is behind it was blurred, and the edges of a chair
// flickered as they passed through focus.
fn under_front(source_value: vec4<f32>, near: LayerSample, far: LayerSample, center_blur: f32, local_result: vec4<f32>, hides: vec4<f32>, gap: vec4<f32>, far_background: vec4<f32>) -> vec4<f32> {
    let open = vec4<f32>(1.0) - hides;
    if near.valid <= 0.0 || near.valid >= 1.0 || far.valid <= 0.0 {
        return local_result + source_value * ((1.0 - center_blur) * gap) + far_background * (center_blur * open);
    }
    let behind = mix(far.color, source_value, center_solid(near));
    if abs(near.coc) > GATHER_MIN_COC {
        return local_result + behind * ((1.0 - center_blur) * gap) + far_background * (center_blur * open);
    }
    // No gather takes a front without blur.
    return local_result + open * (near.color * near.valid + (1.0 - near.valid) * (far.color * (1.0 - center_blur) + far_background * center_blur));
}

// The far layer is one normalized gather, so a strongly blurred background
// would otherwise bleed through a less blurred far surface in front of it. A
// source of CoC r at the distance d reaches a pixel through the part of the
// lens that its own disc stands for: its coverage over the area of that disc.
// The sources of one flat surface fill the lens exactly once. The far sources
// that reach a pixel are therefore added up from the least to the most blurred
// (`far_fill`) until the lens is full (`far_occlusion_from_fill`): what lies
// farther is hidden. This never looks at the pixel's own depth, which changes
// at every edge of the picture while the light that reaches the lens does not.
// Judging by it stamped the sharp outline of gaps between window blinds onto
// their blur.
//
// The sum is kept in bins of the logarithm of the CoC. A source is shared
// between the two bins around it, and the hidden part runs linearly between
// them, so that everything is continuous in the CoC and in the pixel's place.
const FAR_FILL_BINS: u32 = 20u;
const FAR_FILL_BINS_PER_OCTAVE: f32 = 1.5;
// Pixels only sample a disc: a flat surface fills between 0.976 and 1.03 of the
// lens with a CoC above 2. Up to FAR_FILL_MOST it hides nothing of itself, and
// from FAR_FILL_FULL it lets nothing behind it through; before that, what is
// left for the surfaces behind falls FAR_FILL_CLOSING times as fast.
const FAR_FILL_MOST: f32 = 1.03;
const FAR_FILL_FULL: f32 = 0.95;
const FAR_FILL_CLOSING: f32 = 2.0;
// Largest ratio between the CoCs of a node that is added whole: a third of a bin.
const FAR_FILL_NODE_RATIO: f32 = 1.17;
// Smallest CoC, in sides of a node, for which the rim across it counts as straight.
const FAR_FILL_RIM_SIDES: f32 = 4.0;
// Hidden fraction of a node or a leaf whose sources differ. Below every real one: see `far_deeper`.
const FAR_HIDDEN_UNKNOWN: f32 = -100.0;
// Most that a far source counts more in `far_deeper`, so that a sliver of something far away does not take over.
const FAR_DEEPER_MOST: f32 = 4.0;
// Smallest sum, over the deeper sources, of the lens that each fills times its bins behind the mean. Below it all of
// them are one surface.
const FAR_DEEPER_LEAST: f32 = 1.0e-3;
// The same from which they take all of it. A pixel that only just had them jumped between two brightnesses.
const FAR_DEEPER_SURE: f32 = 1.0e-1;
// Bins around the mean over which a source starts to count more, see `far_behind`.
const FAR_DEEPER_SOFT: f32 = 0.5;
// Largest difference in what the sources of a node count more for which they share one weight. A frame and its blocks
// group the sources differently: with 0.01 they differed by more than 1e-4.
const FAR_DEEPER_NODE_RANGE: f32 = 1.0e-3;
// Smallest part of a disc inside the frame that the fill is divided by.
const FAR_FILL_MIN_SHARE: f32 = 0.1;
// Visible fraction of the gathered far validity below which the remainder of
// the far gather is cancellation residue and the far surface's own colour is
// used; above FAR_HIDDEN_TRUSTED the remainder is used as gathered.
const FAR_HIDDEN_RESIDUE: f32 = 0.01;
const FAR_HIDDEN_TRUSTED: f32 = 0.05;
const PI: f32 = 3.14159265358979;

fn far_unoccluded() -> FarOcclusion {
    return FarOcclusion(f32(FAR_FILL_BINS), 1.0, vec2<f32>(0.0));
}

// Place of the CoC `coc` among the bins of the far fill.
fn far_fill_bin(coc: f32) -> f32 {
    return clamp(log2(max(coc, GATHER_MIN_COC) / GATHER_MIN_COC) * FAR_FILL_BINS_PER_OCTAVE, 0.0, f32(FAR_FILL_BINS - 1u));
}

// Part of a disc that lies beyond a line at `distance` radii from its centre.
fn disc_segment(distance: f32) -> f32 {
    let height = clamp(distance, 0.0, 1.0);
    return (acos(height) - height * sqrt(1.0 - height * height)) / PI;
}

// Part of the disc of `radius` around the full-frame pixel `destination` that
// lies inside the frame of size `frame`. No source is known outside it, so the lens is full
// once the sources inside fill this part.
fn far_frame_share(destination: vec2<u32>, frame: vec2<u32>, radius: f32) -> f32 {
    let before = (vec2<f32>(destination) + vec2<f32>(0.5)) / radius;
    let after = (vec2<f32>(frame) - vec2<f32>(destination) - vec2<f32>(0.5)) / radius;
    let across = 1.0 - disc_segment(before.x) - disc_segment(after.x);
    let down = 1.0 - disc_segment(before.y) - disc_segment(after.y);
    return max(across * down, FAR_FILL_MIN_SHARE);
}

// Bin in which the far sources of the bins `fill` fill the lens at the pixel
// `destination` of a frame of size `frame`.
fn far_occlusion_from_fill(destination: vec2<u32>, frame: vec2<u32>, fill: array<f32, FAR_FILL_BINS>) -> FarOcclusion {
    var bins = fill;
    var full = 0.0;
    var moment = 0.0;
    for (var bin = 0u; bin < FAR_FILL_BINS; bin++) {
        if bins[bin] <= 0.0 { continue; }
        let radius = GATHER_MIN_COC * exp2(f32(bin) / FAR_FILL_BINS_PER_OCTAVE);
        let filled = bins[bin] / far_frame_share(destination, frame, radius);
        let open = max(min(FAR_FILL_MOST - full, (FAR_FILL_FULL - full) * FAR_FILL_CLOSING), 0.0);
        if filled > open { return FarOcclusion(f32(bin), open / filled, vec2<f32>(0.0)); }
        full += filled;
        bins[bin] = filled;
        moment += filled * f32(bin);
    }
    return far_deeper(&bins, full, moment);
}

// Bins that a source lies behind the mean of the others, for `beyond` bins between the two, with a soft start. With a
// hard one, a blurred highlight got a line across it where the mean passed a bin.
fn far_behind(beyond: f32) -> f32 {
    let rise = clamp(beyond + FAR_DEEPER_SOFT, 0.0, 2.0 * FAR_DEEPER_SOFT);
    return max(beyond, rise * rise * (0.25 / FAR_DEEPER_SOFT));
}

// `far_behind` for four sources.
fn far_quad_behind(beyond: vec4<f32>) -> vec4<f32> {
    let rise = clamp(beyond + FAR_DEEPER_SOFT, vec4<f32>(0.0), vec4<f32>(2.0 * FAR_DEEPER_SOFT));
    return max(beyond, rise * rise * (0.25 / FAR_DEEPER_SOFT));
}

// The occlusion of far sources that fill only the part `full` of the lens, with the sum `moment` of their bins times
// what they fill. The rest of the lens looks past the edges of the nearer ones at something that the picture does not
// show, because they hide it. It lies behind them, so it takes the colour of the deeper sources. Shared evenly, a dark
// gap between bright slats filled with their light until they passed through focus.
//
// `full` is then the mean bin of the sources, and `visible` is over one by what a source counts more for each bin that it
// lies behind that: less than nothing of it is hidden.
fn far_deeper(bins: ptr<function, array<f32, FAR_FILL_BINS>>, full: f32, moment: f32) -> FarOcclusion {
    if full <= 0.0 || full >= FAR_FILL_FULL { return far_unoccluded(); }
    let middle = moment / full;
    var behind = 0.0;
    for (var bin = u32(max(middle - FAR_DEEPER_SOFT, 0.0)); bin < FAR_FILL_BINS; bin++) { behind += (*bins)[bin] * far_behind(f32(bin) - middle); }
    if behind <= FAR_DEEPER_LEAST { return far_unoccluded(); }
    let more = (FAR_FILL_FULL - full) * smoothstep(FAR_DEEPER_LEAST, FAR_DEEPER_SURE, behind);
    return FarOcclusion(middle, 1.0 + more / behind, vec2<f32>(0.0));
}

// Hidden fraction of one far source of CoC `coc`: none up to the bin before the
// one that fills the lens, all of it from the bin after.
fn far_pixel_hidden(coc: f32, occlusion: FarOcclusion) -> f32 {
    return far_bin_hidden(far_fill_bin(coc), occlusion);
}

// How much more the sources of the whole bin `bin` count, see `far_deeper`. A source between two bins is shared by them.
fn far_deeper_weight(bin: f32, occlusion: FarOcclusion) -> f32 {
    return min(far_behind(bin - occlusion.full) * (occlusion.visible - 1.0), FAR_DEEPER_MOST);
}

// `far_pixel_hidden` of a source at the place `bin`. Negative for one that counts more, see `far_deeper`.
fn far_bin_hidden(bin: f32, occlusion: FarOcclusion) -> f32 {
    let beyond = bin - occlusion.full;
    if occlusion.visible > 1.0 {
        let lower = floor(bin);
        return -mix(far_deeper_weight(lower, occlusion), far_deeper_weight(lower + 1.0, occlusion), bin - lower);
    }
    if beyond <= -1.0 { return 0.0; }
    if beyond >= 1.0 { return 1.0; }
    let hidden = 1.0 - occlusion.visible;
    if beyond <= 0.0 { return hidden * (1.0 + beyond); }
    return mix(hidden, 1.0, beyond);
}

// `far_pixel_hidden` of the four pixels of a block.
fn far_quad_hidden(coc: vec4<f32>, occlusion: FarOcclusion) -> vec4<f32> {
    let bins = clamp(log2(max(coc, vec4<f32>(GATHER_MIN_COC)) / GATHER_MIN_COC) * FAR_FILL_BINS_PER_OCTAVE, vec4<f32>(0.0), vec4<f32>(f32(FAR_FILL_BINS - 1u)));
    if occlusion.visible > 1.0 {
        let lower = floor(bins);
        let more = occlusion.visible - 1.0;
        let below = min(far_quad_behind(lower - occlusion.full) * more, vec4<f32>(FAR_DEEPER_MOST));
        let above = min(far_quad_behind(lower + 1.0 - occlusion.full) * more, vec4<f32>(FAR_DEEPER_MOST));
        return -mix(below, above, bins - lower);
    }
    let beyond = clamp(bins - occlusion.full, vec4<f32>(-1.0), vec4<f32>(1.0));
    let hidden = 1.0 - occlusion.visible;
    return select(hidden + occlusion.visible * beyond, hidden * (1.0 + beyond), beyond <= vec4<f32>(0.0));
}

// CoC up to which the far surfaces hide nothing, a little less for the rounding.
fn far_clear_coc(occlusion: FarOcclusion) -> f32 {
    let first = select(occlusion.full - 1.0, floor(occlusion.full - FAR_DEEPER_SOFT), occlusion.visible > 1.0);
    return GATHER_MIN_COC * exp2(first / FAR_FILL_BINS_PER_OCTAVE) * 0.99999;
}

fn scale_interval(value: Interval, factor: f32) -> Interval {
    return Interval(min(value.lo * factor, value.hi * factor), max(value.lo * factor, value.hi * factor));
}

// Hidden fraction shared by every source of a far node, or FAR_HIDDEN_UNKNOWN
// when the node must be descended. It must be the same for all of them: with one
// for nearly equal fractions, a rounding error decided which pixels had it, and
// what stays visible can be so little that this showed between the blocks of a
// frame. Where the deeper sources count more, all of them stay visible, and one
// weight for nearly equal ones does no harm.
fn far_node_hidden(node: IntegralNode, occlusion: FarOcclusion) -> f32 {
    let least = far_pixel_hidden(node.coc_min, occlusion);
    let most = far_pixel_hidden(node.coc_max, occlusion);
    if least == most { return least; }
    if occlusion.visible > 1.0 && abs(most - least) <= FAR_DEEPER_NODE_RANGE { return far_pixel_hidden(edge_coc(node), occlusion); }
    return FAR_HIDDEN_UNKNOWN;
}

// Eclipsed bokeh. The front layer covers the far gather with one blended
// coverage, which dims the bokeh of a far source but keeps its shape. A lens
// cuts that bokeh: a ray that reaches the destination p from a far source at
// offset d of CoC b left the aperture at -d / b and crosses the depth of a
// near surface of CoC f at p - d * f / b, so the source is hidden exactly where
// the near map holds a surface of CoC f there. The surface's CoC is not known
// up front; a few fixed-point steps read it from the map. Hidden sources join
// the far sources that the far surface hides, and the gather that remains is
// normalised by the visible ones, so that the front coverage alone dims it.
//
// The near map holds, per texel of the frame and of its mips, the mean front
// occupancy, the mean CoC times occupancy, and the smallest and largest CoC of
// the occupied pixels (zero without any).

// Fixed-point steps of one ray search, and the relative CoC difference between
// a step and the surface it finds up to which they agree, and from which the
// ray passes that surface.
const ECLIPSE_STEPS: u32 = 3u;
const ECLIPSE_AGREE_FULL: f32 = 0.1;
const ECLIPSE_AGREE_NONE: f32 = 0.3;
// Largest ratio of the near CoC range of a pixel that is searched from its ends only.
const ECLIPSE_NARROW_RANGE: f32 = 1.25;
const ECLIPSE_MIN_OCCUPANCY: f32 = 1.0e-3;
// Largest size in pixels of the near map of a source node that one ray stands
// for, the same for a node of one colour, and the largest ratio of its CoCs.
const ECLIPSE_NODE_FOOTPRINT: f32 = 1.0;
const ECLIPSE_SMOOTH_FOOTPRINT: f32 = 2.0;
const ECLIPSE_NODE_COC_RANGE: f32 = 1.1;
// Near map texels across the reach of a pixel that are tested against it.
const NEAR_REACH_TEXELS: u32 = 6u;
// Part of the expected visible validity below which the eclipse is not shown, and from which it is shown whole.
const ECLIPSE_FOUND_FROM: f32 = 0.1;
const ECLIPSE_FOUND_FULL: f32 = 0.5;

// Smallest occupancy, smallest CoC where occupied and largest CoC of the near
// map over the pixel positions from `lower` to `upper`, widened by the
// bilinear filter. The last component is zero when the box is larger than a
// texel of the coarsest mip and the others are unknown.
fn near_map_range(lower: vec2<f32>, upper: vec2<f32>) -> vec4<f32> {
    let last = vec2<f32>(textureDimensions(near_map)) - vec2<f32>(1.0);
    let start = vec2<u32>(clamp(floor(lower), vec2<f32>(0.0), last));
    let end = vec2<u32>(clamp(ceil(upper), vec2<f32>(0.0), last));
    let level = ceil_log2(max(max(end.x - start.x, end.y - start.y), 1u));
    if level >= textureNumLevels(near_map) { return vec4<f32>(0.0); }
    let first = start >> vec2<u32>(level);
    let second = end >> vec2<u32>(level);
    var range = vec4<f32>(1.0, 1.0e9, 0.0, 1.0);
    for (var corner = 0u; corner < 4u; corner++) {
        let texel = select(first, second, vec2<bool>((corner & 1u) != 0u, (corner & 2u) != 0u));
        let value = textureLoad(near_map, texel, level);
        range.x = min(range.x, value.x);
        if value.w > 0.0 {
            range.y = min(range.y, value.z);
            range.z = max(range.z, value.w);
        }
    }
    return range;
}

// Smallest and largest CoC of the near surfaces that can eclipse far sources at
// the full-frame pixel `position`, or zero when none can. A pixel that every
// ray reaches through a near surface needs no search either: the front layer
// covers it whatever lies behind.
fn near_eclipse_range(position: vec2<u32>) -> vec2<f32> {
    let none = vec2<f32>(0.0);
    let tile_count = settings.frame.z * settings.frame.w;
    if !ECLIPSED || arrayLength(&near_search_radii) < tile_count * 3u { return none; }
    let largest = min(tile_radius(position.x, position.y, 0u), settings.radius.x);
    if largest <= FRONT_MIN_COC { return none; }
    let smallest = clamp(tile_radius(position.x, position.y, 2u * tile_count), FRONT_MIN_COC, largest);
    return near_reaching_range(vec2<f32>(position), vec2<f32>(smallest, largest));
}

// Smallest and largest CoC within `range` of the near surfaces whose blur
// reaches the full-frame pixel `center`, or zero without any or when they
// cover the whole reach.
fn near_reaching_range(center: vec2<f32>, range: vec2<f32>) -> vec2<f32> {
    let last = vec2<f32>(textureDimensions(near_map)) - vec2<f32>(1.0);
    let start = vec2<u32>(clamp(floor(center - vec2<f32>(range.y)), vec2<f32>(0.0), last));
    let end = vec2<u32>(clamp(ceil(center + vec2<f32>(range.y)), vec2<f32>(0.0), last));
    let side = max(end.x - start.x, end.y - start.y) + 1u;
    let level = ceil_log2(max((side + NEAR_REACH_TEXELS - 2u) / (NEAR_REACH_TEXELS - 1u), 1u));
    if level >= textureNumLevels(near_map) { return range; }
    let first = start >> vec2<u32>(level);
    let final_texel = end >> vec2<u32>(level);
    let texel_size = f32(1u << level);
    var found = vec2<f32>(1.0e9, 0.0);
    var occupancy = 1.0;
    for (var y = first.y; y <= final_texel.y; y++) {
        for (var x = first.x; x <= final_texel.x; x++) {
            let value = textureLoad(near_map, vec2<u32>(x, y), level);
            let lower = vec2<f32>(f32(x), f32(y)) * texel_size - vec2<f32>(0.5);
            let offset = max(max(lower - center, center - lower - vec2<f32>(texel_size)), vec2<f32>(0.0));
            // The bilinear filter widens the texels by a pixel.
            let distance = length(offset) - 1.0;
            if distance >= range.y { continue; }
            occupancy = min(occupancy, value.x);
            if value.w > max(distance, 0.0) {
                found = vec2<f32>(min(found.x, max(value.z, distance)), max(found.y, value.w));
            }
        }
    }
    if found.y <= 0.0 || occupancy >= 1.0 { return vec2<f32>(0.0); }
    let largest = min(found.y, range.y);
    return vec2<f32>(min(max(found.x, range.x), largest), largest);
}

// Part of the ray from `center` along `ray` (pixels per unit of CoC) that the
// near surface found from the CoC `start` hides, in mip `level` of the map.
fn near_eclipse_search(center: vec2<f32>, ray: vec2<f32>, start: f32, level: f32) -> f32 {
    let size = vec2<f32>(textureDimensions(near_map));
    var coc = start;
    for (var step = 1u; ; step++) {
        let value = textureSampleLevel(near_map, linear_sampler, (center + ray * coc) / size, level);
        if value.x <= ECLIPSE_MIN_OCCUPANCY { return 0.0; }
        let found = value.y / value.x;
        if step >= ECLIPSE_STEPS || found == coc {
            return value.x * (1.0 - smoothstep(ECLIPSE_AGREE_FULL, ECLIPSE_AGREE_NONE, abs(found - coc) / coc));
        }
        coc = found;
    }
    return 0.0;
}

// Part of a far source of CoC `coc` at `offset` from the full-frame pixel
// `destination` that the near surfaces of CoC `range` hide, in mip `level` of the map.
fn near_eclipse(destination: vec2<u32>, offset: vec2<f32>, coc: f32, range: vec2<f32>, level: f32) -> f32 {
    if !ECLIPSED || range.y <= 0.0 { return 0.0; }
    let center = vec2<f32>(destination) + vec2<f32>(0.5);
    // Lens effects draw sources from beyond the disc; no ray leaves the aperture.
    let ray = -offset / max(coc, length(offset));
    var hidden = near_eclipse_search(center, ray, range.y, level);
    if hidden >= 1.0 || range.x == range.y { return hidden; }
    hidden = max(hidden, near_eclipse_search(center, ray, range.x, level));
    if hidden >= 1.0 || range.y <= range.x * ECLIPSE_NARROW_RANGE { return hidden; }
    return max(hidden, near_eclipse_search(center, ray, sqrt(range.x * range.y), level));
}

// Part of every source of a far node that the near surfaces hide, or -1 when
// it differs within the node. One ray through the centre, filtered over the
// footprint of the node, stands for small nodes and for those of one colour.
fn near_eclipse_node(node: IntegralNode, index: u32, bounds: vec4<u32>, destination: vec2<u32>, range: vec2<f32>) -> f32 {
    if !ECLIPSED || range.y <= 0.0 { return 0.0; }
    let center = vec2<f32>(destination);
    let radius = Interval(max(node.coc_min, GATHER_MIN_COC), max(node.coc_max, GATHER_MIN_COC));
    let ray_x = ratio_interval(Interval(f32(destination.x) - f32(bounds.z - 1u), f32(destination.x) - f32(bounds.x)), radius);
    let ray_y = ratio_interval(Interval(f32(destination.y) - f32(bounds.w - 1u), f32(destination.y) - f32(bounds.y)), radius);
    let first = vec2<f32>(ray_x.lo, ray_y.lo);
    let last = vec2<f32>(ray_x.hi, ray_y.hi);
    // `near_eclipse` shortens rays to the aperture, by at most the longest one.
    let shortest = range.x / max(length(max(abs(first), abs(last))), 1.0);
    let lower = min(first * shortest, first * range.y);
    let upper = max(last * shortest, last * range.y);
    let surface = near_map_range(center + lower, center + upper);
    if surface.w <= 0.0 { return -1.0; }
    if surface.z <= 0.0 { return 0.0; }
    if surface.x >= 1.0 && surface.z <= surface.y * (1.0 + ECLIPSE_AGREE_FULL) { return 1.0; }
    if radius.hi > radius.lo * ECLIPSE_NODE_COC_RANGE { return -1.0; }
    let footprint = node_side(node) * range.y / radius.lo;
    if footprint > ECLIPSE_NODE_FOOTPRINT && (footprint > ECLIPSE_SMOOTH_FOOTPRINT || !is_smooth_far(node, index)) { return -1.0; }
    let middle = 0.5 * vec2<f32>(bounds.xy + bounds.zw - vec2<u32>(1u));
    return near_eclipse(destination, middle - center, 0.5 * (radius.lo + radius.hi), range, max(log2(footprint) - 1.0, 0.0));
}

// Whether the pixels of a far node are valid and have nearly one colour, in a
// frame whose trees carry deviations. Black nodes are not, as in `is_edge_disk`.
fn is_smooth_far(node: IntegralNode, index: u32) -> bool {
    // The far tree may hold more: the CPU appends its rising sums.
    if STREAMED || arrayLength(&near_nodes) <= tree_length() { return false; }
    if node.occupied_area < EDGE_MIN_VALID * node_side(node) * node_side(node) { return false; }
    let color = node.weighted_premul.xyz;
    return node_deviation(index, false) < EDGE_MAX_VARIATION * max(max(color.x, color.y), color.z);
}

// Hidden fraction of a far source hidden in part by a far and by a near
// surface, or FAR_HIDDEN_UNKNOWN when one of them is unknown. Of the near one that is any negative number.
fn combine_hidden(far: f32, near: f32) -> f32 {
    if far >= 1.0 || near >= 1.0 { return 1.0; }
    if far <= FAR_HIDDEN_UNKNOWN || near < 0.0 { return FAR_HIDDEN_UNKNOWN; }
    return 1.0 - (1.0 - far) * (1.0 - near);
}

// Hidden fraction of one far source of CoC `coc` at `offset` from `destination`,
// and that of the far surface alone.
fn far_source_hidden(destination: vec2<u32>, offset: vec2<f32>, coc: f32, occlusion: FarOcclusion) -> vec2<f32> {
    let far = far_pixel_hidden(coc, occlusion);
    if !ECLIPSED || far >= 1.0 { return vec2<f32>(far); }
    return vec2<f32>(combine_hidden(far, near_eclipse(destination, offset, coc, occlusion.eclipse, 0.0)), far);
}

// Distances from `destination` to the nearest and farthest pixel centre of a
// node whose bounds are in full-frame coordinates.
fn node_distance_range(bounds: vec4<u32>, destination: vec2<u32>) -> vec2<f32> {
    let lower = vec2<f32>(bounds.xy) - vec2<f32>(destination);
    let upper = vec2<f32>(bounds.zw - vec2<u32>(1u)) - vec2<f32>(destination);
    let closest = max(max(lower, vec2<f32>(0.0)), -upper);
    let farthest = max(abs(lower), abs(upper));
    return vec2<f32>(length(closest), length(farthest));
}

// Leaf pixels of the far tree are visited at their parent; a one-pixel frame
// has no node and its single pixel is the only leaf.
fn far_tree_is_single_pixel(extent: vec2<u32>) -> bool {
    return all(extent == vec2<u32>(1u));
}

// Sums of the hidden far sources: `premul` and per-channel `valid`, and with
// ECLIPSED in `far` the alpha validity that the far surfaces hide alone.
struct FarWalk {
    far: f32,
    premul: vec4<f32>,
    valid: vec4<f32>,
};

// What a walk of the far tree does at one node: add `sums` and skip its
// subtree, or visit its leaf children and descend.
struct FarStep {
    descend: bool,
    // Fractions of every leaf child that any surface and that the far surface
    // alone hides. The first is FAR_HIDDEN_UNKNOWN when the leaves differ.
    leaf_hidden: f32,
    leaf_far: f32,
    sums: FarWalk,
};

fn far_walk_empty() -> FarWalk {
    return FarWalk(0.0, vec4<f32>(0.0), vec4<f32>(0.0));
}

fn far_walk_add(a: FarWalk, b: FarWalk) -> FarWalk {
    return FarWalk(a.far + b.far, a.premul + b.premul, a.valid + b.valid);
}

// Sums the far sources around `destination` that `occlusion` hides, each
// channel with its own aperture weights. Walks of the far tree are stackless
// preorder walks: a private stack would cost every pixel of the gather
// occupancy. `origin` and `extent` place the bound far tree and textures in
// full-frame coordinates.
fn far_walk(destination: vec2<u32>, occlusion: FarOcclusion, origin: vec2<u32>, extent: vec2<u32>) -> FarWalk {
    var sums = far_walk_empty();
    if any(extent == vec2<u32>(0u)) { return sums; }
    if far_tree_is_single_pixel(extent) { return far_leaf_hidden(vec2<u32>(0u), vec2<f32>(FAR_HIDDEN_UNKNOWN), destination, occlusion, origin); }
    let count = tree_length();
    let clear = far_clear_coc(occlusion);
    let blocks = !ECLIPSED && !STREAMED;
    let axial = !PLAIN_CIRCLE && (lens_flags() & GLOBAL_AXIAL_ABERRATION) != 0u;
    var reference = 0u;
    while reference < count {
        let node = load_node(reference, false);
        if !ECLIPSED && node.coc_max <= clear {
            reference = node.subtree_end;
            continue;
        }
        let step = far_hidden_step(node, reference, node.bounds + vec4<u32>(origin, origin), destination, occlusion);
        if !step.descend {
            sums = far_walk_add(sums, step.sums);
            reference = node.subtree_end;
            continue;
        }
        if blocks && is_quad(node) {
            let quad = load_quad(node, destination, false);
            let hidden = far_quad_hidden(quad.coc, occlusion);
            if axial {
                if any(hidden != vec4<f32>(0.0)) {
                    let weights = quad_channel_weights(quad, -1.0, destination, CHANNEL_MASK);
                    let shares = mat4x4<f32>(weights[0] * hidden, weights[1] * hidden, weights[2] * hidden, weights[3] * hidden);
                    if any(shares[0] + shares[1] + shares[2] + shares[3] != vec4<f32>(0.0)) {
                        sums.premul += quad_color_channels(node, mat4x4<f32>(
                            shares[0] * quad.inverse_valid, shares[1] * quad.inverse_valid, shares[2] * quad.inverse_valid, shares[3] * quad.inverse_valid,
                        ), false);
                        let one = vec4<f32>(1.0);
                        sums.valid += vec4<f32>(dot(shares[0], one), dot(shares[1], one), dot(shares[2], one), dot(shares[3], one));
                    }
                }
                reference += 1u;
                continue;
            }
            let weights = quad_disk_weights(quad, quad_lens(quad, quad.coc, -1.0, destination), 1.0, vec2<f32>(0.0), -1.0) * hidden;
            if any(weights != vec4<f32>(0.0)) {
                sums.premul += quad_color(node, weights * quad.inverse_valid, false);
                sums.valid += vec4<f32>(dot(weights, vec4<f32>(1.0)));
            }
            reference += 1u;
            continue;
        }
        for (var child = 0u; child < 4u; child++) {
            if has_leaf(node, child) {
                sums = far_walk_add(sums, far_leaf_hidden(leaf_position(node, child), vec2<f32>(step.leaf_hidden, step.leaf_far), destination, occlusion, origin));
            }
        }
        reference += 1u;
    }
    return sums;
}

// Adds the part `filled` of the lens at the place `bin` to the bins `fill`.
fn far_fill_add(fill: ptr<function, array<f32, FAR_FILL_BINS>>, bin: f32, filled: f32) {
    let lower = min(u32(bin), FAR_FILL_BINS - 2u);
    let above = bin - f32(lower);
    (*fill)[lower] += filled * (1.0 - above);
    (*fill)[lower + 1u] += filled * above;
}

// The two neighbouring bins that sources are added to until one falls outside them. The bins are an array that is
// addressed at run time, which a GPU keeps in slow memory, while neighbouring sources mostly share theirs.
struct FillShare {
    lower: u32,
    first: f32,
    second: f32,
};

// Adds what `share` holds to the bins `fill`.
fn far_fill_flush(fill: ptr<function, array<f32, FAR_FILL_BINS>>, share: FillShare) {
    (*fill)[share.lower] += share.first;
    (*fill)[share.lower + 1u] += share.second;
}

// `far_fill_add` by way of `share`.
fn far_fill_share(fill: ptr<function, array<f32, FAR_FILL_BINS>>, share: ptr<function, FillShare>, bin: f32, filled: f32) {
    let lower = min(u32(bin), FAR_FILL_BINS - 2u);
    let above = bin - f32(lower);
    if lower != (*share).lower {
        far_fill_flush(fill, *share);
        *share = FillShare(lower, 0.0, 0.0);
    }
    (*share).first += filled * (1.0 - above);
    (*share).second += filled * above;
}

// Part of the lens that a far source of CoC `coc` at `distance` from the pixel
// fills, both measured where the plain disc is round, per pixel of its validity.
fn far_leaf_fill(coc: f32, distance: f32, scale: vec2<f32>) -> f32 {
    return clamp(coc - distance + 0.5, 0.0, 1.0) * scale.x * scale.y / (PI * coc * coc);
}

// Part of the lens that the pixel's own far surface fills, `local` in the bound
// textures, when it is in focus. Such a surface fills the lens at its own pixels
// and nowhere else. The gather and the trees leave it out, yet it hides what lies
// behind it: under a blurred foreground the background showed through it.
fn far_focus_fill(local: vec2<f32>, extent: vec2<u32>) -> f32 {
    if any(local < vec2<f32>(0.0)) || any(local >= vec2<f32>(extent)) { return 0.0; }
    let pixel = load_integral_pixel(vec2<u32>(local), false);
    if pixel.valid <= 0.0 || pixel.coc > GATHER_MIN_COC { return 0.0; }
    return pixel.valid * far_leaf_fill(GATHER_MIN_COC, 0.0, vec2<f32>(1.0));
}

// Part of the lens at `destination` that the far sources fill, in bins of their
// CoC; see FAR_FILL_BINS. Every aperture is taken for its plain disc.
fn far_fill(destination: vec2<u32>, origin: vec2<u32>, extent: vec2<u32>) -> array<f32, FAR_FILL_BINS> {
    var fill = array<f32, FAR_FILL_BINS>();
    if any(extent == vec2<u32>(0u)) { return fill; }
    let scale = pixel_aspect_scale();
    let center = vec2<f32>(destination) - vec2<f32>(origin);
    fill[0] = far_focus_fill(center, extent);
    if far_tree_is_single_pixel(extent) {
        let pixel = load_integral_pixel(vec2<u32>(0u), false);
        if pixel.valid > 0.0 && pixel.coc > GATHER_MIN_COC {
            far_fill_add(&fill, far_fill_bin(pixel.coc), pixel.valid * far_leaf_fill(pixel.coc, length(center * scale), scale));
        }
        return fill;
    }
    var share = FillShare(0u, 0.0, 0.0);
    far_fill_range(destination, center, 0u, tree_length(), &fill, &share);
    far_fill_flush(&fill, share);
    return fill;
}

// `far_fill` for the nodes from `first` up to `end` around `center` in the bound textures, which is the full-frame pixel
// `destination`. `share` keeps the last sources.
fn far_fill_range(destination: vec2<u32>, center: vec2<f32>, first: u32, end: u32, fill: ptr<function, array<f32, FAR_FILL_BINS>>, share: ptr<function, FillShare>) {
    let scale = pixel_aspect_scale();
    var reference = first;
    while reference < end {
        let node = load_node(reference, false);
        let lower = (vec2<f32>(node.bounds.xy) - center) * scale;
        let upper = (vec2<f32>(node.bounds.zw - vec2<u32>(1u)) - center) * scale;
        let closest = length(max(max(lower, vec2<f32>(0.0)), -upper));
        if node.weighted_valid <= 0.0 || closest >= node.coc_max + 0.5 {
            reference = node.subtree_end;
            continue;
        }
        if node.coc_max <= node.coc_min * FAR_FILL_NODE_RATIO {
            let coc = edge_coc(node);
            var cover = 0.0;
            if length(max(abs(lower), abs(upper))) <= node.coc_min - 0.5 {
                cover = 1.0;
            } else if coc >= FAR_FILL_RIM_SIDES * max(upper.x - lower.x, upper.y - lower.y) + FAR_FILL_RIM_SIDES {
                // The rim of the disc across the four quarters of a small node.
                let size = upper - lower + scale;
                let rim = 4.0 / (size.x + size.y);
                let first = lower - 0.5 * scale + 0.25 * size;
                let last = first + 0.5 * size;
                let distances = vec4<f32>(length(first), length(vec2<f32>(last.x, first.y)), length(vec2<f32>(first.x, last.y)), length(last));
                cover = dot(clamp((vec4<f32>(coc) - distances) * rim + 0.5, vec4<f32>(0.0), vec4<f32>(1.0)), vec4<f32>(0.25));
            } else {
                cover = -1.0;
            }
            if cover >= 0.0 {
                far_fill_share(fill, share, far_fill_bin(coc), node.weighted_valid * cover * scale.x * scale.y / PI);
                reference = node.subtree_end;
                continue;
            }
        }
        if !STREAMED && node.leaves == QUAD_LEAVES {
            // Four pixels at once, as in the walks of a disc.
            let quad = load_quad(node, destination, false);
            let x = quad.dx * scale.x;
            let y = quad.dy * scale.y;
            let reach = clamp(quad.coc - sqrt(x * x + y * y) + 0.5, vec4<f32>(0.0), vec4<f32>(1.0));
            let usable = (quad.valid > vec4<f32>(0.0)) & (quad.coc > vec4<f32>(GATHER_MIN_COC)) & (reach > vec4<f32>(0.0));
            if any(usable) {
                let coc = max(quad.coc, vec4<f32>(GATHER_MIN_COC));
                let filled = select(vec4<f32>(0.0), quad.valid * reach * scale.x * scale.y / (PI * coc * coc), usable);
                let bins = clamp(log2(coc / GATHER_MIN_COC) * FAR_FILL_BINS_PER_OCTAVE, vec4<f32>(0.0), vec4<f32>(f32(FAR_FILL_BINS - 1u)));
                let lower = min(vec4<u32>(bins), vec4<u32>(FAR_FILL_BINS - 2u));
                if all(lower == vec4<u32>(lower.x)) {
                    let above = dot(filled, bins - vec4<f32>(lower));
                    if lower.x != (*share).lower {
                        far_fill_flush(fill, *share);
                        *share = FillShare(lower.x, 0.0, 0.0);
                    }
                    (*share).first += dot(filled, vec4<f32>(1.0)) - above;
                    (*share).second += above;
                } else {
                    for (var pixel = 0u; pixel < 4u; pixel++) { far_fill_share(fill, share, bins[pixel], filled[pixel]); }
                }
            }
            reference += 1u;
            continue;
        }
        for (var child = 0u; child < 4u; child++) {
            if !has_leaf(node, child) { continue; }
            let local = leaf_position(node, child);
            let pixel = load_integral_pixel(local, false);
            if pixel.valid > 0.0 && pixel.coc > GATHER_MIN_COC {
                far_fill_share(fill, share, far_fill_bin(pixel.coc), pixel.valid * far_leaf_fill(pixel.coc, length((vec2<f32>(local) - center) * scale), scale));
            }
        }
        reference += 1u;
    }
}

// The far gather of a disc, whole and in the bins of FAR_FILL_BINS: the weighted colours, and the weights in the
// gather (x) and in the fill (y), which cat's eye does not clip.
struct FarBins {
    premul: array<vec4<f32>, FAR_FILL_BINS>,
    weight: array<vec2<f32>, FAR_FILL_BINS>,
    whole_premul: vec4<f32>,
    whole_valid: f32,
};

// What sources add to the bin `lower` and the next, until one falls outside them, see `FillShare`: their sums, and
// the parts of them for the next bin. Kept this way, the whole gather has no rounding from the bins.
struct BinShare {
    lower: u32,
    premul: vec4<f32>,
    premul_above: vec4<f32>,
    weight: vec2<f32>,
    weight_above: vec2<f32>,
};

// Adds what `share` holds to `bins`.
fn far_bins_flush(bins: ptr<function, FarBins>, share: BinShare) {
    (*bins).premul[share.lower] += share.premul - share.premul_above;
    (*bins).premul[share.lower + 1u] += share.premul_above;
    (*bins).weight[share.lower] += share.weight - share.weight_above;
    (*bins).weight[share.lower + 1u] += share.weight_above;
    (*bins).whole_premul += share.premul;
    (*bins).whole_valid += share.weight.x;
}

// Moves `share` to the bins `lower` and the next.
fn far_bins_move(bins: ptr<function, FarBins>, share: ptr<function, BinShare>, lower: u32) {
    if lower == (*share).lower { return; }
    far_bins_flush(bins, *share);
    *share = BinShare(lower, vec4<f32>(0.0), vec4<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0));
}

// Adds a source at the place `bin` with the weighted colour `premul`.
fn far_bins_add(bins: ptr<function, FarBins>, share: ptr<function, BinShare>, bin: f32, premul: vec4<f32>, weight: vec2<f32>) {
    let lower = min(u32(bin), FAR_FILL_BINS - 2u);
    far_bins_move(bins, share, lower);
    let above = bin - f32(lower);
    (*share).premul += premul;
    (*share).premul_above += premul * above;
    (*share).weight += weight;
    (*share).weight_above += weight * above;
}

// Whether the far occlusion pass gathers with `far_disc_bins`: for a plain disc, also one of squeezed pixels or one that
// cat's eye clips.
fn fuses_far() -> bool {
    return FUSED_FAR && !ECLIPSED && !STREAMED && (PLAIN_CIRCLE
        || ((lens_flags() & (GLOBAL_SIMPLE_DISC | GLOBAL_AXIAL_ABERRATION)) == GLOBAL_SIMPLE_DISC
            && ((lens_flags() & GLOBAL_USE_NON_UNIFORM) == 0u || has_only_catseye())));
}

// Largest product of the relative range of the CoCs of a far node and the relative deviation of its colour, for which
// its colour goes to the bins at the mean CoC. It keeps a colour that follows the depth out of the wrong bin.
const FAR_BIN_NODE_VARIATION: f32 = 0.03;
// That product where the pixels are squeezed: with the one above single pixels were off by up to 2 brightness steps.
const FAR_BIN_SQUEEZED_VARIATION: f32 = 0.01;

// Whether the colour of the far node `index` can go to the bins as a whole.
fn shares_far_bin(node: IntegralNode, index: u32) -> bool {
    let range = node.coc_max - node.coc_min;
    let largest = select(FAR_BIN_NODE_VARIATION, FAR_BIN_SQUEEZED_VARIATION, any(pixel_aspect_scale() != vec2<f32>(1.0))) * node.coc_min;
    if range <= largest { return true; }
    if arrayLength(&far_nodes) <= tree_length() { return false; }
    let color = node.weighted_premul.xyz;
    return range * node_deviation(index, false) <= largest * max(max(color.x, color.y), color.z);
}

// `integrate_disk`, `far_fill` and `far_walk` of the far layer in one walk of the whole frame, for the discs of
// `fuses_far`. The part of the lens that a source fills is its weight in the gather over PI, before cat's eye clips
// it. The hidden fraction of a source runs linearly between the bins, so the sources can be shared between them as
// the fill is, and once the bin that fills the lens is known the sums of the bins give the visible sources exactly.
// The fill takes larger nodes than the gather, as it has no colour to vary, and then skips to the end of their subtree.
fn far_disc_bins(destination: vec2<u32>, bins: ptr<function, FarBins>) {
    var share = BinShare(0u, vec4<f32>(0.0), vec4<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0));
    far_disc_range(destination, 0u, tree_length(), 0u, bins, &share);
    far_bins_flush(bins, share);
}

// `far_disc_bins` for the nodes from `first` up to `end`, of which `share` keeps the last sources. The fill has those
// before `fill_from` already.
fn far_disc_range(destination: vec2<u32>, first: u32, end: u32, fill_from: u32, bins: ptr<function, FarBins>, share: ptr<function, BinShare>) {
    let center = vec2<f32>(destination);
    let scale = pixel_aspect_scale();
    var reference = first;
    var fill_skip_end = fill_from;
    while reference < end {
        let node = load_node(reference, false);
        let lower = (vec2<f32>(node.bounds.xy) - center) * scale;
        let upper = (vec2<f32>(node.bounds.zw - vec2<u32>(1u)) - center) * scale;
        let closest = max(max(lower, vec2<f32>(0.0)), -upper);
        let outer = node.coc_max + 0.5;
        if node.weighted_valid <= 0.0 || dot(closest, closest) >= outer * outer {
            reference = node.subtree_end;
            continue;
        }
        var fill_active = reference >= fill_skip_end;
        if node.coc_max <= node.coc_min * FAR_FILL_NODE_RATIO {
            let coc = edge_coc(node);
            let farthest = max(abs(lower), abs(upper));
            let inner = max(node.coc_min - 0.5, 0.0);
            let inside = dot(farthest, farthest) <= inner * inner;
            let size = upper - lower + scale;
            // Weight of the node in the gather and in the fill, or -1 where its pixels have to be asked.
            var weight = -1.0;
            var filled = select(-1.0, 1.0, inside);
            if inside {
                if shares_far_bin(node, reference) {
                    weight = 1.0;
                    if !PLAIN_CIRCLE {
                        let opacity = lens_bounds(node.bounds, destination, node.coc_min, node.coc_max, -1.0).opacity;
                        weight = select(f32(opacity), -1.0, opacity == 2u);
                    }
                }
            } else if coc >= FAR_FILL_RIM_SIDES * max(upper.x - lower.x, upper.y - lower.y) + FAR_FILL_RIM_SIDES {
                // The rim of the disc across the four quarters of a small node, in the order of `edge_blocks`.
                let first = lower - 0.5 * scale + 0.25 * size;
                let last = first + 0.5 * size;
                let x = vec4<f32>(first.x, last.x, last.x, first.x);
                let y = vec4<f32>(last.y, last.y, first.y, first.y);
                let kernel = clamp((vec4<f32>(coc) - sqrt(x * x + y * y)) * (4.0 / (size.x + size.y)) + 0.5, vec4<f32>(0.0), vec4<f32>(1.0));
                filled = dot(kernel, vec4<f32>(0.25));
                if PLAIN_CIRCLE && is_edge_disk(node, reference, false) { weight = filled; }
            }
            if !PLAIN_CIRCLE && weight < 0.0 && is_edge_disk(node, reference, false) {
                let blocks = edge_blocks(node, coc, -1.0, destination);
                weight = edge_weight(blocks, coc, vec2<f32>(0.0), node_side(node));
            }
            filled = select(0.0, filled, fill_active);
            if weight >= 0.0 || filled > 0.0 {
                far_bins_add(bins, share, far_fill_bin(coc), node.weighted_premul * max(weight, 0.0), node.weighted_valid * vec2<f32>(max(weight, 0.0), max(filled, 0.0)));
            }
            if filled >= 0.0 && fill_active {
                fill_skip_end = node.subtree_end;
                fill_active = false;
            }
            if weight >= 0.0 {
                reference = node.subtree_end;
                continue;
            }
        }
        if node.leaves == QUAD_LEAVES {
            let quad = load_quad(node, destination, false);
            let block = quad_lens(quad, quad.coc, -1.0, destination);
            let plain = quad_disk_weights(quad, QuadLens(quad.dx, quad.dy, vec4<f32>(1.0)), 1.0, vec2<f32>(0.0), -1.0);
            if any(plain > vec4<f32>(0.0)) {
                let clipped = plain * block.opacity;
                let filled = select(vec4<f32>(0.0), plain, fill_active);
                let coc = max(quad.coc, vec4<f32>(GATHER_MIN_COC));
                let places = clamp(log2(coc / GATHER_MIN_COC) * FAR_FILL_BINS_PER_OCTAVE, vec4<f32>(0.0), vec4<f32>(f32(FAR_FILL_BINS - 1u)));
                let uv = quad_uv(node);
                let factor = clipped * quad.inverse_valid;
                let red = textureGather(0, far_color, linear_sampler, uv) * factor;
                let green = textureGather(1, far_color, linear_sampler, uv) * factor;
                let blue = textureGather(2, far_color, linear_sampler, uv) * factor;
                let alpha = textureGather(3, far_color, linear_sampler, uv) * factor;
                let lowers = min(vec4<u32>(places), vec4<u32>(FAR_FILL_BINS - 2u));
                if all(lowers == vec4<u32>(lowers.x)) {
                    far_bins_move(bins, share, lowers.x);
                    let above = places - vec4<f32>(lowers);
                    (*share).premul += vec4<f32>(dot(red, vec4<f32>(1.0)), dot(green, vec4<f32>(1.0)), dot(blue, vec4<f32>(1.0)), dot(alpha, vec4<f32>(1.0)));
                    (*share).premul_above += vec4<f32>(dot(red, above), dot(green, above), dot(blue, above), dot(alpha, above));
                    (*share).weight += vec2<f32>(dot(clipped, vec4<f32>(1.0)), dot(filled, vec4<f32>(1.0)));
                    (*share).weight_above += vec2<f32>(dot(clipped, above), dot(filled, above));
                } else {
                    for (var pixel = 0u; pixel < 4u; pixel++) {
                        if plain[pixel] <= 0.0 { continue; }
                        far_bins_add(bins, share, places[pixel], vec4<f32>(red[pixel], green[pixel], blue[pixel], alpha[pixel]), vec2<f32>(clipped[pixel], filled[pixel]));
                    }
                }
            }
            reference += 1u;
            continue;
        }
        for (var child = 0u; child < 4u; child++) {
            if !has_leaf(node, child) { continue; }
            let local = leaf_position(node, child);
            let pixel = load_leaf_meta(local, false);
            if pixel.valid <= 0.0 || pixel.coc <= GATHER_MIN_COC { continue; }
            let offset = vec2<f32>(local) - center;
            let plain = clamp(pixel.coc - length(offset * scale) + 0.5, 0.0, 1.0) / (pixel.coc * pixel.coc) * pixel.valid;
            if plain <= 0.0 { continue; }
            let weight = aperture_weight(destination, offset, -pixel.coc, 1.0).x * pixel.valid;
            far_bins_add(bins, share, far_fill_bin(pixel.coc), load_leaf_color(local, false) * pixel.premul * weight, vec2<f32>(weight, select(0.0, plain, fill_active)));
        }
        reference += 1u;
    }
}

// Whether the far occlusion pass gathers with `far_moved_bins`: for a round lens with astigmatism, also with cat's eye.
// With spherical aberration one walk gained nothing at common apertures: weighing the sources costs more than walking.
fn fuses_far_moved() -> bool {
    return FUSED_FAR && !ECLIPSED && !STREAMED && has_astigmatism() && !has_spherical() && !has_barndoors()
        && (lens_flags() & (GLOBAL_SIMPLE_DISC | GLOBAL_AXIAL_ABERRATION)) == GLOBAL_SIMPLE_DISC;
}

// Largest share of its distance by which the astigmatic warp moves a source in the frame rectangle from `low` to `high`,
// see `astigmatic_reach`.
fn astigmatic_share(low: vec2<f32>, high: vec2<f32>) -> f32 {
    var screen = max(abs(low - lens.center), abs(high - lens.center)) / screen_normalizer();
    if lens.astigmatism_gamma != 1.0 { screen = pow(screen, vec2<f32>(1.0 / lens.astigmatism_gamma)); }
    return ASTIGMATIC_WARP * abs(lens.astigmatism_amount) * length(screen);
}

// `far_disc_bins` for the lenses of `fuses_far_moved`. The fill takes every aperture for its plain disc, while the gather
// finds its sources where the astigmatism moved them. So each of them skips the nodes it is done with on its own, and a
// node is left once both are.
fn far_moved_bins(destination: vec2<u32>, bins: ptr<function, FarBins>) {
    let center = vec2<f32>(destination);
    let scale = pixel_aspect_scale();
    let corner = vec2<f32>(lens.full_region.xy);
    let bounded = lens.astigmatism_gamma > 0.0 && all(screen_normalizer() != vec2<f32>(0.0));
    let clips = has_catseye();
    var share = BinShare(0u, vec4<f32>(0.0), vec4<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0));
    let count = tree_length();
    var reference = 0u;
    var gather_skip_end = 0u;
    var fill_skip_end = 0u;
    while reference < count {
        let node = load_node(reference, false);
        if node.weighted_valid <= 0.0 {
            reference = node.subtree_end;
            continue;
        }
        let last_pixel = vec2<f32>(node.bounds.zw - vec2<u32>(1u));
        let lower = (vec2<f32>(node.bounds.xy) - center) * scale;
        let upper = (last_pixel - center) * scale;
        let nearest = max(max(lower, vec2<f32>(0.0)), -upper);
        let closest = dot(nearest, nearest);
        let outer = node.coc_max + 0.5;
        let beyond = closest >= outer * outer;
        // How far the warp can move the node at most settles most nodes without the boxes of `lens_bounds`.
        var moved = 1.0;
        if bounded { moved = 1.0001 * astigmatic_share(corner + vec2<f32>(node.bounds.xy), corner + last_pixel); }
        let kept = max(1.0 - moved, 0.0);
        if closest * kept * kept >= outer * outer {
            reference = node.subtree_end;
            continue;
        }
        let gather_active = reference >= gather_skip_end;
        let fill_active = reference >= fill_skip_end;
        let narrow = node.coc_max <= node.coc_min * FAR_FILL_NODE_RATIO;
        let coc = edge_coc(node);
        let corners = max(abs(lower), abs(upper));
        let farthest = dot(corners, corners);
        let inner = max(node.coc_min - 0.5, 0.0);
        // Weight of the node in the gather and in the fill, or -1 where its pixels have to be asked.
        var weight = select(0.0, -1.0, gather_active);
        var filled = select(0.0, -1.0, fill_active && !beyond);
        if filled < 0.0 && narrow {
            let size = upper - lower + scale;
            if farthest <= inner * inner {
                filled = 1.0;
            } else if coc >= FAR_FILL_RIM_SIDES * max(upper.x - lower.x, upper.y - lower.y) + FAR_FILL_RIM_SIDES {
                // The rim of the disc across the four quarters of a small node, from the size on that `far_fill` asks for.
                let first = lower - 0.5 * scale + 0.25 * size;
                let last = first + 0.5 * size;
                let x = vec4<f32>(first.x, last.x, last.x, first.x);
                let y = vec4<f32>(last.y, last.y, first.y, first.y);
                let kernel = clamp((vec4<f32>(coc) - sqrt(x * x + y * y)) * (4.0 / (size.x + size.y)) + 0.5, vec4<f32>(0.0), vec4<f32>(1.0));
                filled = dot(kernel, vec4<f32>(0.25));
            }
        }
        if gather_active {
            if bounded && !clips && farthest * (1.0 + moved) * (1.0 + moved) <= inner * inner {
                if narrow && shares_far_bin(node, reference) { weight = 1.0; }
            } else {
                let classification = aperture_node_class_for(node.bounds, destination, node.coc_min, node.coc_max, -1.0, 1.0, CHANNEL_MASK, 1.0);
                if classification.empty_mask == CHANNEL_MASK {
                    weight = 0.0;
                } else if classification.accept_mask == CHANNEL_MASK {
                    if narrow && shares_far_bin(node, reference) { weight = classification.coefficient.x; }
                } else if narrow && is_edge_disk(node, reference, false) {
                    let blocks = edge_blocks(node, coc, -1.0, destination);
                    if are_compact(blocks, node_side(node)) { weight = edge_weight(blocks, coc, vec2<f32>(0.0), node_side(node)); }
                }
            }
        }
        if weight > 0.0 || filled > 0.0 {
            far_bins_add(bins, &share, far_fill_bin(coc), node.weighted_premul * max(weight, 0.0), node.weighted_valid * vec2<f32>(max(weight, 0.0), max(filled, 0.0)));
        }
        let asks_gather = weight < 0.0;
        let asks_fill = filled < 0.0;
        if !asks_gather && !asks_fill {
            reference = node.subtree_end;
            continue;
        }
        if !asks_gather && gather_active { gather_skip_end = node.subtree_end; }
        if !asks_fill && fill_active { fill_skip_end = node.subtree_end; }
        reference += 1u;
        if node.leaves == QUAD_LEAVES {
            let quad = load_quad(node, destination, false);
            var fills = vec4<f32>(0.0);
            if asks_fill { fills = quad_disk_weights(quad, QuadLens(quad.dx, quad.dy, vec4<f32>(1.0)), 1.0, vec2<f32>(0.0), -1.0); }
            var weights = vec4<f32>(0.0);
            if asks_gather { weights = quad_disk_weights(quad, quad_lens(quad, quad.coc, -1.0, destination), 1.0, vec2<f32>(0.0), -1.0); }
            let any_weight = any(weights > vec4<f32>(0.0));
            if !any_weight && !any(fills > vec4<f32>(0.0)) { continue; }
            var red = vec4<f32>(0.0);
            var green = red;
            var blue = red;
            var alpha = red;
            if any_weight {
                let uv = quad_uv(node);
                let factor = weights * quad.inverse_valid;
                red = textureGather(0, far_color, linear_sampler, uv) * factor;
                green = textureGather(1, far_color, linear_sampler, uv) * factor;
                blue = textureGather(2, far_color, linear_sampler, uv) * factor;
                alpha = textureGather(3, far_color, linear_sampler, uv) * factor;
            }
            let places = clamp(log2(max(quad.coc, vec4<f32>(GATHER_MIN_COC)) / GATHER_MIN_COC) * FAR_FILL_BINS_PER_OCTAVE, vec4<f32>(0.0), vec4<f32>(f32(FAR_FILL_BINS - 1u)));
            let lowers = min(vec4<u32>(places), vec4<u32>(FAR_FILL_BINS - 2u));
            if all(lowers == vec4<u32>(lowers.x)) {
                far_bins_move(bins, &share, lowers.x);
                let one = vec4<f32>(1.0);
                let above = places - vec4<f32>(lowers);
                share.premul += vec4<f32>(dot(red, one), dot(green, one), dot(blue, one), dot(alpha, one));
                share.premul_above += vec4<f32>(dot(red, above), dot(green, above), dot(blue, above), dot(alpha, above));
                share.weight += vec2<f32>(dot(weights, one), dot(fills, one));
                share.weight_above += vec2<f32>(dot(weights, above), dot(fills, above));
            } else {
                for (var pixel = 0u; pixel < 4u; pixel++) {
                    if weights[pixel] <= 0.0 && fills[pixel] <= 0.0 { continue; }
                    far_bins_add(bins, &share, places[pixel], vec4<f32>(red[pixel], green[pixel], blue[pixel], alpha[pixel]), vec2<f32>(weights[pixel], fills[pixel]));
                }
            }
            continue;
        }
        for (var child = 0u; child < 4u; child++) {
            if !has_leaf(node, child) { continue; }
            let local = leaf_position(node, child);
            let pixel = load_leaf_meta(local, false);
            if pixel.valid <= 0.0 || pixel.coc <= GATHER_MIN_COC { continue; }
            let offset = vec2<f32>(local) - center;
            let fills = select(0.0, clamp(pixel.coc - length(offset * scale) + 0.5, 0.0, 1.0) / (pixel.coc * pixel.coc) * pixel.valid, asks_fill);
            let part = select(0.0, aperture_weight(destination, offset, -pixel.coc, 1.0).x * pixel.valid, asks_gather);
            if part <= 0.0 && fills <= 0.0 { continue; }
            far_bins_add(bins, &share, far_fill_bin(pixel.coc), load_leaf_color(local, false) * pixel.premul * part, vec2<f32>(part, fills));
        }
    }
    far_bins_flush(bins, share);
}

// The fraction `far` that the far surface hides, or zero where it is unknown.
fn known_far(far: f32) -> f32 { return select(far, 0.0, far <= FAR_HIDDEN_UNKNOWN); }

// Hidden step of a far node: nodes that hide nothing or lie outside the
// gather are skipped, nodes that every channel accepts with one hidden
// fraction add their weighted sums, others descend to exact leaves.
fn far_hidden_step(node: IntegralNode, index: u32, bounds: vec4<u32>, destination: vec2<u32>, occlusion: FarOcclusion) -> FarStep {
    var step = FarStep(false, FAR_HIDDEN_UNKNOWN, FAR_HIDDEN_UNKNOWN, far_walk_empty());
    // The disc test of a plain circle is cheaper than the logarithms of the hidden fraction.
    if PLAIN_CIRCLE && !ECLIPSED && node_distance_range(bounds, destination).x >= max(node.coc_max, GATHER_MIN_COC) + 0.5 { return step; }
    let far = far_node_hidden(node, occlusion);
    var hidden = far;
    if ECLIPSED && far < 1.0 {
        hidden = combine_hidden(far, near_eclipse_node(node, index, bounds, destination, occlusion.eclipse));
    }
    if node.weighted_valid <= 0.0 || hidden == 0.0 { return step; }
    let classification = far_hidden_node_class(bounds, destination, node);
    if classification.empty_mask == CHANNEL_MASK { return step; }
    if classification.accept_mask == CHANNEL_MASK && hidden > FAR_HIDDEN_UNKNOWN {
        let weights = classification.coefficient * hidden;
        step.sums.premul = node.weighted_premul * weights;
        step.sums.valid = vec4<f32>(node.weighted_valid) * weights;
        if ECLIPSED { step.sums.far = node.weighted_valid * classification.coefficient.w * known_far(far); }
        return step;
    }
    if hidden > FAR_HIDDEN_UNKNOWN && is_edge_disk(node, index, false) {
        let coc = edge_coc(node);
        let blocks = edge_blocks(node, coc, -1.0, destination);
        if are_compact(blocks, node_side(node)) {
            let edge = edge_channel_weights(node, blocks, coc, -1.0, CHANNEL_MASK);
            if edge.settled == CHANNEL_MASK {
                step.sums.premul = node.weighted_premul * edge.weights * hidden;
                step.sums.valid = node.weighted_valid * edge.weights * hidden;
                step.sums.far = node.weighted_valid * edge.weights.w * known_far(far);
                return step;
            }
        }
    }
    step.leaf_hidden = select(FAR_HIDDEN_UNKNOWN, hidden, ECLIPSED);
    step.leaf_far = far;
    step.descend = true;
    return step;
}

// `far_walk` of the whole frame for image apertures, in the groups of `image_tree`: the far gather takes the same ones.
// One walk per axial scale of the channels, as in `image_channels`.
fn image_hidden(destination: vec2<u32>, occlusion: FarOcclusion) -> FarWalk {
    if !is_axial_image_aperture() { return image_hidden_scaled(destination, occlusion, 1.0, CHANNEL_MASK); }
    var sums = far_walk_empty();
    let scales = image_scales(-1.0);
    var pending = CHANNEL_MASK;
    while pending != 0u {
        let scale = component(scales, firstTrailingBit(pending));
        let same = channel_bits(scales == vec4<f32>(scale)) & pending;
        sums = far_walk_add(sums, image_hidden_scaled(destination, occlusion, scale, same));
        pending &= ~same;
    }
    return sums;
}

fn image_hidden_scaled(destination: vec2<u32>, occlusion: FarOcclusion, scale: f32, mask: u32) -> FarWalk {
    let walk = image_walk(destination, -1.0, false, 0.0, scale, ANY_NODE_RATIO);
    return image_hidden_range(destination, occlusion, scale, mask, walk, 0u, tree_length());
}

// `image_hidden_scaled` for the nodes from `first` up to `end`.
fn image_hidden_range(destination: vec2<u32>, occlusion: FarOcclusion, scale: f32, mask: u32, walk: ImageWalk, first: u32, end: u32) -> FarWalk {
    var sums = far_walk_empty();
    let inverse_scale = 1.0 / (scale * scale);
    let clear = far_clear_coc(occlusion);
    var reference = first;
    while reference < end {
        let node = load_node(reference, false);
        if node.coc_max <= clear {
            reference = node.subtree_end;
            continue;
        }
        // Asked first, as `far_hidden_step` does: a node that hides nothing on the whole is left out.
        let hidden = far_node_hidden(node, occlusion);
        if hidden == 0.0 {
            reference = node.subtree_end;
            continue;
        }
        let step = image_step(walk, node, reference, destination, -1.0, false, 0.0, scale, channel_mask_vec(mask));
        let whole = step.kind == IMAGE_WHOLE && hidden > FAR_HIDDEN_UNKNOWN;
        if whole {
            sums.premul += node.weighted_premul * step.weight * (hidden * inverse_scale);
            sums.valid += node.weighted_valid * step.weight * (hidden * inverse_scale);
        }
        if whole || step.kind == IMAGE_SKIP {
            reference = node.subtree_end;
            continue;
        }
        for (var child = 0u; child < 4u; child++) {
            if !has_leaf(node, child) { continue; }
            let position = leaf_position(node, child);
            let part = far_pixel_hidden(load_leaf_meta(position, false).coc, occlusion);
            if part == 0.0 { continue; }
            let leaf = image_leaf(position, destination, -1.0, false, 0.0, scale, mask);
            sums.premul += leaf.premul * part;
            sums.valid += leaf.valid * part;
        }
        reference += 1u;
    }
    return sums;
}

// Whether the far occlusion pass gathers with `far_split`: for discs with axial aberration.
fn splits_far() -> bool {
    return FUSED_FAR && !ECLIPSED && !STREAMED && !PLAIN_CIRCLE && !has_coma()
        && (lens_flags() & (GLOBAL_SIMPLE_DISC | GLOBAL_AXIAL_ABERRATION)) == (GLOBAL_SIMPLE_DISC | GLOBAL_AXIAL_ABERRATION);
}

// `disk_tree` of the far layer, which also adds the part of the sources that `occlusion` hides to `hidden`, as `far_walk`
// does: both ask the same nodes, and the lens effects on them cost the most. A channel whose node counts as a whole, but
// whose sources are hidden to different parts, goes on for `hidden` alone.
fn far_split(destination: vec2<u32>, occlusion: FarOcclusion, hidden: ptr<function, LensIntegral>) -> LensIntegral {
    var whole = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    var hidden_premul = vec4<f32>(0.0);
    var hidden_valid = vec4<f32>(0.0);
    let count = tree_length();
    let clear = far_clear_coc(occlusion);
    // Ends of the subtrees that each channel has settled, and of those whose sources are in `whole` already.
    var skip = vec4<u32>(0u);
    var counted = vec4<u32>(0u);
    var reference = 0u;
    while reference < count {
        let node = load_node(reference, false);
        let subtree_end = node.subtree_end;
        if node.weighted_valid <= 0.0 {
            reference = subtree_end;
            continue;
        }
        let active_mask = active_channels(reference, skip);
        let classification = aperture_node_class_for(node.bounds, destination, node.coc_min, node.coc_max, -1.0, 1.0, active_mask, disc_spread(node, reference, false));
        var descend = active_mask & ~classification.empty_mask;
        if descend == 0u {
            reference = subtree_end;
            continue;
        }
        var part = 0.0;
        if node.coc_max > clear { part = far_node_hidden(node, occlusion); }
        let is_known = part > FAR_HIDDEN_UNKNOWN;
        let accepted = descend & classification.accept_mask;
        if accepted != 0u {
            let weights = classification.coefficient * channel_mask_vec(accepted);
            let fresh = weights * channel_mask_vec(active_channels(reference, counted));
            whole.premul += node.weighted_premul * fresh;
            whole.valid += node.weighted_valid * fresh;
            whole.presence = max(whole.presence, select(vec4<f32>(0.0), vec4<f32>(node.coc_max), fresh > vec4<f32>(0.0)));
            if is_known {
                hidden_premul += node.weighted_premul * weights * part;
                hidden_valid += node.weighted_valid * weights * part;
                descend &= ~accepted;
            } else {
                counted = settle_channels(counted, accepted & active_channels(reference, counted), subtree_end);
            }
        }
        if descend != 0u && is_known && is_edge_disk(node, reference, false) {
            let coc = edge_coc(node);
            let blocks = edge_blocks(node, coc, -1.0, destination);
            if are_compact(blocks, node_side(node)) {
                let edge = edge_channel_weights(node, blocks, coc, -1.0, descend);
                let fresh = edge.weights * channel_mask_vec(active_channels(reference, counted));
                whole.premul += node.weighted_premul * fresh;
                whole.valid += node.weighted_valid * fresh;
                whole.presence = max(whole.presence, select(vec4<f32>(0.0), vec4<f32>(node.coc_max), fresh > vec4<f32>(0.0)));
                hidden_premul += node.weighted_premul * edge.weights * part;
                hidden_valid += node.weighted_valid * edge.weights * part;
                descend &= ~edge.settled;
            }
        }
        if descend == 0u {
            reference = subtree_end;
            continue;
        }
        skip = settle_channels(skip, active_mask & ~descend, subtree_end);
        let fresh = channel_mask_vec(descend & active_channels(reference, counted));
        if is_quad(node) {
            let quad = load_quad(node, destination, false);
            let weights = quad_channel_weights(quad, -1.0, destination, descend);
            if any(weights[0] + weights[1] + weights[2] + weights[3] > vec4<f32>(0.0)) {
                var parts = vec4<f32>(part);
                if !is_known { parts = far_quad_hidden(quad.coc, occlusion); }
                let uv = quad_uv(node);
                let red = textureGather(0, far_color, linear_sampler, uv) * weights[0] * quad.inverse_valid;
                let green = textureGather(1, far_color, linear_sampler, uv) * weights[1] * quad.inverse_valid;
                let blue = textureGather(2, far_color, linear_sampler, uv) * weights[2] * quad.inverse_valid;
                let alpha = textureGather(3, far_color, linear_sampler, uv) * weights[3] * quad.inverse_valid;
                let one = vec4<f32>(1.0);
                whole.premul += fresh * vec4<f32>(dot(red, one), dot(green, one), dot(blue, one), dot(alpha, one));
                whole.valid += fresh * vec4<f32>(dot(weights[0], one), dot(weights[1], one), dot(weights[2], one), dot(weights[3], one));
                whole.presence = max(whole.presence, fresh * vec4<f32>(quad_reach(quad, weights[0]), quad_reach(quad, weights[1]), quad_reach(quad, weights[2]), quad_reach(quad, weights[3])));
                hidden_premul += vec4<f32>(dot(red, parts), dot(green, parts), dot(blue, parts), dot(alpha, parts));
                hidden_valid += vec4<f32>(dot(weights[0], parts), dot(weights[1], parts), dot(weights[2], parts), dot(weights[3], parts));
            }
            reference += 1u;
            continue;
        }
        for (var child = 0u; child < 4u; child++) {
            if !has_leaf(node, child) { continue; }
            let position = leaf_position(node, child);
            let leaf = disk_leaf(position, vec2<u32>(0u), destination, -1.0, 1.0, false, descend);
            whole.premul += leaf.premul * fresh;
            whole.valid += leaf.valid * fresh;
            whole.presence = max(whole.presence, leaf.presence * fresh);
            if part == 0.0 { continue; }
            let own = far_pixel_hidden(load_leaf_meta(position, false).coc, occlusion);
            hidden_premul += leaf.premul * own;
            hidden_valid += leaf.valid * own;
        }
        reference += 1u;
    }
    *hidden = LensIntegral(hidden_premul, hidden_valid, vec4<f32>(0.0));
    return whole;
}

// Weighted far sources that the far surfaces in front of them hide, in
// the units of the ordinary far gather and with each channel's own aperture
// weights, so that subtracting it from that gather leaves the visible sources.
// A node is accepted only when every channel is; mixed channels descend to
// exact leaves.
fn far_hidden_integral(destination: vec2<u32>, occlusion: FarOcclusion, origin: vec2<u32>, extent: vec2<u32>) -> LensIntegral {
    if occlusion.full >= f32(FAR_FILL_BINS) && occlusion.eclipse.y <= 0.0 { return LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0)); }
    // The CPU has its own walk, which already takes these groups.
    if FUSED_FAR && !ECLIPSED && !STREAMED && walks_image(-1.0) && all(extent > vec2<u32>(1u)) {
        let hidden = image_hidden(destination, occlusion);
        return LensIntegral(hidden.premul, hidden.valid, vec4<f32>(0.0));
    }
    let sums = far_walk(destination, occlusion, origin, extent);
    return LensIntegral(sums.premul, sums.valid, vec4<f32>(sums.far));
}

// Far node classification for the hidden integral. A plain circle needs only
// the disc test (far sources carry no aperture phase shift), which keeps the
// general aperture classifier out of the plain-circle pipeline.
fn far_hidden_node_class(bounds: vec4<u32>, destination: vec2<u32>, node: IntegralNode) -> NodeClass {
    if !PLAIN_CIRCLE {
        return aperture_node_class(bounds, destination, node.coc_min, node.coc_max, -1.0, 1.0);
    }
    var result = NodeClass(0u, 0u, vec4<f32>(0.0));
    let distances = node_distance_range(bounds, destination);
    if distances.x >= max(node.coc_max, GATHER_MIN_COC) + 0.5 {
        result.empty_mask = CHANNEL_MASK;
    } else if distances.y <= max(node.coc_min - 0.5, 0.0) && node.coc_min >= GATHER_MIN_COC {
        result.accept_mask = CHANNEL_MASK;
        result.coefficient = vec4<f32>(1.0);
    }
    return result;
}

// Hidden sums of the far leaf at `local`; see `far_walk_leaf`.
fn far_leaf_hidden(local: vec2<u32>, known: vec2<f32>, destination: vec2<u32>, occlusion: FarOcclusion, origin: vec2<u32>) -> FarWalk {
    var sums = far_walk_empty();
    let pixel = load_integral_pixel(local, false);
    if pixel.valid <= 0.0 || pixel.coc <= GATHER_MIN_COC { return sums; }
    let offset = vec2<f32>(local + origin) - vec2<f32>(destination);
    var hidden = known.x;
    var far = known.y;
    if hidden <= FAR_HIDDEN_UNKNOWN {
        let fractions = far_source_hidden(destination, offset, pixel.coc, occlusion);
        hidden = fractions.x;
        far = fractions.y;
    }
    if hidden == 0.0 && (!ECLIPSED || known_far(far) == 0.0) { return sums; }
    let whole = aperture_weight(destination, offset, -pixel.coc, 1.0) * pixel.valid;
    let weights = whole * hidden;
    sums.premul = pixel.premul * weights;
    sums.valid = weights;
    if ECLIPSED { sums.far = whole.w * known_far(far); }
    return sums;
}

// Weight of the far sources that reach a pixel below which they cannot be divided by. Discs that only graze a pixel
// weigh less; its own far surface then stands in for them, or it would turn see-through.
const FAR_MIN_VALID: f32 = 1.0e-6;

// Colour of the far gather whose hidden sources were already removed, leaving
// `premul` and `valid`; `hidden` is the removed validity of the alpha channel,
// whose visible part decides for every channel. When nearly everything was
// hidden the remainder is the difference of nearly equal sums, so the colour
// blends to the far surface's own colour `surface` rather than to noise or to
// the hidden background. The exact and streamed gathers share this rule;
// streaming applies it to the sums over all source chunks.
fn far_visible_color(premul: vec4<f32>, valid: vec4<f32>, hidden: f32, surface: vec4<f32>) -> vec4<f32> {
    if valid.w + hidden <= FAR_MIN_VALID { return surface; }
    let remainder = premul / max(valid, vec4<f32>(FAR_MIN_VALID));
    if hidden <= 0.0 { return remainder; }
    let visible = valid.w / max(valid.w + hidden, 1.0e-6);
    let trust = smoothstep(FAR_HIDDEN_RESIDUE, FAR_HIDDEN_TRUSTED, visible);
    if trust <= 0.0 { return surface; }
    return mix(surface, remainder, trust);
}

// Colour of the far gather under a front layer of coverage `front`: the
// visible colour `color`, or `unhidden` without the eclipse. `visible` is the
// part of each channel's validity that the eclipse leaves. The sources that a
// lens sees past a near surface lie behind that surface in the image, where the
// far layer is a continuation of bounded width. Where less is visible than the
// front layer leaves open, in any channel, the continuation ended, and the
// eclipse fades out rather than showing the few sources that are left.
fn eclipsed_far_color(color: vec4<f32>, unhidden: vec4<f32>, visible: vec4<f32>, front: f32) -> vec4<f32> {
    if front <= 0.0 { return color; }
    let found = min(min(visible.x, visible.y), min(visible.z, visible.w)) / max(1.0 - front, 1.0e-3);
    let trust = smoothstep(ECLIPSE_FOUND_FROM, ECLIPSE_FOUND_FULL, found);
    return mix(unhidden, color, trust);
}

// `eclipsed_far_color` of the gathered sums `premul` and `valid`, of which the
// sources that no surface hides sum to `remainder`, the part `hidden` of that
// validity which any surface hides and the part `far` of its alpha which the
// far surface hides alone, whose colour is `surface`. Where nearly every source
// is hidden, the colour falls back to the gather without the eclipse rather
// than to `surface`: behind a near surface the far surface is the continuation,
// which carries highlights from beside the near surface as sharp streaks.
fn eclipsed_gather_color(remainder: vec4<f32>, premul: vec4<f32>, valid: vec4<f32>, hidden: vec4<f32>, far: f32, surface: vec4<f32>, front: f32) -> vec4<f32> {
    if valid.w <= FAR_MIN_VALID { return surface; }
    let whole = premul / max(valid, vec4<f32>(FAR_MIN_VALID));
    let open = 1.0 - far / max(valid.w, 1.0e-6);
    let unhidden = mix(surface, whole, smoothstep(FAR_HIDDEN_RESIDUE, FAR_HIDDEN_TRUSTED, open));
    let color = far_visible_color(remainder, valid - hidden, hidden.w, unhidden);
    let visible = (valid - hidden) / max(valid * open, vec4<f32>(1.0e-6));
    return eclipsed_far_color(color, unhidden, visible, front);
}

// Conservative far reach of the tile holding the pixel, without the bilinear
// tile blend: no far source reaches the pixel while it is GATHER_MIN_COC.
fn far_tile_reach(x: u32, y: u32) -> f32 {
    let tile_count = settings.frame.z * settings.frame.w;
    if arrayLength(&near_search_radii) < tile_count * 2u { return settings.radius.x; }
    let tile = (vec2<u32>(x, y) + settings.tile_origin) / 16u;
    let clamped = min(tile, settings.frame.zw - vec2<u32>(1u));
    return near_search_radii[tile_count + clamped.y * settings.frame.z + clamped.x];
}

// Largest front blur that reaches the 16 px tile of the pixel.
fn near_tile_reach(x: u32, y: u32) -> f32 {
    let tile = (vec2<u32>(x, y) + settings.tile_origin) / 16u;
    let clamped = min(tile, settings.frame.zw - vec2<u32>(1u));
    return near_search_radii[clamped.y * settings.frame.z + clamped.x];
}

// The tile radii ignore the aperture phase, which shifts a near source by its
// radius times this scale: the inverse-foreground phase of the disc, or one
// filter texel of an image aperture.
fn near_phase_scale() -> f32 {
    var scale = length(settings.radius.zw);
    if lens.filter_resolution.x > 0u && lens.filter_resolution.y > 0u {
        scale = max(scale, length(2.0 / vec2<f32>(lens.filter_resolution)));
    }
    return scale;
}

// Largest phase shift in pixels for which the tiles next to a pixel's own tile
// still account for every near source that can reach it: a source that the
// tile radii place one tile short reaches at most a tile further.
const NEAR_PHASE_TILE_MARGIN: f32 = 15.0;

// Whether a near source of a plain disc can reach the tile holding the pixel.
// The tile radii are conservative without the bilinear tile blend; where they
// are zero for the tile and its neighbours, the front, potential and local
// walks gather nothing. Lens effects that displace or enlarge sources beyond
// what the tile radii know (astigmatism, axial aberration) must not use it.
fn near_reachable(x: u32, y: u32) -> bool {
    if settings.radius.x * near_phase_scale() > NEAR_PHASE_TILE_MARGIN { return true; }
    let tile = vec2<i32>((vec2<u32>(x, y) + settings.tile_origin) / 16u);
    let last = vec2<i32>(settings.frame.zw) - vec2<i32>(1);
    let lower = max(tile - vec2<i32>(1), vec2<i32>(0));
    let upper = min(tile + vec2<i32>(1), last);
    for (var tile_y = lower.y; tile_y <= upper.y; tile_y++) {
        for (var tile_x = lower.x; tile_x <= upper.x; tile_x++) {
            if near_search_radii[u32(tile_y) * settings.frame.z + u32(tile_x)] > 0.0 { return true; }
        }
    }
    return false;
}

// Alpha of a far background where no far source reaches the pixel and nothing continues behind it either. A step
// between two surfaces that both lie in front of the focal plane, too small to count as one hiding the other, has
// no continuation, and the front layer covers only a part of the lens there (`surface_below`).
const FAR_UNKNOWN: f32 = -1.0;
// Known part of the lens below which its colour is not spread over the rest.
const UNKNOWN_MIN_KNOWN: f32 = 0.05;

// Smallest part of the lens that saw nothing known for which a surface behind it is looked for.
const UNKNOWN_MIN_OPEN: f32 = 0.002;
// Directions and distances in which `surface_below` looks.
const BELOW_DIRECTIONS = array<vec2<f32>, 16>(
    vec2<f32>(1.0000, 0.0000), vec2<f32>(0.9239, 0.3827), vec2<f32>(0.7071, 0.7071), vec2<f32>(0.3827, 0.9239),
    vec2<f32>(0.0000, 1.0000), vec2<f32>(-0.3827, 0.9239), vec2<f32>(-0.7071, 0.7071), vec2<f32>(-0.9239, 0.3827),
    vec2<f32>(-1.0000, 0.0000), vec2<f32>(-0.9239, -0.3827), vec2<f32>(-0.7071, -0.7071), vec2<f32>(-0.3827, -0.9239),
    vec2<f32>(0.0000, -1.0000), vec2<f32>(0.3827, -0.9239), vec2<f32>(0.7071, -0.7071), vec2<f32>(0.9239, -0.3827),
);
const BELOW_RINGS: u32 = 4u;
// CoC relative to that of the surface in front, up to which a surface counts as behind it, and from which it does not.
const BELOW_FULL_RATIO: f32 = 0.7;
const BELOW_NO_RATIO: f32 = 0.9;

// Part of the lens in each channel that saw nothing known where the far background is FAR_UNKNOWN. `front_cover` and
// `local_cover` are the geometric coverages of the layers in front, so that a transparent surface stays transparent.
// `local_cover` is zero without local sources: the occupancy alone counts the front's pixels too.
fn unknown_part(center_blur: f32, front_cover: vec4<f32>, local_cover: vec4<f32>) -> vec4<f32> {
    let one = vec4<f32>(1.0);
    return center_blur * (one - clamp(front_cover, vec4<f32>(0.0), one)) * (one - clamp(local_cover, vec4<f32>(0.0), one));
}

// `color` of a pixel that saw nothing known in the part `unknown` of the lens and has no surface behind it nearby: that
// part takes the colour of the rest. Left empty, it drew a see-through dark line.
fn without_unknown(color: vec4<f32>, unknown: vec4<f32>) -> vec4<f32> {
    let known = vec4<f32>(1.0) - unknown;
    if known.w < UNKNOWN_MIN_KNOWN { return color; }
    return color / max(known, vec4<f32>(UNKNOWN_MIN_KNOWN));
}

// Colour of the less blurred surface in front of the focal plane beside `center`, whose own surface has a CoC of
// `front`: what the lens sees past the edge of that surface. `valid` is zero where there is none.
fn surface_below(center: vec2<f32>, front: f32) -> LayerSample {
    let sum = surface_below_sum(center, front);
    if sum.valid <= 0.0 { return sum; }
    return LayerSample(sum.color / sum.valid, 0.0, 1.0);
}

// Weighted colour of the pixels of that surface inside the frame, and in `valid` the sum of their weights. The nearest
// pixels count most, as in the continuation behind a foreground.
fn surface_below_sum(center: vec2<f32>, front: f32) -> LayerSample {
    if front <= 0.0 { return LayerSample(vec4<f32>(0.0), 0.0, 0.0); }
    var color = vec4<f32>(0.0);
    var total = 0.0;
    for (var ring = 1u; ring <= BELOW_RINGS; ring++) {
        let distance = 1.0 + front * f32(ring) / f32(BELOW_RINGS);
        for (var k = 0u; k < 16u; k++) {
            let position = center + distance * BELOW_DIRECTIONS[k];
            if !inside_frame(position) { continue; }
            let place = vec2<i32>(position);
            let layer = textureLoad(near_metadata, place, 0);
            if layer.y <= 0.0 { continue; }
            let behind = 1.0 - smoothstep(BELOW_FULL_RATIO, BELOW_NO_RATIO, layer.x / (layer.y * front));
            if behind <= 0.0 { continue; }
            let weight = behind / (distance * distance);
            color += textureLoad(near_color, place, 0) * weight;
            total += layer.y * weight;
        }
    }
    return LayerSample(color, 0.0, total);
}

// Sum of the weights of the front sources, as a part of the whole lens, from which they count as several surfaces on top
// of each other, and from which entirely. One surface fills the lens once, and up to a few percent more where it is
// slanted.
const NEAR_LAYERS_FROM: f32 = 1.0;
const NEAR_LAYERS_FULL: f32 = 1.16;
// How much the surfaces have to count as several ones to be told apart at all: most pixels of a slanted surface lie just
// above one lens, and the walk that tells them apart costs as much as the gather itself.
const NEAR_LAYERS_LEAST: f32 = 0.01;
// The same for the sums of Fast's samples, which are off by several percent.
const NEAR_SAMPLED_LAYERS_FROM: f32 = 1.1;
const NEAR_SAMPLED_LAYERS_FULL: f32 = 1.4;
// Part of the lens that has to stay open inside the front surfaces to count for half: depth and slant leave a few
// percent open that nothing should show through.
const NEAR_OPEN_NOISE: f32 = 0.04;
// CoC of a front source, relative to that of the most blurred one, up to which it is another surface that shows behind
// it, and from which it counts as the same. As in `hides_from` of adaptive_prepare.wgsl.
const NEAR_OTHER_COC: f32 = 0.4;
const NEAR_ALIKE_COC: f32 = 0.6;
// Largest side of a node on the rim of the disc that `near_alike` takes as a whole, relative to the radius.
const NEAR_ALIKE_NODE: f32 = 0.125;
// CoC of the most blurred front source from which what lies behind the front surfaces may show through inside them, and
// from which entirely. In a small blur a step in depth is as likely noise.
const NEAR_OPEN_COC: f32 = 6.0;
const NEAR_OPEN_FULL_COC: f32 = 12.0;

// The front gather in bins of the CoC, as in FAR_FILL_BINS.
struct NearBins {
    premul: array<vec4<f32>, FAR_FILL_BINS>,
    valid: array<vec4<f32>, FAR_FILL_BINS>,
};

// Adds front sources of the CoC `coc` to the two bins beside it.
fn near_bins_add(bins: ptr<function, NearBins>, coc: f32, premul: vec4<f32>, valid: vec4<f32>) {
    let bin = far_fill_bin(coc);
    let lower = min(u32(bin), FAR_FILL_BINS - 2u);
    let above = bin - f32(lower);
    (*bins).premul[lower] += premul * (1.0 - above);
    (*bins).premul[lower + 1u] += premul * above;
    (*bins).valid[lower] += valid * (1.0 - above);
    (*bins).valid[lower + 1u] += valid * above;
}

// Colour and weight of what the lens sees of the front sources in `bins`, as parts of the whole lens, whose weight is
// `full_lens`. The most blurred surface is the nearest and lies on top, and each next one fills what is still open. A
// surface closes the lens by its opacity, so a transparent one lets the next show through.
fn near_ordered(bins: ptr<function, NearBins>, full_lens: vec4<f32>) -> LensIntegral {
    let whole = max(full_lens, vec4<f32>(1.0e-6));
    var result = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    var open = vec4<f32>(1.0);
    for (var i = 0u; i < FAR_FILL_BINS; i++) {
        let bin = FAR_FILL_BINS - 1u - i;
        let valid = (*bins).valid[bin] / whole;
        if valid.w <= 0.0 { continue; }
        let premul = (*bins).premul[bin] / whole;
        let share = min(open / max(valid, vec4<f32>(1.0e-9)), vec4<f32>(1.0));
        result.premul += premul * share;
        result.valid += valid * share;
        open = max(open - valid * share * clamp(premul.w / valid.w, 0.0, 1.0), vec4<f32>(0.0));
    }
    result.valid = min(result.valid, vec4<f32>(1.0));
    return result;
}

// Area of the front sources in the disc of `radius` around `destination`: x of those with a similar blur, y of all.
fn near_alike(destination: vec2<u32>, radius: f32, origin: vec2<u32>, extent: vec2<u32>) -> vec2<f32> {
    if radius <= NEAR_OPEN_COC || extent.x == 0u || extent.y == 0u { return vec2<f32>(0.0); }
    let center = vec2<f32>(destination) + vec2<f32>(0.5) - vec2<f32>(origin);
    let scale = pixel_aspect_scale();
    if extent.x == 1u && extent.y == 1u {
        let pixel = load_integral_pixel(vec2<u32>(0u), true);
        if length((vec2<f32>(0.5) - center) * scale) >= radius { return vec2<f32>(0.0); }
        return pixel.valid * vec2<f32>(smoothstep(NEAR_OTHER_COC, NEAR_ALIKE_COC, pixel.coc / radius), 1.0);
    }
    let count = tree_length();
    var area = vec2<f32>(0.0);
    var reference = 0u;
    while reference < count {
        let node = load_node(reference, true);
        let low = (vec2<f32>(node.bounds.xy) - center) * scale;
        let high = (vec2<f32>(node.bounds.zw) - center) * scale;
        let nearest = length(max(max(low, -high), vec2<f32>(0.0)));
        if nearest >= radius || node.weighted_valid <= 0.0 {
            reference = node.subtree_end;
            continue;
        }
        let farthest = length(max(abs(low), abs(high)));
        let small = max(high.x - low.x, high.y - low.y) <= max(radius * NEAR_ALIKE_NODE, 2.0);
        let uniform_blur = node.coc_max <= radius * NEAR_OTHER_COC || node.coc_min >= radius * NEAR_ALIKE_COC;
        if !small && (farthest > radius || !uniform_blur) {
            reference += 1u;
            continue;
        }
        let part = clamp((radius - nearest) / max(farthest - nearest, 1.0e-3), 0.0, 1.0);
        area += node.occupied_area * part * vec2<f32>(smoothstep(NEAR_OTHER_COC, NEAR_ALIKE_COC, edge_coc(node) / radius), 1.0);
        reference = node.subtree_end;
    }
    return area;
}

// Part of the lens that the front sources close `inside` them, when their weights add up to `sum` lenses, the most
// blurred one has the CoC `coc` and `alike` is the area from `near_alike`. Sources with a similar blur are only hidden by
// nearer ones. Elsewhere what lies behind shows through.
fn near_closed(sum: f32, alike: vec2<f32>, coc: f32, inside: vec4<f32>) -> vec4<f32> {
    if alike.y <= 0.0 { return vec4<f32>(1.0); }
    let open = max(1.0 - max(sum, alike.x / alike.y), 0.0);
    let shown = open * open / (open + NEAR_OPEN_NOISE) * smoothstep(NEAR_OPEN_COC, NEAR_OPEN_FULL_COC, coc);
    return vec4<f32>(1.0) - inside * shown;
}

// Smallest radius of a channel's disc, along the narrower axis of the lens, from which the integral of the aperture stands
// for its sum over the pixels. They differ by up to 0.3 % from 24 px on, and by several percent for small ones, where
// single pixels enter at the rim. Where steep surfaces overlap, `near_ordered` makes more than twice as much of that:
// 0.7 % of a pixel with 32 px, and nothing to see from 40 px on.
const WHOLE_LENS_MIN_RADIUS: f32 = 40.0;

// Weight of the whole lens for the radii `radii` at `destination` where the integral of the aperture stands for it, or zero.
fn known_lens(destination: vec2<u32>, radii: vec4<f32>) -> vec4<f32> {
    let center = vec2<f32>(destination) + vec2<f32>(0.5);
    let scale = pixel_aspect_scale();
    let largest = max(max(radii.x, radii.y), max(radii.z, radii.w));
    let reach = vec2<f32>(largest * (1.0 + near_phase_scale()) + 1.0) / scale;
    // Beyond the edge of the frame nothing is known, and only the walk tells how much of the lens looks there.
    if any(center < reach) || any(center + reach > vec2<f32>(settings.frame.xy)) { return vec4<f32>(0.0); }
    if PLAIN_CIRCLE { return vec4<f32>(PI / (scale.x * scale.y)); }
    let extent = footprint_extent();
    // Axial aberration gives each channel a disc of its own.
    let channels = radii * abs(axial_radii(1.0));
    let smallest = min(min(channels.x, channels.y), min(channels.z, channels.w));
    // A channel of a picture that the lens cuts has no weight here.
    if (lens_flags() & GLOBAL_USE_NON_UNIFORM) == 0u && all(lens.aperture_weight > vec4<f32>(0.0))
        && smallest * min(extent.x, extent.y) >= WHOLE_LENS_MIN_RADIUS {
        return lens.aperture_weight * (extent.x * extent.y);
    }
    return vec4<f32>(0.0);
}

// Weight of the whole lens for the radii `radii` at a pixel that has occupied pixels all around.
fn whole_lens(destination: vec2<u32>, radii: vec4<f32>) -> vec4<f32> {
    let known = known_lens(destination, radii);
    if known.w > 0.0 { return known; }
    return integrate_potential(destination, radii, 1.0, vec2<u32>(0u), settings.frame.xy).valid;
}

// What front sources add to the bin `lower` and the next, as in `BinShare`.
struct NearShare {
    lower: u32,
    premul: vec4<f32>,
    premul_above: vec4<f32>,
    valid: f32,
    valid_above: f32,
};

// Moves `share` to the bins `lower` and the next, and what it holds to `bins`.
fn near_share_move(bins: ptr<function, NearBins>, share: ptr<function, NearShare>, lower: u32) {
    let last = *share;
    if lower == last.lower { return; }
    (*bins).premul[last.lower] += last.premul - last.premul_above;
    (*bins).premul[last.lower + 1u] += last.premul_above;
    (*bins).valid[last.lower] += vec4<f32>(last.valid - last.valid_above);
    (*bins).valid[last.lower + 1u] += vec4<f32>(last.valid_above);
    *share = NearShare(lower, vec4<f32>(0.0), vec4<f32>(0.0), 0.0, 0.0);
}

// Adds sources at the place `bin` with the weighted colour `premul`.
fn near_share_add(bins: ptr<function, NearBins>, share: ptr<function, NearShare>, bin: f32, premul: vec4<f32>, valid: f32) {
    let lower = min(u32(bin), FAR_FILL_BINS - 2u);
    near_share_move(bins, share, lower);
    let above = bin - f32(lower);
    (*share).premul += premul;
    (*share).premul_above += premul * above;
    (*share).valid += valid;
    (*share).valid_above += valid * above;
}

// Whether `near_circle_bins` knows the lens: that of `circle_tree`, whose channels all have one weight.
fn has_circle_bins() -> bool {
    return PLAIN_CIRCLE || (!STREAMED && (lens_flags() & (GLOBAL_SIMPLE_DISC | GLOBAL_AXIAL_ABERRATION)) == GLOBAL_SIMPLE_DISC);
}

// `near_disc_bins` for the lenses of `has_circle_bins`, with four pixels at once. Returns what `integrate_disk` does.
fn near_circle_bins(destination: vec2<u32>, bins: ptr<function, NearBins>) -> LensIntegral {
    var share = NearShare(0u, vec4<f32>(0.0), vec4<f32>(0.0), 0.0, 0.0);
    var whole = NearWhole(vec4<f32>(0.0), 0.0, 0.0);
    near_circle_range(destination, 0u, tree_length(), true, bins, &share, &whole);
    near_share_move(bins, &share, FAR_FILL_BINS);
    return LensIntegral(whole.premul, vec4<f32>(whole.valid), vec4<f32>(whole.presence));
}

// The sums of a front layer over all bins, whose channels have one weight.
struct NearWhole {
    premul: vec4<f32>,
    valid: f32,
    presence: f32,
};

// `near_circle_bins` for the nodes from `first` up to `end`, of which `share` keeps the last sources. `whole` takes a node
// inside the disc as a whole, also one whose parts go to different bins. Without `sorts` only `whole` counts.
fn near_circle_range(destination: vec2<u32>, first: u32, end: u32, sorts: bool, bins: ptr<function, NearBins>, share: ptr<function, NearShare>, whole: ptr<function, NearWhole>) {
    var premul = vec4<f32>(0.0);
    var valid = 0.0;
    var presence = 0.0;
    var whole_skip_end = 0u;
    let phase = disc_phase(1.0);
    var reference = first;
    while reference < end {
        let node = load_node(reference, true);
        if node.weighted_valid <= 0.0 {
            reference = node.subtree_end;
            continue;
        }
        let classification = aperture_node_class_for(node.bounds, destination, node.coc_min, node.coc_max, 1.0, 1.0, CHANNEL_MASK, disc_spread(node, reference, true));
        if classification.empty_mask == CHANNEL_MASK {
            reference = node.subtree_end;
            continue;
        }
        let accepted = classification.accept_mask == CHANNEL_MASK;
        let whole_active = reference >= whole_skip_end;
        // Weight of the whole node, or -1 where its parts have to be asked.
        var weight = -1.0;
        if accepted {
            // A node whose CoCs belong in different bins is asked for its parts.
            if !sorts || node.coc_max <= node.coc_min * FAR_FILL_NODE_RATIO {
                weight = classification.coefficient.x;
            } else if whole_active {
                premul += node.weighted_premul * classification.coefficient.x;
                valid += node.weighted_valid * classification.coefficient.x;
                presence = max(presence, node.coc_max);
                whole_skip_end = node.subtree_end;
            }
        } else if is_edge_disk(node, reference, true) {
            let coc = edge_coc(node);
            let blocks = edge_blocks(node, coc, 1.0, destination);
            if are_compact(blocks, node_side(node)) { weight = edge_weight(blocks, coc, phase, node_side(node)); }
        }
        if weight >= 0.0 {
            if weight > 0.0 {
                let color = node.weighted_premul * weight;
                near_share_add(bins, share, far_fill_bin(edge_coc(node)), color, node.weighted_valid * weight);
                if whole_active {
                    premul += color;
                    valid += node.weighted_valid * weight;
                    presence = max(presence, node.coc_max);
                }
            }
            reference = node.subtree_end;
            continue;
        }
        let sums_whole = reference >= whole_skip_end;
        reference += 1u;
        if node.leaves == QUAD_LEAVES {
            let quad = load_quad(node, destination, true);
            let weights = quad_disk_weights(quad, quad_lens(quad, quad.coc, 1.0, destination), 1.0, phase, 1.0);
            if !any(weights > vec4<f32>(0.0)) { continue; }
            let places = clamp(log2(max(quad.coc, vec4<f32>(GATHER_MIN_COC)) / GATHER_MIN_COC) * FAR_FILL_BINS_PER_OCTAVE, vec4<f32>(0.0), vec4<f32>(f32(FAR_FILL_BINS - 1u)));
            let lowers = min(vec4<u32>(places), vec4<u32>(FAR_FILL_BINS - 2u));
            let uv = quad_uv(node);
            let factor = weights * quad.inverse_valid;
            let red = textureGather(0, near_color, linear_sampler, uv) * factor;
            let green = textureGather(1, near_color, linear_sampler, uv) * factor;
            let blue = textureGather(2, near_color, linear_sampler, uv) * factor;
            let alpha = textureGather(3, near_color, linear_sampler, uv) * factor;
            let one = vec4<f32>(1.0);
            let color = vec4<f32>(dot(red, one), dot(green, one), dot(blue, one), dot(alpha, one));
            if sums_whole {
                premul += color;
                valid += dot(weights, one);
                presence = max(presence, quad_reach(quad, weights));
            }
            if all(lowers == vec4<u32>(lowers.x)) {
                near_share_move(bins, share, lowers.x);
                let above = places - vec4<f32>(lowers);
                (*share).premul += color;
                (*share).premul_above += vec4<f32>(dot(red, above), dot(green, above), dot(blue, above), dot(alpha, above));
                (*share).valid += dot(weights, one);
                (*share).valid_above += dot(weights, above);
            } else {
                for (var pixel = 0u; pixel < 4u; pixel++) {
                    if weights[pixel] <= 0.0 { continue; }
                    near_share_add(bins, share, places[pixel], vec4<f32>(red[pixel], green[pixel], blue[pixel], alpha[pixel]), weights[pixel]);
                }
            }
            continue;
        }
        for (var child = 0u; child < 4u; child++) {
            if !has_leaf(node, child) { continue; }
            let position = leaf_position(node, child);
            let pixel = load_leaf_meta(position, true);
            if pixel.valid <= 0.0 || pixel.coc <= GATHER_MIN_COC { continue; }
            let leaf_weight = aperture_weight(destination, vec2<f32>(position) - vec2<f32>(destination), pixel.coc, 1.0).x * pixel.valid;
            if leaf_weight <= 0.0 { continue; }
            let color = load_leaf_color(position, true) * pixel.premul * leaf_weight;
            near_share_add(bins, share, far_fill_bin(pixel.coc), color, leaf_weight);
            if sums_whole {
                premul += color;
                valid += leaf_weight;
                presence = max(presence, pixel.coc);
            }
        }
    }
    (*whole).premul += premul;
    (*whole).valid += valid;
    (*whole).presence = max((*whole).presence, presence);
}

// `near_disc_bins` for the apertures that `image_channels` integrates: the walk of `image_tree`, in bins.
fn image_bins(destination: vec2<u32>, scale: f32, mask: u32, bins: ptr<function, NearBins>) {
    let inverse_scale = 1.0 / (scale * scale);
    // A node whose CoCs belong in different bins is asked for its parts.
    let walk = image_walk(destination, 1.0, true, 0.0, scale, FAR_FILL_NODE_RATIO);
    let count = tree_length();
    var reference = 0u;
    while reference < count {
        let node = load_node(reference, true);
        let step = image_step(walk, node, reference, destination, 1.0, true, 0.0, scale, channel_mask_vec(mask));
        if step.kind == IMAGE_WHOLE && any(step.weight > vec4<f32>(0.0)) {
            near_bins_add(bins, edge_coc(node), node.weighted_premul * step.weight * inverse_scale, node.weighted_valid * step.weight * inverse_scale);
        }
        if step.kind != IMAGE_PARTS {
            reference = node.subtree_end;
            continue;
        }
        for (var child = 0u; child < 4u; child++) {
            if !has_leaf(node, child) { continue; }
            let leaf = image_leaf(leaf_position(node, child), destination, 1.0, true, 0.0, scale, mask);
            if any(leaf.valid > vec4<f32>(0.0)) {
                near_bins_add(bins, max(max(leaf.presence.x, leaf.presence.y), max(leaf.presence.z, leaf.presence.w)), leaf.premul, leaf.valid);
            }
        }
        reference += 1u;
    }
}

// `image_bins` for all channels, one walk per distinct axial scale as in `image_channels`.
fn image_channel_bins(destination: vec2<u32>, bins: ptr<function, NearBins>) {
    if !is_axial_image_aperture() {
        image_bins(destination, 1.0, CHANNEL_MASK, bins);
        return;
    }
    let scales = image_scales(1.0);
    var pending = CHANNEL_MASK;
    while pending != 0u {
        let scale = component(scales, firstTrailingBit(pending));
        let same = channel_bits(scales == vec4<f32>(scale)) & pending;
        image_bins(destination, scale, same, bins);
        pending &= ~same;
    }
}

// Blur that has to reach a pixel, relative to that of its own front surface, for its front to be gathered in bins at
// once: another surface then most likely lies over it. Everywhere else the bins cost a walk of their own.
const NEAR_BINS_FIRST: f32 = 1.3;

// Whether a pixel with the front `center`, whose front blur reaches `near_radius`, is gathered in bins at once.
fn wants_bins(center: LayerSample, near_radius: f32) -> bool {
    return center.valid > 0.0 && near_radius > center.coc * NEAR_BINS_FIRST;
}

// `integrate_disk` of the front layer, in bins, for the few pixels that see several surfaces in front of the focal plane.
// Apertures without a walk of their own take the general one below.
fn near_disc_bins(destination: vec2<u32>, origin: vec2<u32>, extent: vec2<u32>, bins: ptr<function, NearBins>) {
    if extent.x == 0u || extent.y == 0u { return; }
    if extent.x == 1u && extent.y == 1u {
        let leaf = disk_leaf(vec2<u32>(0u), origin, destination, 1.0, 1.0, true, CHANNEL_MASK);
        if leaf.valid.w > 0.0 { near_bins_add(bins, leaf.presence.w, leaf.premul, leaf.valid); }
        return;
    }
    if has_circle_bins() {
        _ = near_circle_bins(destination, bins);
        return;
    }
    if !STREAMED && walks_image(1.0) {
        image_channel_bins(destination, bins);
        return;
    }
    let count = tree_length();
    var skip = vec4<u32>(0u);
    var reference = 0u;
    while reference < count {
        let node = load_node(reference, true);
        let subtree_end = node.subtree_end;
        if node.weighted_valid <= 0.0 {
            reference = subtree_end;
            continue;
        }
        let active_mask = active_channels(reference, skip);
        let classification = aperture_node_class_for(node.bounds + vec4<u32>(origin, origin), destination, node.coc_min, node.coc_max, 1.0, 1.0, active_mask, disc_spread(node, reference, true));
        let open = active_mask & ~classification.empty_mask;
        // A node whose CoCs belong in different bins is asked for its parts.
        let accepted = select(0u, open & classification.accept_mask, node.coc_max <= node.coc_min * FAR_FILL_NODE_RATIO);
        var descend = open & ~accepted;
        if accepted != 0u {
            let weights = classification.coefficient * channel_mask_vec(accepted);
            near_bins_add(bins, edge_coc(node), node.weighted_premul * weights, node.weighted_valid * weights);
        }
        if descend != 0u && is_edge_disk(node, reference, true) {
            let coc = edge_coc(node);
            let blocks = edge_blocks(node, coc, 1.0, destination);
            if are_compact(blocks, node_side(node)) {
                let edge = edge_channel_weights(node, blocks, coc, 1.0, descend);
                near_bins_add(bins, coc, node.weighted_premul * edge.weights, node.weighted_valid * edge.weights);
                descend &= ~edge.settled;
            }
        }
        if descend == 0u {
            reference = subtree_end;
            continue;
        }
        skip = settle_channels(skip, active_mask & ~descend, subtree_end);
        for (var child = 0u; child < 4u; child++) {
            if has_leaf(node, child) {
                let position = leaf_position(node, child);
                let leaf = disk_leaf(position, origin, destination, 1.0, 1.0, true, descend);
                if leaf.valid.w > 0.0 || any(leaf.valid > vec4<f32>(0.0)) {
                    near_bins_add(bins, max(leaf.presence.x, max(leaf.presence.y, max(leaf.presence.z, leaf.presence.w))), leaf.premul, leaf.valid);
                }
            }
        }
        reference += 1u;
    }
}

// What the far walk needs to know of the destination's own pixel.
struct FarCenter {
    near: LayerSample,
    far: LayerSample,
    blur: f32,
};

// Colour of the far layer behind the destination at `position`, whose far
// sources `hidden` are hidden; `front_alpha` is the front's coverage, which
// only an eclipsed gather reads. Its alpha is FAR_UNKNOWN where there is none.
fn far_background_at(position: vec2<u32>, center: FarCenter, hidden: LensIntegral, front_alpha: f32) -> vec4<f32> {
    var far = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    if center.blur > 0.0 {
        far = integrate_disk(position, -1.0, 1.0, false, vec2<u32>(0u), settings.frame.xy);
    }
    return far_background_of(far, center, hidden, front_alpha);
}

// `far_background_at` for the gathered far sources `far`.
fn far_background_of(far: LensIntegral, center: FarCenter, hidden: LensIntegral, front_alpha: f32) -> vec4<f32> {
    let center_near = center.near;
    let center_far = center.far;
    var far_color_value = far_visible_color(far.premul - hidden.premul, far.valid - hidden.valid, hidden.valid.w, center_far.color);
    if ECLIPSED && hidden.valid.w != 0.0 {
        far_color_value = eclipsed_gather_color(
            far.premul - hidden.premul, far.premul, far.valid, hidden.valid, hidden.presence.x, center_far.color, front_alpha,
        );
    }
    var far_background = vec4<f32>(0.0);
    for (var channel = 0u; channel < 4u; channel++) {
        if component(far.presence, channel) > 0.0 {
            set_component(&far_background, channel, component(far_color_value, channel));
        } else if center_near.valid > 0.0 && center_far.valid > 0.0 {
            set_component(&far_background, channel, component(center_far.color, channel));
        }
    }
    if far.valid.w <= FAR_MIN_VALID && (center_near.valid <= 0.0 || center_far.valid <= 0.0) { far_background.w = FAR_UNKNOWN; }
    return far_background;
}

// What the pixels of a tile gathered together of the front layer around one of them, as far as they did.
struct GatheredFront {
    // Whether `front` is what `integrate_disk` gives, and whether it comes with the bins of `near_circle_bins`.
    ready: bool,
    sorted: bool,
    // Whether `potential` and `occupied` are what `exact_pixel` would work out from `front`.
    weighed: bool,
    occupied: bool,
    front: LensIntegral,
    potential: LensIntegral,
};

fn front_not_gathered() -> GatheredFront {
    let none = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    return GatheredFront(false, false, false, false, none, none);
}

// `gathered` is what the tile found for `position`, with its `bins`.
fn exact_pixel(position: vec2<u32>, gathered: GatheredFront, bins: ptr<function, NearBins>) -> vec4<f32> {
    let center = vec2<f32>(position) + vec2<f32>(0.5);
    let uv = texture_uv(center);
    let source_value = textureSampleLevel(source, linear_sampler, uv, 0.0);
    if settings.radius.x <= 0.0 { return source_value; }
    let center_near = sample_layer(center, 1.0, settings.samples.x, true);
    let center_far = sample_layer(center, 1.0, 1u, false);
    let center_blur = center_blur_weight(center_near, center_far);
    let near_radius = clamp(tile_radius(position.x, position.y, 0u), 0.0, settings.radius.x);
    let tile_count = settings.frame.z * settings.frame.w;
    var far_radius = abs(center_far.coc);
    if arrayLength(&near_search_radii) >= tile_count * 2u {
        far_radius = max(tile_radius(position.x, position.y, tile_count), far_radius);
    }
    far_radius = clamp(far_radius, 0.0, settings.radius.x);

    var front = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    var fused_potential = vec2<f32>(0.0);
    // The fused walk integrates its potential disc whether or not a front
    // source is in reach, so it is skipped where none is: most of a frame
    // behind the focal plane, and 6% to 12% of its time. The other walks
    // leave such regions at their first nodes; the same test gained them
    // nothing and cost the catseye gather 2.5%.
    let near_reach = !FUSED_CAPPED_CIRCLE || near_reachable(position.x, position.y);
    // A CPU walks whole packets of pixels, so there the bins come second.
    let bins_first = gathered.sorted || (FUSED_FAR && has_circle_bins() && near_reach && !gathered.ready
        && wants_bins(center_near, near_radius) && any(settings.frame.xy != vec2<u32>(1u)));
    if !near_reach {
        // Both front terms are empty.
    } else if gathered.ready {
        front = gathered.front;
    } else if bins_first {
        *bins = NearBins(array<vec4<f32>, FAR_FILL_BINS>(), array<vec4<f32>, FAR_FILL_BINS>());
        front = near_circle_bins(position, bins);
    } else if FUSED_CAPPED_CIRCLE {
        let fused = integrate_fused_capped_circle(position);
        front = fused.front;
        fused_potential = fused.potential;
    } else {
        front = integrate_disk(position, 1.0, 1.0, true, vec2<u32>(0u), settings.frame.xy);
    }
    var potential = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    var full_occupied = false;
    if gathered.weighed {
        potential = gathered.potential;
        full_occupied = gathered.occupied;
    } else if max(max(front.valid.x, front.valid.y), max(front.valid.z, front.valid.w)) > 0.0 &&
       max(max(front.presence.x, front.presence.y), max(front.presence.z, front.presence.w)) > 0.5 {
        if FUSED_CAPPED_CIRCLE && !bins_first && front.presence.x == settings.radius.x {
            potential = LensIntegral(
                vec4<f32>(fused_potential.x), vec4<f32>(fused_potential.y), vec4<f32>(0.0),
            );
        } else if walks_image(1.0) && known_lens(position, front.presence).w > 0.0 {
            // This walk passes over what is occupied, so it needs no such test first.
            potential = integrate_potential(position, front.presence, 1.0, vec2<u32>(0u), settings.frame.xy);
        } else if potential_fully_occupied(position, front.presence) {
            // Inside a foreground surface the occupancy is one, which selects the
            // front's own validity as its normaliser; the walk would only confirm it.
            potential = LensIntegral(vec4<f32>(1.0), vec4<f32>(1.0), vec4<f32>(0.0));
            full_occupied = true;
        } else {
            potential = integrate_potential(position, front.presence, 1.0, vec2<u32>(0u), settings.frame.xy);
        }
    }
    let occupancy = potential.premul / max(potential.valid, vec4<f32>(1.0e-6));
    let blend = front_interior_blend(occupancy);
    let denominator = potential.valid * (vec4<f32>(1.0) - blend) + front.valid * blend;
    var front_result = front.premul / max(denominator, vec4<f32>(1.0e-6));
    var front_cover = front.valid / max(denominator, vec4<f32>(1.0e-6));
    if front.valid.w > 0.0 && potential.valid.w > 0.0 {
        // Inside a surface the potential above is only a ratio.
        var full_lens = potential.valid;
        if full_occupied { full_lens = whole_lens(position, front.presence); }
        let sum = front.valid.w / max(full_lens.w, 1.0e-6);
        let layers = smoothstep(NEAR_LAYERS_FROM, NEAR_LAYERS_FULL, sum);
        if layers > NEAR_LAYERS_LEAST {
            if !bins_first {
                *bins = NearBins(array<vec4<f32>, FAR_FILL_BINS>(), array<vec4<f32>, FAR_FILL_BINS>());
                near_disc_bins(position, vec2<u32>(0u), settings.frame.xy, bins);
            }
            let ordered = near_ordered(bins, full_lens);
            front_result = mix(front_result, ordered.premul, layers);
            front_cover = mix(front_cover, ordered.valid, layers);
        }
        if sum < 1.0 - 0.25 * NEAR_OPEN_NOISE && blend.w > 0.0 {
            let closed = near_closed(sum, near_alike(position, front.presence.w, vec2<u32>(0u), settings.frame.xy), front.presence.w, blend);
            front_result *= closed;
            front_cover *= closed;
        }
    }
    let front_alpha = channel_alpha(front_result.w, front_cover);
    front_result /= max(front_alpha, vec4<f32>(1.0));
    front_result.w = clamp(front_result.w, 0.0, 1.0);

    var local = LocalIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    if near_reach { local = integrate_local(position, vec2<u32>(0u), settings.frame.xy); }
    let partly = partly_covered(center_near);
    if local.local_weight.w > 0.0 && center_near.valid > 0.0 {
        let share = local_share(position, center_near.coc, local.support_weight, partly);
        local.premul *= share;
        local.local_weight *= share;
        local.split_weight *= share;
    }
    let split = split_share(local.split_weight, local.support_weight, front_cover) * partly;
    let local_color = local.premul / max(local.local_weight, vec4<f32>(LOCAL_LEAST));
    let local_coverage = split_coverage(clamp(local.local_weight / max(local.support_weight, vec4<f32>(1.0e-6)), vec4<f32>(0.0), vec4<f32>(1.0)), split);
    let local_occupancy = clamp(local.occupied_support / max(local.support_weight, vec4<f32>(1.0e-6)), vec4<f32>(0.0), vec4<f32>(1.0));
    let local_fill = vec4<f32>(
        smoothstep(0.99, 1.0, local_occupancy.x), smoothstep(0.99, 1.0, local_occupancy.y),
        smoothstep(0.99, 1.0, local_occupancy.z), smoothstep(0.99, 1.0, local_occupancy.w),
    );
    let local_denominator = local_coverage * (vec4<f32>(1.0) - local_fill) + local_fill;
    var local_result = local_color * local_denominator;
    let local_alpha = channel_alpha(local_result.w, local_denominator);
    local_result /= max(local_alpha, vec4<f32>(1.0));
    local_result.w = clamp(local_result.w, 0.0, 1.0);

    var far_background: vec4<f32>;
    if ECLIPSED {
        var hidden = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
        if center_blur > 0.0 { hidden = read_far_hidden(position); }
        far_background = far_background_at(position, FarCenter(center_near, center_far, center_blur), hidden, front_result.w);
    } else {
        let index = exact_output_index(position);
        far_background = vec4<f32>(output[index], output[index + 1u], output[index + 2u], output[index + 3u]);
    }
    var unknown = vec4<f32>(0.0);
    if far_background.w == FAR_UNKNOWN {
        far_background.w = 0.0;
        unknown = unknown_part(center_blur, front_cover, select(vec4<f32>(0.0), local_denominator, local.local_weight.w > 0.0));
        if unknown.w > UNKNOWN_MIN_OPEN {
            let below = surface_below(center, center_near.coc);
            if below.valid > 0.0 {
                far_background = below.color;
                unknown = vec4<f32>(0.0);
            }
        }
    }
    // As in `sampled_gather`: a centre that the local layer gathers fills only that layer's geometric gap with its own source.
    let local_hides = clamp(local_alpha, vec4<f32>(0.0), vec4<f32>(1.0));
    var source_gap = vec4<f32>(1.0) - local_hides;
    if center_near.valid > 0.0 && abs(center_near.coc) > GATHER_MIN_COC && local.local_weight.w > 0.0 { source_gap = vec4<f32>(1.0) - clamp(local_denominator, vec4<f32>(0.0), vec4<f32>(1.0)); }
    let under = under_front(source_value, center_near, center_far, center_blur, local_result, local_hides, source_gap, far_background);
    var color = front_result + under * (vec4<f32>(1.0) - clamp(front_alpha, vec4<f32>(0.0), vec4<f32>(1.0)));
    if unknown.w > 0.0 { color = without_unknown(color, unknown); }
    return preserve_source_alpha_coverage(color, source_value);
}

// Bits 26 to 29 of a tile class mark the 8 px quadrants of the tile (row-major) that the gather leaves unwritten.
// Fast sets them to gather only its hard regions exactly; see `SKIPPED_QUADRANTS_SHIFT` in the runner.
const SKIPPED_QUADRANTS_SHIFT: u32 = 26u;
// Bit 30 of a tile class has the exact gather write only the tile's pixels at even coordinates of the tile grid;
// Fast interpolates the others where it fades the exact render out. See `SPARSE_TILE` in the runner.
const SPARSE_TILE_BIT: u32 = 30u;

// With SPARSE_GATHER one mark per 16 px block of the frame follows the tile classes. The first gather writes every pixel of
// a block without a mark and those at even coordinates of one with BLOCK_EVEN. `adaptive_refine.wgsl` then fills in the
// others where the picture is smooth, and leaves the second gather BLOCK_REST with the 8 px cells that are finished, or
// BLOCK_DONE. The blocks lie on the groups of 64 threads, which the tiles of the classes may not.
const BLOCK_SIDE: u32 = 16u;
const BLOCK_EVEN: u32 = 1u;
const BLOCK_REST: u32 = 2u;
const BLOCK_DONE: u32 = 4u;
const BLOCK_CELLS_SHIFT: u32 = 4u;

fn sparse_block(position: vec2<u32>) -> u32 {
    let block = position / BLOCK_SIDE;
    let columns = (settings.frame.x + BLOCK_SIDE - 1u) / BLOCK_SIDE;
    return tile_classes[settings.frame.z * settings.frame.w + block.y * columns + block.x];
}

// `exact_position` with SPARSE_GATHER. The threads of a group stay in one tile, whose pixels walk the tree in step.
fn sparse_position(gid: vec2<u32>) -> vec3<u32> {
    let mark = sparse_block(gid);
    let local = gid % BLOCK_SIDE;
    if (mark & BLOCK_EVEN) != 0u { return vec3<u32>(gid - local + local * 2u, u32(all(local < vec2<u32>(BLOCK_SIDE / 2u)))); }
    if (mark & BLOCK_REST) != 0u {
        let cell = local.y / 8u * 2u + local.x / 8u;
        return vec3<u32>(gid, u32((mark & (1u << (BLOCK_CELLS_SHIFT + cell))) == 0u && any(local % 2u != vec2<u32>(0u))));
    }
    return vec3<u32>(gid, u32(mark == 0u));
}

// Whether the group at `group` is through with its pixels: with SPARSE_GATHER only the second gather can tell, and only
// behind the pass between them.
fn group_finished(group: vec2<u32>) -> bool {
    return !SPARSE_GATHER || (sparse_block(group * 8u) & (BLOCK_REST | BLOCK_DONE)) != 0u;
}

// Returns the pixel that the exact gather's invocation `gid` writes, and whether it writes one. In a sparse tile the
// invocations of its first quadrant take the tile's even pixels and the others idle: every SIMD group that works is
// full, where skipping the odd pixels in place left three of four lanes idle at the same cost.
fn exact_position(gid: vec2<u32>) -> vec3<u32> {
    if SPARSE_GATHER { return sparse_position(gid); }
    let grid = gid + settings.tile_origin;
    let tile = grid / 16u;
    if any(tile >= settings.frame.zw) || (tile_classes[tile.y * settings.frame.z + tile.x] & (1u << SPARSE_TILE_BIT)) == 0u {
        return vec3<u32>(gid, 1u);
    }
    let local = grid % 16u;
    let even = tile * 16u + local * 2u;
    if any(local >= vec2<u32>(8u)) || any(even < settings.tile_origin) { return vec3<u32>(gid, 0u); }
    return vec3<u32>(even - settings.tile_origin, 1u);
}

// Keep the complete source hierarchy but gather only the requested output.
// An empty region preserves the full-frame low-level diagnostic convention.
fn output_requested(position: vec2<u32>) -> bool {
    let cell = (position + settings.tile_origin) / 8u;
    let tile = cell / 2u;
    let quadrant = (cell.y % 2u) * 2u + cell.x % 2u;
    if (tile_classes[tile.y * settings.frame.z + tile.x] & (1u << (SKIPPED_QUADRANTS_SHIFT + quadrant))) != 0u { return false; }
    if any(lens.process_region.zw <= lens.process_region.xy) { return true; }
    let absolute = lens.full_region.xy + vec2<i32>(position);
    return all(absolute >= lens.process_region.xy) && all(absolute < lens.process_region.zw);
}

// Alpha of each channel of a layer whose alpha is `alpha` and whose channels' kernels cover `coverage`: the colour
// channels have alpha's density over their own coverage. Axial aberration gives the colour channels smaller kernels
// than alpha. Renormalising every channel by alpha's overshoot and hiding every channel behind the layer by alpha
// darkened those channels and tinted a uniform surface in front of the focal plane. Equal coverages, as without axial
// aberration, give every channel `alpha` exactly.
fn channel_alpha(alpha: f32, coverage: vec4<f32>) -> vec4<f32> {
    if all(coverage == vec4<f32>(coverage.w)) || coverage.w <= 0.0 { return vec4<f32>(alpha); }
    var alphas = alpha * coverage / coverage.w;
    alphas.w = alpha;
    return alphas;
}

fn preserve_source_alpha_coverage(result: vec4<f32>, source_value: vec4<f32>) -> vec4<f32> {
    // Convolution cannot make a fully opaque source partially transparent.
    // Non-uniform aperture masks can otherwise create coverage holes, including
    // at a one-pixel focal crossing. Preserve the input surface in that case.
    if settings.source_opaque != 0u && source_value.w >= 1.0 - 1.0e-6 {
        if result.w > 1.0e-6 {
            return vec4<f32>(result.xyz / result.w, 1.0);
        }
        return source_value;
    }
    if result.w <= 1.0e-6 && source_value.w > 0.0 {
        return source_value;
    }
    return result;
}

// The block gather buffer ends with one completion mark per workgroup for the
// far occlusion pass and one for the gather. A workgroup sets its mark after
// every invocation finished, so work the system aborts leaves a mark at zero:
// Metal reports an aborted command buffer to wgpu as completed.
const COMPLETION_PASSES: u32 = 2u;
const COMPLETION_FAR_OCCLUSION: u32 = 0u;
const COMPLETION_GATHER: u32 = 1u;
const COMPLETION_GROUP_SIDE: u32 = 8u;

// The first workgroup of this job in the frame.
fn first_group() -> vec2<u32> { return vec2<u32>(settings.first_group & 0xffffu, settings.first_group >> 16u); }

// Workgroups per row and in total of a dispatch over the frame.
fn completion_groups() -> vec2<u32> {
    let columns = (settings.frame.x + COMPLETION_GROUP_SIDE - 1u) / COMPLETION_GROUP_SIDE;
    return vec2<u32>(columns, columns * ((settings.frame.y + COMPLETION_GROUP_SIDE - 1u) / COMPLETION_GROUP_SIDE));
}

// Length of the output buffer without its completion marks.
fn output_layout_length() -> u32 {
    return arrayLength(&output) - COMPLETION_PASSES * completion_groups().y;
}

// Sets the completion mark of workgroup `group` for `stage` once all its
// invocations arrive; call it in uniform control flow at the end of an entry point.
fn mark_completed(group: vec2<u32>, local_index: u32, stage: u32) {
    workgroupBarrier();
    if local_index != 0u { return; }
    let groups = completion_groups();
    output[output_layout_length() + stage * groups.y + group.y * groups.x + group.x] = 1.0;
}

@compute @workgroup_size(8, 8, 1)
fn adaptive_convolution_high(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) own_group: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let group = own_group.xy + first_group();
    let pixel = exact_position(gid.xy + first_group() * 8u);
    var bins: NearBins;
    if pixel.z != 0u { exact_gather_pixel(pixel.xy, front_not_gathered(), &bins); }
    if group_finished(group) { mark_completed(group, local_index, COMPLETION_GATHER); }
}

// See `exact_pixel` for `gathered`.
fn exact_gather_pixel(position: vec2<u32>, gathered: GatheredFront, bins: ptr<function, NearBins>) {
    if position.x >= settings.frame.x || position.y >= settings.frame.y || !output_requested(position) { return; }
    let color = exact_pixel(position, gathered, bins);
    let index = exact_output_index(position);
    output[index] = color.x;
    output[index + 1u] = color.y;
    output[index + 2u] = color.z;
    output[index + 3u] = color.w;
    output[index + 4u] = color.w;
}

fn exact_output_index(position: vec2<u32>) -> u32 {
    return (position.y * settings.frame.x + position.x) * 5u;
}

// The far occlusion pass runs before the exact gather. It also walks the far
// layer and leaves each pixel's far background in the first four of that
// pixel's output slots; in the gather, the far walk shared the register budget
// of the front walks and cost up to a fifth of the frame more. An eclipsed
// gather needs the front's coverage for its far colour, so there the pass
// leaves the hidden far sources instead: the premultiplied sum and the
// alpha-channel validity. Apertures whose channels weigh differently (custom
// images, axial aberration) then get three more floats per pixel after the
// five-float layout for the red, green and blue validity; a plain disc weighs
// every channel alike and uses the alpha validity. The gather reads the slots
// before it overwrites them with its colour.
const FAR_HIDDEN_CHANNEL_FLOATS: u32 = 3u;
// Channel index of a buffer without the per-channel hidden validity.
const FAR_HIDDEN_CHANNEL_NONE: u32 = 0xffffffffu;

// Index of the red, green and blue hidden validity of `position` after the
// five-float layout, or FAR_HIDDEN_CHANNEL_NONE when the buffer has no room
// for them.
fn far_hidden_channel_index(position: vec2<u32>) -> u32 {
    // A plain disc weighs every channel alike; keeping the check out of its
    // pipelines measured about 4% of the exact gather.
    if PLAIN_CIRCLE { return FAR_HIDDEN_CHANNEL_NONE; }
    let pixels = settings.frame.x * settings.frame.y;
    if output_layout_length() < pixels * (5u + FAR_HIDDEN_CHANNEL_FLOATS) { return FAR_HIDDEN_CHANNEL_NONE; }
    return pixels * 5u + (position.y * settings.frame.x + position.x) * FAR_HIDDEN_CHANNEL_FLOATS;
}

// Index of the hidden validity of `position` that the far surface hides alone,
// in the last float per pixel of the buffer of an eclipsed gather.
fn far_only_index(position: vec2<u32>) -> u32 {
    return output_layout_length() - settings.frame.x * settings.frame.y + position.y * settings.frame.x + position.x;
}

fn read_far_hidden(position: vec2<u32>) -> LensIntegral {
    let index = exact_output_index(position);
    let premul = vec4<f32>(output[index], output[index + 1u], output[index + 2u], output[index + 3u]);
    var valid = vec4<f32>(output[index + 4u]);
    let channels = far_hidden_channel_index(position);
    if channels != FAR_HIDDEN_CHANNEL_NONE {
        valid = vec4<f32>(output[channels], output[channels + 1u], output[channels + 2u], valid.w);
    }
    var far_only = 0.0;
    if ECLIPSED { far_only = output[far_only_index(position)]; }
    return LensIntegral(premul, valid, vec4<f32>(far_only));
}

// `far_background_at` for the discs of `splits_far`, with the gather and the hidden sources in one walk.
fn split_far_background(position: vec2<u32>) -> vec4<f32> {
    if settings.radius.x <= 0.0 { return vec4<f32>(0.0); }
    let pixel = vec2<f32>(position) + vec2<f32>(0.5);
    let near = sample_layer(pixel, 1.0, settings.samples.x, true);
    let center = sample_layer(pixel, 1.0, 1u, false);
    let blur = center_blur_weight(near, center);
    var far = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    var hidden = far;
    if blur > 0.0 {
        var occlusion = far_unoccluded();
        if far_tile_reach(position.x, position.y) > GATHER_MIN_COC {
            occlusion = far_occlusion_from_fill(position, settings.frame.xy, far_fill(position, vec2<u32>(0u), settings.frame.xy));
        }
        far = far_split(position, occlusion, &hidden);
    }
    return far_background_of(far, FarCenter(near, center, blur), hidden, 0.0);
}

// Far sources hidden at `position` by the far surface in front of them, or
// zero when no far source at the pixel lies behind other far surfaces.
fn far_hidden_at(position: vec2<u32>) -> LensIntegral {
    let none = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    if settings.radius.x <= 0.0 { return none; }
    let center = vec2<f32>(position) + vec2<f32>(0.5);
    let center_far = sample_layer(center, 1.0, 1u, false);
    let center_near = sample_layer(center, 1.0, settings.samples.x, true);
    if center_blur_weight(center_near, center_far) <= 0.0 { return none; }
    var occlusion = far_unoccluded();
    if far_tile_reach(position.x, position.y) > GATHER_MIN_COC {
        occlusion = far_occlusion_from_fill(position, settings.frame.xy, far_fill(position, vec2<u32>(0u), settings.frame.xy));
    }
    occlusion.eclipse = near_eclipse_range(position);
    return far_hidden_integral(position, occlusion, vec2<u32>(0u), settings.frame.xy);
}

@compute @workgroup_size(8, 8, 1)
fn adaptive_far_occlusion(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) own_group: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let group = own_group.xy + first_group();
    let pixel = exact_position(gid.xy + first_group() * 8u);
    if pixel.z != 0u { far_occlusion_pixel(pixel.xy); }
    if group_finished(group) { mark_completed(group, local_index, COMPLETION_FAR_OCCLUSION); }
}

// `far_background_at` for the discs of `fuses_far` and `fuses_far_moved`, with the gather, the fill and the hidden sources in one walk.
fn fused_far_background(position: vec2<u32>) -> vec4<f32> {
    if settings.radius.x <= 0.0 { return vec4<f32>(0.0); }
    let pixel = vec2<f32>(position) + vec2<f32>(0.5);
    let near = sample_layer(pixel, 1.0, settings.samples.x, true);
    let center = sample_layer(pixel, 1.0, 1u, false);
    let blur = center_blur_weight(near, center);
    var bins = FarBins();
    if blur > 0.0 {
        if fuses_far() { far_disc_bins(position, &bins); } else { far_moved_bins(position, &bins); }
    }
    return far_background_of_bins(position, FarCenter(near, center, blur), &bins);
}

// The far background of the pixel at `position`, whose far sources are in `bins`.
fn far_background_of_bins(position: vec2<u32>, center: FarCenter, bins: ptr<function, FarBins>) -> vec4<f32> {
    var far = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    var hidden = far;
    if center.blur > 0.0 {
        let scale = pixel_aspect_scale();
        var fill = array<f32, FAR_FILL_BINS>();
        for (var bin = 0u; bin < FAR_FILL_BINS; bin++) { fill[bin] = (*bins).weight[bin].y * scale.x * scale.y / PI; }
        fill[0] += far_focus_fill(vec2<f32>(position), settings.frame.xy);
        var occlusion = far_unoccluded();
        if far_tile_reach(position.x, position.y) > GATHER_MIN_COC { occlusion = far_occlusion_from_fill(position, settings.frame.xy, fill); }
        // Every source in the bins after the one that fills the lens is hidden.
        for (var bin = u32(max(occlusion.full - FAR_DEEPER_SOFT, 0.0)); bin < FAR_FILL_BINS; bin++) {
            let part = far_bin_hidden(f32(bin), occlusion);
            hidden.premul += (*bins).premul[bin] * part;
            hidden.valid += vec4<f32>((*bins).weight[bin].x * part);
        }
        far = LensIntegral((*bins).whole_premul, vec4<f32>((*bins).whole_valid), vec4<f32>((*bins).whole_valid));
    }
    return far_background_of(far, center, hidden, 0.0);
}

fn far_occlusion_pixel(position: vec2<u32>) {
    if position.x >= settings.frame.x || position.y >= settings.frame.y || !output_requested(position) { return; }
    if (fuses_far() || fuses_far_moved() || splits_far()) && any(settings.frame.xy > vec2<u32>(1u)) {
        var color: vec4<f32>;
        if splits_far() { color = split_far_background(position); } else { color = fused_far_background(position); }
        let slot = exact_output_index(position);
        output[slot] = color.x;
        output[slot + 1u] = color.y;
        output[slot + 2u] = color.z;
        output[slot + 3u] = color.w;
        return;
    }
    let hidden = far_hidden_at(position);
    let index = exact_output_index(position);
    if !ECLIPSED {
        // The far walk runs here rather than in the gather, whose register
        // budget it shared with the front walks.
        var background = vec4<f32>(0.0);
        if settings.radius.x > 0.0 {
            let center = vec2<f32>(position) + vec2<f32>(0.5);
            let center_near = sample_layer(center, 1.0, settings.samples.x, true);
            let center_far = sample_layer(center, 1.0, 1u, false);
            background = far_background_at(position, FarCenter(center_near, center_far, center_blur_weight(center_near, center_far)), hidden, 0.0);
        }
        output[index] = background.x;
        output[index + 1u] = background.y;
        output[index + 2u] = background.z;
        output[index + 3u] = background.w;
        return;
    }
    output[index] = hidden.premul.x;
    output[index + 1u] = hidden.premul.y;
    output[index + 2u] = hidden.premul.z;
    output[index + 3u] = hidden.premul.w;
    output[index + 4u] = hidden.valid.w;
    if ECLIPSED { output[far_only_index(position)] = hidden.presence.x; }
    let channels = far_hidden_channel_index(position);
    if channels != FAR_HIDDEN_CHANNEL_NONE {
        output[channels] = hidden.valid.x;
        output[channels + 1u] = hidden.valid.y;
        output[channels + 2u] = hidden.valid.z;
    }
}

// `sampled_weight`, or with `warped` below the largest float the weight of a lens disc at the astigmatic distance
// `warped` that `astigmatic_offset` gave: the same weight without warping the distance again.
fn astigmatic_disc_weight(warped: vec2<f32>, coc: f32, search_radius: f32, footprint: f32, destination: vec2<u32>, distance: vec2<f32>) -> vec4<f32> {
    if warped.x < 3.0e38 {
        let radius = abs(coc);
        return aperture_sample(coc, warped, footprint) * search_radius * search_radius / max(radius * radius, 0.25);
    }
    return sampled_weight(destination, distance, coc, search_radius, footprint);
}
fn sampled_weight(destination: vec2<u32>, distance: vec2<f32>, coc: f32, search_radius: f32, footprint: f32) -> vec4<f32> {
    let lens_active = (lens_flags() & (GLOBAL_USE_NON_UNIFORM | GLOBAL_AXIAL_ABERRATION)) != 0u;
    if !lens_active && (lens_flags() & GLOBAL_SIMPLE_DISC) != 0u {
        let radius = abs(coc);
        let shifted = distance * pixel_aspect_scale() + select(vec2<f32>(0.0), settings.radius.zw * radius, coc > 0.0);
        let coverage = clamp((radius - length(shifted)) / footprint + 0.5, 0.0, 1.0);
        return vec4<f32>(search_radius * search_radius / max(radius * radius, 0.25) * coverage);
    }
    return aperture_weight_with_footprint(destination, distance, coc, search_radius, footprint);
}
// Sampled counterpart of `far_fill`: the samples of `sampled_far_disc`, each of
// which fills the lens for the area it stands for.
fn sampled_far_fill(fill: ptr<function, array<f32, FAR_FILL_BINS>>, destination: vec2<u32>, count: u32, offset_base: u32, radius: f32, inner: f32) {
    let center = vec2<f32>(destination) + vec2<f32>(0.5);
    let extent = footprint_extent();
    for (var i = 0u; i < count; i++) {
        let offset_index = offset_base + i * 2u;
        let offset = vec2<f32>(sample_offsets[offset_index], sample_offsets[offset_index + 1u]) * radius;
        if length(offset) < inner { continue; }
        let sample = sample_layer(center + offset * extent, radius, count, false);
        let coc = abs(sample.coc);
        if sample.valid > 0.0 && coc > GATHER_MIN_COC {
            let area = PI * radius * radius / f32(max(count, 1u));
            far_fill_add(fill, far_fill_bin(coc), area * sample.valid * far_leaf_fill(coc, length(offset), vec2<f32>(1.0)));
        }
    }
}

// Weighted colour and weight sums of sampled far sources, and with ECLIPSED the
// same sums without the eclipse.
struct FarSum {
    sum: vec4<f32>,
    weight: vec4<f32>,
    unhidden_sum: vec4<f32>,
    unhidden_weight: vec4<f32>,
};

// Far sources sampled with the area-distributed pattern of `count` offsets at
// `offset_base`, scaled to the disc of `radius` around `destination` and
// squeezed into the bokeh footprint (`footprint_extent`), without the offsets
// inside `inner`, which a denser pass covers. Hidden sources are weighted out
// with `occlusion`. Each sample stands for the disc area over
// `count`, so passes with different counts add up.
fn sampled_far_disc(destination: vec2<u32>, count: u32, offset_base: u32, radius: f32, inner: f32, occlusion: FarOcclusion) -> FarSum {
    let center = vec2<f32>(destination) + vec2<f32>(0.5);
    let axis_count = select(1.0, select(8.0, 16.0, count >= 256u), count >= 64u);
    let sample_area = 1.0 / f32(max(count, 1u));
    let extent = footprint_extent();
    var result = FarSum(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    for (var i = 0u; i < count; i++) {
        let offset_index = offset_base + i * 2u;
        let pattern_offset = vec2<f32>(sample_offsets[offset_index], sample_offsets[offset_index + 1u]) * radius;
        if length(pattern_offset) < inner { continue; }
        let far_offset = pattern_offset * extent;
        let sample = sample_layer(center + far_offset, radius, count, false);
        if sample.valid > 0.0 && abs(sample.coc) > GATHER_MIN_COC {
            let weight = sampled_weight(destination, far_offset, sample.coc, radius, max(radius / axis_count, 1.0))
                * (sample_area * sample.valid);
            let hidden = far_source_hidden(destination, far_offset, abs(sample.coc), occlusion);
            let seen = weight * (1.0 - hidden.x);
            result.sum += sample.color * seen;
            result.weight += seen;
            if ECLIPSED {
                let unhidden = weight * (1.0 - hidden.y);
                result.unhidden_sum += sample.color * unhidden;
                result.unhidden_weight += unhidden;
            }
        }
    }
    return result;
}

// The far gather weights a source by the inverse square of its CoC, so the
// least blurred sources, which only reach the destination from close by,
// dominate near the destination. An area-distributed pattern over a wide far
// disc gives that close region a few filtered samples: a thin far band blurred
// by a few pixels lost its colour to the strongly blurred surfaces around it,
// and a less blurred silhouette drew ribs over the wide blur beside it. The
// disc of FAR_INNER_FRACTION of the far radius is
// therefore sampled separately with the smooth pattern and excluded from the
// wide pass. Both passes estimate the same area integral, so the split adds
// no seam.
const FAR_INNER_FRACTION: f32 = 0.25;

fn sampled_far_gather(destination: vec2<u32>, count: u32, offset_base: u32, far_radius: f32, eclipse: vec2<f32>) -> FarSum {
    let inner_radius = FAR_INNER_FRACTION * far_radius;
    var fill = array<f32, FAR_FILL_BINS>();
    fill[0] = far_focus_fill(vec2<f32>(destination), settings.frame.xy);
    sampled_far_fill(&fill, destination, count, offset_base, far_radius, inner_radius);
    sampled_far_fill(&fill, destination, settings.samples.x, settings.samples.z, inner_radius, 0.0);
    var occlusion = far_occlusion_from_fill(destination, settings.frame.xy, fill);
    occlusion.eclipse = eclipse;
    let outer = sampled_far_disc(destination, count, offset_base, far_radius, inner_radius, occlusion);
    let inner = sampled_far_disc(destination, settings.samples.x, settings.samples.z, inner_radius, 0.0, occlusion);
    return FarSum(outer.sum + inner.sum, outer.weight + inner.weight, outer.unhidden_sum + inner.unhidden_sum, outer.unhidden_weight + inner.unhidden_weight);
}

// A sampled pixel and the transmittance of its front layer, the blurred
// foreground: the part of everything under it that stays visible.
struct SampledColor {
    color: vec4<f32>,
    front_transmittance: f32,
};

// Pixels from the destination, in aspect-corrected distance, beyond which the support disc of CoC 2 weighs nothing:
// its radius, half the footprint of 1 and the inverse-foreground phase, far below a pixel. Only astigmatism moves
// sources further; weighing every sample against it cost 4 % of a catseye frame.
const SUPPORT_REACH: f32 = 4.0;

fn sampled_gather(destination: vec2<u32>, count: u32, offset_base: u32, near_radius: f32, far_radius: f32, source_value: vec4<f32>, center_near: LayerSample, center_far: LayerSample) -> SampledColor {
    let center = vec2<f32>(destination) + vec2<f32>(0.5);
    let lens_active = (lens_flags() & (GLOBAL_USE_NON_UNIFORM | GLOBAL_AXIAL_ABERRATION)) != 0u || (lens_flags() & GLOBAL_SIMPLE_DISC) == 0u;
    var local_sum = vec4<f32>(0.0);
    var local_weight = vec4<f32>(0.0);
    var support_weight = vec4<f32>(0.0);
    var occupied_support = vec4<f32>(0.0);
    var front_sum = vec4<f32>(0.0);
    var front_weight = vec4<f32>(0.0);
    var split_front_sum = vec4<f32>(0.0);
    var split_front_weight = vec4<f32>(0.0);
    var occupied_area = vec4<f32>(0.0);
    var available_area = vec4<f32>(0.0);
    var bins = NearBins(array<vec4<f32>, FAR_FILL_BINS>(), array<vec4<f32>, FAR_FILL_BINS>());
    // Area of the lens that shows near sources, in bins of their CoC, and the largest CoC that reaches this pixel.
    var near_area = array<f32, FAR_FILL_BINS>();
    var presence = 1.0;
    let axis_count = select(1.0, select(8.0, 16.0, count >= 256u), count >= 64u);
    let extent = footprint_extent();
    let center_blur = center_blur_weight(center_near, center_far);
    // A foreground disc lies shifted by its phase (`disc_phase`); a pattern centred on the destination left part of
    // it unsampled and drew the near blur up to a pixel off Accurate's.
    let near_phase = disc_phase(1.0) * near_radius / pixel_aspect_scale();
    let astigmatic = !PLAIN_CIRCLE && (lens_flags() & GLOBAL_USE_NON_UNIFORM) != 0u && (non_uniform_flags() & 0x10u) != 0u;
    // Astigmatism alone on a lens disc: one warp per sample serves its three weights.
    let astigmatic_disc = astigmatic && non_uniform_flags() == 0x10u
        && (lens_flags() & (GLOBAL_SIMPLE_DISC | GLOBAL_AXIAL_ABERRATION)) == GLOBAL_SIMPLE_DISC;
    for (var i = 0u; i < count; i++) {
        let offset_index = offset_base + i * 2u;
        let offset = vec2<f32>(sample_offsets[offset_index], sample_offsets[offset_index + 1u]);
        if near_radius > 0.5 {
            let pattern_radius = length(offset);
            let area_weight = 2.0 * pattern_radius * pattern_radius;
            let near_offset = offset * (near_radius * pattern_radius) * extent - near_phase;
            let position = center + near_offset;
            let sample_radius = near_radius * pattern_radius * 1.41421356237;
            let footprint = sample_radius / axis_count;
            let sample = sample_layer(position, sample_radius, count, true);
            var warped = vec2<f32>(3.402823e38);
            if astigmatic_disc { warped = near_offset + astigmatic_offset(destination, near_offset); }
            let optical_radius = abs(sample.coc);
            let front_fraction = smoothstep(1.0, 2.0, optical_radius);
            if inside_frame(position) {
                let potential = astigmatic_disc_weight(warped, near_radius, near_radius, footprint, destination, near_offset) * area_weight;
                available_area += potential;
                occupied_area += potential * (sample.valid * front_fraction);
                if front_fraction > 0.0 { near_area[min(u32(far_fill_bin(optical_radius) + 0.5), FAR_FILL_BINS - 1u)] += potential.w * sample.valid * front_fraction; }
                if astigmatic || length(near_offset * pixel_aspect_scale()) <= SUPPORT_REACH {
                    let support = astigmatic_disc_weight(warped, 2.0, near_radius, 1.0, destination, near_offset) * area_weight;
                    support_weight += support;
                    occupied_support += support * sample.valid;
                }
            }
            if sample.valid > 0.0 && optical_radius > 0.5 {
                let weight = astigmatic_disc_weight(warped, sample.coc, near_radius, footprint, destination, near_offset) * (sample.valid * area_weight);
                let local = weight * (1.0 - front_fraction);
                let front = weight * front_fraction;
                local_sum += sample.color * local;
                local_weight += local;
                front_sum += sample.color * front;
                front_weight += front;
                if front.w > 0.0 { presence = max(presence, optical_radius); }
                if front_fraction > 0.0 { near_bins_add(&bins, optical_radius, sample.color * front, front); }
                if front_fraction < 1.0 {
                    split_front_sum += sample.color * front;
                    split_front_weight += front;
                }
            }
        }
    }
    var far = FarSum(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    if center_blur > 0.0 && far_radius > GATHER_MIN_COC {
        far = sampled_far_gather(destination, count, offset_base, far_radius, near_eclipse_range(destination));
    }
    let far_sum = far.sum;
    var far_weight = far.weight;
    if !lens_active {
        local_weight = vec4<f32>(local_weight.w);
        support_weight = vec4<f32>(support_weight.w);
        occupied_support = vec4<f32>(occupied_support.w);
        front_weight = vec4<f32>(front_weight.w);
        occupied_area = vec4<f32>(occupied_area.w);
        available_area = vec4<f32>(available_area.w);
        far_weight = vec4<f32>(far_weight.w);
    }
    var local_result = vec4<f32>(0.0);
    var local_cover = vec4<f32>(0.0);
    var local_hides = vec4<f32>(0.0);
    if local_weight.w > 0.0 && support_weight.w > 0.0 {
        let coverage = clamp(local_weight / max(support_weight, vec4<f32>(1.0e-6)), vec4<f32>(0.0), vec4<f32>(1.0));
        let occupancy = clamp(occupied_support / max(support_weight, vec4<f32>(1.0e-6)), vec4<f32>(0.0), vec4<f32>(1.0));
        var fill: vec4<f32>;
        for (var channel = 0u; channel < 4u; channel++) { fill[channel] = smoothstep(0.99, 1.0, occupancy[channel]); }
        local_cover = coverage * (vec4<f32>(1.0) - fill) + fill;
        local_result = local_sum / max(local_weight, vec4<f32>(1.0e-6)) * local_cover;
        let local_alpha = channel_alpha(local_result.w, local_cover);
        local_result /= max(local_alpha, vec4<f32>(1.0));
        local_result.w = clamp(local_result.w, 0.0, 1.0);
        local_hides = clamp(local_alpha, vec4<f32>(0.0), vec4<f32>(1.0));
    }
    var front_result = vec4<f32>(0.0);
    var front_hides = vec4<f32>(0.0);
    var front_cover = vec4<f32>(0.0);
    if front_weight.w > 0.0 && available_area.w > 0.0 {
        let occupancy = occupied_area / max(available_area, vec4<f32>(1.0e-6));
        let fill = front_interior_blend(occupancy);
        let denominator = available_area * (vec4<f32>(1.0) - fill) + front_weight * fill;
        front_result = front_sum / max(denominator, vec4<f32>(1.0e-6));
        front_cover = front_weight / max(denominator, vec4<f32>(1.0e-6));
        // As in `exact_pixel`.
        let sum = front_weight.w / available_area.w;
        let layers = smoothstep(NEAR_SAMPLED_LAYERS_FROM, NEAR_SAMPLED_LAYERS_FULL, sum);
        if layers > NEAR_LAYERS_LEAST {
            let ordered = near_ordered(&bins, available_area);
            front_result = mix(front_result, ordered.premul, layers);
            front_cover = mix(front_cover, ordered.valid, layers);
        }
        var alike = vec2<f32>(0.0);
        for (var bin = 0u; bin < FAR_FILL_BINS; bin++) {
            let ratio = GATHER_MIN_COC * exp2(f32(bin) / FAR_FILL_BINS_PER_OCTAVE) / presence;
            alike += near_area[bin] * vec2<f32>(smoothstep(NEAR_OTHER_COC, NEAR_ALIKE_COC, ratio), 1.0);
        }
        let closed = near_closed(sum, alike, presence, fill);
        front_result *= closed;
        front_cover *= closed;
        var renormal = 1.0;
        if front_result.w > 1.0 { renormal = 1.0 / front_result.w; }
        let front_alpha = channel_alpha(front_result.w, front_cover);
        front_result /= max(front_alpha, vec4<f32>(1.0));
        front_result.w = clamp(front_result.w, 0.0, 1.0);
        front_hides = clamp(front_alpha, vec4<f32>(0.0), vec4<f32>(1.0));
        // A pixel of optical radius 1 to 2 is split between the local and the front layer. The local result is
        // normalised by its own share and so carries the whole pixel; under `over` the front then added its share
        // again wherever the pixel is transparent. Keep only the local share beside the front share of the same
        // pixels: `split_cover` is their geometric front share and `split_alpha` its alpha, equal when opaque.
        let split_cover = clamp(split_front_weight.w / max(denominator.w, 1.0e-6) * renormal, 0.0, 1.0);
        let split_alpha = clamp(split_front_sum.w / max(denominator.w, 1.0e-6) * renormal, 0.0, split_cover);
        let split = (1.0 - split_cover) / max(1.0 - split_alpha, 1.0e-3);
        local_result *= split;
        local_hides *= split;
    }
    var far_background = vec4<f32>(0.0);
    var unknown = vec4<f32>(0.0);
    if far_weight.w > FAR_MIN_VALID { far_background = far_sum / max(far_weight, vec4<f32>(1.0e-6)); }
    else if center_near.valid > 0.0 && center_far.valid > 0.0 { far_background = center_far.color; }
    else {
        unknown = unknown_part(center_blur, front_cover, local_cover);
        if unknown.w > UNKNOWN_MIN_OPEN {
            let below = surface_below(center, center_near.coc);
            if below.valid > 0.0 {
                far_background = below.color;
                unknown = vec4<f32>(0.0);
            }
        }
    }
    if ECLIPSED && far_weight.w < far.unhidden_weight.w {
        let unhidden = far.unhidden_sum / max(far.unhidden_weight, vec4<f32>(1.0e-6));
        far_background = eclipsed_far_color(far_background, unhidden, far_weight / max(far.unhidden_weight, vec4<f32>(1.0e-6)), front_result.w);
    }
    // A centre that the local layer gathers is in it already: its own source fills only the local layer's geometric
    // gap, not the gap its transparency leaves, which counted a transparent pixel twice. Opaque content is unchanged.
    var source_gap = vec4<f32>(1.0) - local_hides;
    if center_near.valid > 0.0 && abs(center_near.coc) > GATHER_MIN_COC { source_gap = vec4<f32>(1.0) - local_cover; }
    let under = under_front(source_value, center_near, center_far, center_blur, local_result, local_hides, source_gap, far_background);
    var color = front_result + under * (vec4<f32>(1.0) - front_hides);
    if unknown.w > 0.0 { color = without_unknown(color, unknown); }
    return SampledColor(preserve_source_alpha_coverage(color, source_value), 1.0 - front_result.w);
}
fn sampled_pixel(position: vec2<u32>) -> SampledColor {
    let center = vec2<f32>(position) + vec2<f32>(0.5);
    let source_value = textureLoad(source, vec2<i32>(position), 0);
    let class_position = (position + settings.tile_origin) / 16u;
    let tile_class = tile_classes[class_position.y * settings.frame.z + class_position.x];
    if settings.radius.x <= 0.0 || ((lens_flags() & (GLOBAL_SIMPLE_DISC | GLOBAL_USE_NON_UNIFORM | GLOBAL_AXIAL_ABERRATION)) == GLOBAL_SIMPLE_DISC && tile_class == 0u) { return SampledColor(source_value, 1.0); }
    let center_near = sample_layer(center, 1.0, settings.samples.x, true);
    let center_far = sample_layer(center, 1.0, 1u, false);
    var near_radius = clamp(tile_radius(position.x, position.y, 0u), 0.0, settings.radius.x);
    var far_radius = abs(center_far.coc);
    let tile_count = settings.frame.z * settings.frame.w;
    if arrayLength(&near_search_radii) >= tile_count * 2u { far_radius = max(tile_radius(position.x, position.y, tile_count), far_radius); }
    far_radius = clamp(far_radius, 0.0, settings.radius.x);
    if (lens_flags() & GLOBAL_USE_NON_UNIFORM) != 0u && (non_uniform_flags() & 0x10u) != 0u {
        // The search radii reach as far as the warp lets each source (`astigmatic_reach` on the CPU); the samples
        // must cover that reach from here, within the largest radius.
        let real = vec2<f32>(lens.full_region.xy) + center;
        let reach = astigmatic_reach(real - settings.radius.x, real + settings.radius.x);
        near_radius = select(settings.radius.x, min(near_radius * reach, settings.radius.x), reach < 3.0e38);
        far_radius = select(max(settings.radius.x, 1.0), min(far_radius * reach, max(settings.radius.x, 1.0)), reach < 3.0e38);
    }
    // Every tile takes the detail pattern. Over a wide blur the smooth pattern's samples lie a fifth of the radius
    // apart, and texture the classifier calls smooth aliased into blotches up to 13 % off the exact render.
    return sampled_gather(position, settings.samples.y, settings.samples.w, near_radius, far_radius, source_value, center_near, center_far);
}
@compute @workgroup_size(8, 8, 1)
fn adaptive_convolution_sampled(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    sampled_gather_pixel(gid.xy);
    mark_completed(group.xy, local_index, COMPLETION_GATHER);
}

fn sampled_gather_pixel(position: vec2<u32>) {
    if position.x >= settings.frame.x || position.y >= settings.frame.y || !output_requested(position) { return; }
    let sampled = sampled_pixel(position);
    let index = (position.y * settings.frame.x + position.x) * 5u;
    output[index] = sampled.color.x;
    output[index + 1u] = sampled.color.y;
    output[index + 2u] = sampled.color.z;
    output[index + 3u] = sampled.color.w;
    // The fifth slot carries the front transmittance, which bounds how much
    // source detail the half-resolution Fast path adds back.
    output[index + 4u] = sampled.front_transmittance;
}

// Streaming uses source chunks in full-frame-local coordinates. Tree and
// texture indices remain chunk-local; origins are applied only for geometry.
struct AdaptiveStreamingSettings {
    source_origin: vec2<u32>,
    destination_origin: vec2<u32>,
    source_extent: vec2<u32>,
    output_extent: vec2<u32>,
    phase: u32,
    _padding: u32,
    full_extent: vec2<u32>,
};

@group(0) @binding(17) var<uniform> stream: AdaptiveStreamingSettings;

const STREAM_STRIDE: u32 = 254u;
// Slots of the front gather in bins, eight for each: colour and weight. The two after them hold the `near_alike` area.
const STREAM_NEAR_BINS: u32 = 88u;
const STREAM_NEAR_ALIKE: u32 = 248u;
const STREAM_SPLIT: u32 = 250u;

fn stream_output_index(position: vec2<u32>) -> u32 {
    return (position.y * stream.output_extent.x + position.x) * STREAM_STRIDE;
}

fn stream_add_vec4(base: u32, offset: u32, value: vec4<f32>) {
    output[base + offset] += value.x;
    output[base + offset + 1u] += value.y;
    output[base + offset + 2u] += value.z;
    output[base + offset + 3u] += value.w;
}

fn stream_read_vec4(base: u32, offset: u32) -> vec4<f32> {
    return vec4<f32>(output[base + offset], output[base + offset + 1u], output[base + offset + 2u], output[base + offset + 3u]);
}

fn stream_write_vec4(base: u32, offset: u32, value: vec4<f32>) {
    output[base + offset] = value.x;
    output[base + offset + 1u] = value.y;
    output[base + offset + 2u] = value.z;
    output[base + offset + 3u] = value.w;
}

// Slots 4 to 7 hold the colour of the near centre, which `under_front` shows in a pixel of two surfaces. Without a far
// centre they sum the colour of `surface_below_sum` over the source chunks, whose textures hold only their own pixels.
// Its weight then goes to slot 10, the red of the far centre: only a pixel without a far centre looks for that surface.
fn stream_center_phase(position: vec2<u32>, base: u32) {
    let source_local = stream.destination_origin - stream.source_origin + position;
    let center = vec2<f32>(source_local) + vec2<f32>(0.5);
    let source_value = textureSampleLevel(source, linear_sampler, texture_uv(center), 0.0);
    let center_near = sample_layer(center, 1.0, settings.samples.x, true);
    let center_far = sample_layer(center, 1.0, 1u, false);
    let global_position = stream.destination_origin + position;
    let far_reach = far_tile_reach(global_position.x, global_position.y);
    stream_write_vec4(base, 0u, source_value);
    stream_write_vec4(base, 4u, select(vec4<f32>(0.0), center_near.color, center_far.valid > 0.0));
    output[base + 8u] = center_near.coc;
    output[base + 9u] = center_near.valid;
    stream_write_vec4(base, 10u, center_far.color);
    output[base + 14u] = center_far.coc;
    output[base + 15u] = center_far.valid;
    stream_write_vec4(base, 16u, vec4<f32>(0.0, 0.0, far_reach, 0.0));
}

// Slot 64 holds the channels that far sources reach, as bits. With ECLIPSED
// slots 19 and 65 to 67 sum the colour of the hidden far sources, and slot 17
// the validity that the far surface hides alone.
//
// Whether far sources can hide each other at the accumulator `base`. Slot 16
// sums the hidden far validity over the source chunks for the final
// `far_visible_color` and slot 18 holds the far tile reach. The bins of the far
// fill accumulate in slots 68 to 87, whose first four the final phase
// overwrites with the result.
fn stream_far_occluded(base: u32) -> bool {
    let center_near = LayerSample(stream_read_vec4(base, 4u), output[base + 8u], output[base + 9u]);
    let center_far = LayerSample(stream_read_vec4(base, 10u), output[base + 14u], output[base + 15u]);
    return center_blur_weight(center_near, center_far) > 0.0 && output[base + 18u] > GATHER_MIN_COC;
}

@compute @workgroup_size(8, 8, 1)
fn adaptive_convolution_stream_high(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local = gid.xy;
    if local.x >= stream.output_extent.x || local.y >= stream.output_extent.y { return; }
    let base = stream_output_index(local);
    let destination = stream.destination_origin + local;
    if stream.phase == 0u {
        let front = integrate_disk(destination, 1.0, 1.0, true, stream.source_origin, stream.source_extent);
        if stream_far_occluded(base) {
            var fill = far_fill(destination, stream.source_origin, stream.source_extent);
            for (var bin = 0u; bin < FAR_FILL_BINS; bin++) { output[base + 68u + bin] += fill[bin]; }
        }
        if front.valid.w > 0.0 {
            var bins = NearBins(array<vec4<f32>, FAR_FILL_BINS>(), array<vec4<f32>, FAR_FILL_BINS>());
            near_disc_bins(destination, stream.source_origin, stream.source_extent, &bins);
            for (var bin = 0u; bin < FAR_FILL_BINS; bin++) {
                stream_add_vec4(base, STREAM_NEAR_BINS + bin * 8u, bins.premul[bin]);
                stream_add_vec4(base, STREAM_NEAR_BINS + bin * 8u + 4u, bins.valid[bin]);
            }
        }
        stream_add_vec4(base, 20u, front.premul);
        stream_add_vec4(base, 24u, front.valid);
        stream_write_vec4(base, 28u, max(stream_read_vec4(base, 28u), front.presence));
    } else if stream.phase == 1u {
        let front_presence = stream_read_vec4(base, 28u);
        let potential = integrate_potential(destination, front_presence, 1.0, stream.source_origin, stream.source_extent);
        let local_integral = integrate_local(destination, stream.source_origin, stream.source_extent);
        let center_near = LayerSample(stream_read_vec4(base, 4u), output[base + 8u], output[base + 9u]);
        let center_far = LayerSample(stream_read_vec4(base, 10u), output[base + 14u], output[base + 15u]);
        let center_blur = center_blur_weight(center_near, center_far);
        var far = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
        if center_blur > 0.0 {
            far = integrate_disk(destination, -1.0, 1.0, false, stream.source_origin, stream.source_extent);
            let occluded = stream_far_occluded(base);
            let eclipse = near_eclipse_range(destination);
            if occluded || eclipse.y > 0.0 {
                var occlusion = far_unoccluded();
                if occluded {
                    var fill = array<f32, FAR_FILL_BINS>();
                    for (var bin = 0u; bin < FAR_FILL_BINS; bin++) { fill[bin] = output[base + 68u + bin]; }
                    occlusion = far_occlusion_from_fill(destination, stream.full_extent, fill);
                }
                occlusion.eclipse = eclipse;
                let hidden = far_hidden_integral(destination, occlusion, stream.source_origin, stream.source_extent);
                far.premul -= hidden.premul;
                far.valid -= hidden.valid;
                output[base + 16u] += hidden.valid.w;
                if ECLIPSED {
                    output[base + 17u] += hidden.presence.x;
                    output[base + 19u] += hidden.premul.x;
                    output[base + 65u] += hidden.premul.y;
                    output[base + 66u] += hidden.premul.z;
                    output[base + 67u] += hidden.premul.w;
                }
            }
        }
        if center_near.valid > 0.0 && center_far.valid <= 0.0 {
            let below = surface_below_sum(vec2<f32>(destination) - vec2<f32>(stream.source_origin) + vec2<f32>(0.5), center_near.coc);
            stream_add_vec4(base, 4u, below.color);
            output[base + 10u] += below.valid;
        }
        let alike = near_alike(destination, front_presence.w, stream.source_origin, stream.source_extent);
        output[base + STREAM_NEAR_ALIKE] += alike.x;
        output[base + STREAM_NEAR_ALIKE + 1u] += alike.y;
        stream_add_vec4(base, 32u, potential.premul);
        stream_add_vec4(base, 36u, potential.valid);
        stream_add_vec4(base, 40u, local_integral.premul);
        stream_add_vec4(base, 44u, local_integral.local_weight);
        stream_add_vec4(base, 48u, local_integral.support_weight);
        stream_add_vec4(base, 52u, local_integral.occupied_support);
        stream_add_vec4(base, STREAM_SPLIT, local_integral.split_weight);
        stream_add_vec4(base, 56u, far.premul);
        stream_add_vec4(base, 60u, far.valid);
        output[base + 64u] = f32(u32(output[base + 64u]) | channel_bits(far.presence > vec4<f32>(0.0)));
    } else if stream.phase == 2u {
        stream_center_phase(local, base);
    } else {
        let source_value = stream_read_vec4(base, 0u);
        let center_near = LayerSample(stream_read_vec4(base, 4u), output[base + 8u], output[base + 9u]);
        var center_far = LayerSample(stream_read_vec4(base, 10u), output[base + 14u], output[base + 15u]);
        var below = LayerSample(vec4<f32>(0.0), 0.0, 0.0);
        if center_far.valid <= 0.0 {
            below = LayerSample(center_near.color, 0.0, center_far.color.x);
            center_far.color = vec4<f32>(0.0);
        }
        let front_premul = stream_read_vec4(base, 20u);
        let front_valid = stream_read_vec4(base, 24u);
        let potential_premul = stream_read_vec4(base, 32u);
        let potential_valid = stream_read_vec4(base, 36u);
        let occupancy = potential_premul / max(potential_valid, vec4<f32>(1.0e-6));
        let blend = front_interior_blend(occupancy);
        let denominator = potential_valid * (vec4<f32>(1.0) - blend) + front_valid * blend;
        var front_result = front_premul / max(denominator, vec4<f32>(1.0e-6));
        var front_cover = front_valid / max(denominator, vec4<f32>(1.0e-6));
        if front_valid.w > 0.0 && potential_valid.w > 0.0 {
            // As in `exact_pixel`.
            let sum = front_valid.w / max(potential_valid.w, 1.0e-6);
            let layers = smoothstep(NEAR_LAYERS_FROM, NEAR_LAYERS_FULL, sum);
            if layers > NEAR_LAYERS_LEAST {
                var bins = NearBins(array<vec4<f32>, FAR_FILL_BINS>(), array<vec4<f32>, FAR_FILL_BINS>());
                for (var bin = 0u; bin < FAR_FILL_BINS; bin++) {
                    bins.premul[bin] = stream_read_vec4(base, STREAM_NEAR_BINS + bin * 8u);
                    bins.valid[bin] = stream_read_vec4(base, STREAM_NEAR_BINS + bin * 8u + 4u);
                }
                let ordered = near_ordered(&bins, potential_valid);
                front_result = mix(front_result, ordered.premul, layers);
                front_cover = mix(front_cover, ordered.valid, layers);
            }
            if sum < 1.0 - 0.25 * NEAR_OPEN_NOISE && blend.w > 0.0 {
                let alike = vec2<f32>(output[base + STREAM_NEAR_ALIKE], output[base + STREAM_NEAR_ALIKE + 1u]);
                let closed = near_closed(sum, alike, stream_read_vec4(base, 28u).w, blend);
                front_result *= closed;
                front_cover *= closed;
            }
        }
        let front_alpha = channel_alpha(front_result.w, front_cover);
        front_result /= max(front_alpha, vec4<f32>(1.0));
        front_result.w = clamp(front_result.w, 0.0, 1.0);
        let front_hides = clamp(front_alpha, vec4<f32>(0.0), vec4<f32>(1.0));

        var local_premul = stream_read_vec4(base, 40u);
        var local_weight = stream_read_vec4(base, 44u);
        let support_weight = stream_read_vec4(base, 48u);
        var split_weight = stream_read_vec4(base, STREAM_SPLIT);
        let partly = partly_covered(center_near);
        if local_weight.w > 0.0 && center_near.valid > 0.0 {
            let share = local_share(destination, center_near.coc, support_weight, partly);
            local_premul *= share;
            local_weight *= share;
            split_weight *= share;
        }
        let split = split_share(split_weight, support_weight, front_cover) * partly;
        let occupied_support = stream_read_vec4(base, 52u);
        let local_color = local_premul / max(local_weight, vec4<f32>(LOCAL_LEAST));
        let local_coverage = split_coverage(clamp(local_weight / max(support_weight, vec4<f32>(1.0e-6)), vec4<f32>(0.0), vec4<f32>(1.0)), split);
        let local_occupancy = clamp(occupied_support / max(support_weight, vec4<f32>(1.0e-6)), vec4<f32>(0.0), vec4<f32>(1.0));
        let local_fill = vec4<f32>(smoothstep(0.99, 1.0, local_occupancy.x), smoothstep(0.99, 1.0, local_occupancy.y), smoothstep(0.99, 1.0, local_occupancy.z), smoothstep(0.99, 1.0, local_occupancy.w));
        let local_denominator = local_coverage * (vec4<f32>(1.0) - local_fill) + local_fill;
        var local_result = local_color * local_denominator;
        let local_alpha = channel_alpha(local_result.w, local_denominator);
        local_result /= max(local_alpha, vec4<f32>(1.0));
        local_result.w = clamp(local_result.w, 0.0, 1.0);

        let far_premul = stream_read_vec4(base, 56u);
        let far_valid = stream_read_vec4(base, 60u);
        let far_presence = u32(output[base + 64u]);
        let hidden_valid = output[base + 16u];
        var far_color_value = far_visible_color(far_premul, far_valid, hidden_valid, center_far.color);
        if ECLIPSED && hidden_valid != 0.0 {
            let hidden_premul = vec4<f32>(output[base + 19u], output[base + 65u], output[base + 66u], output[base + 67u]);
            // Channels of one lens hide nearly alike; the alpha validity stands for all of them.
            let hidden = vec4<f32>(hidden_valid);
            far_color_value = eclipsed_gather_color(
                far_premul, far_premul + hidden_premul, far_valid + hidden, hidden, output[base + 17u], center_far.color, front_result.w,
            );
        }
        var far_background = vec4<f32>(0.0);
        for (var channel = 0u; channel < 4u; channel++) {
            if (far_presence & (1u << channel)) != 0u { set_component(&far_background, channel, component(far_color_value, channel)); }
            else if center_near.valid > 0.0 && center_far.valid > 0.0 { set_component(&far_background, channel, component(center_far.color, channel)); }
        }
        let center_blur = center_blur_weight(center_near, center_far);
        var unknown = vec4<f32>(0.0);
        if far_valid.w + hidden_valid <= FAR_MIN_VALID && (center_near.valid <= 0.0 || center_far.valid <= 0.0) {
            unknown = unknown_part(center_blur, front_cover, select(vec4<f32>(0.0), local_denominator, local_weight.w > 0.0));
            if unknown.w > UNKNOWN_MIN_OPEN && below.valid > 0.0 {
                far_background = below.color / below.valid;
                unknown = vec4<f32>(0.0);
            }
        }
        let local_hides = clamp(local_alpha, vec4<f32>(0.0), vec4<f32>(1.0));
        var source_gap = vec4<f32>(1.0) - local_hides;
        if center_near.valid > 0.0 && abs(center_near.coc) > GATHER_MIN_COC && local_weight.w > 0.0 { source_gap = vec4<f32>(1.0) - clamp(local_denominator, vec4<f32>(0.0), vec4<f32>(1.0)); }
        let under = under_front(source_value, center_near, center_far, center_blur, local_result, local_hides, source_gap, far_background);
        var color = vec4<f32>(
            front_result.x + under.x * (1.0 - front_hides.x),
            front_result.y + under.y * (1.0 - front_hides.y),
            front_result.z + under.z * (1.0 - front_hides.z),
            front_result.w + under.w * (1.0 - front_result.w),
        );
        if unknown.w > 0.0 { color = without_unknown(color, unknown); }
        stream_write_vec4(base, 68u, preserve_source_alpha_coverage(color, source_value));
    }
}

// This independent entry point compacts final pixels without changing the gather layout.
@group(0) @binding(18) var<storage, read_write> compact: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn adaptive_stream_compact(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pixel = gid.x;
    if pixel >= arrayLength(&compact) / 4u { return; }
    let source = pixel * STREAM_STRIDE + 68u;
    let destination = pixel * 4u;
    compact[destination] = output[source];
    compact[destination + 1u] = output[source + 1u];
    compact[destination + 2u] = output[source + 2u];
    compact[destination + 3u] = output[source + 3u];
}

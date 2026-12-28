// Lateral chromatic aberration: aberrate spreads the colours along a line at every pixel, or moves them with Catmull-Rom.
// Diffusion and bloom: a mip pyramid that spreads light into a wide halo of Gaussian-like levels.
// downsample builds the pyramid, upsample_accumulate sums its levels from the coarsest up, and composite writes the
// frame. Pixels are RGBA f32 in rows; only RGB scatters. Texels outside a level drop out of every average.

struct Params {
    // Source width and height, then destination width and height, in texels.
    sizes: vec4<u32>,
    // x: weight of the destination level, y: weight of the coarser level, z: amount. aberrate: xy: full-frame pixel
    // of the window's first texel.
    weights: vec4<f32>,
    // x: bloom threshold, y: knee, z: 1 when only the light above the threshold scatters.
    bloom: vec4<f32>,
    // xy: lens centre in full-frame pixels, z: shift of a colour at place 1 at field height 1 in physical pixels, w: half the diagonal.
    lens: vec4<f32>,
    // x: gamma of the shift, yz: factors from pixel offsets to physical offsets.
    lateral: vec4<f32>,
    // xyz: places of red, green and blue along the shift, w: how far the light of each is blended, in the same units.
    colors: vec4<f32>,
    // xy: cosine and sine of the turn of the shift, z: field height up to which nothing moves, w: 1 to write the alphas.
    turn: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output_pixels: array<vec4<f32>>;

const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);
const KNEE_EPSILON: f32 = 1.0e-5;

// Share of a pixel that bloom scatters; the same formula as `highlight_share` in post.rs.
fn highlight_share(color: vec3<f32>) -> f32 {
    let luma = dot(color, LUMA);
    if luma <= 0.0 {
        return 0.0;
    }
    let threshold = params.bloom.x;
    let knee = params.bloom.y;
    let soft = clamp(luma - threshold + knee, 0.0, 2.0 * knee);
    let scattered = max(soft * soft / (4.0 * knee + KNEE_EPSILON), luma - threshold);
    return min(scattered / luma, 1.0);
}

// The light of one pixel that scatters: all of it, or the part above the threshold.
fn scattered_light(color: vec3<f32>) -> vec3<f32> {
    if params.bloom.z > 0.5 {
        return color * highlight_share(color);
    }
    return color;
}

// Weight of tap `tap` (0 to 3) of the [1 3 3 1] / 8 tent that halves a level.
fn down_weight(tap: i32) -> f32 {
    return select(1.0, 3.0, tap == 1 || tap == 2);
}

// Averages the 4x4 texels of `input_pixels` around each 2x2 block, so that the mean of the level is kept.
@compute @workgroup_size(8, 8, 1)
fn downsample(@builtin(global_invocation_id) id: vec3<u32>) {
    let source_size = vec2<i32>(params.sizes.xy);
    let target_size = vec2<u32>(params.sizes.zw);
    if id.x >= target_size.x || id.y >= target_size.y {
        return;
    }
    var sum = vec3<f32>(0.0);
    var total = 0.0;
    for (var row = 0; row < 4; row++) {
        let y = i32(id.y) * 2 + row - 1;
        for (var column = 0; column < 4; column++) {
            let x = i32(id.x) * 2 + column - 1;
            if x < 0 || y < 0 || x >= source_size.x || y >= source_size.y {
                continue;
            }
            let weight = down_weight(row) * down_weight(column);
            let color = input_pixels[u32(y) * u32(source_size.x) + u32(x)].rgb;
            sum += scattered_light(color) * weight;
            total += weight;
        }
    }
    output_pixels[id.y * target_size.x + id.x] = vec4<f32>(sum / total, 0.0);
}

// Weights of the four coarse texels that a fine pixel reads along one axis. The fine pixel lies `fraction` of a
// coarse texel past the first texel's neighbour; the weights are the (1 2 1) / 4 tent applied to a linear lookup.
fn up_weights(fraction: f32) -> vec4<f32> {
    return 0.25 * vec4<f32>(
        1.0 - fraction,
        2.0 - fraction,
        1.0 + fraction,
        fraction,
    );
}

// Reads the coarse level `input_pixels` at fine pixel (x, y) with a smooth, mean-preserving tent upsample.
fn upsample_at(x: u32, y: u32) -> vec3<f32> {
    let coarse_size = vec2<i32>(params.sizes.xy);
    let position = (vec2<f32>(f32(x), f32(y)) + 0.5) * 0.5 - 0.5;
    let base = vec2<i32>(floor(position));
    let fraction = position - floor(position);
    let weights_x = up_weights(fraction.x);
    let weights_y = up_weights(fraction.y);
    var sum = vec3<f32>(0.0);
    var total = 0.0;
    for (var row = 0; row < 4; row++) {
        let sample_y = base.y + row - 1;
        if sample_y < 0 || sample_y >= coarse_size.y {
            continue;
        }
        for (var column = 0; column < 4; column++) {
            let sample_x = base.x + column - 1;
            if sample_x < 0 || sample_x >= coarse_size.x {
                continue;
            }
            let weight = weights_y[row] * weights_x[column];
            sum += input_pixels[u32(sample_y) * u32(coarse_size.x) + u32(sample_x)].rgb * weight;
            total += weight;
        }
    }
    return sum / total;
}

// level = weight * level + coarser weight * upsampled coarser level, in place.
@compute @workgroup_size(8, 8, 1)
fn upsample_accumulate(@builtin(global_invocation_id) id: vec3<u32>) {
    let target_size = vec2<u32>(params.sizes.zw);
    if id.x >= target_size.x || id.y >= target_size.y {
        return;
    }
    let index = id.y * target_size.x + id.x;
    let level = output_pixels[index].rgb;
    output_pixels[index] = vec4<f32>(params.weights.x * level + params.weights.y * upsample_at(id.x, id.y), 0.0);
}

// frame = frame - amount * scattered light + amount * halo. Alpha stays.
@compute @workgroup_size(8, 8, 1)
fn composite(@builtin(global_invocation_id) id: vec3<u32>) {
    let target_size = vec2<u32>(params.sizes.zw);
    if id.x >= target_size.x || id.y >= target_size.y {
        return;
    }
    let index = id.y * target_size.x + id.x;
    let pixel = output_pixels[index];
    let amount = params.weights.z;
    let color = pixel.rgb - amount * scattered_light(pixel.rgb) + amount * upsample_at(id.x, id.y);
    output_pixels[index] = vec4<f32>(color, pixel.a);
}

// Catmull-Rom weights of the four texels around a sample that lies `fraction` past the second one.
fn cubic_weights(fraction: f32) -> vec4<f32> {
    let square = fraction * fraction;
    let cube = square * fraction;
    return vec4<f32>(
        -0.5 * cube + square - 0.5 * fraction,
        1.5 * cube - 2.5 * square + 1.0,
        -1.5 * cube + 2.0 * square + 0.5 * fraction,
        0.5 * cube - 0.5 * square,
    );
}

// The texel at (x, y), clamped to the window.
fn texel_at(x: i32, y: i32) -> vec4<f32> {
    let size = vec2<i32>(params.sizes.xy);
    return input_pixels[u32(clamp(y, 0, size.y - 1)) * u32(size.x) + u32(clamp(x, 0, size.x - 1))];
}

// Bicubic sample of one channel (x) and of alpha (y) at the centre of `texel` plus `delta` texels, limited to the range
// of the 2x2 nearest texels so that a highlight rings neither negative nor above itself. The weights depend on `delta`
// alone, so a window of the frame rounds exactly like the whole frame.
fn sample_channel(texel: vec2<i32>, delta: vec2<f32>, channel: u32) -> vec2<f32> {
    let base = texel + vec2<i32>(floor(delta));
    let fraction = delta - floor(delta);
    let weights_x = cubic_weights(fraction.x);
    let weights_y = cubic_weights(fraction.y);
    var sum = vec2<f32>(0.0);
    var low = vec2<f32>(3.4e38);
    var high = vec2<f32>(-3.4e38);
    for (var row = 0; row < 4; row++) {
        for (var column = 0; column < 4; column++) {
            let read = texel_at(base.x + column - 1, base.y + row - 1);
            let value = vec2<f32>(read[channel], read.a);
            sum += weights_y[row] * weights_x[column] * value;
            if row == 1 || row == 2 {
                if column == 1 || column == 2 {
                    low = min(low, value);
                    high = max(high, value);
                }
            }
        }
    }
    return clamp(sum, low, high);
}

// Linear sample at the centre of `texel` plus `delta` texels.
fn sample_linear(texel: vec2<i32>, delta: vec2<f32>) -> vec4<f32> {
    let base = texel + vec2<i32>(floor(delta));
    let fraction = delta - floor(delta);
    let above = mix(texel_at(base.x, base.y), texel_at(base.x + 1, base.y), fraction.x);
    let below = mix(texel_at(base.x, base.y + 1), texel_at(base.x + 1, base.y + 1), fraction.x);
    return mix(above, below, fraction.y);
}

// A colour of the picture, and the alpha that belongs to it: that of red, green and blue.
struct Fringe {
    color: vec3<f32>,
    alpha: vec3<f32>,
}

// Blends the picture along the line of the shift. Content seen at -shift * t lands here, and each colour takes the part
// of the line around its place with a soft bump of weights. The bumps of evenly spaced colours add up to an even white
// line. The steps are at most a texel, and at least four to a bump. They are counted from the pixel itself and the
// weights end at 0, so neither the first nor the last step appears suddenly from one pixel to the next.
fn blend_along(texel: vec2<i32>, shift: vec2<f32>) -> Fringe {
    let places = params.colors.xyz;
    let reach = params.colors.w;
    let step = min(1.0 / length(shift), 0.5 * reach);
    let first = i32(ceil((min(places.x, min(places.y, places.z)) - reach) / step));
    let last = i32(floor((max(places.x, max(places.y, places.z)) + reach) / step));
    var color = vec3<f32>(0.0);
    var alpha = vec3<f32>(0.0);
    var total = vec3<f32>(0.0);
    for (var index = first; index <= last; index++) {
        let place = f32(index) * step;
        let near = clamp(1.0 - abs(vec3<f32>(place) - places) / reach, vec3<f32>(0.0), vec3<f32>(1.0));
        let weight = near * near * (3.0 - 2.0 * near);
        let value = sample_linear(texel, -place * shift);
        color += weight * value.rgb;
        alpha += weight * value.a;
        total += weight;
    }
    return Fringe(color / total, alpha / total);
}

// Three separate copies of the picture, one for each colour, for a shift without a blend.
fn move_colors(texel: vec2<i32>, shift: vec2<f32>, pixel: vec4<f32>) -> Fringe {
    var fringe = Fringe(pixel.rgb, pixel.aaa);
    for (var channel = 0u; channel < 3u; channel++) {
        let place = params.colors[channel];
        if place != 0.0 {
            let value = sample_channel(texel, -place * shift, channel);
            fringe.color[channel] = value.x;
            fringe.alpha[channel] = value.y;
        }
    }
    return fringe;
}

// Each colour samples the image against the shift, so that a colour at place 1 lands outward by it and one at -1
// inward. Alpha is copied. When wanted, the alpha that belongs to each colour goes into the second half of the output.
@compute @workgroup_size(8, 8, 1)
fn aberrate(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<u32>(params.sizes.xy);
    if id.x >= size.x || id.y >= size.y {
        return;
    }
    let pixel = input_pixels[id.y * size.x + id.x];
    let centre = params.lens.xy;
    let origin = params.weights.xy;
    let offset = vec2<f32>(f32(id.x) + 0.5, f32(id.y) + 0.5) + origin - centre;
    let aspect = params.lateral.yz;
    let distance = length(offset * aspect);
    var fringe = Fringe(pixel.rgb, pixel.aaa);
    let kept = params.turn.z;
    let height = max(distance / params.lens.w - kept, 0.0) / (1.0 - kept);
    if height > 0.0 {
        let length_here = params.lens.z * pow(height, params.lateral.x);
        let outward = offset * (length_here / distance);
        // A turn against the clock as seen, with y down, measured in physical distances.
        let across = vec2<f32>(outward.y * aspect.y / aspect.x, -outward.x * aspect.x / aspect.y);
        let shift = params.turn.x * outward + params.turn.y * across;
        if params.colors.w > 0.0 && dot(shift, shift) > 0.0 {
            fringe = blend_along(vec2<i32>(id.xy), shift);
        } else {
            fringe = move_colors(vec2<i32>(id.xy), shift, pixel);
        }
    }
    let index = id.y * size.x + id.x;
    output_pixels[index] = vec4<f32>(fringe.color, pixel.a);
    if params.turn.w > 0.5 {
        output_pixels[size.x * size.y + index] = vec4<f32>(fringe.alpha, pixel.a);
    }
}

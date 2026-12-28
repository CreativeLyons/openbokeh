// One walk of the tree for a whole tile, for the image apertures of `image_tree`. This file is compiled behind
// `adaptive_convolution.wgsl`, and only for a GPU: its threads wait for each other, which those of the CPU build cannot.
//
// The pixels of a tile all take the same path through the tree, so each of them used to load the same nodes and to decide
// the same about them. Here the 64 threads of a tile take 64 nodes at a time and each decides about one. After every such
// step each pixel adds up what the step found, with its own weights. The far sources that other far surfaces hide are added
// up in the same walk, where they took a second one.
//
// Workgroup memory is what limits how many tiles run at once: a list of everything that a tile finds, in 14 KB, made the
// gather slower than no tile walk at all. What is here takes 10 KB.

// Nodes that wait to be looked at. The walk takes the last ones first, and one at a time when it is down to
// `TILE_RESERVE`: a node leaves at most three more than it takes, once per level, and a tree has up to 16 levels.
const TILE_SLOTS: u32 = 512u;
const TILE_RESERVE: u32 = 64u;
const TILE_THREADS: u32 = 64u;
const TILE_NONE: u32 = 0xffffffffu;
// A found node and, from this bit on, how `image_decide` weighs it.
const TILE_KIND_SHIFT: u32 = 28u;

var<workgroup> tile_stack: array<u32, TILE_SLOTS>;
// Per thread the node that it found in this step, and how many children and single pixels it adds to the lists.
var<workgroup> tile_found: array<u32, TILE_THREADS>;
var<workgroup> tile_counts: array<vec2<u32>, TILE_THREADS>;
// The single pixels of a step that reach the tile: place, CoC, validity and colour.
var<workgroup> tile_leaf_place: array<u32, 256>;
var<workgroup> tile_leaf_coc: array<f32, 256>;
var<workgroup> tile_leaf_valid: array<f32, 256>;
var<workgroup> tile_leaf_color: array<vec4<f32>, 256>;

// The tile whose pixels share the walk of `destination`: its corner and its side. The first of two gathers takes every
// second pixel of a tile twice as wide.
fn image_tile(destination: vec2<u32>) -> vec3<u32> {
    if SPARSE_GATHER && (sparse_block(destination) & BLOCK_EVEN) != 0u {
        return vec3<u32>(destination / BLOCK_SIDE * BLOCK_SIDE, BLOCK_SIDE);
    }
    return vec3<u32>(destination / IMAGE_TILE * IMAGE_TILE, IMAGE_TILE);
}

// What a tile walk gathered for the pixel of one thread, if it ran: the layer, and the part of it that far surfaces hide.
struct TileSums {
    ready: bool,
    whole: LensIntegral,
    hidden: LensIntegral,
};

fn tile_empty() -> TileSums {
    let none = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    return TileSums(false, none, none);
}

// Whether the threads of the group at `tile` write the pixels of that tile. Those of a sparse tile write pixels of its
// neighbours as well, which take other paths through the tree. The corners tell: a sparse tile leaves only its first
// pixel in place.
fn tile_in_place(tile: vec2<u32>) -> bool {
    if SPARSE_GATHER { return true; }
    for (var corner = 0u; corner < 4u; corner++) {
        let position = tile + vec2<u32>(corner & 1u, corner >> 1u) * (IMAGE_TILE - 1u);
        if any(exact_position(position) != vec3<u32>(position, 1u)) { return false; }
    }
    return true;
}

// Whether any thread of the group asks for `wanted`.
fn tile_any(wanted: bool, local_index: u32) -> bool {
    tile_found[local_index] = u32(wanted);
    workgroupBarrier();
    var any_wanted = 0u;
    for (var i = 0u; i < TILE_THREADS; i++) { any_wanted |= tile_found[i]; }
    workgroupBarrier();
    return any_wanted != 0u;
}

// What a step of a walk leaves for the pixels: the nodes that wait now, and how many entries of `tile_found` and single
// pixels it found.
struct TileStep {
    open: u32,
    taken: u32,
    leaves: u32,
};

// Takes the next of the `open` nodes that wait and puts what they hold on the lists.
fn tile_step(walk: ImageWalk, open: u32, local_index: u32, sign_value: f32, near_tree: bool, scale: f32) -> TileStep {
    let room = max(TILE_SLOTS - TILE_RESERVE, open) - open;
    let taken = min(min(open, TILE_THREADS), max(room / 3u, 1u));

    // Decide about one node.
    var found = TILE_NONE;
    var children = vec4<u32>(0u);
    var child_count = 0u;
    var places = vec4<u32>(0u);
    var cocs = vec4<f32>(0.0);
    var valids = vec4<f32>(0.0);
    var inverses = vec4<f32>(0.0);
    var place_count = 0u;
    if local_index < taken {
        let reference = tile_stack[open - 1u - local_index];
        let node = load_node(reference, near_tree);
        let kind = image_decide(walk, node, reference, sign_value, near_tree, 0.0, scale);
        if kind != IMAGE_SKIP && kind != IMAGE_PARTS { found = reference | (kind << TILE_KIND_SHIFT); }
        if kind == IMAGE_PARTS {
            var child = reference + 1u;
            while child < node.subtree_end {
                children[child_count] = child;
                child_count += 1u;
                child = topology[child].z;
            }
            for (var part = 0u; part < 4u; part++) {
                if !has_leaf(node, part) { continue; }
                let place = leaf_position(node, part);
                let pixel = load_leaf_meta(place, near_tree);
                if pixel.valid <= 0.0 || pixel.coc <= 0.5 { continue; }
                if !walk.warped {
                    // Out of reach of the whole tile.
                    let at = vec2<f32>(place) + walk.shift * pixel.coc * scale;
                    let away = max(max(at - walk.tile_high, walk.tile_low - at), vec2<f32>(0.0)) * walk.round;
                    let reach = max(pixel.coc * scale, 0.5) + 0.51;
                    if dot(away, away) >= reach * reach { continue; }
                }
                places[place_count] = place.x | (place.y << 16u);
                cocs[place_count] = pixel.coc;
                valids[place_count] = pixel.valid;
                inverses[place_count] = pixel.premul.x;
                place_count += 1u;
            }
        }
    }
    tile_found[local_index] = found;
    tile_counts[local_index] = vec2<u32>(child_count, place_count);
    workgroupBarrier();

    // Put its parts on the lists, in the order of the threads: in the order in which they arrive, no two renders
    // would add up alike to the last bit.
    var before = vec2<u32>(0u);
    var total = vec2<u32>(0u);
    for (var i = 0u; i < taken; i++) {
        if i == local_index { before = total; }
        total += tile_counts[i];
    }
    for (var i = 0u; i < child_count; i++) { tile_stack[open - taken + before.x + i] = children[i]; }
    for (var i = 0u; i < place_count; i++) {
        let slot = before.y + i;
        tile_leaf_place[slot] = places[i];
        tile_leaf_coc[slot] = cocs[i];
        tile_leaf_valid[slot] = valids[i];
        tile_leaf_color[slot] = load_leaf_color(vec2<u32>(places[i] & 0xffffu, places[i] >> 16u), near_tree) * inverses[i];
    }
    workgroupBarrier();
    return TileStep(open - taken + total.x, taken, total.y);
}

// The weight at `destination` of the single pixel `index` of the last step, for the channels of `channels`, as `image_leaf`
// gives it.
fn tile_leaf_weight(index: u32, destination: vec2<u32>, sign_value: f32, scale: f32, channels: vec4<f32>) -> vec4<f32> {
    let place = vec2<u32>(tile_leaf_place[index] & 0xffffu, tile_leaf_place[index] >> 16u);
    let coc = tile_leaf_coc[index];
    let distance = vec2<f32>(place) - vec2<f32>(destination);
    let radius = sign_value * coc * scale;
    let effects = non_uniform(destination, distance, sign_value * coc);
    if has_coma() { return coma_sample(destination, distance, radius) / max(radius * radius, 0.25) * channels * effects.opacity * tile_leaf_valid[index]; }
    return aperture_sample(radius, distance + effects.offset, 1.0) / max(radius * radius, 0.25) * channels * effects.opacity * tile_leaf_valid[index];
}

// Gathers one layer for the tile at `tile`, and the part of it that `occlusion` hides from this pixel if `hides`.
// All threads of the group have to call it; those that do not add only help to decide.
fn tile_walk(tile: vec2<u32>, destination: vec2<u32>, local_index: u32, adds: bool, sign_value: f32, near_tree: bool, hides: bool, occlusion: FarOcclusion) -> TileSums {
    var result = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    var hidden_sums = far_walk_empty();
    let clear = far_clear_coc(occlusion);
    // One walk per axial scale of the channels, as in `image_channels`.
    var scales = vec4<f32>(1.0);
    if is_axial_image_aperture() { scales = image_scales(sign_value); }
    var pending = CHANNEL_MASK;
    while pending != 0u {
        let scale = component(scales, firstTrailingBit(pending));
        let mask = channel_bits(scales == vec4<f32>(scale)) & pending;
        pending &= ~mask;
        let channels = channel_mask_vec(mask);
        let inverse_scale = 1.0 / (scale * scale);
        let walk = image_walk(tile, sign_value, near_tree, 0.0, scale, ANY_NODE_RATIO);
        if local_index == 0u { tile_stack[0] = 0u; }
        var open = 1u;
        workgroupBarrier();
        while open != 0u {
            let step = tile_step(walk, open, local_index, sign_value, near_tree, scale);
            open = step.open;

            // Add up what the step found.
            if adds {
                for (var i = 0u; i < step.leaves; i++) {
                    let coc = tile_leaf_coc[i];
                    let weights = tile_leaf_weight(i, destination, sign_value, scale, channels);
                    if all(weights <= vec4<f32>(0.0)) { continue; }
                    let premul = tile_leaf_color[i] * weights;
                    result.premul += premul;
                    result.valid += weights;
                    result.presence = max(result.presence, select(vec4<f32>(0.0), vec4<f32>(coc), weights > vec4<f32>(0.0)));
                    if hides && coc > clear {
                        let part = far_pixel_hidden(coc, occlusion);
                        hidden_sums.premul += premul * part;
                        hidden_sums.valid += weights * part;
                    }
                }
                for (var i = 0u; i < step.taken; i++) {
                    let entry = tile_found[i];
                    if entry == TILE_NONE { continue; }
                    let reference = entry & ((1u << TILE_KIND_SHIFT) - 1u);
                    let node = load_node(reference, near_tree);
                    let weight = image_node_weight(entry >> TILE_KIND_SHIFT, walk, node, destination, sign_value, 0.0, scale, channels) * inverse_scale;
                    result.premul += node.weighted_premul * weight;
                    result.valid += node.weighted_valid * weight;
                    result.presence = max(result.presence, select(vec4<f32>(0.0), vec4<f32>(node_presence(node)), weight > vec4<f32>(0.0)));
                    if !hides || node.coc_max <= clear { continue; }
                    let hidden = far_node_hidden(node, occlusion);
                    // Less than nothing of a source that counts more is hidden, see `far_deeper`.
                    if hidden > FAR_HIDDEN_UNKNOWN {
                        hidden_sums.premul += node.weighted_premul * weight * hidden;
                        hidden_sums.valid += node.weighted_valid * weight * hidden;
                    } else {
                        // Its sources are not all hidden alike.
                        hidden_sums = far_walk_add(hidden_sums, image_hidden_range(destination, occlusion, scale, mask, walk, reference, node.subtree_end));
                    }
                }
            }
            workgroupBarrier();
        }
    }
    return TileSums(true, result, LensIntegral(hidden_sums.premul, hidden_sums.valid, vec4<f32>(0.0)));
}

// Whether the tile at `tile` takes the walk on the side of `sign_value`. Every other one leaves it to its pixels.
fn tile_takes(tile: vec2<u32>, sign_value: f32) -> bool {
    return settings.radius.x > 0.0 && walks_image(sign_value) && all(settings.frame.xy > vec2<u32>(1u)) && tile_in_place(tile);
}

// Vectors that a thread leaves in `tile_leaf_color` at a time while the bins of all threads are added up, four bins each.
const TILE_FILL_PARTS: u32 = 4u;

// `far_fill` for all pixels of the tile at `tile` together. The fill takes every aperture for its plain disc, so a source
// inside the discs of all 64 pixels fills the same part of each lens. The threads add those up once, and each pixel walks
// only the nodes that the rims of the discs cross. The tile goes on below a node only where each of its pixels would. All
// threads have to call it; those that do not add only help. `tile` is as `image_tile` gives it.
fn tile_fill(tile: vec3<u32>, destination: vec2<u32>, local_index: u32, adds: bool) -> array<f32, FAR_FILL_BINS> {
    let low = vec2<f32>(tile.xy);
    let high = low + f32(tile.z - 1u);
    let scale = pixel_aspect_scale();
    var fill = array<f32, FAR_FILL_BINS>();
    var share = FillShare(0u, 0.0, 0.0);
    var group_fill = array<f32, FAR_FILL_BINS>();
    var group_share = share;
    if local_index == 0u { tile_stack[0] = 0u; }
    var open = 1u;
    workgroupBarrier();
    while open != 0u {
        let room = max(TILE_SLOTS - TILE_RESERVE, open) - open;
        let taken = min(min(open, TILE_THREADS), max(room / 3u, 1u));
        var found = TILE_NONE;
        var children = vec4<u32>(0u);
        var child_count = 0u;
        if local_index < taken {
            let reference = tile_stack[open - 1u - local_index];
            let node = load_node(reference, false);
            let lower = (vec2<f32>(node.bounds.xy) - high) * scale;
            let upper = (vec2<f32>(node.bounds.zw - vec2<u32>(1u)) - low) * scale;
            let closest = max(max(lower, vec2<f32>(0.0)), -upper);
            let farthest = max(abs(lower), abs(upper));
            let across = (high - low) * scale;
            // The least that the farthest distance can be for any single pixel.
            let nearest = max(farthest - across, 0.5 * (upper - lower - across));
            let outer = node.coc_max + 0.5;
            let inner = max(node.coc_min - 0.5, 0.0);
            let extent = node.bounds.zw - node.bounds.xy;
            let side = max(extent.x, extent.y);
            let leaves = (node.leaves >> 28u) != 0u;
            let one_bin = node.coc_max <= node.coc_min * FAR_FILL_NODE_RATIO;
            let inside = dot(farthest, farthest) <= inner * inner;
            // Whether some pixel takes the node as a whole, see `far_fill_range`.
            let size = upper - lower - across;
            let as_rim = edge_coc(node) >= FAR_FILL_RIM_SIDES * max(size.x, size.y) + FAR_FILL_RIM_SIDES;
            let some_whole = one_bin && (as_rim || dot(nearest, nearest) <= inner * inner);
            if node.weighted_valid <= 0.0 || dot(closest, closest) >= outer * outer {
                // Outside every disc.
            } else if inside && (side <= TILE_INNER_SIDE || leaves || one_bin) {
                far_fill_range(tile.xy, low, reference, node.subtree_end, &group_fill, &group_share);
            } else if side <= TILE_RIM_SIDE || leaves || some_whole {
                found = reference;
            } else {
                var child = reference + 1u;
                while child < node.subtree_end {
                    children[child_count] = child;
                    child_count += 1u;
                    child = topology[child].z;
                }
            }
        }
        tile_found[local_index] = found;
        tile_counts[local_index] = vec2<u32>(child_count, 0u);
        workgroupBarrier();
        var before = 0u;
        var total = 0u;
        for (var i = 0u; i < taken; i++) {
            if i == local_index { before = total; }
            total += tile_counts[i].x;
        }
        for (var i = 0u; i < child_count; i++) { tile_stack[open - taken + before + i] = children[i]; }
        open = open - taken + total;
        if adds {
            for (var i = 0u; i < taken; i++) {
                let reference = tile_found[i];
                if reference != TILE_NONE { far_fill_range(destination, vec2<f32>(destination), reference, topology[reference].z, &fill, &share); }
            }
        }
        workgroupBarrier();
    }
    far_fill_flush(&fill, share);
    far_fill_flush(&group_fill, group_share);
    fill[0] += far_focus_fill(vec2<f32>(destination), settings.frame.xy);

    // Add up what the threads found for all pixels.
    for (var first = 0u; first < FAR_FILL_BINS; first += 4u * TILE_FILL_PARTS) {
        for (var part = 0u; part < TILE_FILL_PARTS; part++) {
            var sums = vec4<f32>(0.0);
            for (var i = 0u; i < 4u; i++) {
                let bin = first + 4u * part + i;
                if bin < FAR_FILL_BINS { sums[i] = group_fill[bin]; }
            }
            tile_leaf_color[local_index * TILE_FILL_PARTS + part] = sums;
        }
        workgroupBarrier();
        for (var part = 0u; part < TILE_FILL_PARTS; part++) {
            var sums = vec4<f32>(0.0);
            for (var i = 0u; i < TILE_THREADS; i++) { sums += tile_leaf_color[i * TILE_FILL_PARTS + part]; }
            for (var i = 0u; i < 4u; i++) {
                let bin = first + 4u * part + i;
                if bin < FAR_FILL_BINS { fill[bin] += sums[i]; }
            }
        }
        workgroupBarrier();
    }
    return fill;
}

// The far pass of a tile: every pixel's far background, as `far_occlusion_pixel` leaves it for the gather. Returns false
// if the pixels have to do it themselves.
fn tile_far(tile: vec2<u32>, pixel_of_thread: vec3<u32>, local_index: u32) -> bool {
    // The eclipse of a far source depends on the pixel.
    if ECLIPSED || !tile_takes(tile, -1.0) { return false; }
    let position = pixel_of_thread.xy;
    var writes = pixel_of_thread.z != 0u && all(position < settings.frame.xy);
    if writes { writes = output_requested(position); }
    let pixel = vec2<f32>(position) + vec2<f32>(0.5);
    let near = sample_layer(pixel, 1.0, settings.samples.x, true);
    let center = sample_layer(pixel, 1.0, 1u, false);
    let blur = center_blur_weight(near, center);
    let adds = writes && blur > 0.0;
    var sums = tile_empty();
    if tile_any(adds, local_index) {
        // As in `far_hidden_at`.
        var occlusion = far_unoccluded();
        let fills = adds && far_tile_reach(position.x, position.y) > GATHER_MIN_COC;
        let around = image_tile(tile);
        if far_tile_reach(around.x, around.y) >= TILE_DISC_REACH {
            let fill = tile_fill(around, position, local_index, fills);
            if fills { occlusion = far_occlusion_from_fill(position, settings.frame.xy, fill); }
        } else if fills {
            occlusion = far_occlusion_from_fill(position, settings.frame.xy, far_fill(position, vec2<u32>(0u), settings.frame.xy));
        }
        sums = tile_walk(tile, position, local_index, adds, -1.0, false, occlusion.full < f32(FAR_FILL_BINS), occlusion);
    }
    if !writes { return true; }
    let background = far_background_of(sums.whole, FarCenter(near, center, blur), sums.hidden, 0.0);
    let index = exact_output_index(position);
    output[index] = background.x;
    output[index + 1u] = background.y;
    output[index + 2u] = background.z;
    output[index + 3u] = background.w;
    return true;
}

// The front layer around the pixel of each thread of a tile, as `integrate_disk` gathers it.
fn tile_near(tile: vec2<u32>, pixel_of_thread: vec3<u32>, local_index: u32) -> TileSums {
    if !tile_takes(tile, 1.0) { return tile_empty(); }
    let position = pixel_of_thread.xy;
    var adds = pixel_of_thread.z != 0u && all(position < settings.frame.xy);
    if adds { adds = output_requested(position); }
    if !tile_any(adds, local_index) { return tile_empty(); }
    return tile_walk(tile, position, local_index, adds, 1.0, true, false, far_unoccluded());
}

// `image_channel_bins` for the pixels of the tile at `tile` that add.
fn tile_near_bins(tile: vec2<u32>, destination: vec2<u32>, local_index: u32, adds: bool, bins: ptr<function, NearBins>) {
    var scales = vec4<f32>(1.0);
    if is_axial_image_aperture() { scales = image_scales(1.0); }
    var pending = CHANNEL_MASK;
    while pending != 0u {
        let scale = component(scales, firstTrailingBit(pending));
        let mask = channel_bits(scales == vec4<f32>(scale)) & pending;
        pending &= ~mask;
        let channels = channel_mask_vec(mask);
        let inverse_scale = 1.0 / (scale * scale);
        // A node whose CoCs belong in different bins is asked for its parts.
        let walk = image_walk(tile, 1.0, true, 0.0, scale, FAR_FILL_NODE_RATIO);
        if local_index == 0u { tile_stack[0] = 0u; }
        var open = 1u;
        workgroupBarrier();
        while open != 0u {
            let step = tile_step(walk, open, local_index, 1.0, true, scale);
            open = step.open;
            if adds {
                for (var i = 0u; i < step.leaves; i++) {
                    let weights = tile_leaf_weight(i, destination, 1.0, scale, channels);
                    if any(weights > vec4<f32>(0.0)) { near_bins_add(bins, tile_leaf_coc[i], tile_leaf_color[i] * weights, weights); }
                }
                for (var i = 0u; i < step.taken; i++) {
                    let entry = tile_found[i];
                    if entry == TILE_NONE { continue; }
                    let node = load_node(entry & ((1u << TILE_KIND_SHIFT) - 1u), true);
                    let weight = image_node_weight(entry >> TILE_KIND_SHIFT, walk, node, destination, 1.0, 0.0, scale, channels) * inverse_scale;
                    if any(weight > vec4<f32>(0.0)) { near_bins_add(bins, edge_coc(node), node.weighted_premul * weight, node.weighted_valid * weight); }
                }
            }
            workgroupBarrier();
        }
    }
}

// `adaptive_far_occlusion` for image apertures.
@compute @workgroup_size(8, 8, 1)
fn adaptive_far_occlusion_tiled(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) own_group: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let group = own_group.xy + first_group();
    let pixel = exact_position(gid.xy + first_group() * 8u);
    if !tile_far(group * IMAGE_TILE, pixel, local_index) && pixel.z != 0u { far_occlusion_pixel(pixel.xy); }
    if group_finished(group) { mark_completed(group, local_index, COMPLETION_FAR_OCCLUSION); }
}

// `adaptive_convolution_high` for image apertures.
@compute @workgroup_size(8, 8, 1)
fn adaptive_convolution_high_tiled(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) own_group: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let group = own_group.xy + first_group();
    let pixel = exact_position(gid.xy + first_group() * 8u);
    let sums = tile_near(group * IMAGE_TILE, pixel, local_index);
    var gathered = front_not_gathered();
    gathered.ready = sums.ready;
    gathered.front = sums.whole;
    var bins: NearBins;
    if sums.ready {
        // The pixels that `exact_pixel` would sort, where the weight of the whole lens needs no walk. The others are left to it.
        var sorts = pixel.z != 0u && sums.whole.valid.w > 0.0;
        if sorts {
            let full_lens = known_lens(pixel.xy, sums.whole.presence).w;
            sorts = full_lens > 0.0 && smoothstep(NEAR_LAYERS_FROM, NEAR_LAYERS_FULL, sums.whole.valid.w / full_lens) > NEAR_LAYERS_LEAST;
        }
        if tile_any(sorts, local_index) {
            tile_near_bins(group * IMAGE_TILE, pixel.xy, local_index, sorts, &bins);
            gathered.sorted = sorts;
        }
    }
    if pixel.z != 0u { exact_gather_pixel(pixel.xy, gathered, &bins); }
    if group_finished(group) { mark_completed(group, local_index, COMPLETION_GATHER); }
}

// Largest side of a node that the pixels of a tile walk themselves, once it reaches the rim of the disc of some of
// them, and that one thread adds up for all of them where it does not.
const TILE_RIM_SIDE: u32 = 4u;
const TILE_INNER_SIDE: u32 = 16u;
// Marks a node on the list whose sources are in the fill already.
const TILE_FILLED: u32 = 0x80000000u;
// Smallest reach of the far discs in pixels for which a tile walks together. The rim of smaller ones is most of them.
const TILE_DISC_REACH: f32 = 48.0;

// Per thread what it adds to a bin.
var<workgroup> tile_bin_premul: array<vec4<f32>, TILE_THREADS>;
var<workgroup> tile_bin_weight: array<vec2<f32>, TILE_THREADS>;

// `far_disc_bins` for all pixels of the tile at `tile` together, for a disc without lens effects. A blurred disc is much
// larger than a tile, so nearly all of its sources lie inside the discs of all 64 pixels, with the same weight. The
// threads add those up once, and each pixel walks only the nodes that the rims of the discs cross. Every node is weighed
// as `far_disc_bins` does. All threads have to call it; those that do not add only help. `tile` is as `image_tile` gives
// it.
fn tile_disc_bins(tile: vec3<u32>, destination: vec2<u32>, local_index: u32, adds: bool, bins: ptr<function, FarBins>) {
    let low = vec2<f32>(tile.xy);
    let high = low + f32(tile.z - 1u);
    let scale = pixel_aspect_scale();
    var share = BinShare(0u, vec4<f32>(0.0), vec4<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0));
    var group_bins = FarBins();
    var group_share = share;
    if local_index == 0u { tile_stack[0] = 0u; }
    var open = 1u;
    workgroupBarrier();
    while open != 0u {
        let room = max(TILE_SLOTS - TILE_RESERVE, open) - open;
        let taken = min(min(open, TILE_THREADS), max(room / 3u, 1u));
        var found = TILE_NONE;
        var children = vec4<u32>(0u);
        var child_count = 0u;
        if local_index < taken {
            let entry = tile_stack[open - 1u - local_index];
            let reference = entry & ~TILE_FILLED;
            let node = load_node(reference, false);
            let lower = (vec2<f32>(node.bounds.xy) - high) * scale;
            let upper = (vec2<f32>(node.bounds.zw - vec2<u32>(1u)) - low) * scale;
            let closest = max(max(lower, vec2<f32>(0.0)), -upper);
            let farthest = max(abs(lower), abs(upper));
            let outer = node.coc_max + 0.5;
            let inner = max(node.coc_min - 0.5, 0.0);
            let extent = node.bounds.zw - node.bounds.xy;
            let side = max(extent.x, extent.y);
            let leaves = (node.leaves >> 28u) != 0u;
            let one_bin = node.coc_max <= node.coc_min * FAR_FILL_NODE_RATIO;
            let inside = dot(farthest, farthest) <= inner * inner;
            if node.weighted_valid <= 0.0 || dot(closest, closest) >= outer * outer {
                // Outside every disc.
            } else if inside && (side <= TILE_INNER_SIDE || leaves || (one_bin && shares_far_bin(node, reference))) {
                far_disc_range(tile.xy, reference, node.subtree_end, select(0u, node.subtree_end, entry != reference), &group_bins, &group_share);
            } else if !inside && (side <= TILE_RIM_SIDE || leaves || one_bin) {
                // A node that fits one bin goes to the fill as a whole for some of the pixels, so none may go on below it.
                found = reference;
            } else {
                // As in `far_disc_range`: the fill takes the node here, the colour its children.
                var filled = entry & TILE_FILLED;
                if one_bin && filled == 0u {
                    far_bins_add(&group_bins, &group_share, far_fill_bin(edge_coc(node)), vec4<f32>(0.0), vec2<f32>(0.0, node.weighted_valid));
                    filled = TILE_FILLED;
                }
                var child = reference + 1u;
                while child < node.subtree_end {
                    children[child_count] = child | filled;
                    child_count += 1u;
                    child = topology[child].z;
                }
            }
        }
        tile_found[local_index] = found;
        tile_counts[local_index] = vec2<u32>(child_count, 0u);
        workgroupBarrier();
        var before = 0u;
        var total = 0u;
        for (var i = 0u; i < taken; i++) {
            if i == local_index { before = total; }
            total += tile_counts[i].x;
        }
        for (var i = 0u; i < child_count; i++) { tile_stack[open - taken + before + i] = children[i]; }
        open = open - taken + total;
        if adds {
            for (var i = 0u; i < taken; i++) {
                let reference = tile_found[i];
                if reference != TILE_NONE { far_disc_range(destination, reference, topology[reference].z, 0u, bins, &share); }
            }
        }
        workgroupBarrier();
    }
    far_bins_flush(bins, share);
    far_bins_flush(&group_bins, group_share);

    // Add up what the threads found for all pixels, bin by bin. The last round takes the sums over all bins.
    for (var bin = 0u; bin <= FAR_FILL_BINS; bin++) {
        if bin < FAR_FILL_BINS {
            tile_bin_premul[local_index] = group_bins.premul[bin];
            tile_bin_weight[local_index] = group_bins.weight[bin];
        } else {
            tile_bin_premul[local_index] = group_bins.whole_premul;
            tile_bin_weight[local_index] = vec2<f32>(group_bins.whole_valid, 0.0);
        }
        workgroupBarrier();
        var premul = vec4<f32>(0.0);
        var weight = vec2<f32>(0.0);
        for (var i = 0u; i < TILE_THREADS; i++) {
            premul += tile_bin_premul[i];
            weight += tile_bin_weight[i];
        }
        if bin < FAR_FILL_BINS {
            (*bins).premul[bin] += premul;
            (*bins).weight[bin] += weight;
        } else {
            (*bins).whole_premul += premul;
            (*bins).whole_valid += weight.x;
        }
        workgroupBarrier();
    }
}

// `tile_far` for a disc without lens effects.
fn tile_far_disc(group_corner: vec2<u32>, pixel_of_thread: vec3<u32>, local_index: u32) -> bool {
    if !fuses_far() || settings.radius.x <= 0.0 || any(settings.frame.xy <= vec2<u32>(1u)) || !tile_in_place(group_corner) { return false; }
    let tile = image_tile(group_corner);
    let position = pixel_of_thread.xy;
    var writes = pixel_of_thread.z != 0u && all(position < settings.frame.xy);
    if writes { writes = output_requested(position); }
    let pixel = vec2<f32>(position) + vec2<f32>(0.5);
    let near = sample_layer(pixel, 1.0, settings.samples.x, true);
    let center = sample_layer(pixel, 1.0, 1u, false);
    let blur = center_blur_weight(near, center);
    let adds = writes && blur > 0.0;
    var bins = FarBins();
    if tile_any(adds, local_index) {
        if far_tile_reach(tile.x, tile.y) >= TILE_DISC_REACH {
            tile_disc_bins(tile, position, local_index, adds, &bins);
        } else if adds {
            far_disc_bins(position, &bins);
        }
    }
    if !writes { return true; }
    let background = far_background_of_bins(position, FarCenter(near, center, blur), &bins);
    let index = exact_output_index(position);
    output[index] = background.x;
    output[index + 1u] = background.y;
    output[index + 2u] = background.z;
    output[index + 3u] = background.w;
    return true;
}

// `adaptive_far_occlusion` for a disc without lens effects.
@compute @workgroup_size(8, 8, 1)
fn adaptive_far_occlusion_disc(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) own_group: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let group = own_group.xy + first_group();
    let pixel = exact_position(gid.xy + first_group() * 8u);
    if !tile_far_disc(group * IMAGE_TILE, pixel, local_index) && pixel.z != 0u { far_occlusion_pixel(pixel.xy); }
    if group_finished(group) { mark_completed(group, local_index, COMPLETION_FAR_OCCLUSION); }
}

// `near_circle_bins` for all pixels of the tile at `tile` together, for a plain disc, as `tile_disc_bins` does it for the far
// layer. Every node is weighed as `near_circle_range` does, so the tile goes on below a node only where each of its pixels
// would.
fn tile_front_bins(tile: vec3<u32>, destination: vec2<u32>, local_index: u32, adds: bool, sorts: bool, bins: ptr<function, NearBins>) -> LensIntegral {
    let low = vec2<f32>(tile.xy);
    let high = low + f32(tile.z - 1u);
    let phase = disc_phase(1.0);
    var share = NearShare(0u, vec4<f32>(0.0), vec4<f32>(0.0), 0.0, 0.0);
    var whole = NearWhole(vec4<f32>(0.0), 0.0, 0.0);
    var group_bins = NearBins();
    var group_share = share;
    var group_whole = whole;
    if local_index == 0u { tile_stack[0] = 0u; }
    var open = 1u;
    workgroupBarrier();
    while open != 0u {
        let room = max(TILE_SLOTS - TILE_RESERVE, open) - open;
        let taken = min(min(open, TILE_THREADS), max(room / 3u, 1u));
        var found = TILE_NONE;
        var children = vec4<u32>(0u);
        var child_count = 0u;
        if local_index < taken {
            let reference = tile_stack[open - 1u - local_index];
            let node = load_node(reference, true);
            // As in `aperture_node_class_unweighted`, for the discs of all pixels.
            let radius = max(vec2<f32>(node.coc_min, node.coc_max), vec2<f32>(0.5));
            let first = vec2<f32>(node.bounds.xy) - high + min(phase * radius.x, phase * radius.y);
            let last = vec2<f32>(node.bounds.zw - vec2<u32>(1u)) - low + max(phase * radius.x, phase * radius.y);
            let padding = max(max(abs(first), abs(last)), vec2<f32>(1.0)) * (16.0 * 1.1920929e-7);
            let closest = max(max(first - padding, vec2<f32>(0.0)), -last - padding);
            let farthest = max(abs(first - padding), abs(last + padding));
            let outer = radius.y + 0.5;
            let inner = radius.x - 0.5;
            let extent = node.bounds.zw - node.bounds.xy;
            let side = max(extent.x, extent.y);
            let leaves = (node.leaves >> 28u) != 0u;
            let one_bin = !sorts || node.coc_max <= node.coc_min * FAR_FILL_NODE_RATIO;
            let inside = dot(farthest, farthest) <= inner * inner;
            // The least that this can be for any single pixel.
            let nearest = max(farthest - (high - low), 0.5 * (last - first - (high - low)));
            let some_inside = dot(nearest, nearest) <= inner * inner;
            if node.weighted_valid <= 0.0 || dot(closest, closest) >= outer * outer {
                // Outside every disc.
            } else if inside && (side <= TILE_INNER_SIDE || leaves || one_bin) {
                near_circle_range(tile.xy, reference, node.subtree_end, sorts, &group_bins, &group_share, &group_whole);
            } else if side <= TILE_RIM_SIDE || leaves || (one_bin && some_inside) || is_edge_disk(node, reference, true) {
                found = reference;
            } else {
                var child = reference + 1u;
                while child < node.subtree_end {
                    children[child_count] = child;
                    child_count += 1u;
                    child = topology[child].z;
                }
            }
        }
        tile_found[local_index] = found;
        tile_counts[local_index] = vec2<u32>(child_count, 0u);
        workgroupBarrier();
        var before = 0u;
        var total = 0u;
        for (var i = 0u; i < taken; i++) {
            if i == local_index { before = total; }
            total += tile_counts[i].x;
        }
        for (var i = 0u; i < child_count; i++) { tile_stack[open - taken + before + i] = children[i]; }
        open = open - taken + total;
        if adds {
            for (var i = 0u; i < taken; i++) {
                let reference = tile_found[i];
                if reference != TILE_NONE { near_circle_range(destination, reference, topology[reference].z, sorts, bins, &share, &whole); }
            }
        }
        workgroupBarrier();
    }
    near_share_move(bins, &share, FAR_FILL_BINS);
    near_share_move(&group_bins, &group_share, FAR_FILL_BINS);

    // Add up what the threads found for all pixels, bin by bin. The last round takes the sums over all bins.
    for (var bin = select(FAR_FILL_BINS, 0u, sorts); bin <= FAR_FILL_BINS; bin++) {
        if bin < FAR_FILL_BINS {
            tile_bin_premul[local_index] = group_bins.premul[bin];
            tile_bin_weight[local_index] = vec2<f32>(group_bins.valid[bin].x, 0.0);
        } else {
            tile_bin_premul[local_index] = group_whole.premul;
            tile_bin_weight[local_index] = vec2<f32>(group_whole.valid, group_whole.presence);
        }
        workgroupBarrier();
        var premul = vec4<f32>(0.0);
        var valid = 0.0;
        var presence = 0.0;
        for (var i = 0u; i < TILE_THREADS; i++) {
            premul += tile_bin_premul[i];
            valid += tile_bin_weight[i].x;
            presence = max(presence, tile_bin_weight[i].y);
        }
        if bin < FAR_FILL_BINS {
            (*bins).premul[bin] += premul;
            (*bins).valid[bin] += vec4<f32>(valid);
        } else {
            whole.premul += premul;
            whole.valid += valid;
            whole.presence = max(whole.presence, presence);
        }
        workgroupBarrier();
    }
    return LensIntegral(whole.premul, vec4<f32>(whole.valid), vec4<f32>(whole.presence));
}

// The potential part of `circle_tree` for all pixels of the tile at `tile` together, each with its own `radius`: the
// weight of a source inside the disc only depends on the radius, so the threads add up areas and each pixel weighs them.
fn tile_potential(tile: vec3<u32>, destination: vec2<u32>, local_index: u32, adds: bool, radius: f32) -> LensIntegral {
    let low = vec2<f32>(tile.xy);
    let high = low + f32(tile.z - 1u);
    let phase = disc_phase(1.0);
    // The smallest and the largest radius of the tile.
    tile_bin_weight[local_index] = select(vec2<f32>(1.0e30, 0.0), vec2<f32>(radius), adds);
    workgroupBarrier();
    var radii = vec2<f32>(1.0e30, 0.0);
    for (var i = 0u; i < TILE_THREADS; i++) { radii = vec2<f32>(min(radii.x, tile_bin_weight[i].x), max(radii.y, tile_bin_weight[i].y)); }
    let shift_low = min(phase * radii.x, phase * radii.y);
    let shift_high = max(phase * radii.x, phase * radii.y);
    let outer = radii.y + 0.5;
    let inner = radii.x - 0.5;
    var result = LensIntegral(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    var area = vec2<f32>(0.0);
    workgroupBarrier();
    if local_index == 0u { tile_stack[0] = 0u; }
    var open = 1u;
    workgroupBarrier();
    while open != 0u {
        let room = max(TILE_SLOTS - TILE_RESERVE, open) - open;
        let taken = min(min(open, TILE_THREADS), max(room / 3u, 1u));
        var found = TILE_NONE;
        var children = vec4<u32>(0u);
        var child_count = 0u;
        if local_index < taken {
            let reference = tile_stack[open - 1u - local_index];
            let node = load_node(reference, true);
            let first = vec2<f32>(node.bounds.xy) - high + shift_low;
            let last = vec2<f32>(node.bounds.zw - vec2<u32>(1u)) - low + shift_high;
            let padding = max(max(abs(first), abs(last)), vec2<f32>(1.0)) * (16.0 * 1.1920929e-7);
            let closest = max(max(first - padding, vec2<f32>(0.0)), -last - padding);
            let farthest = max(abs(first - padding), abs(last + padding));
            let extent = node.bounds.zw - node.bounds.xy;
            if dot(closest, closest) >= outer * outer {
                // Outside every disc.
            } else if inner > 0.0 && dot(farthest, farthest) <= inner * inner {
                area += vec2<f32>(node.occupied_area, f32(extent.x * extent.y));
            } else if max(extent.x, extent.y) <= TILE_RIM_SIDE || (node.leaves >> 28u) != 0u || is_edge_potential(node, radii.y) {
                found = reference;
            } else {
                var child = reference + 1u;
                while child < node.subtree_end {
                    children[child_count] = child;
                    child_count += 1u;
                    child = topology[child].z;
                }
            }
        }
        tile_found[local_index] = found;
        tile_counts[local_index] = vec2<u32>(child_count, 0u);
        workgroupBarrier();
        var before = 0u;
        var total = 0u;
        for (var i = 0u; i < taken; i++) {
            if i == local_index { before = total; }
            total += tile_counts[i].x;
        }
        for (var i = 0u; i < child_count; i++) { tile_stack[open - taken + before + i] = children[i]; }
        open = open - taken + total;
        if adds {
            for (var i = 0u; i < taken; i++) {
                let reference = tile_found[i];
                if reference != TILE_NONE { circle_range(destination, reference, topology[reference].z, 1.0, true, radius, &result); }
            }
        }
        workgroupBarrier();
    }
    tile_bin_weight[local_index] = area;
    workgroupBarrier();
    var sum = vec2<f32>(0.0);
    for (var i = 0u; i < TILE_THREADS; i++) { sum += tile_bin_weight[i]; }
    workgroupBarrier();
    let weights = sum / max(radius * radius, 0.25);
    result.premul += vec4<f32>(weights.x);
    result.valid += vec4<f32>(weights.y);
    return result;
}

// The front layer around the pixel of each thread of a tile, for a plain disc, as `near_circle_bins` gathers it.
fn tile_near_disc(group_corner: vec2<u32>, pixel_of_thread: vec3<u32>, local_index: u32, bins: ptr<function, NearBins>) -> GatheredFront {
    let none = front_not_gathered();
    // The fused walk gathers more than the front.
    if FUSED_CAPPED_CIRCLE || settings.radius.x <= 0.0 || any(settings.frame.xy <= vec2<u32>(1u)) || !tile_in_place(group_corner) { return none; }
    let tile = image_tile(group_corner);
    if near_tile_reach(tile.x, tile.y) < TILE_DISC_REACH { return none; }
    let position = pixel_of_thread.xy;
    var adds = pixel_of_thread.z != 0u && all(position < settings.frame.xy);
    if adds { adds = output_requested(position); }
    if !tile_any(adds, local_index) { return none; }
    // The bins are only worth their longer walk where a pixel asks for them.
    let center = sample_layer(vec2<f32>(position) + vec2<f32>(0.5), 1.0, settings.samples.x, true);
    let near_radius = clamp(tile_radius(position.x, position.y, 0u), 0.0, settings.radius.x);
    let sorts = tile_any(adds && wants_bins(center, near_radius), local_index);
    *bins = NearBins();
    let front = tile_front_bins(tile, position, local_index, adds, sorts, bins);
    var gathered = GatheredFront(true, sorts, true, false, front, none.potential);
    // As in `exact_pixel`.
    let covered = adds && front.valid.x > 0.0 && front.presence.x > 0.5;
    if covered && potential_fully_occupied(position, front.presence) {
        gathered.potential = LensIntegral(vec4<f32>(1.0), vec4<f32>(1.0), vec4<f32>(0.0));
        gathered.occupied = true;
    }
    let weighs = covered && !gathered.occupied;
    if tile_any(weighs, local_index) {
        let potential = tile_potential(tile, position, local_index, weighs, front.presence.x);
        if weighs { gathered.potential = potential; }
    }
    return gathered;
}

// `adaptive_convolution_high` for a plain disc.
@compute @workgroup_size(8, 8, 1)
fn adaptive_convolution_high_disc(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) own_group: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let group = own_group.xy + first_group();
    let pixel = exact_position(gid.xy + first_group() * 8u);
    var bins: NearBins;
    let gathered = tile_near_disc(group * IMAGE_TILE, pixel, local_index, &bins);
    if pixel.z != 0u { exact_gather_pixel(pixel.xy, gathered, &bins); }
    if group_finished(group) { mark_completed(group, local_index, COMPLETION_GATHER); }
}

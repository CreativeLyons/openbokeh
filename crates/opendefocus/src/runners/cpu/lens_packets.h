// `circle_tree` of adaptive_convolution.wgsl for sixteen pixels at a time, for discs with spherical aberration, cat's
// eye, astigmatism or pixels that aren't square. build.rs includes this after image_packets.h, whose packet it shares,
// and renames the function to `circle_tree_one`. It is left for discs that no packet asks for.
//
// This is packets.h with the lens effects: every pixel adds the same terms in the same order as `circle_tree_one`, so
// the sums are equal to the last bit. Change the two together.
#include "bins.h"
namespace packets {
// HIDDEN is FAR for the part of each source that a `Veil` hides, and BINNED is NEAR in the bins of `near_disc_bins`.
enum Walk { FAR, NEAR, POTENTIAL, HIDDEN, WALKS, BINNED };

// The walks made for the pixels of `packet`, sixteen at a time.
struct Discs {
  uint turn = 0;
  bool made[WALKS][VECTORS];
  float radius[MOST];
  LensIntegral result[WALKS][MOST];
};
static thread_local Discs discs;

// Pixels of a 2x2 block in the order of textureGather.
constexpr uint BLOCK_X[4] = {0, 1, 1, 0}, BLOCK_Y[4] = {1, 1, 0, 0};
// `are_compact` for the middles of the blocks of a node.
AI I compact(const F *x, const F *y, float side) {
  const F ax = x[0] - x[2], ay = y[0] - y[2], bx = x[1] - x[3], by = y[1] - y[3];
  return metal::max(ax * ax + ay * ay, bx * bx + by * by) <= 0.5f * side * side * EDGE_MAX_STRETCH * EDGE_MAX_STRETCH;
}
template <Walk walk, class Nodes, class Topology>
void run_discs(const F px, const F py, const F radius, U skip, int count, LensIntegral *results, constant AdaptiveGatherSettings &settings, constant ConvolveSettings &lens,
               const metal::Image *color, const metal::Image *metadata, const Nodes &nodes, const Nodes &near_nodes, const Nodes &far_nodes, const Topology &topology,
               constant _mslBufferSizes &sizes, const Veil &veil = {}, Bins *bins = nullptr) {
  constexpr bool near_tree = walk == NEAR || walk == POTENTIAL || walk == BINNED, potential = walk == POTENTIAL;
  const float sign = near_tree ? 1.0f : -1.0f;
  const Lens at(sign, settings, lens);
  Lists lists(at); lists.prepare(px, py, metadata->mw[0], metadata->mh[0]);
  // `known`: the places come from the lists. `eyed`: the cat's eye too, and no barn doors ask for more.
  const bool known = lists.ready, eyed = known && at.catseye && !at.doors;
  EyeSize<F> potential_eye;
  if (potential && eyed) potential_eye = lists.eye_size(radius);
  const F area_scale = metal::max(radius * radius, F(0.25f));
  F red = 0.0f, green = 0.0f, blue = 0.0f, alpha = 0.0f, valid = 0.0f, presence = 0.0f;
  const uint total = topology[0].z, width = uint(metadata->mw[0]);
  const metal::float4 *const colors = color->px[0], *const metas = metadata->px[0];
  // Adds the premultiplied colour `c` with `weight`, the validity and the CoC of the lanes in `mask`.
  const auto add = [&](I mask, const metal::float4 &c, F weight) {
    red += keep(mask, c.x * weight); green += keep(mask, c.y * weight); blue += keep(mask, c.z * weight); alpha += keep(mask, c.w * weight);
  };
  const NodeSums *const rises = walk == HIDDEN ? rising_sums(far_nodes, BYTES_near_nodes(sizes), BYTES_far_nodes(sizes), total) : nullptr;
  uint reference = 0;
  while (reference < total) {
    const I active = skip <= reference;
    if (!some(active)) { reference = metal::min(__builtin_reduce_min(skip), total); continue; }
    const IntegralNode node = load_node(reference, near_tree, near_nodes, far_nodes, topology, sizes);
    const uint end = node.subtree_end;
    if (!potential && node.weighted_valid <= 0.0f) { reference = end; continue; }
    const uint left = node.bounds.x, top = node.bounds.y, right = node.bounds.z, bottom = node.bounds.w;

    // `aperture_node_class_unweighted`.
    const F smallest = potential ? radius : F(node.coc_min), largest = potential ? radius : F(node.coc_max);
    const F least = metal::max(smallest, F(0.5f)), most = metal::max(largest, F(0.5f));
    const Box raw{float(left) - px, float(top) - py, float(right - 1u) - px, float(bottom - 1u) - py};
    Lists::Group group; if (known) group = lists.group(float(left), float(top), float(right - 1u), float(bottom - 1u));
    Box seen = raw, shown;
    if (known && at.warped) shown = lists.box(group, px, py);
    else {
      if (at.warped) seen = at.distances(raw, px, py, smallest);
      shown = {metal::min(seen.x0 * at.sx, seen.x1 * at.sx), metal::min(seen.y0 * at.sy, seen.y1 * at.sy), metal::max(seen.x0 * at.sx, seen.x1 * at.sx), metal::max(seen.y0 * at.sy, seen.y1 * at.sy)};
    }
    F low_x = shown.x0, high_x = shown.x1, low_y = shown.y0, high_y = shown.y1;
    low_x += metal::min(at.class_shift.x * least, at.class_shift.x * most); high_x += metal::max(at.class_shift.x * least, at.class_shift.x * most);
    low_y += metal::min(at.class_shift.y * least, at.class_shift.y * most); high_y += metal::max(at.class_shift.y * least, at.class_shift.y * most);
    const Box box = widen({low_x, low_y, high_x, high_y});
    const F close_x = metal::max(metal::max(box.x0, F(0.0f)), -box.x1), close_y = metal::max(metal::max(box.y0, F(0.0f)), -box.y1);
    const F away_x = metal::max(metal::abs(box.x0), metal::abs(box.x1)), away_y = metal::max(metal::abs(box.y0), metal::abs(box.y1));
    const F outer = most + 0.5f, inner = metal::max(least - 0.5f, F(0.0f));
    I open = active & ~(close_x * close_x + close_y * close_y >= outer * outer);
    if (!some(open)) { reference = end; continue; }
    I inside = open & (away_x * away_x + away_y * away_y <= inner * inner);
    // The spherical curve is read by the size that the shader gives a node, which `Lists::box` can be over or under.
    const bool curved = at.spherical && at.warped && known;
    Box core;
    const auto held = [&](const Box &b) {
      const Box own = widen({b.x0 + metal::min(at.class_shift.x * least, at.class_shift.x * most), b.y0 + metal::min(at.class_shift.y * least, at.class_shift.y * most),
                             b.x1 + metal::max(at.class_shift.x * least, at.class_shift.x * most), b.y1 + metal::max(at.class_shift.y * least, at.class_shift.y * most)});
      F nearest, furthest; squared(own, nearest, furthest);
      return furthest <= inner * inner;
    };
    if (curved) { core = lists.core(group, px, py); inside = open & held(core); }
    if (!at.uniform) {
      I shut, clear;
      if (!eyed) at.bounds(raw, px, py, smallest, largest, shut, clear);
      else if constexpr (potential) lists.eye_bounds(group, px, py, potential_eye, potential_eye, ~(radius <= 0.0f), shut, clear);
      else if (node.coc_min > 0.0f) {
        const EyeSize<float> small = lists.eye_size(node.coc_min);
        lists.eye_bounds(group, px, py, small, node.coc_max == node.coc_min ? small : lists.eye_size(node.coc_max), I(-1), shut, clear);
      } else shut = clear = 0;
      open &= ~shut; inside &= open & clear;
      if (!some(open)) { reference = end; continue; }
    }
    F scale = 1.0f;
    if constexpr (!potential) {
      if (node.coc_min < 0.5f) scale = node.coc_min == node.coc_max ? node.coc_min * node.coc_min / metal::max(node.coc_min * node.coc_min, 0.25f) : 0.0f;
      if (!(scale[0] > 0.0f)) inside = 0;
    }
    // A node whose CoCs belong in different bins is asked for its parts.
    if (walk == BINNED && node.coc_max > node.coc_min * FAR_FILL_NODE_RATIO) inside = 0;
    I shared = -1; F low = 1.0f, slope = 0.0f;
    if constexpr (walk == HIDDEN) {
      open &= node.coc_max > veil.clear;
      if (!some(open)) { reference = end; continue; }
      shared = veil.line(rises ? rises + reference : nullptr, open, low, slope);
      inside &= shared;
    }
    if (at.spherical && some(inside)) {
      // `spherical_node_class`.
      const F upper_k = at.k(most, sign); const I steady = upper_k == at.k(least, sign), flat = (upper_k == 0.0f) & steady;
      const F middle = 0.5f * (least + most); F mean;
      const float spread = potential ? occupancy_spread(node) : node_spread(node, reference, near_tree, lens, near_nodes, far_nodes, topology, sizes);
      const auto settle = [&](const Box &offsets, float room) {
        const F half_diagonal = 0.5f * length(offsets.x1 - offsets.x0, offsets.y1 - offsets.y0);
        F x = 0.5f * (offsets.x0 + offsets.x1), y = 0.5f * (offsets.y0 + offsets.y1);
        if (sign > 0.0f) { x += at.inverse_phase.x * middle; y += at.inverse_phase.y * middle; } else { x += 0.0f; y += 0.0f; }
        F value, slope, third; Lens::derivatives(length(x, y) / middle, upper_k, value, slope, third);
        const F reach = half_diagonal / middle, second = reach * reach * third / 12.0f; mean = value + second;
        const I rejected = ~steady | (spread * reach * metal::abs(slope) > SPHERICAL_NODE_TOLERANCE * room * mean) | (metal::abs(second) > spherical_curvature_limit(spread) * room * mean);
        inside &= flat | ~rejected;
      };
      if (curved) {
        settle(core, CURVE_ROOM);
        if (some(inside)) { Box offsets; shader_box(at, raw, px, py, offsets); inside &= held(offsets); settle(offsets, 1.0f); }
      } else settle(scaled(at.warped ? seen : widen(raw), at.sx, at.sy), 1.0f);
      scale = either(flat, scale, scale * mean);
    }
    if (some(inside)) {
      if constexpr (potential) {
        const F weight = scale / area_scale;
        red += keep(inside, node.occupied_area * weight);
        valid += keep(inside, float((right - left) * (bottom - top)) * weight);
      } else if constexpr (walk == BINNED) {
        bins->add(inside, edge_coc(node), node.weighted_premul, node.weighted_valid, scale);
      } else {
        const F flat = walk == HIDDEN ? scale * low : scale;
        add(inside, node.weighted_premul, flat);
        valid += keep(inside, node.weighted_valid * flat);
        if constexpr (walk == HIDDEN) { add(inside, rises[reference].weighted_premul, scale * slope); valid += keep(inside, rises[reference].weighted_valid * (scale * slope)); }
        presence = metal::max(presence, keep(inside, F(node.coc_max)));
      }
      open &= ~inside;
    }
    if (!some(open)) { reference = end; continue; }

    // `is_edge_disk` with `edge_blocks` and `edge_disk`, or their versions for the potential disc.
    I edge = 0; const float side = float(right - left);
    if constexpr (potential) {
      if (is_edge_potential(node, 1.0e9f, lens, near_nodes, topology, sizes)) edge = open & (radius >= metal::max(EDGE_MIN_RADIUS, EDGE_MIN_RADIUS_SIDES * side * metal::max(at.sx, at.sy)));
    } else if (is_edge_disk(node, reference, near_tree, lens, near_nodes, far_nodes, topology, sizes)) edge = open & shared;
    if (some(edge)) {
      const F coc = potential ? radius : F(edge_coc(node));
      const float half = 0.5f * side;
      const F x = float(left) - px + 0.5f * (half - 1.0f), y = float(top) - py + 0.5f * (half - 1.0f), k = at.k(coc, sign);
      F share[4], moved_x[4], moved_y[4];
      I shut = 0, whole;
      if (at.doors) { at.door_node(raw, px, py, coc, shut, whole); edge &= shut | whole; }
      for (int b = 0; b < 4; b++) {
        const F bx = x + half * float(BLOCK_X[b]), by = y + half * float(BLOCK_Y[b]);
        const float place_x = float(left) + 0.5f * (half - 1.0f) + half * float(BLOCK_X[b]), place_y = float(top) + 0.5f * (half - 1.0f) + half * float(BLOCK_Y[b]);
        moved_x[b] = bx; moved_y[b] = by;
        if (at.warped && known) { const auto shift = lists.shift(place_x, place_y); moved_x[b] = shift.x(bx, by) * at.back_x; moved_y[b] = shift.y(bx, by) * at.back_y; }
        else if (at.warped) { F ox, oy; at.offset(px, py, bx, by, ox, oy); moved_x[b] = bx + ox; moved_y[b] = by + oy; }
        const F sx = moved_x[b] * at.sx + at.phase.x * coc, sy = moved_y[b] * at.sy + at.phase.y * coc, reach = length(sx, sy);
        F ramp = half;
        if (at.sx != 1.0f || at.sy != 1.0f) {
          const F along = at.sx * at.sx * sx * sx + at.sy * at.sy * sy * sy;
          ramp = metal::sqrt((0.25f * side * side - 1.0f) * along / metal::max(reach * reach, F(1.0e-6f)) + 1.0f);
        }
        F clear;
        if (!eyed) clear = at.eye_opacity(px, py, bx, by, coc);
        else if constexpr (potential) clear = lists.eye(place_x, place_y, bx, by, potential_eye);
        else clear = lists.eye(place_x, place_y, bx, by, lists.eye_size(edge_coc(node)));
        if (at.doors) clear = either(shut, F(0.0f), clear);
        if (at.spherical) {
          F value, slope, third; Lens::derivatives(reach / coc, k, value, slope, third);
          const I flat = k == 0.0f, smooth = 0.5f * side / coc * metal::abs(slope) <= SPHERICAL_EDGE_SLOPE * value;
          edge &= flat | smooth;
          clear = either(flat, clear, clear * value);
        }
        share[b] = metal::min(metal::max((coc - reach) / ramp + 0.5f, F(0.0f)), F(1.0f)) * clear;
      }
      if (at.warped) edge &= compact(moved_x, moved_y, side);
      if (some(edge)) {
        const F weight = 0.25f * ((share[0] + share[1]) + (share[2] + share[3]));
        if constexpr (potential) {
          const F part = weight / (radius * radius);
          red += keep(edge, node.occupied_area * part);
          valid += keep(edge, side * side * part);
        } else if constexpr (walk == BINNED) {
          bins->add(edge, edge_coc(node), node.weighted_premul, node.weighted_valid, weight);
        } else {
          const F part = walk == HIDDEN ? weight * low : weight;
          if constexpr (walk == HIDDEN) { add(edge, rises[reference].weighted_premul, weight * slope); valid += keep(edge, rises[reference].weighted_valid * (weight * slope)); }
          add(edge, node.weighted_premul, part);
          valid += keep(edge, node.weighted_valid * part);
          presence = metal::max(presence, keep(edge & (weight > 0.0f), F(node.coc_max)));
        }
        open &= ~edge;
        if (!some(open)) { reference = end; continue; }
      }
    }
    skip = metal::select(skip, U(end), active & ~open);
    reference++;

    if (is_quad(node, lens)) {
      F weights[4]; float inverse[4], cocs[4], valids[4]; const metal::float4 *texels[4];
      for (int b = 0; b < 4; b++) {
        const size_t index = size_t(top + BLOCK_Y[b]) * width + left + BLOCK_X[b];
        const metal::float4 meta = metas[index];
        texels[b] = colors + index;
        const float part = metal::clamp(meta.y, 0.0f, 1.0f); inverse[b] = part > 0.0f ? 1.0f / part : 0.0f;
        const float coc = meta.x * inverse[b];
        cocs[b] = near_tree ? metal::max(coc, 0.0f) : metal::abs(coc);
        valids[b] = part * (near_tree ? metal::smoothstep(1.0f, 2.0f, metal::max(coc, 0.0f)) : 1.0f);
        weights[b] = 0.0f;
        if (!potential && !(valids[b] > 0.0f && cocs[b] > GATHER_MIN_COC)) continue;
        const F disc = potential ? radius : F(cocs[b]), support = metal::max(disc, F(0.5f));
        const F dx = (float(left) - px) + float(BLOCK_X[b]), dy = (float(top) - py) + float(BLOCK_Y[b]);
        const float place_x = float(left + BLOCK_X[b]), place_y = float(top + BLOCK_Y[b]);
        F x = dx * at.sx, y = dy * at.sy;
        if (at.warped && known) { const auto shift = lists.shift(place_x, place_y); x = shift.x(dx, dy); y = shift.y(dx, dy); }
        else if (at.warped) { F ox, oy; at.offset(px, py, dx, dy, ox, oy); x = (dx + ox) * at.sx; y = (dy + oy) * at.sy; }
        const F reach = length(x + at.phase.x * support, y + at.phase.y * support);
        const F cover = metal::min(metal::max(support - reach + 0.5f, F(0.0f)), F(1.0f));
        // Most blocks at a rim have pixels that reach nobody.
        if (!some(open & (cover > 0.0f))) continue;
        F open_part;
        if (!eyed) open_part = at.opacity(px, py, dx, dy, disc);
        else if constexpr (potential) open_part = lists.eye(place_x, place_y, dx, dy, potential_eye);
        else open_part = lists.eye(place_x, place_y, dx, dy, lists.eye_size(cocs[b]));
        weights[b] = cover * open_part * at.profile(reach, disc * sign) / (support * support);
        if (!potential) weights[b] *= valids[b];
        if (walk == HIDDEN) weights[b] *= veil.of(cocs[b]);
      }
      if constexpr (potential) {
        red += keep(open, (weights[0] * valids[0] + weights[1] * valids[1]) + (weights[2] * valids[2] + weights[3] * valids[3]));
        valid += keep(open, (weights[0] + weights[1]) + (weights[2] + weights[3]));
      } else {
        I reached[4], any = 0;
        for (int b = 0; b < 4; b++) any |= reached[b] = weights[b] != 0.0f;
        any &= open;
        if constexpr (walk == BINNED) {
          for (int b = 0; b < 4; b++) if (some(any & reached[b])) bins->add(any & reached[b], cocs[b], *texels[b] * inverse[b], 1.0f, weights[b]);
        } else if (some(any)) {
          F w[4];
          for (int b = 0; b < 4; b++) w[b] = weights[b] * inverse[b];
          const auto sum = [&](int c) { return keep(any, ((*texels[0])[c] * w[0] + (*texels[1])[c] * w[1]) + ((*texels[2])[c] * w[2] + (*texels[3])[c] * w[3])); };
          red += sum(0); green += sum(1); blue += sum(2); alpha += sum(3);
          valid += keep(any, (weights[0] + weights[1]) + (weights[2] + weights[3]));
          for (int b = 0; b < 4; b++) presence = metal::max(presence, keep(any & reached[b], F(cocs[b])));
        }
      }
      continue;
    }
    if ((node.leaves >> 28u) == 0u) continue;
    // Pixels at the edges of frames whose sides aren't powers of two.
    for (uint child = 0; child < 4u; child++) {
      if (!has_leaf(node, child)) continue;
      const metal::uint2 place = leaf_position(node, child);
      const size_t index = size_t(place.y) * width + place.x;
      const metal::float4 meta = metas[index];
      const float part = metal::clamp(meta.y, 0.0f, 1.0f), raw_coc = potential ? meta.x / metal::max(part, 1.0e-6f) : part > 0.0f ? meta.x / part : 0.0f;
      const float occupied = part * (near_tree ? metal::smoothstep(1.0f, 2.0f, metal::max(raw_coc, 0.0f)) : 1.0f);
      const float own_coc = near_tree ? metal::max(raw_coc, 0.0f) : metal::abs(raw_coc);
      if (!potential && !(occupied > 0.0f && own_coc > 0.5f)) continue;
      // `aperture_weight`.
      const F coc = potential ? radius : F(own_coc), support = metal::max(coc, F(0.5f)), dx = float(place.x) - px, dy = float(place.y) - py;
      F ox = 0.0f, oy = 0.0f;
      if (at.warped) at.offset(px, py, dx, dy, ox, oy);
      F x = (dx + ox) * at.sx, y = (dy + oy) * at.sy;
      if (at.inverse_front) { const F reach = 2.0f * (at.lens_disk ? support : coc); x += reach / float(lens.filter_resolution.x); y += reach / float(lens.filter_resolution.y); }
      else if (!at.lens_disk && sign > 0.0f) { x += settings.radius.z * coc; y += settings.radius.w * coc; }
      const F reach = length(x, y), cover = metal::min(metal::max((support - reach) + 0.5f, F(0.0f)), F(1.0f)) * at.profile(reach, coc * sign);
      F weight = keep(open, cover / metal::max(coc * coc, F(0.25f)) * at.opacity(px, py, dx, dy, coc));
      if (walk == HIDDEN) weight *= veil.of(own_coc);
      if constexpr (potential) { red += occupied * weight; valid += weight; continue; }
      const I hit = weight != 0.0f;
      if (!some(hit)) continue;
      if constexpr (walk == BINNED) { bins->add(hit, own_coc, colors[index] * (1.0f / part), 1.0f, occupied * weight); continue; }
      add(hit, colors[index] * (1.0f / part), occupied * weight);
      valid += keep(hit, occupied * weight);
      presence = metal::max(presence, keep(hit, F(own_coc)));
    }
  }
  if constexpr (walk == BINNED) return;
  for (int lane = 0; lane < count; lane++) {
    if (potential) results[lane] = {metal::float4(red[lane]), metal::float4(valid[lane]), metal::float4(0.0f)};
    else results[lane] = {metal::float4{red[lane], green[lane], blue[lane], alpha[lane]}, metal::float4(valid[lane]), metal::float4(presence[lane])};
  }
}
} // namespace packets

// `circle_tree`, for the fifteen pixels around `destination` too when it is in the packet.
template <class Nodes, class Bounds, class Topology>
LensIntegral circle_tree(metal::uint2 destination, float sign_value, bool near_tree, float potential_radius, constant AdaptiveGatherSettings &settings,
                         metal::sampler linear_sampler, metal::texture2d<float> near_color, metal::texture2d<float> far_color, metal::texture2d<float> near_metadata,
                         metal::texture2d<float> far_metadata, constant ConvolveSettings &lens, const Nodes &near_nodes, const Nodes &far_nodes,
                         metal::texture2d_array<float> aperture, const Bounds &aperture_bounds, const Topology &topology, 
                         constant _mslBufferSizes &sizes) {
  using namespace packets;
  Packet &p = packet; Discs &d = discs;
  const metal::Image *const metadata = near_tree ? near_metadata.i : far_metadata.i, *const color = near_tree ? near_color.i : far_color.i;
  int lane = 0;
  while (lane < p.count && !(p.at[lane].x == destination.x && p.at[lane].y == destination.y)) lane++;
  // Placeholders are smaller than the frame. They read as zero, which only the checked reads of the shader do.
  const bool whole = settings.frame.x * settings.frame.y > 1u && metadata->mw[0] == int(settings.frame.x) && metadata->mh[0] == int(settings.frame.y) &&
                     color->mw[0] == metadata->mw[0] && color->mh[0] == metadata->mh[0];
  if (lane < p.count && whole && near_tree == (sign_value > 0.0f)) {
    if (d.turn != p.turn) { d.turn = p.turn; memset(d.made, 0, sizeof d.made); }
    const Walk walk = potential_radius > 0.5f ? POTENTIAL : near_tree ? NEAR : FAR;
    const int v = lane / LANES, first = v * LANES, count = metal::min(p.count - first, LANES);
    if (!d.made[walk][v] && (walk != POTENTIAL || d.made[NEAR][v])) {
      F px = 0.0f, py = 0.0f, radius = 1.0f; U skip = ~0u;
      for (int k = 0; k < count; k++) {
        px[k] = float(p.at[first + k].x); py[k] = float(p.at[first + k].y);
        // The gather asks for the potential disc of the largest front CoC that the near walk found.
        if (walk == POTENTIAL) d.radius[first + k] = d.result[NEAR][first + k].presence.x;
        if (walk != POTENTIAL || d.radius[first + k] > 0.5f) { skip[k] = 0u; if (walk == POTENTIAL) radius[k] = d.radius[first + k]; }
      }
      LensIntegral *const results = d.result[walk] + first;
      if (walk == FAR) run_discs<FAR>(px, py, radius, skip, count, results, settings, lens, color, metadata, far_nodes, near_nodes, far_nodes, topology, sizes);
      else if (walk == NEAR) run_discs<NEAR>(px, py, radius, skip, count, results, settings, lens, color, metadata, near_nodes, near_nodes, far_nodes, topology, sizes);
      else run_discs<POTENTIAL>(px, py, radius, skip, count, results, settings, lens, color, metadata, near_nodes, near_nodes, far_nodes, topology, sizes);
      d.made[walk][v] = true;
    }
    if (d.made[walk][v] && (walk != POTENTIAL || d.radius[lane] == potential_radius)) return d.result[walk][lane];
  }
  return circle_tree_one(destination, sign_value, near_tree, potential_radius, settings, linear_sampler, near_color, far_color, near_metadata, far_metadata, lens,
                         near_nodes, far_nodes, aperture, aperture_bounds, topology, sizes);
}

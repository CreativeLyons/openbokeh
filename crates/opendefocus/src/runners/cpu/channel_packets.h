// `disk_tree` of adaptive_convolution.wgsl for sixteen pixels at a time, for discs whose channels each have a radius:
// those with axial aberration, with or without the other lens effects. build.rs includes this after that function and
// renames it to `disk_tree_one`; potential_packets.h does the same for `potential_tree`.
//
// The channels share the walk through the tree and the lens effects of each place, but settle their nodes on their own.
// Channels with the same radius are settled as one. Every pixel adds the same terms in the same order as the functions
// of the shader, so the sums are equal but for rounding. Change them together. The HIDDEN walk stands for `far_walk`;
// there too each channel settles its own nodes, as in the far gather that the hidden sources are taken from. BINNED is
// NEAR in the bins of `near_disc_bins`: the bin of a source follows its CoC, the same for all channels.
namespace packets {
// The walks made for the pixels of `packet`, sixteen at a time, with the potential disc of each channel.
struct Channels {
  uint turn = 0;
  bool made[WALKS][VECTORS];
  metal::float4 radius[MOST];
  LensIntegral result[WALKS][MOST];
};
static thread_local Channels channel_walks;

struct Channel {
  // Which of the four channels it stands for, and its radius relative to the CoC.
  int members[4], count; float scale, size, side; metal::float2 phase;
  F red, green, blue, alpha, valid, presence; U skip; I open;
};

// `Lens::bounds` out of line: inside the walk it kept the compiler from inlining the rest, for half as many instructions more.
[[gnu::noinline]] static void clip(const Lens &at, const Box &raw, const F &px, const F &py, const F &smallest, const F &largest, I &shut, I &clear) {
  I closed, open; at.bounds(raw, px, py, smallest, largest, closed, open); shut = closed; clear = open;
}

// `simple` lenses only have the axial aberration. Except for the potential discs, the pixels share the radii too.
template <Walk walk, bool simple, class Nodes, class Topology>
void walk_channels(const F px, const F py, const F *radii, const U *skips, int count, LensIntegral *results, constant AdaptiveGatherSettings &settings,
                  constant ConvolveSettings &lens, const metal::Image *color, const metal::Image *metadata, const Nodes &nodes, const Nodes &near_nodes, const Nodes &far_nodes,
                  const Topology &topology, constant _mslBufferSizes &sizes, const Veil &veil, ChannelBins *bins) {
  constexpr bool near_tree = walk == NEAR || walk == POTENTIAL || walk == BINNED, potential = walk == POTENTIAL;
  const float sign = near_tree ? 1.0f : -1.0f;
  const Lens at(sign, settings, lens);
  const bool warped = !simple && at.warped, spherical = !simple && at.spherical, uniform = simple || at.uniform, catseye = !simple && at.masked;
  using R = std::conditional_t<potential, F, float>;
  Lists lists(at);
  if (!simple) lists.prepare(px, py, metadata->mw[0], metadata->mh[0]);
  // `known`: the places come from the lists. `eyed`: the cat's eye too, and no barn doors ask for more.
  const bool known = !simple && lists.ready, eyed = known && at.catseye && !at.doors;
  const auto larger = [](R a, float b) { return metal::max(a, R(b)); };
  const metal::float4 scales = axial_radii(sign, lens) * sign;
  Channel channels[4]; F sums[4]; F valids_[4], presences[4]; int used = 0;
  for (int c = 0; c < 4; c++) {
    int own = 0;
    while (own < used) {
      const int first = channels[own].members[0];
      if (channels[own].scale == scales[c] && (!potential || !some((radii[first] != radii[c]) | metal::as<I>(skips[first] != skips[c])))) break;
      own++;
    }
    sums[c] = 0.0f;
    if (own < used) { channels[own].members[channels[own].count++] = c; continue; }
    Channel &n = channels[used++];
    n.members[0] = c; n.count = 1; n.scale = scales[c]; n.size = metal::abs(scales[c]); n.side = sign * scales[c];
    n.phase = disc_phase(n.side, settings, lens);
    n.valid = n.presence = 0.0f; n.skip = skips[c];
  }
  // The potential discs of a channel have the same size in all nodes.
  EyeSize<F> potential_eyes[4];
  if (potential && eyed) for (int n = 0; n < used; n++) potential_eyes[n] = lists.eye_size(radii[channels[n].members[0]]);
  // The spherical curve is read by the size that the shader gives a node, which `Lists::box` can be over or under.
  const bool curved = spherical && warped && known;
  // Whether the discs of all channels have their middle on the pixel, so that these share the distances to it.
  bool centred = true;
  for (int n = 0; n < used; n++) centred &= channels[n].phase.x == 0.0f && channels[n].phase.y == 0.0f;
  const float least_scale = metal::min(metal::min(metal::abs(scales.x), metal::abs(scales.y)), metal::abs(scales.z));
  const uint total = topology[0].z, width = uint(metadata->mw[0]);
  const metal::float4 *const colors = color->px[0], *const metas = metadata->px[0];
  // Adds the lanes in `mask` of a node with the premultiplied colour `c`, its validity and its CoC.
  const auto add = [&](Channel &n, I mask, const metal::float4 &c, float part, float coc, F weight) {
    for (int k = 0; k < n.count; k++) sums[n.members[k]] += keep(mask, c[n.members[k]] * weight);
    n.valid += keep(mask, part * weight);
    n.presence = metal::max(n.presence, keep(mask & (weight > 0.0f), F(coc)));
  };
  const NodeSums *const rises = walk == HIDDEN ? rising_sums(far_nodes, BYTES_near_nodes(sizes), BYTES_far_nodes(sizes), total) : nullptr;
  uint reference = 0;
  while (reference < total) {
    I active = 0; uint next = total;
    for (int n = 0; n < used; n++) { channels[n].open = channels[n].skip <= reference; active |= channels[n].open; }
    if (!some(active)) {
      for (int n = 0; n < used; n++) next = metal::min(next, __builtin_reduce_min(channels[n].skip));
      reference = next; continue;
    }
    const IntegralNode node = load_node(reference, near_tree, near_nodes, far_nodes, topology, sizes);
    const uint end = node.subtree_end;
    if (!potential && node.weighted_valid <= 0.0f) { reference = end; continue; }
    // Pixels from which the veil hides nothing of the node.
    I bare = 0, shared = -1; F low = 1.0f, slope = 0.0f; bool weighed = walk != HIDDEN;
    if constexpr (walk == HIDDEN) {
      bare = ~(node.coc_max > veil.clear);
      if (!some(active & ~bare)) {
        for (int n = 0; n < used; n++) channels[n].skip = metal::select(channels[n].skip, U(end), channels[n].open);
        reference = end; continue;
      }
    }
    const auto add_node = [&](Channel &n, I mask, const IntegralNode &from, F weight) {
      if constexpr (walk == BINNED) { bins->add(n.members, n.count, mask, BinPlace(edge_coc(from)), from.weighted_premul, from.weighted_valid, weight); return; }
      add(n, mask, from.weighted_premul, from.weighted_valid, from.coc_max, walk == HIDDEN ? weight * low : weight);
      if constexpr (walk == HIDDEN) add(n, mask, rises[reference].weighted_premul, rises[reference].weighted_valid, from.coc_max, weight * slope);
    };
    const uint left = node.bounds.x, top = node.bounds.y, right = node.bounds.z, bottom = node.bounds.w;
    const Box raw{float(left) - px, float(top) - py, float(right - 1u) - px, float(bottom - 1u) - py};
    const float node_area = float((right - left) * (bottom - top));

    // `axial_disc_class` and `spherical_node_class`. The lens moves and shuts a potential disc by its own radius.
    float spread = potential ? occupancy_spread(node) : -1.0f;
    Lists::Group group; if (known) group = lists.group(float(left), float(top), float(right - 1u), float(bottom - 1u));
    Box seen = raw, box, offsets; I shut = 0, clear = -1; F closest, furthest; bool clipped = false, placed = false;
    // Squared distances of a node from the middle of a disc, and how far its nearest and furthest points may be.
    const auto measure = [&](const F &x0, const F &y0, const F &x1, const F &y1) {
      const F pad_x = metal::max(metal::max(metal::abs(x0), metal::abs(x1)), F(1.0f)) * SLACK, pad_y = metal::max(metal::max(metal::abs(y0), metal::abs(y1)), F(1.0f)) * SLACK;
      const F close_x = metal::max(metal::max(x0 - pad_x, F(0.0f)), -(x1 + pad_x)), close_y = metal::max(metal::max(y0 - pad_y, F(0.0f)), -(y1 + pad_y));
      const F away_x = metal::max(metal::abs(x0 - pad_x), metal::abs(x1 + pad_x)), away_y = metal::max(metal::abs(y0 - pad_y), metal::abs(y1 + pad_y));
      closest = close_x * close_x + close_y * close_y; furthest = away_x * away_x + away_y * away_y;
    };
    const auto look = [&](F smallest, F largest) {
      if (!uniform && !known) seen = at.distances(raw, px, py, smallest);
      if (simple) box = raw;
      else if (known) box = lists.box(group, px, py);
      else box = {metal::min(seen.x0 * at.sx, seen.x1 * at.sx), metal::min(seen.y0 * at.sy, seen.y1 * at.sy), metal::max(seen.x0 * at.sx, seen.x1 * at.sx), metal::max(seen.y0 * at.sy, seen.y1 * at.sy)};
      if (!uniform) { shut = 0; clear = at.bounded ? ~(smallest <= 0.0f) : I(0); clipped = !catseye; }
      if (spherical && !curved) offsets = scaled(warped ? seen : widen(raw), at.sx, at.sy);
      if (centred) measure(box.x0, box.y0, box.x1, box.y1);
    };
    if constexpr (!potential) look(F(node.coc_min), F(node.coc_max));
    I left_open = 0; bool looked = false; F last = 0.0f;
    for (int e = 0; e < used; e++) {
      Channel &n = channels[e];
      const I own = n.open;
      if (!some(own)) continue;
      R smallest, largest;
      if constexpr (potential) smallest = largest = radii[n.members[0]]; else { smallest = node.coc_min; largest = node.coc_max; }
      if constexpr (potential) if (!looked || (!uniform && some(smallest != last))) { look(smallest, largest); looked = true; last = smallest; }
      const R lower = larger(smallest * n.size, 0.5f), upper = larger(largest * n.size, 0.5f);
      if (!centred) measure(box.x0 + n.phase.x * lower, box.y0 + n.phase.y * lower, box.x1 + n.phase.x * upper, box.y1 + n.phase.y * upper);
      const R outer = upper + 0.5f, inner = larger(lower - 0.5f, 0.0f);
      n.open = own & ~bare & ~shut & ~(closest >= outer * outer);
      // What cat's eye and the barn doors shut is asked last: the disc alone settles most nodes.
      if (!uniform && !clipped && some(n.open)) {
        if (!eyed) clip(at, raw, px, py, F(smallest), F(largest), shut, clear);
        else if constexpr (potential) lists.eye_bounds(group, px, py, potential_eyes[e], potential_eyes[e], ~(smallest <= 0.0f), shut, clear);
        else if (smallest > 0.0f) { const EyeSize<float> small = lists.eye_size(smallest); lists.eye_bounds(group, px, py, small, largest == smallest ? small : lists.eye_size(largest), I(-1), shut, clear); }
        else shut = clear = 0;
        clipped = true;
        n.open &= ~shut;
      }
      if (!weighed && some(n.open)) {
        I hiding = ~bare; shared = veil.line(rises ? rises + reference : nullptr, hiding, low, slope); bare = ~hiding; weighed = true;
        n.open &= hiding;
      }
      I inside = n.open & shared & clear & (furthest <= inner * inner);
      // A node whose CoCs belong in different bins is asked for its parts.
      if (walk == BINNED && node.coc_max > node.coc_min * FAR_FILL_NODE_RATIO) inside = 0;
      F weight = 1.0f / (n.scale * n.scale);
      if (spherical && some(curved ? n.open & shared & clear : inside)) {
        const F k = at.k(F(upper), n.side); const I steady = k == at.k(F(lower), n.side), flat = (k == 0.0f) & steady;
        const F middle = F(0.5f * (lower + upper)); F mean;
        const auto settle = [&](const Box &offsets, float room) {
          const F half_diagonal = 0.5f * length(offsets.x1 - offsets.x0, offsets.y1 - offsets.y0);
          F x = 0.5f * (offsets.x0 + offsets.x1), y = 0.5f * (offsets.y0 + offsets.y1);
          if (n.side > 0.0f) { x += at.inverse_phase.x * middle; y += at.inverse_phase.y * middle; }
          F value, slope, third; Lens::derivatives(length(x, y) / middle, k, value, slope, third);
          if (spread < 0.0f) spread = node_spread(node, reference, near_tree, lens, near_nodes, far_nodes, topology, sizes);
          const F reach = half_diagonal / middle, second = reach * reach * third / 12.0f; mean = value + second;
          const I rejected = ~steady | (spread * reach * metal::abs(slope) > SPHERICAL_NODE_TOLERANCE * room * mean) | (metal::abs(second) > spherical_curvature_limit(spread) * room * mean);
          inside &= flat | ~rejected;
        };
        if (curved) {
          const auto held = [&](const Box &b) {
            measure(b.x0 + n.phase.x * lower, b.y0 + n.phase.y * lower, b.x1 + n.phase.x * upper, b.y1 + n.phase.y * upper);
            return furthest <= inner * inner;
          };
          const F own_closest = closest, own_furthest = furthest;
          const Box core = lists.core(group, px, py);
          inside = n.open & shared & clear & held(core);
          if (walk == BINNED && node.coc_max > node.coc_min * FAR_FILL_NODE_RATIO) inside = 0;
          if (some(inside)) settle(core, CURVE_ROOM);
          if (some(inside)) {
            if (!placed) { shader_box(at, raw, px, py, offsets); placed = true; }
            inside &= held(offsets); settle(offsets, 1.0f);
          }
          closest = own_closest; furthest = own_furthest;
        } else settle(offsets, 1.0f);
        weight = either(flat, weight, weight * mean);
      }
      if (some(inside)) {
        if constexpr (potential) {
          const F part = weight * (1.0f / larger(smallest * smallest, 0.25f));
          sums[n.members[0]] += keep(inside, node.occupied_area * part); n.valid += keep(inside, node_area * part);
        } else add_node(n, inside, node, weight);
        n.open &= ~inside;
      }
      left_open |= n.open;
      n.skip = metal::select(n.skip, U(end), own & ~n.open);
    }
    if (!some(left_open)) { reference = end; continue; }

    // `is_edge_disk` or `is_edge_potential`, with `edge_blocks` and `edge_channel_weights`.
    const float side = float(right - left);
    const bool edge = potential ? is_edge_potential(node, 1.0e9f, lens, near_nodes, topology, sizes)
                                : is_edge_disk(node, reference, near_tree, lens, near_nodes, far_nodes, topology, sizes);
    if (edge) {
      const float half = 0.5f * side;
      const F x = float(left) - px + 0.5f * (half - 1.0f), y = float(top) - py + 0.5f * (half - 1.0f);
      F moved_x[4], moved_y[4], shares[4], reaches[4]; I close = -1, shut = 0, whole;
      const bool cut = !simple && at.doors;
      if (cut && !potential) { at.door_node(raw, px, py, F(edge_coc(node)), shut, whole); close &= shut | whole; }
      for (int b = 0; b < 4; b++) {
        const F bx = x + half * float(BLOCK_X[b]), by = y + half * float(BLOCK_Y[b]);
        const float place_x = float(left) + 0.5f * (half - 1.0f) + half * float(BLOCK_X[b]), place_y = float(top) + 0.5f * (half - 1.0f) + half * float(BLOCK_Y[b]);
        if (warped && known) { const auto shift = lists.shift(place_x, place_y); moved_x[b] = shift.x(bx, by) * at.back_x; moved_y[b] = shift.y(bx, by) * at.back_y; }
        else {
          F ox = 0.0f, oy = 0.0f;
          if (warped) at.offset(px, py, bx, by, ox, oy);
          moved_x[b] = bx + ox; moved_y[b] = by + oy;
        }
        if (centred) reaches[b] = length(moved_x[b], moved_y[b]);
        shares[b] = potential || !catseye ? F(1.0f) : eyed ? lists.eye(place_x, place_y, bx, by, lists.eye_size(edge_coc(node))) : at.eye_opacity(px, py, bx, by, F(edge_coc(node)));
        if (cut && !potential) shares[b] = either(shut, F(0.0f), shares[b]);
      }
      if (warped) close &= compact(moved_x, moved_y, side);
      left_open = 0;
      for (int e = 0; e < used; e++) {
        Channel &n = channels[e];
        R coc;
        if constexpr (potential) coc = radii[n.members[0]]; else coc = edge_coc(node);
        I taken = n.open & shared & close;
        if constexpr (potential) taken &= (coc >= metal::max(EDGE_MIN_RADIUS, EDGE_MIN_RADIUS_SIDES * side)) & (coc * least_scale >= EDGE_MIN_CHANNEL_SIDES * side);
        if (potential && cut && some(taken)) { at.door_node(raw, px, py, F(coc), shut, whole); taken &= shut | whole; }
        if (some(taken)) {
          const R radius = larger(n.size * coc, 0.5f);
          const F k = spherical ? at.k(F(radius), n.side) : F(0.0f);
          F share[4];
          for (int b = 0; b < 4; b++) {
            const F reach = centred ? reaches[b] : length(moved_x[b] + n.phase.x * radius, moved_y[b] + n.phase.y * radius);
            F open = shares[b];
            if (potential && catseye) {
              const F bx = x + half * float(BLOCK_X[b]), by = y + half * float(BLOCK_Y[b]);
              open = eyed ? lists.eye(float(left) + 0.5f * (half - 1.0f) + half * float(BLOCK_X[b]), float(top) + 0.5f * (half - 1.0f) + half * float(BLOCK_Y[b]), bx, by, potential_eyes[e]) : at.eye_opacity(px, py, bx, by, F(coc));
            }
            if (potential && cut) open = either(shut, F(0.0f), open);
            if (spherical) {
              F value, slope, third; Lens::derivatives(reach / radius, k, value, slope, third);
              const I flat = k == 0.0f;
              taken &= flat | (0.5f * side / radius * metal::abs(slope) <= SPHERICAL_EDGE_SLOPE * value);
              open = either(flat, open, open * value);
            }
            share[b] = metal::min(metal::max((radius - reach) / half + 0.5f, F(0.0f)), F(1.0f)) * open;
          }
          const F weight = 0.25f * ((share[0] + share[1]) + (share[2] + share[3])) * (coc * coc) / (radius * radius);
          if constexpr (potential) {
            const F part = weight / (coc * coc);
            sums[n.members[0]] += keep(taken, node.occupied_area * part); n.valid += keep(taken, node_area * part);
          } else add_node(n, taken, node, weight);
          n.open &= ~taken;
          n.skip = metal::select(n.skip, U(end), taken);
        }
        left_open |= n.open;
      }
      if (!some(left_open)) { reference = end; continue; }
    }
    reference++;

    if (is_quad(node, lens)) {
      BinPlace places[4];
      float inverse[4], cocs[4], valids[4]; const metal::float4 *texels[4]; F at_x[4], at_y[4], from_x[4], from_y[4], shares[4], veiled[4], reaches[4]; bool weighed_eye[4] = {};
      for (int b = 0; b < 4; b++) {
        const size_t index = size_t(top + BLOCK_Y[b]) * width + left + BLOCK_X[b];
        const metal::float4 meta = metas[index];
        texels[b] = colors + index;
        const float part = metal::clamp(meta.y, 0.0f, 1.0f); inverse[b] = part > 0.0f ? 1.0f / part : 0.0f;
        const float coc = meta.x * inverse[b];
        cocs[b] = near_tree ? metal::max(coc, 0.0f) : metal::abs(coc);
        valids[b] = part * (near_tree ? metal::smoothstep(1.0f, 2.0f, metal::max(coc, 0.0f)) : 1.0f);
        if (!potential && !(valids[b] > 0.0f && cocs[b] > GATHER_MIN_COC)) continue;
        from_x[b] = (float(left) - px) + float(BLOCK_X[b]); from_y[b] = (float(top) - py) + float(BLOCK_Y[b]);
        at_x[b] = from_x[b]; at_y[b] = from_y[b];
        if (known) { const auto shift = lists.shift(float(left + BLOCK_X[b]), float(top + BLOCK_Y[b])); at_x[b] = shift.x(from_x[b], from_y[b]); at_y[b] = shift.y(from_x[b], from_y[b]); }
        else if (!simple) {
          F ox = 0.0f, oy = 0.0f;
          if (warped) at.offset(px, py, from_x[b], from_y[b], ox, oy);
          at_x[b] = (from_x[b] + ox) * at.sx; at_y[b] = (from_y[b] + oy) * at.sy;
        }
        if (centred) reaches[b] = length(at_x[b], at_y[b]);
        if (walk == HIDDEN) veiled[b] = veil.of(cocs[b]);
        if constexpr (walk == BINNED) places[b] = BinPlace(cocs[b]);
      }
      for (int e = 0; e < used; e++) {
        Channel &n = channels[e];
        if (!some(n.open)) continue;
        F weights[4]; I any = 0;
        for (int b = 0; b < 4; b++) {
          weights[b] = 0.0f;
          if (!potential && !(valids[b] > 0.0f && cocs[b] > GATHER_MIN_COC)) continue;
          R coc;
          if constexpr (potential) coc = radii[n.members[0]]; else coc = cocs[b];
          const R radius = coc * n.size, support = larger(radius, 0.5f);
          const F reach = centred ? reaches[b] : length(at_x[b] + n.phase.x * support, at_y[b] + n.phase.y * support);
          F cover = metal::min(metal::max(support - reach + 0.5f, F(0.0f)), F(1.0f));
          if (!some(n.open & (cover > 0.0f))) continue;
          // The channels share the cat's eye of a source, which is worked out for the first one that it reaches.
          if (!potential && catseye && !weighed_eye[b]) { shares[b] = eyed ? lists.eye(float(left + BLOCK_X[b]), float(top + BLOCK_Y[b]), from_x[b], from_y[b], lists.eye_size(cocs[b])) : at.opacity(px, py, from_x[b], from_y[b], F(cocs[b])); weighed_eye[b] = true; }
          if (catseye) cover = cover * (!potential ? shares[b] : eyed ? lists.eye(float(left + BLOCK_X[b]), float(top + BLOCK_Y[b]), from_x[b], from_y[b], potential_eyes[e]) : at.opacity(px, py, from_x[b], from_y[b], F(coc)));
          if (spherical) cover = cover * at.profile(reach, F(radius) * (n.side > 0.0f ? 1.0f : -1.0f), n.side);
          weights[b] = cover * (1.0f / (support * support));
          if (!potential) weights[b] *= valids[b];
          if (walk == HIDDEN) weights[b] *= veiled[b];
          any |= weights[b] != 0.0f;
        }
        if (!some(any & n.open)) continue;
        if constexpr (potential) {
          sums[n.members[0]] += keep(n.open, (weights[0] * valids[0] + weights[1] * valids[1]) + (weights[2] * valids[2] + weights[3] * valids[3]));
        } else if constexpr (walk == BINNED) {
          for (int b = 0; b < 4; b++) if (some(n.open & (weights[b] != 0.0f))) bins->add(n.members, n.count, n.open, places[b], *texels[b] * inverse[b], 1.0f, weights[b]);
          continue;
        } else {
          F w[4];
          for (int b = 0; b < 4; b++) w[b] = weights[b] * inverse[b];
          for (int k = 0; k < n.count; k++) {
            const int c = n.members[k];
            sums[c] += keep(n.open, ((*texels[0])[c] * w[0] + (*texels[1])[c] * w[1]) + ((*texels[2])[c] * w[2] + (*texels[3])[c] * w[3]));
          }
          if (walk != HIDDEN) for (int b = 0; b < 4; b++) n.presence = metal::max(n.presence, keep(n.open & (weights[b] > 0.0f), F(cocs[b])));
        }
        n.valid += keep(n.open, (weights[0] + weights[1]) + (weights[2] + weights[3]));
      }
      continue;
    }
    if ((node.leaves >> 28u) == 0u) continue;
    // Pixels at the edges of frames whose sides aren't powers of two: `disk_leaf` and `potential_leaf`.
    for (uint child = 0; child < 4u; child++) {
      if (!has_leaf(node, child)) continue;
      const metal::uint2 place = leaf_position(node, child);
      const size_t index = size_t(place.y) * width + place.x;
      const metal::float4 meta = metas[index];
      const float part = metal::clamp(meta.y, 0.0f, 1.0f), raw_coc = part > 0.0f ? meta.x / part : 0.0f;
      const float occupied = part * (near_tree ? metal::smoothstep(1.0f, 2.0f, metal::max(raw_coc, 0.0f)) : 1.0f);
      const float own_coc = near_tree ? metal::max(raw_coc, 0.0f) : metal::abs(raw_coc);
      if (!potential && !(occupied > 0.0f && own_coc > 0.5f)) continue;
      const metal::float4 premul = potential ? metal::float4(0.0f) : colors[index] / part * occupied;
      const F dx = float(place.x) - px, dy = float(place.y) - py;
      F ox = 0.0f, oy = 0.0f;
      if (warped) at.offset(px, py, dx, dy, ox, oy);
      const F x = (dx + ox) * at.sx, y = (dy + oy) * at.sy;
      for (int e = 0; e < used; e++) {
        Channel &n = channels[e];
        if (!some(n.open)) continue;
        const F coc = potential ? radii[n.members[0]] : F(own_coc), radius = coc * n.size, support = metal::max(radius, F(0.5f));
        const F reach = length(x + n.phase.x * support, y + n.phase.y * support);
        const F cover = metal::min(metal::max((support - reach) + 0.5f, F(0.0f)), F(1.0f)) * at.profile(reach, radius * (n.side > 0.0f ? 1.0f : -1.0f), n.side);
        F weight = keep(n.open, cover / metal::max(radius * radius, F(0.25f)) * at.opacity(px, py, dx, dy, coc));
        if (walk == HIDDEN) weight *= veil.of(own_coc);
        if constexpr (walk == BINNED) { bins->add(n.members, n.count, n.open, BinPlace(own_coc), premul, occupied, weight); continue; }
        if constexpr (potential) sums[n.members[0]] += weight * occupied;
        else {
          for (int k = 0; k < n.count; k++) sums[n.members[k]] += premul[n.members[k]] * weight;
          n.presence = metal::max(n.presence, keep(weight > 0.0f, F(own_coc)));
        }
        n.valid += potential ? weight : occupied * weight;
      }
    }
  }
  if constexpr (walk == BINNED) return;
  for (int e = 0; e < used; e++) for (int k = 0; k < channels[e].count; k++) {
    const int c = channels[e].members[k];
    if (potential) sums[c] = sums[channels[e].members[0]];
    valids_[c] = channels[e].valid; presences[c] = channels[e].presence;
  }
  for (int lane = 0; lane < count; lane++) for (int c = 0; c < 4; c++) {
    results[lane].premul[c] = sums[c][lane]; results[lane].valid[c] = valids_[c][lane]; results[lane].presence[c] = potential ? 0.0f : presences[c][lane];
  }
}

template <Walk walk, class Nodes, class Topology>
void run_channels(const F px, const F py, const F *radii, const U *skips, int count, LensIntegral *results, constant AdaptiveGatherSettings &settings,
                  constant ConvolveSettings &lens, const metal::Image *color, const metal::Image *metadata, const Nodes &nodes, const Nodes &near_nodes, const Nodes &far_nodes,
                  const Topology &topology, constant _mslBufferSizes &sizes, const Veil &veil = {}, ChannelBins *bins = nullptr) {
  const Lens at(walk == NEAR || walk == POTENTIAL || walk == BINNED ? 1.0f : -1.0f, settings, lens);
  if (at.uniform && !at.spherical && at.sx == 1.0f && at.sy == 1.0f)
    walk_channels<walk, true>(px, py, radii, skips, count, results, settings, lens, color, metadata, nodes, near_nodes, far_nodes, topology, sizes, veil, bins);
  else walk_channels<walk, false>(px, py, radii, skips, count, results, settings, lens, color, metadata, nodes, near_nodes, far_nodes, topology, sizes, veil, bins);
}

// Where the pixel `destination` is in the packet, when the packed walks know the lens; -1 otherwise.
AI int channel_lane(metal::uint2 destination, float sign_value, bool near_tree, metal::uint2 origin, constant AdaptiveGatherSettings &settings, constant ConvolveSettings &lens,
                    const metal::Image *color, const metal::Image *metadata) {
  const Packet &p = packet;
  int lane = 0;
  while (lane < p.count && !(p.at[lane].x == destination.x && p.at[lane].y == destination.y)) lane++;
  const uint kind = lens_flags(lens);
  const metal::float4 scales = axial_radii(sign_value, lens);
  const bool whole = settings.frame.x * settings.frame.y > 1u && metadata->mw[0] == int(settings.frame.x) && metadata->mh[0] == int(settings.frame.y) &&
                     color->mw[0] == metadata->mw[0] && color->mh[0] == metadata->mh[0];
  const bool known = (kind & GLOBAL_SIMPLE_DISC) != 0u && (kind & GLOBAL_AXIAL_ABERRATION) != 0u && !metal::all(scales == scales.x) && !metal::any(scales == 0.0f);
  if (lane == p.count || !whole || !known || near_tree != (sign_value > 0.0f) || origin.x != 0u || origin.y != 0u) return -1;
  Channels &d = channel_walks;
  if (d.turn != p.turn) { d.turn = p.turn; memset(d.made, 0, sizeof d.made); }
  return lane;
}

// The places of the sixteen pixels of `packet` from `first` on, of which `count` are there.
AI void channel_places(int first, int count, F &px, F &py) {
  px = py = 0.0f;
  for (int k = 0; k < count; k++) { px[k] = float(packet.at[first + k].x); py[k] = float(packet.at[first + k].y); }
}
} // namespace packets

// `disk_tree`, for the fifteen pixels around `destination` too when it is in the packet.
template <class Nodes, class Bounds, class Topology>
LensIntegral disk_tree(metal::uint2 destination, float sign_value, float search_radius, bool near_tree, metal::uint2 origin, constant AdaptiveGatherSettings &settings,
                       metal::sampler linear_sampler, metal::texture2d<float> near_color, metal::texture2d<float> far_color, metal::texture2d<float> near_metadata,
                       metal::texture2d<float> far_metadata, constant ConvolveSettings &lens, const Nodes &near_nodes, const Nodes &far_nodes,
                       metal::texture2d_array<float> aperture, const Bounds &aperture_bounds, const Topology &topology, 
                       constant _mslBufferSizes &sizes) {
  using namespace packets;
  const metal::Image *const metadata = near_tree ? near_metadata.i : far_metadata.i, *const color = near_tree ? near_color.i : far_color.i;
  const int lane = search_radius == 1.0f ? channel_lane(destination, sign_value, near_tree, origin, settings, lens, color, metadata) : -1;
  if (lane < 0) return disk_tree_one(destination, sign_value, search_radius, near_tree, origin, settings, linear_sampler, near_color, far_color, near_metadata, far_metadata,
                                     lens, near_nodes, far_nodes, aperture, aperture_bounds, topology, sizes);
  Channels &d = channel_walks;
  const Walk walk = near_tree ? NEAR : FAR;
  const int v = lane / LANES, first = v * LANES, count = metal::min(packet.count - first, LANES);
  if (!d.made[walk][v]) {
    F px, py, radii[4]; U skips[4];
    channel_places(first, count, px, py);
    U skip = ~0u;
    for (int k = 0; k < count; k++) skip[k] = 0u;
    for (int c = 0; c < 4; c++) { radii[c] = 1.0f; skips[c] = skip; }
    if (near_tree) run_channels<NEAR>(px, py, radii, skips, count, d.result[walk] + first, settings, lens, color, metadata, near_nodes, near_nodes, far_nodes, topology, sizes);
    else run_channels<FAR>(px, py, radii, skips, count, d.result[walk] + first, settings, lens, color, metadata, far_nodes, near_nodes, far_nodes, topology, sizes);
    d.made[walk][v] = true;
  }
  return d.result[walk][lane];
}

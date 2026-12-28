// `far_occlusion_from_fill` and `far_walk` of adaptive_convolution.wgsl for the pixels of a packet at once. build.rs
// includes this in the kernels of the far occlusion pass, right after fill_packets.h, and renames the functions of the
// shader to `far_occlusion_from_fill_one` and `far_walk_one`.
//
// The pixels of a packet walk the far tree together, each with the fraction that its own occlusion hides of a node.
// Every pixel adds the same terms as `far_walk_one`, so the sums are equal but for rounding. Change them together.
namespace packets {
// Where the lens of each pixel of the packet of the same `turn` is full.
struct Occlusions {
  uint turn = ~0u;
  Occlusion at[sizeof(packet.at) / sizeof(packet.at[0])];
};
static thread_local Occlusions occlusions;

// `far_occlusion_from_fill`. A disc that stays inside the frame has all of its share, which needs no arc cosine.
inline Occlusion occlusion_of(metal::uint2 at, metal::uint2 frame, const float *bins) {
  struct Radii { float of[FAR_FILL_BINS]; Radii() { for (uint bin = 0; bin < FAR_FILL_BINS; bin++) of[bin] = GATHER_MIN_COC * metal::exp2(float(bin) / FAR_FILL_BINS_PER_OCTAVE); } };
  static const Radii radii;
  const float inside = metal::min(metal::min(float(at.x), float(at.y)), metal::min(float(frame.x) - float(at.x), float(frame.y) - float(at.y)) - 1.0f) + 0.5f;
  float full = 0.0f, moment = 0.0f, own[FAR_FILL_BINS] = {};
  for (uint bin = 0; bin < FAR_FILL_BINS; bin++) {
    if (bins[bin] <= 0.0f) continue;
    const float filled = radii.of[bin] <= inside ? bins[bin] : bins[bin] / far_frame_share(at, frame, radii.of[bin]);
    const float open = metal::max(metal::min(FAR_FILL_MOST - full, (FAR_FILL_FULL - full) * FAR_FILL_CLOSING), 0.0f);
    if (filled > open) return {float(bin), open / filled};
    full += filled; own[bin] = filled; moment += filled * float(bin);
  }
  // `far_deeper`.
  if (full > 0.0f && full < FAR_FILL_FULL) {
    const float middle = moment / full;
    float behind = 0.0f;
    for (uint bin = uint(metal::max(middle - FAR_DEEPER_SOFT, 0.0f)); bin < FAR_FILL_BINS; bin++) behind += own[bin] * far_behind(float(bin) - middle);
    if (behind > FAR_DEEPER_LEAST) return {middle, 1.0f + (FAR_FILL_FULL - full) * metal::smoothstep(FAR_DEEPER_LEAST, FAR_DEEPER_SURE, behind) / behind};
  }
  return {float(FAR_FILL_BINS), 1.0f};
}
} // namespace packets

// `far_occlusion_from_fill`, for the whole packet when `destination` is in it.
template <class Fill> AI FarOcclusion far_occlusion_from_fill(metal::uint2 destination, metal::uint2 frame, const Fill &fill) {
  using namespace packets;
  FarOcclusion result = far_unoccluded();
  const auto as_result = [&](const Occlusion &own) { result.full = own.full; result.visible = own.visible; return result; };
  if (fills.turn == packet.turn) for (int lane = 0; lane < packet.count; lane++) {
    if (packet.at[lane].x != destination.x || packet.at[lane].y != destination.y) continue;
    if (occlusions.turn != packet.turn) {
      for (int k = 0; k < packet.count; k++) occlusions.at[k] = occlusion_of(packet.at[k], frame, fills.bins[k]);
      occlusions.turn = packet.turn;
#ifndef PLAIN_PACKETS
      for (int k = 0; k < packet.count; k++) if (occlusions.at[k].full < float(FAR_FILL_BINS)) veiled_turn = packet.turn;
#endif
    }
    return as_result(occlusions.at[lane]);
  }
  return as_result(occlusion_of(destination, frame, fill.inner));
}

#ifdef PLAIN_PACKETS
namespace packets {
// The hidden sums of the pixels of the packet of the same `turn`.
struct Hidden { uint turn = ~0u; FarWalk at[LANES]; };
static thread_local Hidden hidden_walks;

template <class Nodes, class Topology>
__attribute__((noinline)) void hidden_walk(constant ConvolveSettings &lens, const metal::Image *color, const metal::Image *metadata, const Nodes &nodes, const Nodes &near_nodes,
                 const Topology &topology, const NodeSums *rises, constant _mslBufferSizes &sizes) {
  F px{}, py{}; Veil veil; U skip = ~0u;
  for (int lane = 0; lane < packet.count; lane++) {
    px[lane] = float(packet.at[lane].x); py[lane] = float(packet.at[lane].y);
    if (veil.set(lane, occlusions.at[lane])) skip[lane] = 0u;
  }
  veil.finish();
  F red = 0.0f, green = 0.0f, blue = 0.0f, alpha = 0.0f, valid = 0.0f;
  const uint count = topology[0].z, width = uint(metadata->mw[0]);
  const metal::float4 *const colors = color->px[0], *const metas = metadata->px[0];
  uint reference = 0;
  while (reference < count) {
    const metal::uint4 place = topology[reference];
    const NodeSums &sums = nodes[reference];
    const uint end = place.z;
    if (sums.weighted_valid <= 0.0f) { reference = end; continue; }
    const I active = skip <= reference;
    I open = active & (sums.coc_max > veil.clear);
    if (!some(open)) { reference = end; continue; }
    const uint left = place.x & 0xffffu, top = place.x >> 16u, right = place.y & 0xffffu, bottom = place.y >> 16u;

    // `far_hidden_node_class` of a plain disc.
    const F low_x = float(left) - px, high_x = float(right - 1u) - px, low_y = float(top) - py, high_y = float(bottom - 1u) - py;
    const F close_x = metal::max(metal::max(low_x, F(0.0f)), -high_x), close_y = metal::max(metal::max(low_y, F(0.0f)), -high_y);
    const F away_x = metal::max(metal::abs(low_x), metal::abs(high_x)), away_y = metal::max(metal::abs(low_y), metal::abs(high_y));
    const float outer = metal::max(sums.coc_max, GATHER_MIN_COC) + 0.5f, inner = sums.coc_min >= GATHER_MIN_COC ? sums.coc_min - 0.5f : -1.0f;
    open &= ~(close_x * close_x + close_y * close_y >= outer * outer);
    if (!some(open)) { reference = end; continue; }

    const uint leaves = place.w;
    F low, slope; I shared = veil.line(rises ? rises + reference : nullptr, open, low, slope);
    if (some(shared)) {
      const NodeSums &rise = rises[reference];
      const auto add = [&](I lanes, F cover) {
        const F flat = keep(lanes, cover * low), rising = keep(lanes, cover * slope);
        red += sums.weighted_premul.x * flat + rise.weighted_premul.x * rising; green += sums.weighted_premul.y * flat + rise.weighted_premul.y * rising;
        blue += sums.weighted_premul.z * flat + rise.weighted_premul.z * rising; alpha += sums.weighted_premul.w * flat + rise.weighted_premul.w * rising;
        valid += sums.weighted_valid * flat + rise.weighted_valid * rising;
        open &= ~lanes;
      };
      if (inner >= 0.0f) {
        const I inside = shared & (away_x * away_x + away_y * away_y <= inner * inner);
        if (some(inside)) { add(inside, F(1.0f)); shared &= ~inside; }
      }
      if (some(shared) && sums.coc_max - sums.coc_min <= EDGE_MAX_COC_RANGE) {
        const IntegralNode node{sums.weighted_premul, {left, top, right, bottom}, end, place.w, sums.coc_min, sums.coc_max, sums.weighted_valid, sums.occupied_area};
        if (is_edge_disk(node, reference, false, lens, near_nodes, nodes, topology, sizes)) {
          const float coc = edge_coc(node), half = 0.5f * float(right - left);
          const F x = low_x + 0.5f * (half - 1.0f), y = low_y + 0.5f * (half - 1.0f);
          F cover[4];
          for (int k = 0; k < 4; k++) {
            const F bx = x + half * float(BLOCK_X[k]), by = y + half * float(BLOCK_Y[k]);
            cover[k] = metal::clamp((coc - metal::sqrt(bx * bx + by * by)) / half + 0.5f, 0.0f, 1.0f);
          }
          add(shared, 0.25f * ((cover[0] + cover[1]) + (cover[2] + cover[3])));
        }
      }
    }
    if (!some(open)) { reference = end; continue; }
    skip = metal::select(skip, U(end), active & ~open);
    reference++;

    if ((leaves >> 28u) == 0u) continue;
    const uint half = leaves & 0x0fffffffu;
    for (uint child = 0; child < 4u; child++) {
      if ((leaves & (1u << (28u + child))) == 0u) continue;
      const uint x = left + (child & 1u) * half, y = top + (child >> 1u) * half;
      const size_t at = size_t(y) * width + x;
      const Pixel pixel = read_pixel<false>(metas[at]);
      if (!(pixel.valid > 0.0f && pixel.coc > GATHER_MIN_COC)) continue;
      const I behind = open & (pixel.coc > veil.clear);
      if (!some(behind)) continue;
      const F dx = float(x) - px, dy = float(y) - py;
      const F cover = metal::clamp(pixel.coc - metal::sqrt(dx * dx + dy * dy) + 0.5f, 0.0f, 1.0f);
      if (!some(behind & (cover > 0.0f))) continue;
      const F weight = keep(behind, cover * veil.of(pixel.coc)) * (pixel.valid / (pixel.coc * pixel.coc));
      const metal::float4 own = colors[at] * pixel.inverse;
      red += own.x * weight; green += own.y * weight; blue += own.z * weight; alpha += own.w * weight;
      valid += weight;
    }
  }
  for (int lane = 0; lane < packet.count; lane++) {
    FarWalk &own = hidden_walks.at[lane];
    own.far = 0.0f; own.premul = metal::float4{red[lane], green[lane], blue[lane], alpha[lane]}; own.valid = metal::float4(valid[lane]);
  }
}
} // namespace packets

// `far_walk`, for the whole packet when `destination` is in it.
template <class Nodes, class Bounds, class Topology>
AI FarWalk far_walk(metal::uint2 destination, FarOcclusion occlusion, metal::uint2 origin, metal::uint2 extent, constant AdaptiveGatherSettings &settings,
                    metal::sampler linear_sampler, metal::texture2d<float> near_color, metal::texture2d<float> far_color, metal::texture2d<float> near_metadata,
                    metal::texture2d<float> far_metadata, constant ConvolveSettings &lens, const Nodes &near_nodes, const Nodes &far_nodes,
                    metal::texture2d_array<float> aperture, const Bounds &aperture_bounds, const Topology &topology, metal::texture2d<float> near_map,
                    constant _mslBufferSizes &sizes) {
  using namespace packets;
  const metal::Image *const metadata = far_metadata.i, *const color = far_color.i;
  // Placeholders are smaller than the frame. They read as zero, which only the checked reads of the shader do.
  const bool whole = !ECLIPSED && origin.x == 0u && origin.y == 0u && extent.x * extent.y > 1u && metadata->mw[0] == int(extent.x) && metadata->mh[0] == int(extent.y) &&
                     color->mw[0] == metadata->mw[0] && color->mh[0] == metadata->mh[0] && BYTES_far_nodes(sizes) / sizeof(NodeSums) >= topology[0].z;
  const int lane = whole && occlusions.turn == packet.turn ? packet.find(destination) : -1;
  if (lane >= 0 && occlusions.at[lane].full == occlusion.full && occlusions.at[lane].visible == occlusion.visible) {
    if (hidden_walks.turn != packet.turn && fused.turn == packet.turn) {
      for (int k = 0; k < packet.count; k++) {
        const LensIntegral own = fused.at[0].hidden(k, occlusions.at[k]);
        hidden_walks.at[k].far = 0.0f; hidden_walks.at[k].premul = own.premul; hidden_walks.at[k].valid = own.valid;
      }
      hidden_walks.turn = packet.turn;
    }
    if (hidden_walks.turn != packet.turn) {
      hidden_walk(lens, color, metadata, far_nodes, near_nodes, topology, rising_sums(far_nodes, BYTES_near_nodes(sizes), BYTES_far_nodes(sizes), topology[0].z), sizes);
      hidden_walks.turn = packet.turn;
    }
    return hidden_walks.at[lane];
  }
  return far_walk_one(destination, occlusion, origin, extent, settings, linear_sampler, near_color, far_color, near_metadata, far_metadata, lens, near_nodes, far_nodes,
                      aperture, aperture_bounds, topology, near_map, sizes);
}
#else
// `far_walk`, for the pixels around `destination` too when it is in the packet. An image aperture weighs groups of
// pixels as its far gather does, so what is hidden and what it is taken from agree.
template <class Nodes, class Bounds, class Topology>
FarWalk far_walk(metal::uint2 destination, FarOcclusion occlusion, metal::uint2 origin, metal::uint2 extent, constant AdaptiveGatherSettings &settings,
                 metal::sampler linear_sampler, metal::texture2d<float> near_color, metal::texture2d<float> far_color, metal::texture2d<float> near_metadata,
                 metal::texture2d<float> far_metadata, constant ConvolveSettings &lens, const Nodes &near_nodes, const Nodes &far_nodes,
                 metal::texture2d_array<float> aperture, const Bounds &aperture_bounds, const Topology &topology, metal::texture2d<float> near_map,
                 constant _mslBufferSizes &sizes) {
  using namespace packets;
  Packet &p = packet;
  const metal::Image *const metadata = far_metadata.i, *const color = far_color.i;
  int lane = 0;
  while (lane < p.count && !(p.at[lane].x == destination.x && p.at[lane].y == destination.y)) lane++;
  // Placeholders are smaller than the frame. They read as zero, which only the checked reads of the shader do.
  const bool whole = !ECLIPSED && origin.x == 0u && origin.y == 0u && extent.x * extent.y > 1u && metadata->mw[0] == int(extent.x) && metadata->mh[0] == int(extent.y) &&
                     color->mw[0] == metadata->mw[0] && color->mh[0] == metadata->mh[0];
  // A disc whose channels each have a radius.
  if (whole && occlusions.turn == p.turn) {
    const int own = channel_lane(destination, -1.0f, false, origin, settings, lens, color, metadata);
    if (own >= 0 && occlusions.at[own].full == occlusion.full && occlusions.at[own].visible == occlusion.visible) {
      Channels &d = channel_walks;
      const int v = own / LANES, first = v * LANES, count = metal::min(p.count - first, LANES);
      if (!d.made[HIDDEN][v]) {
        F px, py, radii[4]; U skips[4], skip = ~0u; Veil veil;
        channel_places(first, count, px, py);
        for (int k = 0; k < count; k++) if (veil.set(k, occlusions.at[first + k])) skip[k] = 0u;
        veil.finish();
        for (int c = 0; c < 4; c++) { radii[c] = 1.0f; skips[c] = skip; }
        run_channels<HIDDEN>(px, py, radii, skips, count, d.result[HIDDEN] + first, settings, lens, color, metadata, far_nodes, near_nodes, far_nodes, topology, sizes, veil);
        d.made[HIDDEN][v] = true;
      }
      FarWalk sums = far_walk_empty();
      sums.premul = d.result[HIDDEN][own].premul; sums.valid = d.result[HIDDEN][own].valid;
      return sums;
    }
  }
  const bool disc = (lens_flags(lens) & (GLOBAL_SIMPLE_DISC | GLOBAL_AXIAL_ABERRATION)) == GLOBAL_SIMPLE_DISC;
  if (lane < p.count && whole && occlusions.turn == p.turn && occlusions.at[lane].full == occlusion.full && occlusions.at[lane].visible == occlusion.visible) {
    if (disc) {
      Discs &d = discs;
      if (d.turn != p.turn) { d.turn = p.turn; memset(d.made, 0, sizeof d.made); }
      const int v = lane / LANES, first = v * LANES, count = metal::min(p.count - first, LANES);
      if (!d.made[HIDDEN][v] && fused.turn == p.turn) {
        for (int k = 0; k < count; k++) d.result[HIDDEN][first + k] = fused.at[v].hidden(k, occlusions.at[first + k]);
        d.made[HIDDEN][v] = true;
      }
      if (!d.made[HIDDEN][v]) {
        F px = 0.0f, py = 0.0f; U skip = ~0u; Veil veil;
        for (int k = 0; k < count; k++) {
          px[k] = float(p.at[first + k].x); py[k] = float(p.at[first + k].y);
          if (veil.set(k, occlusions.at[first + k])) skip[k] = 0u;
        }
        veil.finish();
        run_discs<HIDDEN>(px, py, F(1.0f), skip, count, d.result[HIDDEN] + first, settings, lens, color, metadata, far_nodes, near_nodes, far_nodes, topology, sizes, veil);
        d.made[HIDDEN][v] = true;
      }
      const LensIntegral &own = d.result[HIDDEN][lane];
      FarWalk sums = far_walk_empty();
      sums.premul = own.premul; sums.valid = own.valid;
      return sums;
    }
    if (walks_image(-1.0f, lens, aperture)) {
      const metal::float4 scales = is_axial_image_aperture(lens, aperture) ? image_scales(-1.0f, lens) : metal::float4(1.0f);
      FarWalk sums = far_walk_empty();
      for (int c = 0; c < 4; c++) {
        const TileWalk &walk = tile_walk<true>(destination, -1.0f, false, scales[c], settings, linear_sampler, color, metadata, lens, near_nodes, far_nodes, aperture, topology, sizes, occlusions.at);
        const int n = p.place[lane] / LANES, k = p.place[lane] % LANES;
        sums.premul[c] = walk.premul[c][n][k]; sums.valid[c] = walk.valid[walk.channels == 1 ? 0 : c][n][k];
      }
      return sums;
    }
  }
  return far_walk_one(destination, occlusion, origin, extent, settings, linear_sampler, near_color, far_color, near_metadata, far_metadata, lens, near_nodes, far_nodes,
                      aperture, aperture_bounds, topology, near_map, sizes);
}
#endif

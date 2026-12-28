// `far_disc_bins` of adaptive_convolution.wgsl for the pixels of a packet at once: the gather, the fill and the hidden
// sources of a plain disc in one walk of the far tree. fill_packets.h includes this in the kernels of plain discs.
//
// Inside a disc every source weighs the same for all pixels. So the walk judges each node by the box around the pixels,
// adds up what lies inside all of their discs once with plain numbers, and works out a weight for each pixel only where
// a rim crosses. Every node is weighed as `far_disc_range` does. Change the two together.
//
// The fill takes a node of one bin whole for a pixel whose disc holds it, and by its parts for the others. Both have to
// stay as they are in the shader: the two put sources into slightly different bins.
#include "fused_bins.h"
namespace packets {
// Fills `fused` for the packet.
template <class Nodes, class Topology>
__attribute__((noinline)) void fused_walk(const Packet &p, constant ConvolveSettings &lens, const metal::Image *color, const metal::Image *metadata, const Nodes &nodes,
                                          const Nodes &near_nodes, const Topology &topology, constant _mslBufferSizes &sizes) {
  FusedBins &to = fused.at[0];
  to.clear();
  // Lanes without a pixel repeat the first one.
  F px, py;
  float first_x = 1.0e9f, last_x = 0.0f, first_y = 1.0e9f, last_y = 0.0f;
  for (int lane = 0; lane < LANES; lane++) {
    const metal::uint2 at = p.at[lane < p.count ? lane : 0];
    px[lane] = float(at.x); py[lane] = float(at.y);
    first_x = metal::min(first_x, px[lane]); last_x = metal::max(last_x, px[lane]);
    first_y = metal::min(first_y, py[lane]); last_y = metal::max(last_y, py[lane]);
  }
  const uint count = topology[0].z, width = uint(metadata->mw[0]);
  const metal::float4 *const colors = color->px[0], *const metas = metadata->px[0];
  const NodeSums *const rises = rising_sums(nodes, BYTES_near_nodes(sizes), BYTES_far_nodes(sizes), count);
  // The fill takes larger nodes than the gather, which then goes on below them.
  uint reference = 0u, fill_from = 0u;
  // The same for each pixel, up to `fill_apart`, the end of the last node that only some of them took.
  U fill_skip = 0u;
  uint fill_apart = 0u;
  while (reference < count) {
    const metal::uint4 place = topology[reference];
    const NodeSums &sums = nodes[reference];
    const uint end = place.z;
    if (sums.weighted_valid <= 0.0f) { reference = end; continue; }
    const float left = float(place.x & 0xffffu), top = float(place.x >> 16u), right = float((place.y & 0xffffu) - 1u), bottom = float((place.y >> 16u) - 1u);
    // The least and the most distance between a pixel and a source, squared.
    const float close_x = metal::max(metal::max(left - last_x, first_x - right), 0.0f), close_y = metal::max(metal::max(top - last_y, first_y - bottom), 0.0f);
    const float outer = sums.coc_max + 0.5f;
    if (close_x * close_x + close_y * close_y >= outer * outer) { reference = end; continue; }
    const float away_x = metal::max(last_x - left, right - first_x), away_y = metal::max(last_y - top, bottom - first_y);
    const float inner = metal::max(sums.coc_min - 0.5f, 0.0f);
    const bool inside = away_x * away_x + away_y * away_y <= inner * inner;
    // Whether all pixels still ask for the fill here, or only those of `filling`.
    bool fills = reference >= fill_from, apart = fills && reference < fill_apart;
    I filling = 0;
    if (apart) { filling = fill_skip <= reference; fills = false; apart = some(filling); }
    const auto fill_apart_with = [&](float coc, float filled, const F &weight) { add_fused(to, coc, source_of(metal::float4(0.0f), 0.0f, filled), keep(filling, weight), 5, 6); };
    if (sums.coc_max <= sums.coc_min * FAR_FILL_NODE_RATIO) {
      const IntegralNode node{sums.weighted_premul, {place.x & 0xffffu, place.x >> 16u, place.y & 0xffffu, place.y >> 16u}, end, place.w, sums.coc_min, sums.coc_max, sums.weighted_valid, sums.occupied_area};
      const float coc = edge_coc(node);
      if (inside) {
        const NodeSums *const rise = rises ? rises + reference : nullptr;
        if (apart) { fill_apart_with(coc, sums.weighted_valid, F(1.0f)); fill_from = end; apart = false; }
        if (fills) { add_fused(to, coc, source_of(metal::float4(0.0f), 0.0f, sums.weighted_valid)); fill_from = end; fills = false; }
        // The colour goes to its two bins without rounding, where the sources lie between two that follow each other.
        if (rise && rise->coc_max <= rise->coc_min + 1.0f) {
          add_fused(to, uint(rise->coc_min), source_of(sums.weighted_premul, sums.weighted_valid, 0.0f), source_of(rise->weighted_premul, rise->weighted_valid, 0.0f));
          reference = end; continue;
        }
      } else {
        const float size_x = right - left + 1.0f, size_y = bottom - top + 1.0f;
        if (coc >= FAR_FILL_RIM_SIDES * metal::max(right - left, bottom - top) + FAR_FILL_RIM_SIDES) {
          const bool edge = is_edge_disk(node, reference, false, lens, near_nodes, nodes, topology, sizes);
          if (edge || fills || apart) {
            const float slope = 4.0f / (size_x + size_y);
            const F near_x = (left - 0.5f + 0.25f * size_x) - px, near_y = (top - 0.5f + 0.25f * size_y) - py, far_x = near_x + 0.5f * size_x, far_y = near_y + 0.5f * size_y;
            const F xx = near_x * near_x, yy = near_y * near_y, XX = far_x * far_x, YY = far_y * far_y;
            const auto quarter = [&](F squared) { return metal::clamp((coc - metal::sqrt(squared)) * slope + 0.5f, 0.0f, 1.0f) * 0.25f; };
            F cover = (quarter(xx + yy) + quarter(XX + yy)) + (quarter(xx + YY) + quarter(XX + YY));
            // The rim of a node that isn't square, at the edge of the frame, reaches a little past the disc.
            if (size_x != size_y) {
              const F by_x = metal::max(metal::max(left - px, F(0.0f)), px - right), by_y = metal::max(metal::max(top - py, F(0.0f)), py - bottom);
              cover = metal::select(cover, F(0.0f), by_x * by_x + by_y * by_y >= outer * outer);
            }
            add_fused(to, coc, source_of(sums.weighted_premul, sums.weighted_valid, sums.weighted_valid), cover, edge ? 0 : 5, fills ? 6 : 5);
            if (apart) fill_apart_with(coc, sums.weighted_valid, cover);
          }
          if (edge) { reference = end; continue; }
          if (fills || apart) { fill_from = end; fills = apart = false; }
        } else if ((fills || apart) && 0.25f * (size_x * size_x + size_y * size_y) - (size_x + size_y) < inner * inner) {
          // Large for its disc, and yet inside it for some of the pixels.
          const F far_x = metal::max(metal::abs(left - px), metal::abs(right - px)), far_y = metal::max(metal::abs(top - py), metal::abs(bottom - py));
          if (fills) filling = -1;
          const I whole = filling & (far_x * far_x + far_y * far_y <= inner * inner);
          if (some(whole)) {
            add_fused(to, coc, source_of(metal::float4(0.0f), 0.0f, sums.weighted_valid), keep(whole, F(1.0f)), 5, 6);
            fill_skip = metal::select(fill_skip, U(end), whole); fill_apart = metal::max(fill_apart, end);
            filling &= ~whole; fills = false; apart = some(filling);
          }
        }
      }
    }
    reference++;

    const uint leaves = place.w;
    if ((leaves >> 28u) == 0u) continue;
    const uint half = leaves & 0x0fffffffu;
    for (uint child = 0; child < 4u; child++) {
      if ((leaves & (1u << (28u + child))) == 0u) continue;
      const uint x = (place.x & 0xffffu) + (child & 1u) * half, y = (place.x >> 16u) + (child >> 1u) * half;
      const size_t at = size_t(y) * width + x;
      const metal::float4 meta = metas[at];
      const float valid = metal::clamp(meta.y, 0.0f, 1.0f);
      if (!(valid > 0.0f)) continue;
      const float inverse = 1.0f / valid, coc = metal::abs(meta.x * inverse);
      if (!(coc > GATHER_MIN_COC)) continue;
      const float leaf_x = float(x), leaf_y = float(y);
      const float by_x = metal::max(metal::max(leaf_x - last_x, first_x - leaf_x), 0.0f), by_y = metal::max(metal::max(leaf_y - last_y, first_y - leaf_y), 0.0f);
      if (by_x * by_x + by_y * by_y >= (coc + 0.5f) * (coc + 0.5f)) continue;
      const float weight = valid / (coc * coc);
      const Source source = source_of(colors[at] * (inverse * weight), weight, fills ? weight : 0.0f);
      const float to_x = metal::max(last_x - leaf_x, leaf_x - first_x), to_y = metal::max(last_y - leaf_y, leaf_y - first_y);
      if (to_x * to_x + to_y * to_y <= (coc - 0.5f) * (coc - 0.5f)) {
        add_fused(to, coc, source);
        if (apart) fill_apart_with(coc, weight, F(1.0f));
        continue;
      }
      const F dx = leaf_x - px, dy = leaf_y - py;
      const F cover = metal::clamp((coc - metal::sqrt(dx * dx + dy * dy)) + 0.5f, 0.0f, 1.0f);
      add_fused(to, coc, source, cover, 0, fills ? 6 : 5);
      if (apart) fill_apart_with(coc, weight, cover);
    }
  }
  to.finish();
}

// Gathers the background of the packet, for `circle_tree` and `far_walk` as well.
template <class Nodes, class Topology>
bool fused_gather(constant ConvolveSettings &lens, constant AdaptiveGatherSettings &, const metal::Image *color, const metal::Image *metadata, const Nodes &near_nodes, const Nodes &far_nodes,
                  const Topology &topology, constant _mslBufferSizes &sizes) {
  fused_walk(packet, lens, color, metadata, far_nodes, near_nodes, topology, sizes);
  for (int k = 0; k < packet.count; k++) packet.result[FAR][k] = fused.at[0].whole(k);
  packet.made[FAR] = true;
  return true;
}
} // namespace packets

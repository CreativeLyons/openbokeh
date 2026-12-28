// `far_fill` of adaptive_convolution.wgsl for the pixels of a packet at once. build.rs includes this in the kernels of
// the far occlusion pass, right after `far_fill`, which it renames to `far_fill_one`.
//
// The pixels of a packet walk the far tree together, sixteen at a time. They share the bin of each node and pixel, and
// only the part of it that reaches them is worked out for each. Every pixel adds the same terms as `far_fill_one`, so
// the bins are equal but for rounding. Change the two together.
#include "veil.h"
namespace packets {
// The bins of the pixels of the packet of the same `turn`.
struct Fills {
  uint turn = ~0u;
  float bins[sizeof(packet.at) / sizeof(packet.at[0])][FAR_FILL_BINS];
};
static thread_local Fills fills;

// Fills the bins of the pixels from `start`, up to a vector of them.
template <class Nodes, class Topology>
__attribute__((noinline)) void fill_bins(int start, metal::uint2 extent, metal::texture2d<float> near_color, metal::texture2d<float> far_color, metal::texture2d<float> near_metadata,
               metal::texture2d<float> far_metadata, constant ConvolveSettings &lens, const metal::Image *metadata, const Nodes &nodes, const Topology &topology) {
  const int lanes = metal::min(packet.count - start, LANES);
  // Lanes without a pixel repeat the first one, so that they never make the others visit more.
  F px, py;
  for (int lane = 0; lane < LANES; lane++) {
    const metal::uint2 at = packet.at[start + (lane < lanes ? lane : 0)];
    px[lane] = float(at.x); py[lane] = float(at.y);
  }
  const metal::float2 scale = pixel_aspect_scale(lens);
  const auto length_of = [](F x, F y) { return metal::sqrt(x * x + y * y); };
  F bins[FAR_FILL_BINS] = {};
  for (int lane = 0; lane < lanes; lane++)
    bins[0][lane] = far_focus_fill(metal::float2{px[lane], py[lane]}, extent, near_color, far_color, near_metadata, far_metadata);
  const auto add = [&](float bin, F filled) {
    const uint lower = metal::min(uint(bin), FAR_FILL_BINS - 2u);
    const float above = bin - float(lower);
    bins[lower] += filled * (1.0f - above);
    bins[lower + 1u] += filled * above;
  };
  U skip = 0u;
  const uint count = topology[0].z, width = uint(metadata->mw[0]);
  const metal::float4 *const metas = metadata->px[0];
  uint reference = 0;
  while (reference < count) {
    const metal::uint4 place = topology[reference];
    const NodeSums &sums = nodes[reference];
    const uint end = place.z;
    if (sums.weighted_valid <= 0.0f) { reference = end; continue; }
    const uint left = place.x & 0xffffu, top = place.x >> 16u, right = place.y & 0xffffu, bottom = place.y >> 16u;
    const F low_x = (float(left) - px) * scale.x, low_y = (float(top) - py) * scale.y;
    const F high_x = (float(right - 1u) - px) * scale.x, high_y = (float(bottom - 1u) - py) * scale.y;
    const F closest = length_of(metal::max(metal::max(low_x, F(0.0f)), -high_x), metal::max(metal::max(low_y, F(0.0f)), -high_y));
    const I active = skip <= reference;
    I open = active & ~(closest >= sums.coc_max + 0.5f);
    if (!some(open)) { reference = end; continue; }
    if (sums.coc_max <= sums.coc_min * FAR_FILL_NODE_RATIO) {
      const IntegralNode node{sums.weighted_premul, {left, top, right, bottom}, end, place.w, sums.coc_min, sums.coc_max, sums.weighted_valid, sums.occupied_area};
      const float coc = edge_coc(node);
      const I inside = length_of(metal::max(metal::abs(low_x), metal::abs(high_x)), metal::max(metal::abs(low_y), metal::abs(high_y))) <= sums.coc_min - 0.5f;
      // The sides of a node differ between the pixels by rounding alone, which each one judges for itself.
      const I rim = ~inside & (coc >= FAR_FILL_RIM_SIDES * metal::max(high_x - low_x, high_y - low_y) + FAR_FILL_RIM_SIDES);
      const I whole = open & (inside | rim);
      if (some(whole)) {
        F cover = 1.0f;
        if (some(open & rim)) {
          const F size_x = (high_x - low_x) + scale.x, size_y = (high_y - low_y) + scale.y, slope = 4.0f / (size_x + size_y);
          const F first_x = (low_x - 0.5f * scale.x) + 0.25f * size_x, first_y = (low_y - 0.5f * scale.y) + 0.25f * size_y;
          const F last_x = first_x + 0.5f * size_x, last_y = first_y + 0.5f * size_y;
          const auto quarter = [&](F x, F y) { return metal::clamp((coc - length_of(x, y)) * slope + 0.5f, 0.0f, 1.0f) * 0.25f; };
          const F part = (quarter(first_x, first_y) + quarter(last_x, first_y)) + (quarter(first_x, last_y) + quarter(last_x, last_y));
          cover = metal::select(cover, part, rim);
        }
        add(fill_bin(coc), keep(whole, (((sums.weighted_valid * cover) * scale.x) * scale.y) / PI));
        open &= ~whole;
        if (!some(open)) { reference = end; continue; }
      }
    }
    skip = metal::select(skip, U(end), active & ~open);
    reference++;

    const uint leaves = place.w;
    if ((leaves >> 28u) == 0u) continue;
    const uint half = leaves & 0x0fffffffu;
    for (uint child = 0; child < 4u; child++) {
      if ((leaves & (1u << (28u + child))) == 0u) continue;
      const uint x = left + (child & 1u) * half, y = top + (child >> 1u) * half;
      const metal::float4 meta = metas[size_t(y) * width + x];
      const float valid = metal::clamp(meta.y, 0.0f, 1.0f);
      if (!(valid > 0.0f)) continue;
      const float coc = metal::abs(meta.x / valid);
      if (!(coc > GATHER_MIN_COC)) continue;
      const F distance = length_of((float(x) - px) * scale.x, (float(y) - py) * scale.y);
      const F reach = metal::clamp((coc - distance) + 0.5f, 0.0f, 1.0f);
      if (!some(open & (reach > 0.0f))) continue;
      add(fill_bin(coc), keep(open, valid * (((reach * scale.x) * scale.y) / ((PI * coc) * coc))));
    }
  }
  for (int lane = 0; lane < lanes; lane++) for (uint bin = 0; bin < FAR_FILL_BINS; bin++) fills.bins[start + lane][bin] = bins[bin][lane];
}
} // namespace packets
#ifdef PLAIN_PACKETS
#include "fused_packets.h"
#else
#include "fused_lens_packets.h"
#endif

// `far_fill`, for the whole packet when `destination` is in it.
template <class Nodes, class Topology>
AI auto far_fill(metal::uint2 destination, metal::uint2 origin, metal::uint2 extent, constant AdaptiveGatherSettings &settings,
                 metal::sampler linear_sampler, metal::texture2d<float> near_color, metal::texture2d<float> far_color,
                 metal::texture2d<float> near_metadata, metal::texture2d<float> far_metadata, constant ConvolveSettings &lens, const Nodes &near_nodes,
                 const Nodes &far_nodes, const Topology &topology, constant _mslBufferSizes &sizes) {
  using namespace packets;
  const auto one = [&] { return far_fill_one(destination, origin, extent, settings, linear_sampler, near_color, far_color, near_metadata, far_metadata, lens, near_nodes, far_nodes, topology, sizes); };
  // Placeholders are smaller than the frame. They read as zero, which only the checked reads of the shader do.
  const metal::Image *const metadata = far_metadata.i;
  if (origin.x != 0u || origin.y != 0u || extent.x * extent.y <= 1u || metadata->mw[0] != int(extent.x) || metadata->mh[0] != int(extent.y) ||
      BYTES_far_nodes(sizes) / sizeof(NodeSums) < topology[0].z) return one();
  for (int lane = 0; lane < packet.count; lane++) {
    if (packet.at[lane].x != destination.x || packet.at[lane].y != destination.y) continue;
    // The far gather may have been made along with it.
    bool gathered = false, filled = fills.turn == packet.turn;
    if (!filled && far_color.i->mw[0] == metadata->mw[0] && far_color.i->mh[0] == metadata->mh[0]) {
      filled = gathered = fused_gather(lens, settings, far_color.i, metadata, near_nodes, far_nodes, topology, sizes);
#ifndef PLAIN_PACKETS
      if (!filled) { fused_fill(lens, settings, far_color.i, metadata, near_nodes, far_nodes, topology, sizes); filled = true; }
#endif
      const metal::float2 scale = pixel_aspect_scale(lens);
      for (int k = 0; k < packet.count; k++) {
        const FusedBins &own = fused.at[k / LANES];
        for (uint bin = 0; bin < FAR_FILL_BINS; bin++) fills.bins[k][bin] = ((own.own[bin][5][k % LANES] * scale.x) * scale.y) / PI;
        fills.bins[k][0] += far_focus_fill(metal::float2{float(packet.at[k].x), float(packet.at[k].y)}, extent, near_color, far_color, near_metadata, far_metadata);
      }
      if (gathered) fused.turn = packet.turn;
      fills.turn = packet.turn;
    }
    if (!filled) {
      for (int start = 0; start < packet.count; start += LANES) fill_bins(start, extent, near_color, far_color, near_metadata, far_metadata, lens, metadata, far_nodes, topology);
      fills.turn = packet.turn;
    }
    decltype(one()) fill{};
    for (uint bin = 0; bin < FAR_FILL_BINS; bin++) fill.inner[bin] = fills.bins[lane][bin];
    return fill;
  }
  return one();
}

// What one walk of the far tree adds up for the pixels of a packet, in bins of the CoC: `FarBins` of
// adaptive_convolution.wgsl for sixteen pixels at a time, for fused_packets.h and fused_lens_packets.h.
#pragma once
#include "veil.h"
namespace packets {
// Red, green, blue, alpha and validity of the gather, then the fill, before the scale of the pixels.
constexpr int FUSED_SUMS = 6;
using Source = metal::vec<float, 8>;
struct FusedBins {
  // For each pixel, and what all of them share.
  F own[FAR_FILL_BINS][FUSED_SUMS];
  Source shared[FAR_FILL_BINS];
  void clear() { memset(own, 0, sizeof own); memset(shared, 0, sizeof shared); }
  // Gives each pixel what all of them share.
  void finish() { for (uint bin = 0; bin < FAR_FILL_BINS; bin++) for (int c = 0; c < FUSED_SUMS; c++) own[bin][c] += shared[bin][c]; }
  // The whole gather of the pixel in `lane`.
  LensIntegral whole(int lane) const {
    metal::float4 premul = 0.0f; float valid = 0.0f;
    for (uint bin = 0; bin < FAR_FILL_BINS; bin++) {
      for (int c = 0; c < 4; c++) premul[c] += own[bin][c][lane];
      valid += own[bin][4][lane];
    }
    return {premul, metal::float4(valid), metal::float4(valid)};
  }
  // The part of it that `occlusion` hides. Once the bin that fills the lens is known, the sums of the bins give the
  // hidden sources: `far_background_of_bins`.
  template <class Occluded> LensIntegral hidden(int lane, const Occluded &occlusion) const {
    FarOcclusion by = far_unoccluded(); by.full = occlusion.full; by.visible = occlusion.visible;
    metal::float4 premul = 0.0f; float valid = 0.0f;
    for (uint bin = uint(metal::max(by.full - FAR_DEEPER_SOFT, 0.0f)); bin < FAR_FILL_BINS; bin++) {
      const float part = far_bin_hidden(float(bin), by);
      for (int c = 0; c < 4; c++) premul[c] += own[bin][c][lane] * part;
      valid += own[bin][4][lane] * part;
    }
    return {premul, metal::float4(valid), metal::float4(valid)};
  }
};
// The bins of the packet of the same `turn`, one set for each vector of its pixels.
struct Fused { uint turn = ~0u; FusedBins at[sizeof(packet.at) / sizeof(packet.at[0]) / LANES]; };
static thread_local Fused fused;

AI Source source_of(const metal::float4 &premul, float valid, float filled) { return Source{premul.x, premul.y, premul.z, premul.w, valid, filled, 0.0f, 0.0f}; }
struct Place { uint lower; float above; };
AI Place place_of(float coc) {
  const float bin = fill_bin(coc);
  const uint lower = metal::min(uint(bin), FAR_FILL_BINS - 2u);
  return {lower, bin - float(lower)};
}
AI void add_fused(FusedBins &to, float coc, const Source &source) {
  const Place at = place_of(coc);
  const Source above = source * at.above;
  to.shared[at.lower] += source - above; to.shared[at.lower + 1u] += above;
}
AI void add_fused(FusedBins &to, float coc, const Source &source, const F &weight, int first, int last) {
  const Place at = place_of(coc);
  const F above = weight * at.above, lower = weight - above;
  for (int c = first; c < last; c++) { to.own[at.lower][c] += source[c] * lower; to.own[at.lower + 1u][c] += source[c] * above; }
}
// Adds a node whose sources lie between the bin `lower` and the next, of which `rise` holds the parts for the next:
// `build_rise_level` of adaptive_integral_tree.wgsl. Nothing is rounded to a common CoC.
AI void add_fused(FusedBins &to, uint lower, const Source &source, const Source &rise) { to.shared[lower] += source - rise; to.shared[lower + 1u] += rise; }
AI void add_fused(FusedBins &to, uint lower, const Source &source, const Source &rise, const F &weight) {
  for (int c = 0; c < 5; c++) { to.own[lower][c] += (source[c] - rise[c]) * weight; to.own[lower + 1u][c] += rise[c] * weight; }
}
} // namespace packets

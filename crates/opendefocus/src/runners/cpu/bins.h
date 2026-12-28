// The bins of `near_disc_bins` of adaptive_convolution.wgsl for sixteen pixels at a time, for packets.h, lens_packets.h and
// channel_packets.h.
#pragma once
#include "veil.h"
namespace packets {
// The front sources in bins of the CoC, for sixteen pixels: red, green, blue, alpha and the validity of each bin.
struct Bins {
  F sums[FAR_FILL_BINS][5];
  // `near_bins_add` for the lanes in `mask`.
  AI void add(I mask, float coc, const metal::float4 &color, float valid, F weight) {
    const float bin = fill_bin(coc);
    const uint lower = metal::min(uint(bin), FAR_FILL_BINS - 2u);
    const float above = bin - float(lower);
    const F kept = keep(mask, weight);
    for (uint side = 0; side < 2u; side++) {
      const F part = kept * (side == 0u ? 1.0f - above : above);
      F *const to = sums[lower + side];
      to[0] += color.x * part; to[1] += color.y * part; to[2] += color.z * part; to[3] += color.w * part; to[4] += valid * part;
    }
  }
};

// The two bins beside a CoC and the part for the second, as in `near_bins_add`.
struct BinPlace {
  uint lower = 0; float above = 0.0f;
  BinPlace() = default;
  AI explicit BinPlace(float coc) { const float bin = fill_bin(coc); lower = metal::min(uint(bin), FAR_FILL_BINS - 2u); above = bin - float(lower); }
};

// `Bins` with a validity per channel: red, green, blue and alpha, and then their validities.
struct ChannelBins {
  F sums[FAR_FILL_BINS][8];
  // `near_bins_add` of the `count` channels `members` for the lanes in `mask`.
  AI void add(const int *members, int count, I mask, const BinPlace &place, const metal::float4 &color, float valid, F weight) {
    const F kept = keep(mask, weight);
    for (uint side = 0; side < 2u; side++) {
      const F part = kept * (side == 0u ? 1.0f - place.above : place.above);
      F *const to = sums[place.lower + side];
      for (int k = 0; k < count; k++) { to[members[k]] += color[members[k]] * part; to[4 + members[k]] += valid * part; }
    }
  }
};
} // namespace packets

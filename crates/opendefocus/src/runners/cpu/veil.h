// What the far surfaces in front of a source hide of it, for sixteen pixels at a time: `far_pixel_hidden` and
// `far_node_hidden` of adaptive_convolution.wgsl. The packed walks that sum the hidden far sources share this.
#pragma once
namespace packets {
// log2 of a positive `value`, to about the last bit. A call into the maths library for each source took a tenth of the blur.
AI float quick_log2(float value) {
  const uint bits = metal::as<uint>(value) - 0x3f3504f3u;
  const float whole = float(int(bits) >> 23), part = metal::as<float>((bits & 0x007fffffu) + 0x3f3504f3u);
  const float s = (part - 1.0f) / (part + 1.0f), t = s * s;
  return whole + s * (2.88539008f + t * (0.961796694f + t * (0.577078016f + t * (0.412198583f + t * 0.320598898f))));
}
// `far_fill_bin`.
AI float fill_bin(float coc) {
  return metal::clamp(quick_log2(metal::max(coc, GATHER_MIN_COC) / GATHER_MIN_COC) * FAR_FILL_BINS_PER_OCTAVE, 0.0f, float(FAR_FILL_BINS - 1u));
}

// `full` and `visible` of a `FarOcclusion`, which not every kernel has.
struct Occlusion { float full, visible; };

// The rising sums of the far nodes, or null without them: `build_rise_level` of adaptive_integral_tree.wgsl. They follow
// what the far tree has in common with the near one. In each, `coc_min` and `coc_max` are the bins around its sources.
template <class Nodes> AI const NodeSums *rising_sums(const Nodes &far_nodes, uint near_bytes, uint far_bytes, uint count) {
  return far_bytes == near_bytes + count * uint(sizeof(NodeSums)) ? &far_nodes[near_bytes / uint(sizeof(NodeSums))] : nullptr;
}

struct Veil {
  Veil() {}
  // The occlusion of each pixel, and the CoC up to which nothing is hidden. Pixels without one hide nothing.
  F full = 1.0e9f, most = 0.0f, clear = 1.0e9f;
  // The CoC from which all is hidden, a little more for the rounding, and the fraction there. They spare most sources
  // their logarithm.
  F dark = 0.0f, whole = 1.0f;
  // The hidden fraction at each whole bin, and how much it grows to the next: between two of them it is a straight line.
  // Then the last bin that this line reaches. `finish` sets them.
  F at[FAR_FILL_BINS], growth[FAR_FILL_BINS]; I straight[FAR_FILL_BINS];
  // Call it once every pixel is set.
  void finish() {
    constexpr int LAST = int(FAR_FILL_BINS) - 1;
    for (int bin = 0; bin <= LAST; bin++) at[bin] = of_bin(float(bin));
    for (int bin = 0; bin < LAST; bin++) growth[bin] = at[bin + 1] - at[bin];
    growth[LAST] = 0.0f; straight[LAST] = straight[LAST - 1] = LAST;
    // What stays visible behind a full lens can be so little that a rounding error shows, so there the line is exact.
    const F close = metal::select(F(0.0f), F(2.0e-6f), most < 0.0f);
    for (int bin = LAST - 2; bin >= 0; bin--)
      straight[bin] = metal::select(I(bin + 1), straight[bin + 1], metal::abs(growth[bin + 1] - growth[bin]) <= close);
  }
  // Closes the pixels of `open` that hide nothing of a node with the rising sums `rise`, and returns those for which the
  // hidden fraction is one straight line over all its sources. The hidden sums are then those of the node times `low` and
  // the rising ones times `slope`.
  AI I line(const NodeSums *rise, I &open, F &low, F &slope) const {
    if (!rise) return 0;
    const uint lower = uint(rise->coc_min);
    low = at[lower]; slope = growth[lower];
    const I shared = open & (straight[lower] >= int(rise->coc_max)), some_hidden = (low != 0.0f) | (slope != 0.0f);
    open &= ~(shared & ~some_hidden);
    return shared & some_hidden;
  }
  // Adds the occlusion of the pixel in `lane`, and returns whether it hides anything.
  bool set(int lane, const Occlusion &own) {
    if (own.full >= float(FAR_FILL_BINS)) return false;
    full[lane] = own.full; most[lane] = 1.0f - own.visible;
    // A little less, for the rounding.
    clear[lane] = GATHER_MIN_COC * metal::exp2((own.visible > 1.0f ? metal::floor(own.full - FAR_DEEPER_SOFT) : own.full - 1.0f) / FAR_FILL_BINS_PER_OCTAVE) * 0.99999f;
    // Where the deeper sources count more, none is hidden: `far_deeper`.
    if (own.visible > 1.0f) { dark[lane] = 1.0e9f; return true; }
    const float last = float(FAR_FILL_BINS - 1u), end = GATHER_MIN_COC * metal::exp2(metal::min(own.full + 1.0f, last) / FAR_FILL_BINS_PER_OCTAVE);
    // The bins end at the last one, so a surface in it never hides all.
    dark[lane] = own.full + 1.0f <= last ? end * 1.0001f : 1.0e9f;
    whole[lane] = most[lane] + (1.0f - most[lane]) * 1.0f;
    return true;
  }
  // `far_bin_hidden`. `most` is negative where the deeper sources count more, see `far_deeper`.
  AI F of_bin(float bin) const {
    const F beyond = bin - full;
    const F hidden = metal::select(most + (1.0f - most) * metal::min(beyond, F(1.0f)), most * metal::max(1.0f + beyond, F(0.0f)), beyond <= 0.0f);
    const I deeper = most < 0.0f;
    if (!some(deeper)) return hidden;
    const float lower = metal::floor(bin), part = bin - lower;
    const auto weight = [&](float at) {     // `far_behind`
      const F behind = at - full, rise = metal::clamp(behind + FAR_DEEPER_SOFT, F(0.0f), F(2.0f * FAR_DEEPER_SOFT));
      return metal::max(metal::max(behind, rise * rise * (0.25f / FAR_DEEPER_SOFT)) * most, F(-FAR_DEEPER_MOST));
    };
    return metal::select(hidden, weight(lower) * (1.0f - part) + weight(lower + 1.0f) * part, deeper);
  }
  AI F of(float coc) const {
    if (!some(~(coc >= dark))) return whole;
    const float bin = fill_bin(coc); const uint lower = metal::min(uint(bin), FAR_FILL_BINS - 2u);
    return at[lower] + growth[lower] * (bin - float(lower));
  }
};
} // namespace packets

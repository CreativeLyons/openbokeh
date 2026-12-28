// Gathers every second pixel in x and y first, and then only those between them that a straight line would miss.
//
// Most of a blurred picture is smooth, so the pixels between two others are hardly ever a surprise. The first step
// gathers the even pixels of each workgroup, one packet of sixteen. The second step looks how much the picture bends
// around them: where it bends less than `STEPS` brightness steps the others are blended, elsewhere they are gathered.
// Nothing tips from one frame to the next: up to twice that limit a gathered pixel is mixed with the blend, by how far
// it is over the limit.
//
// build.rs includes this in front of the entry points of the two gather passes, after the packets.
namespace sparse {
using Color = metal::float4;
// Pixels on a side of a workgroup, and even pixels on a side of it with two more around them on each side.
constexpr int SIDE = 8, NODES = SIDE / 2 + 4;
// Bend that is still blended, in steps of an 8 bit sRGB picture.
constexpr float STEPS = 1.2f;
// A layer with a smaller circle of confusion can hold detail that the pixels beside it do not show, and is gathered. So is
// a pixel that would be blended from pixels with such a layer.
constexpr float SHARP_COC = 3.0f, SOFT_COC = 4.0f;
// Below this circle of confusion a walk is so short that two steps take longer than they save.
constexpr float WIDE_COC = 10.0f;
// A step of a dark channel is smaller than one of a bright channel, but hard to see beside it. Channels below this part of
// the brightest one count as if they were there.
constexpr float DARK_CHANNEL = 0.25f;
// Circle of confusion of a pixel without a layer.
constexpr float NO_LAYER = 1.0e30f;

// How narrow astigmatism makes a disc (`astigmatic_offset` in the shader): it moves a source by at most `warp` times the
// length of its screen position, so a disc keeps at least one over one plus that of its width.
struct Squeeze {
  float warp = 0.0f, exponent = 1.0f, aspect = 1.0f;
  // Middle of the lens in pixels of the picture, and one over the pixels from there to the edge of the frame.
  metal::float2 center, share;
  // How many times narrower the discs of circle of confusion `coc` around `at` get: the one that lies farthest out.
  AI float times(metal::uint2 at, float coc) const {
    if (warp == 0.0f || coc >= NO_LAYER) return 1.0f;
    metal::float2 screen = (metal::abs(metal::float2{float(at.x), float(at.y)} - center) + coc) * share;
    if (exponent != 1.0f) screen = metal::pow(screen, metal::float2{exponent, exponent});
    return 1.0f + warp * metal::length(screen);
  }
  // The narrowest radius of these discs.
  AI float narrowest(metal::uint2 at, float coc) const {
    return warp == 0.0f || coc >= NO_LAYER ? coc : coc / (aspect * times(at, coc));
  }
};

// The picture that a pass writes, five floats a pixel, and the layers it gathers.
struct Frame {
  float *output;
  metal::uint2 size;
  const metal::Image *layers[2];
  Squeeze squeeze;
  float *pixel(metal::uint2 at) const { return output + (size_t(at.y) * size.x + at.x) * 5; }
};

// The smallest circle of confusion of the layers that a pixel holds.
AI float least_coc(const Frame &frame, metal::uint2 at) {
  float least = NO_LAYER;
  for (const metal::Image *layer : frame.layers) {
    if (layer->mw[0] <= int(at.x) || layer->mh[0] <= int(at.y)) continue;
    const Color own = layer->px[0][size_t(at.y) * layer->mw[0] + at.x];
    if (own.y > 0.0f) least = metal::min(least, fabsf(own.x) / own.y);
  }
  return least;
}

// Whether the workgroup at `base` is gathered in one go, because the blur of most of it is too small to win anything, or
// squeezed so much that it is gathered anyway.
inline bool in_one_go(const Frame &frame, metal::uint2 base) {
  int small = 0;
  for (uint y = 0; y < SIDE; y++) for (uint x = 0; x < SIDE; x++) {
    const metal::uint2 at = base + metal::uint2{x, y}; const float coc = least_coc(frame, at);
    small += coc < WIDE_COC || frame.squeeze.narrowest(at, coc) <= SHARP_COC;
  }
  return small > SIDE * SIDE / 2;
}

// What the even pixels in and around a workgroup say about the others.
struct Blend {
  Color at[NODES][NODES];
  // How much the picture bends between four even pixels, in limits, and at least 2 where one of them is missing.
  float bend[NODES][NODES];

  template <class Requested> Blend(const Frame &frame, metal::uint2 base, const Requested &requested) {
    Color share[NODES][NODES];
    float own[NODES][NODES];
    bool known[NODES][NODES];
    for (int r = 0; r < NODES; r++) for (int c = 0; c < NODES; c++) {
      const metal::uint2 place{base.x + 2 * c - 4, base.y + 2 * r - 4};
      known[r][c] = place.x < frame.size.x && place.y < frame.size.y && requested(place);
      if (!known[r][c]) continue;
      memcpy(&at[r][c], frame.pixel(place), sizeof(Color));
      // The far pass leaves a negative alpha where it knows nothing.
      known[r][c] = at[r][c].w >= 0.0f;
      share[r][c] = limits(at[r][c]);
    }
    for (int r = 1; r < NODES - 1; r++) for (int c = 1; c < NODES - 1; c++)
      own[r][c] = known[r][c] && known[r - 1][c] && known[r + 1][c] && known[r][c - 1] && known[r][c + 1]
                      ? metal::max(over(at[r][c - 1] - 2.0f * at[r][c] + at[r][c + 1], share[r][c]), over(at[r - 1][c] - 2.0f * at[r][c] + at[r + 1][c], share[r][c]))
                      : 2.0f;
    for (int r = 1; r < NODES - 2; r++) for (int c = 1; c < NODES - 2; c++) {
      bend[r][c] = metal::max(metal::max(own[r][c], own[r][c + 1]), metal::max(own[r + 1][c], own[r + 1][c + 1]));
      if (bend[r][c] < 2.0f) bend[r][c] = metal::max(bend[r][c], over(at[r][c] - at[r][c + 1] - at[r + 1][c] + at[r + 1][c + 1], share[r][c]));
    }
  }

  // One over the change that is `STEPS` steps, for each channel. Near the slope of the sRGB curve, from square roots.
  static AI Color limits(Color color) {
    const Color light = metal::max(color, Color(metal::max(metal::max(color.x, metal::max(color.y, color.z)) * DARK_CHANNEL, 0.0031308f))), root = metal::sqrt(light);
    Color result = 1.0f / (STEPS / 255.0f * 2.2748f * root * metal::sqrt(metal::sqrt(root)));
    result.w = 255.0f / STEPS;
    return result;
  }
  // The strongest channel of `change` in limits, and 2 for anything from there on or not a number.
  static AI float over(Color change, Color share) {
    const Color part = metal::abs(change) * share;
    if (!(part.x < 2.0f && part.y < 2.0f && part.z < 2.0f && part.w < 2.0f)) return 2.0f;
    return metal::max(metal::max(part.x, part.y), metal::max(part.z, part.w));
  }
  // The blend for the pixel at `x`, `y` of the workgroup, and how much the picture bends there.
  float operator()(int x, int y, Color &value) const {
    const int r = y / 2 + 2, c = x / 2 + 2, right = x & 1, down = y & 1;
    value = 0.25f * ((at[r][c] + at[r][c + right]) + (at[r + down][c] + at[r + down][c + right]));
    return metal::max(bend[r][c], right && !down ? bend[r - 1][c] : down && !right ? bend[r][c - 1] : 0.0f);
  }
};

// Runs `gather` for the pixels of `at`, together.
template <class Gather> void together(const metal::uint2 *at, int count, const Gather &gather) {
  packets::packet.clear();
  for (int k = 0; k < count; k++) packets::packet.add(at[k]);
  for (int k = 0; k < count; k++) gather(at[k]);
}

// The first step for the workgroup at `base`.
template <class Requested, class Gather> void first(const Frame &frame, metal::uint2 base, const Requested &requested, const Gather &gather) {
  metal::uint2 list[SIDE * SIDE / 4]; int count = 0;
  for (uint y = 0; y < SIDE; y += 2) for (uint x = 0; x < SIDE; x += 2) {
    const metal::uint2 at = base + metal::uint2{x, y};
    if (at.x < frame.size.x && at.y < frame.size.y && requested(at)) list[count++] = at;
  }
  together(list, count, gather);
}

// The second step for the workgroups of one job. Pixels wait here until a packet is full.
struct Rest {
  static constexpr int MOST = sizeof(packets::packet.at) / sizeof(packets::packet.at[0]);
  metal::uint2 at[MOST + SIDE * SIDE];
  Color blend[MOST + SIDE * SIDE];
  float share[MOST + SIDE * SIDE];
  int count = 0;

  template <class Requested, class Gather> void add(const Frame &frame, metal::uint2 base, const Requested &requested, const Gather &gather) {
    const Blend blended(frame, base, requested);
    // The smallest circle of confusion of the even pixels that the others are blended from.
    constexpr int CORNERS = SIDE / 2 + 1;
    float corner[CORNERS][CORNERS];
    for (int r = 0; r < CORNERS; r++) for (int c = 0; c < CORNERS; c++) corner[r][c] = least_coc(frame, base + metal::uint2{uint(2 * c), uint(2 * r)});
    for (uint y = 0; y < SIDE; y++) for (uint x = 0; x < SIDE; x++) {
      const metal::uint2 place = base + metal::uint2{x, y};
      if (!((x | y) & 1) || place.x >= frame.size.x || place.y >= frame.size.y || !requested(place)) continue;
      Color value;
      const int r = y / 2, c = x / 2, right = x & 1, down = y & 1;
      const float beside = metal::min(metal::min(corner[r][c], corner[r][c + right]), metal::min(corner[r + down][c], corner[r + down][c + right]));
      const float coc = least_coc(frame, place);
      // The even pixels show less of the bend of a squeezed shape: a corner of one can lie between them.
      const float bend = blended(x, y, value) * frame.squeeze.times(place, coc);
      const float gathered = metal::max(metal::smoothstep(1.0f, 2.0f, bend), 1.0f - metal::smoothstep(SHARP_COC, SOFT_COC, frame.squeeze.narrowest(place, metal::min(coc, beside))));
      if (gathered > 0.0f) { at[count] = place; blend[count] = value; share[count++] = gathered; }
      else write(frame, place, value);
    }
    // A packet of more than sixteen pixels walks the tree once for each workgroup in it.
    flush(frame, gather, MOST > 16);
  }
  template <class Gather> void flush(const Frame &frame, const Gather &gather, bool all) {
    int from = 0;
    for (; from < count && (all || count - from >= MOST); from += MOST) {
      const int pixels = metal::min(count - from, MOST);
      together(at + from, pixels, gather);
      for (int k = from; k < from + pixels; k++) if (share[k] < 1.0f) {
        Color own; memcpy(&own, frame.pixel(at[k]), sizeof own);
        if (own.w >= 0.0f) write(frame, at[k], blend[k] + (own - blend[k]) * share[k]);
      }
    }
    const int left = metal::max(count - from, 0);
    for (int k = 0; k < left && from; k++) { at[k] = at[from + k]; blend[k] = blend[from + k]; share[k] = share[from + k]; }
    count = left;
  }
  static AI void write(const Frame &frame, metal::uint2 place, Color value) {
    float *const own = frame.pixel(place);
    memcpy(own, &value, sizeof value); own[4] = value.w;
  }
};
} // namespace sparse

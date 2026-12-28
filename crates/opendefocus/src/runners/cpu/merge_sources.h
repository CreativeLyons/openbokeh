// Sources that blur alike, taken together for spans.h. A block of 2, 4, 8 or 16 pixels a side becomes one source where all of
// it lies on the same side of the focus, blurs by much more than its own size, and by nearly the same everywhere. The source
// sits at the centre of brightness of the block and blurs by the mean of its light, so the disc of a single bright pixel stays
// exactly as it is. How far the light of the block spreads around that place, along each direction, makes the rim of its disc
// softer, as the discs of its pixels would together: a bright line leaves the rims beside it sharp. So nothing shows where a
// blur grows past the size from which blocks are taken together. build.rs includes this before spans.h.
namespace spans {
typedef float F4 __attribute__((ext_vector_type(4)));
// `base` is the square of the pixels over which the rim fades by itself, and xx, xy and yy add how the light spreads. `soft` is
// the width in the mean of all directions, `wide` the most in any.
struct Source { float x, y, coc, most, soft, occupied; F4 light; float wide = 1.0f, base = 1.0f, xx = 0.0f, xy = 0.0f, yy = 0.0f; };
// The largest block, the blur per pixel of its side from which a block may be one source, and how much the blur may vary.
constexpr int BLOCK = 16, LEVELS_OF_BLOCKS = 4;
constexpr float RATIO = 10.0f, ALIKE = 0.05f;
// The rim of a merged disc is nearly that of its pixels, and shows where the disc stands alone, as around a small light. Where
// the picture is even all around a block, the discs beside it fill in each other's rims, and blocks may be larger. Even is
// light that differs by less than EVEN of its least, coverage that hardly differs, and a blur that differs by less than NEARLY.
constexpr float RATIO_EVEN = 4.0f, EVEN = 2.0f, NEARLY = 1.0f;
// A light of more than BRIGHT times what is around shows the rim of its own disc, and its blocks are smaller.
constexpr float RATIO_BRIGHT = 40.0f, BRIGHT = 32.0f;
// How far the middle of what a block occupies may lie from its centre of brightness, and its mean blur from that of its light,
// per pixel of blur. The disc of the block follows the light, and moves its alpha along.
// More shows as bright spots at the edges of the front, where the gather opens and closes it by its alpha.
constexpr float APART = 0.003f;

// The least and the most in a part of the picture: the light of its cells of 4 pixels a side, the coverage and the blur.
constexpr int CELL = 4;
struct Extent {
  F4 low, high; float open_low, open_high, blur_low, blur_high;
  void add(const Extent &o) {
    low = __builtin_elementwise_min(low, o.low); high = __builtin_elementwise_max(high, o.high);
    open_low = metal::min(open_low, o.open_low); open_high = metal::max(open_high, o.open_high); blur_low = metal::min(blur_low, o.blur_low); blur_high = metal::max(blur_high, o.blur_high);
  }
  // Whether the block holds such a light, with `around` what is in and beside it.
  bool bright(const Extent &around) const {
    const float least = metal::max((around.low[0] + around.low[1] + around.low[2]) / 3.0f, 0.0f);
    return metal::max(metal::max(high[0], high[1]), high[2]) > BRIGHT * least;
  }
  bool even() const {
    const F4 range = high - low; const float least = (low[0] + low[1] + low[2]) / 3.0f;
    return open_low > 0.0f && open_high - open_low <= 0.05f * open_low && blur_high - blur_low <= NEARLY * blur_low && metal::max(metal::max(range[0], range[1]), range[2]) <= EVEN * least;
  }
};
constexpr Extent NO_EXTENT = {{3.0e38f, 3.0e38f, 3.0e38f, 3.0e38f}, {0.0f, 0.0f, 0.0f, 0.0f}, 3.0e38f, 0.0f, 3.0e38f, 0.0f};

// The rows of a frame from a multiple of BLOCK on.
struct Strip {
  // What lies in each block of the largest size, which the strips above and below ask for too.
  std::once_flag seen; std::vector<Extent> extents;
  std::once_flag once; std::vector<Source> sources;
  // Pixels that are in one of the sources or have nothing to give, and the largest blur of the others and of the sources.
  std::vector<uint8_t> done; float largest = 0.0f;
};

struct Block {
  float low, high, lit, x, y, xx, xy, yy, coc, spread, occupied, own_x, own_y, own_coc; F4 light; bool alike;
  void add(const Block &o) {
    if (o.occupied <= 0.0f && o.alike) return;
    low = metal::min(low, o.low); high = metal::max(high, o.high); lit += o.lit; x += o.x; y += o.y; xx += o.xx; xy += o.xy; yy += o.yy; coc += o.coc; spread += o.spread; occupied += o.occupied; own_x += o.own_x; own_y += o.own_y; own_coc += o.own_coc; light += o.light; alike &= o.alike;
  }
};
constexpr Block NO_BLOCK = {3.0e38f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, {0.0f, 0.0f, 0.0f, 0.0f}, true};

// What a front or far pixel gives: its blur, and how much of it is occupied.
template <bool front> AI bool source_at(metal::float4 meta, float &valid, float &coc, float &occupied) {
  valid = metal::min(metal::max(meta.y, 0.0f), 1.0f);
  if (valid <= 0.0f) return false;
  const float raw = meta.x / valid; coc = front ? raw : metal::abs(raw);
  if (!(coc > 0.5f)) return false;
  occupied = front ? valid * metal::smoothstep(1.0f, 2.0f, coc) : valid;
  return occupied > 0.0f;
}

template <bool front> void see_strip(Strip &strip, int top, int width, int height, const metal::Image *color, const metal::Image *metadata) {
  const int rows = metal::min(BLOCK, height - top);
  strip.extents.assign(size_t(width + BLOCK - 1) / BLOCK, NO_EXTENT);
  for (int first = 0; first < rows; first += CELL) for (int left = 0; left < width; left += CELL) {
    Extent own = NO_EXTENT; F4 light(0.0f); int count = 0;
    for (int y = top + first; y < top + metal::min(first + CELL, rows); y++) {
      const metal::float4 *const colors = color->px[0] + size_t(y) * width, *const metas = metadata->px[0] + size_t(y) * width;
      for (int x = left; x < metal::min(left + CELL, width); x++) {
        float valid, coc, occupied; count++;
        if (!source_at<front>(metas[x], valid, coc, occupied)) { own.open_low = 0.0f; continue; }
        const float part = occupied / valid; light += F4{colors[x].x, colors[x].y, colors[x].z, colors[x].w} * part;
        own.open_low = metal::min(own.open_low, occupied); own.open_high = metal::max(own.open_high, occupied); own.blur_low = metal::min(own.blur_low, coc); own.blur_high = metal::max(own.blur_high, coc);
      }
    }
    own.low = own.high = light / float(count);
    strip.extents[left / BLOCK].add(own);
  }
}

// The sources of the strip `at` of `strips`. Blocks are taken together from `later` times the usual blur on.
template <bool front> void gather_strip(Strip *strips, int at, float later, int width, int height, const metal::Image *color, const metal::Image *metadata) {
  Strip &strip = strips[at]; const int top = at * BLOCK, across = (width + BLOCK - 1) / BLOCK;
  std::vector<Extent> around(across, NO_EXTENT); std::vector<float> ratio(across);
  for (int near = metal::max(at - 1, 0); near <= at + 1 && near * BLOCK < height; near++) {
    std::call_once(strips[near].seen, [&] { see_strip<front>(strips[near], near * BLOCK, width, height, color, metadata); });
    for (int x = 0; x < across; x++) around[x].add(strips[near].extents[x]);
  }
  for (int x = 0; x < across; x++) {
    Extent own = around[x]; if (x > 0) own.add(around[x - 1]); if (x + 1 < across) own.add(around[x + 1]);
    ratio[x] = later * (own.even() ? RATIO_EVEN : strip.extents[x].bright(own) ? RATIO_BRIGHT : RATIO);
  }
  const int rows = metal::min(BLOCK, height - top);
  strip.done.assign(size_t(BLOCK) * width, 1); strip.sources.clear(); strip.largest = 0.0f;
  std::vector<Block> level[LEVELS_OF_BLOCKS + 1]; int wide[LEVELS_OF_BLOCKS + 1];
  for (int n = 0; n <= LEVELS_OF_BLOCKS; n++) { wide[n] = (width + (1 << n) - 1) >> n; level[n].assign(size_t(wide[n]) * (BLOCK >> n), NO_BLOCK); }
  for (int r = 0; r < rows; r++) {
    const metal::float4 *const colors = color->px[0] + size_t(top + r) * width, *const metas = metadata->px[0] + size_t(top + r) * width;
    for (int x = 0; x < width; x++) {
      float valid, coc, occupied;
      if (!source_at<front>(metas[x], valid, coc, occupied)) continue;
      strip.done[size_t(r) * width + x] = 0; strip.largest = metal::max(strip.largest, coc);
      Block &b = level[0][size_t(r) * width + x];
      const metal::float4 light = colors[x] / valid * occupied;
      const float lit = metal::max(light.x + light.y + light.z, 0.0f) + 1.0e-3f * occupied, fx = float(x % BLOCK), fy = float(r);
      b = {coc, coc, lit, lit * fx, lit * fy, lit * fx * fx, lit * fx * fy, lit * fy * fy, lit * coc, lit * coc * coc, occupied, occupied * fx, occupied * fy, occupied * coc, {light.x, light.y, light.z, light.w}, coc >= ratio[x / BLOCK] * 2.0f};
    }
  }
  for (int n = 1; n <= LEVELS_OF_BLOCKS; n++) for (int y = 0; y < BLOCK >> n; y++) for (int x = 0; x < wide[n]; x++) {
    Block b = NO_BLOCK;
    for (int k = 0; k < 4; k++) { const int fx = 2 * x + (k & 1); if (fx < wide[n - 1]) b.add(level[n - 1][size_t(2 * y + (k >> 1)) * wide[n - 1] + fx]); }
    b.alike = b.alike && b.low >= ratio[x >> (LEVELS_OF_BLOCKS - n)] * float(1 << n) && b.high - b.low <= ALIKE * b.low;
    // The coordinates are those in the largest block, so both middles compare in place.
    if (b.alike && b.occupied > 0.0f) { const float dx = b.x / b.lit - b.own_x / b.occupied, dy = b.y / b.lit - b.own_y / b.occupied, dz = b.coc / b.lit - b.own_coc / b.occupied; b.alike = dx * dx + dy * dy + dz * dz <= APART * APART * b.low * b.low; }
    level[n][size_t(y) * wide[n] + x] = b;
  }
  // The largest blocks first.
  for (int n = LEVELS_OF_BLOCKS; n >= 1; n--) for (int y = 0; y < BLOCK >> n; y++) for (int x = 0; x < wide[n]; x++) {
    const Block &b = level[n][size_t(y) * wide[n] + x]; const int side = 1 << n, left = x * side, first = y * side;
    if (!b.alike || b.occupied <= 0.0f) continue;
    if (n < LEVELS_OF_BLOCKS) { const Block &above = level[n + 1][size_t(y / 2) * wide[n + 1] + x / 2]; if (above.alike) { level[n][size_t(y) * wide[n] + x].alike = true; continue; } }
    const float part = 1.0f / b.lit, mx = b.x * part, my = b.y * part, coc = b.coc * part;
    // Light that is even over a length fades over that length, and has a twelfth of its square as variance.
    const float xx = 12.0f * metal::max(b.xx * part - mx * mx, 0.0f), xy = 12.0f * (b.xy * part - mx * my), yy = 12.0f * metal::max(b.yy * part - my * my, 0.0f), base = 1.0f + 12.0f * metal::max(b.spread * part - coc * coc, 0.0f);
    strip.sources.push_back({float(left / BLOCK * BLOCK) + mx, float(top) + my, coc, b.high, sqrtf(base + 0.5f * (xx + yy)), b.occupied, b.light, sqrtf(base + xx + yy), base, xx, xy, yy});
    for (int r = first; r < first + side && r < rows; r++) for (int c = left; c < left + side && c < width; c++) strip.done[size_t(r) * width + c] = 1;
  }
}
} // namespace spans

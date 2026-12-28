// `image_tree` of adaptive_convolution.wgsl for all pixels of a tile at once. build.rs includes this in the kernels of
// shaped apertures, right after `image_tree`, which it renames to `image_tree_one`.
//
// The shader already decides the path through the tree for a whole tile, so the tile walks it once and only the weights
// are worked out per pixel, sixteen at a time. The pixels share the radius of each node, and with it the mip of the
// aperture to read. In the potential disc of the front, every pixel has a radius of its own, so there each of the sixteen
// also skips the nodes that it has settled; coma has a walk of its own for that, coma_packets.h. The same goes for cat's eye, whose share is worked out per pixel for the
// nodes across its edge, and for spherical aberration and astigmatism.
// Every pixel adds the same terms in the same order as `image_tree_one`, so the sums are equal to the last bit. Change the two together.
#include "veil.h"
namespace packets {
// One walk of one tile, for the pixels in `lanes`.
struct TileWalk {
  metal::uint2 tile;
  // Whether it sums only what the far surfaces hide.
  bool near_tree, hidden;
  float scale;
  int channels;
  F premul[4][VECTORS], valid[4][VECTORS], presence[4][VECTORS];
  // Pixels in the walk, and the potential disc of each one's front blur once it is made.
  int count; F px[VECTORS], py[VECTORS];
  // For the blur that each channel found: those of a coloured aperture may differ.
  bool has_potential[4];
  // With coma, the pixels whose potential disc is made.
  uint64_t coma_made[4];
  F potential_premul[4][4][VECTORS], potential_valid[4][4][VECTORS];
};

// The pixels that are rendered together, and the walks that were made for them so far.
struct Packet {
  metal::uint2 at[MOST];
  // Place of each pixel among those of its tile.
  int place[MOST];
  int count, made;
  // Goes up with each new set of pixels.
  uint turn = 0;
  TileWalk walks[8];
  void clear() { count = made = 0; turn++; }
  void add(metal::uint2 position) { at[count++] = position; }
};
static thread_local Packet packet;
// The packet of which some pixel sees far surfaces that hide others: hidden_packets.h sets it, before the far gather.
static thread_local uint veiled_turn = ~0u;

// One layer and level of the aperture, blended from two mips when `blend` isn't zero: `sample_level` of shim.h, with
// everything that the pixels share worked out once.
struct Mip { const metal::float4 *base; int width, height; const float *alpha; };
struct Aperture {
  Mip mips[2]; float blend;
  Aperture() = default;
  Aperture(const metal::Image *image, metal::sampler sampler, uint layer, float lod) {
    const int l = metal::min(int(layer), image->layers - 1);
    const auto mip = [&](int m) { 
      const size_t w = image->mw[m], h = image->mh[m];
      return Mip{image->px[m] + l * w * h, int(w), int(h), image->alpha[m] + l * (w + 2) * (h + 2)};
    };
    lod = metal::clamp(lod, 0.0f, float(image->mips - 1));
    const int m = sampler.blend_mips ? int(lod) : int(lod + 0.5f);
    mips[0] = mip(m);
    blend = sampler.blend_mips ? lod - float(m) : 0.0f;
    if (blend != 0.0f) mips[1] = mip(m + 1);
  }
};

// Weights of one vector of pixels: one channel for a monochrome aperture, else four.
template <int C> struct Weights { F c[C]; };

// `t + (w - t) * fy` of the blends `t` and `w` along two rows, read as pairs of neighbours of one channel from
// `row(lane)`, whose next row is `stride(lane)` further on.
template <class Row, class Stride> AI F blend_pairs(const Row &row, const Stride &stride, F fx, F fy) {
  using Pairs = metal::vec<int64_t, LANES>; using Both = metal::vec<float, 2 * LANES>;
  Pairs upper, lower;
  for (int lane = 0; lane < LANES; lane++) {
    const float *const at = row(lane);
    int64_t pair; memcpy(&pair, at, sizeof pair); upper[lane] = pair;
    memcpy(&pair, at + stride(lane), sizeof pair); lower[lane] = pair;
  }
  const Both up = metal::as<Both>(upper), low = metal::as<Both>(lower);
  const auto first = [](Both v) { return __builtin_shufflevector(v, v, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30); };
  const auto second = [](Both v) { return __builtin_shufflevector(v, v, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31); };
  const F ta = first(up), tc = first(low), t = ta + (second(up) - ta) * fx, w = tc + (second(low) - tc) * fx;
  return t + (w - t) * fy;
}
AI Weights<1> bilinear_alpha(const Mip &mip, F u, F v) {
  const F x = u * float(mip.width) - 0.5f, y = v * float(mip.height) - 0.5f, gx = metal::floor(x), gy = metal::floor(y);
  const F fx = metal::rint((x - gx) * 256.0f) / 256.0f, fy = metal::rint((y - gy) * 256.0f) / 256.0f;
  // The alpha of a monochrome aperture stands for every channel.
  const int stride = mip.width + 2;
  const I ix = __builtin_convertvector(metal::clamp(gx, -1.0f, float(mip.width - 1)), I), iy = __builtin_convertvector(metal::clamp(gy, -1.0f, float(mip.height - 1)), I);
  const I at = iy * stride + ix; const float *const from = mip.alpha + stride + 1;
  return {blend_pairs([&](int lane) { return from + at[lane]; }, [&](int) { return stride; }, fx, fy)};
}
} // namespace packets
#include "colour_texels.h"
namespace packets {
template <int C> AI Weights<C> bilinear(const Mip &mip, F u, F v) {
  if constexpr (C == 4) { Weights<C> all; read_colour(&mip, 0.0f, u, v, all); return all; }
  else return bilinear_alpha(mip, u, v);
}
template <int C> AI Weights<C> texel(const Aperture &aperture, F u, F v) {
  if constexpr (C == 4) { Weights<C> all; read_colour(aperture.mips, aperture.blend, u, v, all); return all; }
  else {
    Weights<C> a = bilinear<C>(aperture.mips[0], u, v);
    if (aperture.blend == 0.0f) return a;
    const Weights<C> b = bilinear<C>(aperture.mips[1], u, v);
    for (int k = 0; k < C; k++) a.c[k] = a.c[k] + (b.c[k] - a.c[k]) * aperture.blend;
    return a;
  }
}

// `rim_texel` and `rim_coverage`.
AI F rim_coverage(F reach, F radius) { return metal::clamp(radius - reach + 0.5f, 0.0f, 1.0f); }
template <int C> AI void rim(Weights<C> &w, F coverage) {
  const auto share = [&](F open) { return metal::min(coverage / metal::clamp(open, 1.0e-6f, 1.0f), F(1.0f)); };
  if constexpr (C == 1) w.c[0] = w.c[0] * share(w.c[0]);
  else {
    // Where the disc covers whole pixels, the shares are one.
    if (!some(coverage < 1.0f)) return;
    const F colour = share(metal::max(metal::max(w.c[0], w.c[1]), w.c[2])), alpha = share(w.c[3]);
    for (int k = 0; k < 3; k++) w.c[k] = w.c[k] * colour;
    w.c[3] = w.c[3] * alpha;
  }
}

// Mip that single pixels read, `aperture_texels` to a pixel: the full size in 2D mode, `is_sharp_aperture`.
AI float pixel_lod(float aperture_texels, bool sharp) { return sharp ? 0.0f : metal::max(metal::log2(aperture_texels), 0.0f); }

// `image_square_weight` for the quarters of a node.
struct Square {
  Aperture first, second; float share; bool two;
  Square(const metal::Image *image, metal::sampler sampler, uint side, float texels, bool sharp) : share(0.0f), two(false) {
    if (side == 1u) { first = Aperture(image, sampler, 0, pixel_lod(texels, sharp)); return; }
    const float lod = metal::log2(texels);
    if (texels >= 1.0f && !sharp) {
      first = Aperture(image, sampler, metal::ctz(side), metal::floor(lod) + (metal::exp2(2.0f * metal::fract(lod)) - 1.0f) / 3.0f);
      return;
    }
    const float spread = (float(side * side) - 1.0f) * texels * texels + 1.0f;
    const uint lower = naga_f2u32(metal::floor(0.5f * metal::log2(spread)));
    const float base = metal::exp2(2.0f * float(lower));
    first = Aperture(image, sampler, lower, 0.0f);
    second = Aperture(image, sampler, metal::min(lower + 1u, GROUP_LEVELS), 0.0f);
    share = (spread - base) / (3.0f * base); two = true;
  }
  template <int C> AI Weights<C> at(F u, F v) const {
    Weights<C> a = texel<C>(first, u, v);
    if (!two) return a;
    const Weights<C> b = texel<C>(second, u, v);
    for (int k = 0; k < C; k++) a.c[k] = a.c[k] + (b.c[k] - a.c[k]) * share;
    return a;
  }
  // The mean of the four places `x`, `y` to each side of `u`, `v`.
  template <int C> AI Weights<C> mean(F u, F v, float x, float y) const {
    Weights<C> w;
    // Two squares are read at full size, so there are never more than two mips to blend.
    if constexpr (C == 4) read_quarters(first.mips[0], two ? second.mips[0] : first.mips[1], two ? share : first.blend, u, v, x, y, w);
    else {
      const Weights<C> a = at<C>(u + -x, v + -y), b = at<C>(u + x, v + -y), c = at<C>(u + -x, v + y), d = at<C>(u + x, v + y);
      for (int q = 0; q < C; q++) w.c[q] = 0.25f * (((a.c[q] + b.c[q]) + c.c[q]) + d.c[q]);
    }
    return w;
  }
};

// The row of squares of `image_mean_weight` for a node of `side` pixels when the pixels are squeezed.
struct Row {
  bool sideways; int squares; F gap;
  Row(uint side, F radius, metal::float2 squeeze, metal::float2 stretch) : sideways(squeeze.x > 1.0f) {
    const float widest = metal::max(squeeze.x, squeeze.y);
    squares = int(naga_f2u32(metal::ceil(widest)));
    gap = metal::sqrt((widest * widest - 1.0f) * (float(side * side) - 1.0f) / (float(squares * squares) - 1.0f)) / (2.0f * radius) * (sideways ? stretch.x : stretch.y);
  }
  template <int C, class At> AI Weights<C> mean(F u, F v, const At &at) const {
    Weights<C> sum;
    for (int c = 0; c < C; c++) sum.c[c] = 0.0f;
    for (int n = 0; n < squares; n++) {
      const F along = gap * (float(n) - 0.5f * float(squares - 1)), zero = 0.0f;
      const Weights<C> w = at(u + (sideways ? along : zero), v + (sideways ? zero : along));
      for (int c = 0; c < C; c++) sum.c[c] += w.c[c];
    }
    for (int c = 0; c < C; c++) sum.c[c] = sum.c[c] / float(squares);
    return sum;
  }
};

// The effects of the lens are a parameter, so that apertures without them don't pay for them. Coma has the others in its shapes.
enum Effects { PLAIN, CATSEYE_ONLY, ANY, COMA };

// `coma_texel` of one layer and level: every pixel sees a source through the same shape, only from another place.
struct ComaLevel {
  Aperture here, next; float blend, light;
  ComaLevel() = default;
  ComaLevel(const ComaShape &shape, uint level, float lod, metal::texture2d_array<float> aperture, metal::sampler sampler) : blend(shape.blend), light(1.0f / (shape.box.y * shape.box.z)) {
    const uint layers = coma_layers(aperture), layer = (shape.layer * layers + level) % aperture.get_array_size();
    const float held = metal::rint(lod * COMA_LOD_STEPS) / COMA_LOD_STEPS;
    here = Aperture(aperture.i, sampler, layer, held); next = Aperture(aperture.i, sampler, layer + layers, held);
  }
  template <int C> AI Weights<C> at(F u, F v) const {
    Weights<C> a = texel<C>(here, u, v); const Weights<C> b = texel<C>(next, u, v);
    for (int k = 0; k < C; k++) a.c[k] = (a.c[k] + (b.c[k] - a.c[k]) * blend) * light;
    return a;
  }
};
// `coma_square_weight`.
struct ComaSquare {
  ComaLevel first, second; float share = 0.0f, fall; bool two = false;
  ComaSquare(const ComaShape &shape, uint side, float texels, float width, metal::texture2d_array<float> aperture, metal::sampler sampler) : fall(2.0f * width / metal::max(float(side) * texels, 1.0f)) {
    const float lod = metal::log2(texels);
    if (side == 1u) { first = ComaLevel(shape, 0u, metal::max(lod, 0.0f), aperture, sampler); return; }
    if (texels >= 1.0f) { first = ComaLevel(shape, metal::ctz(side), metal::floor(lod) + (metal::exp2(2.0f * metal::fract(lod)) - 1.0f) / 3.0f, aperture, sampler); return; }
    const float spread = (float(side * side) - 1.0f) * texels * texels + 1.0f;
    const uint lower = naga_f2u32(metal::floor(0.5f * metal::log2(spread)));
    const float base = metal::exp2(2.0f * float(lower));
    first = ComaLevel(shape, lower, 0.0f, aperture, sampler); second = ComaLevel(shape, metal::min(lower + 1u, GROUP_LEVELS), 0.0f, aperture, sampler);
    share = (spread - base) / (3.0f * base); two = true;
  }
  // Adds `part` of the weight at `u`, `v` to `sum`.
  template <int C> AI void add(Weights<C> &sum, F u, F v, float part) const {
    const auto over = [&](F at) { return metal::clamp(1.0f - metal::max(metal::abs(at - 0.5f) - 0.5f, F(0.0f)) * fall, 0.0f, 1.0f); };
    const F inside = over(u) * over(v);
    if (!some(inside > 0.0f)) return;
    Weights<C> a = first.at<C>(u, v);
    if (two) { const Weights<C> b = second.at<C>(u, v); for (int k = 0; k < C; k++) a.c[k] = a.c[k] + (b.c[k] - a.c[k]) * share; }
    for (int k = 0; k < C; k++) sum.c[k] += a.c[k] * (inside * part);
  }
};
// The shape of a source at `source`, and `coma_place` of it from the pixels.
struct ComaSource {
  metal::float2 source, scale; ComaShape shape;
  ComaSource(metal::float2 at, bool near, constant ConvolveSettings &lens) : source(at), scale(pixel_aspect_scale(lens)), shape(coma_shape_at(at, metal::float2(0.0f), near, lens)) {}
  AI void place(F px, F py, float radius, F &x, F &y) const {
    const F shown_x = (source.x - px) * (scale.x / radius), shown_y = (source.y - py) * (scale.y / radius);
    x = (shown_x * shape.direction.x + shown_y * shape.direction.y + shape.box.x) / shape.box.y;
    y = (shown_y * shape.direction.x - shown_x * shape.direction.y) / shape.box.z;
  }
  // `coma_coverage` at the place `x`, `y`.
  AI F coverage(F x, F y, float radius) const {
    const float size_x = shape.box.y * radius, size_y = shape.box.z * radius;
    const F far = length(x, y), slope = length(x / size_x, y / size_y);
    return either(far > 0.0f, metal::clamp((1.0f - far) * far / metal::max(slope, F(1.0e-20f)) + 0.5f, 0.0f, 1.0f), F(1.0f));
  }
};

// `coma_mean_weight` of a node of `side` pixels around `center`, for discs of `radius`.
struct ComaNode {
  ComaSource source; ComaSquare square; bool across_rim; float radius; metal::float2 both, apart;
  ComaNode(metal::float2 center, uint side, float size, bool near, bool rim, float width, constant ConvolveSettings &lens, metal::texture2d_array<float> aperture, metal::sampler sampler)
      : source(center, near, lens), square(source.shape, rim ? side / 2u : side, width / (2.0f * size) * metal::rsqrt(source.shape.box.y * source.shape.box.z), width, aperture, sampler), across_rim(rim), radius(size) {
    const ComaShape &shape = source.shape;
    const float quarter = 0.125f * float(side) / radius;
    const metal::float2 along = quarter * shape.direction * metal::float2{1.0f, -1.0f} / metal::float2{shape.box.y, shape.box.z};
    const metal::float2 across = quarter * metal::float2{shape.direction.y, shape.direction.x} / metal::float2{shape.box.y, shape.box.z};
    both = along + across; apart = along - across;
  }
  template <int C> AI Weights<C> at(F px, F py) const {
    F x, y; source.place(px, py, radius, x, y);
    const F u = 0.5f - 0.5f * x, v = 0.5f - 0.5f * y;
    Weights<C> w;
    for (int k = 0; k < C; k++) w.c[k] = 0.0f;
    if (!across_rim) square.template add<C>(w, u, v, 1.0f);
    else {
      square.template add<C>(w, u + both.x, v + both.y, 0.25f); square.template add<C>(w, u + apart.x, v + apart.y, 0.25f);
      square.template add<C>(w, u - apart.x, v - apart.y, 0.25f); square.template add<C>(w, u - both.x, v - both.y, 0.25f);
    }
    for (int k = 0; k < C; k++) w.c[k] = keep(w.c[k] >= COMA_LEAST_WEIGHT, w.c[k]);
    return w;
  }
};

// `lens_edge_weight` for discs of `radius` whose edge apertures are `level`: the mean weight of a node of `side` pixels
// whose first pixel lies at `corner_x`, `corner_y` from the pixels and is moved by the phase. `across` are the lanes for
// which cat's eye, for discs of `coc`, crosses the node.
template <int C, class Level>
Weights<C> lens_edge(const Lens &at, const Level &level, F px, F py, F corner_x, F corner_y, F phase_x, F phase_y, uint side, F radius, F coc, F k, I across) {
  Weights<C> sum;
  for (int c = 0; c < C; c++) sum.c[c] = 0.0f;
  const F step = 1.0f / radius, half = 0.5f * step, step_x = at.circle.x * step, step_y = at.circle.y * step;
  const float last = float(side - 1u), along = 1.0f / metal::max(last, 1.0f);
  const bool bent = some(k != 0.0f), partly = some(across);
  F left_x = 0.0f, left_y = 0.0f, right_x = 0.0f, right_y = 0.0f, left_step_x = 0.0f, left_step_y = 0.0f, right_step_x = 0.0f, right_step_y = 0.0f;
  if (at.warped) {
    at.shifted(px, py, corner_x, corner_y, left_x, left_y);
    at.shifted(px, py, corner_x + last, corner_y + 0.0f, right_x, right_y);
    at.shifted(px, py, corner_x + 0.0f, corner_y + last, left_step_x, left_step_y);
    at.shifted(px, py, corner_x + last, corner_y + last, right_step_x, right_step_y);
    left_step_x = (left_step_x - left_x) * along; left_step_y = (left_step_y - left_y) * along;
    right_step_x = (right_step_x - right_x) * along; right_step_y = (right_step_y - right_y) * along;
  }
  for (uint y = 0; y < side; y++) {
    const F row_x = left_x + left_step_x * float(y), row_y = left_y + left_step_y * float(y);
    const F row_step_x = (right_x + right_step_x * float(y) - row_x) * along, row_step_y = (right_y + right_step_y * float(y) - row_y) * along;
    for (uint x = 0; x < side; x++) {
      const F dx = corner_x + float(x), dy = corner_y + float(y);
      F at_x = dx + phase_x, at_y = dy + phase_y;
      if (at.warped) { at_x += row_x + row_step_x * float(x); at_y += row_y + row_step_y * float(x); }
      at_x *= step_x; at_y *= step_y;
      const F reach = length(at_x, at_y), coverage = rim_coverage(reach * radius, radius);
      const I hit = coverage > 0.0f;
      if (!some(hit)) continue;
      Weights<C> w = texel<C>(level, 0.5f - 0.5f * at_x, 0.5f - 0.5f * at_y);
      rim<C>(w, coverage);
      if (bent) {
        const F shape = Lens::shape(reach, half, k);
        for (int c = 0; c < C; c++) w.c[c] = either(k != 0.0f, w.c[c] * shape, w.c[c]);
      }
      if (partly) {
        const F share = at.opacity(px, py, dx, dy, coc);
        for (int c = 0; c < C; c++) w.c[c] = either(across, w.c[c] * share, w.c[c]);
      }
      for (int c = 0; c < C; c++) sum.c[c] += keep(hit, w.c[c]);
    }
  }
  for (int c = 0; c < C; c++) sum.c[c] = sum.c[c] / float(side * side);
  return sum;
}

// The front sources of `image_bins` in bins of the CoC, for sixteen pixels.
struct ImageBins {
  F premul[FAR_FILL_BINS][4], valid[FAR_FILL_BINS][4];
  // Gives the validity of the first channel to all.
  void share_first() { for (auto &bin : valid) bin[1] = bin[2] = bin[3] = bin[0]; }
  // `near_bins_add` for sources of the CoC `coc` that weigh `w`.
  template <int C> AI void add(float coc, const metal::float4 &color, float share, const Weights<C> &w) {
    const float bin = fill_bin(coc);
    const uint lower = metal::min(uint(bin), FAR_FILL_BINS - 2u);
    const float above = bin - float(lower);
    for (uint side = 0; side < 2u; side++) {
      const float part = side == 0u ? 1.0f - above : above;
      F *const to = premul[lower + side], *const sum = valid[lower + side];
      for (int c = 0; c < 4; c++) to[c] += (color[c] * part) * w.c[C == 1 ? 0 : c];
      for (int c = 0; c < C; c++) sum[c] += (share * part) * w.c[c];
    }
  }
  // Adds a node whose sources lie between the bin `lower` and the next, of which `rise` holds the parts for the next.
  template <int C> AI void split(const metal::float4 &color, float share, const NodeSums &rise, float inverse_scale, const Weights<C> &w) {
    const uint lower = uint(rise.coc_min);
    const metal::float4 above = rise.weighted_premul * inverse_scale, below = color - above;
    const float share_above = rise.weighted_valid * inverse_scale, share_below = share - share_above;
    for (int c = 0; c < 4; c++) { const F &own = w.c[C == 1 ? 0 : c]; premul[lower][c] += below[c] * own; premul[lower + 1u][c] += above[c] * own; }
    for (int c = 0; c < C; c++) { valid[lower][c] += share_below * w.c[c]; valid[lower + 1u][c] += share_above * w.c[c]; }
  }
};
// What a source or a node adds for every pixel of a tile alike, because the aperture is flat where all of them read it:
// the premultiplied colour, and the validity of each channel, in bins or whole.
using Even = metal::vec<float, 8>;
struct EvenSums { Even bins[FAR_FILL_BINS]; bool any = false; float presence[4] = {}; };
// One texel around `u`, `v` of an aperture that is flat there: what every way of reading it gives.
template <int C> AI metal::float4 flat_texel(const metal::Image *image, float lod, float u, float v) {
  const int m = metal::min(int(metal::ceil(metal::max(lod, 0.0f))), image->mips - 1), width = image->mw[m], height = image->mh[m];
  const int x = metal::clamp(int(u * float(width)), 0, width - 1), y = metal::clamp(int(v * float(height)), 0, height - 1);
  if constexpr (C == 1) return metal::float4(image->alpha[m][size_t(y + 1) * (width + 2) + x + 1]);
  else return image->px[m][size_t(y) * width + x];
}
AI Even even_source(const metal::float4 &color, float share, const metal::float4 &w) {
  Even e;
  for (int c = 0; c < 4; c++) { e[c] = color[c] * w[c]; e[4 + c] = share * w[c]; }
  return e;
}
// The bins of the far gathers among `Packet::walks` that hidden sources can be taken from: `far_disc_bins` for a shaped
// aperture. `turn` is the packet that they belong to.
struct FusedImage { uint turn = ~0u; metal::uint2 tile; float scale; ImageBins bins[VECTORS]; };
static thread_local FusedImage fused_images[4];
inline FusedImage *find_fused(metal::uint2 tile, float scale) {
  for (FusedImage &own : fused_images) if (own.turn == packet.turn && own.scale == scale && own.tile.x == tile.x && own.tile.y == tile.y) return &own;
  return nullptr;
}

// Whether a walk of coma for the discs of `scale` can do with the alpha of the shapes, which is faster to read than all
// four channels: green is the same in them. With axial aberration the colours have walks of their own.
inline bool coma_reads_alpha(float scale, float sign_value, constant ConvolveSettings &lens, metal::texture2d_array<float> aperture) {
  if ((lens_flags(lens) & GLOBAL_MONOCHROME_APERTURE) != 0u) return true;
  if (!is_axial_image_aperture(lens, aperture)) return false;
  const metal::float4 scales = image_scales(sign_value, lens);
  return scales.x != scale && scales.z != scale;
}
// Makes `walk` with `go`. `share` then gives what one channel has to all four.
template <class Go, class Share>
void coma_walk(const TileWalk &walk, float sign_value, constant ConvolveSettings &lens, metal::texture2d_array<float> aperture, const Go &go, const Share &share) {
  if (!coma_reads_alpha(walk.scale, sign_value, lens, aperture)) { go.template operator()<4, COMA>(); return; }
  go.template operator()<1, COMA>();
  if ((lens_flags(lens) & GLOBAL_MONOCHROME_APERTURE) == 0u) share();
}

// With HIDDEN, every source counts for the part of it that the `veils` of the pixels hide. With BINNED, the sources of
// each vector of pixels go to its `bins` instead of the walk. With SPLIT, the nodes among them are split between two bins
// with the rising sums of the far tree, without rounding.
template <int C, Effects EFFECTS, bool HIDDEN, bool BINNED = false, bool SPLIT = false, class Nodes, class Topology>
void run(TileWalk &walk, const F *px, const F *py, int vectors, float sign_value, constant AdaptiveGatherSettings &settings, constant ConvolveSettings &lens,
         metal::sampler sampler, const metal::Image *color, const metal::Image *metadata, const Nodes &near_nodes, const Nodes &far_nodes,
         metal::texture2d_array<float> aperture, const Topology &topology, constant _mslBufferSizes &sizes, const Veil *veils, U *skips, ImageBins *bins = nullptr) {
  const bool near_tree = walk.near_tree; const float scale = walk.scale;
  walk.channels = C;
  // Only the front asks how large the blur of its sources is. The far gather asks whether there was any, which the validity tells.
  const bool largest = !HIDDEN && near_tree;
  if constexpr (!BINNED) for (int c = 0; c < 4; c++) for (int n = 0; n < vectors; n++) walk.premul[c][n] = walk.valid[c][n] = walk.presence[c][n] = 0.0f;
  const float inverse_scale = 1.0f / (scale * scale);
  const float resolution = float(metal::max(lens.filter_resolution.x, lens.filter_resolution.y));
  const metal::float2 tile_low = metal::cv<metal::float2>(walk.tile), tile_high = tile_low + float(IMAGE_TILE - 1u), tile_center = 0.5f * (tile_low + tile_high);
  const ImageGroups groups = image_groups(walk.tile, near_tree, false, IMAGE_TILE, settings, lens, near_nodes, far_nodes, aperture, topology, sizes);
  const float share = GROUP_TOLERANCE * PI * groups.mean_weight * 1.0f * scale * scale * aperture_extent(lens).x * aperture_extent(lens).y;
  const metal::float2 filter = metal::cv<metal::float2>(metal::uint2(lens.filter_resolution)), aspect = pixel_aspect_scale(lens), extent_share = aperture_extent(lens), stretch = aperture_stretch(lens), circle = aperture_squeeze(lens);
  // The shapes of coma are turned already.
  const bool inverse_front = EFFECTS != COMA && sign_value > 0.0f && (lens_flags(lens) & GLOBAL_INVERSE_FOREGROUND) != 0u, sharp = (lens_flags(lens) & GLOBAL_IS_2D) != 0u;
  metal::float2 shift = 0.0f;
  const float widest = metal::max(aspect.x, aspect.y);
  if (inverse_front) shift = 2.0f * extent_share / (filter * aspect);
  const Lens at_lens(sign_value, settings, lens);
  const bool catseye = EFFECTS == CATSEYE_ONLY || (EFFECTS == ANY && at_lens.masked), spherical = EFFECTS == ANY && at_lens.spherical, warped = EFFECTS == ANY && at_lens.warped;
  // Coma asks the shader what to do with each node.
  ImageWalk steps;
  if constexpr (EFFECTS == COMA) steps = image_walk(walk.tile, sign_value, near_tree, 0.0f, scale, ANY_NODE_RATIO, settings, lens, near_nodes, far_nodes, aperture, topology, sizes);

  // With HIDDEN: the pixels that have not settled the node, those that can take it as a whole, and `Veil::line` for them.
  I open[VECTORS], shared[VECTORS]; F low[VECTORS], slope[VECTORS]; bool any_shared = true;
  uint reference = 0;
  const NodeSums *const rises = HIDDEN || SPLIT ? rising_sums(far_nodes, BYTES_near_nodes(sizes), BYTES_far_nodes(sizes), tree_length(topology, sizes)) : nullptr;
  // Adds a node whose mean weights are `w`.
  const auto add_node = [&](const IntegralNode &node, int n, Weights<C> w) {
    if constexpr (HIDDEN) {
      const NodeSums &rise = rises[reference];
      for (int c = 0; c < C; c++) w.c[c] = keep(shared[n], w.c[c]);
      for (int c = 0; c < 4; c++) walk.premul[c][n] += rise.weighted_premul[c] * (w.c[C == 1 ? 0 : c] * slope[n]) * inverse_scale;
      for (int c = 0; c < C; c++) { walk.valid[c][n] += rise.weighted_valid * (w.c[c] * slope[n]) * inverse_scale; w.c[c] = w.c[c] * low[n]; }
    }
    if constexpr (SPLIT) if (rises[reference].coc_max <= rises[reference].coc_min + 1.0f) {
      bins[n].split(node.weighted_premul * inverse_scale, node.weighted_valid * inverse_scale, rises[reference], inverse_scale, w); return;
    }
    if constexpr (BINNED) { bins[n].add(edge_coc(node), node.weighted_premul * inverse_scale, node.weighted_valid * inverse_scale, w); return; }
    for (int c = 0; c < 4; c++) walk.premul[c][n] += node.weighted_premul[c] * w.c[C == 1 ? 0 : c] * inverse_scale;
    for (int c = 0; c < C; c++) {
      walk.valid[c][n] += node.weighted_valid * w.c[c] * inverse_scale;
      if (largest) walk.presence[c][n] = metal::max(walk.presence[c][n], keep(w.c[c] > 0.0f, F(EFFECTS == COMA ? edge_coc(node) : node.coc_max)));
    }
  };

  // The same for all pixels at once.
  EvenSums even; if constexpr (!HIDDEN) memset(even.bins, 0, sizeof even.bins);
  const auto add_even = [&](float coc, const Even &source, const NodeSums *rise, const Even &rising, float presence) {
    even.any = true;
    if constexpr (!BINNED) { even.bins[0] += source; for (int c = 0; c < C; c++) if (source[4 + c] > 0.0f) even.presence[c] = metal::max(even.presence[c], presence); return; }
    if (rise) { const uint lower = uint(rise->coc_min); even.bins[lower] += source - rising; even.bins[lower + 1u] += rising; return; }
    const float bin = fill_bin(coc); const uint lower = metal::min(uint(bin), FAR_FILL_BINS - 2u); const Even above = source * (bin - float(lower));
    even.bins[lower] += source - above; even.bins[lower + 1u] += above;
  };
  // Without a lens effect that gives each pixel its own weight, and with a map of how much the aperture varies.
  const bool evens = !HIDDEN && EFFECTS != COMA && groups.enabled && !spherical && !warped && !sharp && !inverse_front;

  // Whether every pixel is done with a node whose shared weights were added.
  const auto settled = [&] {
    if constexpr (!HIDDEN) return true;
    bool left = false;
    for (int n = 0; n < vectors; n++) { open[n] &= ~shared[n]; shared[n] = 0; left |= some(open[n]); }
    any_shared = false;
    return !left;
  };

  const uint count = tree_length(topology, sizes);
  while (reference < count) {
    const IntegralNode node = load_node(reference, near_tree, near_nodes, far_nodes, topology, sizes);
    const float coc_min = node.coc_min * scale, coc_max = node.coc_max * scale;
    const metal::float2 node_low = metal::cv<metal::float2>(metal::uint2(node.bounds.xy)) + shift * coc_min;
    const metal::float2 node_high = metal::cv<metal::float2>(metal::uint2(node.bounds.zw) - 1u) + shift * coc_max;
    metal::float2 lo = node_low - tile_high, hi = node_high - tile_low;
    if (warped) {
      const metal::float4 box = astigmatic_tile_box(node.bounds, tile_center, IMAGE_TILE, lens);
      lo = metal::float2{box.x, box.y} + shift * coc_min; hi = metal::float2{box.z, box.w} + shift * coc_max;
    }
    const metal::float2 closest = metal::max(metal::max(lo, metal::float2(0.0f)), -hi) * circle;
    const float support = metal::max(coc_max, 0.5f) + 0.51f, inner = metal::max(coc_min - 0.51f, 0.0f);
    if (node.weighted_valid <= 0.0f || (EFFECTS != COMA && metal::dot(closest, closest) >= support * support)) { reference = node.subtree_end; continue; }
    if constexpr (HIDDEN) {
      bool left = false; any_shared = false;
      for (int n = 0; n < vectors; n++) {
        open[n] = (skips[n] <= reference) & (node.coc_max > veils[n].clear); shared[n] = 0;
        if (!some(open[n])) continue;
        shared[n] = veils[n].line(rises ? rises + reference : nullptr, open[n], low[n], slope[n]);
        left |= some(open[n]); any_shared |= some(shared[n]);
      }
      if (!left) { reference = node.subtree_end; continue; }
    }
    const metal::float2 farthest = metal::max(metal::abs(lo), metal::abs(hi)) * circle;
    const metal::uint2 extent = metal::uint2(node.bounds.zw) - metal::uint2(node.bounds.xy);
    const metal::float2 node_center = 0.5f * (node_low + node_high);
    if constexpr (EFFECTS == COMA) {
      // In bins, a node whose CoCs belong in different ones is asked for its parts.
      if constexpr (BINNED) steps.ratio = SPLIT && rises[reference].coc_max <= rises[reference].coc_min + 1.0f ? ANY_NODE_RATIO : FAR_FILL_NODE_RATIO;
      const uint kind = image_decide(steps, node, reference, sign_value, near_tree, 0.0f, scale, sampler, lens, near_nodes, far_nodes, aperture, topology, sizes);
      if (kind == IMAGE_SKIP) { reference = node.subtree_end; continue; }
      if (kind != IMAGE_PARTS && any_shared) {
        // `coma_mean_weight`.
        const float radius = metal::clamp(metal::sqrt(node.occupied_area / node.weighted_valid) * scale, coc_min, coc_max);
        const ComaNode whole_node(node_center, extent.x, radius, sign_value > 0.0f, kind != IMAGE_WHOLE, filter.x, lens, aperture, sampler);
        for (int n = 0; n < vectors; n++) {
          if (HIDDEN && !some(shared[n])) continue;
          const Weights<C> w = whole_node.template at<C>(px[n], py[n]);
          add_node(node, n, w);
        }
        if (settled()) { reference = node.subtree_end; continue; }
      }
    }
    uint opacity = 1u;
    if (catseye) {
      opacity = lens_tile_class(node.bounds, tile_low, tile_high, node.coc_min, node.coc_max, sign_value, lens);
      if (opacity == 0u) { reference = node.subtree_end; continue; }
    }
    // A node whose CoCs belong in different bins is asked for its parts.
    const bool whole = EFFECTS != COMA && groups.enabled && any_shared && (!BINNED || node.coc_max <= node.coc_min * FAR_FILL_NODE_RATIO);
    if (EFFECTS != COMA && (SPLIT ? groups.enabled && rises[reference].coc_max <= rises[reference].coc_min + 1.0f : whole) && opacity == 1u && coc_min > 0.5f && metal::dot(farthest, farthest) < inner * inner && extent.x == extent.y && extent.x <= (1u << GROUP_LEVELS) &&
        metal::popcount(extent.x) == 1u) {
      const float radius = metal::clamp(metal::sqrt(node.occupied_area / node.weighted_valid) * scale, coc_min, coc_max);
      const float texels = resolution / (2.0f * radius);
      const metal::float2 plain_center = 0.5f * metal::cv<metal::float2>(metal::uint2(node.bounds.xy) + metal::uint2(node.bounds.zw) - 1u);
      metal::float2 offset = node_center - tile_center;
      float side = float(extent.x), half_diagonal = 0.7071068f * (side - 1.0f) * metal::sqrt(0.5f * metal::dot(circle, circle));
      if (warped) {
        offset += astigmatic_move(tile_center, plain_center - tile_center, lens);
        side = metal::max(hi.x - lo.x, hi.y - lo.y) + 1.0f - float(IMAGE_TILE - 1u);
        half_diagonal = 0.5f * metal::length(metal::max(hi - lo - float(IMAGE_TILE - 1u), metal::float2(0.0f)) * circle);
      }
      offset *= aspect;
      const float skew = metal::length(offset) * (coc_max - coc_min) / coc_min;
      offset *= stretch;
      const float deviation = image_weight_deviation(0.5f - offset / (2.0f * radius), side, skew, texels, groups.last_lod, widest, sharp, IMAGE_TILE, sampler, aperture);
      bool smooth = skew <= GROUP_MAX_SKEW && deviation >= 0.0f && ((extent.x == 2u && !warped) || deviation <= GROUP_MAX_DEVIATION * groups.mean_weight);
      float k = 0.0f;
      if (spherical && smooth) {
        k = spherical_k(sign_value * coc_max, lens);
        const float varied = node_spread(node, reference, near_tree, lens, near_nodes, far_nodes, topology, sizes);
        smooth = k == spherical_k(sign_value * coc_min, lens) && is_spherical_smooth(metal::length(offset), half_diagonal, radius, k, metal::min(varied + deviation / groups.mean_weight, 1.0f));
      }
      if (smooth) {
        const float area = float(extent.x * extent.y), mean = node.weighted_valid / area, high = 1.0f / (node.coc_min * node.coc_min);
        const bool covered = mean * node.coc_max * node.coc_max >= 0.9999f;
        const float low = covered ? 1.0f / (node.coc_max * node.coc_max) : 0.0f;
        const metal::float4 all = node.weighted_premul;
        const float spread = warped ? node.weighted_valid + metal::max(metal::max(all.x, all.y), all.z) / groups.reference
                                    : area * metal::sqrt(metal::max((high - mean) * (mean - low), 0.0f)) +
                                          node_deviation(reference, near_tree, near_nodes, far_nodes, topology, sizes) / groups.reference;
        if (deviation * spread <= share) {
          if (evens && deviation == 0.0f) {
            // The same for every pixel of the tile.
            const metal::float2 at = 0.5f - offset / (2.0f * radius);
            const metal::float4 w = flat_texel<C>(aperture.i, metal::log2(texels), at.x, at.y);
            const NodeSums *const rise = SPLIT && rises[reference].coc_max <= rises[reference].coc_min + 1.0f ? rises + reference : nullptr;
            add_even(edge_coc(node), even_source(node.weighted_premul * inverse_scale, node.weighted_valid * inverse_scale, w), rise,
                     rise ? even_source(rise->weighted_premul * inverse_scale, rise->weighted_valid * inverse_scale, w) : Even(0.0f), node.coc_max);
            reference = node.subtree_end; continue;
          }
          // `image_mean_weight`.
          const bool rows = widest != 1.0f && extent.x > 2u;
          const Square square(aperture.i, sampler, rows ? extent.x : extent.x / 2u, texels, sharp);
          const float diameter = 2.0f * radius, quarter = 0.125f * float(extent.x) / radius, quarter_x = quarter * circle.x, quarter_y = quarter * circle.y;
          const Row row(extent.x, radius, aspect, stretch);
          for (int n = 0; n < vectors; n++) {
            if (HIDDEN && !some(shared[n])) continue;
            F middle_x = node_center.x - px[n], middle_y = node_center.y - py[n];
            if (warped) { F ox, oy; at_lens.shifted(px[n], py[n], plain_center.x - px[n], plain_center.y - py[n], ox, oy); middle_x += ox; middle_y += oy; }
            middle_x *= circle.x; middle_y *= circle.y;
            const F u = 0.5f - middle_x / diameter, v = 0.5f - middle_y / diameter;
            Weights<C> w;
            if (rows) w = row.mean<C>(u, v, [&](F x, F y) { return square.at<C>(x, y); });
            else w = square.mean<C>(u, v, quarter_x, quarter_y);
            if (spherical) { const F shape = Lens::mean(length(middle_x, middle_y), half_diagonal, radius, k); for (int q = 0; q < C; q++) w.c[q] = w.c[q] * shape; }
            add_node(node, n, w);
          }
          if (settled()) { reference = node.subtree_end; continue; }
        }
      }
    }
    if (whole && (opacity == 1u || (opacity == 2u && at_lens.softness >= CATSEYE_EDGE_SOFTNESS)) && is_image_edge(node, reference, near_tree, 0.0f, scale, BINNED ? EDGE_MAX_BIN_COC_RANGE : EDGE_MAX_IMAGE_COC_RANGE, lens, near_nodes, far_nodes, topology, sizes)) {
      // `image_edge_weight`, or `catseye_edge_weight` across the edge of cat's eye.
      const float radius = metal::clamp(metal::sqrt(node.occupied_area / node.weighted_valid) * scale, coc_min, coc_max);
      const uint side = extent.x;
      const Aperture level(aperture.i, sampler, 0, pixel_lod(resolution / (2.0f * radius), sharp));
      const metal::float2 step = circle * (1.0f / (2.0f * radius));
      const float half = 0.5f * float(side - 1u), all = float(side * side);
      if (spherical || warped) {
        const metal::float2 phase = shift * 0.5f * (coc_min + coc_max);
        const float k = spherical ? spherical_k(sign_value * radius, lens) : 0.0f;
        for (int n = 0; n < vectors; n++) if (!HIDDEN || some(shared[n]))
          add_node(node, n, lens_edge<C>(at_lens, level, px[n], py[n], float(node.bounds.x) - px[n], float(node.bounds.y) - py[n], phase.x, phase.y, side, radius, radius / scale, k, opacity != 1u ? -1 : 0));
      } else for (int n = 0; n < vectors; n++) {
        if (HIDDEN && !some(shared[n])) continue;
        const F first_u = 0.5f - ((node_center.x - px[n]) - half) * step.x, first_v = 0.5f - ((node_center.y - py[n]) - half) * step.y;
        // In 2D mode a pixel lands where `image_leaf` puts it, to the last bit: `sharp_edge_weight`.
        const metal::float2 diameter = 2.0f * radius * extent_share, texel_step = filter / diameter;
        const float back = inverse_front ? 1.0f : 0.0f;
        Weights<C> sum;
        for (int k = 0; k < C; k++) sum.c[k] = 0.0f;
        const auto add_samples = [&]<bool SHARP>() { for (uint y = 0; y < side; y++) for (uint x = 0; x < side; x++) {
          F u = first_u - float(x) * step.x, v = first_v - float(y) * step.y, nu = 2.0f * u - 1.0f, nv = 2.0f * v - 1.0f;
          if constexpr (SHARP) {
            u = (-((float(node.bounds.x + x) - px[n]) * aspect.x) * texel_step.x + filter.x * 0.5f - back) / filter.x; nu = (u - 0.5f) * 2.0f;
            v = (-((float(node.bounds.y + y) - py[n]) * aspect.y) * texel_step.y + filter.y * 0.5f - back) / filter.y; nv = (v - 0.5f) * 2.0f;
          }
          const F coverage = rim_coverage(length(nu, nv) * radius, F(radius));
          const I hit = coverage > 0.0f;
          if (__builtin_reduce_or(hit) == 0) continue;
          Weights<C> w = texel<C>(level, u, v);
          rim<C>(w, coverage);
          if (catseye && opacity != 1u) {
            const F share = at_lens.opacity(px[n], py[n], (float(node.bounds.x) - px[n]) + float(x), (float(node.bounds.y) - py[n]) + float(y), F(radius / scale));
            for (int k = 0; k < C; k++) w.c[k] = w.c[k] * share;
          }
          for (int k = 0; k < C; k++) sum.c[k] += keep(hit, w.c[k]);
        } };
        sharp ? add_samples.template operator()<true>() : add_samples.template operator()<false>();
        for (int k = 0; k < C; k++) sum.c[k] = sum.c[k] / all;
        add_node(node, n, sum);
      }
      if (settled()) { reference = node.subtree_end; continue; }
    }
    if constexpr (HIDDEN) for (int n = 0; n < vectors; n++) skips[n] = metal::select(skips[n], U(node.subtree_end), (skips[n] <= reference) & ~open[n]);
    for (uint child = 0; child < 4u; child++) {
      if (!has_leaf(node, child)) continue;
      // `image_leaf`.
      const metal::uint2 at = leaf_position(node, child);
      const size_t index = size_t(at.y) * uint(metadata->mw[0]) + at.x;
      const metal::float4 meta = metadata->px[0][index];
      const float inside = metal::clamp(meta.y, 0.0f, 1.0f);
      if (inside <= 0.0f) continue;
      const float raw = meta.x / inside, coc = near_tree ? metal::max(raw, 0.0f) : metal::abs(raw);
      const float valid = inside * (near_tree ? metal::smoothstep(1.0f, 2.0f, metal::max(raw, 0.0f)) : 1.0f);
      if (!(valid > 0.0f && coc > 0.5f)) continue;
      const float radius = sign_value * coc * scale;
      if constexpr (EFFECTS == COMA) {
        // `coma_sample`.
        const float size = metal::max(coc * scale, 0.5f), share = valid / metal::max(radius * radius, 0.25f);
        const metal::float4 own = color->px[0][index] * (1.0f / inside);
        ComaSource source(metal::cv<metal::float2>(at), sign_value > 0.0f, lens);
        source.shape = coma_sized(source.shape, size);
        const float texels = filter.x / (2.0f * size) / metal::min(source.shape.box.y, source.shape.box.z);
        bool made = false; ComaLevel level;
        for (int n = 0; n < vectors; n++) {
          if (HIDDEN && !some(open[n] & (coc > veils[n].clear))) continue;
          F x, y; source.place(px[n], py[n], size, x, y);
          const F cover = source.coverage(x, y, size);
          I hit = cover > 0.0f;
          if constexpr (HIDDEN) hit &= open[n];
          if (!some(hit)) continue;
          if (!made) { made = true; level = ComaLevel(source.shape, 0u, metal::max(quick_log2(texels), 0.0f) + COMA_FROM_SOFT * (1.0f - coma_grown(size)), aperture, sampler); }
          Weights<C> w = level.template at<C>(0.5f - 0.5f * x, 0.5f - 0.5f * y);
          for (int k = 0; k < C; k++) w.c[k] = keep(hit, w.c[k] * cover) * share;
          if (at_lens.masked) { const F seen = at_lens.opacity(px[n], py[n], float(at.x) - px[n], float(at.y) - py[n], F(coc)); for (int k = 0; k < C; k++) w.c[k] = w.c[k] * seen; }
          if constexpr (HIDDEN) { const F part = veils[n].of(coc); for (int k = 0; k < C; k++) w.c[k] = w.c[k] * part; }
          if constexpr (BINNED) { bins[n].template add<C>(coc, own, 1.0f, w); continue; }
          for (int c = 0; c < 4; c++) walk.premul[c][n] += own[c] * w.c[C == 1 ? 0 : c];
          for (int c = 0; c < C; c++) { walk.valid[c][n] += w.c[c]; if (largest) walk.presence[c][n] = metal::max(walk.presence[c][n], keep(w.c[c] > 0.0f, F(coc))); }
        }
        continue;
      }
      const metal::float2 diameter = metal::max(metal::abs(radius) * 2.0f, 1.0f) * extent_share, texels = filter / diameter;
      const float max_scale = metal::max(diameter.x / (filter.x * aspect.x), diameter.y / (filter.y * aspect.y));
      const Aperture level(aperture.i, sampler, 0, pixel_lod(1.0f / max_scale, sharp));
      const float area = metal::max(radius * radius, 0.25f), back = inverse_front ? 1.0f : 0.0f;
      const metal::float4 own = color->px[0][index] * (1.0f / inside);
      if (evens && opacity == 1u) {
        // Inside the disc for all pixels of the tile, and one weight for them.
        const float from_x = float(at.x) - tile_center.x, from_y = float(at.y) - tile_center.y, half_tile = 0.5f * float(IMAGE_TILE - 1u);
        const float far_x = (metal::abs(from_x) + half_tile) * circle.x, far_y = (metal::abs(from_y) + half_tile) * circle.y, room = coc * scale - 0.51f;
        if (room > 0.0f && far_x * far_x + far_y * far_y < room * room) {
          const metal::float2 offset = metal::float2{from_x, from_y} * aspect * stretch;
          const metal::float2 uv = 0.5f - offset / (2.0f * coc * scale);
          const float fine = resolution / (2.0f * coc * scale);
          if (image_weight_deviation(uv, 1.0f, 0.0f, fine, groups.last_lod, widest, sharp, IMAGE_TILE, sampler, aperture) == 0.0f) {
            add_even(coc, even_source(own, 1.0f, flat_texel<C>(aperture.i, metal::log2(fine), uv.x, uv.y) * (valid / area)), nullptr, Even(0.0f), coc);
            continue;
          }
        }
      }
      for (int n = 0; n < vectors; n++) {
        if (HIDDEN && !some(open[n] & (coc > veils[n].clear))) continue;
        F ox = 0.0f, oy = 0.0f;
        if (warped) at_lens.offset(px[n], py[n], float(at.x) - px[n], float(at.y) - py[n], ox, oy);
        F cu = -((float(at.x) - px[n] + ox) * aspect.x) * texels.x + filter.x * 0.5f, cv = -((float(at.y) - py[n] + oy) * aspect.y) * texels.y + filter.y * 0.5f;
        if (inverse_front) { cu -= back; cv -= back; }
        const F u = cu / filter.x, v = cv / filter.y, nu = (u - 0.5f) * 2.0f, nv = (v - 0.5f) * 2.0f;
        const float wide = metal::max(metal::abs(radius), 0.5f);
        const F reach = length(nu, nv) * wide, coverage = rim_coverage(reach, F(wide));
        I hit = coverage > 0.0f;
        if constexpr (HIDDEN) hit &= open[n];
        if (__builtin_reduce_or(hit) == 0) continue;
        Weights<C> w = texel<C>(level, u, v);
        rim<C>(w, coverage);
        if (spherical) {
          const F shape = at_lens.profile(reach, radius);
          for (int k = 0; k < C; k++) w.c[k] = w.c[k] * shape;
        }
        if constexpr (C == 4) { const float part = valid / area; for (int k = 0; k < C; k++) w.c[k] = keep(hit, w.c[k]) * part; }
        else for (int k = 0; k < C; k++) w.c[k] = keep(hit, w.c[k]) / area;
        if (catseye && opacity != 1u) {
          const F share = at_lens.opacity(px[n], py[n], float(at.x) - px[n], float(at.y) - py[n], F(coc));
          for (int k = 0; k < C; k++) w.c[k] = w.c[k] * share;
        }
        if constexpr (C != 4) for (int k = 0; k < C; k++) w.c[k] = w.c[k] * valid;
        if constexpr (HIDDEN) { const F part = veils[n].of(coc); for (int k = 0; k < C; k++) w.c[k] = w.c[k] * part; }
        if constexpr (BINNED) { bins[n].add(coc, own, 1.0f, w); continue; }
        for (int c = 0; c < 4; c++) walk.premul[c][n] += own[c] * w.c[C == 1 ? 0 : c];
        for (int c = 0; c < C; c++) {
          walk.valid[c][n] += w.c[c];
          if (largest) walk.presence[c][n] = metal::max(walk.presence[c][n], keep(w.c[c] > 0.0f, F(coc)));
        }
      }
    }
    reference++;
  }
  // What all pixels share, for each of them.
  if constexpr (!HIDDEN) if (even.any) for (int n = 0; n < vectors; n++) {
    if constexpr (BINNED) for (uint bin = 0; bin < FAR_FILL_BINS; bin++) {
      for (int c = 0; c < 4; c++) bins[n].premul[bin][c] += even.bins[bin][c];
      for (int c = 0; c < C; c++) bins[n].valid[bin][c] += even.bins[bin][4 + c];
    } else {
      for (int c = 0; c < 4; c++) walk.premul[c][n] += even.bins[0][c];
      for (int c = 0; c < C; c++) { walk.valid[c][n] += even.bins[0][4 + c]; if (largest) walk.presence[c][n] = metal::max(walk.presence[c][n], F(even.presence[c])); }
    }
  }
  if constexpr (!BINNED) if (!largest) for (int c = 0; c < C; c++) for (int n = 0; n < vectors; n++) walk.presence[c][n] = walk.valid[c][n];
}
// `Aperture` with a layer and mips for each pixel.
struct Apertures {
  struct Mips { const metal::float4 *base[LANES]; const float *alpha[LANES]; F width, height; } mips[2];
  F blend = 0.0f; bool blended = false;
  void set(int lane, const Aperture &one) {
    for (int k = 0; k < 2; k++) {
      const Mip &mip = one.mips[one.blend != 0.0f ? k : 0];
      mips[k].base[lane] = mip.base; mips[k].alpha[lane] = mip.alpha; mips[k].width[lane] = float(mip.width); mips[k].height[lane] = float(mip.height);
    }
    blend[lane] = one.blend; blended |= one.blend != 0.0f;
  }
};
// Reads `C` channels from channel `from`.
template <int C> AI Weights<C> bilinear(const Apertures::Mips &mip, F u, F v, int from) {
  const F x = u * mip.width - 0.5f, y = v * mip.height - 0.5f, gx = metal::floor(x), gy = metal::floor(y);
  const F fx = metal::rint((x - gx) * 256.0f) / 256.0f, fy = metal::rint((y - gy) * 256.0f) / 256.0f;
  if (C == 1 && from == 3) {
    const auto place = [](F value, F size) { return __builtin_convertvector(metal::min(metal::max(value, F(-1.0f)), size - 1.0f), I) + 1; };
    const I stride = __builtin_convertvector(mip.width, I) + 2, at = place(gy, mip.height) * stride + place(gx, mip.width);
    Weights<C> result;
    result.c[0] = blend_pairs([&](int lane) { return mip.alpha[lane] + at[lane]; }, [&](int lane) { return stride[lane]; }, fx, fy);
    return result;
  }
  const auto inside = [](F value, F size) { return __builtin_convertvector(metal::min(metal::max(value, F(0.0f)), size - 1.0f), I); };
  const F cx = metal::min(metal::max(gx, F(-1.0f)), mip.width), cy = metal::min(metal::max(gy, F(-1.0f)), mip.height);
  const I width = __builtin_convertvector(mip.width, I), row0 = inside(cy, mip.height) * width, row1 = inside(cy + 1.0f, mip.height) * width;
  const I x0 = inside(cx, mip.width), x1 = inside(cx + 1.0f, mip.width);
  const I a = row0 + x0, b = row0 + x1, c = row1 + x0, d = row1 + x1;
  Weights<C> result;
  for (int k = 0; k < C; k++) {
    F ta, tb, tc, td;
    for (int lane = 0; lane < LANES; lane++) {
      const float *const texels = reinterpret_cast<const float *>(mip.base[lane]) + from + k;
      ta[lane] = texels[4 * a[lane]]; tb[lane] = texels[4 * b[lane]]; tc[lane] = texels[4 * c[lane]]; td[lane] = texels[4 * d[lane]];
    }
    const F t = ta + (tb - ta) * fx, w = tc + (td - tc) * fx;
    result.c[k] = t + (w - t) * fy;
  }
  return result;
}
template <int C> AI Weights<C> texel(const Apertures &aperture, F u, F v, int from = C == 1 ? 3 : 0) {
  if constexpr (C == 4) { Weights<C> all; read_own_colour(aperture, u, v, all); return all; }
  Weights<C> a = bilinear<C>(aperture.mips[0], u, v, from);
  if (!aperture.blended) return a;
  const Weights<C> b = bilinear<C>(aperture.mips[1], u, v, from);
  for (int k = 0; k < C; k++) a.c[k] = a.c[k] + (b.c[k] - a.c[k]) * aperture.blend;
  return a;
}

// What the nodes of one size need from the aperture at each pixel's radius.
struct Size {
  bool made = false;
  // `image_square_weight` of the quarters, or of the row of squares, and `image_weight_deviation`.
  Apertures first, second, deviation; F share = 0.0f; bool two = false; I bounded = 0;
};

} // namespace packets
#include "coma_packets.h"
namespace packets {

// The potential discs of up to sixteen pixels, each with its own CoC `blur`, for the channels with the blur of `channel`.
template <int C, Effects EFFECTS, class Nodes, class Topology>
void run_potential(TileWalk &walk, int n, int channel, U skip, F blur, constant AdaptiveGatherSettings &settings, constant ConvolveSettings &lens, metal::sampler sampler,
                   metal::texture2d<float> near_color, metal::texture2d<float> far_color, metal::texture2d<float> near_metadata, metal::texture2d<float> far_metadata,
                   const Nodes &near_nodes, const Nodes &far_nodes, metal::texture2d_array<float> aperture, const Topology &topology, constant _mslBufferSizes &sizes) {
  const F px = walk.px[n], py = walk.py[n], radius = blur * walk.scale;
  F premul[C], valid[C];
  for (int c = 0; c < C; c++) premul[c] = valid[c] = 0.0f;
  const float resolution = float(metal::max(lens.filter_resolution.x, lens.filter_resolution.y));
  const metal::float2 tile_low = metal::cv<metal::float2>(walk.tile), tile_high = tile_low + float(IMAGE_TILE - 1u), tile_center = 0.5f * (tile_low + tile_high);
  const ImageGroups groups = image_groups(walk.tile, true, true, IMAGE_TILE, settings, lens, near_nodes, far_nodes, aperture, topology, sizes);
  const float share_of_disc = aperture_extent(lens).x * aperture_extent(lens).y;
  const F tolerance = GROUP_TOLERANCE * PI * groups.mean_weight * (blur * blur) * walk.scale * walk.scale * share_of_disc;
  const metal::float2 filter = metal::cv<metal::float2>(metal::uint2(lens.filter_resolution)), aspect = pixel_aspect_scale(lens), extent_share = aperture_extent(lens), stretch = aperture_stretch(lens), circle = aperture_squeeze(lens);
  const bool inverse_front = (lens_flags(lens) & GLOBAL_INVERSE_FOREGROUND) != 0u, sharp = (lens_flags(lens) & GLOBAL_IS_2D) != 0u;
  metal::float2 shift = 0.0f;
  const float widest = metal::max(aspect.x, aspect.y);
  if (inverse_front) shift = 2.0f * extent_share / (filter * aspect);
  const Lens at_lens(1.0f, settings, lens);
  const bool catseye = EFFECTS == CATSEYE_ONLY || (EFFECTS == ANY && at_lens.masked), spherical = EFFECTS == ANY && at_lens.spherical, warped = EFFECTS == ANY && at_lens.warped;
  const F bend = spherical ? at_lens.k(radius, 1.0f) : F(0.0f);
  const F diameter = 2.0f * radius, inverse = 1.0f / (radius * radius), step_x = circle.x * (1.0f / diameter), step_y = circle.y * (1.0f / diameter);
  const F support = metal::max(radius, F(0.5f)) + 0.51f, support2 = support * support, inner = metal::max(radius - 0.51f, F(0.0f)), inner2 = inner * inner;

  // The mips that the pixels and the edges of nodes read, and per size of node those that groups read.
  Apertures leaf, edge; F texels = resolution / diameter;
  const F leaf_x = metal::max(metal::abs(radius) * 2.0f, F(1.0f)) * extent_share.x, leaf_y = metal::max(metal::abs(radius) * 2.0f, F(1.0f)) * extent_share.y;
  const F leaf_u = filter.x / leaf_x, leaf_v = filter.y / leaf_y, leaf_area = metal::max(radius * radius, F(0.25f));
  for (int lane = 0; lane < LANES; lane++) {
    const float scale = metal::max(leaf_x[lane] / (filter.x * aspect.x), leaf_y[lane] / (filter.y * aspect.y));
    leaf.set(lane, Aperture(aperture.i, sampler, 0, pixel_lod(1.0f / scale, sharp)));
    edge.set(lane, Aperture(aperture.i, sampler, 0, pixel_lod(texels[lane], sharp)));
  }
  Size known[GROUP_LEVELS + 1];
  const auto size_of = [&](uint side) -> const Size & {
    Size &size = known[metal::ctz(side)];
    if (size.made) return size;
    size.made = true;
    for (int lane = 0; lane < LANES; lane++) {
      const Square square(aperture.i, sampler, widest != 1.0f && side > 2u ? side : side / 2u, texels[lane], sharp);
      size.first.set(lane, square.first); size.second.set(lane, square.two ? square.second : square.first);
      size.share[lane] = square.share; size.two |= square.two;
      const float lod = metal::ceil(pixel_lod(texels[lane], sharp)), covered = ((float(side) + float(IMAGE_TILE - 1u)) * widest) * (sharp ? texels[lane] : metal::min(texels[lane], 1.0f));
      const uint level = metal::max(naga_f2u32(metal::ceil(metal::log2(covered) - 0.01f)), 1u);
      const bool bounded = !(lod > groups.last_lod) && level <= GROUP_LEVELS;
      size.bounded[lane] = bounded ? -1 : 0;
      size.deviation.set(lane, Aperture(aperture.i, sampler, bounded ? GROUP_LEVELS + level : 0u, bounded ? lod : 0.0f));
    }
    return size;
  };

  // The pixels whose whole lens `known_lens` tells search only for what is not occupied, up to POTENTIAL_OPEN of it.
  F whole[C]; I searches = 0;
  for (int c = 0; c < C; c++) whole[c] = 0.0f;
  for (int lane = 0; lane < LANES; lane++) if (skip[lane] == 0u) {
    const metal::float4 own = known_lens(metal::uint2{uint(px[lane]), uint(py[lane])}, metal::float4(blur[lane]), settings, lens);
    for (int c = 0; c < C; c++) whole[c][lane] = own[c];
    if (own.w > 0.0f) searches[lane] = -1;
  }
  const bool searching = some(searches);

  const uint count = tree_length(topology, sizes);
  uint reference = 0;
  while (reference < count) {
    if (searching) {
      I found = searches;
      for (int c = 0; c < C; c++) found &= valid[c] - premul[c] >= whole[c] * POTENTIAL_OPEN;
      skip = metal::select(skip, U(~0u), found);
    }
    I active = skip <= reference;
    if (__builtin_reduce_or(active) == 0) { reference = __builtin_reduce_min(skip); continue; }
    const IntegralNode node = load_node(reference, true, near_nodes, far_nodes, topology, sizes);
    if (searching && node.occupied_area >= float((node.bounds.z - node.bounds.x) * (node.bounds.w - node.bounds.y))) {
      active &= ~searches;
      if (!some(active)) { reference = node.subtree_end; continue; }
    }
    const F low_x = float(node.bounds.x) + shift.x * radius, low_y = float(node.bounds.y) + shift.y * radius;
    const F high_x = float(node.bounds.z - 1u) + shift.x * radius, high_y = float(node.bounds.w - 1u) + shift.y * radius;
    F lo_x = low_x - tile_high.x, lo_y = low_y - tile_high.y, hi_x = high_x - tile_low.x, hi_y = high_y - tile_low.y;
    if (warped) {
      const metal::float4 box = astigmatic_tile_box(node.bounds, tile_center, IMAGE_TILE, lens);
      lo_x = box.x + shift.x * radius; lo_y = box.y + shift.y * radius; hi_x = box.z + shift.x * radius; hi_y = box.w + shift.y * radius;
    }
    const F near_x = metal::max(metal::max(lo_x, F(0.0f)), -hi_x) * circle.x, near_y = metal::max(metal::max(lo_y, F(0.0f)), -hi_y) * circle.y;
    I open = active & ~(near_x * near_x + near_y * near_y >= support2);
    if (__builtin_reduce_or(open) == 0) { reference = node.subtree_end; continue; }
    // Pixels for which cat's eye leaves all of the node.
    I clear = -1;
    if (catseye) {
      I shut;
      const F left = float(node.bounds.x), top = float(node.bounds.y), right = float(node.bounds.z - 1u), bottom = float(node.bounds.w - 1u);
      at_lens.tile_bounds({left - tile_high.x, top - tile_high.y, right - tile_low.x, bottom - tile_low.y}, tile_low, tile_high, blur, blur, shut, clear);
      open &= ~shut;
      if (__builtin_reduce_or(open) == 0) { reference = node.subtree_end; continue; }
    }
    const bool partly = catseye && some(open & ~clear);
    const metal::uint2 extent = metal::uint2(node.bounds.zw) - metal::uint2(node.bounds.xy);
    const uint side = extent.x;
    const F middle_x = 0.5f * (low_x + high_x), middle_y = 0.5f * (low_y + high_y);
    const auto add_node = [&](I mask, float area, const Weights<C> &w) {
      for (int c = 0; c < C; c++) {
        premul[c] += keep(mask, node.occupied_area * inverse * w.c[c]);
        valid[c] += keep(mask, area * inverse * w.c[c]);
      }
    };
    if (groups.enabled && extent.x == extent.y && side <= (1u << GROUP_LEVELS) && metal::popcount(side) == 1u) {
      const F far_x = metal::max(metal::abs(lo_x), metal::abs(hi_x)) * circle.x, far_y = metal::max(metal::abs(lo_y), metal::abs(hi_y)) * circle.y;
      I grouped = open & clear & (radius > 0.5f) & (far_x * far_x + far_y * far_y < inner2);
      if (side > 1u && __builtin_reduce_or(grouped) != 0) {
        const Size &size = size_of(side);
        const metal::float2 plain_center = 0.5f * metal::cv<metal::float2>(metal::uint2(node.bounds.xy) + metal::uint2(node.bounds.zw) - 1u);
        F offset_x = middle_x - tile_center.x, offset_y = middle_y - tile_center.y, half_diagonal = 0.7071068f * (float(side) - 1.0f) * metal::sqrt(0.5f * metal::dot(circle, circle)), deviation;
        I bounded = size.bounded;
        if (warped) {
          const metal::float2 moved = astigmatic_move(tile_center, plain_center - tile_center, lens);
          offset_x = (offset_x + moved.x) * circle.x; offset_y = (offset_y + moved.y) * circle.y;
          const F wide = hi_x - lo_x, high = hi_y - lo_y; const float less = float(IMAGE_TILE - 1u);
          half_diagonal = 0.5f * length(metal::max(wide - less, F(0.0f)) * circle.x, metal::max(high - less, F(0.0f)) * circle.y);
          bounded = -1; deviation = -1.0f;
          for (int lane = 0; lane < LANES; lane++) if (grouped[lane])
            deviation[lane] = image_weight_deviation(metal::float2{0.5f - offset_x[lane] / diameter[lane], 0.5f - offset_y[lane] / diameter[lane]}, metal::max(wide[lane], high[lane]) + 1.0f - less, 0.0f, texels[lane], groups.last_lod, widest, sharp, IMAGE_TILE, sampler, aperture);
        } else {
          offset_x *= circle.x; offset_y *= circle.y;
          deviation = texel<1>(size.deviation, 0.5f - offset_x / diameter, 0.5f - offset_y / diameter, 0).c[0];
        }
        const float area = float(extent.x * extent.y), spread = warped ? area : metal::sqrt(metal::max(node.occupied_area * (area - node.occupied_area), 0.0f));
        grouped &= bounded & (deviation >= 0.0f) & (deviation * spread <= tolerance);
        if (spherical) grouped &= Lens::even(length(offset_x, offset_y), half_diagonal, radius, bend, metal::min(occupancy_spread(node) + deviation / groups.mean_weight, F(1.0f)));
        if (side != 2u || warped) grouped &= deviation <= GROUP_MAX_DEVIATION * groups.mean_weight;
        if (__builtin_reduce_or(grouped) != 0) {
          F from_x = middle_x - px, from_y = middle_y - py;
          if (warped) { F ox, oy; at_lens.shifted(px, py, plain_center.x - px, plain_center.y - py, ox, oy); from_x += ox; from_y += oy; }
          from_x *= circle.x; from_y *= circle.y;
          const F u = 0.5f - from_x / diameter, v = 0.5f - from_y / diameter, quarter = 0.125f * float(side) / radius, quarter_x = quarter * circle.x, quarter_y = quarter * circle.y;
          const auto at = [&](F x, F y) {
            Weights<C> a = texel<C>(size.first, x, y);
            if (!size.two) return a;
            const Weights<C> b = texel<C>(size.second, x, y);
            for (int k = 0; k < C; k++) a.c[k] = a.c[k] + (b.c[k] - a.c[k]) * size.share;
            return a;
          };
          Weights<C> w;
          if (widest != 1.0f && side > 2u) w = Row(side, radius, aspect, stretch).template mean<C>(u, v, at);
          else if constexpr (C == 4) read_own_quarters(size, u, v, quarter_x, quarter_y, w);
          else {
            const Weights<C> a = at(u + -quarter_x, v + -quarter_y), b = at(u + quarter_x, v + -quarter_y), c = at(u + -quarter_x, v + quarter_y), d = at(u + quarter_x, v + quarter_y);
            for (int k = 0; k < C; k++) w.c[k] = 0.25f * (((a.c[k] + b.c[k]) + c.c[k]) + d.c[k]);
          }
          if (spherical) { const F shape = Lens::mean(length(from_x, from_y), half_diagonal, radius, bend); for (int k = 0; k < C; k++) w.c[k] = w.c[k] * shape; }
          add_node(grouped, area, w);
          open &= ~grouped;
          if (__builtin_reduce_or(open) == 0) { reference = node.subtree_end; continue; }
        }
      }
      // `is_image_edge` of a potential disc: the node first, then each pixel's radius.
      if (is_image_edge(node, reference, true, 1.0e9f, 1.0f, EDGE_MAX_IMAGE_COC_RANGE, lens, near_nodes, far_nodes, topology, sizes)) {
        I edges = open & (radius >= EDGE_MIN_RADIUS_SIDES * float(side) * metal::max(circle.x, circle.y));
        if (partly && (at_lens.doors || !(at_lens.softness >= CATSEYE_EDGE_SOFTNESS))) edges &= clear;
        if ((spherical || warped) && some(edges)) {
          const F phase_x = shift.x * 0.5f * (radius + radius), phase_y = shift.y * 0.5f * (radius + radius);
          add_node(edges, float(extent.x * extent.y), lens_edge<C>(at_lens, edge, px, py, float(node.bounds.x) - px, float(node.bounds.y) - py, phase_x, phase_y, side, radius, radius / walk.scale, bend, partly ? edges & ~clear : I(0)));
          open &= ~edges;
          if (!some(open)) { reference = node.subtree_end; continue; }
        } else if (__builtin_reduce_or(edges) != 0) {
          const float half = 0.5f * float(side - 1u), all = float(side * side);
          const F first_u = 0.5f - ((middle_x - px) - half) * step_x, first_v = 0.5f - ((middle_y - py) - half) * step_y;
          Weights<C> sum;
          for (int k = 0; k < C; k++) sum.c[k] = 0.0f;
          const auto add_samples = [&]<bool SHARP>() { for (uint y = 0; y < side; y++) for (uint x = 0; x < side; x++) {
            F u = first_u - float(x) * step_x, v = first_v - float(y) * step_y, nu = 2.0f * u - 1.0f, nv = 2.0f * v - 1.0f;
            if constexpr (SHARP) {
              const float back = inverse_front ? 1.0f : 0.0f;
              u = (-((float(node.bounds.x + x) - px) * aspect.x) * leaf_u + filter.x * 0.5f - back) / filter.x; nu = (u - 0.5f) * 2.0f;
              v = (-((float(node.bounds.y + y) - py) * aspect.y) * leaf_v + filter.y * 0.5f - back) / filter.y; nv = (v - 0.5f) * 2.0f;
            }
            const F coverage = rim_coverage(length(nu, nv) * radius, radius);
            const I hit = edges & (coverage > 0.0f);
            if (__builtin_reduce_or(hit) == 0) continue;
            Weights<C> w = texel<C>(edge, u, v);
            rim<C>(w, coverage);
            if (partly) {
              const F share = either(clear, F(1.0f), at_lens.opacity(px, py, (float(node.bounds.x) - px) + float(x), (float(node.bounds.y) - py) + float(y), radius / walk.scale));
              for (int k = 0; k < C; k++) w.c[k] = w.c[k] * share;
            }
            for (int k = 0; k < C; k++) sum.c[k] += keep(hit, w.c[k]);
          } };
          sharp ? add_samples.template operator()<true>() : add_samples.template operator()<false>();
          for (int k = 0; k < C; k++) sum.c[k] = sum.c[k] / all;
          add_node(edges, float(extent.x * extent.y), sum);
          open &= ~edges;
          if (__builtin_reduce_or(open) == 0) { reference = node.subtree_end; continue; }
        }
      }
    }
    skip = metal::select(skip, U(node.subtree_end), active & ~open);
    for (uint child = 0; child < 4u; child++) {
      if (!has_leaf(node, child)) continue;
      // `potential_leaf`.
      const metal::uint2 at = leaf_position(node, child);
      F ox = 0.0f, oy = 0.0f;
      if (warped) at_lens.offset(px, py, float(at.x) - px, float(at.y) - py, ox, oy);
      F cu = -((float(at.x) - px + ox) * aspect.x) * leaf_u + filter.x * 0.5f, cv = -((float(at.y) - py + oy) * aspect.y) * leaf_v + filter.y * 0.5f;
      if (inverse_front) { cu -= 1.0f; cv -= 1.0f; }
      const F u = cu / filter.x, v = cv / filter.y, nu = (u - 0.5f) * 2.0f, nv = (v - 0.5f) * 2.0f;
      const F wide = metal::max(metal::abs(radius), F(0.5f)), reach = length(nu, nv) * wide, coverage = rim_coverage(reach, wide);
      const I hit = open & (coverage > 0.0f);
      if (__builtin_reduce_or(hit) == 0) continue;
      const float occupancy = load_leaf_meta(at, true, near_metadata, far_metadata).valid;
      Weights<C> w = texel<C>(leaf, u, v);
      rim<C>(w, coverage);
      if (spherical) {
        const F shape = at_lens.profile(reach, radius);
        for (int k = 0; k < C; k++) w.c[k] = w.c[k] * shape;
      }
      F share;
      if (partly) share = either(clear, F(1.0f), at_lens.opacity(px, py, float(at.x) - px, float(at.y) - py, blur));
      for (int c = 0; c < C; c++) {
        F weight = keep(hit, w.c[c]) / leaf_area;
        if (partly) weight = weight * share;
        premul[c] += weight * occupancy; valid[c] += weight;
      }
    }
    reference++;
  }
  for (int c = 0; c < C; c++) {
    walk.potential_premul[channel][c][n] = metal::select(premul[c], metal::max(whole[c] - (valid[c] - premul[c]), F(0.0f)), searches);
    walk.potential_valid[channel][c][n] = metal::select(valid[c], whole[c], searches);
  }
}

// The walk of the tile at `tile`, if it was made.
inline TileWalk *find_walk(metal::uint2 tile, bool near_tree, bool hidden, float scale) {
  Packet &p = packet;
  for (int k = 0; k < p.made; k++) {
    TileWalk &w = p.walks[k];
    if (w.near_tree == near_tree && w.hidden == hidden && w.scale == scale && w.tile.x == tile.x && w.tile.y == tile.y) return &w;
  }
  return nullptr;
}

// The walk of the disc of each pixel of the packet in the tile of `destination`; with HIDDEN, of what their `occlusions` hide.
template <bool HIDDEN, class Nodes, class Topology>
TileWalk &tile_walk(metal::uint2 destination, float sign_value, bool near_tree, float scale, constant AdaptiveGatherSettings &settings, metal::sampler sampler,
                    const metal::Image *color, const metal::Image *metadata, constant ConvolveSettings &lens, const Nodes &near_nodes, const Nodes &far_nodes,
                    metal::texture2d_array<float> aperture, const Topology &topology, constant _mslBufferSizes &sizes, const Occlusion *occlusions) {
  Packet &p = packet;
  const metal::uint2 tile = destination / IMAGE_TILE * IMAGE_TILE;
  if (TileWalk *const known = find_walk(tile, near_tree, HIDDEN, scale)) return *known;
  // The far gather leaves its bins for the hidden sources.
  if (HIDDEN && veiled_turn == p.turn && !find_walk(tile, near_tree, false, scale))
    tile_walk<false>(destination, sign_value, near_tree, scale, settings, sampler, color, metadata, lens, near_nodes, far_nodes, aperture, topology, sizes, nullptr);
  // A few apertures need more walks than there is room for: start over with the oldest gone.
  if (p.made == 8) p.made = 0;
  TileWalk *const walk = &p.walks[p.made++];
  walk->tile = tile; walk->near_tree = near_tree; walk->hidden = HIDDEN; walk->scale = scale; memset(walk->has_potential, 0, sizeof walk->has_potential); memset(walk->coma_made, 0, sizeof walk->coma_made);
  Veil veils[HIDDEN ? VECTORS : 1]; U skips[HIDDEN ? VECTORS : 1];
  if constexpr (HIDDEN) for (int n = 0; n < VECTORS; n++) skips[n] = ~0u;
  int count = 0;
  for (int k = 0; k < p.count; k++) {
    if (p.at[k].x / IMAGE_TILE * IMAGE_TILE != tile.x || p.at[k].y / IMAGE_TILE * IMAGE_TILE != tile.y) continue;
    if constexpr (HIDDEN) if (veils[count / LANES].set(count % LANES, occlusions[k])) skips[count / LANES][count % LANES] = 0u;
    p.place[k] = count; walk->px[count / LANES][count % LANES] = float(p.at[k].x); walk->py[count / LANES][count % LANES] = float(p.at[k].y); count++;
  }
  const int vectors = (count + LANES - 1) / LANES;
  if constexpr (HIDDEN) for (int n = 0; n < vectors; n++) veils[n].finish();
  for (int k = count; k < vectors * LANES; k++) { walk->px[k / LANES][k % LANES] = walk->px[0][0]; walk->py[k / LANES][k % LANES] = walk->py[0][0]; }
  walk->count = count;
  // Spherical aberration keeps a walk for each of the two, as in fused_lens_packets.h.
  if constexpr (!HIDDEN) if (!near_tree && !ECLIPSED && !has_spherical(lens) && veiled_turn == p.turn && rising_sums(far_nodes, BYTES_near_nodes(sizes), BYTES_far_nodes(sizes), tree_length(topology, sizes))) {
    FusedImage *own = &fused_images[0];
    for (FusedImage &free : fused_images) if (free.turn != p.turn) { own = &free; break; }
    own->turn = p.turn; own->tile = tile; own->scale = scale; memset(own->bins, 0, sizeof(ImageBins) * vectors);
    const bool monochrome = (lens_flags(lens) & GLOBAL_MONOCHROME_APERTURE) != 0u;
    const auto go = [&]<int C, Effects EFFECTS>() { run<C, EFFECTS, false, true, true>(*walk, walk->px, walk->py, vectors, sign_value, settings, lens, sampler, color, metadata, near_nodes, far_nodes, aperture, topology, sizes, veils, skips, own->bins); };
    if (has_coma(lens)) coma_walk(*walk, sign_value, lens, aperture, go, [&] { for (int n = 0; n < vectors; n++) own->bins[n].share_first(); });
    else if (has_only_catseye(lens)) monochrome ? go.template operator()<1, CATSEYE_ONLY>() : go.template operator()<4, CATSEYE_ONLY>();
    else if (has_spherical(lens) || has_astigmatism(lens) || has_barndoors(lens)) monochrome ? go.template operator()<1, ANY>() : go.template operator()<4, ANY>();
    else monochrome ? go.template operator()<1, PLAIN>() : go.template operator()<4, PLAIN>();
    for (int n = 0; n < vectors; n++) for (int c = 0; c < 4; c++) {
      F premul = 0.0f, valid = 0.0f;
      for (uint bin = 0; bin < FAR_FILL_BINS; bin++) { premul += own->bins[n].premul[bin][c]; valid += own->bins[n].valid[bin][c]; }
      // The far gather only asks whether there was any source.
      walk->premul[c][n] = premul; walk->valid[c][n] = walk->presence[c][n] = valid;
    }
    return *walk;
  }
  // What is hidden, from the bins of the gather.
  if constexpr (HIDDEN) if (const FusedImage *const own = find_fused(tile, scale)) {
    walk->channels = (lens_flags(lens) & GLOBAL_MONOCHROME_APERTURE) != 0u ? 1 : 4;
    for (int n = 0; n < vectors; n++) {
      F part[FAR_FILL_BINS];
      for (uint bin = 0; bin < FAR_FILL_BINS; bin++) part[bin] = keep(skips[n] == 0u, veils[n].at[bin]);
      for (int c = 0; c < 4; c++) {
        F premul = 0.0f, valid = 0.0f;
        for (uint bin = 0; bin < FAR_FILL_BINS; bin++) { premul += own->bins[n].premul[bin][c] * part[bin]; valid += own->bins[n].valid[bin][c] * part[bin]; }
        walk->premul[c][n] = premul; walk->valid[c][n] = walk->presence[c][n] = valid;
      }
    }
    return *walk;
  }
  const bool monochrome = (lens_flags(lens) & GLOBAL_MONOCHROME_APERTURE) != 0u;
  const auto go = [&]<int C, Effects EFFECTS>() { run<C, EFFECTS, HIDDEN>(*walk, walk->px, walk->py, vectors, sign_value, settings, lens, sampler, color, metadata, near_nodes, far_nodes, aperture, topology, sizes, veils, skips); };
  if (has_coma(lens)) coma_walk(*walk, sign_value, lens, aperture, go, [&] {
    walk->channels = 4;
    for (int c = 1; c < 4; c++) for (int n = 0; n < vectors; n++) { walk->valid[c][n] = walk->valid[0][n]; walk->presence[c][n] = walk->presence[0][n]; }
  });
  else if (has_only_catseye(lens)) monochrome ? go.template operator()<1, CATSEYE_ONLY>() : go.template operator()<4, CATSEYE_ONLY>();
  else if (has_spherical(lens) || has_astigmatism(lens) || has_barndoors(lens)) monochrome ? go.template operator()<1, ANY>() : go.template operator()<4, ANY>();
  else monochrome ? go.template operator()<1, PLAIN>() : go.template operator()<4, PLAIN>();
  return *walk;
}
} // namespace packets

// `image_tree`, for all pixels of the packet in the tile of `destination` when it is in it.
template <class Nodes, class Topology>
LensIntegral image_tree(metal::uint2 destination, float sign_value, bool near_tree, float potential_radius, float scale, uint mask,
                        constant AdaptiveGatherSettings &settings, metal::sampler linear_sampler, metal::texture2d<float> near_color, metal::texture2d<float> far_color,
                        metal::texture2d<float> near_metadata, metal::texture2d<float> far_metadata, constant ConvolveSettings &lens, const Nodes &near_nodes,
                        const Nodes &far_nodes, metal::texture2d_array<float> aperture, const Topology &topology, constant _mslBufferSizes &sizes) {
  using namespace packets;
  Packet &p = packet;
  const metal::Image *const metadata = near_tree ? near_metadata.i : far_metadata.i, *const color = near_tree ? near_color.i : far_color.i;
  int lane = 0;
  while (lane < p.count && !(p.at[lane].x == destination.x && p.at[lane].y == destination.y)) lane++;
  // Placeholders are smaller than the frame. They read as zero, which only the checked reads of the shader do.
  const bool whole = metadata->mw[0] == int(settings.frame.x) && metadata->mh[0] == int(settings.frame.y) && color->mw[0] == metadata->mw[0] && color->mh[0] == metadata->mh[0];
  if (lane < p.count && whole && near_tree == (sign_value > 0.0f)) {
    const metal::uint2 tile = destination / IMAGE_TILE * IMAGE_TILE;
    const bool potential = potential_radius > 0.5f, monochrome = (lens_flags(lens) & GLOBAL_MONOCHROME_APERTURE) != 0u;
    TileWalk *walk = find_walk(tile, near_tree, false, scale);
    if (!walk && !potential) walk = &tile_walk<false>(destination, sign_value, near_tree, scale, settings, linear_sampler, color, metadata, lens, near_nodes, far_nodes, aperture, topology, sizes, nullptr);
    const int n = p.place[lane] / LANES, k = p.place[lane] % LANES;
    // The gather asks for the potential disc of the largest front CoC that the near walk found.
    const int channel = monochrome ? 0 : metal::min(int(metal::ctz(mask)), 3);
    if (walk && potential && has_coma(lens) && walk->presence[channel][n][k] == potential_radius) {
      const int own = p.place[lane], most = monochrome ? 1 : 4;
      if (!(walk->coma_made[channel] >> own & 1u)) {
        // All pixels with a front, by its blur. Where another channel has the same one, its disc is known.
        const auto &presence = walk->presence; const auto blur_of = [&](int c, int v) { return presence[c][v / LANES][v % LANES]; };
        int places[MOST], count = 0;
        for (int v = 0; v < walk->count; v++) {
          if (!(blur_of(channel, v) > 0.5f)) continue;
          int same = 0;
          while (same < most && !((walk->coma_made[same] >> v & 1u) && blur_of(same, v) == blur_of(channel, v))) same++;
          walk->coma_made[channel] |= uint64_t(1) << v;
          if (same == most) { places[count++] = v; continue; }
          for (int c = 0; c < most; c++) {
            walk->potential_premul[channel][c][v / LANES][v % LANES] = walk->potential_premul[same][c][v / LANES][v % LANES];
            walk->potential_valid[channel][c][v / LANES][v % LANES] = walk->potential_valid[same][c][v / LANES][v % LANES];
          }
        }
        if (count > 0) {
          std::sort(places, places + count, [&](int a, int b) { return blur_of(channel, a) < blur_of(channel, b); });
          F px[VECTORS], py[VECTORS], blur[VECTORS], premul[4][VECTORS], valid[4][VECTORS];
          for (int k = 0; k < (count + LANES - 1) / LANES * LANES; k++) {
            const int v = places[k < count ? k : 0];
            px[k / LANES][k % LANES] = walk->px[v / LANES][v % LANES]; py[k / LANES][k % LANES] = walk->py[v / LANES][v % LANES]; blur[k / LANES][k % LANES] = blur_of(channel, v);
          }
          const bool single = coma_reads_alpha(scale, 1.0f, lens, aperture);
          const auto go = [&]<int C>() { run_coma_potential<C>(tile, scale, px, py, blur, count, premul, valid, settings, lens, near_metadata, far_metadata, near_nodes, far_nodes, aperture, topology, sizes); };
          single ? go.template operator()<1>() : go.template operator()<4>();
          for (int k = 0; k < count; k++) for (int c = 0; c < most; c++) {
            const int v = places[k], from = single ? 0 : c;
            walk->potential_premul[channel][c][v / LANES][v % LANES] = premul[from][k / LANES][k % LANES];
            walk->potential_valid[channel][c][v / LANES][v % LANES] = valid[from][k / LANES][k % LANES];
          }
        }
      }
    } else if (walk && potential && !has_coma(lens) && walk->presence[channel][n][k] == potential_radius) {
      for (int v = 0; !walk->has_potential[channel] && v * LANES < walk->count; v++) {
        U skip = 0u; F radius = walk->presence[channel][v];
        for (int l = 0; l < LANES; l++) if (v * LANES + l >= walk->count || !(radius[l] > 0.5f)) { skip[l] = ~0u; radius[l] = 1.0f; }
        if (__builtin_reduce_min(skip) == ~0u) continue;
        const auto go = [&]<int C, Effects EFFECTS>() { run_potential<C, EFFECTS>(*walk, v, channel, skip, radius, settings, lens, linear_sampler, near_color, far_color, near_metadata, far_metadata, near_nodes, far_nodes, aperture, topology, sizes); };
        if (has_only_catseye(lens)) monochrome ? go.template operator()<1, CATSEYE_ONLY>() : go.template operator()<4, CATSEYE_ONLY>();
        else if (has_spherical(lens) || has_astigmatism(lens) || has_barndoors(lens)) monochrome ? go.template operator()<1, ANY>() : go.template operator()<4, ANY>();
        else monochrome ? go.template operator()<1, PLAIN>() : go.template operator()<4, PLAIN>();
      }
      walk->has_potential[channel] = true;
    } else if (potential) walk = nullptr;
    if (walk) {
      const auto &premul = potential ? walk->potential_premul[channel] : walk->premul, &valid = potential ? walk->potential_valid[channel] : walk->valid;
      LensIntegral result{metal::float4(0.0f), metal::float4(0.0f), metal::float4(0.0f)};
      for (int c = 0; c < 4; c++) {
        if ((mask & (1u << c)) == 0u) continue;
        const int w = walk->channels == 1 ? 0 : c;
        result.premul[c] = premul[potential ? w : c][n][k]; result.valid[c] = valid[w][n][k];
        if (!potential) result.presence[c] = walk->presence[w][n][k];
      }
      return result;
    }
  }
  return image_tree_one(destination, sign_value, near_tree, potential_radius, scale, mask, settings, linear_sampler, near_color, far_color, near_metadata, far_metadata,
                        lens, near_nodes, far_nodes, aperture, topology, sizes);
}

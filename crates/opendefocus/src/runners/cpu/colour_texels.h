// Reads of a coloured aperture for sixteen pixels at once: `texel` and the node weights of image_packets.h, which includes
// this, for all four channels.
//
// The channels of a texel lie next to each other, so each pixel blends whole texels, and the sixteen are turned into
// channels only once everything that a source or a node reads is blended: both mips, and the four quarters of a node.
// One place per pixel is enough to find its texels: at the edge of the picture the share of the neighbour is zero, so
// what lies there does not count. device.rs keeps room behind the last texel for it.
namespace packets {
using Texel = metal::float4;
// What each of sixteen pixels read.
struct Texels { Texel of[LANES]; };

// `first + (second - first) * share`, with one rounding instead of two.
AI Texel between(Texel first, Texel second, Texel share) { return __builtin_elementwise_fma(second - first, share, first); }
template <int K> AI Texel lane(Texel shares) { return __builtin_shufflevector(shares, shares, K, K, K, K); }
template <int K> AI Texel quad(F v) { return __builtin_shufflevector(v, v, 4 * K, 4 * K + 1, 4 * K + 2, 4 * K + 3); }

// The upper left texel of the four around each pixel's place, and the shares of its neighbours.
struct Places {
  int at[LANES]; F x, y;
  template <class Side, class Stride> AI Places(F u, F v, Side width, Side height, Stride stride) {
    const F across = u * width - 0.5f, down = v * height - 0.5f, left = metal::floor(across), top = metal::floor(down);
    const auto inside = [](F place, Side size) { return metal::min(metal::max(place, F(0.0f)), F(size - 1.0f)); };
    const auto share = [](F place, F whole, Side size) { return keep((whole >= 0.0f) & (whole < size - 1.0f), metal::rint((place - whole) * 256.0f) / 256.0f); };
    const I first = __builtin_convertvector(inside(top, height), I) * stride + __builtin_convertvector(inside(left, width), I);
    memcpy(at, &first, sizeof at); x = share(across, left, width); y = share(down, top, height);
  }
};
AI Texel blend_four(const Texel *own, int stride, Texel x, Texel y) {
  return between(between(own[0], own[1], x), between(own[stride], own[stride + 1], x), y);
}

// Calls `write(pixel, texel)` with what each pixel reads at `u`, `v` of `first`, or of the blend with `second`.
template <bool TWO, class Write> AI void each_texel(const Mip &first, const Mip &second, float share, F u, F v, const Write &write) {
  const Places a(u, v, float(first.width), float(first.height), first.width);
  const auto four = [&]<int Q>(const Places *b) {
    const Texel ax = quad<Q>(a.x), ay = quad<Q>(a.y); Texel bx, by;
    if constexpr (TWO) { bx = quad<Q>(b->x); by = quad<Q>(b->y); }
    const auto one = [&]<int K>() {
      constexpr int k = 4 * Q + K;
      Texel own = blend_four(first.base + a.at[k], first.width, lane<K>(ax), lane<K>(ay));
      if constexpr (TWO) own = between(own, blend_four(second.base + b->at[k], second.width, lane<K>(bx), lane<K>(by)), Texel(share));
      write(k, own);
    };
    one.template operator()<0>(); one.template operator()<1>(); one.template operator()<2>(); one.template operator()<3>();
  };
  const auto all = [&](const Places *b) { four.template operator()<0>(b); four.template operator()<1>(b); four.template operator()<2>(b); four.template operator()<3>(b); };
  if constexpr (TWO) { const Places b(u, v, float(second.width), float(second.height), second.width); all(&b); }
  else all(nullptr);
}

// The channels of `from`, each times `part`.
AI void turned(const Texels &from, float part, Weights<4> &result) {
  Texel to[4][LANES / 4];
  for (int q = 0; q < LANES / 4; q++) {
    const Texel *const m = from.of + 4 * q;
    const Texel xy0 = __builtin_shufflevector(m[0], m[1], 0, 4, 1, 5), xy1 = __builtin_shufflevector(m[2], m[3], 0, 4, 1, 5);
    const Texel zw0 = __builtin_shufflevector(m[0], m[1], 2, 6, 3, 7), zw1 = __builtin_shufflevector(m[2], m[3], 2, 6, 3, 7);
    to[0][q] = __builtin_shufflevector(xy0, xy1, 0, 1, 4, 5); to[1][q] = __builtin_shufflevector(xy0, xy1, 2, 3, 6, 7);
    to[2][q] = __builtin_shufflevector(zw0, zw1, 0, 1, 4, 5); to[3][q] = __builtin_shufflevector(zw0, zw1, 2, 3, 6, 7);
  }
  for (int c = 0; c < 4; c++) { F own; memcpy(&own, to[c], sizeof own); result.c[c] = part == 1.0f ? own : own * part; }
}

// What each pixel reads at one place. A call, because there are many and each is long.
__attribute__((noinline)) void read_colour(const Mip *mips, float share, const F &u, const F &v, Weights<4> &result) {
  Texels own; const auto write = [&](int k, Texel texel) { own.of[k] = texel; };
  if (share != 0.0f) each_texel<true>(mips[0], mips[1], share, u, v, write); else each_texel<false>(mips[0], mips[0], 0.0f, u, v, write);
  turned(own, 1.0f, result);
}
// The mean of the four places `x`, `y` to each side of `u`, `v`.
__attribute__((noinline)) void read_quarters(const Mip &first, const Mip &second, float share, const F &u, const F &v, float x, float y, Weights<4> &result) {
  Texels sum;
  const auto all = [&]<bool TWO>() {
    each_texel<TWO>(first, second, share, u + -x, v + -y, [&](int k, Texel texel) { sum.of[k] = texel; });
    const auto add = [&](int k, Texel texel) { sum.of[k] += texel; };
    each_texel<TWO>(first, second, share, u + x, v + -y, add); each_texel<TWO>(first, second, share, u + -x, v + y, add); each_texel<TWO>(first, second, share, u + x, v + y, add);
  };
  share != 0.0f ? all.template operator()<true>() : all.template operator()<false>();
  turned(sum, 0.25f, result);
}

// The same for pixels that each have mips of their own, `Apertures`.
template <class Mips> AI void each_own_texel(const Mips &mip, F u, F v, Texels &result) {
  const I stride = __builtin_convertvector(mip.width, I);
  const Places a(u, v, mip.width, mip.height, stride);
  const auto four = [&]<int Q>() {
    const Texel x = quad<Q>(a.x), y = quad<Q>(a.y);
    const auto one = [&]<int K>() { constexpr int k = 4 * Q + K; result.of[k] = blend_four(mip.base[k] + a.at[k], stride[k], lane<K>(x), lane<K>(y)); };
    one.template operator()<0>(); one.template operator()<1>(); one.template operator()<2>(); one.template operator()<3>();
  };
  four.template operator()<0>(); four.template operator()<1>(); four.template operator()<2>(); four.template operator()<3>();
}
template <class Own> AI void read_own(const Own &aperture, F u, F v, Texels &result) {
  each_own_texel(aperture.mips[0], u, v, result);
  if (!aperture.blended) return;
  Texels second; each_own_texel(aperture.mips[1], u, v, second);
  for (int k = 0; k < LANES; k++) result.of[k] = between(result.of[k], second.of[k], Texel(aperture.blend[k]));
}
template <class Own> __attribute__((noinline)) void read_own_colour(const Own &aperture, const F &u, const F &v, Weights<4> &result) {
  Texels own; read_own(aperture, u, v, own); turned(own, 1.0f, result);
}
// `read_quarters` for them, with the pixels of `size` blended between two squares when it has `two`.
template <class Size> __attribute__((noinline)) void read_own_quarters(const Size &size, const F &u, const F &v, const F &x, const F &y, Weights<4> &result) {
  Texels sum, own, second;
  for (int q = 0; q < 4; q++) {
    const F at_u = q & 1 ? u + x : u + -x, at_v = q & 2 ? v + y : v + -y;
    read_own(size.first, at_u, at_v, own);
    if (size.two) { read_own(size.second, at_u, at_v, second); for (int k = 0; k < LANES; k++) own.of[k] = between(own.of[k], second.of[k], Texel(size.share[k])); }
    for (int k = 0; k < LANES; k++) sum.of[k] = q == 0 ? own.of[k] : sum.of[k] + own.of[k];
  }
  turned(sum, 0.25f, result);
}
} // namespace packets

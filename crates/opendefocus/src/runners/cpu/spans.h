// Row spans: the blur of discs with lens effects the other way round. The walks ask at every pixel which sources reach it;
// here every source writes its own shape once, and the cost hardely depends on which lens effects are on.
//
// On one row of the picture the shape of a source is a short run with a few bends: the two rims, some rings of the
// spherical profile, the cut of the cat's eye and the barn doors. Only the changes of slope at the bends are written, each
// shared by the two pixels around it. Two running sums along the row then turn the bends of all sources into their picture.
// They run in double precision, as they add up over the whole row. A small disc is written pixel by pixel instead.
//
// The sources go into the bins of FAR_FILL_BINS by their CoC, as `far_bins_add` and `near_bins_add` do, so the sums say what
// the walks FAR, HIDDEN, NEAR and BINNED of channel_packets.h say. They are put where those walks leave their results, and
// everything after that is the code of the shader. A band is one row of workgroups. build.rs includes this after the packets.
namespace spans {
using packets::Lens; using packets::BinPlace;
constexpr int ROWS = 8, BINS = int(FAR_FILL_BINS), RINGS = 11, MOST_KNOTS = 64;
// Shares of the radius at which the spherical profile bends. One that is brighter in the middle bends most there, and one that
// is brighter at the rim just inside of it, so much with a strong aberration that it needs more rings.
struct Rings {
  int count; float at[RINGS + 1];
  static const Rings &of(float k);
};
constexpr Rings BRIGHT_MIDDLE = {7, {0.0f, 0.074f, 0.156f, 0.262f, 0.493f, 0.656f, 0.819f, 1.0f}}, BRIGHT_RIM = {6, {0.0f, 0.4f, 0.65f, 0.81f, 0.91f, 0.97f, 1.0f}},
  SHARP_RIM = {11, {0.0f, 0.4f, 0.65f, 0.81f, 0.9f, 0.947f, 0.969f, 0.981f, 0.989f, 0.994f, 0.9975f, 1.0f}};
constexpr float SHARP_RIM_FROM = -0.0755f;
inline const Rings &Rings::of(float k) { return k > 0.0f ? BRIGHT_MIDDLE : k > SHARP_RIM_FROM ? BRIGHT_RIM : SHARP_RIM; }
// The values at the rings, and behind them what is left of the light in the middle of the rim's fade.
constexpr int IN_FADE = RINGS + 1, VALUES = RINGS + 2;
// Radius from which a disc is written as spans. Smaller ones have no more than sixteen pixels in a row.
constexpr float SMALL = 24.0f, SMALL_MERGED = 30.0f, SMALL_SHARP = 100.0f, SHARP = 2.0f, BALANCE_FROM = 7.5f;
// Weight below which there is no source: a source weighs its validity over the square of its radius.
constexpr float NOTHING = 1.0e-9f;
typedef double D4 __attribute__((ext_vector_type(4)));
// Red, green, blue and alpha of a bin at a pixel, and then the weights of up to three radii and the part of the lens that
// the sources fill.
struct Texel { F4 colour, weight; };
// Sources lie between two bins, and both get a part. A stream holds two values of the sources between the bins b and b + 1:
// their parts for b, and then those for b + 1. So one write of four numbers serves both bins.
constexpr int MOST_STREAMS = 5, GAPS = BINS - 1;

struct Range { int low, high; };

struct Band {
  bool on = false;
  int top = 0, rows = 0, width = 0, slots = 0;
  // The weight that belongs to each channel, and where the four colours, the three weights and the fill are: stream and half.
  int slot[4], stream[8], half[8], streams = 0;
  // `calloc` only aligns to 16 bytes on Linux, and a D4 needs 32. `bends_room` is the memory that `bends` lies in.
  D4 *bends = nullptr; F4 *sums = nullptr; void *bends_room = nullptr;
  // What the bends left of the frame have added up to at its first pixel: slope and value.
  D4 start[ROWS][GAPS][MOST_STREAMS][2];
  Range range[ROWS][GAPS];
  size_t room = 0;
  // The largest CoC of the sources that light each pixel, for the weights of each radius: the `presence` of the walks. A
  // run of pixels is two runs of a power of two that overlap, and `finish` hands each of those down to its halves.
  static constexpr int LEVELS = 12;
  float *most = nullptr;
  ~Band() { free(bends_room); free(sums); free(most); }
  AI float *level(int row, int group, int deep) const { return most + ((size_t(row) * 3 + group) * LEVELS + deep) * size_t(width); }
  // The pixels from `from` to `to` of a row are lit by a source of `coc`.
  AI void lit(int row, int group, int from, int to, float coc) {
    from = metal::max(from, 0); to = metal::min(to, width - 1);
    if (from > to) return;
    const int deep = metal::min(31 - __builtin_clz(uint(to - from + 1)), LEVELS - 1);
    float *const own = level(row, group, deep);
    for (int x = from;; x += 1 << deep) {
      if (x + (1 << deep) > to) { x = to - (1 << deep) + 1; own[x] = metal::max(own[x], coc); return; }
      own[x] = metal::max(own[x], coc);
    }
  }
  AI float largest(int x, int y, int group) const { return level(y - top, group, 0)[x]; }

  size_t line(int row, int gap, int stream) const { return ((size_t(row) * GAPS + gap) * MOST_STREAMS + stream) * size_t(width + 1); }
  // Shares the streams out among the groups of channels in `mask`: the colours of a group and then its weight.
  void arrange(const int *mask, int groups) {
    slots = groups; streams = 0; int spare = -1;
    for (int g = 0; g < groups; g++) {
      int used = 0;
      const auto take = [&](int what) { stream[what] = streams + used / 2; half[what] = used % 2; used++; };
      for (int c = 0; c < 4; c++) if (mask[g] >> c & 1) { slot[c] = g; take(c); }
      take(4 + g);
      if (used % 2) spare = streams + used / 2;
      streams += (used + 1) / 2;
    }
    if (spare < 0) { stream[7] = streams++; half[7] = 0; } else { stream[7] = spare; half[7] = 1; }
  }
  void open(int first_row, int row_count, int columns, bool front) {
    if (sums) for (int r = 0; r < ROWS; r++) for (int b = 0; b < GAPS; b++)
      if (range[r][b].low <= range[r][b].high) for (int s = 0; s < MOST_STREAMS; s++) memset((void *)(sums + line(r, b, s) + range[r][b].low), 0, size_t(range[r][b].high - range[r][b].low + 1) * sizeof(F4));
    if (columns != width) {
      free(bends_room); free(sums); free(most); most = nullptr; width = columns; room = size_t(ROWS) * GAPS * MOST_STREAMS * size_t(width + 1);
      bends_room = calloc(room + 1, sizeof(D4)); bends = (D4 *)((uintptr_t(bends_room) + alignof(D4) - 1) & ~uintptr_t(alignof(D4) - 1)); sums = (F4 *)calloc(room, sizeof(F4));
    }
    if (front) {
      const size_t floats = size_t(ROWS) * 3 * LEVELS * size_t(width);
      if (!most) most = (float *)malloc(floats * sizeof(float));
      memset(most, 0, floats * sizeof(float));
    }
    top = first_row; rows = row_count;
    memset((void *)start, 0, sizeof start);
    for (int r = 0; r < ROWS; r++) for (int b = 0; b < GAPS; b++) range[r][b] = {width, -1};
  }
  // All bins of a pixel.
  AI void at(int x, int y, Texel *bins) const {
    memset((void *)bins, 0, BINS * sizeof(Texel));
    for (int b = 0; b < GAPS; b++) {
      const Range own = range[y - top][b];
      if (x < own.low || x > own.high) continue;
      F4 v[MOST_STREAMS];
      for (int s = 0; s < streams; s++) v[s] = sums[line(y - top, b, s) + x];
      for (int side = 0; side < 2; side++) for (int k = 0; k < 4; k++) {
        bins[b + side].colour[k] += v[stream[k]][half[k] + 2 * side];
        if (k < slots || k == 3) bins[b + side].weight[k] += v[stream[4 + k]][half[4 + k] + 2 * side];
      }
    }
    // What is left of the running sums where no source reaches is rounding.
    for (int b = 0; b < BINS; b++) for (int k = 0; k < 4; k++) if (!(bins[b].weight[k] > NOTHING)) bins[b].weight[k] = 0.0f;
  }
  // The sum of all bins of a pixel.
  AI Texel total(int x, int y) const {
    F4 v[MOST_STREAMS] = {}; Texel r{F4(0.0f), F4(0.0f)};
    for (int b = 0; b < GAPS; b++) {
      const Range own = range[y - top][b];
      if (x >= own.low && x <= own.high) for (int s = 0; s < streams; s++) v[s] += sums[line(y - top, b, s) + x];
    }
    for (int k = 0; k < 4; k++) {
      r.colour[k] = v[stream[k]][half[k]] + v[stream[k]][half[k] + 2];
      if (k < slots) r.weight[k] = v[stream[4 + k]][half[4 + k]] + v[stream[4 + k]][half[4 + k] + 2];
      if (!(r.weight[k] > NOTHING)) r.weight[k] = 0.0f;
    }
    return r;
  }

  // The change of slope `by` at `x` of the row, for the `count` streams from `first` on with the parts `one`.
  AI void bend(int row, int gap, double x, double by, int first, int count, const D4 *one) {
    const double f = __builtin_floor(x), t = x - f; const int from = int(f);
    Range &own = range[row][gap];
    if (from >= 0 && from + 1 < width) {
      own.low = metal::min(own.low, from); own.high = metal::max(own.high, from + 1);
      const double here = by * (1.0 - t), after = by * t;
      for (int s = 0; s < count; s++) { D4 *const c = bends + line(row, gap, first + s) + from; c[0] += one[s] * here; c[1] += one[s] * after; }
      return;
    }
    put(row, gap, from, by * (1.0 - t), first, count, one); put(row, gap, from + 1, by * t, first, count, one);
  }
  void put(int row, int gap, int x, double by, int first, int count, const D4 *one) {
    Range &own = range[row][gap];
    if (x >= width) { own.high = width - 1; own.low = metal::min(own.low, width - 1); return; }
    if (x < 0) {
      for (int s = 0; s < count; s++) { start[row][gap][first + s][0] += one[s] * by; start[row][gap][first + s][1] += one[s] * (by * -x); }
      own.low = 0; own.high = metal::max(own.high, 0); return;
    }
    for (int s = 0; s < count; s++) bends[line(row, gap, first + s) + x] += one[s] * by;
    own.low = metal::min(own.low, x); own.high = metal::max(own.high, x);
  }
  // Pixels `from` to `to` of a small disc.
  AI void pixels(int row, int gap, int from, int to, const float *weight, int first, int count, const F4 *one) {
    Range &own = range[row][gap]; own.low = metal::min(own.low, from); own.high = metal::max(own.high, to);
    for (int s = 0; s < count; s++) { F4 *const t = sums + line(row, gap, first + s); for (int x = from; x <= to; x++) t[x] += one[s] * weight[x - from]; }
  }
  // The two running sums.
  void finish(bool front) {
    if (front) for (int r = 0; r < rows; r++) for (int g = 0; g < slots; g++) for (int deep = LEVELS - 1; deep > 0; deep--) {
      const float *const from = level(r, g, deep); float *const to = level(r, g, deep - 1); const int half = 1 << (deep - 1);
      for (int x = 0; x + 2 * half <= width; x++) to[x] = metal::max(to[x], from[x]);
      for (int x = 0; x + 2 * half <= width; x++) to[x + half] = metal::max(to[x + half], from[x]);
    }
    for (int r = 0; r < rows; r++) for (int b = 0; b < GAPS; b++) for (int s = 0; s < streams; s++) {
      const Range own = range[r][b]; D4 slope = start[r][b][s][0], value = start[r][b][s][1];
      D4 *const c = bends + line(r, b, s); F4 *const t = sums + line(r, b, s);
      // `value` is what the bends before a pixel add up to there; the bend at the pixel only counts from the next one on.
      for (int x = own.low; x <= own.high; x++) {
        t[x] += __builtin_convertvector(value, F4);
        slope += c[x]; value += slope; c[x] = D4(0.0);
      }
    }
  }
};
static thread_local Band band;

// A line with bends: the places, in pixels from the source, and the values there. It is zero outside.
struct Line {
  float x[MOST_KNOTS], v[MOST_KNOTS]; int count = 0;
  AI void add(float at, float value) { x[count] = at; v[count++] = value; }
  // This line times `by`.
  void times(const Line &by) {
    Line r; int i = 0, k = 0;
    const auto own = [](const Line &l, int next, float at) {
      if (next == 0 || next == l.count) return next == 0 && l.x[0] == at ? l.v[0] : (next == l.count && l.x[l.count - 1] == at ? l.v[l.count - 1] : 0.0f);
      const float wide = l.x[next] - l.x[next - 1];
      return wide > 0.0f ? l.v[next - 1] + (l.v[next] - l.v[next - 1]) * ((at - l.x[next - 1]) / wide) : l.v[next];
    };
    const float low = metal::max(x[0], by.x[0]), high = metal::min(x[count - 1], by.x[by.count - 1]);
    if (!(low < high)) { count = 0; return; }
    while (i < count && x[i] < low) i++;
    while (k < by.count && by.x[k] < low) k++;
    while (r.count < MOST_KNOTS - 1) {
      const float a = i < count ? x[i] : 3.0e38f, b = k < by.count ? by.x[k] : 3.0e38f, at = metal::min(a, b);
      if (at > high) break;
      r.add(at, own(*this, i, at) * own(by, k, at));
      if (a == at) i++;
      if (b == at) k++;
    }
    if (r.count < 2) { count = 0; return; }
    *this = r;
  }
  // The smaller of this line and of `by` times the line with the values `full` at the same places.
  void least(const Line &by, const float *full) {
    Line other; other.count = count; memcpy(other.x, x, size_t(count) * sizeof(float)); memcpy(other.v, full, size_t(count) * sizeof(float));
    Line one = by; for (int i = 0; i < one.count; i++) one.v[i] = 1.0f;
    other.times(by); times(one);
    if (!count || !other.count) { count = 0; return; }
    // Both have the same places now.
    Line r;
    for (int i = 0; i < count && r.count < MOST_KNOTS - 2; i++) {
      const float now = v[i] - other.v[i];
      if (i) {
        const float before = v[i - 1] - other.v[i - 1];
        if ((before < 0.0f) != (now < 0.0f) && before != 0.0f && now != 0.0f) { const float t = before / (before - now); r.add(x[i - 1] + (x[i] - x[i - 1]) * t, v[i - 1] + (v[i] - v[i - 1]) * t); }
      }
      r.add(x[i], metal::min(v[i], other.v[i]));
    }
    *this = r;
  }
};

// What the sources of one side of the focus share.
struct Side {
  Lens lens; int groups = 0; float size[3], turn[3]; metal::float2 phase[3]; int mask[3] = {0, 0, 0}; bool same = true;
  float stretch = 1.0f, largest = 1.0f, biggest = 1.0f, smallest = 1.0f, ring[2][VALUES];
  Side(float sign, constant AdaptiveGatherSettings &settings, constant ConvolveSettings &l) : lens(sign, settings, l) {
    const metal::float4 scales = axial_radii(sign, l) * sign;
    for (int c = 0; c < 4; c++) {
      int g = 0;
      while (g < groups && size[g] * (turn[g] * sign) != scales[c]) g++;
      if (g == groups) { size[g] = metal::abs(scales[c]); turn[g] = sign * scales[c] > 0.0f ? 1.0f : -1.0f; phase[g] = disc_phase(turn[g], settings, l); groups++; }
      mask[g] |= 1 << c;
    }
    for (int g = 0; g < groups; g++) { biggest = metal::max(biggest, size[g]); smallest = metal::min(smallest, size[g]); }
    for (int g = 0; g < groups; g++) largest = metal::max(largest, size[g] * (1.0f + metal::max(metal::abs(phase[g].x), metal::abs(phase[g].y))));
    if (lens.warped) {
      const metal::float2 low = lens.region - lens.center, high = low + metal::float2{float(settings.frame.x), float(settings.frame.y)};
      float a = metal::max(metal::abs(low.x), metal::abs(high.x)) / lens.normalizer.x, b = metal::max(metal::abs(low.y), metal::abs(high.y)) / lens.normalizer.y;
      if (lens.warp_exponent != 1.0f) { a = powf(a, lens.warp_exponent); b = powf(b, lens.warp_exponent); }
      stretch = 1.0f / metal::max(1.0f - lens.warp * sqrtf(a * a + b * b), 0.1f);
    }
    stretch /= metal::min(lens.sx, lens.sy);
    // The profile at the rings for the discs whose curve has its full strength.
    for (int s = 0; s < 2; s++) fit(lens.strength * (s ? 1.0f : -1.0f), ring[s]);
  }
  // The values at the rings for which straight lines between them hold as much light as the curved profile does.
  static void fit(float k, float *value) {
    const Rings &rings = Rings::of(k); const int count = rings.count; float at[RINGS + 1], more[RINGS];
    for (int j = 0; j <= count; j++) at[j] = profile(rings.at[j], k);
    for (int j = 0; j < count; j++) more[j] = (2.0f * profile(0.5f * (rings.at[j] + rings.at[j + 1]), k) - at[j] - at[j + 1]) * (1.0f / 3.0f);
    for (int j = 0; j <= count; j++) value[j] = at[j] + (j == 0 ? more[0] : j == count ? more[count - 1] : 0.5f * (more[j - 1] + more[j]));
  }
  static float profile(float u, float k) {
    if (k == 0.0f) return 1.0f;
    const float t = metal::min(metal::max(u, 0.0f), 1.0f), c = 1.0f + 2.0f * k;
    const float guess = 2.0f + t + 2.5f * k * t * (1.0f - t * t), rim = 1.0f + 6.0f * k, rest = c * (1.0f - t);
    const float first = 1.0f - 2.0f * rest / (rim + sqrtf(rim * rim - 8.0f * k * guess * rest)), f2 = first * first;
    const float rho = first - (first * (1.0f + 2.0f * k * f2) - t * c) / (1.0f + 6.0f * k * f2), rho2 = rho * rho;
    return c * c / ((1.0f + 2.0f * k * rho2) * (1.0f + 6.0f * k * rho2));
  }
  float k(float radius, float side) const {
    if (!lens.spherical) return 0.0f;
    const float t = metal::min(metal::max((radius * lens.size_scale - SPHERICAL_FADE_FROM) / (SPHERICAL_FADE_TO - SPHERICAL_FADE_FROM), 0.0f), 1.0f);
    return lens.strength * side * t * t * (3.0f - 2.0f * t);
  }
};

// The shape of one source, by the distance (ex, ey) from the source to the pixel that it lights.
struct Shape {
  const Side &side; const Lens &lens; float coc;
  // Pixels over which the rims fade: one, or more for a source of many pixels, whose light spreads by `v11` to `v22` on the
  // lens and by `e11` to `e22` before the astigmatism, see `Source`.
  float soft; bool many = false; float base = 1.0f, v11 = 0.0f, v12 = 0.0f, v22 = 0.0f, e11 = 0.0f, e12 = 0.0f, e22 = 0.0f, door_soft_x = 1.0f, door_soft_y = 1.0f;
  // A place on the lens is this matrix times the distance; a, b, c are its products.
  float m11, m12, m21, m22, a, b, c, tall;
  // The cat's eye: its middle, its radius, and the distances between which it closes. A cut narrower than half of `soft` is made
  // that wide around its own middle. No wider: along most of the lens the two rims nearly coincide, and there two wide fades
  // times each other hold less light than a wide one and a sharp one.
  bool eye = false, eye_hard = true, doors = false; float eye_x, eye_y, eye_r, eye_in, eye_out, eye_soft = 1.0f, eye_mid, eye_wide;
  // The barn doors: the edge at the source, the way to the closed side, zero where a door is open.
  float door_x, door_y, toward_x = 0.0f, toward_y = 0.0f;
  float radius[3], share[3], curve[3], at_x[3], at_y[3];

  Shape(const Side &s, const Source &from) : Shape(s, from.x, from.y, from.coc) {
    if (from.base == 1.0f && from.xx + from.yy == 0.0f) return;
    many = true; soft = from.soft; base = from.base;
    e11 = lens.sx * lens.sx * from.xx; e12 = lens.sx * lens.sy * from.xy; e22 = lens.sy * lens.sy * from.yy;
    v11 = m11 * m11 * from.xx + 2.0f * m11 * m12 * from.xy + m12 * m12 * from.yy; v22 = m21 * m21 * from.xx + 2.0f * m21 * m22 * from.xy + m22 * m22 * from.yy;
    v12 = m11 * m21 * from.xx + (m11 * m22 + m12 * m21) * from.xy + m12 * m22 * from.yy;
    door_soft_x = sqrtf(base + from.xx); door_soft_y = sqrtf(base + from.yy);
  }
  Shape(const Side &s, float px, float py, float own_coc) : side(s), lens(s.lens), coc(own_coc), soft(1.0f) {
    const Lens &l = lens;
    const float fx = l.region.x + px - l.center.x, fy = l.region.y + py - l.center.y;
    m11 = l.sx; m22 = l.sy; m12 = m21 = 0.0f;
    if (l.warped) {
      float qx = fx / l.normalizer.x, qy = fy / l.normalizer.y;
      if (l.warp_exponent != 1.0f) { qx = metal::sign(fx) * powf(metal::abs(qx * l.inverse_y), l.warp_exponent); qy = metal::sign(fy) * powf(metal::abs(qy * l.inverse_y), l.warp_exponent); }
      const float wx = fx * l.sx, wy = fy * l.sy, far = sqrtf(wx * wx + wy * wy), nx = far > 0.0f ? wx / far : 0.0f, ny = far > 0.0f ? wy / far : 0.0f;
      const float ux = l.sx * l.warp, uy = l.sy * l.warp;
      if (l.turned) { m11 += nx * ux * qx; m12 += ny * uy * qx; m21 += nx * ux * qy; m22 += ny * uy * qy; }
      else { m11 += ny * ux * qy; m12 -= nx * uy * qy; m21 -= ny * ux * qx; m22 += nx * uy * qx; }
    }
    a = m11 * m11 + m21 * m21; b = m11 * m12 + m21 * m22; c = m12 * m12 + m22 * m22;
    const float area = m11 * m22 - m12 * m21, inverse = 1.0f / (metal::abs(area) > 1.0e-6f ? area : 1.0e-6f);
    tall = sqrtf(a) * metal::abs(inverse);
    for (int g = 0; g < s.groups; g++) {
      radius[g] = metal::max(coc * s.size[g], 0.5f); share[g] = 1.0f / (radius[g] * radius[g]); curve[g] = s.k(coc * s.size[g], s.turn[g]);
      const float hx = s.phase[g].x * radius[g], hy = s.phase[g].y * radius[g];
      at_x[g] = (m22 * hx - m12 * hy) * inverse; at_y[g] = (m11 * hy - m21 * hx) * inverse;
    }
    const float part = metal::min(coc * 0.2f, 1.0f);
    if (l.catseye) {
      eye = true; eye_r = coc + metal::max(1.0f - 0.25f * coc, 0.0f);
      const auto powered = [](float value, float exponent) { return exponent == 1.0f ? value : metal::sign(value) * powf(metal::abs(value), exponent); };
      const float gx = l.inverse * l.amount * powered(fx / l.normalizer.x * l.inverse_y * part, l.exponent_x), gy = l.inverse * l.amount * powered(fy / l.normalizer.y * l.inverse_y * part, l.exponent_y);
      eye_x = 0.5f * l.sign * eye_r * gx; eye_y = 0.5f * l.sign * eye_r * gy;
      eye_out = eye_r; eye_in = eye_r * sqrtf(metal::max(1.0f - 0.5f * l.softness, 0.0f)); eye_mid = 0.5f * (eye_in + eye_out); eye_wide = eye_out - eye_in;
      eye_soft = 0.5f * soft; eye_hard = eye_out - eye_in <= eye_soft;
      if (eye_hard) { const float at = 0.5f * (eye_in + eye_out); eye_out = at + 0.5f * eye_soft; eye_in = at - 0.5f * eye_soft; }
    }
    if (l.doors) {
      const auto door = [&](float screen, float reach, float before, float after, float &edge, float &toward) {
        float powered = metal::abs(screen);
        if (l.door_exponent != 1.0f) powered = powf(powered, l.door_exponent);
        const float cut = part * metal::min((screen < 0.0f ? before : after) * powered, BARNDOOR_MAX_CUT), depth = reach * cut;
        if (cut <= 0.0f) return;
        doors = true; toward = l.door_side * (screen >= 0.0f ? 1.0f : -1.0f); edge = (reach - depth) + metal::max(1.0f - depth, 0.0f) + BARNDOOR_OPEN;
      };
      door(fx / l.normalizer.x * l.inverse_y, coc / l.sx, l.door_left, l.door_right, door_x, toward_x);
      door(fy / l.normalizer.y * l.inverse_y, coc / l.sy, l.door_top, l.door_bottom, door_y, toward_y);
    }
  }
  // A round disc of `r` pixels on its own, uncut, whose profile is that of `k`.
  struct Round { float r, soft, k; };
  Shape(const Side &s, const Round &round) : side(s), lens(s.lens), coc(round.r), soft(round.soft), m11(1.0f), m12(0.0f), m21(0.0f), m22(1.0f), a(1.0f), b(0.0f), c(1.0f), tall(1.0f) {
    radius[0] = round.r; share[0] = 1.0f; curve[0] = round.k; at_x[0] = at_y[0] = 0.0f;
  }
  // The most pixels over which a rim fades, and those over which one with the direction `x`, `y` does.
  AI float widest() const { return many ? sqrtf(base + v11 + v22) : soft; }
  AI float across(float x, float y) const { return many ? sqrtf(metal::max(base + v11 * x * x + 2.0f * v12 * x * y + v22 * y * y, 1.0f)) : soft; }
  static AI float unit(float value) { return metal::min(metal::max(value, 0.0f), 1.0f); }
  // What the cat's eye leaves at `away` pixels from its middle.
  AI float eye_open(float away) const {
    if (eye_hard) return unit((eye_out - away) / eye_soft);
    const float u = away / eye_r;
    return unit((1.0f - u * u) / (0.5f * lens.softness));
  }
  // `quad_weights` for the discs of group `g`, at sixteen pixels of a row, with the cat's eye as sharp as it is.
  AI packets::F weight(int g, packets::F ex, float ey) const {
    using packets::F;
    const F x = ex - at_x[g]; const float y = ey - at_y[g], r = radius[g];
    const F u = m11 * x + m12 * y, v = m21 * x + m22 * y, reach = metal::sqrt(u * u + v * v);
    F result = metal::min(metal::max(r - reach + 0.5f, F(0.0f)), F(1.0f)) * share[g];
    if (curve[g] != 0.0f) result *= packets::either(reach < r + 0.5f, Lens::shape(reach / r, F(0.5f / r), F(curve[g])), F(1.0f));
    if (eye) {
      const F dx = ex * lens.sx - eye_x; const float dy = ey * lens.sy - eye_y; const F left = 1.0f - (dx * dx + dy * dy) / (eye_r * eye_r);
      if (lens.softness == 0.0f) result = packets::either(left > 0.0f, result, F(0.0f));
      else result *= metal::min(metal::max(left / (0.5f * lens.softness), F(0.0f)), F(1.0f));
    }
    if (toward_x != 0.0f) result *= metal::min(metal::max(door_x + toward_x * ex, F(0.0f)), F(1.0f));
    if (toward_y != 0.0f) result *= unit(door_y + toward_y * ey);
    return result;
  }
  // The same for a source of many pixels, whose rims fade as far as its light spreads across them, see `row`.
  AI packets::F weight_many(int g, packets::F ex, float ey) const {
    using packets::F;
    const F x = ex - at_x[g]; const float y = ey - at_y[g], r = radius[g];
    const F u = m11 * x + m12 * y, v = m21 * x + m22 * y, square = u * u + v * v, reach = metal::sqrt(square);
    const F fade = metal::sqrt(metal::max(base + (v11 * u * u + 2.0f * v12 * u * v + v22 * v * v) / metal::max(square, F(1.0e-6f)), F(1.0f)));
    F result = metal::min(metal::max((r - reach) / fade + 0.5f, F(0.0f)), F(1.0f));
    if (eye) {
      const F dx = ex * lens.sx - eye_x; const float dy = ey * lens.sy - eye_y; const F far = dx * dx + dy * dy;
      if (eye_wide * eye_wide <= base - 1.0f + e11 + e22) {
        const F wide = metal::sqrt(metal::max(base - 1.0f + eye_wide * eye_wide + (e11 * dx * dx + 2.0f * e12 * dx * dy + e22 * dy * dy) / metal::max(far, F(1.0e-6f)), F(eye_soft * eye_soft)));
        result = metal::min(result, metal::max((eye_mid - metal::sqrt(far)) / wide + 0.5f, F(0.0f)));
      } else result *= metal::min(metal::max((1.0f - far / (eye_r * eye_r)) / (0.5f * lens.softness), F(0.0f)), F(1.0f));
    }
    if (curve[g] != 0.0f) result *= Lens::shape(reach / r, 0.5f * fade / r, F(curve[g]));
    if (toward_x != 0.0f) result *= metal::min(metal::max((door_x + toward_x * ex - 0.5f) / door_soft_x + 0.5f, F(0.0f)), F(1.0f));
    if (toward_y != 0.0f) result *= unit((door_y + toward_y * ey - 0.5f) / door_soft_y + 0.5f);
    return result * share[g];
  }
  // The rings of group `g`: the profile times what the source weighs per pixel.
  void rings(int g, float *value, float &rim) const {
    const float half = 0.5f * soft / radius[g];
    const bool whole = curve[g] == side.lens.strength || curve[g] == -side.lens.strength;
    if (curve[g] == 0.0f) for (int j = 0; j < VALUES; j++) value[j] = share[g];
    else {
      const int count = Rings::of(curve[g]).count; float own[VALUES]; const float *from = side.ring[(curve[g] > 0.0f) == (side.lens.strength > 0.0f)];
      if (!whole) { Side::fit(curve[g], own); from = own; }
      for (int j = 0; j <= count; j++) value[j] = share[g] * from[j];
      value[IN_FADE] = share[g] * Side::profile(1.0f - 0.5f * half, curve[g]);
    }
    rim = curve[g] == 0.0f ? share[g] : share[g] * Side::profile(1.0f - half, curve[g]);
  }
  // Cuts the row at `ey` with the cat's eye of a source of many pixels. Rim and eye move along with each of them, so where both
  // fade, what counts is the one further in, not both.
  void moved_eye(float ey, const float *full, Line &line) const {
    const float dy = ey * lens.sy - eye_y, mid = eye_x * lens.back_x, ny = metal::min(metal::max(dy / eye_mid, -1.0f), 1.0f), nx = sqrtf(metal::max(1.0f - ny * ny, 0.0f));
    const auto reach = [&](float to) { const float d = to * to - dy * dy; return to > 0.0f && d > 0.0f ? sqrtf(d) * lens.back_x : -1.0f; };
    float wide[2][3], high[2][3]; int count[2];
    for (int side_of = 0; side_of < 2; side_of++) {
      const float x = side_of ? nx : -nx, fade = sqrtf(metal::max(base - 1.0f + eye_wide * eye_wide + e11 * x * x + 2.0f * e12 * x * ny + e22 * ny * ny, eye_soft * eye_soft)); int &n = count[side_of]; n = 0;
      const float shut = reach(eye_mid + 0.5f * fade), clear = reach(eye_mid - 0.5f * fade);
      if (shut <= 0.0f) { line.count = 0; return; }
      wide[side_of][n] = shut; high[side_of][n++] = 0.0f;
      if (shut - metal::max(clear, 0.0f) > 1.5f * fade * lens.back_x) {
        const float from = metal::max(eye_mid - 0.5f * fade, metal::abs(dy)), to = 0.5f * (from + eye_mid + 0.5f * fade);
        wide[side_of][n] = reach(to); high[side_of][n++] = unit((eye_mid - to) / fade + 0.5f);
      }
      wide[side_of][n] = metal::max(clear, 0.0f); high[side_of][n++] = clear > 0.0f ? 1.0f : unit((eye_mid - metal::abs(dy)) / fade + 0.5f);
    }
    if (high[0][count[0] - 1] == 1.0f && high[1][count[1] - 1] == 1.0f && mid - wide[0][count[0] - 1] <= line.x[0] && mid + wide[1][count[1] - 1] >= line.x[line.count - 1]) return;
    Line cut;
    for (int i = 0; i < count[0]; i++) cut.add(mid - wide[0][i], high[0][i]);
    for (int i = count[1] - (wide[1][count[1] - 1] == 0.0f && wide[0][count[0] - 1] == 0.0f ? 2 : 1); i >= 0; i--) cut.add(mid + wide[1][i], high[1][i]);
    line.least(cut, full);
  }
  // The row at `ey` from the source. Empty where the shape doesn't reach it.
  void row(int g, float ey, const float *value, float rim, Line &line) const {
    line.count = 0;
    const float y = ey - at_y[g], r = radius[g], middle = -b * y / a + at_x[g], base_ = (b * b - a * c) * y * y, back = 1.0f / a;
    const auto half = [&](float reach) { const float d = base_ + a * reach * reach; return d > 0.0f ? sqrtf(d) * back : -1.0f; };
    const float least = sqrtf(metal::max(-base_ * back, 0.0f));
    if (least >= r + 0.5f * widest()) return;
    const Rings &rings = Rings::of(curve[g]); const bool steep = curve[g] <= SHARP_RIM_FROM;
    float door = 1.0f;
    if (toward_y != 0.0f) { door = unit((door_y + toward_y * ey - 0.5f) / door_soft_y + 0.5f); if (door <= 0.0f) return; }
    // One side of the row, from the rim to the middle: the distances from the middle, the values, and those without the rim.
    struct Arm { float wide[RINGS + 6], high[RINGS + 6], full[RINGS + 6]; int count = 0; void add(float at, float value, float whole) { wide[count] = at; high[count] = value; full[count++] = whole; } };
    const auto along = [&](float fade, Arm &arm) {
      const float outer = half(r + 0.5f * fade);
      if (outer <= 0.0f) return;
      const float inner = half(r - 0.5f * fade);
      arm.add(outer, 0.0f, rim);
      // Where the row runs along the rim, its fade is far from a straight line.
      if (outer - metal::max(inner, 0.0f) > 1.5f * fade) {
        const float from = metal::max(r - 0.5f * fade, least), to = from + 0.5f * (r + 0.5f * fade - from);
        arm.add(half(to), (steep ? value[IN_FADE] : rim) * unit((r - to) / fade + 0.5f), rim);
        // One that only grazes the rim is round at its top.
        if (inner <= 0.0f) { const float near = least + 0.15f * (r + 0.5f * fade - least); arm.add(half(near), (steep ? value[IN_FADE] : rim) * unit((r - near) / fade + 0.5f), rim); }
      } else if (steep) arm.add(half(metal::max(r, least)), value[IN_FADE] * unit((r - metal::max(r, least)) / fade + 0.5f), rim);
      if (inner > 0.0f) {
        arm.add(inner, rim, rim);
        if (curve[g] != 0.0f) {
          const float near = least / r; int j = rings.count - 1;
          for (; j >= 1 && rings.at[j] > near; j--) {
            if (r * rings.at[j] >= r - 0.5f * fade) continue;
            arm.add(half(r * rings.at[j]), value[j], value[j]);
          }
          // The middle of the row lies between the rings j and j + 1.
          const float t = unit((near - rings.at[j]) / (rings.at[j + 1] - rings.at[j])), own = value[j] + (value[j + 1] - value[j]) * t;
          arm.add(0.0f, own, own);
        }
      } else arm.add(0.0f, (steep ? value[IN_FADE] : rim) * unit((r - least) / fade + 0.5f), rim);
    };
    Arm left, right; const Arm *other = &left;
    if (!many) along(soft, left);
    else {
      // The rim fades by how the light spreads across it, which differs on the two sides.
      const float at = metal::max(half(r), 0.0f), size = 1.0f / metal::max(r, least), low = -b * y / a;
      const auto fade = [&](float x) { return across((m11 * x + m12 * y) * size, (m21 * x + m22 * y) * size); };
      const float first = fade(low - at), last = fade(low + at);
      along(first, left);
      if (metal::abs(first - last) > 0.01f) { along(last, right); other = &right; }
    }
    if (!left.count || !other->count) return;
    float full[MOST_KNOTS];
    for (int i = 0; i < left.count; i++) { full[line.count] = left.full[i] * door; line.add(middle - left.wide[i], left.high[i] * door); }
    // The middle belongs to both sides.
    for (int i = other->count - (other->wide[other->count - 1] == 0.0f && left.wide[left.count - 1] == 0.0f ? 2 : 1); i >= 0; i--) { full[line.count] = other->full[i] * door; line.add(middle + other->wide[i], other->high[i] * door); }
    if (eye && many && eye_wide * eye_wide <= base - 1.0f + e11 + e22) moved_eye(ey, full, line);
    else if (eye) {
      const float dy = ey * lens.sy - eye_y, mid = eye_x * lens.back_x;
      const bool hard = eye_hard; const float out = eye_out, in = eye_in;
      const auto reach = [&](float to) { const float d = to * to - dy * dy; return d > 0.0f ? sqrtf(d) * lens.back_x : 0.0f; };
      const float shut = reach(out), clear = in > 0.0f ? reach(in) : 0.0f;
      if (shut <= 0.0f) { line.count = 0; return; }
      const bool open = clear > 0.0f && mid - clear <= line.x[0] && mid + clear >= line.x[line.count - 1];
      Line cut; cut.add(mid - shut, 0.0f);
      const float top = eye_open(metal::abs(dy));
      if (!hard) { const float w = 0.5f * (shut + clear), u = w * lens.sx; cut.add(mid - w, eye_open(sqrtf(u * u + dy * dy))); }
      if (clear > 0.0f) { cut.add(mid - clear, 1.0f); cut.add(mid + clear, 1.0f); } else cut.add(mid, top);
      if (!hard) { const float w = 0.5f * (shut + clear), u = w * lens.sx; cut.add(mid + w, eye_open(sqrtf(u * u + dy * dy))); }
      cut.add(mid + shut, 0.0f);
      if (!open) line.times(cut);
    }
    if (!line.count) return;
    if (toward_x != 0.0f) {
      const float shut = (0.5f - door_x - 0.5f * door_soft_x) * toward_x, clear = (0.5f - door_x + 0.5f * door_soft_x) * toward_x, first = line.x[0] - 1.0f, last = line.x[line.count - 1] + 1.0f;
      Line cut;
      if (toward_x > 0.0f) { if (clear > first) { cut.add(shut, 0.0f); cut.add(clear, 1.0f); if (clear < last) cut.add(last, 1.0f); line.times(cut); } }
      else if (clear < last) { if (clear > first) cut.add(first, 1.0f); cut.add(clear, 1.0f); cut.add(shut, 0.0f); line.times(cut); }
    }
  }
};

// How much light a row shape holds, against the disc that it stands for. Its rows are straight lines between a few places, so
// they hold a little less or more, by the radius, by how soft the rim is, and by the profile: none, or that of either side.
// Every shape is divided by it. Otherwise a closed front would let light through.
struct Balance {
  static constexpr int RADII = 26, SOFT = 6; static constexpr float PER_OCTAVE = 4.0f, SOFTEST = 0.2f;
  // For rows of straight lines, and for discs whose rim is soft but whose pixels are all weighed by themselves.
  float part[3][RADII][SOFT], even[3][RADII][SOFT];
  void make(const Side &side) {
    for (int kind = 0; kind < 3; kind++) for (int i = 0; i < RADII; i++) {
      const float r = BALANCE_FROM * exp2f(float(i) / PER_OCTAVE), k = kind == 2 ? 0.0f : side.k(r, kind ? 1.0f : -1.0f);
      if (kind < 2 && k == 0.0f) { for (float &p : part[kind][i]) p = 0.0f; continue; }
      // The disc itself: its profile, and a rim `wide` pixels wide.
      const auto light = [&](float wide) {
      double disc = 0.0; constexpr int RINGS_OF_DISC = 256; const float step = (r + 0.5f * wide) / RINGS_OF_DISC, half = 0.5f * wide / r;
      for (int n = 0; n < RINGS_OF_DISC; n++) {
        const float reach = (float(n) + 0.5f) * step, u = reach / r;
        disc += double(reach * step * Shape::unit((r - reach) / wide + 0.5f) * Side::profile(u > 1.0f - half ? 0.5f * (u + 1.0f - half) : u, k));
      }
      return disc * 2.0 * 3.14159265358979 / (double(r) * r);
      };
      const double disc = light(1.0f);
      for (int j = 0; j < SOFT; j++) {
        const float soft = metal::max(1.0f, r * SOFTEST * float(j) / (SOFT - 1)); const Shape shape(side, Shape::Round{r, soft, k});
        float value[VALUES], rim; shape.rings(0, value, rim);
        double own = 0.0; constexpr int LINES = 64; const float high = (r + 0.5f * soft) / LINES; Line line;
        for (int n = 0; n < LINES; n++) {
          shape.row(0, (float(n) + 0.5f) * high, value, rim, line);
          for (int p = 1; p < line.count; p++) own += double((line.x[p] - line.x[p - 1]) * 0.5f * (line.v[p] + line.v[p - 1]) * high);
        }
        part[kind][i][j] = float(disc / (2.0 * own / (double(r) * r)));
        even[kind][i][j] = r > 2.0f * SMALL_SHARP ? 1.0f : float(disc / light(soft));
      }
    }
    // Where the profile has faded out the disc is a plain one.
    for (int kind = 0; kind < 2; kind++) for (int i = 0; i < RADII; i++) if (part[kind][i][0] == 0.0f) { memcpy(part[kind][i], part[2][i], sizeof part[2][i]); memcpy(even[kind][i], even[2][i], sizeof even[2][i]); }
  }
  AI float operator()(int kind, float r, float soft, bool pixels = false) const {
    const float at = metal::min(metal::max(log2f(r / BALANCE_FROM) * PER_OCTAVE, 0.0f), float(RADII - 1) - 0.001f), by = metal::min(soft / (r * SOFTEST) * (SOFT - 1), float(SOFT - 1) - 0.001f);
    const int i = int(at), j = int(by); const float x = at - float(i), y = by - float(j); const auto &p = (pixels ? even : part)[kind];
    return (p[i][j] * (1.0f - y) + p[i][j + 1] * y) * (1.0f - x) + (p[i + 1][j] * (1.0f - y) + p[i + 1][j + 1] * y) * x;
  }
};

// What the threads of a render share. Each strip is made by the first thread that needs it.
struct Frame {
  const void *key = nullptr; int width = 0, height = 0; std::unique_ptr<Strip[]> strips; Balance balance;
  // Tells this frame from all others of the program.
  int64_t serial = 0;
};
static std::vector<std::shared_ptr<Frame>> frames;
static std::mutex frames_lock; static int64_t frame_serial = 0;
inline void frame_open(const void *key, float sign, constant AdaptiveGatherSettings &settings, constant ConvolveSettings &lens) {
  auto frame = std::make_shared<Frame>(); frame->key = key; frame->width = int(settings.frame.x); frame->height = int(settings.frame.y);
  frame->strips.reset(new Strip[size_t(frame->height + BLOCK - 1) / BLOCK]);
  frame->balance.make(Side(sign, settings, lens));
  const std::lock_guard<std::mutex> held(frames_lock); frame->serial = ++frame_serial; frames.push_back(std::move(frame));
}
inline void frame_close(const void *key) {
  const std::lock_guard<std::mutex> held(frames_lock);
  for (size_t i = 0; i < frames.size(); i++) if (frames[i]->key == key) { frames.erase(frames.begin() + i); return; }
}
inline std::shared_ptr<Frame> frame_find(const void *key) {
  const std::lock_guard<std::mutex> held(frames_lock);
  for (const auto &frame : frames) if (frame->key == key) return frame;
  return nullptr;
}

// Writes the row of a shape into the streams of its two bins.
AI void write(Band &band, int row, float x, const Line &line, int gap, int first, int count, const D4 *one) {
  double before = 0.0, own = double(line.x[0]);
  for (int i = 0; i < line.count; i++) {
    double slope = 0.0, next = own;
    // Two bends in one place are moved apart. The slope has to be that of the places used, or the row never ends at zero.
    // The same if the heights were subtracted as floats: a pixel that keeps a trace of light counts as lit by the front.
    if (i + 1 < line.count) { next = __builtin_fmax(double(line.x[i + 1]), own + 1.0e-3); slope = (double(line.v[i + 1]) - double(line.v[i])) / (next - own); }
    const double change = slope - before, at = double(x) + own; before = slope; own = next;
    if (change == 0.0) continue;
    band.bend(row, gap, at, change, first, count, one);
  }
}

// The weights of the discs of single pixels. Pixels that lie close together and blur alike have the same disc, so its weights
// are worked out once for each step of the blur in a block of the picture, row by row as they are asked for. Between two steps
// they run in a straight line: a disc that grows slowly never jumps.
struct Kernels {
  // Blurs per pixel, and the blur from which discs are kept.
  static constexpr int STEPS = 8, FROM = 4, MOST = 24 * STEPS, TALL = 96, FILL = 3;
  struct Level {
    int64_t stamp[4] = {-1, -1, -1, -1}; int left[4], top[4], bottom[4], wide[4]; size_t size[4] = {0, 0, 0, 0}; float *room[4] = {};
    bool made[4][TALL]; short from[4][TALL], to[4][TALL];
    // The discs of the two steps, and the lens that they refer to: a frame has one like it for each band.
    alignas(Shape) char shapes[2][sizeof(Shape)]; const Side *owner = nullptr;
    Shape &shape(int n) { return *reinterpret_cast<Shape *>(shapes[n]); }
    ~Level() { for (float *r : room) free(r); }
  };
  std::unique_ptr<Level[]> levels{new Level[MOST]};
  // Sets aside the room of kernel `k` for distances up to `x` and `y` around its middle. False if it is too large.
  static bool arrange(Level &l, int k, float mx, float my, float x, float y) {
    l.left[k] = int(floorf(mx - x)); l.top[k] = int(floorf(my - y)); l.bottom[k] = int(ceilf(my + y));
    l.wide[k] = (int(ceilf(mx + x)) - l.left[k] + packets::LANES) / packets::LANES * packets::LANES;
    const int rows = l.bottom[k] - l.top[k] + 1; if (rows > TALL) return false;
    const size_t size = size_t(rows) * l.wide[k] * 2;
    if (size > l.size[k]) { free(l.room[k]); l.room[k] = (float *)aligned_alloc(64, size * sizeof(float)); l.size[k] = size; }
    memset(l.made[k], 0, size_t(rows)); return true;
  }
  // Row `n` of kernel `k`: its weights at the lower step, and then how much they change up to the next one.
  template <typename Weigh> AI const float *row(Level &l, int k, int n, const Weigh &weigh) {
    float *const at = l.room[k] + size_t(n) * l.wide[k] * 2;
    if (l.made[k][n]) return at;
    packets::F steps; for (int i = 0; i < packets::LANES; i++) steps[i] = float(i);
    int from = l.wide[k], to = -1;
    for (int x = 0; x < l.wide[k]; x += packets::LANES) {
      const packets::F ex = steps + float(l.left[k] + x), low = weigh(0, ex, float(l.top[k] + n)), high = weigh(1, ex, float(l.top[k] + n)), more = high - low;
      memcpy(at + x, &low, sizeof low); memcpy(at + l.wide[k] + x, &more, sizeof more);
      for (int i = 0; i < packets::LANES; i++) if (low[i] > 0.0f || high[i] > 0.0f) { from = metal::min(from, x + i); to = x + i; }
    }
    l.from[k][n] = short(from); l.to[k][n] = short(to); l.made[k][n] = true; return at;
  }
};
static thread_local Kernels kernels;
// The pixels of a side of the picture in which the lens counts as the same: 4 in a frame of HD, fewer in a smaller one, where the
// lens changes faster from pixel to pixel. With one, every disc is worked out by itself.
inline int alike_across(const Lens &lens) {
  const float half = metal::min(metal::abs(lens.normalizer.x), metal::abs(lens.normalizer.y));
  return half >= 800.0f ? 8 : half >= 400.0f ? 4 : half >= 200.0f ? 2 : 1;
}

// The same for the rows of the larger discs of single pixels, which are lines. Their steps are so fine that a line of the
// nearest one serves.
struct Lines {
  static constexpr int STEPS = 32, KEPT = 32;
  struct Level {
    int64_t stamp = -1; int index = -1; const Side *owner = nullptr; int top[3], bottom[3]; float value[3][VALUES], rim[3];
    std::vector<char> made[3]; std::vector<Line> rows[3];
    alignas(Shape) char shapes[sizeof(Shape)];
    Shape &shape() { return *reinterpret_cast<Shape *>(shapes); }
  };
  std::unique_ptr<Level[]> levels{new Level[KEPT]};
};
static thread_local Lines lines;

// Writes the shapes of sources into the band.
template <bool front> struct Writer {
  const Side &side; Band &band; const Balance &balance; Line line;
  static constexpr int LANES = packets::LANES;

  // The rows of the band that a shape reaches, which goes `reach` rows up and down from `middle`.
  AI void rows_of(float reach, float middle, int &first, int &last) const {
    first = metal::max(int(floorf(middle - reach)), band.top); last = metal::min(int(ceilf(middle + reach)), band.top + band.rows - 1);
  }
  AI void small(int row, int gap, int x, const packets::F &weight, int stream, int streams, const F4 *tint, int g, float most) {
    int start = LANES, end = -1;
    for (int k = 0; k < LANES; k++) if (weight[k] > 0.0f && x + k >= 0 && x + k < band.width) { start = metal::min(start, k); end = k; }
    if (start > end) return;
    band.pixels(row, gap, x + start, x + end, reinterpret_cast<const float *>(&weight) + start, stream, streams, tint);
    if (front && g >= 0) band.lit(row, g, x + start, x + end, most);
  }
  // Kernel `k` of a level, `part` of the way to the next one, around the pixel `x`, `y`.
  template <typename Weigh> AI void lay(Kernels::Level &l, int k, float part, int x, int y, int gap, int stream, int streams, const F4 *tint, float most, const Weigh &weigh) {
    const int first = metal::max(y + l.top[k], band.top), last = metal::min(y + l.bottom[k], band.top + band.rows - 1), left = x + l.left[k];
    for (int row = first; row <= last; row++) {
      const int n = row - y - l.top[k]; const float *const low = kernels.row(l, k, n, weigh), *const more = low + l.wide[k];
      const int from = metal::max(int(l.from[k][n]), -left), to = metal::min(int(l.to[k][n]), band.width - 1 - left);
      if (from > to) continue;
      Range &own = band.range[row - band.top][gap]; own.low = metal::min(own.low, left + from); own.high = metal::max(own.high, left + to);
      for (int s = 0; s < streams; s++) {
        F4 *const t = band.sums + band.line(row - band.top, gap, stream + s) + left; const F4 one = tint[s]; int i = from;
        for (; i + 3 <= to; i += 4) {
          F4 a, b; memcpy(&a, low + i, sizeof a); memcpy(&b, more + i, sizeof b); a += b * part;
          t[i] += one * a[0]; t[i + 1] += one * a[1]; t[i + 2] += one * a[2]; t[i + 3] += one * a[3];
        }
        for (; i <= to; i++) t[i] += one * (low[i] + more[i] * part);
      }
      if (front && k < Kernels::FILL) band.lit(row - band.top, k, left + from, left + to, most);
    }
  }
  // The disc of the single pixel `x`, `y` by the kernels of its place on the lens, `lens_stamp`. False where they do not serve.
  bool pixel(const Source &s, int x, int y, int64_t lens_stamp, int64_t frame_stamp, float middle_x, float middle_y) {
    if (s.coc < float(Kernels::FROM) || s.coc * side.biggest >= SMALL - 1.0f) return false;
    const float at = s.coc * float(Kernels::STEPS), part = at - floorf(at); const int index = int(at);
    Kernels::Level &l = kernels.levels[index]; const float low = float(index) / Kernels::STEPS, high = float(index + 1) / Kernels::STEPS;
    if (l.stamp[0] != lens_stamp || l.owner != &side) { new (l.shapes[0]) Shape(side, middle_x, middle_y, low); new (l.shapes[1]) Shape(side, middle_x, middle_y, high); l.owner = &side; }
    if (l.stamp[0] != lens_stamp) {
      const Shape &h = l.shape(1);
      const float across = sqrtf(h.c / metal::max(h.a * h.c - h.b * h.b, 1.0e-6f));
      l.stamp[0] = -1;
      for (int g = 0; g < side.groups; g++) if (!Kernels::arrange(l, g, h.at_x[g], h.at_y[g], (h.radius[g] + 0.75f) * across, (h.radius[g] + 0.75f) * h.tall)) return false;
      l.stamp[0] = lens_stamp;
    }
    const BinPlace place(s.coc);
    for (int g = 0; g < side.groups; g++) {
      if (y + l.bottom[g] < band.top || y + l.top[g] >= band.top + band.rows) continue;
      F4 tint[3]; int stream, streams; tints(s, place, g, tint, stream, streams);
      lay(l, g, part, x, y, place.lower, stream, streams, tint, s.most, [&](int n, const packets::F &ex, float ey) { return l.shape(n).weight(g, ex, ey); });
    }
    if (front) return true;
    if (l.stamp[Kernels::FILL] != frame_stamp) { Kernels::arrange(l, Kernels::FILL, 0.0f, 0.0f, (high + 0.5f) * side.lens.back_x, (high + 0.5f) * side.lens.back_y); l.stamp[Kernels::FILL] = frame_stamp; }
    const float share = s.occupied / (s.coc * s.coc); F4 tint(0.0f); tint[band.half[7]] = share * (1.0f - place.above); tint[band.half[7] + 2] = share * place.above;
    lay(l, Kernels::FILL, part, x, y, place.lower, band.stream[7], 1, &tint, 0.0f, [&](int n, const packets::F &ex, float ey) {
      const packets::F u = ex * side.lens.sx; const float v = ey * side.lens.sy;
      return packets::F(metal::min(metal::max((n ? high : low) - metal::sqrt(u * u + v * v) + 0.5f, packets::F(0.0f)), packets::F(1.0f)));
    });
    return true;
  }
  // The same for a disc whose rows are lines.
  bool large(const Source &s, int x, int y, int64_t lens_stamp, float middle_x, float middle_y) {
    if (s.coc * side.smallest < SMALL) return false;
    const int index = int(s.coc * float(Lines::STEPS) + 0.5f); Lines::Level &l = lines.levels[index % Lines::KEPT];
    const bool fresh = l.stamp != lens_stamp || l.index != index;
    if (fresh || l.owner != &side) {
      Shape &h = *new (l.shapes) Shape(side, middle_x, middle_y, float(index) / Lines::STEPS); l.owner = &side; l.stamp = lens_stamp; l.index = index;
      for (int g = 0; g < side.groups; g++) {
        h.share[g] *= balance(h.curve[g] == 0.0f ? 2 : h.curve[g] > 0.0f, h.radius[g], 1.0f);
        if (!fresh) continue;
        h.rings(g, l.value[g], l.rim[g]);
        const float reach = (h.radius[g] + 0.5f) * h.tall; l.top[g] = int(floorf(h.at_y[g] - reach)); l.bottom[g] = int(ceilf(h.at_y[g] + reach));
        const size_t rows = size_t(l.bottom[g] - l.top[g] + 1); l.made[g].assign(rows, 0); if (l.rows[g].size() < rows) l.rows[g].resize(rows);
      }
    }
    const BinPlace place(s.coc);
    for (int g = 0; g < side.groups; g++) {
      const int first = metal::max(y + l.top[g], band.top), last = metal::min(y + l.bottom[g], band.top + band.rows - 1);
      if (first > last) continue;
      F4 tint[3]; int stream, streams; tints(s, place, g, tint, stream, streams);
      D4 one[3]; for (int i = 0; i < streams; i++) one[i] = __builtin_convertvector(tint[i], D4);
      for (int row = first; row <= last; row++) {
        const int n = row - y - l.top[g]; Line &own = l.rows[g][n];
        if (!l.made[g][n]) { l.shape().row(g, float(row - y), l.value[g], l.rim[g], own); l.made[g][n] = 1; }
        if (!own.count) continue;
        write(band, row - band.top, s.x, own, place.lower, stream, streams, one);
        if (front) band.lit(row - band.top, g, int(floorf(s.x + own.x[0])) + 1, int(ceilf(s.x + own.x[own.count - 1])) - 1, s.most);
      }
    }
    if (!front) fill_of(s, place);
    return true;
  }
  // What a source puts into the streams of group `g`, in its two bins.
  AI void tints(const Source &s, const BinPlace &place, int g, F4 *tint, int &stream, int &streams) const {
    tint[0] = tint[1] = tint[2] = F4(0.0f); const int own = band.stream[4 + g]; stream = own;
    for (int c = 0; c < 4; c++) if (side.mask[g] >> c & 1) stream = metal::min(stream, band.stream[c]);
    const auto put = [&](int what, float value) { F4 &t = tint[band.stream[what] - stream]; t[band.half[what]] = value * (1.0f - place.above); t[band.half[what] + 2] = value * place.above; };
    for (int c = 0; c < 4; c++) if (side.mask[g] >> c & 1) put(c, s.light[c]);
    put(4 + g, s.occupied); streams = own - stream + 1;
  }
  void add(const Source &s) {
    Shape shape(side, s); const BinPlace place(s.coc); const int top = band.top;
    packets::F steps; for (int k = 0; k < LANES; k++) steps[k] = float(k);
    for (int g = 0; g < side.groups; g++) {
      const float r = shape.radius[g]; int first, last;
      rows_of((r + 0.5f * shape.widest()) * shape.tall, s.y + shape.at_y[g], first, last);
      if (first > last) continue;
      F4 tint[3]; int stream, streams; tints(s, place, g, tint, stream, streams);
      if (r < (shape.many ? (s.wide < SHARP ? SMALL_SHARP : SMALL_MERGED) : SMALL)) {
        if (shape.many) shape.share[g] *= balance(shape.curve[g] == 0.0f ? 2 : shape.curve[g] > 0.0f, r, s.soft, true);
        const float flat = sqrtf(shape.c / metal::max(shape.a * shape.c - shape.b * shape.b, 1.0e-6f)) * (r + 0.5f * shape.widest()), from = floorf(s.x + shape.at_x[g] - flat) - s.x;
        for (int y = first; y <= last; y++) for (float x = from; x <= shape.at_x[g] + flat; x += float(LANES))
          small(y - top, place.lower, int(roundf(s.x + x)), shape.many ? shape.weight_many(g, steps + x, float(y) - s.y) : shape.weight(g, steps + x, float(y) - s.y), stream, streams, tint, g, s.most);
        continue;
      }
      D4 one[3]; for (int i = 0; i < streams; i++) one[i] = __builtin_convertvector(tint[i], D4);
      shape.share[g] *= balance(shape.curve[g] == 0.0f ? 2 : shape.curve[g] > 0.0f, r, s.soft);
      float value[VALUES], rim; shape.rings(g, value, rim);
      for (int y = first; y <= last; y++) {
        shape.row(g, float(y) - s.y, value, rim, line);
        if (!line.count) continue;
        write(band, y - top, s.x, line, place.lower, stream, streams, one);
        if (front) band.lit(y - top, g, int(floorf(s.x + line.x[0])) + 1, int(ceilf(s.x + line.x[line.count - 1])) - 1, s.most);
      }
    }
    if (!front) fill_of(s, place);
  }
  // What the source fills of the lens: its plain disc, see `far_fill`.
  void fill_of(const Source &s, const BinPlace &place) {
    const bool small_fill = s.coc < SMALL && s.wide == 1.0f; const float coc = s.coc, share = s.occupied / (coc * coc) * (small_fill ? 1.0f : balance(2, coc, s.soft)); int first, last;
    F4 tint(0.0f); tint[band.half[7]] = share * (1.0f - place.above); tint[band.half[7] + 2] = share * place.above; const D4 one = __builtin_convertvector(tint, D4);
    rows_of((coc + 0.5f * s.wide) * side.lens.back_y, s.y, first, last);
    packets::F steps; for (int k = 0; k < LANES; k++) steps[k] = float(k);
    for (int row = first; row <= last; row++) {
      const float y = (float(row) - s.y) * side.lens.sy, ny = metal::min(y * y / (coc * coc), 1.0f);
      const float soft = s.wide > 1.0f ? sqrtf(s.base + (1.0f - ny) * s.xx * side.lens.sx * side.lens.sx + ny * s.yy * side.lens.sy * side.lens.sy) : 1.0f, half = 0.5f * soft, d = (coc + half) * (coc + half) - y * y;
      if (d <= 0.0f) continue;
      const float outer = sqrtf(d) * side.lens.back_x, inside = (coc - half) * (coc - half) - y * y;
      if (small_fill) {
        for (float x = floorf(s.x - outer) - s.x; x <= outer; x += float(LANES)) {
          const packets::F u = (steps + x) * side.lens.sx;
          small(row - band.top, place.lower, int(roundf(s.x + x)), metal::min(metal::max(coc - metal::sqrt(u * u + y * y) + 0.5f, packets::F(0.0f)), packets::F(1.0f)), band.stream[7], 1, &tint, -1, 0.0f);
        }
        continue;
      }
      const float least = metal::max(coc - half, metal::abs(y)), to = 0.5f * (least + coc + half), between = sqrtf(metal::max(to * to - y * y, 0.0f)) * side.lens.back_x, part = Shape::unit((coc - to) / soft + 0.5f);
      const bool bent = outer - sqrtf(metal::max(inside, 0.0f)) * side.lens.back_x > 1.5f * soft;
      line.count = 0; line.add(-outer, 0.0f); if (bent) line.add(-between, part);
      if (inside > 0.0f && coc > half) { const float inner = sqrtf(inside) * side.lens.back_x; line.add(-inner, 1.0f); line.add(inner, 1.0f); }
      else line.add(0.0f, Shape::unit((coc - metal::abs(y)) / soft + 0.5f));
      if (bent) line.add(between, part);
      line.add(outer, 0.0f);
      write(band, row - band.top, s.x, line, place.lower, band.stream[7], 1, &one);
    }
  }
};

// Fills the band of the rows from `top` on with the sources of one layer.
template <bool front> void fill(Frame &frame, const Side &side, int top, constant AdaptiveGatherSettings &settings, const metal::Image *color, const metal::Image *metadata) {
  const int width = frame.width, height = frame.height, rows = metal::min(ROWS, height - top);
  Band &own = band;
  own.open(top, rows, width, front);
  own.arrange(side.mask, side.groups);
  const float stretch = side.largest * side.stretch;
  const int away = int(settings.radius.x * stretch + 3.0f + BLOCK);
  Writer<front> writer{side, own, frame.balance};
  // A pixel of another shape than a square covers more of the lens, and a strong spherical aberration draws a sharp ring.
  const float later = metal::max(1.0f, metal::max(side.lens.sx, side.lens.sy)) * (1.0f + Shape::unit((metal::abs(side.lens.strength) / SPHERICAL_K_MAX - 0.4f) / 0.4f));
  for (int at = metal::max(top - away, 0) / BLOCK; at * BLOCK < metal::min(top + rows + away, height); at++) {
    const int from = at * BLOCK; Strip &strip = frame.strips[at];
    std::call_once(strip.once, [&] { gather_strip<front>(frame.strips.get(), at, later, width, height, color, metadata); });
    const auto gap = [&](float y) { return y < float(top) ? float(top) - y : y > float(top + rows - 1) ? y - float(top + rows - 1) : 0.0f; };
    if (strip.largest * stretch + 3.0f < metal::min(gap(float(from)), gap(float(from + BLOCK - 1))) && (from + BLOCK <= top || from >= top + rows)) continue;
    for (const Source &s : strip.sources) if (gap(s.y) <= s.most * stretch + 2.0f + s.wide) writer.add(s);
    const bool fixed = !side.lens.warped && !side.lens.catseye && !side.lens.doors; const int64_t stamp = frame.serial << 32;
    const int across = fixed ? 8 : alike_across(side.lens);
    for (int block = 0; block < width; block += across) for (int r = 0; r < BLOCK && from + r < height; r++) {
      const metal::float4 *const colors = color->px[0] + size_t(from + r) * width, *const metas = metadata->px[0] + size_t(from + r) * width;
      const uint8_t *const done = strip.done.data() + size_t(r) * width; const float far = gap(float(from + r));
      const int above = r / across, place = 1 + (at * (BLOCK / across) + above) * (width / across + 1) + block / across;
      for (int x = block; x < metal::min(block + across, width); x++) {
        if (done[x]) continue;
        float valid, coc, occupied; source_at<front>(metas[x], valid, coc, occupied);
        if (far > coc * stretch + 2.0f) continue;
        const metal::float4 light = colors[x] / valid * occupied;
        const Source s{float(x), float(from + r), coc, coc, 1.0f, occupied, {light.x, light.y, light.z, light.w}};
        const int64_t lens = fixed ? stamp : stamp + place; const float middle_x = float(block) + 0.5f * float(across - 1), middle_y = float(from + above * across) + 0.5f * float(across - 1);
        if ((across == 1 && !fixed) || (!writer.pixel(s, x, from + r, lens, stamp, middle_x, middle_y) && !writer.large(s, x, from + r, lens, middle_x, middle_y))) writer.add(s);
      }
    }
  }
  own.finish(front);
}

// Whether the spans know the lens of a frame: discs with any effect but coma, whose colours have up to three radii. Plain
// discs have a faster way of their own.
inline bool known(constant AdaptiveGatherSettings &settings, constant ConvolveSettings &l, const metal::Image *color, const metal::Image *metadata) {
  const uint kind = lens_flags(l), flags = (kind & GLOBAL_USE_NON_UNIFORM) != 0u ? non_uniform_flags(l) : 0u;
  const metal::float4 scales = axial_radii(1.0f, l);
  const bool axial = (kind & GLOBAL_AXIAL_ABERRATION) != 0u;
  if ((kind & GLOBAL_SIMPLE_DISC) == 0u || (axial ? metal::all(scales == scales.x) : flags == 0u) || metal::any(scales == 0.0f) || (flags & 0x400u) != 0u) return false;
  if (settings.radius.x <= 0.0f || settings.frame.x * settings.frame.y <= 1u) return false;
  if (metadata->mw[0] != int(settings.frame.x) || metadata->mh[0] != int(settings.frame.y) || color->mw[0] != metadata->mw[0] || color->mh[0] != metadata->mh[0]) return false;
  for (float sign : {-1.0f, 1.0f}) {
    const Side side(sign, settings, l);
    if (!axial && !side.lens.warped && !side.lens.spherical && !side.lens.catseye && !side.lens.doors) return false;
    if (side.groups > 3 || (side.lens.masked && !side.lens.bounded) || (side.lens.warped && !(side.lens.warp_exponent > 0.0f))) return false;
  }
  return true;
}

// Whether the spans are clearly faster than the walks for a lens that they know: for a spherical profile, for barn doors, and
// for two other effects or more together. One of those alone costs about as much either way. In a frame of few pixels the walks take little time, and
// there a disc stands so close to the next that the cut of its cat's eye shows.
inline bool worth(constant AdaptiveGatherSettings &settings, constant ConvolveSettings &l) {
  constexpr float FROM_HALF = 200.0f;
  const Side side(1.0f, settings, l); const Lens &lens = side.lens;
  if (metal::min(metal::abs(lens.normalizer.x), metal::abs(lens.normalizer.y)) < FROM_HALF) return false;
  const metal::float4 scales = axial_radii(1.0f, l);
  const bool axial = (lens_flags(l) & GLOBAL_AXIAL_ABERRATION) != 0u && !metal::all(scales == scales.x);
  return lens.spherical || lens.doors || int(axial) + int(lens.warped) + int(lens.catseye) > 1;
}
} // namespace spans

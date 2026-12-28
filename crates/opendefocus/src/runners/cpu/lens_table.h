// How much of the lens around a pixel is occupied by front sources, for spans.h: the walk POTENTIAL of channel_packets.h.
//
// The weights of the lens are kept row by row, as lines between a few of its pixels. `Occupied` holds running sums of what the
// front occupies, so a line only needs what these are at its ends, however long it is: spans.h the other way round. The
// weights hardly change from pixel to pixel, so a table serves a block of pixels. Between two radii the share runs in a
// straight line. It has to be right to a thousandth, as the gather opens and closes the front by it. build.rs includes this
// between spans.h and spans_near.h.
namespace spans {
using packets::F;

// The sums of what the front sources occupy: `sum[y * (width + 1) + x]` holds the pixels before x and y, each times its distance
// to x.
struct Occupied {
  const void *key = nullptr; int width = 0, height = 0; double *sum = nullptr;
};
constexpr int OPEN_FRAMES = 64;
static Occupied occupied_frames[OPEN_FRAMES];
static std::mutex occupied_lock;

// Makes the table for the render with the bindings `key`. All threads of the render read it until `occupied_close`.
inline void occupied_open(const void *key, constant AdaptiveGatherSettings &settings, const metal::Image *metadata) {
  Occupied own; own.key = key; own.width = int(settings.frame.x); own.height = int(settings.frame.y);
  const size_t side = size_t(own.width) + 1;
  own.sum = (double *)malloc(side * (size_t(own.height) + 1) * sizeof(double));
  if (!own.sum) return;
  memset(own.sum, 0, side * sizeof(double));
  for (int y = 0; y < own.height; y++) {
    const metal::float4 *const metas = metadata->px[0] + size_t(y) * own.width;
    const double *const before = own.sum + size_t(y) * side; double *const now = own.sum + (size_t(y) + 1) * side;
    double row = 0.0, own_row = 0.0; now[0] = 0.0;
    for (int x = 0; x < own.width; x++) {
      const float valid = metal::min(metal::max(metas[x].y, 0.0f), 1.0f);
      if (valid > 0.0f) row += double(valid * metal::smoothstep(1.0f, 2.0f, metal::max(metas[x].x / valid, 0.0f)));
      own_row += row; now[x + 1] = before[x + 1] + own_row;
    }
  }
  const std::lock_guard<std::mutex> held(occupied_lock);
  for (Occupied &place : occupied_frames) if (!place.key) { place = own; return; }
  free(own.sum);
}
inline void occupied_close(const void *key) {
  const std::lock_guard<std::mutex> held(occupied_lock);
  for (Occupied &place : occupied_frames) if (place.key == key) { free(place.sum); place = Occupied(); }
}
inline Occupied occupied_find(const void *key) {
  const std::lock_guard<std::mutex> held(occupied_lock);
  for (const Occupied &place : occupied_frames) if (place.key == key) return place;
  return Occupied();
}

// The lens of one group of channels around a block of pixels, for the CoC `coc`.
struct LensTable {
  // How far the lines may be off the weights, where the middle of the lens weighs one.
  static constexpr float OFF = 0.003f;
  struct Knot { int x; double by; };
  uint turn = 0; float coc;
  // The pixels around that weigh anything, and the rows of the picture that share a line.
  int left, top, right, bottom, tall; double total;
  std::vector<int> first; std::vector<Knot> knots; std::vector<float> line;

  void make(const Side &side, int g, float px, float py, float own_coc) {
    const Lens &lens = side.lens; coc = own_coc;
    const Shape shape(side, px, py, coc);
    const float r = shape.radius[g], area = metal::max(shape.a * shape.c - shape.b * shape.b, 1.0e-6f);
    // The astigmatism changes over the lens, so its box is a little larger than that of the middle.
    const float spare = lens.warped ? 1.0f + 1.5f * lens.warp * r / metal::min(lens.normalizer.x, lens.normalizer.y) : 1.0f;
    const float half_x = sqrtf(shape.c / area) * (r + 0.5f) * spare, half_y = shape.tall * (r + 0.5f) * spare;
    left = int(floorf(-shape.at_x[g] - half_x)); right = int(ceilf(-shape.at_x[g] + half_x)); top = int(floorf(-shape.at_y[g] - half_y)); bottom = int(ceilf(-shape.at_y[g] + half_y));
    tall = r < 32.0f ? 1 : r < 64.0f ? 2 : 4; bottom = top + (bottom - top + tall) / tall * tall - 1;
    // One pixel without weight at each end of a line.
    const int wide = right - left + 1, room = (wide + 2 + 2 * packets::LANES) / packets::LANES * packets::LANES; line.resize(room);
    first.clear(); knots.clear(); total = 0.0;
    const float middle = 1.0f / (r * r), scale = middle / float(tall); double fitted = 0.0;
    for (int from = top; from <= bottom; from += tall) {
      first.push_back(int(knots.size())); for (float &v : line) v = 0.0f;
      for (int y = from; y < from + tall; y++) for (int x = 0; x < wide; x += packets::LANES) {
        F dx, weight; const F dy = float(y); for (int k = 0; k < packets::LANES; k++) dx[k] = float(left + x + k);
        weight = weigh_lens(side, g, r, px, py, dx, dy);
        for (int k = 0; k < packets::LANES && x + k < wide; k++) line[x + k + 1] += weight[k];
      }
      for (int x = 1; x <= wide; x++) total += double(line[x] * scale) * tall;
      // The longest pieces that stay near the weights, one after another.
      const float off = OFF * float(tall); int at = 0; double before = 0.0;
      while (at < wide + 1 && line[at + 1] == 0.0f) at++;
      while (at < wide + 1) {
        float low = -3.0e38f, high = 3.0e38f; int end = at + 1;
        for (int x = at + 1; x <= wide + 1; x++) {
          const float part = 1.0f / float(x - at), slope = (line[x] - line[at]) * part;
          if (slope >= low && slope <= high) end = x;
          low = metal::max(low, slope - off * part); high = metal::min(high, slope + off * part);
          if (low > high) break;
        }
        const double slope = (double(line[end]) - double(line[at])) / double(end - at);
        knots.push_back({left - 1 + at, (slope - before) * scale}); before = slope;
        fitted += double(end - at) * 0.5 * (double(line[end]) + double(line[at])) * scale * tall; at = end;
        bool rest = false; for (int x = at; x <= wide + 1 && !rest; x++) rest = line[x] != 0.0f;
        if (!rest) break;
      }
      if (int(knots.size()) > first.back()) knots.push_back({left - 1 + at, -before * scale});
    }
    first.push_back(int(knots.size()));
    if (fitted > 0.0) for (Knot &k : knots) k.by *= total / fitted;
  }
  // `aperture_weight` at sixteen distances from the pixel `px`, `py`, times the square of the radius.
  static AI F weigh_lens(const Side &side, int g, float r, float px, float py, const F dx, const F dy) {
    const Lens &lens = side.lens; const float coc = r / side.size[g];
    F ox = 0.0f, oy = 0.0f;
    if (lens.warped) lens.offset(F(px), F(py), dx, dy, ox, oy);
    const F to_x = (dx + ox) * lens.sx, to_y = (dy + oy) * lens.sy;
    const F reach = packets::length(to_x + side.phase[g].x * r, to_y + side.phase[g].y * r);
    F weight = metal::min(metal::max(r - reach + 0.5f, F(0.0f)), F(1.0f));
    if (lens.spherical) weight *= lens.profile(reach, F(r * side.turn[g]), side.turn[g]);
    if (lens.doors || lens.catseye) weight *= lens.opacity(F(px), F(py), dx, dy, F(coc));
    return weight;
  }
  // Whether the front occupies all pixels around `px`, `py` that weigh anything, and the frame holds them all.
  AI bool covered(const Occupied &frame, int px, int py) const {
    const int x0 = px + left, x1 = px + right + 1, y0 = py + top, y1 = py + bottom + 1;
    if (x0 <= 0 || y0 < 0 || x1 > frame.width || y1 > frame.height) return false;
    const size_t side = size_t(frame.width) + 1; const double *const above = frame.sum + size_t(y0) * side, *const below = frame.sum + size_t(y1) * side;
    const double pixels = ((below[x1] - below[x1 - 1]) - (below[x0] - below[x0 - 1])) - ((above[x1] - above[x1 - 1]) - (above[x0] - above[x0 - 1]));
    return pixels >= double(x1 - x0) * double(y1 - y0) - 1.0e-4;
  }
  // The occupied and the whole weight of the lens at the pixel `px`, `py`.
  AI void weigh(const Occupied &frame, int px, int py, double &full, double &whole) const {
    const size_t side = size_t(frame.width) + 1; const int rows = int(first.size()) - 1; const Knot *const k = knots.data();
    double sum = 0.0;
    if (px + left > 0 && px + right + 1 <= frame.width && py + top >= 0 && py + bottom < frame.height) {
      for (int n = 0; n < rows; n++) {
        const double *const above = frame.sum + size_t(py + top + n * tall) * side + px, *const below = above + size_t(tall) * side;
        for (int i = first[n]; i < first[n + 1]; i++) sum += k[i].by * (below[k[i].x] - above[k[i].x]);
      }
      full = sum; whole = total; return;
    }
    // At the edges of the frame.
    double all = 0.0;
    for (int n = 0; n < rows; n++) {
      const int from = metal::max(py + top + n * tall, 0), to = metal::min(py + top + (n + 1) * tall, frame.height);
      if (from >= to) continue;
      const double *const above = frame.sum + size_t(from) * side, *const below = frame.sum + size_t(to) * side; const int width = frame.width;
      for (int i = first[n]; i < first[n + 1]; i++) {
        const int x = px + k[i].x, in = metal::min(x, width); if (x <= 0) continue;
        const double past = double(x - in), own = below[in] - above[in], last = own - (below[in - 1] - above[in - 1]);
        sum += k[i].by * (own + past * last); all += k[i].by * double(to - from) * (0.5 * double(in) * double(in + 1) + past * double(width));
      }
    }
    full = sum; whole = all;
  }
};

// The tables of a thread, by group and by CoC in parts of an octave from 0.5 on.
constexpr int TABLE_STEPS = 32, TABLE_SIZES = 12 * TABLE_STEPS, TABLE_SIDE = 16;
static thread_local std::unique_ptr<LensTable[]> lens_tables[3];
static thread_local uint lens_turn = 0;
static thread_local int lens_block = -1;
// The occupied and the whole weight of the lens at the pixel `x`, `y`, whose sources go up to `coc`.
AI void weigh_lens(const Occupied &frame, const Side &side, int g, int x, int y, float coc, float &full, float &whole) {
  if (x / TABLE_SIDE != lens_block) { lens_block = x / TABLE_SIDE; lens_turn++; }
  if (!lens_tables[g]) lens_tables[g].reset(new LensTable[TABLE_SIZES + 1]);
  const int size = metal::min(metal::max(int(float(TABLE_STEPS) * (log2f(coc) + 1.0f)), 0), TABLE_SIZES - 1);
  LensTable *const own = lens_tables[g].get() + size;
  for (int n = 0; n < 2; n++) {
    LensTable &table = own[n];
    if (table.turn != lens_turn) {
      table.turn = lens_turn;
      table.make(side, g, (float(lens_block) + 0.5f) * TABLE_SIDE - 0.5f, float(y / ROWS * ROWS) + 0.5f * ROWS - 0.5f, exp2f(float(size + n) / TABLE_STEPS - 1.0f));
    }
  }
  const double part = metal::min(metal::max((coc - own[0].coc) / (own[1].coc - own[0].coc), 0.0f), 1.0f);
  // The larger one tells for both.
  if (own[1].covered(frame, x, y)) { full = whole = float(own[0].total + (own[1].total - own[0].total) * part); return; }
  double sum[2], all[2]; for (int n = 0; n < 2; n++) own[n].weigh(frame, x, y, sum[n], all[n]);
  const double here = sum[0] + (sum[1] - sum[0]) * part, most = all[0] + (all[1] - all[0]) * part;
  whole = float(most); full = float(__builtin_fmax(__builtin_fmin(here, most), 0.0));
  // What is everything but for rounding.
  if (most - here <= 1.0e-6 * most) full = whole;
}
} // namespace spans

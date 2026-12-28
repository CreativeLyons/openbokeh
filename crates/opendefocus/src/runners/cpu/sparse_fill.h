// Guesses what lies hidden behind every second pixel in x and y first, and then only behind those between them that a
// straight line would miss.
//
// Behind a blurred front the guess is mostly smooth, and little of it is seen. The first step runs `compose_layers` for
// the even pixels of each workgroup. The second step looks how much the guess bends around them, and works out four pixels
// between them as a check: where both stay within a few brightness steps the others are blended, elsewhere they are worked
// out as well. Nothing tips from one frame to the next: up to twice that limit a pixel that was worked out is mixed with
// the blend, by how far it is over the limit.
//
// build.rs includes this in front of the wrapper of `compose_layers`.
// A namespace of its own: sparse.h has a `Frame` as well, and the linker would take one of the two for both.
namespace sparse_fill {
using Color = metal::float4;
// Floats that a pixel takes in `prepared`: the near and the far colour, their circles of confusion, and how much of the
// pixel each covers. The distances to the edge follow after those of all pixels.
constexpr int FLOATS = 12, FAR_COLOR = 4, NEAR_COC = 8, FAR_COC = 9, NEAR_COVER = 10, FAR_COVER = 11;
// Pixels on a side of a workgroup, and even pixels on a side of it with two more around them on each side.
constexpr int SIDE = 8, NODES = SIDE / 2 + 4;
// Bend that is still blended, in steps of an 8 bit sRGB picture: right behind the edge, where the blur uncovers much of the
// guess, and as deep behind it as the blur reaches. With 20 at the edge a lit slat behind a rod flickered.
constexpr float EDGE_STEPS = 8.0f, DEEP_STEPS = 20.0f;
// How far a pixel that is worked out as a check may be from the blend, in the same steps.
constexpr float CHECK_STEPS = 2.5f;
// Change of the guess's circle of confusion that counts as one step, as a part of it.
constexpr float COC_STEP = 0.05f;
// Closer to the edge than this, in pixels, every pixel is worked out: the guess joins there what is seen beside it.
constexpr float EDGE = 3.0f;

// The buffers of the pass.
struct Frame {
  float *prepared;
  const float *source, *coc;
  uint *seeds;
  uint width, height;
  bool foreground_positive, measured;
  size_t pixel(metal::uint2 at) const { return size_t(at.y) * width + at.x; }
  float *layers(size_t pixel) const { return prepared + pixel * FLOATS; }
  float &edge(size_t pixel) const { return prepared[size_t(width) * height * FLOATS + pixel]; }
  bool has(metal::uint2 at) const { return at.x < width && at.y < height; }
  bool is_front(size_t pixel) const { return foreground_positive ? coc[pixel] >= 0.0f : coc[pixel] <= 0.0f; }
  // A pixel with known surfaces, whose layers are there already.
  bool is_split(size_t pixel) const { return measured && edge(pixel) <= SPLIT_PIXEL; }
};

// What lies behind a pixel, and how far it is from the edge of what hides it.
struct Guess {
  Color color;
  float coc, edge;
  static Guess of(const Frame &frame, size_t pixel) {
    Guess own;
    const float *const layers = frame.layers(pixel);
    memcpy(&own.color, layers + FAR_COLOR, sizeof own.color);
    own.coc = layers[FAR_COC]; own.edge = frame.edge(pixel);
    return own;
  }
  AI Guess plus(const Guess &other, float part) const { return {color + other.color * part, coc + other.coc * part, edge + other.edge * part}; }
  AI Guess times(float part) const { return {color * part, coc * part, edge * part}; }
};

// What the even pixels in and around a workgroup say about the others.
struct Blend {
  Guess at[NODES][NODES];
  // How much the guess bends between four even pixels, in limits, and at least 2 where one of them is no guess.
  float bend[NODES][NODES];

  Blend(const Frame &frame, metal::uint2 base) {
    float own[NODES][NODES], color_share[NODES][NODES], coc_share[NODES][NODES];
    bool known[NODES][NODES];
    for (int r = 0; r < NODES; r++) for (int c = 0; c < NODES; c++) {
      const metal::uint2 place{base.x + 2 * c - 4, base.y + 2 * r - 4};
      known[r][c] = frame.has(place);
      if (!known[r][c]) continue;
      const size_t pixel = frame.pixel(place);
      // Only a guess has a distance; what is seen itself, and a pixel that nothing lies behind, has a negative one.
      known[r][c] = frame.edge(pixel) >= EDGE && frame.layers(pixel)[FAR_COVER] == 1.0f;
      if (!known[r][c]) continue;
      const Guess &guess = at[r][c] = Guess::of(frame, pixel);
      // A slope through the focal plane goes on as itself, with its own detail in every pixel.
      if (memcmp(&guess.color, frame.source + pixel * 4, sizeof guess.color) == 0) { known[r][c] = false; continue; }
      const float depth = metal::min(guess.edge / (fabsf(frame.coc[pixel]) + fabsf(guess.coc) + 1.0f), 1.0f);
      const float steps = EDGE_STEPS + (DEEP_STEPS - EDGE_STEPS) * depth * depth;
      color_share[r][c] = color_share_of(guess, steps);
      coc_share[r][c] = coc_share_of(guess, steps);
    }
    const auto bend_of = [&](int r, int c, const Guess &change) { return over(change, color_share[r][c], coc_share[r][c]); };
    for (int r = 1; r < NODES - 1; r++) for (int c = 1; c < NODES - 1; c++)
      own[r][c] = known[r][c] && known[r - 1][c] && known[r + 1][c] && known[r][c - 1] && known[r][c + 1]
                      ? metal::max(bend_of(r, c, at[r][c - 1].plus(at[r][c], -2.0f).plus(at[r][c + 1], 1.0f)), bend_of(r, c, at[r - 1][c].plus(at[r][c], -2.0f).plus(at[r + 1][c], 1.0f)))
                      : 2.0f;
    for (int r = 1; r < NODES - 2; r++) for (int c = 1; c < NODES - 2; c++) {
      bend[r][c] = metal::max(metal::max(own[r][c], own[r][c + 1]), metal::max(own[r + 1][c], own[r + 1][c + 1]));
      if (bend[r][c] < 2.0f) bend[r][c] = metal::max(bend[r][c], bend_of(r, c, at[r][c].plus(at[r][c + 1], -1.0f).plus(at[r + 1][c], -1.0f).plus(at[r + 1][c + 1], 1.0f)));
    }
  }

  // One over the change of light that is `steps` brightness steps. Near the slope of the sRGB curve, from square roots.
  static AI float color_share_of(const Guess &guess, float steps) {
    const float light = metal::max(metal::max(guess.color.x, guess.color.y), metal::max(guess.color.z, 0.0031308f)), root = sqrtf(light);
    return 1.0f / (steps / 255.0f * 2.2748f * root * sqrtf(sqrtf(root)));
  }
  static AI float coc_share_of(const Guess &guess, float steps) { return 1.0f / (steps * COC_STEP * metal::max(fabsf(guess.coc), 1.0f)); }
  // The strongest part of `change` in limits, and 2 for anything from there on or not a number.
  static AI float over(const Guess &change, float color_share, float coc_share) {
    const Color part = metal::abs(change.color) * color_share;
    const float blur = fabsf(change.coc) * coc_share;
    if (!(part.x < 2.0f && part.y < 2.0f && part.z < 2.0f && part.w < 2.0f && blur < 2.0f)) return 2.0f;
    return metal::max(metal::max(metal::max(part.x, part.y), metal::max(part.z, part.w)), blur);
  }
  // The blend for the pixel at `x`, `y` of the workgroup, and how much the guess bends there.
  float operator()(int x, int y, Guess &value) const {
    const int r = y / 2 + 2, c = x / 2 + 2, right = x & 1, down = y & 1;
    const float most = metal::max(bend[r][c], right && !down ? bend[r - 1][c] : down && !right ? bend[r][c - 1] : 0.0f);
    if (most < 2.0f) value = at[r][c].plus(at[r][c + right], 1.0f).plus(at[r + down][c], 1.0f).plus(at[r + down][c + right], 1.0f).times(0.25f);
    return most;
  }
};

// The first step for the workgroup at `base`: `compose` for its even pixels.
template <class Compose> void first(const Frame &frame, metal::uint2 base, const Compose &compose) {
  survey::start(base);
  for (uint y = 0; y < SIDE; y += 2) for (uint x = 0; x < SIDE; x += 2) {
    const metal::uint2 at = base + metal::uint2{x, y};
    if (frame.has(at)) compose(at);
  }
}

// Pixels between the others that are worked out in every workgroup, one in each odd row and each odd column. A line one pixel
// wide that runs on behind the front lies in such a row or column, where no even pixel shows it: it came and went as the
// focus moved.
constexpr uint CHECKS[4][2] = {{3, 1}, {7, 3}, {1, 5}, {5, 7}};

// The second step for the workgroup at `base`: the pixels between.
template <class Compose> void rest(const Frame &frame, metal::uint2 base, const Compose &compose) {
  survey::start(base);
  const Blend blended(frame, base);
  // How far the checks of each row and column miss the blend, in limits, and the pixels that are done. A thin line spoils only
  // the row or the column that it lies in: the even pixels beside it are right.
  float in_row[SIDE] = {}, in_column[SIDE] = {};
  uint64_t done = 0;
  // Whether the pixel would be blended as things are.
  const auto is_blended = [&](uint x, uint y) {
    const metal::uint2 at = base + metal::uint2{x, y};
    if (!frame.has(at)) return false;
    const size_t pixel = frame.pixel(at);
    Guess blend;
    return frame.is_front(pixel) && !frame.is_split(pixel) && blended(x, y, blend) < 1.0f;
  };
  const auto check = [&](uint x, uint y) {
    const uint64_t bit = uint64_t(1) << (y * SIDE + x);
    if (done & bit) return;
    const metal::uint2 at = base + metal::uint2{x, y};
    const size_t pixel = frame.pixel(at);
    Guess blend;
    blended(x, y, blend);
    compose(at);
    done |= bit;
    const Guess change = Guess::of(frame, pixel).plus(blend, -1.0f);
    const float miss = frame.edge(pixel) >= 0.0f ? Blend::over(change, Blend::color_share_of(blend, CHECK_STEPS), Blend::coc_share_of(blend, CHECK_STEPS)) : 2.0f;
    in_row[y] = metal::max(in_row[y], miss); in_column[x] = metal::max(in_column[x], miss);
  };
  for (const auto &place : CHECKS) {
    const uint x = place[0], y = place[1];
    if (is_blended(x, y)) { check(x, y); continue; }
    // Where the guess bends there already, another pixel of the row and one of the column stand in for it.
    for (uint step = 1; step < SIDE; step++) if (is_blended((x + step) % SIDE, y)) { check((x + step) % SIDE, y); break; }
    for (uint step = 1; step < SIDE; step++) if (is_blended(x, (y + step) % SIDE)) { check(x, (y + step) % SIDE); break; }
  }
  for (uint y = 0; y < SIDE; y++) for (uint x = 0; x < SIDE; x++) {
    const metal::uint2 at = base + metal::uint2{x, y};
    if (!((x | y) & 1) || !frame.has(at) || (done >> (y * SIDE + x) & 1)) continue;
    const size_t pixel = frame.pixel(at);
    Guess blend;
    const float own = frame.is_front(pixel) && !frame.is_split(pixel) ? metal::smoothstep(1.0f, 2.0f, metal::max(blended(x, y, blend), metal::max(in_row[y], in_column[x]))) : 1.0f;
    float *const layers = frame.layers(pixel);
    if (own > 0.0f) {
      compose(at);
      if (own >= 1.0f || !(frame.edge(pixel) >= 0.0f)) continue;
      blend = blend.times(1.0f - own).plus(Guess::of(frame, pixel), own);
    } else {
      memcpy(layers, frame.source + pixel * 4, sizeof(Color));
      layers[NEAR_COC] = frame.coc[pixel];
      layers[NEAR_COVER] = 1.0f; layers[FAR_COVER] = 1.0f;
      frame.seeds[pixel * SEEDS_PER_PIXEL] = 0u;
    }
    memcpy(layers + FAR_COLOR, &blend.color, sizeof blend.color);
    layers[FAR_COC] = blend.coc; frame.edge(pixel) = blend.edge;
  }
}
} // namespace sparse_fill

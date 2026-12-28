// `line_steps` of the shader with a row of its window at once, and the same result to the bit. Without a clear view of the picture
// there the steps in colour do not count: then only the part that is visible is worked out.
//
// build.rs puts this behind the shader's own `line_steps`.
template <class Floats>
AI metal::float4 line_steps(metal::float2 center, float own, float white, constant Params &params, const Floats &source, const Floats &coc, constant _mslBufferSizes &) {
  using Row = metal::vec<float, 8>; using Mask = metal::vec<int, 8>;
  constexpr int ACROSS = 2 * LINE_WINDOW + 4, INNER = ACROSS - 2;
  static_assert(INNER == 8);
  const metal::float4 *const colors = (const metal::float4 *)&source;
  const float *const cocs = (const float *)&coc;
  const int width = params.width, height = params.height;
  const metal::int2 first = metal::cv<metal::int2>(metal::floor(center)) - (LINE_WINDOW + 1);
  // Which pixels of the window can be seen.
  int seen[ACROSS][ACROSS];
  for (int y = 0; y < ACROSS; y++) {
    const int row = first.y + y;
    if (row < 0 || row >= height) { memset(seen[y], 0, sizeof seen[y]); continue; }
    const float *const found = cocs + size_t(row) * width;
    for (int x = 0; x < ACROSS; x++) {
      const int column = first.x + x;
      seen[y][x] = column >= 0 && column < width && own > hides_from(found[column]) ? -1 : 0;
    }
  }
  constexpr Row N = {1, 2, 3, 4, 5, 6, 7, 8};
  const float reach = float(LINE_WINDOW) + 1.5f;
  const Row across = (float(first.x) + N - center.x) / reach;
  Row weights[INNER]; Mask views[INNER];
  float weight_sum = 0.0f, view_sum = 0.0f;
  for (int y = 0; y < INNER; y++) {
    const float down = (float(first.y + 1 + y) - center.y) / reach;
    const Row falloff = __builtin_elementwise_max(1.0f - (across * across + down * down), Row(0.0f));
    weights[y] = falloff * falloff;
    memcpy(&views[y], seen[y + 1] + 1, sizeof views[y]);
    const Row shown = metal::as<Row>(metal::as<Mask>(weights[y]) & views[y]);
    // In the shader's order.
    for (int x = 0; x < INNER; x++) { weight_sum += weights[y][x]; view_sum += shown[x]; }
  }
  metal::float4 steps{0.0f, 0.0f, 0.0f, view_sum};
  if (!(view_sum / weight_sum > LINE_COVERED)) return steps / weight_sum;
  float red[ACROSS][ACROSS], green[ACROSS][ACROSS], blue[ACROSS][ACROSS];
  for (int y = 0; y < ACROSS; y++) for (int x = 0; x < ACROSS; x++) {
    if (!seen[y][x]) { red[y][x] = green[y][x] = blue[y][x] = 0.0f; continue; }
    const metal::float3 tone = toned(colors[size_t(first.y + y) * width + (first.x + x)], white);
    red[y][x] = tone.x; green[y][x] = tone.y; blue[y][x] = tone.z;
  }
  const auto row = []<class T>(const T *from) { metal::vec<T, 8> all; memcpy(&all, from, sizeof all); return all; };
  for (int y = 1; y <= INNER; y++) {
    const Mask whole = views[y - 1] & row(seen[y]) & row(seen[y] + 2) & row(seen[y - 1] + 1) & row(seen[y + 1] + 1) & (weights[y - 1] > 0.0f);
    if (!__builtin_reduce_or(whole)) continue;
    const auto change = [&](const float *more, const float *less) { return 0.5f * (row(more) - row(less)); };
    const Row red_x = change(red[y] + 2, red[y]), green_x = change(green[y] + 2, green[y]), blue_x = change(blue[y] + 2, blue[y]);
    const Row red_y = change(red[y + 1] + 1, red[y - 1] + 1), green_y = change(green[y + 1] + 1, green[y - 1] + 1), blue_y = change(blue[y + 1] + 1, blue[y - 1] + 1);
    const Row weight = metal::as<Row>(metal::as<Mask>(weights[y - 1]) & whole);
    const Row xx = weight * (red_x * red_x + green_x * green_x + blue_x * blue_x), yy = weight * (red_y * red_y + green_y * green_y + blue_y * blue_y);
    const Row xy = weight * (red_x * red_y + green_x * green_y + blue_x * blue_y);
    for (int x = 0; x < INNER; x++) steps += metal::float4{xx[x], yy[x], xy[x], 0.0f};
  }
  return steps / weight_sum;
}

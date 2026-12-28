// `strip_color` of the shader with all steps of the strip at once, and the same result to the bit: only what they add is taken
// one after the other.
//
// build.rs puts this behind the shader's own `strip_color`.
AI metal::float4 strip_color(metal::int2 pixel, metal::int2 seed, constant Params &params, device type_3 const &source, device type_3 const &coc, device type_4 const &seeds_in, constant _mslBufferSizes &sizes) {
  using Floats = metal::vec<float, 8>; using Ints = metal::vec<int, 8>;
  static_assert(STRIP_MOST == 8);
  const metal::float4 *const colors = (const metal::float4 *)&source;
  const float *const cocs = (const float *)&coc;
  const metal::uint *const seeds = (const metal::uint *)&seeds_in;
  const int width = params.width, height = params.height;
  const size_t own = size_t(seed.y) * width + seed.x;
  metal::float4 sum = colors[own];
  if (params.measured != 0u) return sum;
  const float most = STRIP_BRIGHTEST * metal::max(brightest(sum), 0.0f);
  const metal::float2 away = metal::cv<metal::float2>(seed - pixel);
  const float depth = metal::length(away);
  const metal::float2 step = away / metal::max(depth, 1.0f);
  const float seed_coc = cocs[own];
  float begin = 0.0f;
  if (depth < STRIP_FROM + float(STRIP_MOST)) begin = STRIP_FROM * (1.0f - wide_surface(pixel, step, depth, params, coc, seeds_in, sizes));
  constexpr Floats N = {1, 2, 3, 4, 5, 6, 7, 8};
  const Floats share = __builtin_elementwise_min(depth - begin + 1.0f - N, Floats(1.0f));
  const Ints x = seed.x + __builtin_convertvector(__builtin_elementwise_rint(step.x * N), Ints), y = seed.y + __builtin_convertvector(__builtin_elementwise_rint(step.y * N), Ints);
  // The strip ends at the first step that has no share or lies outside.
  const Ints ends = ~((share > 0.0f) & (x >= 0) & (y >= 0) & (x < width) & (y < height));
  Floats found = 0.0f; int count = 0; size_t place[8]; bool is_seed[8];
  for (; count < 8 && !ends[count]; count++) {
    const size_t at = place[count] = size_t(y[count]) * width + x[count];
    found[count] = cocs[at];
    is_seed[count] = (seeds[at * SEEDS_PER_PIXEL + 1u] & IS_SEED) != 0u || (seeds[at * SEEDS_PER_PIXEL] & ~(BESIDE_BLUR | BACK_SEED | IS_SEED)) == (metal::uint(x[count]) | metal::uint(y[count]) << 16u);
  }
  const Floats least = STRIP_STEP + STRIP_SLOPE * N;
  const Floats t = __builtin_elementwise_min(__builtin_elementwise_max((__builtin_elementwise_abs(found - seed_coc) - least) / (2.0f * least - least), Floats(0.0f)), Floats(1.0f));
  const Floats same = share * (1.0f - t * t * (3.0f - 2.0f * t));
  float weight = 1.0f;
  for (int n = 0; n < count; n++) if (is_seed[n]) {
    const metal::float4 color = colors[place[n]];
    metal::float4 dimmed = color * metal::min(most / metal::max(brightest(color), 1.0e-6f), 1.0f);
    dimmed.w = color.w;
    sum += same[n] * dimmed; weight += same[n];
  }
  return sum / weight;
}

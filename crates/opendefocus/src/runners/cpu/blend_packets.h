// `blended_continuation` of the shader, with the same result to the bit. The pixels around a hidden one mostly found the same
// few seeds: of the 33 that are asked, about 20 are different. What a seed gives is worked out once for the pixel, and added
// as often as it was found, in the shader's order.
//
// build.rs puts this behind the shader's own `blended_continuation`.
namespace blend {
using metal::uint;
// The places that are asked around a pixel: direction, and distance for a ring of one pixel.
struct Taps {
  float x[BLEND_TAPS], y[BLEND_TAPS], away[BLEND_TAPS];
  Taps() {
    metal::float2 turn{1.0f, 0.0f};
    for (int k = 0; k < BLEND_TAPS; k++) {
      turn = golden_turn(turn);
      x[k] = turn.x; y[k] = turn.y; away[k] = metal::sqrt((float(k + 1) - 0.5f) / float(BLEND_TAPS));
    }
  }
};
static const Taps TAPS;

// What a seed gives to the pixel.
struct Seed {
  metal::int2 at;
  float detour, coc;
  // How much of it counts, or less than 0 where that depends on who asks.
  float share;
  // Parts of its weight.
  float fade, relative, square, shown, hold, glow;
  metal::float4 color, blur;
  bool counts, is_known;
};
// Seeds of one kind that were asked for.
struct Known {
  int count = 0;
  uint words[BLEND_TAPS + 8];
  Seed seeds[BLEND_TAPS + 1];
};

struct Asker {
  metal::int2 pixel;
  float ring, around, own;
  bool use_focus;
  constant Params &params; device type_3 const &source, &coc; device type_4 const &seeds_in; device type_3 const &prepared; constant _mslBufferSizes &sizes;
  metal::float4 color = 0.0f, blurs = 0.0f;
  float coc_sum = 0.0f, weight_sum = 0.0f, light_sum = 0.0f;

  size_t index(metal::int2 at) const { return size_t(at.y) * params.width + at.x; }

  // The seed `word` of `known`, worked out as far as its place goes.
  AI Seed &find(Known &known, uint word, bool focused, float reach) const {
    using Words = metal::vec<uint, 8>;
    for (int k = 0; k < known.count; k += 8) {
      Words some; memcpy(&some, known.words + k, sizeof some);
      const auto same = some == word;
      if (!__builtin_reduce_or(same)) continue;
      for (int i = k; i < known.count; i++) if (known.words[i] == word) return known.seeds[i];
    }
    known.words[known.count] = word;
    Seed &seed = known.seeds[known.count++];
    place(seed, word, focused, reach);
    return seed;
  }

  void place(Seed &seed, uint word, bool focused, float reach) const {
    seed.at = unpack_seed(word); seed.counts = false; seed.is_known = false; seed.share = 1.0f; seed.detour = 0.0f;
    if (seed.at.x < 0) { seed.share = 0.0f; return; }
    seed.detour = seed_detour(word, seed.at, focused, params, coc, prepared, sizes);
    const float distance = metal::length(metal::cv<metal::float2>(seed.at - pixel)) + seed.detour;
    seed.counts = !(distance > reach);
    const uint there = uint(index(seed.at));
    if (focused) seed.share = focused_share(signed_coc(there, params, coc, prepared, sizes), params);
    else if (use_focus) seed.share = is_split(there, params, prepared, sizes) && foreground(signed_coc(there, params, coc, prepared, sizes), params) ? -1.0f : far_alone(coc[there]);
    if (!seed.counts) return;
    seed.fade = metal::max(1.0f - metal::smoothstep(BLEND_FADE_START * reach, reach, distance), BLEND_MIN_WEIGHT);
    seed.relative = 1.0f - metal::smoothstep(1.0f, BLEND_RELATIVE_REACH, distance / ring);
    seed.square = metal::max(distance * distance, 1.0f);
  }

  // Its colour and blur, as in `add_continuation_seed`.
  __attribute__((noinline)) void look(Seed &seed, bool focused) const {
    seed.is_known = true;
    const uint there = uint(index(seed.at));
    const float seed_blur = coc[there];
    const float *const layers = (const float *)&prepared + size_t(there) * 12;
    const float kind = ((const float *)&prepared)[size_t(params.width) * params.height * 12 + there];
    const bool in_front = focused && seed_blur >= 0.0f;
    const bool is_back = is_split(there, params, prepared, sizes) && (!in_front || kind == SPLIT_IN_FRONT);
    const float hidden = is_back ? metal::abs(layers[9]) : seed_blur;
    seed.shown = 1.0f;
    if (hidden < 0.0f && params.measured != 0u) seed.shown = beyond(hidden, own);
    if (in_front) {
      if (own <= hides_from(hidden)) { seed.counts = false; return; }
      seed.shown = hidden_share(hidden, own);
    }
    if (is_back) {
      memcpy(&seed.color, layers + 4, sizeof seed.color);
      seed.coc = layers[9];
    } else {
      const float distance = metal::length(metal::cv<metal::float2>(seed.at - pixel)) + seed.detour;
      seed.color = strip_color(pixel, seed.at, params, source, coc, seeds_in, sizes);
      if (params.measured != 0u) seed.color = verge_color(seed.color, seed_blur, metal::cv<metal::float2>(seed.at), metal::cv<metal::float2>(pixel - seed.at) / metal::max(distance, 1.0f), distance, own, params, source, coc, prepared, sizes);
      seed.coc = in_front ? -seed_blur : seed_blur;
    }
    seed.hold = 1.0f;
    if (params.measured != 0u) {
      const float held = in_front && is_back ? 1.0f : metal::smoothstep(BRIGHT_DEPTH.x, BRIGHT_DEPTH.y, ring);
      seed.hold = 1.0f + held * brightest(seed.color) / (AROUND_WHITE * around);
    }
    seed.glow = color_light(seed.color, around);
    const float size = metal::abs(seed.coc);
    seed.blur = metal::float4{seed.glow * size, seed.glow, (in_front ? 1.0f : -1.0f) * size, 1.0f};
  }

  AI void add(Seed &seed, float share, bool focused) {
    if (!(share > 0.0f) || !seed.counts) return;
    float weight = share * seed.fade * seed.relative / seed.square;
    if (weight <= 0.0f) return;
    if (!seed.is_known) { look(seed, focused); if (!seed.counts) return; }
    weight /= seed.hold;
    const float light = seed.shown * weight * seed.glow;
    blurs += weight * seed.blur;
    weight *= seed.shown;
    color += weight * seed.color; coc_sum += light * seed.coc;
    light_sum += light; weight_sum += weight;
  }
};
}

Continuation blended_continuation(metal::int2 pixel, float ring, bool use_focus, float far_reach, float focus_reach, float around, thread metal::float2 &blur, constant Params &params, device type_3 const &source, device type_3 const &coc, device type_4 const &seeds_in, device type_3 const &prepared, constant _mslBufferSizes &sizes) {
  const int width = params.width, height = params.height;
  blend::Asker asker{pixel, ring, around, coc[size_t(pixel.y) * width + pixel.x], use_focus, params, source, coc, seeds_in, prepared, sizes};
  int places[BLEND_TAPS + 1], columns[BLEND_TAPS + 1], rows[BLEND_TAPS + 1];
  places[0] = pixel.y * width + pixel.x; columns[0] = pixel.x; rows[0] = pixel.y;
  const float wide = ring * BLEND_SPREAD;
  for (int k = 0; k < BLEND_TAPS; k++) {
    const float away = wide * blend::TAPS.away[k];
    const int x = pixel.x + int(__builtin_rintf(blend::TAPS.x[k] * away)), y = pixel.y + int(__builtin_rintf(blend::TAPS.y[k] * away));
    columns[k + 1] = x; rows[k + 1] = y;
    places[k + 1] = metal::clamp(y, 0, height - 1) * width + metal::clamp(x, 0, width - 1);
  }
  const metal::uint *const seeds = (const metal::uint *)&seeds_in;
  blend::Known far_seeds, focused_seeds;
  for (int k = 0; k <= BLEND_TAPS; k++) {
    const metal::uint *const words = seeds + size_t(places[k]) * SEEDS_PER_PIXEL;
    blend::Seed &far = asker.find(far_seeds, words[0], false, far_reach);
    if (!use_focus) { asker.add(far, far.share, false); continue; }
    blend::Seed &focused = asker.find(focused_seeds, words[1] & ~(BESIDE_BLUR | IS_SEED), true, focus_reach);
    float share = far.share;
    if (far.at.x >= 0 && focused.at.x < 0) share = 1.0f;
    else if (share < 0.0f) share = open_share(metal::int2{columns[k], rows[k]}, far.at, focused.at, metal::float2{far.detour, focused.detour}, asker.own, params, coc, prepared, sizes);
    asker.add(far, share, false);
    asker.add(focused, focused.share, true);
  }
  Continuation found{asker.color, asker.coc_sum};
  if (asker.weight_sum <= 0.0f) return found;
  blur = metal::float2{asker.blurs.x, asker.blurs.z} / metal::float2{asker.blurs.y, asker.blurs.w};
  return {asker.color / asker.weight_sum, asker.coc_sum / asker.light_sum};
}

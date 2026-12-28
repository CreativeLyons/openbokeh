// Runs a pass of `jump_flood` for eight pixels at once, with the same result as the shader to the bit.
//
// After the first passes most pixels hold a seed that none of their neighbours can beat: what those hold lies farther away,
// or is the same one. The plain distance alone tells, without looking anything up at the seed, as a detour only makes it
// longer. What is left is looked up. Seeds that stand for the back of their pixel are rare, and measured by the shader's own
// functions.
//
// build.rs includes this in front of the wrapper of `jump_flood`.
namespace flood {
using metal::uint;
// Pixels at once.
constexpr int LANES = 8;
using Floats = metal::vec<float, LANES>;
using Ints = metal::vec<int, LANES>;
using Words = metal::vec<uint, LANES>;
// These match the shader: the word without a seed, the bits beside a position, `FAR_ALONE` and `BACK_DETOUR`.
constexpr uint NO_PLACE = 0x3fff7fffu, BESIDE = 0x8000u, BACK = 0x40000000u, SEED = 0x80000000u;
constexpr float ALONE_FROM = 2.0f, ALONE_TO = 6.0f, DETOUR = 4.0f, NEVER = 3.402823e+38f;
// A little less than 1: the distance with a detour is rounded, and must not come out below what this makes of the plain one.
constexpr float ROUNDED = 0.999998f;

// What a pass reads and writes.
struct Frame {
  const uint *in;
  uint *out;
  const float *coc;
  int width, height, step;
};

AI Floats pick(Ints mask, Floats yes, Floats no) { return metal::as<Floats>((metal::as<Ints>(yes) & mask) | (metal::as<Ints>(no) & ~mask)); }
AI Words pick(Ints mask, Words yes, Words no) { return (yes & metal::as<Words>(mask)) | (no & ~metal::as<Words>(mask)); }
AI bool any(Ints mask) { return __builtin_reduce_or(mask) != 0; }
AI Floats greatest(Floats a, Floats b) { return __builtin_elementwise_max(a, b); }

// The far and the focused seeds of eight pixels from `x` on in a row that starts at `row`, none outside the frame.
AI void load(const uint *row, int x, int width, Words &far, Words &focus) {
  if (x >= 0 && x + LANES <= width) {
    Words a, b;
    memcpy(&a, row + 2 * x, sizeof a); memcpy(&b, row + 2 * x + LANES, sizeof b);
    far = __builtin_shufflevector(a, b, 0, 2, 4, 6, 8, 10, 12, 14); focus = __builtin_shufflevector(a, b, 1, 3, 5, 7, 9, 11, 13, 15);
    return;
  }
  for (int i = 0; i < LANES; i++) {
    const bool inside = x + i >= 0 && x + i < width;
    far[i] = inside ? row[2 * (x + i)] : NO_PLACE; focus[i] = inside ? row[2 * (x + i) + 1] : NO_PLACE;
  }
}

AI Ints column_of(Words seed) { return metal::as<Ints>(seed & 0x7fffu); }
AI Ints row_of(Words seed) { return metal::as<Ints>((seed >> 16) & 0x3fffu); }

// Squared distances to `seed`, without any detour.
AI Floats plain_distance2(Words seed, Ints x, Ints y) {
  const Floats dx = __builtin_convertvector(column_of(seed) - x, Floats), dy = __builtin_convertvector(row_of(seed) - y, Floats);
  return dx * dx + dy * dy;
}

// Circles of confusion at the seeds of the lanes in `wanted`, and how far each surface has left the focused seeds.
struct Looked { Floats coc, detour; };
AI Looked look(const Frame &frame, Words seed, Ints wanted) {
  Floats coc = 0.0f;
  for (int i = 0; i < LANES; i++) if (wanted[i]) {
    coc[i] = frame.coc[size_t((seed[i] >> 16) & 0x3fffu) * frame.width + (seed[i] & 0x7fffu)];
  }
  // As `detour_of(focused_share(signed_coc(pixel)))`, where the search has no signs but those of the CoC itself. A surface in
  // front of the focal plane has no detour.
  const Ints is_far = coc < 0.0f;
  Floats detour = 0.0f;
  if (any(is_far & wanted)) {
    const Floats t = __builtin_elementwise_min(greatest((__builtin_elementwise_abs(coc) - ALONE_FROM) / (ALONE_TO - ALONE_FROM), Floats(0.0f)), Floats(1.0f));
    const Floats alone = t * t * (3.0f - 2.0f * t);
    detour = pick(is_far, DETOUR * (1.0f / greatest(1.0f - alone, Floats(1.0e-3f)) - 1.0f), Floats(0.0f));
  }
  return {coc, detour};
}

// Runs the pass for the pixels from `x` on in row `y`. `far_distance2`, `focused_distances2`, `focused_coc` and `is_whole`
// are those of the shader, for one seed.
template <class Far, class Focused, class Coc, class Whole>
AI void eight(const Frame &frame, int x, int y, const Far &far_distance2, const Focused &focused_distances2, const Coc &focused_coc, const Whole &is_whole) {
  static constexpr Ints COUNT = {0, 1, 2, 3, 4, 5, 6, 7};
  const Ints xs = COUNT + x, ys = Ints(y), real = xs < frame.width;
  const uint *row = frame.in + size_t(y) * frame.width * 2;
  Words far, own;
  load(row, x, frame.width, far, own);
  Floats coc = 0.0f;
  if (x + LANES <= frame.width) memcpy(&coc, frame.coc + size_t(y) * frame.width + x, sizeof coc);
  else for (int i = 0; x + i < frame.width; i++) coc[i] = frame.coc[size_t(y) * frame.width + x + i];
  const Words marks = own & (BESIDE | SEED);
  Words focus = own & ~(BESIDE | SEED);
  const auto place = [&](int lane) { return metal::int2{x + lane, y}; };
  const auto seed_at = [](Words words, int lane) { return metal::int2{int(words[lane] & 0x7fffu), int((words[lane] >> 16) & 0x3fffu)}; };

  // How far the seeds are that the pixels hold.
  Floats far_best = pick((far & ~BACK) == NO_PLACE, Floats(NEVER), plain_distance2(far, xs, ys));
  const Ints far_backs = ((far & BACK) != 0u) & ((far & ~BACK) != NO_PLACE) & real;
  if (any(far_backs)) for (int i = 0; i < LANES; i++) if (far_backs[i]) far_best[i] = far_distance2(BACK, seed_at(far, i), place(i));
  const Ints hides = coc > 0.5f, beside = (own & BESIDE) != 0u;
  const Words self = metal::as<Words>(xs) | (metal::as<Words>(ys) << 16);
  Ints held = ((focus & ~BACK) != NO_PLACE) & real;
  const Ints itself = ((focus & ~BACK) == self) & hides;
  Ints backs = held & ((focus & BACK) != 0u);
  if (any(itself & held)) {
    held &= ~itself | backs;
    const Ints unsure = itself & backs;
    if (any(unsure)) for (int i = 0; i < LANES; i++) if (unsure[i] && is_whole(seed_at(focus, i))) held[i] = 0;
  }
  Floats first = NEVER, second = NEVER;
  if (any(held)) {
    const Floats square = plain_distance2(focus, xs, ys);
    const Floats distance = __builtin_elementwise_sqrt(square) + look(frame, focus, held & ~backs).detour;
    first = second = pick(held, distance * distance, Floats(NEVER));
    if (any(held & backs)) for (int i = 0; i < LANES; i++) if (held[i] && backs[i]) {
      const metal::float2 both = focused_distances2(BACK, seed_at(focus, i), place(i));
      first[i] = both.x; second[i] = both.y;
    }
  }
  const Ints asks = hides | beside;
  const Floats least = 2.0f * coc + 0.5f;

  // Nothing is nearer than a seed in the pixel itself.
  if (any(((far_best > 0.0f) | (first > 0.0f) | (second > 0.0f)) & real)) for (int oy = -1; oy <= 1; oy++) {
    const int sy = y + oy * frame.step;
    if (sy < 0 || sy >= frame.height) continue;
    const uint *other_row = frame.in + size_t(sy) * frame.width * 2;
    for (int ox = -1; ox <= 1; ox++) {
      const int sx = x + ox * frame.step;
      if ((ox == 0 && oy == 0) || sx + LANES <= 0 || sx >= frame.width) continue;
      Words other_far, other;
      load(other_row, sx, frame.width, other_far, other);

      const Floats square = plain_distance2(other_far, xs, ys);
      Ints nearer = (square * ROUNDED < far_best) & ((other_far & ~BACK) != NO_PLACE) & real;
      if (any(nearer)) {
        Floats distance2 = square;
        const Ints is_back = nearer & ((other_far & BACK) != 0u) & (other_far != far);
        if (any(is_back)) for (int i = 0; i < LANES; i++) if (is_back[i]) distance2[i] = far_distance2(BACK, seed_at(other_far, i), place(i));
        nearer &= (distance2 < far_best) & (is_back | ((other_far & BACK) == 0u));
        far_best = pick(nearer, distance2, far_best); far = pick(nearer, other_far, far);
      }

      // What the neighbour holds, then the neighbour itself.
      const Words other_self = metal::as<Words>(xs + ox * frame.step) | (metal::as<Words>(Ints(sy)) << 16);
      const Words holds = other & ~(BESIDE | SEED);
      const Ints passes_itself = metal::as<Ints>((other & SEED) != 0u) & ((holds & ~BACK) != other_self);
      for (int k = 0; k < 2; k++) {
        const Words candidate = k == 0 ? holds : other_self;
        const Floats plain2 = plain_distance2(candidate, xs, ys);
        Ints open = (plain2 * ROUNDED < greatest(first, second)) & real & ((candidate != focus) | (first == NEVER));
        open &= k == 0 ? (candidate & ~BACK) != NO_PLACE : passes_itself;
        if (!any(open)) continue;
        const Ints is_back = open & ((candidate & BACK) != 0u), is_plain = open & ~is_back;
        if (any(is_plain)) {
          const Looked found = look(frame, candidate, is_plain);
          const Ints fits = ~asks | (beside & (found.coc <= least)) | (~beside & (coc > 2.0f * found.coc + 0.5f));
          const Floats distance = __builtin_elementwise_sqrt(plain2) + found.detour, distance2 = distance * distance;
          const Ints wins = is_plain & fits & (distance2 < first);
          first = pick(wins, distance2, first); second = pick(wins, distance2, second); focus = pick(wins, candidate, focus);
        }
        if (any(is_back)) for (int i = 0; i < LANES; i++) if (is_back[i]) {
          const metal::int2 seed = seed_at(candidate, i);
          if (asks[i]) {
            const float found = focused_coc(BACK, seed);
            if (!(beside[i] ? found <= least[i] : coc[i] > 2.0f * found + 0.5f)) continue;
          }
          const metal::float2 both = focused_distances2(BACK, seed, place(i));
          const bool both_backs = (focus[i] & BACK) != 0u && !is_whole(seed) && !is_whole(seed_at(focus, i));
          if (both_backs ? both.y < second[i] : both.x < first[i]) { first[i] = both.x; second[i] = both.y; focus[i] = candidate[i]; }
        }
      }
    }
  }
  focus |= marks;
  uint *out = frame.out + (size_t(y) * frame.width + x) * 2;
  if (x + LANES <= frame.width) {
    const Words a = __builtin_shufflevector(far, focus, 0, 8, 1, 9, 2, 10, 3, 11), b = __builtin_shufflevector(far, focus, 4, 12, 5, 13, 6, 14, 7, 15);
    memcpy(out, &a, sizeof a); memcpy(out + LANES, &b, sizeof b);
  } else for (int i = 0; x + i < frame.width; i++) { out[2 * i] = far[i]; out[2 * i + 1] = focus[i]; }
}
}

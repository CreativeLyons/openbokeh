// `span_plane` of the shader, with the same result to the bit. Of about a hundred pairs of places the surface counts that explains
// most of what shows. One that can no longer beat the best so far is left early, and the search begins with the pair that won
// last on this thread, which is mostly near the best one.
//
// build.rs puts this behind the shader's own `span_plane`.
namespace plane {
using metal::float2; using metal::float4; using metal::uint;
constexpr int MOST = 2 * SPAN_PLACES;
// Sums of up to `MOST` parts are off by far less than this.
constexpr float SLACK = 0.01f;
// How many places are counted between two looks at what is still possible.
constexpr int BLOCK = 12;

AI float4 on(float4 height) { return 1.0f - metal::clamp((metal::abs(height) - SPAN_FLAT) / SPAN_FLAT, float4(0.0f), float4(1.0f)); }
AI float4 part(metal::vec<int, 4> mask, float4 value) { return metal::as<float4>(mask & metal::as<metal::vec<int, 4>>(value)); }

// Whether none of the four can reach `most`.
AI bool is_lost(float4 possible, float most) { return !__builtin_reduce_or(possible + SLACK >= most); }

struct Places { float x[MOST + 2], y[MOST + 2], blur[MOST + 2]; int count; };

// What each of four planes through one place explains, or less than `most` of those that explain less.
AI float4 explained(const Places &places, float2 origin, float blur, float4 slope_x, float4 slope_y, float most) {
  float4 heights[MOST + 2], shown = 0.0f, above = 0.0f, below = 0.0f, above_count = 0.0f, below_count = 0.0f;
  const int count = places.count;
  for (int k = 0; k < count;) {
    for (const int to = metal::min(k + BLOCK, count); k < to; k++) {
      const float away_x = places.x[k] - origin.x, away_y = places.y[k] - origin.y;
      const float4 height = (places.blur[k] - blur) - (slope_x * away_x + slope_y * away_y);
      heights[k] = height;
      const auto is_above = height > SPAN_OFF, is_below = height < -SPAN_OFF;
      shown += on(height);
      above += part(is_above, metal::min(height, float4(4.0f)));
      below += part(is_below, metal::max(height, float4(-4.0f)));
      above_count += part(is_above, float4(1.0f));
      below_count += part(is_below, float4(1.0f));
    }
    // The other surface explains places on one side only.
    if (is_lost(shown + metal::max(above_count, below_count) + float(count - k), most)) return float4(-1.0f);
  }
  const auto rises = above_count >= below_count;
  const float4 other = rises ? above / metal::max(above_count, float4(1.0f)) : below / metal::max(below_count, float4(1.0f));
  const float4 way = rises ? float4(1.0f) : float4(-1.0f), far = other * way;
  float4 left = metal::max(above_count, below_count);
  for (int k = 0; k < count;) {
    for (const int to = metal::min(k + BLOCK, count); k < to; k++) {
      const float4 height = heights[k] * way;
      const auto counts = height > SPAN_OFF;
      shown += part(counts, on(height - far));
      left -= part(counts, float4(1.0f));
    }
    if (is_lost(shown + left, most)) return float4(-1.0f);
  }
  return shown;
}
} // namespace plane

template <class Words, class Floats>
SpanPlane span_plane(const Words &positions, const Floats &blurs, const Words &shown, const Floats &shown_blurs, int shown_count, metal::float2 step, float rise, thread float &most) {
  using namespace plane;
  Places places;
  places.count = shown_count;
  for (int k = 0; k < shown_count; k++) {
    const uint packed = shown.inner[k] - 1u;
    places.x[k] = float(packed & 0xffffu); places.y[k] = float(packed >> 16); places.blur[k] = shown_blurs.inner[k];
  }
  int starts[SPAN_PAIRS], ends[SPAN_PAIRS + 2], start_count = 0, end_count = 0;
  for (int pair = 0; pair < SPAN_PAIRS; pair++) {
    const int first = SPAN_PAIRED / 2 + pair * SPAN_PAIRED;
    if (positions.inner[first] != 0u) starts[start_count++] = first;
    if (positions.inner[SPAN_PLACES + first] != 0u) ends[end_count++] = SPAN_PLACES + first;
  }
  SpanPlane best{};
  const int fours = (end_count + 3) / 4, all = start_count * fours;
  static thread_local int last = 0;
  const int guess = last < all ? last : 0;
  int best_four = all;
  for (int turn = 0; turn < all; turn++) {
    const int four = turn == 0 ? guess : turn <= guess ? turn - 1 : turn, first = starts[four / fours];
    const float2 origin = span_position(positions.inner[first]);
    const float blur = blurs.inner[first];
    float4 slope_x = 0.0f, slope_y = 0.0f, is_pair = 0.0f;
    for (int end = 0, at = 4 * (four % fours); end < 4 && at < end_count; end++, at++) {
      const float2 over = span_position(positions.inner[ends[at]]) - origin;
      const float area = step.x * over.y - step.y * over.x;
      if (metal::abs(area) < 1.0f) continue;
      const float gain = blurs.inner[ends[at]] - blur;
      slope_x[end] = (rise * over.y - step.y * gain) / area;
      slope_y[end] = (step.x * gain - rise * over.x) / area;
      is_pair[end] = 1.0f;
    }
    const float4 found = explained(places, origin, blur, slope_x, slope_y, most) * is_pair;
    // The first of the best ones.
    for (int end = 0; end < 4; end++) {
      if (found[end] > most || (found[end] == most && most > 0.0f && four < best_four)) {
        most = found[end]; best_four = four;
        best.position = origin; best.coc = blur; best.slope = float2{slope_x[end], slope_y[end]};
      }
    }
  }
  if (all > 0) last = best_four < all ? best_four : 0;
  return best;
}

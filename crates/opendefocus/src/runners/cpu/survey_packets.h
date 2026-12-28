// Two searches of the shader that mostly find nothing: `seen_behind_edge` looks for split pixels in front of the focal plane, and
// `scrap_blur` for light from far behind it. One look at the surroundings of a workgroup tells for all of its pixels whether there
// is any. Only then the shader's own functions search.
//
// The marks of split pixels, their backs and all circles of confusion stay as they are during the pass, so that it does not matter
// what other threads have done. sparse_fill.h tells which workgroup is next. build.rs puts this behind the shader's own
// `seen_behind_edge`, and scrap_packets.h behind its `scrap_blur`.
namespace survey {
constexpr int GROUP = 8;
// How far the two searches look, in whole pixels.
static const int EDGE_REACH = int(SEEN_BLUR + SEEN_MARGIN + SEEN_FADE), LIGHT_REACH = int(SCRAP_LIGHT_REACH);
enum Answer : signed char { UNKNOWN, NO, YES };
struct Survey { metal::int2 base; Answer edge, light; };
static thread_local Survey around;

AI void start(metal::uint2 base) { around = {metal::int2{int(base.x), int(base.y)}, UNKNOWN, UNKNOWN}; }
AI bool holds(metal::int2 at) { return at.x >= around.base.x && at.y >= around.base.y && at.x < around.base.x + GROUP && at.y < around.base.y + GROUP; }

// Whether `test` is true for eight pixels at once, given the first, somewhere up to `reach` pixels around the workgroup. It may get
// a few pixels more, all of them inside the picture.
template <class Test> bool any_around(int reach, constant Params &params, const Test &test) {
  const int width = params.width, height = params.height;
  const int left = metal::max(around.base.x - reach, 0), right = metal::min(around.base.x + GROUP + reach, width);
  if (right - left < 8) return true;
  for (int y = metal::max(around.base.y - reach, 0); y < metal::min(around.base.y + GROUP + reach, height); y++) {
    for (int x = left; x < right; x += 8) if (test(size_t(y) * width + metal::min(x, right - 8))) return true;
  }
  return false;
}
AI metal::vec<float, 8> eight(const float *from) { metal::vec<float, 8> all; memcpy(&all, from, sizeof all); return all; }
} // namespace survey

float seen_behind_edge(metal::int2 position, float own, constant Params &params, device type_3 const &coc, device type_3 const &prepared, constant _mslBufferSizes &sizes) {
  using namespace survey;
  if (params.measured == 0u) return 0.0f;
  if (holds(position)) {
    if (around.edge == UNKNOWN) {
      const float *const edges = (const float *)&prepared + size_t(params.width) * params.height * 12u;
      around.edge = any_around(EDGE_REACH, params, [&](size_t at) { return bool(__builtin_reduce_or(eight(edges + at) == SPLIT_IN_FRONT)); }) ? YES : NO;
    }
    if (around.edge == NO) return 0.0f;
  }
  return seen_behind_edge_one(position, own, params, coc, prepared, sizes);
}

// `scrap_blur` of the shader, only where there is light from far behind the focal plane; see survey_packets.h.
//
// build.rs puts this behind the shader's own `scrap_blur`.
float scrap_blur(metal::int2 pixel, constant Params &params, device type_3 const &coc, device type_3 const &prepared, device type_3 const &around_places, constant _mslBufferSizes &sizes) {
  using namespace survey;
  if (params.measured == 0u) return 0.0f;
  if (holds(pixel)) {
    if (around.light == UNKNOWN) {
      const float *const layers = (const float *)&prepared, *const edges = layers + size_t(params.width) * params.height * 12u, *const cocs = (const float *)&coc;
      around.light = any_around(LIGHT_REACH, params, [&](size_t at) {
        const auto is_split = eight(edges + at) <= SPLIT_PIXEL;
        if (__builtin_reduce_or(~is_split & (eight(cocs + at) < -SCRAP_FAR.x))) return true;
        if (__builtin_reduce_or(is_split)) for (int k = 0; k < 8; k++) if (is_split[k] && layers[(at + k) * 12u + 9u] < -SCRAP_FAR.x) return true;
        return false;
      }) ? YES : NO;
    }
    if (around.light == NO) return 0.0f;
  }
  return scrap_blur_one(pixel, params, coc, prepared, around_places, sizes);
}

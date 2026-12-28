// `scouted` of the shader with the same result to the bit: nearly all scouts found nothing, and those add nothing.
//
// build.rs puts this behind the shader's own `scouted`.
float scouted(metal::int2 pixel, constant Params &params, device type_6 &kept_edges, constant _mslBufferSizes &) {
  constexpr int ACROSS = 2 * SCOUT_REACH;
  using Words = metal::vec<metal::uint, ACROSS>;
  const int columns = (params.width + SCOUT_CELL - 1u) / SCOUT_CELL, rows = (params.height + SCOUT_CELL - 1u) / SCOUT_CELL;
  const metal::float2 place = (metal::cv<metal::float2>(pixel) - float(SCOUT_CELL / 2u)) / float(SCOUT_CELL);
  const metal::int2 first = metal::cv<metal::int2>(metal::floor(place)) - SCOUT_REACH + 1;
  const metal::uint *const scouts = (const metal::uint *)&kept_edges + size_t(KEPT_EDGES) * KEPT_WORDS;
  const int from = metal::max(first.x, 0), to = metal::min(first.x + ACROSS, columns);
  float sum = 0.0f;
  for (int y = metal::max(first.y, 0); y < metal::min(first.y + ACROSS, rows); y++) {
    const metal::uint *const row = scouts + size_t(y) * columns;
    if (to - from == ACROSS) { Words all; memcpy(&all, row + from, sizeof all); if (__builtin_reduce_or(all) == 0u) continue; }
    for (int x = from; x < to; x++) {
      if (row[x] == 0u) continue;
      const metal::float2 away = 1.0f - metal::abs(metal::float2{float(x), float(y)} - place) / float(SCOUT_REACH);
      sum += away.x * away.y * metal::as<float>(row[x]);
    }
  }
  return SCOUT_GAIN * sum / float(SCOUT_REACH * SCOUT_REACH);
}

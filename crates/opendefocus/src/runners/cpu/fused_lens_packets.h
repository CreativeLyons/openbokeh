// The gather, the fill and the hidden sources of a disc in one walk of the far tree, for the lenses of lens_packets.h:
// cat's eye, barn doors, astigmatism and pixels that aren't square. fill_packets.h includes this in the kernels that have more than
// plain discs. The model for plain discs is fused_packets.h.
//
// Spherical aberration still takes the three walks. One walk is right for it too, and nearer to the sum of every single
// source, but the GPU takes three as well, and the two devices have to give the same picture.
//
// The lens weighs the colours, as `run_discs<FAR>` does, and the fill counts every aperture as its plain disc, as
// `fill_bins` does. So each source has two weights, and each pixel settles the nodes for the two on their own. Colours go
// to the bins with the rising sums, which split a node between two bins without rounding. Change them together.
#include "fused_bins.h"
namespace packets {
// What the lens effects make of a place in the picture. It is the same from every pixel, so the powers are taken once
// instead of for each: `Lens::move` and `Lens::opacity`.
struct Spot {
  float powered_x = 0.0f, powered_y = 0.0f, way_x = 0.0f, way_y = 0.0f, eye_x = 0.0f, eye_y = 0.0f;
  static AI float power(float value, float exponent) { return exponent == 1.0f ? value : metal::sign(value) * metal::pow(metal::abs(value), exponent); }
  AI Spot(const Lists &lists, float x, float y, float coc, bool eye) {
    const Lens &at = lists.at;
    const int column = int(2.0f * x), row = int(2.0f * y);
    const float from_x = at.region.x + x - at.center.x, from_y = at.region.y + y - at.center.y;
    if (at.warped) {
      if (lists.ready) { powered_x = lists.warp_x[column]; powered_y = lists.warp_y[row]; }
      else { powered_x = power(from_x / at.normalizer.x, at.warp_exponent); powered_y = power(from_y / at.normalizer.y, at.warp_exponent); }
      const float shown_x = from_x * at.sx, shown_y = from_y * at.sy;
      const float inverse_length = shown_x == 0.0f && shown_y == 0.0f ? 0.0f : 1.0f / metal::sqrt(shown_x * shown_x + shown_y * shown_y);
      way_x = shown_x * inverse_length; way_y = shown_y * inverse_length;
    }
    if (eye) {
      const float share = metal::min(metal::max(metal::abs(coc * 0.2f), 0.0f), 1.0f);
      if (lists.ready && share == 1.0f) { eye_x = at.inverse * lists.eye_x[column]; eye_y = at.inverse * lists.eye_y[row]; return; }
      eye_x = at.inverse * power(from_x / at.normalizer.x * at.inverse_y * share, at.exponent_x) * at.amount;
      eye_y = at.inverse * power(from_y / at.normalizer.y * at.inverse_y * share, at.exponent_y) * at.amount;
    }
  }
  // `Lens::offset` of this place, at `dx`, `dy` from the pixels.
  AI void offset(const Lens &at, F px, F py, F dx, F dy, F &ox, F &oy) const {
    const F warp_x = dx * at.sx * at.warp, warp_y = dy * at.sy * at.warp;
    if (at.turned) { const F along = way_x * warp_x + way_y * warp_y; ox = along * powered_x; oy = along * powered_y; }
    else { const F across = way_x * -warp_y + way_y * warp_x; ox = across * powered_y; oy = across * -powered_x; }
    const F real_x = at.region.x + px, real_y = at.region.y + py;
    const float screen_x = (real_x[0] + dx[0] - at.center.x) / at.normalizer.x * at.inverse_y, screen_y = (real_y[0] + dy[0] - at.center.y) / at.normalizer.y * at.inverse_y;
    const I still = (real_x - screen_x == 0.0f) & (real_y - screen_y == 0.0f);
    ox = either(still, F(0.0f), ox * at.back_x); oy = either(still, F(0.0f), oy * at.back_y);
  }
  // Where a source at `x`, `y` from a pixel, both corrected for the aspect, seems to lie.
  AI metal::float2 moved(const Lens &at, float x, float y) const {
    const float along = (at.turned ? way_x * x + way_y * y : way_y * x - way_x * y) * at.warp;
    return at.turned ? metal::float2{x + along * powered_x, y + along * powered_y} : metal::float2{x + along * powered_y, y - along * powered_x};
  }
  AI F moved_length(const Lens &at, F x, F y) const {
    const F along = (at.turned ? way_x * x + way_y * y : way_y * x - way_x * y) * at.warp;
    return at.turned ? length(x + along * powered_x, y + along * powered_y) : length(x + along * powered_y, y - along * powered_x);
  }
  // `Lens::opacity` of this place for discs of `coc`, on the far side.
  AI F opacity(const Lens &at, F dx, F dy, float coc) const {
    const float cut = 2.0f / -(coc + metal::max(1.0f - 0.25f * coc, 0.0f));
    const F ax = dx * at.sx * cut + eye_x, ay = dy * at.sy * cut + eye_y, mask = 1.0f - (ax * ax + ay * ay) * 0.25f;
    if (at.softness == 0.0f) return either(mask > 0.0f, F(1.0f), F(0.0f));
    return metal::min(metal::max(mask / (at.softness * 0.5f), F(0.0f)), F(1.0f));
  }
};
// How the astigmatism moves the sources of a node: as the one in its middle, `spot`, and any other by at most the part
// `off` of its distance more or less. No source moves by more than the part `most` of its distance.
struct NodeWarp {
  Spot spot; float most, off;
  AI NodeWarp(const Lists &lists, float left, float top, float right, float bottom, float radius) : spot(lists, 0.5f * (left + right), 0.5f * (top + bottom), 1.0f, false) {
    const Lens &at = lists.at;
    const Spot first(lists, left, top, 1.0f, false), last(lists, right, bottom, 1.0f, false);
    const auto span = [](float x, float y) { return metal::sqrt(x * x + y * y); };
    const float high = span(metal::max(metal::abs(first.powered_x), metal::abs(last.powered_x)), metal::max(metal::abs(first.powered_y), metal::abs(last.powered_y)));
    const float other = span(metal::max(metal::abs(first.powered_x - spot.powered_x), metal::abs(last.powered_x - spot.powered_x)),
                             metal::max(metal::abs(first.powered_y - spot.powered_y), metal::abs(last.powered_y - spot.powered_y)));
    const float from_x = (at.region.x + 0.5f * (left + right) - at.center.x) * at.sx, from_y = (at.region.y + 0.5f * (top + bottom) - at.center.y) * at.sy, distance = span(from_x, from_y);
    // The way to the middle of the lens turns by at most the angle that the node takes up from there.
    const float turn = radius < 0.5f * distance ? 1.2f * radius / distance : 2.0f;
    most = at.warp * high * 1.0001f; off = at.warp * (other + high * turn) * 1.0001f;
  }
};
// The cat's eye for a node, seen from all pixels: 1 where it leaves the node open for all, -1 where it shuts it out.
AI int eye_class(const Lists &lists, float x0, float y0, float x1, float y1, float near_x, float near_y, float far_x, float far_y, float coc_min, float coc_max) {
  const Lens &at = lists.at;
  if (!at.bounded || !(coc_min > 0.0f)) return 0;
  const auto reach = [](float coc) { return coc + metal::max(1.0f - 0.25f * coc, 0.0f); };
  const auto share = [](float coc) { return metal::min(metal::max(coc * 0.2f, 0.0f), 1.0f); };
  const float cuts[2] = {-2.0f / reach(coc_min), -2.0f / reach(coc_max)}, shares[2] = {share(coc_min), share(coc_max)};
  float nearest = 0.0f, furthest = 0.0f;
  const auto along = [&](float from, float to, float least, float most, float middle, float region, float normalizer, float stretch, float exponent, const float *list) {
    float low = 3.0e38f, high = -3.0e38f, eye_low = 3.0e38f, eye_high = -3.0e38f;
    for (int k = 0; k < 4; k++) {
      const float aimed = (k & 1 ? most : least) * stretch * cuts[k >> 1];
      low = metal::min(low, aimed); high = metal::max(high, aimed);
      const float eye = lists.ready && shares[k >> 1] == 1.0f ? at.inverse * list[int(2.0f * (k & 1 ? to : from))] : at.inverse * Spot::power((region + (k & 1 ? to : from) - middle) / normalizer * at.inverse_y * shares[k >> 1], exponent) * at.amount;
      eye_low = metal::min(eye_low, eye); eye_high = metal::max(eye_high, eye);
    }
    low += eye_low; high += eye_high;
    const float close = metal::max(metal::max(low, -high), 0.0f), away = metal::max(-low, high);
    nearest += close * close; furthest += away * away;
  };
  along(x0, x1, near_x, far_x, at.center.x, at.region.x, at.normalizer.x, at.sx, at.exponent_x, lists.eye_x);
  along(y0, y1, near_y, far_y, at.center.y, at.region.y, at.normalizer.y, at.sy, at.exponent_y, lists.eye_y);
  const float margin = metal::max(furthest, 1.0f) * 1.0e-4f;
  return nearest >= 4.0f + margin ? -1 : furthest < 4.0f - 2.0f * at.softness - margin ? 1 : 0;
}
// The barn doors for a source on the far side, the same from every pixel: `Lens::door_edge`, with its place and CoC known.
struct Doors {
  float reach_x = 1.0e6f, reach_y = 1.0e6f, toward_x = 1.0f, toward_y = 1.0f;
  Doors() = default;
  AI Doors(const Lens &at, float x, float y, float coc) {
    const float factor = metal::min(metal::max(coc * 0.2f, 0.0f), 1.0f);
    along((at.region.x + x - at.center.x) / at.normalizer.x * at.inverse_y, coc / at.sx, factor, at.door_left, at.door_right, at, reach_x, toward_x);
    along((at.region.y + y - at.center.y) / at.normalizer.y * at.inverse_y, coc / at.sy, factor, at.door_top, at.door_bottom, at, reach_y, toward_y);
  }
  static AI void along(float screen, float radius, float factor, float before, float after, const Lens &at, float &reach, float &toward) {
    const float powered = Spot::power(metal::abs(screen), at.door_exponent), share = factor * metal::min((screen < 0.0f ? before : after) * powered, BARNDOOR_MAX_CUT), depth = radius * share;
    toward = screen >= 0.0f ? at.door_side : -at.door_side;
    reach = share <= 0.0f ? 1.0e6f : (radius - depth) + metal::max(1.0f - depth, 0.0f);
  }
  AI F opacity(F dx, F dy) const {
    const F x = metal::min(metal::max((reach_x - toward_x * dx) + BARNDOOR_OPEN, F(0.0f)), F(1.0f)), y = metal::min(metal::max((reach_y - toward_y * dy) + BARNDOOR_OPEN, F(0.0f)), F(1.0f));
    return x * y;
  }
  // The same as `eye_class`, for distances from `near` to `far` of all pixels.
  AI int group(float near_x, float far_x, float near_y, float far_y, float room) const {
    const float most_x = metal::max(toward_x * near_x, toward_x * far_x), most_y = metal::max(toward_y * near_y, toward_y * far_y);
    const float least_x = metal::min(toward_x * near_x, toward_x * far_x), least_y = metal::min(toward_y * near_y, toward_y * far_y);
    if (least_x >= reach_x + BARNDOOR_OPEN + room || least_y >= reach_y + BARNDOOR_OPEN + room) return -1;
    return most_x <= reach_x - BARNDOOR_OPEN - room && most_y <= reach_y - BARNDOOR_OPEN - room ? 1 : 0;
  }
};
// `eye_class` for the barn doors.
AI int door_class(const Lens &at, float x0, float y0, float x1, float y1, float near_x, float near_y, float far_x, float far_y, float coc_min, float coc_max) {
  if (!at.bounded || !(coc_min > 0.0f)) return 0;
  const auto part = [](float coc) { return F(metal::min(metal::max(coc * 0.2f, 0.0f), 1.0f)); };
  const float from_x = (at.region.x + x0 - at.center.x) / at.normalizer.x * at.inverse_y, to_x = (at.region.x + x1 - at.center.x) / at.normalizer.x * at.inverse_y;
  const float from_y = (at.region.y + y0 - at.center.y) / at.normalizer.y * at.inverse_y, to_y = (at.region.y + y1 - at.center.y) / at.normalizer.y * at.inverse_y;
  I shut = 0, clear = -1;
  at.door_bounds(F(near_x), F(far_x), F(metal::min(from_x, to_x)), F(metal::max(from_x, to_x)), F(coc_min), F(coc_max), part(coc_min), part(coc_max), at.door_left, at.door_right, at.sx, shut, clear);
  at.door_bounds(F(near_y), F(far_y), F(metal::min(from_y, to_y)), F(metal::max(from_y, to_y)), F(coc_min), F(coc_max), part(coc_min), part(coc_max), at.door_top, at.door_bottom, at.sy, shut, clear);
  return shut[0] ? -1 : clear[0] ? 1 : 0;
}
// An astigmatism without bounds, for which only the walks of lens_packets.h are made.
AI bool warps_oddly(const Lens &at) { return at.warped && (!at.screened || !(at.warp_exponent > 0.0f)); }

// Without GATHERS it makes the fill alone, for a lens whose colours take another walk.
template <bool GATHERS, class Nodes, class Topology>
__attribute__((noinline)) void fused_lens_walk(int start, FusedBins &to, constant ConvolveSettings &lens, constant AdaptiveGatherSettings &settings, const metal::Image *color,
                                               const metal::Image *metadata, const Nodes &near_nodes, const Nodes &nodes, const NodeSums *rises, const Topology &topology, constant _mslBufferSizes &sizes) {
  to.clear();
  const Lens at(-1.0f, settings, lens);
  const metal::float2 aspect = pixel_aspect_scale(lens);
  const int lanes = metal::min(packet.count - start, LANES);
  // Lanes without a pixel repeat the first one.
  F px, py;
  float first_x = 1.0e9f, last_x = 0.0f, first_y = 1.0e9f, last_y = 0.0f;
  for (int lane = 0; lane < LANES; lane++) {
    const metal::uint2 place = packet.at[start + (lane < lanes ? lane : 0)];
    px[lane] = float(place.x); py[lane] = float(place.y);
    first_x = metal::min(first_x, px[lane]); last_x = metal::max(last_x, px[lane]);
    first_y = metal::min(first_y, py[lane]); last_y = metal::max(last_y, py[lane]);
  }
  const uint count = topology[0].z, width = uint(metadata->mw[0]);
  Lists lists(at); if (GATHERS) lists.prepare(px, py, metadata->mw[0], metadata->mh[0]);
  const metal::float4 *const colors = color->px[0], *const metas = metadata->px[0];
  // Whether the gather sees the same distances as the fill, so that what lies outside all plain discs is outside both.
  const bool still = !GATHERS || !at.warped;
  // The middle of the box around the pixels, and how far they lie from it, corrected for the aspect.
  const float middle_x = 0.5f * (first_x + last_x), middle_y = 0.5f * (first_y + last_y);
  const float around = 0.5f * metal::sqrt((last_x - first_x) * (last_x - first_x) * aspect.x * aspect.x + (last_y - first_y) * (last_y - first_y) * aspect.y * aspect.y);
  // Room for the rounding of the plain tests.
  constexpr float ROOM = 1.0e-3f;
  // For the gather and for the fill: the end of the node that each pixel has settled last, and the last of those ends.
  U skip = 0u, fill_skip = 0u;
  uint apart = 0u, fill_apart = 0u;
  // End of the last node that the cat's eye and the barn doors leave open for all pixels.
  uint clear_to = at.uniform ? count : 0u;
  uint reference = 0u;
  while (reference < count) {
    const metal::uint4 place = topology[reference];
    const NodeSums &sums = nodes[reference];
    const uint end = place.z;
    if (sums.weighted_valid <= 0.0f) { reference = end; continue; }
    const float left = float(place.x & 0xffffu), top = float(place.x >> 16u), right = float((place.y & 0xffffu) - 1u), bottom = float((place.y >> 16u) - 1u);
    // The least and the most distance between a pixel and a source, squared.
    const float close_x = metal::max(metal::max(left - last_x, first_x - right), 0.0f) * aspect.x, close_y = metal::max(metal::max(top - last_y, first_y - bottom), 0.0f) * aspect.y;
    const float outer = sums.coc_max + 0.5f, inner = metal::max(sums.coc_min - 0.5f, 0.0f);
    const float close = close_x * close_x + close_y * close_y;
    const bool gone = close >= outer * outer;
    if (gone && still) { reference = end; continue; }
    const float away_x = metal::max(last_x - left, right - first_x) * aspect.x, away_y = metal::max(last_y - top, bottom - first_y) * aspect.y;
    const float away = away_x * away_x + away_y * away_y;
    const bool within = away <= inner * inner;
    // The same for the gather, whose distances the astigmatism changes.
    bool lost = gone, held_all = within;
    const float radius = still ? 0.0f : 0.5f * metal::sqrt((right - left) * (right - left) * aspect.x * aspect.x + (bottom - top) * (bottom - top) * aspect.y * aspect.y);
    if (!still) {
      const NodeWarp warp(lists, left, top, right, bottom, radius);
      const float x = (0.5f * (left + right) - middle_x) * aspect.x, y = (0.5f * (top + bottom) - middle_y) * aspect.y;
      const metal::float2 seen = warp.spot.moved(at, x, y);
      const float distance = metal::sqrt(seen.x * seen.x + seen.y * seen.y), more = (radius + around) * (1.0f + warp.most) + warp.off * (metal::sqrt(x * x + y * y) + around + radius) + ROOM;
      lost = distance - more >= outer; held_all = distance + more <= inner;
      if (gone && lost) { reference = end; continue; }
    }
    I open = !GATHERS || lost ? I(0) : reference >= apart ? I(-1) : skip <= reference, filling = gone ? I(0) : reference >= fill_apart ? I(-1) : fill_skip <= reference;
    if (!some(open | filling)) { reference++; if (reference < end) reference = metal::min(metal::max(reference, metal::min(__builtin_reduce_min(skip), __builtin_reduce_min(fill_skip))), end); continue; }
    const I asked = open, asked_fill = filling;
    const float wide = (right - left) + 1.0f, high = (bottom - top) + 1.0f;
    const IntegralNode node{sums.weighted_premul, {place.x & 0xffffu, place.x >> 16u, place.y & 0xffffu, place.y >> 16u}, end, place.w, sums.coc_min, sums.coc_max, sums.weighted_valid, sums.occupied_area};
    const float middle_coc = edge_coc(node);
    const Source source = source_of(sums.weighted_premul, sums.weighted_valid, sums.weighted_valid);

    // The fill, as in `fill_bins`.
    if (some(filling) && sums.coc_max <= sums.coc_min * FAR_FILL_NODE_RATIO) {
      if (within) {
        if (reference >= fill_apart) add_fused(to, middle_coc, source_of(metal::float4(0.0f), 0.0f, sums.weighted_valid));
        else add_fused(to, middle_coc, source, keep(filling, F(1.0f)), 5, 6);
        filling = 0;
      } else {
        const F low_x = (left - px) * aspect.x, low_y = (top - py) * aspect.y, high_x = (right - px) * aspect.x, high_y = (bottom - py) * aspect.y;
        const F far_x = metal::max(metal::abs(low_x), metal::abs(high_x)), far_y = metal::max(metal::abs(low_y), metal::abs(high_y));
        const I held = far_x * far_x + far_y * far_y <= inner * inner;
        const float size_x = wide * aspect.x, size_y = high * aspect.y;
        if (middle_coc >= FAR_FILL_RIM_SIDES * metal::max((right - left) * aspect.x, (bottom - top) * aspect.y) + FAR_FILL_RIM_SIDES) {
          const float slope = 4.0f / (size_x + size_y);
          const F near_x = (low_x - 0.5f * aspect.x) + 0.25f * size_x, near_y = (low_y - 0.5f * aspect.y) + 0.25f * size_y, next_x = near_x + 0.5f * size_x, next_y = near_y + 0.5f * size_y;
          const auto quarter = [&](F x, F y) { return metal::clamp((middle_coc - length(x, y)) * slope + 0.5f, 0.0f, 1.0f) * 0.25f; };
          F cover = (quarter(near_x, near_y) + quarter(next_x, near_y)) + (quarter(near_x, next_y) + quarter(next_x, next_y));
          // The rim of a node that isn't square reaches a little past the disc.
          if (size_x != size_y) cover = either(length(metal::max(metal::max(low_x, F(0.0f)), -high_x), metal::max(metal::max(low_y, F(0.0f)), -high_y)) >= outer, F(0.0f), cover);
          add_fused(to, middle_coc, source, keep(filling, either(held, F(1.0f), cover)), 5, 6);
          filling = 0;
        } else if (some(filling & held)) {
          add_fused(to, middle_coc, source, keep(filling & held, F(1.0f)), 5, 6);
          filling &= ~held;
        }
      }
    }

    // The gather, as in `run_discs`.
    if (GATHERS && some(open)) {
      const NodeSums &rise = rises[reference];
      const float range = sums.coc_max - sums.coc_min;
      // Whether the sources lie between two bins that follow each other.
      const bool split = rise.coc_max <= rise.coc_min + 1.0f;
      const auto add = [&](const F &weight) {
        if (split) add_fused(to, uint(rise.coc_min), source, source_of(rise.weighted_premul, rise.weighted_valid, 0.0f), weight);
        else add_fused(to, middle_coc, source, weight, 0, 5);
      };
      // A node that has to be split is not worth a test for each pixel: each source has its own.
      const bool parts = !split && range > EDGE_MAX_COC_RANGE;
      if (at.masked && reference >= clear_to && !parts) {
        int eye = 1;
        if (at.catseye) eye = eye_class(lists, left, top, right, bottom, left - last_x, top - last_y, right - first_x, bottom - first_y, sums.coc_min, sums.coc_max);
        if (at.doors) eye = metal::min(eye, door_class(at, left, top, right, bottom, left - last_x, top - last_y, right - first_x, bottom - first_y, sums.coc_min, sums.coc_max));
        if (eye > 0) clear_to = end;
        if (eye < 0) open = 0;
      }
      bool settled = parts || !some(open);
      if (!settled && held_all && reference >= apart && reference < clear_to && sums.coc_min >= 0.5f) {
        // One weight for all pixels.
        if (split) {
          add_fused(to, uint(rise.coc_min), source_of(sums.weighted_premul, sums.weighted_valid, 0.0f), source_of(rise.weighted_premul, rise.weighted_valid, 0.0f));
          open = 0;
        }
        settled = true;
      }
      if (!settled) {
        const float least = metal::max(sums.coc_min, 0.5f), most = metal::max(sums.coc_max, 0.5f);
        const Box raw{left - px, top - py, right - px, bottom - py};
        F nearest, furthest;
        if (at.warped) {
          const NodeWarp warp(lists, left, top, right, bottom, radius);
          const F x = (0.5f * (left + right) - px) * aspect.x, y = (0.5f * (top + bottom) - py) * aspect.y;
          const F distance = warp.spot.moved_length(at, x, y), more = radius * (1.0f + warp.most) + warp.off * (length(x, y) + radius) + ROOM;
          nearest = metal::max(distance - more, F(0.0f)); furthest = distance + more;
          nearest *= nearest; furthest *= furthest;
        } else squared(widen({raw.x0 * at.sx, raw.y0 * at.sy, raw.x1 * at.sx, raw.y1 * at.sy}), nearest, furthest);
        const float reach_out = most + 0.5f, reach_in = metal::max(least - 0.5f, 0.0f);
        open &= ~(nearest >= reach_out * reach_out);
        if (some(open) && reference >= clear_to) {
          I shut, clear;
          if (lists.ready && at.catseye && !at.doors && sums.coc_min > 0.0f) {
            Lists::Group group; group.x = 0.5f * (left + right); group.y = 0.5f * (top + bottom); group.half_x = 0.5f * (right - left); group.half_y = 0.5f * (bottom - top);
            lists.eye_bounds(group, px, py, lists.eye_size(sums.coc_min), lists.eye_size(sums.coc_max), I(-1), shut, clear);
          } else at.bounds(raw, px, py, F(sums.coc_min), F(sums.coc_max), shut, clear);
          open &= ~shut;
          if (!some(~clear)) clear_to = end;
          else if (!some(open & clear)) furthest = 3.4e38f;
          else furthest = either(clear, furthest, F(3.4e38f));
        }
        I inside = open & (furthest <= reach_in * reach_in);
        if (sums.coc_min < 0.5f || !split) inside = 0;
        if (some(inside)) { add(keep(inside, F(1.0f))); open &= ~inside; }
        if (some(open) && is_edge_disk(node, reference, false, lens, near_nodes, nodes, topology, sizes)) {
          I edge = open;
          const float half = 0.5f * wide;
          const F coc = middle_coc, x = left - px + 0.5f * (half - 1.0f), y = top - py + 0.5f * (half - 1.0f);
          F share[4], moved_x[4], moved_y[4];
          const bool cut = at.doors && reference >= clear_to;
          I shut = 0, whole;
          if (cut) { at.door_node(raw, px, py, coc, shut, whole); edge &= shut | whole; }
          for (int b = 0; b < 4; b++) {
            const F bx = x + half * float(BLOCK_X[b]), by = y + half * float(BLOCK_Y[b]);
            F ox = 0.0f, oy = 0.0f;
            const bool eye = at.catseye && reference >= clear_to;
            const Spot spot(lists, left + 0.5f * (half - 1.0f) + half * float(BLOCK_X[b]), top + 0.5f * (half - 1.0f) + half * float(BLOCK_Y[b]), middle_coc, eye);
            if (at.warped) spot.offset(at, px, py, bx, by, ox, oy);
            moved_x[b] = bx + ox; moved_y[b] = by + oy;
            const F sx = moved_x[b] * at.sx, sy = moved_y[b] * at.sy, reach = length(sx, sy);
            F ramp = half;
            if (at.sx != 1.0f || at.sy != 1.0f) {
              const F along = at.sx * at.sx * sx * sx + at.sy * at.sy * sy * sy;
              ramp = metal::sqrt((0.25f * wide * wide - 1.0f) * along / metal::max(reach * reach, F(1.0e-6f)) + 1.0f);
            }
            F clear = eye ? spot.opacity(at, bx, by, middle_coc) : F(1.0f);
            if (cut) clear = either(shut, F(0.0f), clear);
            share[b] = metal::min(metal::max((coc - reach) / ramp + 0.5f, F(0.0f)), F(1.0f)) * clear;
          }
          if (at.warped) edge &= compact(moved_x, moved_y, wide);
          if (some(edge)) { add(keep(edge, 0.25f * ((share[0] + share[1]) + (share[2] + share[3])))); open &= ~edge; }
        }
      }
    }
    const I closed = asked & ~open, closed_fill = asked_fill & ~filling;
    if (some(closed)) { skip = metal::select(skip, U(end), closed); apart = metal::max(apart, end); }
    if (some(closed_fill)) { fill_skip = metal::select(fill_skip, U(end), closed_fill); fill_apart = metal::max(fill_apart, end); }
    if (!some(open | filling)) { reference = end; continue; }
    const bool clear = reference < clear_to, all = reference >= apart, all_fill = reference >= fill_apart && !gone;
    const bool asks_any = GATHERS && some(open), asks_fill = some(filling);
    reference++;

    const uint leaves = place.w;
    if ((leaves >> 28u) == 0u) continue;
    const uint half = leaves & 0x0fffffffu;
    for (uint child = 0; child < 4u; child++) {
      if ((leaves & (1u << (28u + child))) == 0u) continue;
      const uint x = (place.x & 0xffffu) + (child & 1u) * half, y = (place.x >> 16u) + (child >> 1u) * half;
      const size_t index = size_t(y) * width + x;
      const metal::float4 meta = metas[index];
      const float valid = metal::clamp(meta.y, 0.0f, 1.0f);
      if (!(valid > 0.0f)) continue;
      const float inverse = 1.0f / valid, coc = metal::abs(meta.x * inverse);
      if (!(coc > GATHER_MIN_COC)) continue;
      const float leaf_x = float(x), leaf_y = float(y);
      const float by_x = metal::max(metal::max(leaf_x - last_x, first_x - leaf_x), 0.0f) * aspect.x, by_y = metal::max(metal::max(leaf_y - last_y, first_y - leaf_y), 0.0f) * aspect.y;
      const float by = by_x * by_x + by_y * by_y, rim = (coc + 0.5f) * (coc + 0.5f);
      const bool outside = by >= rim;
      if (outside && (still || !asks_any)) continue;
      const float weight = valid / (coc * coc);
      const float to_x = metal::max(last_x - leaf_x, leaf_x - first_x) * aspect.x, to_y = metal::max(last_y - leaf_y, leaf_y - first_y) * aspect.y;
      const bool held = to_x * to_x + to_y * to_y <= (coc - 0.5f) * (coc - 0.5f);
      const Source own = source_of(colors[index] * (inverse * weight), weight, weight);
      const bool shares_fill = held && all_fill;
      // What the gather adds for all pixels together, or only for some of them.
      bool shares = false;
      const F dx = leaf_x - px, dy = leaf_y - py;
      if (asks_any) {
        bool eye = at.catseye && !clear, lies_in = held, lies_out = outside;
        const Spot spot(lists, leaf_x, leaf_y, coc, eye);
        if (at.warped) {
          const metal::float2 seen = spot.moved(at, (leaf_x - middle_x) * aspect.x, (leaf_y - middle_y) * aspect.y);
          const float distance = metal::sqrt(seen.x * seen.x + seen.y * seen.y);
          const float more = around * (1.0f + at.warp * metal::sqrt(spot.powered_x * spot.powered_x + spot.powered_y * spot.powered_y)) + ROOM;
          lies_out = distance - more >= coc + 0.5f; lies_in = distance + more <= coc - 0.5f;
        }
        if (eye && !lies_out) {
          const float cut = -2.0f / (coc + metal::max(1.0f - 0.25f * coc, 0.0f));
          const float ax = (leaf_x - last_x) * at.sx * cut + spot.eye_x, bx = (leaf_x - first_x) * at.sx * cut + spot.eye_x, ay = (leaf_y - last_y) * at.sy * cut + spot.eye_y, by = (leaf_y - first_y) * at.sy * cut + spot.eye_y;
          const float far_x = metal::max(metal::abs(ax), metal::abs(bx)), far_y = metal::max(metal::abs(ay), metal::abs(by));
          const float near_x = ax * bx <= 0.0f ? 0.0f : metal::min(metal::abs(ax), metal::abs(bx)), near_y = ay * by <= 0.0f ? 0.0f : metal::min(metal::abs(ay), metal::abs(by));
          if (near_x * near_x + near_y * near_y >= 4.0f + ROOM) lies_out = true;
          else if (far_x * far_x + far_y * far_y < 4.0f - 2.0f * at.softness - ROOM) eye = false;
        }
        bool cut = at.doors && !clear;
        const Doors doors = cut ? Doors(at, leaf_x, leaf_y, coc) : Doors();
        if (cut && !lies_out) {
          const int door = doors.group(leaf_x - last_x, leaf_x - first_x, leaf_y - last_y, leaf_y - first_y, ROOM);
          if (door < 0) lies_out = true; else cut = door == 0;
        }
        if (lies_in && !eye && !cut && all) shares = true;
        else if (!lies_out) {
          F reach;
          if (at.warped) {
            F ox, oy; spot.offset(at, px, py, dx, dy, ox, oy);
            reach = length((dx + ox) * at.sx, (dy + oy) * at.sy);
          } else reach = length(dx * at.sx, dy * at.sy);
          F cover = keep(open, metal::clamp((coc - reach) + 0.5f, 0.0f, 1.0f));
          if (eye) cover *= spot.opacity(at, dx, dy, coc);
          if (cut) cover *= doors.opacity(dx, dy);
          if (some(cover > 0.0f)) add_fused(to, coc, own, cover, 0, 5);
        }
      }
      if (!shares_fill && !outside && asks_fill) add_fused(to, coc, own, keep(filling, metal::clamp((coc - length(dx * aspect.x, dy * aspect.y)) + 0.5f, 0.0f, 1.0f)), 5, 6);
      if (shares || shares_fill) add_fused(to, coc, source_of(shares ? colors[index] * (inverse * weight) : metal::float4(0.0f), shares ? weight : 0.0f, shares_fill ? weight : 0.0f));
    }
  }
  to.finish();
}

// `fill_bins`, with what lies inside the discs of all pixels added up once.
template <class Nodes, class Topology>
void fused_fill(constant ConvolveSettings &lens, constant AdaptiveGatherSettings &settings, const metal::Image *color, const metal::Image *metadata, const Nodes &near_nodes, const Nodes &far_nodes,
                const Topology &topology, constant _mslBufferSizes &sizes) {
  for (int start = 0; start < packet.count; start += LANES)
    fused_lens_walk<false>(start, fused.at[start / LANES], lens, settings, color, metadata, near_nodes, far_nodes, (const NodeSums *)nullptr, topology, sizes);
}

// Gathers the background of the packet, for `circle_tree` and `far_walk` as well. Returns whether the lens is one of these.
template <class Nodes, class Topology>
bool fused_gather(constant ConvolveSettings &lens, constant AdaptiveGatherSettings &settings, const metal::Image *color, const metal::Image *metadata, const Nodes &near_nodes, const Nodes &far_nodes,
                  const Topology &topology, constant _mslBufferSizes &sizes) {
  if (ECLIPSED || (lens_flags(lens) & (GLOBAL_SIMPLE_DISC | GLOBAL_AXIAL_ABERRATION)) != GLOBAL_SIMPLE_DISC) return false;
  const metal::float2 phase = disc_phase(-1.0f, settings, lens);
  if (phase.x != 0.0f || phase.y != 0.0f) return false;
  if (has_spherical(lens) || warps_oddly(Lens(-1.0f, settings, lens))) return false;
  const NodeSums *const rises = rising_sums(far_nodes, BYTES_near_nodes(sizes), BYTES_far_nodes(sizes), topology[0].z);
  if (!rises) return false;
  Discs &d = discs;
  if (d.turn != packet.turn) { d.turn = packet.turn; memset(d.made, 0, sizeof d.made); }
  for (int start = 0; start < packet.count; start += LANES) {
    const int v = start / LANES;
    fused_lens_walk<true>(start, fused.at[v], lens, settings, color, metadata, near_nodes, far_nodes, rises, topology, sizes);
    for (int k = start; k < metal::min(packet.count, start + LANES); k++) d.result[FAR][k] = fused.at[v].whole(k - start);
    d.made[FAR][v] = true;
  }
  return true;
}
} // namespace packets

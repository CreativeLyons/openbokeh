// `integrate_local` of adaptive_convolution.wgsl for sixteen pixels at a time, for discs whose channels each have a
// radius. build.rs includes this right after that function and renames it to `integrate_local_one`. Every pixel adds the
// same terms, so the sums are equal but for rounding. Change the two together. Image apertures, and discs with astigmatism
// whose channels share a radius, only share the search for the pixels in reach.
namespace packets {
// The sums of the pixels of the packet of the same `turn`.
struct Locals {
  uint turn = 0;
  bool made[VECTORS];
  LocalIntegral result[MOST];
};
static thread_local Locals locals;

// The pixels of the near tree that may reach any of sixteen pixels of the packet of the same `turn`, in the order of the
// walk. Everything further from a pixel than `reach` (`local_reach`) has no weight there. No reach: each searches alone.
struct Nearby {
  uint turn = 0;
  bool made[VECTORS];
  float reach;
  std::vector<metal::uint2> places[VECTORS];
};
static thread_local Nearby nearby;

template <class Nodes, class Topology>
__attribute__((noinline)) void find_nearby(std::vector<metal::uint2> &places, int first, int count, float reach, const Nodes &nodes, const Topology &topology, constant _mslBufferSizes &sizes) {
  metal::float2 low = metal::cv<metal::float2>(packet.at[first]), high = low;
  for (int k = 1; k < count; k++) { const metal::float2 at = metal::cv<metal::float2>(packet.at[first + k]); low = metal::min(low, at); high = metal::max(high, at); }
  low -= reach; high += reach;
  places.clear();
  const uint total = topology[0].z;
  uint reference = 0;
  while (reference < total) {
    const IntegralNode node = load_node(reference, true, nodes, nodes, topology, sizes);
    if (float(node.bounds.z - 1u) < low.x || float(node.bounds.w - 1u) < low.y || float(node.bounds.x) > high.x || float(node.bounds.y) > high.y) { reference = node.subtree_end; continue; }
    for (uint child = 0; child < 4u; child++) if (has_leaf(node, child)) places.push_back(leaf_position(node, child));
    reference++;
  }
}

// `simple` lenses only have the axial aberration. Without this the compiler works out powers for effects that are off.
template <bool simple, class Nodes, class Topology>
__attribute__((noinline)) void local_channels(const F px, const F py, const I wanted, int count, LocalIntegral *results, constant AdaptiveGatherSettings &settings, constant ConvolveSettings &lens,
                    const metal::Image *color, const metal::Image *metadata, const Nodes &nodes, const Topology &topology, constant _mslBufferSizes &sizes) {
  const Lens at(1.0f, settings, lens);
  const bool warped = !simple && at.warped, spherical = !simple && at.spherical, catseye = !simple && at.masked;
  const FrontDiscs front(at, F(0.5f), F(2.0f), settings, lens, px, py);
  const Lists &lists = front.lists; const bool known = !simple && lists.ready, eyed = known && at.catseye && !at.doors;
  const uint total = topology[0].z, width = uint(metadata->mw[0]);
  const metal::float4 *const colors = color->px[0], *const metas = metadata->px[0];
  F premul[4] = {}, weights[4] = {}, support[4] = {}, filled[4] = {}, split[4] = {};
  U skip = metal::select(U(~0u), U(0u), wanted);
  uint reference = 0;
  while (reference < total) {
    const IntegralNode node = load_node(reference, true, nodes, nodes, topology, sizes);
    const I active = skip <= reference;
    I outside, inside; front.place(node, px, py, outside, inside);
    const I open = active & ~outside;
    if (!some(open)) { reference = node.subtree_end; continue; }
    skip = metal::select(skip, U(node.subtree_end), active & outside);
    reference++;
    if ((node.leaves >> 28u) == 0u) continue;
    for (uint child = 0; child < 4u; child++) {
      if (!has_leaf(node, child)) continue;
      // `local_leaf`.
      const metal::uint2 place = leaf_position(node, child);
      const size_t index = size_t(place.y) * width + place.x;
      const metal::float4 meta = metas[index];
      const float valid = metal::clamp(meta.y, 0.0f, 1.0f), coc = valid > 0.0f ? meta.x / valid : 0.0f;
      const float t = metal::clamp(coc - 1.0f, 0.0f, 1.0f), fraction = coc > 0.5f ? 1.0f - t * t * (3.0f - 2.0f * t) : 0.0f;
      const float in_front = coc > 0.5f ? (1.0f - fraction) * split_same(coc) : 0.0f, inside = 4.0f / (coc * coc);
      const F dx = float(place.x) - px, dy = float(place.y) - py;
      F x = dx * at.sx, y = dy * at.sy;
      if (warped && known) { const auto shift = lists.shift(float(place.x), float(place.y)); x = shift.x(dx, dy); y = shift.y(dx, dy); }
      else if (warped) { F ox, oy; at.offset(px, py, dx, dy, ox, oy); x = (dx + ox) * at.sx; y = (dy + oy) * at.sy; }
      // `aperture_weight` of a source with the CoC `own` for `disc`.
      const auto weight_of = [&](float own, const FrontDiscs::Disc &disc) {
        const float radius = metal::abs(own * disc.scale), size = metal::max(radius, 0.5f), side = disc.scale > 0.0f ? 1.0f : -1.0f;
        const F reach = length(x + disc.shift.x * size, y + disc.shift.y * size);
        F cover = metal::min(metal::max((size - reach) + 0.5f, F(0.0f)), F(1.0f));
        if (!some(open & (cover > 0.0f))) return F(0.0f);
        if (spherical) cover = cover * at.profile(reach, F(radius * side), side);
        if (catseye) cover = cover * (eyed ? lists.eye(float(place.x), float(place.y), dx, dy, lists.eye_size(own)) : at.opacity(px, py, dx, dy, F(own)));
        return keep(open, cover * (1.0f / metal::max(radius * radius, 0.25f)));
      };
      const metal::float4 own = fraction > 0.0f ? colors[index] / valid : metal::float4(0.0f);
      for (int d = 0; d < front.used; d++) {
        const F reached = weight_of(2.0f, front.discs[d]);
        support[d] += reached; filled[d] += reached * valid;
        if (!(fraction > 0.0f) && !(in_front > 0.0f)) continue;
        const F whole = weight_of(coc, front.discs[d]);
        split[d] += (coc > 2.0f ? metal::min(whole, reached * inside) : whole) * (valid * in_front);
        if (!(fraction > 0.0f)) continue;
        const F weight = whole * (valid * fraction);
        weights[d] += weight;
        for (int c = 0; c < 4; c++) if (front.of[c] == d) premul[c] += own[c] * weight;
      }
    }
  }
  for (int lane = 0; lane < count; lane++) for (int c = 0; c < 4; c++) {
    const int d = front.of[c];
    results[lane].premul[c] = premul[c][lane]; results[lane].local_weight[c] = weights[d][lane];
    results[lane].support_weight[c] = support[d][lane]; results[lane].occupied_support[c] = filled[d][lane];
    results[lane].split_weight[c] = split[d][lane];
  }
}
} // namespace packets

// `integrate_local`, for the fifteen pixels around `destination` too when it is in the packet.
template <class Nodes, class Bounds, class Topology>
LocalIntegral integrate_local(metal::uint2 destination, metal::uint2 origin, metal::uint2 extent, constant AdaptiveGatherSettings &settings, metal::sampler linear_sampler,
                              metal::texture2d<float> near_color, metal::texture2d<float> near_metadata, constant ConvolveSettings &lens, const Nodes &near_nodes, const Nodes &far_nodes,
                              metal::texture2d_array<float> aperture, const Bounds &aperture_bounds, const Topology &topology, constant _mslBufferSizes &sizes) {
  using namespace packets;
  // The gather asks for this where its near walk found the front in reach.
  const int lane = channel_lane(destination, 1.0f, true, origin, settings, lens, near_color.i, near_metadata.i), v = lane / LANES;
  // With astigmatism and barndoors every pixel searches for itself, which the tests measure the search in common against.
  const bool alone = has_astigmatism(lens) && has_barndoors(lens);
  const bool shared = !alone && ((lens_flags(lens) & GLOBAL_SIMPLE_DISC) == 0u || (has_astigmatism(lens) && lane < 0)) && origin.x == 0u && origin.y == 0u && extent.x * extent.y > 1u &&
                      near_metadata.i->mw[0] == int(extent.x) && near_metadata.i->mh[0] == int(extent.y);
  int place = shared ? 0 : packet.count;
  while (place < packet.count && !(packet.at[place].x == destination.x && packet.at[place].y == destination.y)) place++;
  if (place < packet.count) {
    Nearby &n = nearby;
    const int own = place / LANES;
    if (n.turn != packet.turn) { n.turn = packet.turn; n.reach = local_reach(origin, extent, settings, lens); memset(n.made, 0, sizeof n.made); }
    if (n.reach > 0.0f) {
      if (!n.made[own]) { find_nearby(n.places[own], own * LANES, metal::min(packet.count - own * LANES, LANES), n.reach, near_nodes, topology, sizes); n.made[own] = true; }
      LocalIntegral result{metal::float4(0.0f), metal::float4(0.0f), metal::float4(0.0f), metal::float4(0.0f), metal::float4(0.0f)};
      for (const metal::uint2 at : n.places[own]) {
        const float dx = float(at.x) - float(destination.x), dy = float(at.y) - float(destination.y);
        if (dx * dx + dy * dy > n.reach * n.reach) continue;
        const LocalIntegral leaf = local_leaf(at, destination, origin, settings, linear_sampler, near_color, near_metadata, lens, aperture);
        result.premul += leaf.premul; result.local_weight += leaf.local_weight; result.support_weight += leaf.support_weight; result.occupied_support += leaf.occupied_support; result.split_weight += leaf.split_weight;
      }
      return result;
    }
  }
  if (lane < 0 || !channel_walks.made[NEAR][v])
    return integrate_local_one(destination, origin, extent, settings, linear_sampler, near_color, near_metadata, lens, near_nodes, far_nodes, aperture, aperture_bounds, topology, sizes);
  Locals &l = locals;
  if (l.turn != packet.turn) { l.turn = packet.turn; memset(l.made, 0, sizeof l.made); }
  if (!l.made[v]) {
    const int first = v * LANES, count = metal::min(packet.count - first, LANES);
    F px, py; I wanted = 0;
    channel_places(first, count, px, py);
    for (int k = 0; k < count; k++) wanted[k] = -1;
    const bool simple = (lens_flags(lens) & GLOBAL_USE_NON_UNIFORM) == 0u;
    if (simple) local_channels<true>(px, py, wanted, count, l.result + first, settings, lens, near_color.i, near_metadata.i, near_nodes, topology, sizes);
    else local_channels<false>(px, py, wanted, count, l.result + first, settings, lens, near_color.i, near_metadata.i, near_nodes, topology, sizes);
    l.made[v] = true;
  }
  return l.result[lane];
}

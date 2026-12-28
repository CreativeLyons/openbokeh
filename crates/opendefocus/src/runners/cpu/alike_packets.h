// `near_alike` of adaptive_convolution.wgsl for sixteen pixels at a time. build.rs includes this right after that function
// and renames it to `near_alike_one`. Every pixel adds the same terms in the same order. Change the two together.
//
// The gather asks for the discs of the largest front CoCs that its near walk found, which the walks keep for all pixels
// of the packet. Those of shaped apertures don't, so they still go through that function.
namespace packets {
#ifdef PLAIN_PACKETS
constexpr int ALIKE_VECTORS = 1;
AI bool near_reaches(int, constant ConvolveSettings &) { return packet.made[NEAR]; }
AI float near_reach_of(int lane, constant ConvolveSettings &) { return packet.result[NEAR][lane].presence.w; }
#else
constexpr int ALIKE_VECTORS = VECTORS;
AI bool near_reaches(int v, constant ConvolveSettings &lens) {
  if ((lens_flags(lens) & GLOBAL_SIMPLE_DISC) == 0u) return false;
  return (lens_flags(lens) & GLOBAL_AXIAL_ABERRATION) != 0u ? channel_walks.turn == packet.turn && channel_walks.made[NEAR][v] : discs.turn == packet.turn && discs.made[NEAR][v];
}
AI float near_reach_of(int lane, constant ConvolveSettings &lens) {
  return (lens_flags(lens) & GLOBAL_AXIAL_ABERRATION) != 0u ? channel_walks.result[NEAR][lane].presence.w : discs.result[NEAR][lane].presence.w;
}
#endif
struct Alike {
  uint turn = 0;
  bool made[ALIKE_VECTORS];
  float radius[ALIKE_VECTORS * LANES];
  metal::float2 area[ALIKE_VECTORS * LANES];
};
static thread_local Alike alike;

template <class Nodes, class Topology>
void alike_discs(const F px, const F py, const F radius, U skip, F &same, F &all, const metal::float2 scale, const Nodes &nodes, const Topology &topology, constant _mslBufferSizes &sizes) {
  const F small_side = metal::max(radius * NEAR_ALIKE_NODE, F(2.0f)), other = radius * NEAR_OTHER_COC, like = radius * NEAR_ALIKE_COC;
  const uint total = topology[0].z;
  uint reference = 0;
  while (reference < total) {
    const I active = skip <= reference;
    if (!some(active)) { reference = metal::min(__builtin_reduce_min(skip), total); continue; }
    const IntegralNode node = load_node(reference, true, nodes, nodes, topology, sizes);
    const uint end = node.subtree_end;
    if (node.weighted_valid <= 0.0f) { reference = end; continue; }
    const F low_x = (float(node.bounds.x) - px) * scale.x, low_y = (float(node.bounds.y) - py) * scale.y;
    const F high_x = (float(node.bounds.z) - px) * scale.x, high_y = (float(node.bounds.w) - py) * scale.y;
    const F close_x = metal::max(metal::max(low_x, -high_x), F(0.0f)), close_y = metal::max(metal::max(low_y, -high_y), F(0.0f));
    const F nearest = metal::sqrt(close_x * close_x + close_y * close_y);
    const I open = active & ~(nearest >= radius);
    if (!some(open)) { reference = end; continue; }
    const F away_x = metal::max(metal::abs(low_x), metal::abs(high_x)), away_y = metal::max(metal::abs(low_y), metal::abs(high_y));
    const F farthest = metal::sqrt(away_x * away_x + away_y * away_y);
    const I small = metal::max(high_x - low_x, high_y - low_y) <= small_side;
    const I uniform_blur = (other >= node.coc_max) | (like <= node.coc_min);
    const I deeper = open & ~small & ((farthest > radius) | ~uniform_blur);
    const I taken = open & ~deeper;
    if (some(taken)) {
      const F part = metal::clamp((radius - nearest) / metal::max(farthest - nearest, F(1.0e-3f)), 0.0f, 1.0f);
      const F area = node.occupied_area * part;
      const F t = metal::clamp((edge_coc(node) / radius - NEAR_OTHER_COC) / (NEAR_ALIKE_COC - NEAR_OTHER_COC), 0.0f, 1.0f);
      same += keep(taken, area * (t * t * (3.0f - 2.0f * t)));
      all += keep(taken, area);
    }
    if (!some(deeper)) { reference = end; continue; }
    skip = metal::select(skip, U(end), active & ~deeper);
    reference++;
  }
}
} // namespace packets

template <class Nodes, class Topology>
metal::float2 near_alike(metal::uint2 destination, float radius, metal::uint2 origin, metal::uint2 extent, metal::texture2d<float> near_color, metal::texture2d<float> far_color,
                         metal::texture2d<float> near_metadata, metal::texture2d<float> far_metadata, constant ConvolveSettings &lens, const Nodes &near_nodes, const Nodes &far_nodes,
                         const Topology &topology, constant _mslBufferSizes &sizes) {
  using namespace packets;
  if (radius <= NEAR_OPEN_COC) return metal::float2(0.0f);
  const Packet &p = packet;
  int lane = 0;
  while (lane < p.count && !(p.at[lane].x == destination.x && p.at[lane].y == destination.y)) lane++;
  const int v = lane / LANES, first = v * LANES, count = metal::min(p.count - first, LANES);
  if (lane < p.count && origin.x == 0u && origin.y == 0u && extent.x * extent.y > 1u && near_reaches(v, lens)) {
    Alike &a = alike;
    if (a.turn != p.turn) { a.turn = p.turn; memset(a.made, 0, sizeof a.made); }
    if (!a.made[v]) {
      F px = 0.0f, py = 0.0f, radii = 1.0f, same = 0.0f, all = 0.0f; U skip = ~0u;
      for (int k = 0; k < count; k++) {
        px[k] = float(p.at[first + k].x) + 0.5f; py[k] = float(p.at[first + k].y) + 0.5f;
        const float own = a.radius[first + k] = near_reach_of(first + k, lens);
        if (own > NEAR_OPEN_COC) { radii[k] = own; skip[k] = 0u; }
      }
      alike_discs(px, py, radii, skip, same, all, pixel_aspect_scale(lens), near_nodes, topology, sizes);
      for (int k = 0; k < count; k++) a.area[first + k] = metal::float2{same[k], all[k]};
      a.made[v] = true;
    }
    if (a.radius[lane] == radius) return a.area[lane];
  }
  return near_alike_one(destination, radius, origin, extent, near_color, far_color, near_metadata, far_metadata, lens, near_nodes, far_nodes, topology, sizes);
}

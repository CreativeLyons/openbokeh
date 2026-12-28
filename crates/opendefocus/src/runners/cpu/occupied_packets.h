// `occupied_within` of adaptive_convolution.wgsl for sixteen pixels at a time. build.rs includes this right after that
// function and renames it to `occupied_within_one`. The answers are the same. Change the two together.
//
// The gather asks about the potential discs of the largest front CoCs that its near walk found, which lens_packets.h and
// channel_packets.h keep for all pixels of the packet. Only a node whose place decides the answer matters here, so the
// spherical profile, which can only send the shader on to the pixels of a node that isn't full, is left out.
namespace packets {
// The answers for the pixels of the packet of the same `turn`, and the radii they are for.
struct Occupied {
  uint turn = 0;
  bool made[VECTORS];
  float smallest[MOST], largest[MOST];
  bool full[MOST];
};
static thread_local Occupied occupied;

// The discs with radii from `smallest` to `largest` of the front sources, one for each radius that
// the channels have: `aperture_node_class` for the front.
struct FrontDiscs {
  // `scale` is the radius relative to the CoC.
  struct Disc { F lower, upper; metal::float2 shift; float scale; };
  const Lens &at; const bool axial; const F smallest, largest;
  Lists lists; EyeSize<F> small, large;
  // The disc of each channel.
  int used = 0, of[4];
  Disc discs[4];
  FrontDiscs(const Lens &at, const F smallest, const F largest, constant AdaptiveGatherSettings &settings, constant ConvolveSettings &lens, const F &px, const F &py)
      : at(at), axial((lens_flags(lens) & GLOBAL_AXIAL_ABERRATION) != 0u), smallest(smallest), largest(largest), lists(at) {
    lists.prepare(px, py, int(settings.frame.x), int(settings.frame.y));
    if (lists.ready && at.catseye) { small = lists.eye_size(smallest); large = lists.eye_size(largest); }
    const metal::float4 scales = axial_radii(1.0f, lens);
    for (int c = 0; c < 4; c++) {
      of[c] = 0;
      while (of[c] < used && discs[of[c]].scale != scales[c]) of[c]++;
      if (of[c] < used) continue;
      const float size = metal::abs(scales[c]);
      discs[used++] = {metal::max(smallest * size, F(0.5f)), metal::max(largest * size, F(0.5f)), axial ? disc_phase(scales[c], settings, lens) : at.class_shift, scales[c]};
    }
  }
  // Lanes for which `node` lies outside the discs of all channels, and those for which it lies inside all of them.
  AI void place(const IntegralNode &node, const F px, const F py, I &outside, I &inside) const {
    const Box raw{float(node.bounds.x) - px, float(node.bounds.y) - py, float(node.bounds.z - 1u) - px, float(node.bounds.w - 1u) - py};
    Lists::Group group; Box box;
    if (lists.ready) { group = lists.group(float(node.bounds.x), float(node.bounds.y), float(node.bounds.z - 1u), float(node.bounds.w - 1u)); box = lists.box(group, px, py); }
    else {
      const Box seen = !at.warped && (at.uniform || !axial) ? raw : at.distances(raw, px, py, smallest);
      box = {metal::min(seen.x0 * at.sx, seen.x1 * at.sx), metal::min(seen.y0 * at.sy, seen.y1 * at.sy), metal::max(seen.x0 * at.sx, seen.x1 * at.sx), metal::max(seen.y0 * at.sy, seen.y1 * at.sy)};
    }
    outside = -1; inside = -1;
    for (int c = 0; c < used; c++) {
      const Disc &d = discs[c];
      const Box own = widen({box.x0 + metal::min(d.shift.x * d.lower, d.shift.x * d.upper), box.y0 + metal::min(d.shift.y * d.lower, d.shift.y * d.upper),
                             box.x1 + metal::max(d.shift.x * d.lower, d.shift.x * d.upper), box.y1 + metal::max(d.shift.y * d.lower, d.shift.y * d.upper)});
      F closest, furthest; squared(own, closest, furthest);
      const F outer = d.upper + 0.5f, inner = metal::max(d.lower - 0.5f, F(0.0f));
      outside &= closest >= outer * outer; inside &= furthest <= inner * inner;
    }
    if (!at.uniform) {
      I shut, clear;
      if (lists.ready && at.catseye && !at.doors) lists.eye_bounds(group, px, py, small, large, ~(smallest <= 0.0f), shut, clear);
      else at.bounds(raw, px, py, smallest, largest, shut, clear);
      outside |= shut; inside &= clear;
    }
  }
};

// Lanes of `wanted` whose discs from `smallest` to `largest` only weigh near pixels that are fully occupied.
template <class Nodes, class Topology>
I occupied_discs(const F px, const F py, const F smallest, const F largest, const I wanted, constant AdaptiveGatherSettings &settings, constant ConvolveSettings &lens,
                 const Nodes &nodes, const Topology &topology, constant _mslBufferSizes &sizes) {
  const Lens at(1.0f, settings, lens);
  const FrontDiscs front(at, smallest, largest, settings, lens, px, py);
  const uint total = topology[0].z;
  I asked = wanted; U skip = metal::select(U(~0u), U(0u), wanted);
  uint reference = 0;
  while (reference < total) {
    const IntegralNode node = load_node(reference, true, nodes, nodes, topology, sizes);
    const uint end = node.subtree_end;
    if (node.occupied_area >= float((node.bounds.z - node.bounds.x) * (node.bounds.w - node.bounds.y))) { reference = end; continue; }
    const I active = asked & (skip <= reference);
    if (!some(active)) { reference = end; continue; }
    I outside, inside; front.place(node, px, py, outside, inside);
    const I open = active & ~outside;
    if (!some(open)) { reference = end; continue; }
    // A pixel that isn't full counts, whatever its weight.
    asked &= ~(open & ((node.leaves >> 28u) != 0u ? I(-1) : inside));
    if (!some(asked)) return asked;
    skip = metal::select(skip, U(end), active & outside);
    reference++;
  }
  return asked;
}
} // namespace packets

// `occupied_within`, for the fifteen pixels around `destination` too when it is in the packet.
template <class Nodes, class Bounds, class Topology>
bool occupied_within(metal::uint2 destination, float smallest, float largest, constant AdaptiveGatherSettings &settings, constant ConvolveSettings &lens, const Nodes &near_nodes,
                     const Nodes &far_nodes, metal::texture2d_array<float> aperture, const Bounds &aperture_bounds, const Topology &topology, constant _mslBufferSizes &sizes) {
  using namespace packets;
  const Packet &p = packet;
  int lane = 0;
  while (lane < p.count && !(p.at[lane].x == destination.x && p.at[lane].y == destination.y)) lane++;
  const int v = lane / LANES, first = v * LANES, count = metal::min(p.count - first, LANES);
  const bool axial = (lens_flags(lens) & GLOBAL_AXIAL_ABERRATION) != 0u;
  const bool known = lane < p.count && (lens_flags(lens) & GLOBAL_SIMPLE_DISC) != 0u &&
                     (axial ? channel_walks.turn == p.turn && channel_walks.made[NEAR][v] : discs.turn == p.turn && discs.made[NEAR][v]);
  if (known) {
    Occupied &o = occupied;
    if (o.turn != p.turn) { o.turn = p.turn; memset(o.made, 0, sizeof o.made); }
    if (!o.made[v]) {
      F px = 0.0f, py = 0.0f, low = 1.0f, high = 1.0f; I wanted = 0;
      for (int k = 0; k < count; k++) {
        px[k] = float(p.at[first + k].x); py[k] = float(p.at[first + k].y);
        const metal::float4 radii = axial ? channel_walks.result[NEAR][first + k].presence : discs.result[NEAR][first + k].presence;
        low[k] = o.smallest[first + k] = metal::min(metal::min(radii.x, radii.y), metal::min(radii.z, radii.w));
        high[k] = o.largest[first + k] = metal::max(metal::max(radii.x, radii.y), metal::max(radii.z, radii.w));
        wanted[k] = low[k] > 0.5f ? -1 : 0;
      }
      const I full = some(wanted) ? occupied_discs(px, py, low, high, wanted, settings, lens, near_nodes, topology, sizes) : wanted;
      for (int k = 0; k < count; k++) o.full[first + k] = full[k] != 0;
      o.made[v] = true;
    }
    if (smallest > 0.5f && o.smallest[lane] == smallest && o.largest[lane] == largest) return o.full[lane];
  }
  return occupied_within_one(destination, smallest, largest, settings, lens, near_nodes, far_nodes, aperture, aperture_bounds, topology, sizes);
}

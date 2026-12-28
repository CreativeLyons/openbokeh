// `potential_tree` of adaptive_convolution.wgsl for the pixels around `destination` too when it is in the packet; see
// channel_packets.h. build.rs includes this after that function and renames it to `potential_tree_one`.
template <class Nodes, class Bounds, class Topology>
LensIntegral potential_tree(metal::uint2 destination, metal::float4 radii, float sign_value, metal::uint2 origin, metal::uint2 extent, uint root_mask,
                            constant AdaptiveGatherSettings &settings, metal::sampler linear_sampler, metal::texture2d<float> near_color, metal::texture2d<float> far_color,
                            metal::texture2d<float> near_metadata, metal::texture2d<float> far_metadata, constant ConvolveSettings &lens, const Nodes &near_nodes,
                            const Nodes &far_nodes, metal::texture2d_array<float> aperture, const Bounds &aperture_bounds, const Topology &topology,
                            constant _mslBufferSizes &sizes) {
  using namespace packets;
  const int lane = metal::all(radii == radii.x) ? channel_lane(destination, sign_value, true, origin, settings, lens, near_color.i, near_metadata.i) : -1;
  Channels &d = channel_walks;
  const int v = lane / LANES;
  if (lane >= 0 && d.made[NEAR][v]) {
    const int first = v * LANES, count = metal::min(packet.count - first, LANES);
    // The gather asks for the potential discs of the largest front CoC that the near walk found in each channel.
    if (!d.made[POTENTIAL][v]) {
      F px, py, wanted[4]; U skips[4];
      channel_places(first, count, px, py);
      for (int c = 0; c < 4; c++) {
        wanted[c] = 1.0f; skips[c] = ~0u;
        for (int k = 0; k < count; k++) {
          const float own = d.result[NEAR][first + k].presence[c];
          d.radius[first + k][c] = own;
          if (own > 0.5f) { wanted[c][k] = own; skips[c][k] = 0u; }
        }
      }
      run_channels<POTENTIAL>(px, py, wanted, skips, count, d.result[POTENTIAL] + first, settings, lens, near_color.i, near_metadata.i, near_nodes, near_nodes, far_nodes, topology, sizes);
      d.made[POTENTIAL][v] = true;
    }
    LensIntegral result = d.result[POTENTIAL][lane];
    bool same = true;
    for (int c = 0; c < 4; c++) {
      if ((root_mask & (1u << c)) == 0u) { result.premul[c] = result.valid[c] = 0.0f; continue; }
      same &= d.radius[lane][c] == radii.x; result.presence[c] = radii.x;
    }
    if (same) return result;
  }
  return potential_tree_one(destination, radii, sign_value, origin, extent, root_mask, settings, linear_sampler, near_color, far_color, near_metadata, far_metadata, lens,
                            near_nodes, far_nodes, aperture, aperture_bounds, topology, sizes);
}

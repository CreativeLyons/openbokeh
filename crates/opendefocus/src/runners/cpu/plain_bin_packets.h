// `near_disc_bins` of adaptive_convolution.wgsl for the whole packet of packets.h when `destination` is in it. build.rs
// includes this in the gathers of plain discs, after that function, and renames it to `near_disc_bins_one`.
//
// Only some pixels ask for the bins, but where one does, most of those around it do too.
namespace packets {
struct BinnedPacket {
  uint turn = 0;
  Bins bins;
};
static thread_local BinnedPacket binned;
} // namespace packets

template <class Nodes, class Bounds, class Topology>
void near_disc_bins(metal::uint2 destination, metal::uint2 origin, metal::uint2 extent, thread NearBins &bins, constant AdaptiveGatherSettings &settings,
                    metal::sampler linear_sampler, metal::texture2d<float> near_color, metal::texture2d<float> far_color, metal::texture2d<float> near_metadata,
                    metal::texture2d<float> far_metadata, constant ConvolveSettings &lens, const Nodes &near_nodes, const Nodes &far_nodes,
                    metal::texture2d_array<float> aperture, const Bounds &aperture_bounds, const Topology &topology, 
                    constant _mslBufferSizes &sizes) {
  using namespace packets;
  Packet &p = packet; BinnedPacket &d = binned;
  const int lane = p.find(destination);
  // As in `circle_tree`.
  const metal::Image *const metadata = near_metadata.i, *const color = near_color.i;
  const bool whole = settings.frame.x * settings.frame.y > 1u && metadata->mw[0] == int(settings.frame.x) && metadata->mh[0] == int(settings.frame.y) &&
                     color->mw[0] == metadata->mw[0] && color->mh[0] == metadata->mh[0] && origin.x == 0u && origin.y == 0u &&
                     BYTES_near_nodes(sizes) / sizeof(NodeSums) >= topology[0].z;
  if (lane < 0 || !whole) {
    near_disc_bins_one(destination, origin, extent, bins, settings, linear_sampler, near_color, far_color, near_metadata, far_metadata, lens, near_nodes, far_nodes,
                       aperture, aperture_bounds, topology, sizes);
    return;
  }
  if (d.turn != p.turn) {
    d.turn = p.turn;
    memset(&d.bins, 0, sizeof d.bins);
    run<BINNED>(p, settings, lens, color, metadata, near_nodes, near_nodes, topology, sizes, &d.bins);
  }
  for (uint bin = 0; bin < FAR_FILL_BINS; bin++) {
    const F *const from = d.bins.sums[bin];
    for (int c = 0; c < 4; c++) bins.premul.inner[bin][c] += from[c][lane];
    bins.valid.inner[bin] += from[4][lane];
  }
}

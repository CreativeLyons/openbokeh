// `near_disc_bins` of adaptive_convolution.wgsl for the pixels around `destination` too when it is in the packet, for the
// lenses of lens_packets.h, image_packets.h and channel_packets.h. build.rs includes this after that function and renames it to `near_disc_bins_one`.
//
// Only some pixels ask for the bins, but where one does, most of those around it do too.
namespace packets {
struct BinnedDiscs {
  uint turn = 0;
  bool made[VECTORS];
  Bins bins[VECTORS];
};
static thread_local BinnedDiscs binned;

// The same for the discs of channel_packets.h.
struct BinnedChannels {
  uint turn = 0;
  bool made[VECTORS];
  ChannelBins bins[VECTORS];
};
static thread_local BinnedChannels binned_channels;

// `image_bins` for sixteen pixels of a tile, the ones from place `v * LANES` on.
struct BinnedImages {
  struct Set { metal::uint2 tile; int v; float scale; ImageBins bins; };
  uint turn = 0;
  int made = 0;
  // Every vector of pixels at up to four axial scales.
  Set sets[4 * VECTORS];
  // Only its place, and the choice of the tree and the scale.
  TileWalk walk;
};
static thread_local BinnedImages binned_images;

// The bins of the pixel in `lane` of the packet and of those beside it, and in `k` its place among them.
template <class Nodes, class Topology>
const ImageBins &image_bins_of(int lane, float scale, int &k, constant AdaptiveGatherSettings &settings, metal::sampler sampler, const metal::Image *color, const metal::Image *metadata,
                               constant ConvolveSettings &lens, const Nodes &near_nodes, const Nodes &far_nodes, metal::texture2d_array<float> aperture, const Topology &topology,
                               constant _mslBufferSizes &sizes) {
  const Packet &p = packet; BinnedImages &d = binned_images;
  const metal::uint2 tile = p.at[lane] / IMAGE_TILE * IMAGE_TILE;
  const auto here = [&](int l) { return p.at[l].x / IMAGE_TILE * IMAGE_TILE == tile.x && p.at[l].y / IMAGE_TILE * IMAGE_TILE == tile.y; };
  int place = 0;
  for (int l = 0; l < lane; l++) place += here(l);
  const int v = place / LANES;
  k = place % LANES;
  if (d.turn != p.turn) { d.turn = p.turn; d.made = 0; }
  for (int n = 0; n < d.made; n++) if (d.sets[n].v == v && d.sets[n].scale == scale && d.sets[n].tile.x == tile.x && d.sets[n].tile.y == tile.y) return d.sets[n].bins;
  if (d.made == 4 * VECTORS) d.made = 0;
  BinnedImages::Set &set = d.sets[d.made++];
  set.tile = tile; set.v = v; set.scale = scale; memset(&set.bins, 0, sizeof set.bins);
  F px = float(p.at[lane].x), py = float(p.at[lane].y);
  for (int l = 0, at = 0; l < p.count; l++) if (here(l)) {
    if (at / LANES == v) { px[at % LANES] = float(p.at[l].x); py[at % LANES] = float(p.at[l].y); }
    at++;
  }
  d.walk.tile = tile; d.walk.near_tree = true; d.walk.scale = scale;
  const bool monochrome = (lens_flags(lens) & GLOBAL_MONOCHROME_APERTURE) != 0u;
  const auto go = [&]<int C, Effects EFFECTS>() { run<C, EFFECTS, false, true>(d.walk, &px, &py, 1, 1.0f, settings, lens, sampler, color, metadata, near_nodes, far_nodes, aperture, topology, sizes, nullptr, nullptr, &set.bins); };
  if (has_coma(lens)) coma_walk(d.walk, 1.0f, lens, aperture, go, [&] { set.bins.share_first(); });
  else if (has_only_catseye(lens)) monochrome ? go.template operator()<1, CATSEYE_ONLY>() : go.template operator()<4, CATSEYE_ONLY>();
  else if (has_spherical(lens) || has_astigmatism(lens) || has_barndoors(lens)) monochrome ? go.template operator()<1, ANY>() : go.template operator()<4, ANY>();
  else monochrome ? go.template operator()<1, PLAIN>() : go.template operator()<4, PLAIN>();
  return set.bins;
}
} // namespace packets

template <class Nodes, class Bounds, class Topology>
void near_disc_bins(metal::uint2 destination, metal::uint2 origin, metal::uint2 extent, thread NearBins &bins, constant AdaptiveGatherSettings &settings,
                    metal::sampler linear_sampler, metal::texture2d<float> near_color, metal::texture2d<float> far_color, metal::texture2d<float> near_metadata,
                    metal::texture2d<float> far_metadata, constant ConvolveSettings &lens, const Nodes &near_nodes, const Nodes &far_nodes,
                    metal::texture2d_array<float> aperture, const Bounds &aperture_bounds, const Topology &topology, 
                    constant _mslBufferSizes &sizes) {
  using namespace packets;
  const Packet &p = packet; BinnedDiscs &d = binned;
  int lane = 0;
  while (lane < p.count && !(p.at[lane].x == destination.x && p.at[lane].y == destination.y)) lane++;
  // As in `circle_tree`, and as `integrate_disk` asks before it takes that walk.
  const metal::Image *const metadata = near_metadata.i, *const color = near_color.i;
  const bool whole = settings.frame.x * settings.frame.y > 1u && metadata->mw[0] == int(settings.frame.x) && metadata->mh[0] == int(settings.frame.y) &&
                     color->mw[0] == metadata->mw[0] && color->mh[0] == metadata->mh[0] && origin.x == 0u && origin.y == 0u;
  const bool known = (lens_flags(lens) & (GLOBAL_SIMPLE_DISC | GLOBAL_AXIAL_ABERRATION)) == GLOBAL_SIMPLE_DISC &&
                     ((lens_flags(lens) & GLOBAL_USE_NON_UNIFORM) == 0u || (non_uniform_flags(lens) & 0x20u) == 0u);
  if (lane < p.count && whole && walks_image(1.0f, lens, aperture)) {
    const bool monochrome = (lens_flags(lens) & GLOBAL_MONOCHROME_APERTURE) != 0u;
    const metal::float4 scales = is_axial_image_aperture(lens, aperture) ? image_scales(1.0f, lens) : metal::float4(1.0f);
    for (int c = 0; c < 4; c++) {
      int k;
      const ImageBins &from = image_bins_of(lane, scales[c], k, settings, linear_sampler, color, metadata, lens, near_nodes, far_nodes, aperture, topology, sizes);
      for (uint bin = 0; bin < FAR_FILL_BINS; bin++) {
        bins.premul.inner[bin][c] += from.premul[bin][c][k];
        bins.valid.inner[bin][c] += from.valid[bin][monochrome ? 0 : c][k];
      }
    }
    return;
  }
  if (whole && channel_lane(destination, 1.0f, true, origin, settings, lens, color, metadata) >= 0) {
    BinnedChannels &c = binned_channels;
    if (c.turn != p.turn) { c.turn = p.turn; memset(c.made, 0, sizeof c.made); }
    const int v = lane / LANES, first = v * LANES, count = metal::min(p.count - first, LANES);
    if (!c.made[v]) {
      F px, py, radii[4]; U skips[4], skip = ~0u;
      channel_places(first, count, px, py);
      for (int k = 0; k < count; k++) skip[k] = 0u;
      for (int n = 0; n < 4; n++) { radii[n] = 1.0f; skips[n] = skip; }
      memset(&c.bins[v], 0, sizeof c.bins[v]);
      run_channels<BINNED>(px, py, radii, skips, count, nullptr, settings, lens, color, metadata, near_nodes, near_nodes, far_nodes, topology, sizes, {}, &c.bins[v]);
      c.made[v] = true;
    }
    for (uint bin = 0; bin < FAR_FILL_BINS; bin++) for (int n = 0; n < 4; n++) {
      bins.premul.inner[bin][n] += c.bins[v].sums[bin][n][lane - first];
      bins.valid.inner[bin][n] += c.bins[v].sums[bin][4 + n][lane - first];
    }
    return;
  }
  if (lane >= p.count || !whole || !known) {
    near_disc_bins_one(destination, origin, extent, bins, settings, linear_sampler, near_color, far_color, near_metadata, far_metadata, lens, near_nodes, far_nodes,
                       aperture, aperture_bounds, topology, sizes);
    return;
  }
  if (d.turn != p.turn) { d.turn = p.turn; memset(d.made, 0, sizeof d.made); }
  const int v = lane / LANES, first = v * LANES, count = metal::min(p.count - first, LANES);
  if (!d.made[v]) {
    F px = 0.0f, py = 0.0f; U skip = ~0u;
    for (int k = 0; k < count; k++) { px[k] = float(p.at[first + k].x); py[k] = float(p.at[first + k].y); skip[k] = 0u; }
    memset(&d.bins[v], 0, sizeof d.bins[v]);
    run_discs<BINNED>(px, py, F(1.0f), skip, count, nullptr, settings, lens, color, metadata, near_nodes, near_nodes, far_nodes, topology, sizes, {}, &d.bins[v]);
    d.made[v] = true;
  }
  for (uint bin = 0; bin < FAR_FILL_BINS; bin++) {
    const F *const from = d.bins[v].sums[bin];
    const int k = lane - first;
    for (int c = 0; c < 4; c++) bins.premul.inner[bin][c] += from[c][k];
    bins.valid.inner[bin] += from[4][k];
  }
}

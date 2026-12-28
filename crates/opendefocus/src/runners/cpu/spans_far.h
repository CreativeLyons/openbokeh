// Puts the sums of spans.h where the far walks of channel_packets.h and fill_packets.h leave theirs. build.rs includes this
// after those. A source is hidden by what lies in the bins before it, and that part runs in a straight line between two bins, so
// the bins give the hidden sources exactly.
namespace spans {
constexpr bool FRONT = false;
static thread_local std::shared_ptr<Frame> frame_now;
inline void open(const void *key, constant AdaptiveGatherSettings &settings, constant ConvolveSettings &lens, const metal::Image *, const metal::Image *) { frame_open(key, -1.0f, settings, lens); }
inline void close(const void *key) { frame_close(key); }
inline void start(const void *key) { frame_now = frame_find(key); }
inline void stop() { frame_now.reset(); }
inline void hand_over(const Side &side, metal::uint2 frame, metal::texture2d<float> near_color, metal::texture2d<float> far_color, metal::texture2d<float> near_metadata, metal::texture2d<float> far_metadata) {
  using namespace packets;
  Packet &p = packet; const bool one = side.groups == 1;
  // Where the channels share a radius the engine looks for them in lens_packets.h.
  auto &result = one ? discs.result : channel_walks.result; auto &made = one ? discs.made : channel_walks.made;
  (one ? discs.turn : channel_walks.turn) = p.turn; memset(made, 0, sizeof made);
  const float area = side.lens.sx * side.lens.sy / PI;
  for (int lane = 0; lane < p.count; lane++) {
    const int x = int(p.at[lane].x), y = int(p.at[lane].y);
    if (y < band.top || y >= band.top + band.rows) return;
    LensIntegral &far = result[FAR][lane]; far.premul = far.valid = far.presence = metal::float4(0.0f);
    Texel bins[BINS]; band.at(x, y, bins);
    for (int b = 0; b < BINS; b++) {
      const Texel &t = bins[b]; fills.bins[lane][b] = t.weight[3] * area;
      for (int n = 0; n < 4; n++) if (t.weight[band.slot[n]] > 0.0f) { far.premul[n] += t.colour[n]; far.valid[n] += t.weight[band.slot[n]]; }
    }
    fills.bins[lane][0] += far_focus_fill(metal::float2{float(x), float(y)}, frame, near_color, far_color, near_metadata, far_metadata);
    const Occlusion own = occlusions.at[lane] = occlusion_of(p.at[lane], frame, fills.bins[lane]);
    LensIntegral &hidden = result[HIDDEN][lane]; hidden.premul = hidden.valid = hidden.presence = metal::float4(0.0f);
    FarOcclusion occlusion = far_unoccluded(); occlusion.full = own.full; occlusion.visible = own.visible;
    if (own.full < float(FAR_FILL_BINS)) for (int b = int(metal::max(own.full - FAR_DEEPER_SOFT, 0.0f)); b < BINS; b++) {
      const float part = far_bin_hidden(float(b), occlusion); const Texel &t = bins[b];
      for (int n = 0; n < 4; n++) if (t.weight[band.slot[n]] > 0.0f) { hidden.premul[n] += t.colour[n] * part; hidden.valid[n] += t.weight[band.slot[n]] * part; }
    }
    // The shader only asks whether there is a source.
    for (int n = 0; n < 4; n++) far.presence[n] = far.valid[n] > 0.0f ? 1.0f : 0.0f;
  }
  for (int v = 0; v < VECTORS; v++) made[FAR][v] = made[HIDDEN][v] = true;
  fills.turn = occlusions.turn = p.turn;
}
} // namespace spans

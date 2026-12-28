// Puts the sums of spans.h where the front walks of channel_packets.h and bin_packets.h leave theirs. build.rs includes this
// after those.
namespace spans {
constexpr bool FRONT = true;
static thread_local Occupied frame_occupied; static thread_local std::shared_ptr<Frame> frame_now;
// What the threads of a render share, and where a thread finds it at each row of workgroups.
inline void open(const void *key, constant AdaptiveGatherSettings &settings, constant ConvolveSettings &lens, const metal::Image *, const metal::Image *metadata) { occupied_open(key, settings, metadata); frame_open(key, 1.0f, settings, lens); }
inline void close(const void *key) { occupied_close(key); frame_close(key); }
inline void start(const void *key) { frame_occupied = occupied_find(key); lens_block = -1; frame_now = frame_find(key); }
inline void stop() { frame_now.reset(); }
// Whether the local layer has nothing to gather within `reach` pixels of a block of pixels, and all front pixels there are
// alike occupied, by `share`. Then only that share counts, see `local_channels`: it gathers sources with a CoC from 0.5 to 3.
AI bool quiet(const metal::Image *metadata, int left, int top, int right, int bottom, int reach, float &share) {
  const int width = metadata->mw[0], from = metal::max(left - reach, 0), to = metal::min(right + reach, width - 1);
  bool first = true;
  for (int y = metal::max(top - reach, 0); y <= metal::min(bottom + reach, metadata->mh[0] - 1); y++) {
    const metal::float4 *const metas = metadata->px[0] + size_t(y) * width;
    if (first) { share = metal::min(metal::max(metas[from].y, 0.0f), 1.0f); first = false; }
    bool other = false;
    for (int x = from; x <= to; x++) {
      const float valid = metal::min(metal::max(metas[x].y, 0.0f), 1.0f);
      other |= (valid != share) | ((metas[x].x > 0.5f * valid) & (metas[x].x < 3.0f * valid));
    }
    if (other) return false;
  }
  return !first;
}
// Each layer that the shader asks for is made here where the sums tell it, and left to the walks where they do not.
inline void hand_over(const Side &side, metal::uint2, metal::texture2d<float>, metal::texture2d<float>, metal::texture2d<float> near_metadata, metal::texture2d<float>) {
  using namespace packets;
  Packet &p = packet; const Band &own = band; const bool one = side.groups == 1;
  // Where the channels share a radius the engine looks for them in lens_packets.h.
  auto &result = one ? discs.result : channel_walks.result; auto &made = one ? discs.made : channel_walks.made; auto &binned_made = one ? binned.made : binned_channels.made;
  (one ? discs.turn : channel_walks.turn) = (one ? binned.turn : binned_channels.turn) = p.turn; memset(made, 0, sizeof made); memset(binned_made, 0, sizeof binned_made);
  for (int lane = 0; lane < p.count; lane++) if (int(p.at[lane].y) < own.top || int(p.at[lane].y) >= own.top + own.rows) return;
  int slot[4]; for (int n = 0; n < 4; n++) slot[n] = own.slot[n];
  for (int lane = 0; lane < p.count; lane++) {
    const int x = int(p.at[lane].x), y = int(p.at[lane].y); const Texel t = own.total(x, y);
    LensIntegral &front = result[NEAR][lane];
    for (int n = 0; n < 4; n++) {
      const float weight = t.weight[slot[n]];
      front.valid[n] = weight; front.premul[n] = weight > 0.0f ? t.colour[n] : 0.0f; front.presence[n] = weight > 0.0f ? own.largest(x, y, slot[n]) : 0.0f;
    }
  }
  const int vectors = (p.count + LANES - 1) / LANES;
  for (int v = 0; v < vectors; v++) made[NEAR][v] = true;

  // The potential discs of the largest front CoC that reaches each pixel, and whether they are fully occupied.
  if (!frame_occupied.sum) return;
  auto &filled = packets::occupied;
  for (int lane = 0; lane < p.count; lane++) {
    const metal::float4 radii = result[NEAR][lane].presence; if (one) discs.radius[lane] = radii.x; else channel_walks.radius[lane] = radii;
    LensIntegral &open = result[POTENTIAL][lane]; open.presence = metal::float4(0.0f);
    float full[3] = {}, whole[3] = {}, least = 3.0e38f, most = 0.0f; bool all = true;
    for (int g = 0; g < side.groups; g++) {
      const float coc = radii[__builtin_ctz(uint(side.mask[g]))]; least = metal::min(least, coc); most = metal::max(most, coc);
      if (coc > 0.5f) weigh_lens(frame_occupied, side, g, int(p.at[lane].x), int(p.at[lane].y), coc, full[g], whole[g]);
      all &= coc > 0.5f && full[g] == whole[g];
    }
    for (int n = 0; n < 4; n++) { open.premul[n] = full[slot[n]]; open.valid[n] = whole[slot[n]]; }
    filled.smallest[lane] = least; filled.largest[lane] = most; filled.full[lane] = all;
  }
  filled.turn = p.turn; memset(filled.made, 0, sizeof filled.made);
  for (int v = 0; v < vectors; v++) made[POTENTIAL][v] = filled.made[v] = true;

  // The bins, where more than one front layer may lie over a pixel.
  for (int v = 0; v < vectors; v++) {
    const int first = v * LANES, end = metal::min(first + LANES, p.count); bool layers = false;
    for (int lane = first; lane < end; lane++) layers |= result[NEAR][lane].valid.w > 0.99f * NEAR_LAYERS_FROM * result[POTENTIAL][lane].valid.w;
    if (!layers) continue;
    if (one) memset((void *)&binned.bins[v], 0, sizeof binned.bins[v]); else memset((void *)&binned_channels.bins[v], 0, sizeof binned_channels.bins[v]);
    for (int lane = first; lane < end; lane++) {
      Texel bins[BINS]; own.at(int(p.at[lane].x), int(p.at[lane].y), bins); const int k = lane - first;
      for (int b = 0; b < BINS; b++) for (int n = 0; n < 4; n++) {
        const float weight = bins[b].weight[slot[n]];
        if (!(weight > 0.0f)) continue;
        if (one) { binned.bins[v].sums[b][n][k] = bins[b].colour[n]; binned.bins[v].sums[b][4][k] = weight; }
        else { binned_channels.bins[v].sums[b][n][k] = bins[b].colour[n]; binned_channels.bins[v].sums[b][4 + n][k] = weight; }
      }
    }
    binned_made[v] = true;
  }

  // The local layer.
  const int reach = int(2.0f * side.largest * side.stretch + 2.0f); Locals &l = locals;
  if (l.turn != p.turn) { l.turn = p.turn; memset(l.made, 0, sizeof l.made); }
  const auto settle = [&](int first, int end) {
    int left = 1 << 30, top = 1 << 30, right = -1, bottom = -1; float share = 0.0f;
    for (int lane = first; lane < end; lane++) {
      left = metal::min(left, int(p.at[lane].x)); right = metal::max(right, int(p.at[lane].x)); top = metal::min(top, int(p.at[lane].y)); bottom = metal::max(bottom, int(p.at[lane].y));
    }
    if (!quiet(near_metadata.i, left, top, right, bottom, reach, share)) return false;
    const metal::float4 zero(0.0f), one(1.0f);
    for (int lane = first; lane < end; lane++) { LocalIntegral &r = l.result[lane]; r.premul = r.local_weight = r.split_weight = zero; r.support_weight = one; r.occupied_support = one * share; }
    return true;
  };
  if (settle(0, p.count)) for (int v = 0; v < vectors; v++) l.made[v] = true;
  else if (vectors > 1) for (int v = 0; v < vectors; v++) l.made[v] = settle(v * LANES, metal::min((v + 1) * LANES, p.count));
}
} // namespace spans

// The disc walks of adaptive_convolution.wgsl for sixteen pixels at a time. build.rs includes this in the kernels of
// plain discs, right after `circle_tree`, which it renames to `circle_tree_one`.
//
// Neighbouring pixels visit almost the same nodes, so a packet of pixels walks the tree once, with one lane of a
// vector for each. Every lane adds the same terms in the same order as `circle_tree_one`, so the sums are equal to the
// last bit, but for the potential discs of `searches` in `run`. Change the two together.
#define PLAIN_PACKETS
namespace packets {
// Rows of a workgroup in a packet. Two measured 7% to 10% faster than one, and four and eight slower than one.
constexpr int ROWS = 2, LANES = 8 * ROWS;
using F = metal::vec<float, LANES>;
using I = metal::vec<int, LANES>;
using U = metal::vec<uint, LANES>;
AI F keep(I mask, F value) { return metal::as<F>(mask & metal::as<I>(value)); }
AI bool some(I mask) { return __builtin_reduce_or(mask) != 0; }

// The walks that a pixel asks for. BINNED is NEAR in the bins of `near_disc_bins`, which plain_bin_packets.h keeps.
enum Walk { FAR, NEAR, POTENTIAL, WALKS, BINNED };

// The pixels that are rendered together, and the walks that were made for them so far.
struct Packet {
  metal::uint2 at[LANES];
  int count;
  // Goes up with each new set of pixels.
  uint turn = 0;
  bool made[WALKS];
  float radius[LANES];
  LensIntegral result[WALKS][LANES];
  void clear() { count = 0; turn++; made[FAR] = made[NEAR] = made[POTENTIAL] = false; }
  void add(metal::uint2 position) { at[count++] = position; }
  AI int find(metal::uint2 position) const {
    for (int lane = 0; lane < count; lane++) if (at[lane].x == position.x && at[lane].y == position.y) return lane;
    return -1;
  }
};
static thread_local Packet packet;
} // namespace packets
#include "bins.h"
namespace packets {

// Pixels of a 2x2 block in the order of textureGather.
constexpr uint BLOCK_X[4] = {0, 1, 1, 0}, BLOCK_Y[4] = {1, 1, 0, 0};

// `LeafQuad` or `load_leaf_meta` of one pixel.
struct Pixel { float inverse, coc, valid; };
template <bool near_tree> AI Pixel read_pixel(metal::float4 metadata) {
  const float valid = metal::clamp(metadata.y, 0.0f, 1.0f), inverse = valid > 0.0f ? 1.0f / valid : 0.0f;
  const float coc = metadata.x * inverse;
  if (!near_tree) return {inverse, metal::abs(coc), valid};
  return {inverse, metal::max(coc, 0.0f), valid * metal::smoothstep(1.0f, 2.0f, metal::max(coc, 0.0f))};
}

// Weight of the pixels at `x`, `y` from the lanes in a disc of `support`, already shifted by the aperture phase.
AI F disc(F x, F y, F support) {
  return metal::clamp(support - metal::sqrt(x * x + y * y) + 0.5f, 0.0f, 1.0f) / (support * support);
}

template <Walk walk, class Nodes, class Topology, class NearNodes>
void run(Packet &p, constant AdaptiveGatherSettings &settings, constant ConvolveSettings &lens, const metal::Image *color, const metal::Image *metadata,
         const Nodes &nodes, const NearNodes &near_nodes, const Topology &topology, constant _mslBufferSizes &sizes, Bins *bins = nullptr) {
  constexpr bool near_tree = walk != FAR, potential = walk == POTENTIAL;
  F px{}, py{}, radius{}; U skip = ~0u;
  for (int lane = 0; lane < p.count; lane++) {
    px[lane] = float(p.at[lane].x); py[lane] = float(p.at[lane].y);
    if (potential) radius[lane] = p.radius[lane];
    if (!potential || p.radius[lane] > 0.5f) skip[lane] = 0;
  }
  const metal::float2 shift = disc_phase(near_tree ? 1.0f : -1.0f, settings, lens);
  const F area_scale = 1.0f / metal::max(radius * radius, F(0.25f));
  F red = 0.0f, green = 0.0f, blue = 0.0f, alpha = 0.0f, valid = 0.0f, presence = 0.0f;
  const uint count = topology[0].z, width = uint(metadata->mw[0]);
  const metal::float4 *const colors = color->px[0], *const metas = metadata->px[0];
  // The pixels whose potential disc is large and lies inside the frame. It weighs PI, up to 0.3 % off the sum over its pixels, so
  // they search only for what is not occupied, up to POTENTIAL_OPEN of it, as in `image_tree`: from there on the exact value does
  // not matter. The shader adds up the whole disc: its tiles share their walks, and a branch alone does not know the rest.
  I searches = 0;
  if constexpr (potential) {
    const F reach = radius * (1.0f + metal::max(metal::abs(shift.x), metal::abs(shift.y))) + 1.0f;
    searches = (skip == 0u) & (radius >= WHOLE_LENS_MIN_RADIUS) & (px + 0.5f >= reach) & (py + 0.5f >= reach) &
               (px + 0.5f + reach <= float(settings.frame.x)) & (py + 0.5f + reach <= float(settings.frame.y));
  }
  const bool searching = potential && some(searches);
  uint reference = 0;
  while (reference < count) {
    if (searching) {
      skip = metal::select(skip, U(~0u), searches & (valid - red >= PI * POTENTIAL_OPEN));
      const uint next = __builtin_reduce_min(skip);
      if (next > reference) { reference = next; continue; }
    }
    const metal::uint4 place = topology[reference];
    const NodeSums &sums = nodes[reference];
    const uint end = place.z;
    if (!potential && sums.weighted_valid <= 0.0f) { reference = end; continue; }
    const uint left = place.x & 0xffffu, top = place.x >> 16u, right = place.y & 0xffffu, bottom = place.y >> 16u;
    I active = skip <= reference;
    if (searching && sums.occupied_area >= float((right - left) * (bottom - top))) {
      active &= ~searches;
      if (!some(active)) { reference = end; continue; }
    }

    // `aperture_node_class_unweighted` of a plain disc.
    F smallest, largest;
    if constexpr (potential) { smallest = largest = metal::max(radius, F(0.5f)); }
    else { smallest = metal::max(sums.coc_min, 0.5f); largest = metal::max(sums.coc_max, 0.5f); }
    F low_x = float(left) - px, high_x = float(right - 1u) - px, low_y = float(top) - py, high_y = float(bottom - 1u) - py;
    if constexpr (near_tree) {
      low_x += metal::min(shift.x * smallest, shift.x * largest); high_x += metal::max(shift.x * smallest, shift.x * largest);
      low_y += metal::min(shift.y * smallest, shift.y * largest); high_y += metal::max(shift.y * smallest, shift.y * largest);
    }
    constexpr float SLACK = 16.0f * 1.1920929e-7f;
    const F pad_x = metal::max(metal::max(metal::abs(low_x), metal::abs(high_x)), F(1.0f)) * SLACK;
    const F pad_y = metal::max(metal::max(metal::abs(low_y), metal::abs(high_y)), F(1.0f)) * SLACK;
    low_x -= pad_x; high_x += pad_x; low_y -= pad_y; high_y += pad_y;
    const F close_x = metal::max(metal::max(low_x, F(0.0f)), -high_x), close_y = metal::max(metal::max(low_y, F(0.0f)), -high_y);
    const F away_x = metal::max(metal::abs(low_x), metal::abs(high_x)), away_y = metal::max(metal::abs(low_y), metal::abs(high_y));
    const F outer = largest + 0.5f, inner = metal::max(smallest - 0.5f, F(0.0f));
    I open = active & ~(close_x * close_x + close_y * close_y >= outer * outer);
    if (!some(open)) { reference = end; continue; }
    I inside = open & (away_x * away_x + away_y * away_y <= inner * inner);
    float scale = 1.0f;
    if constexpr (!potential) {
      if (sums.coc_min < 0.5f) scale = sums.coc_min == sums.coc_max ? sums.coc_min * sums.coc_min / metal::max(sums.coc_min * sums.coc_min, 0.25f) : 0.0f;
      if (!(scale > 0.0f)) inside = 0;
    }
    // A node whose CoCs belong in different bins is asked for its parts.
    if (walk == BINNED && sums.coc_max > sums.coc_min * FAR_FILL_NODE_RATIO) inside = 0;
    const auto mean_coc = [&] { return metal::clamp(metal::sqrt(sums.occupied_area / sums.weighted_valid), sums.coc_min, sums.coc_max); };
    if (some(inside)) {
      if constexpr (potential) {
        const F weight = scale * area_scale;
        red += keep(inside, sums.occupied_area * weight);
        valid += keep(inside, float((right - left) * (bottom - top)) * weight);
      } else if constexpr (walk == BINNED) {
        bins->add(inside, mean_coc(), sums.weighted_premul, sums.weighted_valid, F(scale));
      } else {
        const metal::float4 premul = sums.weighted_premul * scale;
        red += keep(inside, F(premul.x)); green += keep(inside, F(premul.y)); blue += keep(inside, F(premul.z)); alpha += keep(inside, F(premul.w));
        valid += keep(inside, F(sums.weighted_valid * scale));
        presence = metal::max(presence, keep(inside, F(sums.coc_max)));
      }
      open &= ~inside;
      if (!some(open)) { reference = end; continue; }
    }

    // `is_edge_disk` and `edge_disk`, or their versions for the potential disc.
    if (potential || sums.coc_max - sums.coc_min <= EDGE_MAX_COC_RANGE) {
      const IntegralNode node{sums.weighted_premul, {left, top, right, bottom}, end, place.w, sums.coc_min, sums.coc_max, sums.weighted_valid, sums.occupied_area};
      const float side = float(right - left);
      I edge = 0;
      if constexpr (potential) {
        if (is_edge_potential(node, 1.0e9f, lens, near_nodes, topology, sizes))
          edge = open & (radius >= metal::max(EDGE_MIN_RADIUS, EDGE_MIN_RADIUS_SIDES * side));
      } else if (is_edge_disk(node, reference, near_tree, lens, near_nodes, nodes, topology, sizes)) edge = open;
      if (some(edge)) {
        F coc = radius;
        if constexpr (!potential) coc = edge_coc(node);
        const float half = 0.5f * side;
        const F x = float(left) - px + 0.5f * (half - 1.0f), y = float(top) - py + 0.5f * (half - 1.0f);
        F cover[4];
        for (int k = 0; k < 4; k++) {
          const F bx = (x + half * float(BLOCK_X[k])) + shift.x * coc, by = (y + half * float(BLOCK_Y[k])) + shift.y * coc;
          cover[k] = metal::clamp((coc - metal::sqrt(bx * bx + by * by)) / half + 0.5f, 0.0f, 1.0f);
        }
        F weight = 0.25f * ((cover[0] + cover[1]) + (cover[2] + cover[3]));
        if constexpr (potential) {
          weight = weight / (radius * radius);
          red += keep(edge, sums.occupied_area * weight);
          valid += keep(edge, side * side * weight);
        } else if constexpr (walk == BINNED) {
          bins->add(edge, mean_coc(), sums.weighted_premul, sums.weighted_valid, weight);
        } else {
          red += keep(edge, sums.weighted_premul.x * weight); green += keep(edge, sums.weighted_premul.y * weight);
          blue += keep(edge, sums.weighted_premul.z * weight); alpha += keep(edge, sums.weighted_premul.w * weight);
          valid += keep(edge, sums.weighted_valid * weight);
          presence = metal::max(presence, keep(edge & (weight > 0.0f), F(sums.coc_max)));
        }
        open &= ~edge;
        if (!some(open)) { reference = end; continue; }
      }
    }
    skip = metal::select(skip, U(end), active & ~open);
    reference++;

    const uint leaves = place.w;
    if (leaves == QUAD_LEAVES) {
      F weights[4]; Pixel pixels[4]; const metal::float4 *texels[4];
      for (int k = 0; k < 4; k++) {
        const size_t at = size_t(top + BLOCK_Y[k]) * width + left + BLOCK_X[k];
        pixels[k] = read_pixel<near_tree>(metas[at]);
        texels[k] = colors + at;
        F support = potential ? metal::max(radius, F(0.5f)) : F(metal::max(pixels[k].coc, 0.5f));
        F x = (float(left) - px) + float(BLOCK_X[k]), y = (float(top) - py) + float(BLOCK_Y[k]);
        if constexpr (near_tree) { x += shift.x * support; y += shift.y * support; }
        if (potential) weights[k] = disc(x, y, support);
        else weights[k] = pixels[k].valid > 0.0f && pixels[k].coc > GATHER_MIN_COC ? disc(x, y, support) * pixels[k].valid : F(0.0f);
      }
      if constexpr (potential) {
        red += keep(open, (weights[0] * pixels[0].valid + weights[1] * pixels[1].valid) + (weights[2] * pixels[2].valid + weights[3] * pixels[3].valid));
        valid += keep(open, (weights[0] + weights[1]) + (weights[2] + weights[3]));
      } else {
        I reached[4], any = 0;
        for (int k = 0; k < 4; k++) any |= reached[k] = weights[k] > 0.0f;
        any &= open;
        if constexpr (walk == BINNED) {
          for (int k = 0; k < 4; k++) if (some(any & reached[k])) bins->add(any & reached[k], pixels[k].coc, *texels[k] * pixels[k].inverse, 1.0f, weights[k]);
        } else if (some(any)) {
          F w[4];
          for (int k = 0; k < 4; k++) w[k] = weights[k] * pixels[k].inverse;
          const auto sum = [&](int c) { return keep(any, ((*texels[0])[c] * w[0] + (*texels[1])[c] * w[1]) + ((*texels[2])[c] * w[2] + (*texels[3])[c] * w[3])); };
          red += sum(0); green += sum(1); blue += sum(2); alpha += sum(3);
          valid += keep(any, (weights[0] + weights[1]) + (weights[2] + weights[3]));
          for (int k = 0; k < 4; k++) presence = metal::max(presence, keep(any & reached[k], F(pixels[k].coc)));
        }
      }
      continue;
    }
    if ((leaves >> 28u) == 0u) continue;
    // Pixels at the edges of frames whose sides aren't powers of two.
    const uint half = leaves & 0x0fffffffu;
    for (uint child = 0; child < 4u; child++) {
      if ((leaves & (1u << (28u + child))) == 0u) continue;
      const uint x = left + (child & 1u) * half, y = top + (child >> 1u) * half;
      const size_t at = size_t(y) * width + x;
      const Pixel pixel = read_pixel<near_tree>(metas[at]);
      if (!potential && !(pixel.valid > 0.0f && pixel.coc > 0.5f)) continue;
      const F coc = potential ? radius : F(pixel.coc);
      F dx = float(x) - px, dy = float(y) - py;
      if constexpr (near_tree) { dx += shift.x * coc; dy += shift.y * coc; }
      const F weight = keep(open, disc(dx, dy, metal::max(coc, F(0.5f))));
      if constexpr (potential) { red += pixel.valid * weight; valid += weight; continue; }
      const I hit = weight > 0.0f;
      if (!some(hit)) continue;
      const metal::float4 own = colors[at] * pixel.inverse; const F share = pixel.valid * weight;
      if constexpr (walk == BINNED) { bins->add(hit, pixel.coc, own, 1.0f, share); continue; }
      red += keep(hit, own.x * share); green += keep(hit, own.y * share); blue += keep(hit, own.z * share); alpha += keep(hit, own.w * share);
      valid += share;
      presence = metal::max(presence, keep(hit, F(pixel.coc)));
    }
  }
  if constexpr (walk == BINNED) return;
  else {
  if (searching) {
    red = metal::select(red, PI - (valid - red), searches);
    valid = metal::select(valid, F(PI), searches);
  }
  for (int lane = 0; lane < p.count; lane++) {
    if (potential) p.result[walk][lane] = {metal::float4(red[lane]), metal::float4(valid[lane]), metal::float4(0.0f)};
    else p.result[walk][lane] = {metal::float4{red[lane], green[lane], blue[lane], alpha[lane]}, metal::float4(valid[lane]), metal::float4(presence[lane])};
  }
  p.made[walk] = true;
  }
}
} // namespace packets

// `circle_tree`, for the whole packet when `destination` is in it.
template <class Nodes, class Bounds, class Topology>
AI LensIntegral circle_tree(metal::uint2 destination, float sign_value, bool near_tree, float potential_radius, constant AdaptiveGatherSettings &settings,
                            metal::sampler linear_sampler, metal::texture2d<float> near_color, metal::texture2d<float> far_color,
                            metal::texture2d<float> near_metadata, metal::texture2d<float> far_metadata, constant ConvolveSettings &lens, const Nodes &near_nodes,
                            const Nodes &far_nodes, metal::texture2d_array<float> aperture, const Bounds &aperture_bounds, const Topology &topology,
                            constant _mslBufferSizes &sizes) {
  using namespace packets;
  Packet &p = packet;
  const Walk walk = potential_radius > 0.5f ? POTENTIAL : near_tree ? NEAR : FAR;
  const metal::Image *const metadata = near_tree ? near_metadata.i : far_metadata.i, *const color = near_tree ? near_color.i : far_color.i;
  const int lane = p.find(destination);
  // Placeholders are smaller than the frame. They read as zero, which only the checked reads of the shader do.
  const bool whole = settings.frame.x * settings.frame.y > 1u && metadata->mw[0] == int(settings.frame.x) && metadata->mh[0] == int(settings.frame.y) &&
                     color->mw[0] == metadata->mw[0] && color->mh[0] == metadata->mh[0] &&
                     (near_tree ? BYTES_near_nodes(sizes) : BYTES_far_nodes(sizes)) / sizeof(NodeSums) >= topology[0].z;
  if (lane >= 0 && whole && near_tree == (sign_value > 0.0f)) {
    if (!p.made[walk]) {
      if (walk == FAR) run<FAR>(p, settings, lens, color, metadata, far_nodes, near_nodes, topology, sizes);
      else if (walk == NEAR) run<NEAR>(p, settings, lens, color, metadata, near_nodes, near_nodes, topology, sizes);
      else if (p.made[NEAR]) {
        // The gather asks for the potential disc of the largest front CoC that the near walk found.
        for (int k = 0; k < p.count; k++) p.radius[k] = p.result[NEAR][k].presence.x;
        run<POTENTIAL>(p, settings, lens, color, metadata, near_nodes, near_nodes, topology, sizes);
      }
    }
    if (p.made[walk] && (walk != POTENTIAL || p.radius[lane] == potential_radius)) return p.result[walk][lane];
  }
  return circle_tree_one(destination, sign_value, near_tree, potential_radius, settings, linear_sampler, near_color, far_color, near_metadata, far_metadata, lens,
                         near_nodes, far_nodes, aperture, aperture_bounds, topology, sizes);
}

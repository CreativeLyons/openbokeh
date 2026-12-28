// The potential disc of coma for the pixels of a tile, each with a CoC of its own: `image_tree` of
// adaptive_convolution.wgsl with a potential radius. image_packets.h includes this.
//
// The shader decides about a node for a whole tile and one CoC. Nearly every pixel of a tile in front has another one, so
// here they are decided about sixteen at a time, and all pixels take one walk, in which each skips what its own CoC has
// settled. Change this together with `image_decide`, `coma_box`, `coma_deviation`, `coma_mean_weight` and `coma_sample`.
namespace packets {
// The power of two in a positive number, and the power of two itself.
AI I whole_log2(F value) { return (metal::as<I>(value) >> 23) - 127; }
AI F two_to(I power) { return metal::as<F>((power + 127) << 23); }
// `quick_log2`.
AI F quick_log2(F value) {
  const I bits = metal::as<I>(value) - 0x3f3504f3;
  const F whole = __builtin_convertvector(bits >> 23, F), part = metal::as<F>((bits & 0x007fffff) + 0x3f3504f3);
  const F s = (part - 1.0f) / (part + 1.0f), t = s * s;
  return whole + s * (2.88539008f + t * (0.961796694f + t * (0.577078016f + t * (0.412198583f + t * 0.320598898f))));
}
AI int first_of(I mask) { int lane = 0; while (mask[lane] == 0) lane++; return lane; }

// Two places in the table of shapes and the way between them: group layers `level` and `next_level` at the mips `mip` and
// `next_mip`. The pixels that read the same places read them together.
struct ComaRead { I level, mip, next_level, next_mip; F share; };

struct ComaTable {
  const metal::Image *image; int layers, last;
  ComaTable(metal::texture2d_array<float> aperture) : image(aperture.i), layers(int(coma_layers(aperture))), last(aperture.i->mips - 1) {}
  AI Mip at(int layer, int mip) const {
    const int l = metal::min(layer, image->layers - 1); const size_t w = image->mw[mip], h = image->mh[mip];
    return {image->px[mip] + l * w * h, int(w), int(h), image->alpha[mip] + l * (w + 2) * (h + 2)};
  }
  // `coma_texel` without the light of the box.
  template <int C> AI Weights<C> texel(const ComaShape &shape, int level, int mip, F u, F v) const {
    const int layer = (int(shape.layer) * layers + level) % image->layers;
    Weights<C> a = bilinear<C>(at(layer, mip), u, v); const Weights<C> b = bilinear<C>(at(layer + layers, mip), u, v);
    for (int k = 0; k < C; k++) a.c[k] = a.c[k] + (b.c[k] - a.c[k]) * shape.blend;
    return a;
  }
  template <int C> AI Weights<C> read(const ComaShape &shape, const ComaRead &from, I wanted, F u, F v) const {
    Weights<C> all;
    for (int k = 0; k < C; k++) all.c[k] = 0.0f;
    while (some(wanted)) {
      const int lane = first_of(wanted);
      const I same = wanted & (from.level == from.level[lane]) & (from.mip == from.mip[lane]) & (from.next_level == from.next_level[lane]) & (from.next_mip == from.next_mip[lane]);
      Weights<C> a = texel<C>(shape, from.level[lane], from.mip[lane], u, v);
      if (some(same & (from.share != 0.0f))) {
        const Weights<C> b = texel<C>(shape, from.next_level[lane], from.next_mip[lane], u, v);
        for (int k = 0; k < C; k++) a.c[k] = a.c[k] + (b.c[k] - a.c[k]) * from.share;
      }
      for (int k = 0; k < C; k++) all.c[k] += keep(same, a.c[k]);
      wanted &= ~same;
    }
    return all;
  }
  // The places for the mip `lod` of the shapes themselves.
  AI ComaRead shapes(F lod) const {
    const F held = metal::clamp(metal::rint(lod * COMA_LOD_STEPS) / COMA_LOD_STEPS, 0.0f, float(last)), low = metal::floor(held); const I mip = __builtin_convertvector(low, I);
    return {I(0), mip, I(0), metal::min(mip + 1, I(last)), held - low};
  }
  // The places that `coma_square_weight` reads for a square of `side` pixels.
  AI ComaRead square(uint side, F texels) const {
    if (side == 1u) return shapes(metal::max(quick_log2(texels), F(0.0f)));
    const I fine = texels >= 1.0f, power = metal::min(whole_log2(metal::max(texels, F(1.0f))), I(last)), group = int(metal::ctz(side));
    // Between two mips the share is that of the area.
    const F over = texels / two_to(power), area = either(power < last, metal::rint((over * over - 1.0f) / 3.0f * COMA_LOD_STEPS) / COMA_LOD_STEPS, F(0.0f));
    const F spread = (float(side * side) - 1.0f) * texels * texels + 1.0f; const I lower = whole_log2(spread) >> 1;
    const F base = two_to(2 * lower);
    const auto pick = [&](I one, I other) { return metal::select(other, one, fine); };
    return {pick(group, lower), pick(power, I(0)), pick(group, metal::min(lower + 1, I(int(GROUP_LEVELS)))), pick(metal::min(power + 1, I(last)), I(0)), either(fine, area, (spread - base) / (3.0f * base))};
  }
  // The red of `layer`, which holds a deviation, and of the next shape's: the larger one.
  AI F deviation(int layer, int mip, F u, F v) const {
    const auto one = [&](const Mip &from) {
      const F x = u * float(from.width) - 0.5f, y = v * float(from.height) - 0.5f, gx = metal::floor(x), gy = metal::floor(y);
      const F fx = metal::rint((x - gx) * 256.0f) / 256.0f, fy = metal::rint((y - gy) * 256.0f) / 256.0f;
      const auto inside = [](F value, int size) { return __builtin_convertvector(metal::clamp(value, 0.0f, float(size - 1)), I); };
      const I x0 = inside(gx, from.width), x1 = inside(gx + 1.0f, from.width), row0 = inside(gy, from.height) * from.width, row1 = inside(gy + 1.0f, from.height) * from.width;
      F a, b, c, d;
      for (int lane = 0; lane < LANES; lane++) {
        const metal::float4 *const above = from.base + row0[lane], *const below = from.base + row1[lane];
        a[lane] = above[x0[lane]].x; b[lane] = above[x1[lane]].x; c[lane] = below[x0[lane]].x; d[lane] = below[x1[lane]].x;
      }
      const F t = a + (b - a) * fx, w = c + (d - c) * fx;
      return t + (w - t) * fy;
    };
    return metal::max(one(at(layer, mip)), one(at(layer + int(COMA_LAYERS), mip)));
  }
};

// A box of `coma_sized` with a radius for each pixel.
struct ComaBoxes {
  F middle, along, across;
  ComaBoxes(const ComaShape &shape, F radius) {
    const F t = metal::clamp((radius - COMA_FROM) / (COMA_FULL - COMA_FROM), 0.0f, 1.0f), grown = t * t * (3.0f - 2.0f * t), least = COMA_THIN / radius;
    middle = shape.box.x * grown;
    along = metal::max(1.0f + (shape.box.y - 1.0f) * grown, least); across = metal::max(1.0f + (shape.box.z - 1.0f) * grown, least);
  }
};

// `premul` and `valid` get the discs of `count` pixels with the CoCs `blur`, which rise.
template <int C, class Nodes, class Topology>
void run_coma_potential(metal::uint2 tile, float scale, const F *px, const F *py, const F *blur, int count, F (*premul)[VECTORS], F (*valid)[VECTORS], constant AdaptiveGatherSettings &settings,
                        constant ConvolveSettings &lens, metal::texture2d<float> near_metadata, metal::texture2d<float> far_metadata, const Nodes &near_nodes, const Nodes &far_nodes,
                        metal::texture2d_array<float> aperture, const Topology &topology, constant _mslBufferSizes &sizes) {
  using metal::float2;
  const int vectors = (count + LANES - 1) / LANES;
  // What the shader decides the walk by for the pixels with one CoC, and which of them each pixel has.
  struct Kind { F blur, radius, size, support2, texels, tolerance, bend; I mip, fine; U skip; } kinds[VECTORS];
  int own[MOST], different = 0;
  for (int v = 0; v < count; v++) {
    const float one = blur[v / LANES][v % LANES];
    if (different == 0 || kinds[(different - 1) / LANES].blur[(different - 1) % LANES] != one) { kinds[different / LANES].blur[different % LANES] = one; different++; }
    own[v] = different - 1;
  }
  for (int v = count; v < vectors * LANES; v++) own[v] = own[0];
  const int groups_of = (different + LANES - 1) / LANES;
  const ImageGroups groups = image_groups(tile, true, true, IMAGE_TILE, settings, lens, near_nodes, far_nodes, aperture, topology, sizes);
  const Lens at_lens(1.0f, settings, lens);
  const ComaTable table(aperture);
  const float width = float(lens.filter_resolution.x), resolution = float(metal::max(lens.filter_resolution.x, lens.filter_resolution.y));
  const float2 aspect = pixel_aspect_scale(lens), stretch = aperture_stretch(lens), round = aperture_squeeze(lens), extent_share = aperture_extent(lens);
  const float2 tile_low = metal::cv<float2>(tile), tile_high = tile_low + float(IMAGE_TILE - 1u), tile_center = 0.5f * (tile_low + tile_high);
  const float2 region = metal::cv<float2>(metal::int2{lens.full_region.x, lens.full_region.y}), tile_half = float2(0.5f * float(IMAGE_TILE - 1u)) * aspect;
  const float widest = metal::max(aspect.x, aspect.y), roundest = metal::max(round.x, round.y), corner_steps = 2.0f * float(COMA_STEPS - 1u) / metal::length(screen_normalizer(lens) * aspect);
  const bool warped = has_astigmatism(lens), spherical = has_spherical(lens), straight = stretch.x == 1.0f && stretch.y == 1.0f;
  for (int g = 0; g < groups_of; g++) {
    Kind &k = kinds[g];
    for (int lane = 0; lane < LANES; lane++) { const bool used = g * LANES + lane < different; k.skip[lane] = used ? 0u : ~0u; if (!used) k.blur[lane] = k.blur[0]; }
    k.radius = k.blur * scale; k.size = metal::max(k.radius, F(0.5f));
    const F support = k.size + 0.51f;
    k.support2 = support * support; k.texels = resolution / (2.0f * k.radius);
    k.tolerance = GROUP_TOLERANCE * PI * groups.mean_weight * (k.blur * k.blur) * scale * scale * extent_share.x * extent_share.y * COMA_TOLERANCE;
    k.bend = spherical ? at_lens.k(k.radius, 1.0f) : F(0.0f);
    // The mip of the deviations is rounded up.
    const F fine = metal::max(k.texels, F(1.0f)); const I power = whole_log2(fine);
    k.mip = power + ((two_to(power) < fine) & 1); k.fine = ~(__builtin_convertvector(k.mip, F) > groups.last_lod);
    k.mip = metal::min(k.mip, I(table.last));
  }
  F radius[VECTORS], inverse[VECTORS], leaf[VECTORS], size[VECTORS], soft[VECTORS]; I open[VECTORS];
  for (int n = 0; n < vectors; n++) {
    radius[n] = blur[n] * scale; inverse[n] = 1.0f / (radius[n] * radius[n]); leaf[n] = 1.0f / metal::max(radius[n] * radius[n], F(0.25f)); size[n] = metal::max(radius[n], F(0.5f));
    const F t = metal::clamp((size[n] - COMA_FROM) / (COMA_FULL - COMA_FROM), 0.0f, 1.0f); soft[n] = COMA_FROM_SOFT * (1.0f - t * t * (3.0f - 2.0f * t));
    for (int c = 0; c < C; c++) premul[c][n] = valid[c][n] = 0.0f;
  }
  const uint nodes = tree_length(topology, sizes);
  uint reference = 0;
  while (reference < nodes) {
    uint next = ~0u;
    for (int g = 0; g < groups_of; g++) next = metal::min(next, uint(__builtin_reduce_min(kinds[g].skip)));
    if (next > reference) { reference = next; continue; }
    const IntegralNode node = load_node(reference, true, near_nodes, far_nodes, topology, sizes);
    const metal::uint2 extent = metal::uint2(node.bounds.zw) - metal::uint2(node.bounds.xy);
    const float2 low = metal::cv<float2>(metal::uint2(node.bounds.xy)), high = metal::cv<float2>(metal::uint2(node.bounds.zw) - 1u), center = 0.5f * (low + high), middle = center - tile_center;
    const ComaShape shape = coma_shape_at(center, float2(0.0f), true, lens);
    const float area = float(extent.x * extent.y), side = float(extent.x), wide = side + float(IMAGE_TILE - 1u);
    const bool square = groups.enabled && extent.x == extent.y && extent.x <= (1u << GROUP_LEVELS) && metal::popcount(extent.x) == 1u;
    const float spread = metal::sqrt(metal::max(node.occupied_area * (area - node.occupied_area), 0.0f));
    const bool rim = square && extent.x <= EDGE_MAX_SIDE && (node.occupied_area <= 0.0f || node.occupied_area >= EDGE_MIN_VALID * area);

    // `coma_box`: what it is made of but for the radius.
    const float2 half = 0.5f * (high - low) * aspect, shown = middle * aspect, both = half + tile_half, turned = metal::abs(shape.direction);
    const float2 from_centre = region + center - lens.center;
    const float reach_of_node = metal::length(half), away = metal::length(shown) + metal::length(tile_half) + reach_of_node, from_middle = metal::max(metal::length(from_centre * aspect) - reach_of_node, 1.0e-3f), large = metal::max(reach_of_node, 1.0e-3f);
    const metal::float4 slope = corner_steps * metal::abs(lens.coma_boxes.inner[shape.layer + 1u] - lens.coma_boxes.inner[shape.layer]);
    const float shown_along = shown.x * shape.direction.x + shown.y * shape.direction.y, shown_across = shown.y * shape.direction.x - shown.x * shape.direction.y;
    const float spread_along = both.x * turned.x + both.y * turned.y, spread_across = both.x * turned.y + both.y * turned.x;
    float small_reach = 0.0f;

    int whole_kinds[MOST]; bool any_whole = false, any_rim = false, any_parts = false;
    for (int g = 0; g < groups_of; g++) {
      Kind &k = kinds[g];
      const I active = k.skip <= reference;
      I parts = 0, by_mean = 0, by_rim = 0;
      if (some(active)) {
        const F r = k.size, thin = COMA_THIN / r, box_y = metal::max(F(shape.box.y), thin), box_z = metal::max(F(shape.box.z), thin);
        const F place_x = (shown_along / r + shape.box.x) / box_y * r, place_y = shown_across / r / box_z * r;
        F wide_x = spread_along / box_y, wide_y = spread_across / box_z;
        const F turn = metal::min(away / from_middle, 2.0f * away / large) * metal::abs(box_y - box_z) / metal::min(box_y, box_z) + metal::min(r / from_middle, 2.0f * r / large) * metal::abs(shape.box.x);
        wide_x += reach_of_node * (turn + slope.y * (metal::abs(place_x) + wide_x) + slope.x * r) / box_y;
        wide_y += reach_of_node * (turn + slope.z * (metal::abs(place_y) + wide_y)) / box_z;
        wide_x += metal::max(0.5f / box_y - 0.5f, F(0.0f)); wide_y += metal::max(0.5f / box_z - 0.5f, F(0.0f));
        F x0 = place_x - wide_x, x1 = place_x + wide_x, y0 = place_y - wide_y, y1 = place_y + wide_y;
        const I sharp = r < COMA_FULL;
        if (some(sharp & active)) {
          if (small_reach == 0.0f) small_reach = metal::max(coma_reach(region + low, region + high + 1.0f, lens), 1.0f);
          const float2 from = (shown - half - tile_half - 1.0f) / small_reach, to = (shown + half + tile_half + 1.0f) / small_reach;
          x0 = either(sharp, F(from.x), x0); y0 = either(sharp, F(from.y), y0); x1 = either(sharp, F(to.x), x1); y1 = either(sharp, F(to.y), y1);
        }
        const float margin = 16.0f * 1.1920929e-7f;
        const F more_x = metal::max(metal::max(metal::abs(x0), metal::abs(x1)), F(1.0f)) * margin, more_y = metal::max(metal::max(metal::abs(y0), metal::abs(y1)), F(1.0f)) * margin;
        x0 -= more_x; x1 += more_x; y0 -= more_y; y1 += more_y;
        const F near_x = metal::max(metal::max(x0, F(0.0f)), -x1), near_y = metal::max(metal::max(y0, F(0.0f)), -y1);
        parts = active & ~(near_x * near_x + near_y * near_y >= k.support2);
        I clear = -1;
        if (at_lens.masked && some(parts)) {
          I shut;
          at_lens.tile_bounds({F(low.x - tile_high.x), F(low.y - tile_high.y), F(high.x - tile_low.x), F(high.y - tile_low.y)}, tile_low, tile_high, k.blur, k.blur, shut, clear);
          parts &= ~shut;
        }
        const I asked = parts & clear & (k.radius > 0.5f) & k.fine;
        if (square && some(asked)) {
          // `coma_deviation` where the middle of the node lies, and what follows from it.
          const ComaShape seen = straight ? shape : coma_shape_at(tile_center, middle * stretch, true, lens);
          const float2 at = straight ? shown : middle * stretch * aspect;
          const F u = 0.5f - 0.5f * ((at.x * seen.direction.x + at.y * seen.direction.y) / k.radius + seen.box.x) / seen.box.y;
          const F v = 0.5f - 0.5f * ((at.y * seen.direction.x - at.x * seen.direction.y) / k.radius) / seen.box.z;
          const F sides = warped ? metal::max(x1 / round.x - x0 / round.x, y1 / round.y - y0 / round.y) + 1.0f - float(IMAGE_TILE - 1u) : F(side);
          const F covered = (sides + float(IMAGE_TILE - 1u)) * metal::min(k.texels, F(1.0f));
          const I level = metal::max(__builtin_convertvector(metal::ceil(quick_log2(covered) - 0.01f), I), I(1));
          I left = asked & (level <= int(GROUP_LEVELS)) & ~(sides + float(IMAGE_TILE - 1u) > k.radius * metal::min(seen.box.y, seen.box.z));
          if (extent.x != 2u || warped || spread > 0.0f || spherical) {
            I good = 0;
            while (some(left)) {
              const int lane = first_of(left); const I same = left & (level == level[lane]) & (k.mip == k.mip[lane]);
              const F deviation = table.deviation(int((seen.layer * COMA_LAYERS + GROUP_LEVELS + uint(level[lane])) % uint(table.image->layers)), k.mip[lane], u, v) / (seen.box.y * seen.box.z);
              I smooth = same & (deviation >= 0.0f) & (deviation * spread <= k.tolerance);
              if (extent.x != 2u || warped) smooth &= deviation <= COMA_MAX_DEVIATION * groups.mean_weight;
              if (spherical && some(smooth)) {
                const float2 off = middle * aspect * stretch;
                const F diagonal = warped ? 0.5f * length(metal::max(x1 / round.x - x0 / round.x - float(IMAGE_TILE - 1u), F(0.0f)) * round.x, metal::max(y1 / round.y - y0 / round.y - float(IMAGE_TILE - 1u), F(0.0f)) * round.y)
                                          : F(0.7071068f * (side - 1.0f) * metal::sqrt(0.5f * metal::dot(round, round)));
                smooth &= Lens::even(F(metal::length(off)), diagonal, k.radius, k.bend, metal::min(occupancy_spread(node) + deviation / groups.mean_weight, F(1.0f)));
              }
              good |= smooth; left &= ~same;
            }
            left = good;
          }
          by_mean = left;
        }
        if (rim) by_rim = parts & clear & ~by_mean & (k.radius >= COMA_EDGE_SIDES * side * roundest);
        parts &= ~(by_mean | by_rim);
        k.skip = metal::select(k.skip, U(node.subtree_end), active & ~parts);
      }
      any_whole |= some(by_mean); any_rim |= some(by_rim); any_parts |= some(parts);
      const I kind = (by_mean & 1) | (by_rim & 2) | (parts & 4);
      memcpy(whole_kinds + g * LANES, &kind, sizeof kind);
    }
    if (!any_whole && !any_rim && !any_parts) { reference++; continue; }
    I kind[VECTORS];
    for (int v = 0; v < vectors * LANES; v++) kind[v / LANES][v % LANES] = whole_kinds[own[v]];

    // `coma_mean_weight`.
    for (int across = 0; across < 2; across++) if (across ? any_rim : any_whole) {
      const uint part = across ? extent.x / 2u : extent.x;
      const float box = metal::rsqrt(shape.box.y * shape.box.z), light = 1.0f / (shape.box.y * shape.box.z);
      for (int n = 0; n < vectors; n++) {
        const I wanted = (kind[n] & (across ? 2 : 1)) != 0;
        if (!some(wanted)) continue;
        const F shown_x = (center.x - px[n]) * aspect.x / radius[n], shown_y = (center.y - py[n]) * aspect.y / radius[n];
        const F u = 0.5f - 0.5f * ((shown_x * shape.direction.x + shown_y * shape.direction.y + shape.box.x) / shape.box.y), v = 0.5f - 0.5f * ((shown_y * shape.direction.x - shown_x * shape.direction.y) / shape.box.z);
        const F texels = width / (2.0f * radius[n]) * box, fall = 2.0f * width / metal::max(float(part) * texels, F(1.0f));
        const ComaRead from = table.square(part, texels);
        Weights<C> w;
        for (int c = 0; c < C; c++) w.c[c] = 0.0f;
        const auto add = [&](F x, F y, float share) {
          const auto over = [&](F at) { return metal::clamp(1.0f - metal::max(metal::abs(at - 0.5f) - 0.5f, F(0.0f)) * fall, 0.0f, 1.0f); };
          const F inside = over(x) * over(y); const I hit = wanted & (inside > 0.0f);
          if (!some(hit)) return;
          const Weights<C> own = table.read<C>(shape, from, hit, x, y);
          for (int c = 0; c < C; c++) w.c[c] += own.c[c] * light * (inside * share);
        };
        if (!across) add(u, v, 1.0f);
        else {
          const F quarter = 0.125f * side / radius[n];
          const F along_x = quarter * shape.direction.x / shape.box.y, along_y = -quarter * shape.direction.y / shape.box.z, across_x = quarter * shape.direction.y / shape.box.y, across_y = quarter * shape.direction.x / shape.box.z;
          add(u + (along_x + across_x), v + (along_y + across_y), 0.25f); add(u + (along_x - across_x), v + (along_y - across_y), 0.25f);
          add(u - (along_x - across_x), v - (along_y - across_y), 0.25f); add(u - (along_x + across_x), v - (along_y + across_y), 0.25f);
        }
        for (int c = 0; c < C; c++) {
          const F weight = keep(w.c[c] >= COMA_LEAST_WEIGHT, w.c[c]) * inverse[n];
          premul[c][n] += node.occupied_area * weight; valid[c][n] += area * weight;
        }
      }
    }
    if (any_parts) for (uint child = 0; child < 4u; child++) {
      if (!has_leaf(node, child)) continue;
      // `potential_leaf`.
      const metal::uint2 at = leaf_position(node, child);
      const float2 place = metal::cv<float2>(at); const ComaShape own_shape = coma_shape_at(place, float2(0.0f), true, lens);
      bool made = false; float occupancy = 0.0f;
      for (int n = 0; n < vectors; n++) {
        const I wanted = (kind[n] & 4) != 0;
        if (!some(wanted)) continue;
        const ComaBoxes box(own_shape, size[n]);
        const F shown_x = (place.x - px[n]) * aspect.x / size[n], shown_y = (place.y - py[n]) * aspect.y / size[n];
        const F x = (shown_x * own_shape.direction.x + shown_y * own_shape.direction.y + box.middle) / box.along, y = (shown_y * own_shape.direction.x - shown_x * own_shape.direction.y) / box.across;
        const F far = length(x, y), steep = length(x / (box.along * size[n]), y / (box.across * size[n]));
        const F cover = either(far > 0.0f, metal::clamp((1.0f - far) * far / metal::max(steep, F(1.0e-20f)) + 0.5f, 0.0f, 1.0f), F(1.0f));
        const I hit = wanted & (cover > 0.0f);
        if (!some(hit)) continue;
        if (!made) { made = true; occupancy = load_leaf_meta(at, true, near_metadata, far_metadata).valid; }
        const F texels = width / (2.0f * size[n]) / metal::min(box.along, box.across);
        F share = cover * leaf[n] / (box.along * box.across);
        if (at_lens.masked) share = share * at_lens.opacity(px[n], py[n], place.x - px[n], place.y - py[n], blur[n]);
        const Weights<C> w = table.read<C>(own_shape, table.shapes(metal::max(quick_log2(texels), F(0.0f)) + soft[n]), hit, 0.5f - 0.5f * x, 0.5f - 0.5f * y);
        for (int c = 0; c < C; c++) { const F weight = w.c[c] * share; premul[c][n] += weight * occupancy; valid[c][n] += weight; }
      }
    }
    reference++;
  }
}
} // namespace packets

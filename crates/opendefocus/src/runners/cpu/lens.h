// The effects of the lens for sixteen pixels at a time, for image_packets.h and lens_packets.h, which build.rs includes
// after it. Each function gives the same numbers as the one of adaptive_convolution.wgsl that it names.
namespace packets {
constexpr int ROWS = 8, LANES = 16, MOST = 64, VECTORS = MOST / LANES;
using F = metal::vec<float, LANES>;
using I = metal::vec<int, LANES>;
using U = metal::vec<uint, LANES>;
AI F keep(I mask, F value) { return metal::as<F>(mask & metal::as<I>(value)); }

constexpr float SLACK = 16.0f * 1.1920929e-7f;
AI bool some(I mask) { return __builtin_reduce_or(mask) != 0; }
AI F either(I mask, F yes, F no) { return metal::select(no, yes, mask); }
AI F length(F x, F y) { return metal::sqrt(x * x + y * y); }

// Intervals along both axes, one per lane, and the functions of the shader that keep them on the safe side.
struct Box { F x0, y0, x1, y1; };
AI Box widen(Box b) {
  const F x = metal::max(metal::max(metal::abs(b.x0), metal::abs(b.x1)), F(1.0f)) * SLACK, y = metal::max(metal::max(metal::abs(b.y0), metal::abs(b.y1)), F(1.0f)) * SLACK;
  return {b.x0 - x, b.y0 - y, b.x1 + x, b.y1 + y};
}
AI Box scaled(Box b, float x, float y) {
  return widen({metal::min(b.x0 * x, b.x1 * x), metal::min(b.y0 * y, b.y1 * y), metal::max(b.x0 * x, b.x1 * x), metal::max(b.y0 * y, b.y1 * y)});
}
// With factors of their own per lane.
AI Box scaled(Box b, F x, F y) {
  return widen({metal::min(b.x0 * x, b.x1 * x), metal::min(b.y0 * y, b.y1 * y), metal::max(b.x0 * x, b.x1 * x), metal::max(b.y0 * y, b.y1 * y)});
}
AI Box added(Box a, Box b) { return widen({a.x0 + b.x0, a.y0 + b.y0, a.x1 + b.x1, a.y1 + b.y1}); }
// `multiply_box` with a factor from `low` to `high` on both axes.
AI Box times(Box a, F low, F high) {
  const auto along = [&](F from, F to, F &least, F &most) {
    const F p00 = from * low, p01 = from * high, p10 = to * low, p11 = to * high;
    least = metal::min(metal::min(p00, p01), metal::min(p10, p11)); most = metal::max(metal::max(p00, p01), metal::max(p10, p11));
  };
  Box r; along(a.x0, a.x1, r.x0, r.x1); along(a.y0, a.y1, r.y0, r.y1);
  return widen(r);
}
// Lowest and highest product of two intervals.
AI void product(F a0, F a1, F b0, F b1, F &least, F &most) {
  const F p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
  least = metal::min(metal::min(p00, p01), metal::min(p10, p11)); most = metal::max(metal::max(p00, p01), metal::max(p10, p11));
}
// `squared_box_range`.
AI void squared(Box b, F &least, F &most) {
  const F near_x = metal::max(metal::max(b.x0, F(0.0f)), -b.x1), near_y = metal::max(metal::max(b.y0, F(0.0f)), -b.y1);
  const F far_x = metal::max(metal::abs(b.x0), metal::abs(b.x1)), far_y = metal::max(metal::abs(b.y0), metal::abs(b.y1));
  least = near_x * near_x + near_y * near_y; most = far_x * far_x + far_y * far_y;
}
AI F signed_power(F value, float exponent) { return exponent == 1.0f ? value : metal::sign(value) * metal::pow(metal::abs(value), F(exponent)); }

// The lens of a frame on one side of the focus, with everything that the pixels share.
struct Lens {
  // `masked` is a lens with `catseye`, `doors` or both, which cover a part of the disc.
  bool spherical, uniform, catseye, doors, masked, bounded, warped, turned, screened;
  float warp, warp_exponent;
  float sign, sx, sy, back_x, back_y, inverse, amount, softness, exponent_x, exponent_y, inverse_y, strength, size_scale;
  // The barn doors: how far each one reaches at the edge of the frame, and the side of the disc that they close.
  float door_left, door_right, door_top, door_bottom, door_exponent, door_side;
  metal::float2 class_shift, phase, sample_phase, inverse_phase, normalizer, center, region;
  // `aperture_squeeze`.
  metal::float2 circle;
  bool lens_disk, inverse_front;

  Lens(float sign_value, constant AdaptiveGatherSettings &settings, constant ConvolveSettings &lens) : sign(sign_value) {
    const uint flags = non_uniform_flags(lens), kind = lens_flags(lens);
    uniform = (kind & GLOBAL_USE_NON_UNIFORM) == 0u; lens_disk = !uniform; spherical = has_spherical(lens); catseye = !uniform && (flags & 0x01u) != 0u;
    doors = !uniform && (flags & NON_UNIFORM_BARNDOORS) != 0u; masked = catseye || doors; door_side = doors ? barndoor_side(sign_value, lens) : 1.0f;
    const float door = lens.barndoors_amount * 0.01f; door_left = door * lens.barndoors_left; door_right = door * lens.barndoors_right; door_top = door * lens.barndoors_top; door_bottom = door * lens.barndoors_bottom;
    door_exponent = doors && lens.barndoors_gamma != 1.0f ? 1.0f / lens.barndoors_gamma : 1.0f;
    const metal::float2 aspect = pixel_aspect_scale(lens); sx = aspect.x; sy = aspect.y; back_x = 1.0f / sx; back_y = 1.0f / sy; circle = aperture_squeeze(lens);
    const bool front = sign_value > 0.0f, inverted = (kind & GLOBAL_INVERSE_FOREGROUND) != 0u && lens.filter_resolution.x > 0u && lens.filter_resolution.y > 0u;
    const metal::float2 step = 2.0f / metal::cv<metal::float2>(metal::uint2(lens.filter_resolution)), own = metal::float2{settings.radius.z, settings.radius.w};
    inverse_front = front && inverted;
    class_shift = front ? (inverted ? step : own) : metal::float2(0.0f);
    inverse_phase = inverted ? step : metal::float2(0.0f);
    phase = disc_phase(sign_value, settings, lens);
    warped = !uniform && (flags & 0x10u) != 0u; turned = astigmatism_turned(lens); warp = ASTIGMATIC_WARP * metal::abs(lens.astigmatism_amount); warp_exponent = 1.0f / lens.astigmatism_gamma;
    normalizer = screen_normalizer(lens); screened = !(normalizer.x == 0.0f || normalizer.y == 0.0f); center = lens.center; region = metal::cv<metal::float2>(metal::int2{lens.full_region.x, lens.full_region.y});
    inverse_y = screen_inverse_y(lens);
    amount = lens.catseye_amount; softness = lens.catseye_softness;
    bounded = !(normalizer.x == 0.0f || normalizer.y == 0.0f) && !(catseye && (lens.catseye_gamma <= 0.0f || softness < 0.0f)) && !(doors && lens.barndoors_gamma <= 0.0f);
    inverse = (front && (flags & 0x02u) != 0u ? -1.0f : 1.0f) * (front && (flags & 0x04u) != 0u ? -1.0f : 1.0f);
    const float wide = float(lens.resolution.x), high = float(lens.resolution.y) * lens.pixel_aspect_normalizer; const bool relative = (flags & 0x08u) != 0u;
    exponent_x = (relative && wide > high ? high / wide : 1.0f) / lens.catseye_gamma; exponent_y = (relative && wide < high ? wide / high : 1.0f) / lens.catseye_gamma;
    strength = SPHERICAL_K_MAX * lens.spherical_amount; size_scale = lens.full_size_scale;
  }

  // `spherical_k` for discs of `radius` on the side `side`.
  AI F k(F radius, float side) const {
    return strength * (side > 0.0f ? 1.0f : -1.0f) * metal::smoothstep(F(SPHERICAL_FADE_FROM), F(SPHERICAL_FADE_TO), metal::abs(radius) * size_scale);
  }
  // `spherical_pupil`.
  static AI F solve(F t, F k, F c) {
    const F guess = 2.0f + t + 2.5f * k * t * (1.0f - t * t), rim = 1.0f + 6.0f * k, rest = c * (1.0f - t);
    const F rho = 1.0f - 2.0f * rest / (rim + metal::sqrt(rim * rim - 8.0f * k * guess * rest)), rho2 = rho * rho;
    return rho - (rho * (1.0f + 2.0f * k * rho2) - t * c) / (1.0f + 6.0f * k * rho2);
  }
  // `spherical_derivatives`.
  static AI void derivatives(F u, F k, F &value, F &slope, F &third) {
    const F t = metal::min(metal::max(u, F(0.0f)), F(1.0f)), c = 1.0f + 2.0f * k, rho = solve(t, k, c), rho2 = rho * rho;
    const F a = 1.0f + 2.0f * k * rho2, b = 1.0f + 6.0f * k * rho2, product = a * b;
    const F product_slope = 4.0f * k * rho * (b + 3.0f * a), product_curve = 4.0f * k * (b + 3.0f * a) + 96.0f * k * k * rho2;
    value = c * c / product;
    const F slope_rho = -c * c * product_slope / (product * product);
    const F curve_rho = c * c * (2.0f * product_slope * product_slope / (product * product * product) - product_curve / (product * product));
    const F du = b / c, ddu = 12.0f * k * rho / c;
    slope = slope_rho / du;
    const F curve = (curve_rho - slope * ddu) / (du * du);
    third = curve + slope / metal::max(t, F(1.0e-3f));
  }
  // `spherical_weight` at `reach` pixels from the middle of discs of `radius`.
  AI F profile(F reach, F radius) const { return profile(reach, radius, sign); }
  AI F profile(F reach, F radius, float side) const {
    if (!spherical) return 1.0f;
    const F support = metal::max(metal::abs(radius), F(0.5f)), half = 0.5f / support, u = reach / support, kk = k(radius, side);
    return either((kk == 0.0f) | (reach >= support + 0.5f), F(1.0f), shape(u, half, kk));
  }
  // `spherical_profile` of `spherical_pixel_share`, where `kk` isn't zero.
  static AI F shape(F u, F half, F kk) {
    const F share = either(u > 1.0f - half, 0.5f * (u + 1.0f - half), u), t = metal::min(metal::max(share, F(0.0f)), F(1.0f));
    const F rho = solve(t, kk, 1.0f + 2.0f * kk), rho2 = rho * rho;
    return (1.0f + 2.0f * kk) * (1.0f + 2.0f * kk) / ((1.0f + 2.0f * kk * rho2) * (1.0f + 6.0f * kk * rho2));
  }
  // `spherical_mean`.
  static AI F mean(F reach, F half_diagonal, F radius, F kk) {
    F value, slope, third; derivatives(reach / radius, kk, value, slope, third);
    const F share = half_diagonal / radius;
    return either(kk == 0.0f, F(1.0f), value + share * share * third / 12.0f);
  }
  // `is_spherical_smooth`.
  static AI I even(F reach, F half_diagonal, F radius, F kk, F spread) {
    F value, slope, third; derivatives(reach / radius, kk, value, slope, third);
    const F share = half_diagonal / radius, second = share * share * third / 12.0f, whole = value + second;
    const F limit = either(spread == 0.0f, F(SPHERICAL_EVEN_CURVATURE_LIMIT), F(SPHERICAL_CURVATURE_LIMIT));
    return (kk == 0.0f) | ((spread * share * metal::abs(slope) <= SPHERICAL_NODE_TOLERANCE * whole) & (metal::abs(second) <= limit * whole));
  }
  // `astigmatic_offset` of the points at `dx`, `dy` from the pixels.
  AI void offset(F px, F py, F dx, F dy, F &ox, F &oy) const {
    const F real_x = region.x + px, real_y = region.y + py;
    const F from_x = real_x + dx - center.x, from_y = real_y + dy - center.y;
    const F screen_x = from_x / normalizer.x * inverse_y, screen_y = from_y / normalizer.y * inverse_y;
    move(from_x, from_y, screen_x, screen_y, dx, dy, ox, oy);
    const I still = (real_x - screen_x == 0.0f) & (real_y - screen_y == 0.0f);
    ox = either(still, F(0.0f), ox); oy = either(still, F(0.0f), oy);
  }
  // `astigmatic_move` seen from the places `px`, `py`.
  AI void shifted(F px, F py, F dx, F dy, F &ox, F &oy) const {
    const F from_x = region.x + px + dx - center.x, from_y = region.y + py + dy - center.y;
    move(from_x, from_y, from_x / normalizer.x, from_y / normalizer.y, dx, dy, ox, oy);
  }
  // The offset of points at `x`, `y` from the pixels that lie at `from_x`, `from_y` from the middle of the lens.
  AI void move(F from_x, F from_y, F screen_x, F screen_y, F x, F y, F &ox, F &oy) const {
    F powered_x = from_x / normalizer.x, powered_y = from_y / normalizer.y;
    if (warp_exponent != 1.0f) {
      powered_x = metal::sign(from_x) * metal::pow(metal::abs(screen_x), F(warp_exponent)); powered_y = metal::sign(from_y) * metal::pow(metal::abs(screen_y), F(warp_exponent));
    }
    const F shown_x = from_x * sx, shown_y = from_y * sy;
    const F inverse_length = either((shown_x == 0.0f) & (shown_y == 0.0f), F(0.0f), 1.0f / metal::sqrt(shown_x * shown_x + shown_y * shown_y));
    const F way_x = shown_x * inverse_length, way_y = shown_y * inverse_length, warp_x = x * sx * warp, warp_y = y * sy * warp;
    if (turned) { const F along = way_x * warp_x + way_y * warp_y; ox = along * powered_x; oy = along * powered_y; }
    else { const F across = way_x * -warp_y + way_y * warp_x; ox = across * powered_y; oy = across * -powered_x; }
    ox = ox * back_x; oy = oy * back_y;
  }
  // `astigmatic_box` for the distances `corrected`, with the pixels at `cx`, `cy` from the middle of the lens, both
  // aspect-corrected as the result.
  AI Box moves(Box corrected, F cx, F cy) const {
    const Box from = added(corrected, {cx, cy, cx, cy});
    F least, most, nearest, furthest; squared(corrected, least, most); squared(from, nearest, furthest);
    const F limit = warp * metal::sqrt(most), near_length = metal::sqrt(nearest), far_length = metal::sqrt(furthest);
    const Box plain = scaled(from, 1.0f / (normalizer.x * sx), 1.0f / (normalizer.y * sy));
    const Box p = widen({signed_power(plain.x0, warp_exponent), signed_power(plain.y0, warp_exponent), signed_power(plain.x1, warp_exponent), signed_power(plain.y1, warp_exponent)});
    F low, high;
    if (turned) { const Box linear = scaled(corrected, cx, cy); low = linear.x0 + linear.y0 + least; high = linear.x1 + linear.y1 + most; }
    else { const Box linear = scaled(corrected, cy, -cx); low = linear.x0 + linear.y0; high = linear.x1 + linear.y1; }
    low = low * warp; high = high * warp;
    const auto held = [&](F value) { return metal::min(metal::max(value, -limit), limit); };
    const F a0 = held(either(low >= 0.0f, low / far_length, low / near_length)), a1 = held(either(high >= 0.0f, high / near_length, high / far_length));
    Box r;
    if (turned) { product(a0, a1, p.x0, p.x1, r.x0, r.x1); product(a0, a1, p.y0, p.y1, r.y0, r.y1); }
    else { product(a0, a1, p.y0, p.y1, r.x0, r.x1); product(a0, a1, -p.x1, -p.x0, r.y0, r.y1); }
    return widen(r);
  }
  // `lens_bounds`: the distances `raw` of a node as the astigmatism moves them, for discs from `smallest`.
  AI Box distances(Box raw, F px, F py, F smallest) const {
    const F none = -3.402823e38f, all = 3.402823e38f;
    if (!screened || (warped && !(warp_exponent > 0.0f))) return {none, none, all, all};
    raw = widen(raw);
    const I unknown = smallest <= 0.0f;
    if (!warped) return {either(unknown, none, raw.x0), either(unknown, none, raw.y0), either(unknown, all, raw.x1), either(unknown, all, raw.y1)};
    const Box corrected = scaled(raw, sx, sy);
    const F real_x = region.x + px, real_y = region.y + py, cx = real_x - center.x, cy = real_y - center.y;
    const Box screen = scaled(added(raw, {cx, cy, cx, cy}), inverse_y / normalizer.x, inverse_y / normalizer.y), shown = moves(corrected, cx * sx, cy * sy);
    const Box by = {shown.x0 * back_x, shown.y0 * back_y, shown.x1 * back_x, shown.y1 * back_y};
    const I still = (real_x >= screen.x0) & (real_y >= screen.y0) & (real_x <= screen.x1) & (real_y <= screen.y1);
    const F zero = 0.0f;
    const Box moved = added(raw, {either(still, metal::min(by.x0, zero), by.x0), either(still, metal::min(by.y0, zero), by.y0), either(still, metal::max(by.x1, zero), by.x1), either(still, metal::max(by.y1, zero), by.y1)});
    return {either(unknown, none, moved.x0), either(unknown, none, moved.y0), either(unknown, all, moved.x1), either(unknown, all, moved.y1)};
  }
  // `catseye_reach`.
  AI static F reach(F radius) { return radius + metal::max(1.0f - 0.25f * radius, F(0.0f)); }
  // `barndoor_share` along one axis, whose doors reach `before` and `after` the middle of the lens.
  AI F door_share(F screen, F size_factor, float before, float after) const {
    F powered = metal::abs(screen);
    if (door_exponent != 1.0f) powered = metal::pow(powered, F(door_exponent));
    return size_factor * metal::min(either(screen < 0.0f, F(before), F(after)) * powered, F(BARNDOOR_MAX_CUT));
  }
  // `barndoor_cut` along one axis: `edge` for points at `distance` from the pixels, and the way `toward` the closed side.
  AI F door_edge(F screen, F distance, F radius, F size_factor, float before, float after, F &toward) const {
    const F share = door_share(screen, size_factor, before, after), depth = radius * share;
    toward = door_side * either(screen >= 0.0f, F(1.0f), F(-1.0f));
    const F edge = ((radius - depth) + metal::max(1.0f - depth, F(0.0f))) - toward * distance;
    return either(share <= 0.0f, F(1.0e6f), edge);
  }
  AI F door_edge_x(F px, F dx, F coc, F &toward) const {
    const F factor = metal::min(metal::max(coc * 0.2f, F(0.0f)), F(1.0f));
    return door_edge((region.x + px + dx - center.x) / normalizer.x * inverse_y, dx, coc / sx, factor, door_left, door_right, toward);
  }
  AI F door_edge_y(F py, F dy, F coc, F &toward) const {
    const F factor = metal::min(metal::max(coc * 0.2f, F(0.0f)), F(1.0f));
    return door_edge((region.y + py + dy - center.y) / normalizer.y * inverse_y, dy, coc / sy, factor, door_top, door_bottom, toward);
  }
  // `barndoor_opacity` of the points at `dx`, `dy` from the pixels.
  AI F door_opacity(F px, F py, F dx, F dy, F coc) const {
    F toward;
    const F x = metal::min(metal::max(door_edge_x(px, dx, coc, toward) + BARNDOOR_OPEN, F(0.0f)), F(1.0f));
    const F y = metal::min(metal::max(door_edge_y(py, dy, coc, toward) + BARNDOOR_OPEN, F(0.0f)), F(1.0f));
    return x * y;
  }
  // `barndoor_class` along one axis, for the distances from `low` to `high` and the places from `first` to `last`.
  AI void door_bounds(F low, F high, F first, F last, F least_radius, F most_radius, F least_factor, F most_factor, float before, float after, float stretch, I &shut, I &clear) const {
    const F zero = 0.0f, tiny = -1.0e-30f;
    const I across = (first < 0.0f) & (last >= 0.0f);
    const F most = metal::max(either(first < 0.0f, door_share(metal::min(metal::min(first, zero), tiny), most_factor, before, after), zero),
                              either(last >= 0.0f, door_share(metal::max(last, zero), most_factor, before, after), zero));
    const F nearest = either(last < 0.0f, metal::min(last, tiny), metal::max(first, zero));
    const F least = either(across, zero, door_share(nearest, least_factor, before, after));
    const F small = least_radius / stretch, large = most_radius / stretch;
    const F lower = metal::min(small * (1.0f - most), large * (1.0f - most)) + metal::max(1.0f - large * most, zero);
    const F upper = metal::max(small * (1.0f - least), large * (1.0f - least)) + metal::max(1.0f - small * least, zero);
    const F furthest = metal::max(metal::abs(low), metal::abs(high));
    const I towards = door_side > 0.0f ? first >= 0.0f : ~(first >= 0.0f);
    const F from = either(across, -furthest, either(towards, low, -high)), to = either(across, furthest, either(towards, high, -low));
    const F margin = metal::max(metal::max(metal::abs(lower), metal::abs(upper)), metal::max(furthest, F(1.0f))) * (32.0f * 1.1920929e-7f);
    shut |= (least > 0.0f) & (from >= upper + BARNDOOR_OPEN + margin);
    clear &= (most <= 0.0f) | (to <= lower - BARNDOOR_OPEN - margin);
  }
  // `barndoor_node`: lanes whose barn doors shut out a node of discs of `coc` completely, and those where they leave it open.
  AI void door_node(Box raw, F px, F py, F coc, I &shut, I &clear) const {
    const F cx = region.x + px - center.x, cy = region.y + py - center.y, part = metal::min(metal::max(coc * 0.2f, F(0.0f)), F(1.0f));
    const Box wide = widen(raw), screen = scaled(added(wide, {cx, cy, cx, cy}), inverse_y / normalizer.x, inverse_y / normalizer.y);
    shut = 0; clear = bounded ? -1 : 0;
    if (!bounded) return;
    door_bounds(wide.x0, wide.x1, screen.x0, screen.x1, coc, coc, part, part, door_left, door_right, sx, shut, clear);
    door_bounds(wide.y0, wide.y1, screen.y0, screen.y1, coc, coc, part, part, door_top, door_bottom, sy, shut, clear);
  }
  // `non_uniform_parts`: how much the cat's eye and the barn doors leave open of the points at `dx`, `dy` from the pixels.
  AI F opacity(F px, F py, F dx, F dy, F coc) const {
    if (!doors) return eye_opacity(px, py, dx, dy, coc);
    const F open = door_opacity(px, py, dx, dy, coc);
    return catseye ? open * eye_opacity(px, py, dx, dy, coc) : open;
  }
  AI F eye_opacity(F px, F py, F dx, F dy, F coc) const {
    if (!catseye) return 1.0f;
    const F x = dx * sx, y = dy * sy, signed_coc = sign * coc, share = metal::min(metal::max(metal::abs(signed_coc * 0.2f), F(0.0f)), F(1.0f));
    const F screen_x = signed_power((region.x + px + dx - center.x) / normalizer.x * inverse_y * share, exponent_x);
    const F screen_y = signed_power((region.y + py + dy - center.y) / normalizer.y * inverse_y * share, exponent_y);
    const F cut = sign * reach(coc), ax = x / cut * 2.0f + inverse * screen_x * amount, ay = y / cut * 2.0f + inverse * screen_y * amount;
    const F mask = -((ax * ax + ay * ay) * 0.25f - 1.0f);
    if (softness == 0.0f) return either(mask > 0.0f, F(1.0f), F(0.0f));
    return metal::min(metal::max(mask / (softness * 0.5f), F(0.0f)), F(1.0f));
  }
  // `lens_bounds`: lanes whose cat's eye or barn doors shut out a node completely, and those where they leave it open.
  AI void bounds(Box raw, F px, F py, F smallest, F largest, I &shut, I &clear) const {
    const F cx = region.x + px - center.x, cy = region.y + py - center.y;
    bounds(raw, {cx, cy, cx, cy}, smallest, largest, shut, clear);
  }
  // The same for all pixels between `low` and `high`: `catseye_tile_class`.
  AI void tile_bounds(Box raw, metal::float2 low, metal::float2 high, F smallest, F largest, I &shut, I &clear) const {
    const metal::float2 origin = region - center, from = origin + low, to = origin + high;
    bounds(raw, {F(from.x), F(from.y), F(to.x), F(to.y)}, smallest, largest, shut, clear);
  }
  // Both with the pixels at `from` from the middle of the lens.
  AI void bounds(Box raw, Box from, F smallest, F largest, I &shut, I &clear) const {
    shut = 0; clear = 0;
    if (!bounded) return;
    const I known = ~(smallest <= 0.0f);
    if (!masked) { clear = known; return; }
    const Box wide = widen(raw), corrected = scaled(wide, sx, sy);
    const Box screen = scaled(added(wide, from), inverse_y / normalizer.x, inverse_y / normalizer.y);
    if (doors) {
      const auto part = [](F radius) { return metal::min(metal::max(radius * 0.2f, F(0.0f)), F(1.0f)); };
      I closed = 0, open = -1;
      door_bounds(wide.x0, wide.x1, screen.x0, screen.x1, smallest, largest, part(smallest), part(largest), door_left, door_right, sx, closed, open);
      door_bounds(wide.y0, wide.y1, screen.y0, screen.y1, smallest, largest, part(smallest), part(largest), door_top, door_bottom, sy, closed, open);
      I eye_shut = 0, eye_clear = known;
      if (catseye) eye_bounds(corrected, screen, smallest, largest, known, eye_shut, eye_clear);
      shut = known & (closed | eye_shut); clear = known & open & eye_clear & ~shut;
      return;
    }
    eye_bounds(corrected, screen, smallest, largest, known, shut, clear);
  }
  AI void eye_bounds(Box corrected, Box screen, F smallest, F largest, I known, I &shut, I &clear) const {
    const Box aimed = scaled(times(corrected, 1.0f / reach(largest), 1.0f / reach(smallest)), 2.0f * sign, 2.0f * sign);
    const auto share = [](F radius) { return metal::min(metal::max(radius * 0.2f, F(0.0f)), F(1.0f)); };
    const Box sized = times(screen, share(smallest), share(largest));
    const Box powered = widen({signed_power(sized.x0, exponent_x), signed_power(sized.y0, exponent_y), signed_power(sized.x1, exponent_x), signed_power(sized.y1, exponent_y)});
    const Box middle = added(aimed, scaled(powered, inverse * amount, inverse * amount));
    const F near_x = metal::max(metal::max(middle.x0, F(0.0f)), -middle.x1), near_y = metal::max(metal::max(middle.y0, F(0.0f)), -middle.y1);
    const F far_x = metal::max(metal::abs(middle.x0), metal::abs(middle.x1)), far_y = metal::max(metal::abs(middle.y0), metal::abs(middle.y1));
    const F nearest = near_x * near_x + near_y * near_y, furthest = far_x * far_x + far_y * far_y;
    const F margin = metal::max(metal::max(nearest, furthest), F(1.0f)) * SLACK;
    shut = known & (nearest >= 4.0f + margin);
    clear = known & ~shut & (furthest < 4.0f - 2.0f * softness - margin);
  }
};

// What the powers of astigmatism and cat's eye make of the places of a frame. A power depends on the column or on the row
// alone, so each has one short list, with two entries a pixel: the blocks of a node have their middle between pixels.
struct FramePlaces {
  // What the lists were made for.
  bool warped = false, catseye = false;
  float values[13] = {}; int wide = 0, high = 0;
  // `powered` of `Lens::move`, and the middle of the second circle of the cat's eye of a wide disc, but for
  // `Lens::inverse`, which the two sides of the focus can have different.
  std::vector<float> warp_x, warp_y, eye_x, eye_y;
};
static thread_local FramePlaces frame_places;

// The size of a disc as the cat's eye sees it, `T` a number or one for each pixel: how far a source at the distance 1 lies
// in it, and the part of the shift of its second circle that small discs have, with the sign of `Lens::inverse`.
template <class T> struct EyeSize { T turn, part_x, part_y; };

// `Lens::distances`, corrected for the aspect.
[[gnu::noinline]] static void shader_box(const Lens &at, const Box &raw, const F &px, const F &py, Box &box) { box = scaled(at.distances(raw, px, py, F(1.0f)), at.sx, at.sy); }
// How far over its limits the spherical curve may be in the box of `Lists::core` before a node is out of the question.
constexpr float CURVE_ROOM = 1.5f;

// The lists of a frame for one side of the focus.
struct Lists {
  const Lens &at;
  // Whether the lists hold for the pixels of a walk. If not, the functions of `Lens` do.
  bool ready = false;
  const float *warp_x, *warp_y, *eye_x, *eye_y;

  Lists(const Lens &at) : at(at) {}
  [[gnu::noinline]] void prepare(const F &px, const F &py, int wide, int high) {
    if (at.uniform || !at.screened || !(at.warped || at.catseye) || (at.warped && !(at.warp_exponent > 0.0f)) || (at.catseye && !at.bounded)) return;
    FramePlaces &p = frame_places;
    const float values[13] = {at.region.x, at.region.y, at.center.x, at.center.y, at.normalizer.x, at.normalizer.y, at.inverse_y, at.warp_exponent, at.exponent_x, at.exponent_y, at.amount, at.sx, at.sy};
    if (p.wide != wide || p.high != high || p.warped != at.warped || p.catseye != at.catseye || memcmp(values, p.values, sizeof values) != 0) {
      p.wide = wide; p.high = high; p.warped = at.warped; p.catseye = at.catseye; memcpy(p.values, values, sizeof values);
      const auto fill = [&](std::vector<float> &warp, std::vector<float> &eye, int size, float region, float center, float normalizer, float exponent) {
        warp.assign(at.warped ? 2 * size : 0, 0.0f); eye.assign(at.catseye ? 2 * size : 0, 0.0f);
        for (int k = 0; k < 2 * size; k++) {
          const float screen = (region + 0.5f * float(k) - center) / normalizer;
          if (at.warped) warp[k] = power(screen, at.warp_exponent);
          if (at.catseye) eye[k] = power(screen * at.inverse_y, exponent) * at.amount;
        }
      };
      fill(p.warp_x, p.eye_x, wide, at.region.x, at.center.x, at.normalizer.x, at.exponent_x);
      fill(p.warp_y, p.eye_y, high, at.region.y, at.center.y, at.normalizer.y, at.exponent_y);
    }
    warp_x = p.warp_x.data(); warp_y = p.warp_y.data(); eye_x = p.eye_x.data(); eye_y = p.eye_y.data();
    // `astigmatic_offset` drops the offset where a pixel has the number of a place on the screen, close to the first pixel.
    const auto most = [](float region, float center, float normalizer, int size) { return metal::max(metal::abs((region - center) / normalizer), metal::abs((region + float(size) - center) / normalizer)) + 1.0f; };
    const float most_x = most(at.region.x, at.center.x, at.normalizer.x, wide), most_y = most(at.region.y, at.center.y, at.normalizer.y, high);
    ready = !at.warped || !some((metal::abs(at.region.x + px) <= most_x) & (metal::abs(at.region.y + py) <= most_y));
  }
  static AI float power(float value, float exponent) { return exponent == 1.0f ? value : metal::sign(value) * metal::pow(metal::abs(value), exponent); }
  static AI float size(float x, float y) { return metal::sqrt(x * x + y * y); }

  // Where the astigmatism shows a source at the distance `dx`, `dy` from a pixel, corrected for the aspect.
  struct Shift {
    float xx, xy, yx, yy;
    AI F x(F dx, F dy) const { return xx * dx + xy * dy; }
    AI F y(F dx, F dy) const { return yx * dx + yy * dy; }
  };
  // `Lens::offset` of the source at `x`, `y`, whole pixels or the middle between two.
  AI Shift shift(float x, float y) const {
    if (!at.warped) return {at.sx, 0.0f, 0.0f, at.sy};
    const float shown_x = (at.region.x + x - at.center.x) * at.sx, shown_y = (at.region.y + y - at.center.y) * at.sy, square = shown_x * shown_x + shown_y * shown_y;
    const float share = square == 0.0f ? 0.0f : at.warp / metal::sqrt(square), powered_x = warp_x[int(2.0f * x)], powered_y = warp_y[int(2.0f * y)];
    const float way_x = (at.turned ? shown_x : shown_y) * share, way_y = (at.turned ? shown_y : -shown_x) * share;
    const float to_x = at.turned ? powered_x : powered_y, to_y = at.turned ? powered_y : -powered_x;
    return {at.sx * (1.0f + to_x * way_x), at.sy * (to_x * way_y), at.sx * (to_y * way_x), at.sy * (1.0f + to_y * way_y)};
  }
  // The sources from `left`, `top` to `right`, `bottom`. All move as the one in their middle does, but for the part `off` of
  // their distance at most.
  struct Group { Shift shift; float x, y, half_x, half_y, reach_x, reach_y, radius, off; };
  AI Group group(float left, float top, float right, float bottom) const {
    Group g;
    g.x = 0.5f * (left + right); g.y = 0.5f * (top + bottom); g.half_x = 0.5f * (right - left); g.half_y = 0.5f * (bottom - top);
    g.shift = shift(g.x, g.y); g.off = g.radius = 0.0f;
    if (at.warped) {
      const int a = int(2.0f * left), b = int(2.0f * g.x), c = int(2.0f * right), d = int(2.0f * top), e = int(2.0f * g.y), f = int(2.0f * bottom);
      const float high = size(metal::max(metal::abs(warp_x[a]), metal::abs(warp_x[c])), metal::max(metal::abs(warp_y[d]), metal::abs(warp_y[f])));
      const float other = size(metal::max(metal::abs(warp_x[a] - warp_x[b]), metal::abs(warp_x[c] - warp_x[b])), metal::max(metal::abs(warp_y[d] - warp_y[e]), metal::abs(warp_y[f] - warp_y[e])));
      const float distance = size((at.region.x + g.x - at.center.x) * at.sx, (at.region.y + g.y - at.center.y) * at.sy);
      g.radius = size(g.half_x * at.sx, g.half_y * at.sy);
      // The way to the middle of the lens turns by at most the angle that the node takes up from there.
      g.off = at.warp * (other + high * (g.radius < 0.5f * distance ? 1.2f * g.radius / distance : 2.0f)) * 1.0001f;
    }
    g.reach_x = metal::abs(g.shift.xx) * g.half_x + metal::abs(g.shift.xy) * g.half_y; g.reach_y = metal::abs(g.shift.yx) * g.half_x + metal::abs(g.shift.yy) * g.half_y;
    return g;
  }
  // `Lens::distances`, corrected for the aspect.
  AI Box box(const Group &g, const F &px, const F &py) const {
    const F dx = g.x - px, dy = g.y - py, x = g.shift.x(dx, dy), y = g.shift.y(dx, dy);
    F reach_x = g.reach_x, reach_y = g.reach_y;
    if (at.warped) { const F rest = g.off * (length(dx * at.sx, dy * at.sy) + g.radius); reach_x += rest; reach_y += rest; }
    return {x - reach_x, y - reach_y, x + reach_x, y + reach_y};
  }

  // The same without the room for sources that move otherwise than the middle does: no box of the group is smaller.
  AI Box core(const Group &g, const F &px, const F &py) const {
    const F dx = g.x - px, dy = g.y - py, x = g.shift.x(dx, dy), y = g.shift.y(dx, dy);
    return {x - g.reach_x, y - g.reach_y, x + g.reach_x, y + g.reach_y};
  }

  template <class T> AI EyeSize<T> eye_size(T coc) const {
    const T share = metal::min(coc * 0.2f, T(1.0f));
    EyeSize<T> r{2.0f * at.sign / (coc + metal::max(1.0f - 0.25f * coc, T(0.0f))), at.inverse, at.inverse};
    bool small; if constexpr (std::is_same_v<T, float>) small = share < 1.0f; else small = some(share < 1.0f);
    if (small) { r.part_x *= at.exponent_x == 1.0f ? share : metal::pow(share, T(at.exponent_x)); r.part_y *= at.exponent_y == 1.0f ? share : metal::pow(share, T(at.exponent_y)); }
    return r;
  }
  // `Lens::eye_opacity` of the source at `x`, `y`.
  template <class T> AI F eye(float x, float y, F dx, F dy, const EyeSize<T> &s) const {
    const F ax = dx * at.sx * s.turn + eye_x[int(2.0f * x)] * s.part_x, ay = dy * at.sy * s.turn + eye_y[int(2.0f * y)] * s.part_y, mask = 1.0f - (ax * ax + ay * ay) * 0.25f;
    if (at.softness == 0.0f) return either(mask > 0.0f, F(1.0f), F(0.0f));
    return metal::min(metal::max(mask / (at.softness * 0.5f), F(0.0f)), F(1.0f));
  }
  // `Lens::eye_bounds` of the group `g` with discs from `small` to `large`.
  template <class T> AI void eye_bounds(const Group &g, const F &px, const F &py, const EyeSize<T> &small, const EyeSize<T> &large, I known, I &shut, I &clear) const {
    F nearest = 0.0f, furthest = 0.0f;
    const auto along = [&](F middle, float half, float stretch, float first, float last, T part_small, T part_large) {
      const F low = (middle - half) * stretch, high = (middle + half) * stretch;
      const F a = low * small.turn, b = low * large.turn, c = high * small.turn, d = high * large.turn;
      const T e = first * part_small, f = first * part_large, i = last * part_small, j = last * part_large;
      const F from = metal::min(metal::min(a, b), metal::min(c, d)) + metal::min(metal::min(e, f), metal::min(i, j)), to = metal::max(metal::max(a, b), metal::max(c, d)) + metal::max(metal::max(e, f), metal::max(i, j));
      const F close = metal::max(metal::max(from, -to), F(0.0f)), away = metal::max(-from, to);
      nearest += close * close; furthest += away * away;
    };
    along(g.x - px, g.half_x, at.sx, eye_x[int(2.0f * (g.x - g.half_x))], eye_x[int(2.0f * (g.x + g.half_x))], small.part_x, large.part_x);
    along(g.y - py, g.half_y, at.sy, eye_y[int(2.0f * (g.y - g.half_y))], eye_y[int(2.0f * (g.y + g.half_y))], small.part_y, large.part_y);
    const F margin = metal::max(furthest, F(1.0f)) * 1.0e-5f;
    shut = known & (nearest >= 4.0f + margin);
    clear = known & ~shut & (furthest < 4.0f - 2.0f * at.softness - margin);
  }
};
} // namespace packets

// Runs the node's own code with the highlights layer on a flat or a deep picture in memory, outside Nuke. Writes what it hands
// to the engine and what it draws. src/highlight_tests.rs compiles and calls it.
#include "stand_in.h"
#include "../cpp/node.cpp"

namespace {
constexpr int SIDE = 24;
// As `Setup` in src/highlight_tests.rs.
struct Setup {
  float boost, threshold;
  int32_t on, deep, uniform, has_alpha, asks_picture, asks_layer, output;
  float bloom, loses;
  int32_t comes_in;
  float field_curvature, barndoors, light_loss;
};
int32_t runs;
OpenBokehParams lens; // Of the picture.
float loses;
std::vector<float> handed;

// Red, green and blue, from dark to far over the threshold.
float light(int x, int y, int c) { return 0.15f * float((x * 3 + y * 5 + c * 2) % 17); }

struct Flat : Iop {
  void fetchPlane(ImagePlane &plane) override {
    plane.makeWritable();
    for (int y = plane.b.y(); y < plane.b.t(); ++y)
      for (int x = plane.b.x(); x < plane.b.r(); ++x)
        foreach (z, plane.c)
          plane.writableAt(x, y, plane.chanNo(z)) = z == Chan_Alpha      ? 0.5f
                                                    : z == Chan_Z        ? 9.0f
                                                    : z > Chan_DeepBack  ? -2.0f // A highlights layer from before the node.
                                                                         : light(x, y, z - Chan_Red);
  }
};
}

extern "C" {
bool openbokeh_gpu_name(char *, int32_t) { return false; }
float openbokeh_distance(float depth, int32_t) { return depth; }
int32_t openbokeh_padding(const OpenBokehParams *, char *, int32_t) { return 2; }
bool openbokeh_radii(const OpenBokehParams *, const float *, size_t, float *) { return true; }
bool openbokeh_filter_shape(const OpenBokehParams *, float *, int32_t) { return true; }
// Blurs nothing, and takes the part `loses` of its light from the second picture it gets, the layer. Keeps what it gets for the pixel in the middle: its light, distance, and what lies behind its front, for the
// picture and for the clear surfaces.
int32_t openbokeh_render_pictures(const OpenBokehParams *params, const OpenBokehPicture *pictures, int32_t count, int32_t channels,
                                  const int32_t *full, const int32_t *, const float *, int32_t, int32_t, int32_t,
                                  bool (*)(void *), void *, char *message, int32_t length) {
  if (++runs == 1)
    lens = *params;
  // The layer gets every setting of the picture but the alphas per colour and the old bloom and diffusion.
  lens.color_alphas = params->color_alphas;
  lens.bloom = params->bloom;
  lens.diffusion = params->diffusion;
  if (std::memcmp(&lens, params, sizeof lens) != 0) {
    std::snprintf(message, size_t(length), "The layer has another lens than the picture");
    return 2;
  }
  const int width = full[2] - full[0], height = full[3] - full[1];
  const size_t middle = size_t(height / 2) * width + width / 2;
  handed.push_back(params->bloom + params->diffusion);
  handed.push_back(float(count));
  for (int i = 0; i < 2; ++i) {
    std::vector<float> values(11, -1.0f);
    if (i < count) {
      const OpenBokehPicture &picture = pictures[i];
      std::copy_n(picture.image + middle * channels, channels, values.begin());
      values[4] = picture.depth[middle];
      const OpenBokehBehind *const behind = picture.behind;
      for (size_t k = 0; behind && k < behind->count; ++k)
        if (behind->pixel[k] == middle) {
          std::copy_n(behind->color + k * channels, channels, values.begin() + 5);
          values[9] = behind->depth[k];
          values[10] = behind->front_coverage[k];
        }
    }
    handed.insert(handed.end(), values.begin(), values.end());
  }
  if (runs == 2)
    for (size_t i = 0; i < size_t(width) * height * channels; ++i)
      pictures[0].image[i] *= 1.0f - loses;
  return 0;
}
}

int main() {
  Setup s;
  if (!read(&s, 1))
    return 1;
  Node host;
  openBokeh node(&host);
  Flat flat;
  DeepOp deep;
  const Box whole(0, 0, SIDE, SIDE);
  std::vector<uint64_t> start{0};
  std::vector<float> samples;
  if (s.deep) {
    // Something half open in front of the focus, clear glass behind it, and a wall.
    const float layers[][2] = {{0.5f, 2.0f}, {0.2f, 8.0f}, {1.0f, 40.0f}};
    for (int y = SIDE - 1; y >= 0; --y)
      for (int x = 0; x < SIDE; ++x) {
        for (int i = 0; i < 3; ++i) {
          for (int c = 0; c < 3; ++c)
            samples.push_back(light(x + i, y, c) * layers[i][0]);
          samples.insert(samples.end(), {layers[i][0], layers[i][1], layers[i][1]});
        }
        start.push_back(samples.size() / 6);
      }
    g_data = samples.data();
    g_start = start.data();
    g_w = g_h = SIDE;
    deep.i.b = whole;
    deep.i.c = Mask_RGBA;
    deep.i.c += Mask_Deep;
    node.in[DEEP] = &deep;
  } else {
    flat.info_.b = whole;
    flat.info_.c = Mask_RGBA;
    flat.info_.c += Mask_Z;
    if (!s.has_alpha)
      flat.info_.c -= ChannelSet(Chan_Alpha);
    node.in[IMAGE] = &flat;
  }
  node.info_ = flat.info_;
  static_cast<Box &>(node.info_.f) = whole;
  node._mode = s.uniform;
  node._output = s.output;
  node._lens_bloom = s.boost;
  node._towards_edges = false;
  node._boost_threshold = s.threshold;
  node._export_highlights = s.on;
  // The knob has no layer here, as in a node whose panel was never open, so the node takes the layer highlights.
  const char *const names[] = {"highlights.red", "highlights.green", "highlights.blue"};
  Channel highlights[3];
  std::transform(names, names + 3, highlights, [](const char *name) { return getChannel(name); });
  if (s.comes_in) {
    flat.info_.b = whole;
    flat.info_.c += Mask_RGBA;
    for (const Channel z : highlights)
      flat.info_.c += z;
    node.info_.c = flat.info_.c;
    node.in[IMAGE] = &flat;
  }
  node._bloom = s.bloom;
  node._field_curvature = s.field_curvature;
  node._barndoors = s.barndoors;
  node._light_loss = s.light_loss;
  loses = s.loses;
  node._validate(true);
  ChannelSet layer;
  for (const Channel z : highlights)
    layer += z;
  const int32_t has_layer = node.info_.channels().contains(highlights[0]);
  ChannelSet asked;
  if (s.asks_picture)
    asked += Mask_RGBA;
  if (!s.has_alpha)
    asked -= ChannelSet(Chan_Alpha);
  if (s.asks_layer && has_layer)
    asked += layer;
  ImagePlane plane(Box(3, 4, 21, 20), true, asked);
  node.renderStripe(plane);
  if (!node.message.empty()) {
    std::fprintf(stderr, "%s\n", node.message.c_str());
    return 2;
  }
  if (lens.field_curvature != s.field_curvature || lens.barndoors != s.barndoors || lens.light_loss != s.light_loss ||
      lens.alpha_channel != (s.has_alpha ? 3 : -1)) {
    std::fprintf(stderr, "A setting of the lens got lost\n");
    return 2;
  }
  write(&runs, 1);
  write(&has_layer, 1);
  write(handed.data(), handed.size());
  // Red, green, blue and alpha, then the layer, or -1 for what nobody asked for.
  for (int y = plane.b.t() - 1; y >= plane.b.y(); --y)
    for (int x = plane.b.x(); x < plane.b.r(); ++x)
      for (int i = 0; i < 7; ++i) {
        const Channel z = i < 4 ? Channel(Chan_Red + i) : highlights[i - 4];
        const float value = asked.contains(z) ? plane.at(x, y, plane.chanNo(z)) : -1.0f;
        write(&value, 1);
      }
  return 0;
}

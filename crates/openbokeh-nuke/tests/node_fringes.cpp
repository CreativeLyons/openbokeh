// Runs the node's own code with lateral aberration on a flat or a deep picture in memory, outside Nuke, and writes what it
// draws: the picture and the layer with the alphas per colour. src/fringe_tests.rs compiles and calls it.
#include "stand_in.h"
#include "../cpp/node.cpp"

namespace {
constexpr int SIDE = 24;
struct Setup {
  float lateral;
  int32_t per_channel, single, mode, asks_layer, asks_alpha, comes_in, picks;
  float axial;
};
int32_t runs, wanted;

struct Flat : Iop {
  void fetchPlane(ImagePlane &plane) override {
    plane.makeWritable();
    for (int y = plane.b.y(); y < plane.b.t(); ++y)
      for (int x = plane.b.x(); x < plane.b.r(); ++x)
        foreach (z, plane.c)
          plane.writableAt(x, y, plane.chanNo(z)) = z == Chan_Alpha      ? 0.5f
                                                    : z > Chan_DeepBack ? -2.0f // An apChroma layer from before the node.
                                                                        : 0.1f * float(z);
  }
};
}

extern "C" {
bool openbokeh_gpu_name(char *, int32_t) { return false; }
float openbokeh_distance(float depth, int32_t) { return depth; }
int32_t openbokeh_padding(const OpenBokehParams *, char *, int32_t) { return 2; }
bool openbokeh_radii(const OpenBokehParams *, const float *, size_t, float *) { return true; }
bool openbokeh_filter_shape(const OpenBokehParams *, float *, int32_t) { return true; }
// Leaves the picture alone, and gives red, green and blue the alphas 0.2, 0.4 and 0.8.
int32_t openbokeh_render_pictures(const OpenBokehParams *params, const OpenBokehPicture *pictures, int32_t, int32_t channels,
                                  const int32_t *full, const int32_t *, const float *, int32_t, int32_t, int32_t,
                                  bool (*)(void *), void *, char *, int32_t) {
  ++runs;
  wanted += params->color_alphas;
  const size_t pixels = size_t(full[2] - full[0]) * size_t(full[3] - full[1]);
  if (params->color_alphas)
    for (size_t i = 0; i < pixels; ++i)
      for (int c = 0; c < 3; ++c)
        pictures[0].image[(pixels + i) * size_t(channels) + c] = 0.2f * float(1 << c);
  return 0;
}
}

int main() {
  Setup s;
  if (!read(&s, 1))
    return 1;
  Node host;
  openBokeh node(&host);
  if (asked_by_name != 4 || node._chroma[0] != getChannel("apChroma.red") || node._highlights[0] != Chan_Black) {
    std::fprintf(stderr, "A new node adds another layer than apChroma to the script\n");
    return 2;
  }
  Flat flat;
  flat.info_.b = Box(0, 0, SIDE, SIDE);
  flat.info_.c = Mask_RGBA;
  flat.info_.c += Mask_Z;
  node.in[IMAGE] = &flat;
  node.info_ = flat.info_;
  static_cast<Box &>(node.info_.f) = flat.info_.b;
  node._lateral = s.lateral;
  node._axial = s.axial;
  if (s.per_channel >= 0) // Below 0 it stays as a new node has it.
    node._per_channel_alpha = s.per_channel;
  if (s.single >= 0)
    node._single_alpha = s.single;
  node._alpha_mode = s.mode;
  const char *const names[] = {"apChroma.red", "apChroma.green", "apChroma.blue", "apChroma.alpha"};
  Channel chroma[4];
  std::transform(names, names + 4, chroma, [](const char *name) { return getChannel(name); });
  if (s.picks == 2) // None, so the node takes the layer apChroma.
    std::fill_n(node._chroma, 4, Chan_Black);
  if (s.picks == 1) { // Another layer, which only has to have other channels than apChroma.
    const char *const others[] = {"highlights.red", "highlights.green", "highlights.blue"};
    std::transform(others, others + 3, chroma, [](const char *name) { return getChannel(name); });
    chroma[3] = Chan_Black;
    std::copy_n(chroma, 4, node._chroma);
  }
  // An apChroma layer in the image input, beside deep: Nuke only passes it on by itself without deep.
  DeepOp deep;
  std::vector<uint64_t> start{0};
  std::vector<float> samples;
  if (s.comes_in) {
    for (int i = 0; i < SIDE * SIDE; ++i) {
      samples.insert(samples.end(), {0.1f, 0.2f, 0.3f, 0.5f, 5.0f, 5.0f});
      start.push_back(samples.size() / 6);
    }
    g_data = samples.data();
    g_start = start.data();
    g_w = g_h = SIDE;
    deep.i.b = flat.info_.b;
    deep.i.c = Mask_RGBA;
    deep.i.c += Mask_Deep;
    node.in[DEEP] = &deep;
    for (const Channel z : chroma)
      flat.info_.c += z;
    node.info_.c = flat.info_.c;
  }
  asked_by_name = 0;
  node._validate(true);
  const int32_t names_asked = asked_by_name;
  ChannelSet layer;
  for (const Channel z : chroma)
    if (z != Chan_Black)
      layer += z;
  const int32_t has_layer = node.info_.channels().contains(chroma[0]);
  ChannelSet asked(Mask_RGBA);
  if (!s.asks_alpha)
    asked -= ChannelSet(Chan_Alpha);
  if (s.asks_layer && has_layer)
    asked += layer;
  ImagePlane plane(Box(3, 4, 17, 20), true, asked);
  node.renderStripe(plane);
  if (!node.message.empty()) {
    std::fprintf(stderr, "%s\n", node.message.c_str());
    return 2;
  }
  write(&runs, 1);
  write(&wanted, 1);
  write(&has_layer, 1);
  write(&names_asked, 1);
  // Red, green, blue and alpha, then the layer, or -1 for what nobody asked for. Every pixel has to be the same.
  float values[8];
  for (int i = 0; i < 8; ++i) {
    const Channel z = i < 4 ? Channel(Chan_Red + i) : chroma[i - 4];
    values[i] = z != Chan_Black && asked.contains(z) ? plane.at(3, 4, plane.chanNo(z)) : -1.0f;
    for (int y = 4; y < 20 && values[i] != -1.0f; ++y)
      for (int x = 3; x < 17; ++x)
        if (plane.at(x, y, plane.chanNo(z)) != values[i])
          return 3;
  }
  write(values, 8);
  return 0;
}

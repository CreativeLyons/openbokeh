// Runs the node's own code on deep data in memory, outside Nuke, and writes what it hands to the engine. src/node_tests.rs
// compiles and calls it. The stand-in for Nuke is in tests/stub.
#include "stand_in.h"
#include "../cpp/node.cpp"

extern "C" {
bool openbokeh_gpu_name(char *, int32_t) { return false; }
float openbokeh_distance(float depth, int32_t) { return depth; }
int32_t openbokeh_padding(const OpenBokehParams *, char *, int32_t) { return 0; }
// Only the views on the output menu call these.
bool openbokeh_radii(const OpenBokehParams *, const float *, size_t, float *) { return false; }
bool openbokeh_filter_shape(const OpenBokehParams *, float *, int32_t) { return false; }
// For each picture its light, distances and number of split pixels, and of those the position, distance, coverage and light.
int32_t openbokeh_render_pictures(const OpenBokehParams *, const OpenBokehPicture *pictures, int32_t count, int32_t channels,
                                  const int32_t *full, const int32_t *, const float *, int32_t, int32_t, int32_t,
                                  bool (*)(void *), void *, char *, int32_t) {
  const size_t pixels = size_t(full[2]) * size_t(full[3]);
  for (int32_t i = 0; i < count; ++i) {
    const OpenBokehBehind &behind = *pictures[i].behind;
    const uint32_t split = uint32_t(behind.count);
    write(pictures[i].image, pixels * size_t(channels));
    write(pictures[i].depth, pixels);
    write(&split, 1);
    write(behind.pixel, split);
    write(behind.depth, split);
    write(behind.front_coverage, split);
    write(behind.color, split * size_t(channels));
  }
  return 0;
}
}

// Reads the settings, the size of the picture, where the samples of each pixel start, and the samples: red, green, blue,
// alpha, front and back.
int main() {
  OpenBokehParams params;
  int32_t size[2];
  if (std::fread(&params, sizeof(params), 1, stdin) != 1 || std::fread(size, 4, 2, stdin) != 2)
    return 1;
  std::vector<uint64_t> start(size_t(size[0]) * size_t(size[1]) + 1);
  if (std::fread(start.data(), 8, start.size(), stdin) != start.size())
    return 1;
  std::vector<float> data(start.back() * 6);
  if (std::fread(data.data(), 4, data.size(), stdin) != data.size())
    return 1;
  g_data = data.data();
  g_start = start.data();
  g_w = size[0];
  g_h = size[1];
  Node host;
  openBokeh node(&host);
  DeepOp deep;
  node.in[3] = &deep;
  node._params = params;
  node._deep_channels = Mask_RGBA;
  node._padding = 0;
  node.info_.b = Box(0, 0, g_w, g_h);
  node._inner = node.info_.b;
  node.info_.c = Mask_RGBA;
  ImagePlane plane(node.info_.b, true, Mask_RGBA);
  node.renderStripe(plane);
  return node.message.empty() ? 0 : 1;
}

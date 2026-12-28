// Runs the node's own code that picks the focus at a point of a deep wall, outside Nuke, and writes the distances. The knobs
// change after the node was validated. src/curvature_tests.rs compiles and calls it.
#include "stand_in.h"
#include "../cpp/node.cpp"

extern "C" {
bool openbokeh_gpu_name(char *, int32_t) { return false; }
float openbokeh_distance(float depth, int32_t) { return depth; }
int32_t openbokeh_padding(const OpenBokehParams *, char *, int32_t) { return 0; }
bool openbokeh_radii(const OpenBokehParams *, const float *, size_t, float *) { return true; }
bool openbokeh_filter_shape(const OpenBokehParams *, float *, int32_t) { return true; }
int32_t openbokeh_render_pictures(const OpenBokehParams *, const OpenBokehPicture *, int32_t, int32_t, const int32_t *,
                                  const int32_t *, const float *, int32_t, int32_t, int32_t, bool (*)(void *), void *, char *,
                                  int32_t) {
  return 0;
}
}

int main() {
  int32_t size[2], count;
  float distance;
  if (!read(size, 2) || !read(&distance, 1) || !read(&count, 1))
    return 1;
  std::vector<float> samples;
  std::vector<uint64_t> start{0};
  for (int i = 0; i < size[0] * size[1]; ++i) {
    samples.insert(samples.end(), {0.5f, 0.5f, 0.5f, 1.0f, distance, distance});
    start.push_back(start.back() + 1);
  }
  g_data = samples.data();
  g_start = start.data();
  g_w = size[0];
  g_h = size[1];
  Node host;
  openBokeh node(&host);
  DeepOp deep;
  deep.i.b = Box(0, 0, size[0], size[1]);
  deep.i.c = Mask_RGBA;
  deep.i.c += Mask_Deep;
  node.in[DEEP] = &deep;
  node.info_.b = deep.i.b;
  static_cast<Box &>(node.info_.f) = deep.i.b;
  node._validate(true);
  // The column and the row of the point, counted from the bottom, the curvature, and 1 for an even blur.
  for (float at[4]; count-- > 0;) {
    if (!read(at, 4))
      return 1;
    node._focal_point[0] = at[0];
    node._focal_point[1] = at[1];
    node._field_curvature = at[2];
    node._mode = int(at[3]);
    node.refresh_bend();
    const float picked = node.picked_focus();
    write(&picked, 1);
  }
  return 0;
}

// Runs the node's own code with the options of its front tab, outside Nuke, on a flat or a deep picture in memory. Writes
// what it hands to the engine and what it draws. src/option_tests.rs compiles and calls it.
#include "stand_in.h"

using namespace DD::Image;

namespace {
struct Request {
  const void *input;
  Box box;
  ChannelSet channels;
};
// What the node asked its inputs for. Nuke has nothing else ready.
std::vector<Request> requests;

void check_request(const void *input, const Box &box, const ChannelSet &channels) {
  foreach (z, channels)
    if (std::none_of(requests.begin(), requests.end(), [&](const Request &r) {
          return r.input == input && r.channels.contains(z) && r.box.x() <= box.x() && r.box.y() <= box.y() &&
                 r.box.r() >= box.r() && r.box.t() >= box.t();
        })) {
      std::fprintf(stderr, "the node reads channel %d in %d %d %d %d without a request for it\n", int(z), box.x(), box.y(),
                   box.r(), box.t());
      std::exit(3);
    }
}
}

namespace DD { namespace Image {
template <> inline void RequestOutput::request<Iop *, Box, ChannelSet &, int &>(Iop *&&input, Box &&box, ChannelSet &channels, int &) {
  requests.push_back({static_cast<Op *>(input), box, channels});
}
template <> inline void RequestOutput::request<DeepOp *&, Box, ChannelSet, int &>(DeepOp *&input, Box &&box, ChannelSet &&channels, int &) {
  requests.push_back({static_cast<Op *>(input), box, channels});
}
}}

#include "../cpp/node.cpp"

namespace {
// The settings and the sizes, as `Setup` in src/option_tests.rs. Boxes are left, bottom, right and top.
struct Setup {
  int32_t expand, premultiplied, inverse_z, preview, output, kernel, add_pixels, deep, padding;
  float grow, overscan, focus, max_kernel;
  float boost, boost_edges, boost_threshold;
  int32_t towards_edges;
  int32_t canvas[2], picture[4], format[4], filter[2], layers, pieces, uniform;
  float size;
  // Barn doors, their top, bottom, left and right, and the light loss
  float doors[6];
  float field_curvature;
  float lateral;
};

// Red, green, blue, alpha and depth of a picture on the canvas, the top row first.
constexpr int VALUES = 5;

struct Flat : Iop {
  std::vector<float> data;
  int width = 0, height = 0, values = VALUES;
  bool checked = true;
  void fetchPlane(ImagePlane &plane) override {
    if (checked)
      check_request(static_cast<Op *>(this), plane.b, plane.c);
    plane.makeWritable();
    for (int y = plane.b.y(); y < plane.b.t(); ++y)
      for (int x = plane.b.x(); x < plane.b.r(); ++x)
        foreach (z, plane.c)
          plane.writableAt(x, y, plane.chanNo(z)) = data[(size_t(height - 1 - y) * width + x) * values + (z - Chan_Red)];
  }
};

struct Deep : DeepOp {
  bool deepEngine(const Box &box, const ChannelSet &channels, DeepPlane &) override {
    check_request(static_cast<Op *>(this), box, channels);
    return true;
  }
};

int padding;
bool engine_ran;
}

extern "C" {
bool openbokeh_gpu_name(char *, int32_t) { return false; }
float openbokeh_distance(float depth, int32_t math) {
  const float inverse = math ? depth : 1.0f / depth;
  return inverse > 0.0f && std::isfinite(inverse) ? 1.0f / inverse : 0.0f;
}
int32_t openbokeh_padding(const OpenBokehParams *, char *, int32_t) { return padding; }
// A blur that grows by one pixel for each unit of distance.
bool openbokeh_radii(const OpenBokehParams *params, const float *depth, size_t count, float *radii) {
  for (size_t i = 0; i < count; ++i)
    radii[i] = std::min(std::max(params->focus - depth[i], -params->max_size), params->max_size);
  return true;
}
// Every pixel holds its column and its row, counted from 1.
bool openbokeh_filter_shape(const OpenBokehParams *, float *image, int32_t size) {
  for (int32_t i = 0; i < size * size; ++i, image += 4) {
    image[0] = float(i % size + 1);
    image[1] = float(i / size + 1);
    image[2] = 0.0f;
    image[3] = 1.0f;
  }
  return true;
}
// The area, the settings that the options change, and the pictures: light, distances and the pixels that are split.
int32_t openbokeh_render_pictures(const OpenBokehParams *params, const OpenBokehPicture *pictures, int32_t count, int32_t channels,
                                  const int32_t *full, const int32_t *region, const float *, int32_t, int32_t, int32_t,
                                  bool (*)(void *), void *, char *, int32_t) {
  const size_t pixels = size_t(full[2] - full[0]) * size_t(full[3] - full[1]);
  const int32_t drawn[] = {1, params->depth_math, params->output, params->mode};
  const float lens[] = {params->haperture, params->center_x, params->center_y, params->size};
  engine_ran = true;
  write(drawn, 4);
  write(lens, 4);
  write(full, 4);
  write(region, 4);
  write(&count, 1);
  for (int32_t i = 0; i < count; ++i) {
    write(pictures[i].image, pixels * size_t(channels));
    write(pictures[i].depth, pixels);
    const OpenBokehBehind none{}, &behind = pictures[i].behind ? *pictures[i].behind : none;
    const int32_t split = int32_t(behind.count);
    write(&split, 1);
    write(behind.pixel, behind.count);
    write(behind.depth, behind.count);
    write(behind.front_coverage, behind.count);
    write(behind.color, behind.count * size_t(channels));
  }
  const float doors[] = {params->barndoors, params->barndoors_top, params->barndoors_bottom, params->barndoors_left,
                         params->barndoors_right, params->light_loss};
  write(doors, 6);
  write(&params->lateral, 1);
  write(&params->alpha_channel, 1);
  return 0;
}
}

int main() {
  Setup s;
  if (!read(&s, 1))
    return 1;
  const size_t pixels = size_t(s.canvas[0]) * s.canvas[1];
  std::vector<int32_t> pieces(size_t(s.pieces) * 4);
  std::vector<std::vector<float>> layers(s.layers, std::vector<float>(pixels * VALUES));
  Flat flat, filter;
  filter.data.resize(size_t(s.filter[0]) * s.filter[1] * 4);
  if (!read(pieces.data(), pieces.size()))
    return 1;
  for (auto &layer : layers)
    if (!read(layer.data(), layer.size()))
      return 1;
  if (!read(filter.data.data(), filter.data.size()))
    return 1;

  // The deep picture has a sample for each layer that is not empty there, the nearest first.
  std::vector<uint64_t> start{0};
  std::vector<float> samples;
  for (size_t i = 0; i < pixels; ++i) {
    for (const auto &layer : layers) {
      const float *const from = &layer[i * VALUES];
      if (from[3] > 0.0f)
        samples.insert(samples.end(), {from[0], from[1], from[2], from[3], from[4], from[4]});
    }
    start.push_back(samples.size() / 6);
  }
  g_data = samples.data();
  g_start = start.data();
  g_w = s.canvas[0];
  g_h = s.canvas[1];

  const auto box = [](const int32_t *at) { return Box(at[0], at[1], at[2], at[3]); };
  Node host;
  openBokeh node(&host);
  Deep deep;
  if (s.deep) {
    deep.i.b = box(s.picture);
    deep.i.c = Mask_RGBA;
    deep.i.c += Mask_Deep;
    node.in[DEEP] = &deep;
  } else {
    flat.data = layers[0];
    flat.width = g_w;
    flat.height = g_h;
    flat.info_.b = box(s.picture);
    flat.info_.c = Mask_RGBA;
    if (!s.uniform)
      flat.info_.c += Mask_Z;
    node.in[IMAGE] = &flat;
  }
  if (s.filter[0]) {
    filter.width = s.filter[0];
    filter.height = s.filter[1];
    filter.values = 4;
    filter.checked = false;
    filter.info_.b = Box(0, 0, s.filter[0], s.filter[1]);
    node.in[FILTER] = &filter;
  }
  // In Nuke the node starts from the size and the channels of its image input.
  node.info_ = flat.info_;
  static_cast<Box &>(node.info_.f) = box(s.format);
  node._mode = s.uniform;
  node._size = s.size;
  node._expand = s.expand;
  node._premultiplied = s.premultiplied;
  node._inverse_z = s.inverse_z;
  node._preview = s.preview;
  node._output = s.output;
  node._kernel = s.kernel;
  node._add_pixels = s.add_pixels;
  node._grow = s.grow;
  node._overscan = s.overscan;
  node._focus = s.focus;
  node._max_kernel = s.max_kernel;
  node._lens_bloom = s.boost;
  node._towards_edges = s.towards_edges;
  node._boost_edges = s.boost_edges;
  node._boost_threshold = s.boost_threshold;
  float *const doors[] = {&node._barndoors, &node._door_top, &node._door_bottom, &node._door_left, &node._door_right, &node._light_loss};
  for (int i = 0; i < 6; ++i)
    *doors[i] = s.doors[i];
  node._field_curvature = s.field_curvature;
  node._lateral = s.lateral;
  padding = s.padding;
  node._validate(true);
  const Box &whole = node.info_.b;
  const int32_t size[] = {whole.x(), whole.y(), whole.r(), whole.t()};
  write(size, 4);
  for (int i = 0; i < s.pieces; ++i) {
    ImagePlane plane(box(&pieces[size_t(i) * 4]), true, Mask_RGBA);
    requests.clear();
    RequestOutput out;
    node.getRequests(plane.b, plane.c, 1, out);
    engine_ran = false;
    node.renderStripe(plane);
    if (!node.message.empty()) {
      std::fprintf(stderr, "%s\n", node.message.c_str());
      return 2;
    }
    if (!engine_ran) {
      const int32_t none = 0;
      write(&none, 1);
    }
    for (int y = plane.b.t() - 1; y >= plane.b.y(); --y)
      write(&plane.at(plane.b.x(), y, 0), size_t(plane.b.w()) * 4);
  }
  return 0;
}

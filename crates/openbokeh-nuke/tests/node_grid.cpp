// Runs the node's own code with the outputs Dots and Grid Dots and nothing connected, outside Nuke. Ends with a message when something is
// wrong. src/grid_tests.rs compiles and calls it.
#define DRAWS_GRID
#include "stand_in.h"
static bool requested;
namespace DD { namespace Image {
template <> inline void RequestOutput::request<Iop *, Box, ChannelSet &, int &>(Iop *&&, Box &&, ChannelSet &, int &) { requested = true; }
}}
#include "../cpp/node.cpp"

namespace {
OpenBokehGrid grid;
OpenBokehParams lens;
int region[4];
int runs;

void check(bool right, const char *what) {
  if (right)
    return;
  std::fprintf(stderr, "%s\n", what);
  std::exit(1);
}
}

extern "C" {
bool openbokeh_gpu_name(char *, int32_t) { return false; }
float openbokeh_distance(float depth, int32_t) { return depth; }
int32_t openbokeh_padding(const OpenBokehParams *, char *, int32_t) { return 9; }
bool openbokeh_radii(const OpenBokehParams *, const float *, size_t, float *) { return true; }
bool openbokeh_filter_shape(const OpenBokehParams *, float *, int32_t) { return true; }
int32_t openbokeh_render_pictures(const OpenBokehParams *, const OpenBokehPicture *, int32_t, int32_t, const int32_t *, const int32_t *,
                                  const float *, int32_t, int32_t, int32_t, bool (*)(void *), void *, char *, int32_t) {
  check(false, "a picture is blurred for the grid");
  return 2;
}
// Every pixel tells its place, counted from the top left of the format, and its channel.
int openbokeh_dot_grid(const OpenBokehParams *params, const OpenBokehGrid *settings, float *image, const int *area, const float *, int,
                       int, int, char *, int) {
  ++runs;
  lens = *params;
  grid = *settings;
  std::copy_n(area, 4, region);
  for (int y = area[1]; y < area[3]; ++y)
    for (int x = area[0]; x < area[2]; ++x)
      for (int c = 0; c < 4; ++c)
        *image++ = float(x + 100 * y + 10000 * c);
  return 0;
}
}

int main() {
  constexpr int WIDTH = 40, HEIGHT = 30;
  openBokeh node(nullptr);
  node._add_pixels = 5;
  node._overscan = 1.25f;
  node._lens_bloom = 0.5f;
  static_cast<Box &>(node.info_.f) = Box(3, 2, 3 + WIDTH, 2 + HEIGHT);
  for (const int test : {0, 1, 2, 3}) {
    const int mode = test % 2;
    node._mode = mode;
    node._output = test < 2 ? GRID_VIEW : DOTS_VIEW;
    // As without an input: no channels, and a picture of one pixel.
    node.info_.b = Box(0, 0, 1, 1);
    node.info_.c = Mask_None;
    node._validate(true);
    check(node.message.empty(), "the grid needs an input");
    const Box &box = node.info_.box();
    check(box.x() == 3 && box.y() == 2 && box.w() == WIDTH && box.h() == HEIGHT, "the grid does not fill the format");
    check(node.info_.channels().contains(Chan_Red) && node.info_.channels().contains(Chan_Alpha), "no colours");
    RequestOutput output;
    node.getRequests(box, Mask_RGBA, 1, output);
    check(!requested, "the grid asks for a picture");

    // A part that goes past the format, with a channel that the grid does not have.
    ChannelSet channels(Mask_RGBA);
    channels += Chan_Z;
    ImagePlane plane(Box(10, 20, 60, 40), false, channels);
    node.renderStripe(plane);
    check(runs == test + 1, "the grid is not drawn once");
    check(region[0] == 7 && region[1] == 0 && region[2] == WIDTH && region[3] == 12, "another part is drawn");
    for (int y = 20; y < 40; ++y)
      for (int x = 10; x < 60; ++x)
        foreach (z, channels) {
          const bool inside = z != Chan_Z && x < 3 + WIDTH && y < 2 + HEIGHT;
          const float wanted = inside ? float(x - 3 + 100 * (2 + HEIGHT - 1 - y) + 10000 * (z - Chan_Red)) : 0.0f;
          check(plane.at(x, y, plane.chanNo(z)) == wanted, "a pixel is in the wrong place");
        }
    check(lens.mode == (mode ? 2 : 0) && lens.center_x == 0.5f * WIDTH && lens.center_y == 0.5f * HEIGHT, "another lens");
    const float seen = mode ? 1.0f : 1.25f;
    check(grid.lines == 1 && grid.flat == (test < 2 ? 0 : 1) && grid.boost == 0.5f && grid.boost_edges == 1.0f && grid.boost_threshold == 0.7f &&
              grid.boost_width == 2.0f / (WIDTH * seen) && grid.boost_height == 2.0f / (HEIGHT * seen),
          "other settings");
  }
  return 0;
}

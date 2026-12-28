// C interface between the Nuke node (node.cpp) and the renderer (src/lib.rs). Keep both sides in step.
#pragma once
#include <cstddef>
#include <cstdint>

extern "C" {

struct OpenBokehParams {
  // 0 physical lens, 1 manual size, 2 a blur of `size` everywhere, which needs no depth
  int32_t mode;
  // 0 depth is a distance, 1 depth is 1/distance
  int32_t depth_math;
  // 0 thin lens, 1 Blender Cycles
  int32_t lens_model;
  // 0 fast, 1 accurate
  int32_t quality;
  // 0 disc, 1 bladed aperture, 2 filter input
  int32_t kernel;
  // 0 result, 1 focus overlay
  int32_t output;
  // 0 always renders on the CPU, 1 uses the GPU when there is one
  int32_t use_gpu;
  // Most CPU threads to use, 0 for one per core
  int32_t threads;
  // Millimetres in one unit of depth
  float unit_mm;
  float focal_length;
  float f_stop;
  float haperture;
  float focus;
  float focus_range;
  float size;
  float max_size;
  float front_mult;
  float back_mult;
  float pixel_scale;
  float pixel_aspect;
  // Format size and lens centre, in pixels with y down from the top left of the image
  float format_w;
  float format_h;
  float center_x;
  float center_y;
  int32_t blades;
  float blade_angle;
  float blade_curvature;
  float ring;
  float aspect;
  float catseye;
  float axial;
  int32_t axial_type;
  float spherical;
  float astigmatism;
  float lateral;
  float bloom;
  float bloom_size;
  float bloom_threshold;
  float diffusion;
  // How softly the colours of the lateral aberration run into each other: 0 is three separate copies, 1 a full spectrum
  float lateral_smooth;
  // Degrees that the colour fringes turn around the centre, against the clock
  float lateral_swirl;
  // Part of the way from the centre to the corner that stays free of lateral aberration
  float lateral_protect;
  // 1 takes the next five values. 0 moves red out and blue in, away from the lens centre
  int32_t lateral_own;
  // Where each colour lands, in parts of the lateral aberration: 1 outward, 0 stays, -1 inward
  float lateral_red;
  float lateral_green;
  float lateral_blue;
  // Point that the fringes run out from, as center_x and center_y
  float lateral_x;
  float lateral_y;
  // 1 also writes the alpha that belongs to red, green and blue. The image of the first picture has to have room for a
  // second one of the same size behind it, where they go in the first three channels. Takes four channels, alpha the last
  int32_t color_alphas;
  // How far barn doors reach into the discs, below 0 on the other side of them, and the part of that for each side
  float barndoors;
  float barndoors_top;
  float barndoors_bottom;
  float barndoors_left;
  float barndoors_right;
  // Part of the light lost that cat's eye and barn doors block, and the place of the alpha among the channels, which
  // loses none, or -1
  float light_loss;
  int32_t alpha_channel;
  // How much the focus bends towards the corners: 1 halves its distance there, -1 doubles it, 0 keeps it flat
  float field_curvature;
  // Stretch of the bokeh away from the centre, or towards it below 0, how far it folds into a wing, and its coloured rims
  float coma;
  float coma_wing;
  float coma_color;
};

// The back of the pixels that hold two surfaces with a different blur, as the samples of a deep image tell: one in front
// of the focus, and what that one hides, on either side of the focus.
struct OpenBokehBehind {
  // Index of each pixel in the image, counted along its rows
  const uint32_t *pixel;
  // Distance of what covers most of the back, in depth units
  const float *depth;
  // Part of the pixel that the front covers, from 0 to 1
  const float *front_coverage;
  // Colour of what lies behind as if nothing was in front, with the channels of the image
  const float *color;
  size_t count;
};

// Source pixels needed around a render region.
int32_t openbokeh_padding(const OpenBokehParams *params, char *error, int32_t error_len);

// Renders `region` of `image` in place. Rows run top down. `full` is the area the buffers cover.
// Returns 0 when done, 1 when aborted, 2 on error with a message in `error`.
int32_t openbokeh_render(const OpenBokehParams *params, float *image, int32_t channels, const float *depth,
                   const int32_t *full, const int32_t *region, const float *filter, int32_t filter_w,
                   int32_t filter_h, int32_t filter_channels, bool (*aborted)(void *), void *user,
                   char *error, int32_t error_len);

// Like openbokeh_render, for an image flattened from deep. `depth` is that of each pixel's front. With `behind`, both
// parts of a pixel get their own blur, and no edge is guessed from colours. Null when the surfaces are not known.
int32_t openbokeh_render_deep(const OpenBokehParams *params, float *image, int32_t channels, const float *depth,
                   const OpenBokehBehind *behind, const int32_t *full, const int32_t *region, const float *filter,
                   int32_t filter_w, int32_t filter_h, int32_t filter_channels, bool (*aborted)(void *), void *user,
                   char *error, int32_t error_len);

// One picture for openbokeh_render_pictures, with the same meaning as in openbokeh_render_deep.
struct OpenBokehPicture {
  float *image;
  // Not read in mode 2, and can be null then, like `behind`
  const float *depth;
  const OpenBokehBehind *behind;
};

// Like openbokeh_render_deep, for `count` pictures of the same size, channels and settings. They render at the same time
// unless they are very large, and stop together. With a fourth channel, or with bloom, diffusion or lateral aberration, the
// sum of all pictures comes out in the first image and the others are left black. The fourth channel counts as alpha: where
// it adds up to more than a whole pixel, or to less although nothing is open nearby, the light is scaled to fit.
int32_t openbokeh_render_pictures(const OpenBokehParams *params, const OpenBokehPicture *pictures, int32_t count,
                   int32_t channels, const int32_t *full, const int32_t *region, const float *filter, int32_t filter_w,
                   int32_t filter_h, int32_t filter_channels, bool (*aborted)(void *), void *user, char *error,
                   int32_t error_len);

// Writes the name of the GPU that `use_gpu` renders on, or nothing when there is none. Returns whether there is one.
bool openbokeh_gpu_name(char *name, int32_t name_len);

// The distance stored in one depth sample, in depth units.
float openbokeh_distance(float depth, int32_t depth_math);

// Writes the blur radius in pixels of each of `count` depth samples: above 0 in front of the focus, below 0 behind it. It
// is that of the lens centre, without the field curvature.
// Returns whether the lens settings can be used.
bool openbokeh_radii(const OpenBokehParams *params, const float *depth, size_t count, float *radii);

// Draws the disc or the bladed aperture into `size` by `size` pixels of four channels, top row first.
bool openbokeh_filter_shape(const OpenBokehParams *params, float *image, int32_t size);
// The test view: a grid of dots and lines that the lens blurs, without any picture.
struct OpenBokehGrid {
  // 1 for flat dots with the same blur everywhere. 0 for a plane that is far away at the top and close at the bottom, with its
  // middle in focus, or with the same blur everywhere when `mode` is 2
  int32_t flat;
  // 1 draws the lines between the dots of the plane
  int32_t lines;
  // Highlight Boost of a value above the threshold, as `add_boost` in node.cpp, and its share that depends on the place
  float boost;
  float boost_edges;
  float boost_threshold;
  // From pixels beside the lens centre to that share
  float boost_width;
  float boost_height;
};

// Draws the test view of `params` into `image`, whose rows go from the top down and cover `region` (left, top, right and
// bottom) with four channels. Returns 0, or 2 and a message.
int openbokeh_dot_grid(const OpenBokehParams *params, const OpenBokehGrid *grid, float *image, const int *region,
                       const float *filter, int filter_w, int filter_h, int filter_channels, char *error, int error_len);

}

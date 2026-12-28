// openBokeh: native Nuke node for the OpenDefocus 0.4 engine.
// This file handles Nuke: knobs, inputs, channels and image buffers. The renderer is behind openbokeh.h.
#include "DDImage/Application.h"
#include "DDImage/CameraOp.h"
#include "DDImage/DeepComposite.h"
#include "DDImage/DeepOp.h"
#include "DDImage/Knob.h"
#include "DDImage/Knobs.h"
#include "DDImage/PlanarIop.h"
#include "DDImage/Thread.h"
#include "openbokeh.h"
#ifdef NODE // The test programs compile this file without Nuke.
#include "without_nuke.h"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using namespace DD::Image;

namespace {

#ifndef NODE
void set_text(Knob *knob, const char *text) { knob->set_text(text); }
// Shows a layer as one menu, without a checkbox for each channel.
constexpr auto MENU_ONLY = Knob::NO_CHECKMARKS | Knob::NO_ALPHA_PULLDOWN;
#endif

const char *const CLASS = "openBokeh";
const char *const HELP =
    "Depth of field from a depth channel, or the same blur everywhere, using the OpenDefocus 0.4 engine. Renders on the "
    "GPU, or on the CPU when there is no GPU.\n\n"
    "Inputs: image (with depth), filter (optional aperture image), cam (optional camera for focal length and "
    "aperture width), deep (optional).\n\n"
    "With deep connected, colour and depth come from the deep. Each pixel uses the depth of its front surface, which "
    "keeps edges clean where DeepToImage would average the depths. A pixel with something in front of the focus and "
    "something with another blur behind that is split, and each part gets its own blur. Channels that the deep doesn't "
    "have come from the image input.";

enum Input { IMAGE = 0, FILTER = 1, CAMERA = 2, DEEP = 3, INPUTS = 4 };

const char *const MODES[] = {"Depth", "Uniform (2D)", nullptr};
const char *const LENS_MODELS[] = {"thin lens", "Blender Cycles", nullptr};
const char *const QUALITIES[] = {"fast", "accurate", nullptr};
const char *const KERNELS[] = {"disc", "blades", "filter input", nullptr};
// The last three are no longer on the menu.
enum Output { IMAGE_VIEW = 0, BOOST_VIEW, SHAPE_VIEW, FOCUS_VIEW, DOTS_VIEW, GRID_VIEW, DISTANCE_VIEW, MATTE_VIEW, OVERLAY_VIEW };
const char *const OUTPUTS[] = {"Defocused Image", "Highlight Boost", "Filter Shape", "Focus", "Dots", "Grid Dots", nullptr};
const char *const UNITS[] = {"mm", "cm", "dm", "m", "inches", "feet", nullptr};
const float UNIT_MM[] = {1.0f, 10.0f, 100.0f, 1000.0f, 25.4f, 304.8f};
// How the alphas per colour become one, as the modes of Nuke's Saturation node, and what each colour counts there.
const char *const ALPHA_MODES[] = {"Rec 709", "Ccir 601", "Average", "Maximum", nullptr};
constexpr int ALPHA_MAXIMUM = 3;
const float ALPHA_SHARES[][3] = {{0.2125f, 0.7154f, 0.0721f}, {0.299f, 0.587f, 0.114f}, {1 / 3.0f, 1 / 3.0f, 1 / 3.0f}};
const char *const AXIAL_TYPES[] = {"red / blue", "blue / yellow", "green / purple", nullptr};

// The engine takes at most four channels at a time.
constexpr int MAX_CHANNELS = 4;
// The alphas per colour and the single one, as the layer has them.
constexpr int CHROMA_CHANNELS = 4;
// Red, green and blue of the layer that gets the highlights.
constexpr int HIGHLIGHT_CHANNELS = 3;
// Share of half the diagonal that the slider for the lateral aberration moves red out by at 1: the most that the engine takes.
constexpr float LATERAL_AT_ONE = 0.05f;

// How opaque deep samples must be together before they count as the front surface, so faint haze doesn't take the focus.
constexpr float FRONT_OPACITY = 0.02f;
// Least and most a front surface may cover of a pixel for the pixel to be split into its front and its back.
constexpr float SPLIT_LEAST = 0.002f;
constexpr float SPLIT_MOST = 0.998f;
// A surface hides another one behind the focus, or in front of it, when their blurs differ by this many times. Closer than
// that, the two are taken for one slanted surface. The engine fades the split out towards this (SPLIT_TIMES and
// SPLIT_NEAR_TIMES in lib.rs), so nothing is left of it here.
constexpr float HIDES_TIMES = 1.5f, HIDES_NEAR_TIMES = 2.3f;
// The same in front of the focus for a narrow front, such as a wire: no slanted surface is narrow and has something else
// on either side. SPLIT_NARROW_TIMES in lib.rs starts here.
constexpr float NARROW_TIMES = 2.0f;
// Farthest the sides of a narrow front are from a pixel in it. As in lib.rs.
constexpr int NARROW_REACH = 12;
// A clear surface behind the focus gets its own blur when what lies behind it differs by more than this part of the
// largest possible blur.
constexpr float CLEAR_STEP = 0.05f;
// Most that a clear surface may cover of the part of a pixel that shows it.
constexpr float CLEAR_MOST = 0.7f;
// The soft edge of a solid surface is no clear surface. It has a pixel this near that the surface covers at least this
// much, with a blur that differs by less than this part of the largest.
constexpr int EDGE_REACH = 2;
constexpr float EDGE_SOLID = 0.75f;
constexpr float EDGE_STEP = 0.03f;
// Pixels count by the part that shows past their front, and those with the surface solid need at least this part of what those
// with it clear have. Behind a hair a render has a sample or two, and where these hit a glass, it counted as solid: the glass
// around it was dropped, and the hair got a dot as solid as itself where the engine continued it. Pixels without the surface count
// against the clear ones: a glass goes on around a pixel, and the soft edge of a lamp half behind a bar does not.
constexpr float EDGE_PART = 0.06f;
// Expand Depth is a blur of the depth as Nuke's Blur does it: the sigma and the reach as parts of its size. The depth
// stays as it is where the alpha to the power of GROW_KEEP is 1.
constexpr float GROW_SIGMA = 0.42466f, GROW_REACH = 1.5f, GROW_KEEP = 1.0f / 0.32f;
// Largest size of Expand Depth in pixels.
constexpr float GROW_MOST = 500.0f;
// Most pixels to add on a side: twice as far as the largest blur reaches.
constexpr int ADDED_MOST = 2000;
// The focus view shows blur up to this part of the width of the picture as in focus.
constexpr float FOCUS_WIDEST = 0.0015f;
// Rows of deep data that a thread reads at a time.
constexpr int DEEP_ROWS = 16;
// Rows that a thread takes at a time in the other loops over the picture.
constexpr int ROWS = 16;
// Clear pixels that count as one row when they are handed to the threads.
constexpr size_t CLEAR_BLOCK = 256;

// The full stops and the ones between them. The buttons go to the next one up or down.
#define F_STOPS "stops = (.125, .18, .25, .35, .5, .7, 1, 1.4, 2, 2.8, 4, 5.6, 8, 11, 16, 22, 32, 45, 64, 90, 128)\n" \
                "k = nuke.thisNode()['fstop']\nnow = k.value()\n"
const char *const WIDER = F_STOPS "found = [s for s in stops if s < now * .999]\nif found: k.setValue(found[-1])";
const char *const NARROWER = F_STOPS "found = [s for s in stops if s > now * 1.001]\nif found: k.setValue(found[0])";
const char *const BAKE_FOCAL_LENGTH =
    "n = nuke.thisNode()\n"
    "camera = n.input(2)\n"
    "if camera: camera = nuke.toNode(nuke.tcl('full_name [topnode %s]' % camera.fullName()))\n"
    "if camera and camera.knob('focal'): n['focal_length'].fromScript(camera['focal'].toScript())\n"
    "else: nuke.message('Connect a camera to the cam input first.')";

bool op_aborted(void *op) { return static_cast<Op *>(op)->aborted(); }

// Floats that are not set to anything at first. A vector would write its zeros on one thread, which for a full picture
// takes longer than the work that follows on all of them.
class Floats {
  std::unique_ptr<float[]> _data;
  size_t _size = 0;

public:
  void resize(size_t size) {
    if (size != _size)
      _data.reset(new float[size]);
    _size = size;
  }
  bool empty() const { return !_size; }
  size_t size() const { return _size; }
  float *data() { return _data.get(); }
  const float *data() const { return _data.get(); }
  float &operator[](size_t i) { return _data[i]; }
  const float &operator[](size_t i) const { return _data[i]; }
};

// Runs `work(first, last)` over the rows from 0 up to `rows`, a few at a time, on Nuke's threads.
template <class Work> void for_rows(int rows, const Work &work) {
  struct Shared {
    const Work &work;
    const int rows;
    std::atomic<int> next;
    static void run(unsigned, unsigned, void *data) {
      Shared &shared = *static_cast<Shared *>(data);
      for (int first; (first = shared.next.fetch_add(ROWS)) < shared.rows;)
        shared.work(first, std::min(first + ROWS, shared.rows));
    }
  } shared{work, rows, {0}};
  const unsigned threads = std::min(unsigned((std::max(rows, 0) + ROWS - 1) / ROWS), std::max(Thread::numThreads, 1u));
  if (threads > 1) {
    Thread::spawn(Shared::run, threads, &shared);
    Thread::wait(&shared);
  }
  Shared::run(0, 1, &shared); // Does everything when no thread was started, and otherwise finds nothing left.
}

} // namespace

class openBokeh : public PlanarIop {
  ChannelSet _channels = Mask_RGBA;
  Channel _depth = Chan_Z;
  bool _use_gpu = true;
  bool _inverse_z = false, _premultiplied = false, _expand = false, _preview = false;
  int _mode = 0, _lens_model = 0, _quality = 1, _kernel = 0, _output = 0, _unit = 3;
  int _axial_type = 0, _blades = 6;
  bool _grid_lines = true;
  float _size = 50, _focal_length = 50, _f_stop = 2.8f, _haperture = 36, _unit_mult = 1;
  float _focus = 5, _focus_range = 0, _max_kernel = 400, _front = 1, _back = 1;
  float _focal_point[2] = {0, 0};
  float _blade_angle = 0, _curvature = 0.5f, _ring = 0, _aspect = 1;
  float _barndoors = 0, _door_top = 1, _door_bottom = 1, _door_left = 1, _door_right = 1, _light_loss = 1;
  float _catseye = 0, _axial = 0, _spherical = 0, _astigmatism = 0, _lateral = 0;
  float _coma = 0, _coma_wing = 0, _coma_color = 0.3f;
  float _grow = 30, _overscan = 1;
  // Highlight Boost. The threshold is that of the bloom of Nuke's Bokeh node, as measured on it.
  float _lens_bloom = 0, _boost_edges = 1, _boost_threshold = 0.7f;
  bool _towards_edges = true;
  int _add_pixels = 0;
  float _lateral_smooth = 1, _lateral_swirl = 0, _lateral_protect = 0;
  float _lateral_places[3] = {1, 0, -1}, _lateral_centre[2] = {0, 0};
  bool _own_centre = false, _per_channel_alpha = false, _single_alpha = true;
  int _alpha_mode = 0;
  float _field_curvature = 0;
  bool _export_highlights = false;
  // A menu can only name a layer that the script has. So apChroma, which is there from the start, is made with the node, and
  // highlights once its checkbox is on for the first time. Until then its menu says none.
  Channel _chroma[CHROMA_CHANNELS] = {Chan_Black, Chan_Black, Chan_Black, Chan_Black};
  Channel _highlights[HIGHLIGHT_CHANNELS] = {Chan_Black, Chan_Black, Chan_Black};
  float _bloom = 0, _bloom_size = 0.05f, _bloom_threshold = 1, _diffusion = 0;

  OpenBokehParams _params{};
  int _padding = 0;
  // The picture before pixels are added around it.
  Box _inner;
  // Channels that come from the deep input.
  ChannelSet _deep_channels = Mask_None;
  // The layer that gets the alphas per colour, or nothing when the node writes none, and where each of them goes.
  ChannelSet _chroma_channels = Mask_None;
  Channel _chroma_layer[CHROMA_CHANNELS] = {Chan_Black, Chan_Black, Chan_Black, Chan_Black};
  // Whether the colours move apart, so that each has an alpha of its own.
  bool _has_fringes = false;
  // The layer that gets the highlights, or nothing when the node writes none, and where red, green and blue go.
  ChannelSet _highlight_channels = Mask_None;
  Channel _highlight_layer[HIGHLIGHT_CHANNELS] = {Chan_Black, Chan_Black, Chan_Black};

public:
  explicit openBokeh(Node *node) : PlanarIop(node) {
    inputs(INPUTS);
    slowness(100);
    pick_chroma();
    std::copy_n(_chroma_layer, CHROMA_CHANNELS, _chroma);
  }

  const char *Class() const override { return CLASS; }
  const char *node_help() const override { return HELP; }
  static const Iop::Description description;

  int minimum_inputs() const override { return INPUTS; }
  int maximum_inputs() const override { return INPUTS; }
  int optional_input() const override { return FILTER; }

  const char *input_label(int input, char *) const override {
    const char *const labels[INPUTS] = {"image", "filter", "cam", "deep"};
    return labels[std::min(std::max(input, 0), INPUTS - 1)];
  }

  bool test_input(int input, Op *op) const override {
    if (input == CAMERA)
      return dynamic_cast<CameraOp *>(op) != nullptr;
    if (input == DEEP)
      return dynamic_cast<DeepOp *>(op) != nullptr;
    return PlanarIop::test_input(input, op);
  }

  Op *default_input(int input) const override {
    return input == CAMERA || input == DEEP ? nullptr : PlanarIop::default_input(input);
  }

  void knobs(Knob_Callback f) override {
    // The same names as on ZDefocus and Blink nodes, so scripts that switch those reach this node too.
    Named_Text_knob(f, "gpuName", "Local GPU", gpu_name(f.makeKnobs()));
    Bool_knob(f, &_use_gpu, "useGPUIfAvailable", "Use GPU if available");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Turn this off to render on the CPU. Without a GPU the node always renders on the CPU. Both give the same "
               "picture, and the CPU uses as many threads as Nuke is allowed.");

    // The order and the names follow apBokeh.
    Input_ChannelSet_knob(f, &_channels, IMAGE, "channels");
    Enumeration_knob(f, &_mode, MODES, "mode");
    Tooltip(f, "Depth: the lens settings and the distance decide how large the blur is.\n"
               "Uniform (2D): the same blur everywhere, set by size. It needs no depth. With the deep input connected, the "
               "deep is flattened first.");
    Float_knob(f, &_size, IRange(0, 200), "size");
    Tooltip(f, "Width of the blur in pixels. Above 2000 it acts like 2000.");

    Divider(f, "<b>Depth Map</b>");
    Bool_knob(f, &_preview, "previewDepth", "preview");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Shows the depth that the blur uses, as distance.");
    Named_Text_knob(f, "using_deep", "", "<i>(Using deep input)</i>");
    ClearFlags(f, Knob::STARTLINE);
    InputOnly_Channel_knob(f, &_depth, 1, IMAGE, "depth_channel", "depth");
    Tooltip(f, "Not used when the deep input is connected.");
    Bool_knob(f, &_inverse_z, "inverseZ", "1/z");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "Turn this on for Nuke's ScanlineRender, and off for Arnold, V-Ray, Redshift or Blender depth. "
               "Not used when the deep input is connected.");
    Bool_knob(f, &_premultiplied, "premultiplied");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "Turn this on when the depth is multiplied by the alpha. It is divided by the alpha before use. "
               "Not used when the deep input is connected.");
    Bool_knob(f, &_expand, "expandDepth", "Expand Depth");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Carries the depth on past the edge of the alpha, so that soft edges get the depth of their object. "
               "Not used when the deep input is connected.");
    Float_knob(f, &_grow, IRange(0, 100), "grow_depth_map", "");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "Size in pixels, as on a Blur node. The depth reaches 1.5 times as far. Above 500 it acts like 500.");

    Divider(f, "<b>Settings</b>");
    Enumeration_knob(f, &_output, OUTPUTS, "output");
    Tooltip(f, "Defocused Image: the blurred picture.\n"
               "Highlight Boost: only the light that the Highlight Boost adds.\n"
               "Filter Shape: the shape of the aperture.\n"
               "Focus: green where the picture is in focus, red in front of it and blue behind it.\n"
               "Dots: bright dots on black to try the lens on, all with the same blur, as large as that of something "
               "infinitely far away. Shows how the bokeh changes towards the corners.\n"
               "Grid Dots: a floor of dots and lines that starts far away at the top and ends close to the lens at the "
               "bottom. The middle row is in focus, and the blur grows evenly above and below it. In Uniform (2D) every "
               "dot has the same blur.\n"
               "Dots and Grid Dots need no input. The dots stay where they are: when the blur is large their bokeh runs "
               "into each other, and the light adds up.");
    Enumeration_knob(f, &_quality, QUALITIES, "quality");
    ClearFlags(f, Knob::STARTLINE);
    Bool_knob(f, &_grid_lines, "grid_lines", "lines");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Draws lines between the dots. They show soft edges and colour fringes.");
    PyScript_knob(f, BAKE_FOCAL_LENGTH, "grab_from_cam", "Bake focal length from camera");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Copies the focal length of the camera on the cam input, with its animation, so that it stays when the "
               "camera is disconnected.");
    Float_knob(f, &_focal_length, IRange(1, 300), "focal_length", "focal length");
    Tooltip(f, "Millimetres. A camera on the cam input replaces this.");
    Float_knob(f, &_f_stop, IRange(0.1, 22), "fstop", "aperture: f/");
    PyScript_knob(f, WIDER, "aperture_plus", " <b> +");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "Opens the aperture to the next stop: more blur.");
    PyScript_knob(f, NARROWER, "aperture_less", " <b> -");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "Closes the aperture to the next stop: less blur.");

    space(f, "above_focus");
    XY_knob(f, _focal_point, "focal_point", "focal point");
    Tooltip(f, "Move this in the Viewer to focus on what is under it.");
    Float_knob(f, &_focus, IRange(0.1, 256), "focus_plane", "focus plane");
    Tooltip(f, "Distance in focus, in depth units.");

    space(f, "above_creative");
    Divider(f, "<b>Creative Control</b>");
    Enumeration_knob(f, &_unit, UNITS, "world_scale", "world scale");
    Tooltip(f, "What one unit of depth means.");
    Float_knob(f, &_unit_mult, IRange(0, 2), "world_scale_multiplier", "*");
    ClearFlags(f, Knob::STARTLINE);
    Float_knob(f, &_front, IRange(0, 2), "front_multiplier", "Front Multiplier");
    Float_knob(f, &_back, IRange(0, 2), "back_multiplier", "Back Multiplier");

    Divider(f);
    BeginClosedGroup(f, "other", "Other");
    Float_knob(f, &_focus_range, IRange(0, 5), "focus_range", "Focus Region Size");
    Tooltip(f, "Depth around the focus plane that stays fully sharp, in depth units.");
    Float_knob(f, &_max_kernel, IRange(0, 1000), "max_kernelsize", "Maximum Kernel Size");
    Tooltip(f, "Largest width of the blur in pixels, as on Nuke's Bokeh node. Above 2000 it acts like 2000.");
    Float_knob(f, &_haperture, IRange(4, 70), "haperture", "Aperture Width");
    Tooltip(f, "Sensor width in millimetres. A camera on the cam input replaces this.");
    Enumeration_knob(f, &_lens_model, LENS_MODELS, "lens_model", "lens maths");
    Tooltip(f, "Blender Cycles measures the lens slightly differently. Pick it to match a Blender render.");
    EndGroup(f);

    // The empty label starts the text at the left edge, and the margin puts it under the word Other.
    Named_Text_knob(f, "credits", "",
                    "<div style='margin-left:21px'><font color='#808080'><b>openBokeh</b> by Tony Lyons<br>Built on <b>OpenDefocus</b> by olivebowl, "
                    "Gilles Vink and <b>apBokeh</b> by Adrian Pueyo</font></div>");
    Tooltip(f, "openBokeh by Tony Lyons.\n"
               "The engine is a changed version of OpenDefocus 0.4.1 by olivebowl, Gilles Vink and contributors, "
               "licence EUPL-1.2.\n"
               "The layout of this tab follows apBokeh by Adrian Pueyo and Tony Lyons.");

    Tab_knob(f, "Lens | Shape");
    Divider(f, "<b>Aperture</b>");
    Enumeration_knob(f, &_kernel, KERNELS, "aperture");
    Int_knob(f, &_blades, IRange(3, 16), "blades");
    Tooltip(f, "Number of blades, from 3 to 32.");
    Float_knob(f, &_blade_angle, IRange(-180, 180), "blade_angle", "angle");
    Float_knob(f, &_curvature, IRange(0, 1), "blade_curvature", "curvature");
    Tooltip(f, "0 gives straight blades and 1 a round lens, below 0 they bend inwards. Above 1 it acts like 1.");
    Float_knob(f, &_ring, IRange(0, 1), "ring");
    Tooltip(f, "Darkens the inside of the bladed aperture so the rim stands out. Values below 0 act like 0 and values above 1 like 1.");
    space(f, "space_aspect");
    Float_knob(f, &_aspect, IRange(0.5, 2), "aspect_ratio", "aspect ratio");
    Tooltip(f, "Width of the bokeh over its height, for disc and blades. Below 1 it gets narrower, above 1 flatter.");

    space(f, "space_edge");
    Divider(f, "<b>Edge of the Frame</b>");
    Float_knob(f, &_light_loss, IRange(0, 1), "light_loss", "edge light loss");
    Tooltip(f, "For cat's eye and barn doors. At 1 a light that they cut keeps its brightness and only changes its shape. At 0 "
               "it gets brighter the more is cut off. Only lights that are out of focus lose light: walls and what is in "
               "focus stay as they are, and so does the alpha. Below 0 it acts like 0 and above 1 like 1.");
    Float_knob(f, &_catseye, IRange(0, 1), "catseye", "cat's eye");
    Tooltip(f, "Cuts the bokeh to the shape of a cat's eye, more and more towards the edges of the frame. Past 2 it acts like 2.");
    space(f, "space_barndoors");
    Divider(f, "<b>Barn Doors</b>");
    Float_knob(f, &_barndoors, IRange(-1, 1), "barndoors", "barn doors");
    Tooltip(f, "Straight cuts across the bokeh, as from the flaps of a matte box. They grow towards the edges of the frame: at 1 "
               "they take half of a disc there. Above 0 the discs behind the focus lose their outer side, as from a matte box, "
               "and below 0 their inner side, as from the mirror box of a camera. In front of the focus it is the other way round. "
               "Past 2 it acts like 2.");
    BeginClosedGroup(f, "barndoor_sides", "Barn door sides");
    Float_knob(f, &_door_top, IRange(0, 1), "barndoors_top", "top");
    Tooltip(f, "How much of the barn doors the upper half of the frame gets. At 0 this side cuts nothing. "
               "Above 2 it acts like 2.");
    Float_knob(f, &_door_bottom, IRange(0, 1), "barndoors_bottom", "bottom");
    Tooltip(f, "The same for the lower half.");
    Float_knob(f, &_door_left, IRange(0, 1), "barndoors_left", "left");
    Tooltip(f, "The same for the left half.");
    Float_knob(f, &_door_right, IRange(0, 1), "barndoors_right", "right");
    Tooltip(f, "The same for the right half.");
    EndGroup(f);

    space(f, "space_astigmatism");
    Divider(f);
    Float_knob(f, &_astigmatism, IRange(-1, 1), "astigmatism");
    Tooltip(f, "Squeezes the bokeh into ovals, more and more towards the corners of the frame. Past 1 it acts like 1: beyond "
               "that the shapes would fold over themselves.");
    space(f, "space_field_curvature");
    Float_knob(f, &_field_curvature, IRange(-1, 1), "field_curvature", "field curvature");
    Tooltip(f, "Bends the focus plane with the distance from the centre of the picture, so that corners go soft while the "
               "middle stays sharp. Above 0 the corners focus closer than the middle, below 0 farther away: at 1 at half "
               "the distance, at -1 at twice the distance.");

    space(f, "space_coma");
    Divider(f, "<b>Coma</b>");
    Float_knob(f, &_coma, IRange(-1, 1), "coma");
    Tooltip(f, "Bends the bokeh out of shape, more and more towards the corners of the frame. Low values give an egg with a "
               "bright end. Above 0 it turns into a comet with its tail away from the centre, below 0 into a teardrop with "
               "its tip away from the centre. It grows with the blur, so what is in focus stays sharp.\n"
               "The lens is round with it: blades, ring, aspect ratio and filter pictures have no effect.\n"
               "Past 3 it acts like 3. The longer the comet, the lower the largest blur is held.");
    Float_knob(f, &_coma_wing, IRange(0, 1), "coma_wing", "coma wing");
    Tooltip(f, "Folds the comet into a bright wing with a long, faint tail. It needs a coma of about 0.5 or more. "
               "Above 1 it acts like 1.");
    Float_knob(f, &_coma_color, IRange(0, 1), "coma_color", "coma colour");
    Tooltip(f, "Fine green and red lines along the rims of the coma. At 0 there are none. Above 1 it acts like 1.");

    Tab_knob(f, "Lens | Aberrations");
    Divider(f, "<b>Highlights</b>");
    Bool_knob(f, &_export_highlights, "export_highlights", "Export Highlights-only layer");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Writes the blurred highlights to a layer of their own, to glow or diffuse them as you like. It holds all light "
               "above the boost threshold, also with Highlight Boost at 0, and lines up with the picture: things in front hide "
               "it in the same way. The picture itself stays as it is, so take the layer away from it before you add a changed "
               "one. Blurs the picture a second time. Needs red, green and blue in channels.");
    Channel_knob(f, _highlights, HIGHLIGHT_CHANNELS, "highlights", "");
    ClearFlags(f, Knob::STARTLINE);
    SetFlags(f, MENU_ONLY);
    Tooltip(f, "The layer that gets the highlights. It says none until the box is on, and then highlights, unless you pick another.");
    Float_knob(f, &_lens_bloom, IRange(0, 1), "lens_bloom", "Highlight Boost");
    Tooltip(f, "Makes highlights brighter before the blur, so that their bokeh stands out. As on Nuke's Bokeh node they "
               "gain more towards the edge of the picture, and nothing in its centre. To boost them everywhere, turn off "
               "more towards edges.");
    Bool_knob(f, &_towards_edges, "boost_towards_edges", "more towards edges");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "On: highlights gain more towards the edge of the picture, as on Nuke's Bokeh node.\n"
               "Off: they gain the same everywhere.\n"
               "The amount is the Highlight Boost slider.");
    Float_knob(f, &_boost_edges, IRange(0, 1), "boost_edges", "");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "How much of the boost the centre of the picture loses. At 1 it gets none, as on Nuke's Bokeh node. At 0 "
               "highlights gain the same everywhere.");
    Float_knob(f, &_boost_threshold, IRange(0, 4), "boost_threshold", "boost threshold");
    Tooltip(f, "Only light above this gets brighter, in each colour channel by itself. Nuke's Bokeh node uses 0.7. It also "
               "decides what the highlights layer holds.");

    space(f, "space_aberration");
    Divider(f, "<b>Aberration</b>");
    Float_knob(f, &_spherical, IRange(-1, 1), "spherical");
    Tooltip(f, "Moves light within the bokeh, between its middle and its rim. Past 1 it acts like 1.");
    space(f, "space_axial");
    Float_knob(f, &_axial, IRange(-1, 1), "axial");
    Tooltip(f, "Gives red, green and blue discs of different sizes, which colours the rims of the bokeh. Past 3 it acts like 3.");
    Enumeration_knob(f, &_axial_type, AXIAL_TYPES, "axial_type", "");
    ClearFlags(f, Knob::STARTLINE);
    space(f, "space_lateral");
    Float_knob(f, &_lateral, IRange(-1, 1), "lateral");
    Tooltip(f, "Colour fringes that grow from the centre to the corners. Above 0 red moves out and blue in, below 0 the "
               "other way round. At 1 they are widest, and past 1 it acts like 1.");
    Float_knob(f, &_lateral_smooth, IRange(0, 1), "lateral_smooth", "smooth");
    Tooltip(f, "How softly the colours of the lateral aberration run into each other. 0 gives three separate copies, 1 a "
               "full spectrum. The fringe keeps its length. Above 1 it acts like 1.");
    Float_knob(f, &_lateral_swirl, IRange(-90, 90), "lateral_swirl", "swirl");
    Tooltip(f, "Degrees that the fringes turn around the centre, against the clock. At 90 they run in circles.");
    Float_knob(f, &_lateral_protect, IRange(0, 1), "lateral_protect", "protect centre");
    Tooltip(f, "How far from the centre to the corner the picture stays free of lateral aberration. The corner keeps its "
               "fringe. Above 0.99 it acts like 0.99.");
    BeginClosedGroup(f, "lateral_colours", "Colours and centre");
    Float_knob(f, &_lateral_places[0], IRange(-2, 2), "lateral_red", "red");
    Tooltip(f, "Where red lands, in parts of the lateral aberration: 1 is outward by all of it, 0 stays, -1 is inward. "
               "Past 2 it acts like 2, and so do green and blue.");
    Float_knob(f, &_lateral_places[1], IRange(-2, 2), "lateral_green", "green");
    Tooltip(f, "Where green lands. At 0 it stays.");
    Float_knob(f, &_lateral_places[2], IRange(-2, 2), "lateral_blue", "blue");
    Tooltip(f, "Where blue lands. -1 is inward by all of the lateral aberration.");
    Bool_knob(f, &_own_centre, "lateral_own_centre", "own centre");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Lets the fringes run out from another point than the centre of the picture.");
    XY_knob(f, _lateral_centre, "lateral_centre", "centre");
    Tooltip(f, "It goes at most one and a half pictures away from the centre of the picture.");
    EndGroup(f);

    space(f, "space_alphas");
    Divider(f, "<b>Colour Alphas</b>");
    Bool_knob(f, &_per_channel_alpha, "calculate_multi_alpha", "calculate per-channel alpha");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Writes the alpha that belongs to red, green and blue to a layer while lateral or axial aberration is used. "
               "With it apChromaMerge, apChromaPremult and apChromaUnpremult handle the colour fringes cleanly. Needs red, "
               "green, blue and alpha in channels.\n"
               "Turn it on for apChromaMerge. A normal Merge only needs the single alpha.");
    Channel_knob(f, _chroma, CHROMA_CHANNELS, "chroma", "");
    ClearFlags(f, Knob::STARTLINE);
    SetFlags(f, MENU_ONLY);
    Tooltip(f, "The layer that gets the alphas per colour. The nodes of apChroma read the layer apChroma. Its fourth channel "
               "gets the normal alpha.");
    Bool_knob(f, &_single_alpha, "process_alpha", "process single alpha from");
    SetFlags(f, Knob::STARTLINE);
    Tooltip(f, "Turns the alphas of the three colours into the normal alpha, so that it covers the fringes and a normal Merge "
               "works.\n"
               "It only takes time while lateral or axial aberration is used. Off saves that, but then the normal alpha does "
               "not cover the colour fringes.");
    Enumeration_knob(f, &_alpha_mode, ALPHA_MODES, "alpha_mode", "");
    ClearFlags(f, Knob::STARTLINE);
    Tooltip(f, "The modes of Nuke's Saturation node. Rec 709 is the luminance.");

    // The old bloom and diffusion are out of sight and stay at 0.
    Float_knob(f, &_bloom, IRange(0, 1), "bloom", INVISIBLE);
    Float_knob(f, &_bloom_size, IRange(0, 1), "bloom_size", INVISIBLE);
    Float_knob(f, &_bloom_threshold, IRange(0, 4), "bloom_threshold", INVISIBLE);
    Float_knob(f, &_diffusion, IRange(0, 1), "diffusion", INVISIBLE);

    // Out of sight for now, but a script can still set them.
    // How much wider the lens sees than the format, as in apBokeh. The blur gets larger by as much.
    Float_knob(f, &_overscan, IRange(1, 1.5), "overscan", INVISIBLE);
    // Pixels to add on every side, for blur that goes past the edge of the picture. The edge is repeated there.
    Int_knob(f, &_add_pixels, "add_pixels", INVISIBLE);
  }

  int knob_changed(Knob *k) override {
    if (k->is("focal_point")) {
      pick_focus();
      return 1;
    }
    const bool shows = k == &Knob::showPanel;
    if (k->is("output") || shows) {
      knob("grid_lines")->visible(_output == GRID_VIEW);
      if (k->is("output"))
        return 1;
    }
    if (k->is("export_highlights") || k->is("highlights") || k->is("calculate_multi_alpha") || k->is("chroma") || shows) {
      // Nuke only calls this while the panel is open. Without it the node writes to the same layers, see pick_layer.
      if (_export_highlights && !pick_highlights())
        set_text(knob("highlights"), "highlights");
      if (_per_channel_alpha && !pick_chroma())
        set_text(knob("chroma"), "apChroma");
      if (!shows)
        return 1;
    }
    if (k->is("lateral_own_centre") || k->is("process_alpha") || shows) {
      knob("lateral_centre")->enable(_own_centre);
      knob("alpha_mode")->enable(_single_alpha);
      if (!shows)
        return 1;
    }
    if (k->is("mode") || k->is("expandDepth") || shows || k == &Knob::inputChange) {
      const bool uniform = is_uniform(), deep = node_input(DEEP) != nullptr;
      knob("size")->visible(uniform);
      for (const char *name : {"previewDepth", "grab_from_cam", "focal_length", "fstop", "aperture_plus", "aperture_less",
                               "focal_point", "focus_plane", "world_scale", "world_scale_multiplier", "front_multiplier",
                               "back_multiplier", "focus_range", "max_kernelsize", "haperture", "lens_model",
                               "field_curvature"})
        knob(name)->enable(!uniform);
      for (const char *name : {"depth_channel", "inverseZ", "premultiplied", "expandDepth"})
        knob(name)->enable(!deep && !uniform);
      knob("grow_depth_map")->enable(!deep && !uniform && _expand);
      knob("using_deep")->visible(deep);
      knob("boost_edges")->enable(_towards_edges);
      return 1;
    }
    if (k->is("boost_towards_edges")) {
      knob("boost_edges")->enable(_towards_edges);
      return 1;
    }
    return PlanarIop::knob_changed(k);
  }

protected:
  void _validate(bool for_real) override {
    copy_info();
    _deep_channels = Mask_None;
    if (DeepOp *deep = deep_op()) {
      deep->validate(for_real);
      const DeepInfo &info = deep->deepInfo();
      _deep_channels = info.channels();
      _deep_channels -= Mask_Deep;
      _deep_channels -= Mask_Z;
      Box box = info.box();
      ChannelSet channels = _deep_channels;
      if (node_input(IMAGE)) {
        box.merge(input0().info().box());
        channels += input0().channels();
      } else {
        info_.setFormats(info.formats());
        info_.first_frame(info.firstFrame());
        info_.last_frame(info.lastFrame());
        info_.black_outside(false); // An empty image input is black outside, and Nuke would trim the picture's edge.
      }
      info_.set(box);
      info_.channels(channels);
    }
    _inner = info_.box();
    if (const int added = int(std::lround(std::min(std::max(_add_pixels, 0), ADDED_MOST) * outputContext().scale_x()))) {
      Box box = _inner;
      box.expand(added);
      info_.set(box);
    }
    // Nuke copies the other channels from the image input, so with deep the node has to pass them on itself.
    ChannelSet written(deep_op() ? ChannelSet(info_.channels()) : _channels);
    find_fringes();
    find_highlights();
    ChannelSet layers(_chroma_channels);
    layers += _highlight_channels;
    if (!layers.empty()) {
      written += layers;
      ChannelSet channels(info_.channels());
      channels += layers;
      info_.channels(channels);
    }
    if (shows_grid()) {
      // Fills the format, whatever is connected. Nuke copies the other channels from the image input.
      written = Mask_RGBA;
      ChannelSet channels(info_.channels());
      channels += written;
      info_.channels(channels);
      info_.set(info_.format());
      info_.black_outside(false); // As above.
    }
    set_out_channels(written);

    const Box &box = info_.box();
    const Format &format = info_.format();
    OpenBokehParams p{};
    p.mode = is_uniform() ? 2 : 0;
    p.size = _size * 0.5f; // The engine takes a radius.
    p.depth_math = !deep_op() && _inverse_z && !grows(); // Deep holds distances, and so does a depth that was expanded.
    p.lens_model = _lens_model;
    p.quality = _quality;
    p.kernel = _kernel;
    p.output = shown() == OVERLAY_VIEW;
    p.use_gpu = _use_gpu;
    p.threads = int(std::max(Thread::numThreads, 1u));
    p.unit_mm = UNIT_MM[std::min(std::max(_unit, 0), 5)] * _unit_mult;
    p.focal_length = _focal_length;
    p.haperture = _haperture;
    if (auto *camera = dynamic_cast<CameraOp *>(Op::input(CAMERA))) {
      camera->validate(for_real);
      p.focal_length = float(camera->focalLength());
      p.haperture = float(camera->horizontalAperture());
    }
    p.haperture /= std::max(_overscan, 1e-3f);
    p.f_stop = _f_stop;
    p.focus = _focus;
    p.focus_range = _focus_range;
    p.max_size = is_uniform() ? p.size : _max_kernel * 0.5f;
    p.front_mult = _front;
    p.back_mult = _back;
    p.pixel_scale = float(outputContext().scale_x());
    p.pixel_aspect = float(format.pixel_aspect());
    p.format_w = float(format.width());
    p.format_h = float(format.height());
    // Image rows go to the renderer top down, starting at the corner of the bounding box.
    p.center_x = float(format.center_x() - box.x());
    p.center_y = float(box.t() - format.center_y());
    p.blades = _blades;
    p.blade_angle = _blade_angle;
    p.blade_curvature = _curvature;
    p.ring = _ring;
    p.aspect = _aspect;
    p.catseye = _catseye;
    p.barndoors = _barndoors;
    p.barndoors_top = _door_top;
    p.barndoors_bottom = _door_bottom;
    p.barndoors_left = _door_left;
    p.barndoors_right = _door_right;
    p.light_loss = _light_loss;
    p.alpha_channel = -1;
    p.axial = _axial;
    p.axial_type = _axial_type;
    p.spherical = _spherical;
    p.astigmatism = _astigmatism;
    p.coma = _coma;
    p.coma_wing = _coma_wing;
    p.coma_color = _coma_color;
    p.lateral = _lateral * LATERAL_AT_ONE;
    p.bloom = _bloom;
    p.bloom_size = _bloom_size;
    p.bloom_threshold = _bloom_threshold;
    p.diffusion = _diffusion;
    p.lateral_smooth = _lateral_smooth;
    p.lateral_swirl = _lateral_swirl;
    p.lateral_protect = _lateral_protect;
    p.lateral_own = 1;
    p.lateral_red = _lateral_places[0];
    p.lateral_green = _lateral_places[1];
    p.lateral_blue = _lateral_places[2];
    p.lateral_x = _own_centre ? _lateral_centre[0] - float(box.x()) : p.center_x;
    p.lateral_y = _own_centre ? float(box.t()) - _lateral_centre[1] : p.center_y;
    p.field_curvature = _field_curvature;
    _params = p;

    if (!shows_grid() && !is_uniform() && !deep_op() && !input0().channels().contains(_depth)) {
      error("The depth channel '%s' is not in the image input.", getName(_depth));
      return;
    }
    if (use_filter())
      input(FILTER)->validate(for_real);
    char message[512] = "";
    _padding = openbokeh_padding(&_params, message, sizeof(message));
    if (_padding < 0) {
      _padding = 0;
      error("%s", message);
    }
    if (is_view())
      _padding = 0; // Nothing is blurred.
  }

  void getRequests(const Box &box, const ChannelSet &channels, int count, RequestOutput &out) const override {
    ChannelSet wanted = taken(channels);
    if (shows_grid()) {
      // Reads no picture.
    } else if (DeepOp *deep = deep_op()) {
      out.request(deep, source_box(box), deep_request(wanted), count);
      wanted -= _deep_channels;
      if (!wanted.empty())
        out.request(const_cast<Iop *>(&input0()), intersection(source_box(box), input0().info().box()), wanted, count);
    } else {
      const Box source = source_box(box);
      out.request(const_cast<Iop *>(&input0()), intersection(source, _inner), wanted, count);
      if (!is_uniform()) {
        ChannelSet deciding(_depth);
        if (needs_alpha())
          deciding += Chan_Alpha;
        out.request(const_cast<Iop *>(&input0()), depth_box(source), deciding, count);
      }
    }
    if (use_filter())
      out.request(const_cast<Iop *>(input(FILTER)), input(FILTER)->info().box(), Mask_RGBA, count);
  }

  void renderStripe(ImagePlane &plane) override {
    const Box out = plane.bounds();
    const Box source = source_box(out);
    plane.makeWritable();
    if (shows_grid()) {
      draw_grid(plane);
      return;
    }
    if (source.w() <= 0 || source.h() <= 0) {
      for (const Channel z : plane.channels())
        plane.fillChannel(z, 0.0f);
      return;
    }

    const size_t pixels = size_t(source.w()) * size_t(source.h());
    const ChannelSet channels = taken(plane.channels());
    // The alphas per colour are only worked out when something that shows them is asked for.
    const bool splits_alpha = _has_fringes && channels.contains(Chan_Alpha) &&
                              (writes_chroma(plane.channels()) || (_single_alpha && plane.channels().contains(Chan_Alpha)));
    Floats depth, deep_color, tints;
    std::vector<Channel> deep_channels;
    Behind behind;
    Clear clear;
    ChannelSet flat_channels(channels);
    DeepOp *const deep = deep_op();
    if (deep) {
      for (const Channel z : channels)
        if (_deep_channels.contains(z))
          deep_channels.push_back(z);
      flat_channels -= _deep_channels;
      // Surfaces are told apart by what lies around them, so the picture is read without the pixels that were added.
      const Box known = has_added() ? intersection(source, _inner) : source;
      const bool added = known.w() < source.w() || known.h() < source.h();
      const size_t count = size_t(known.w()) * size_t(known.h());
      deep_color.resize(count * deep_channels.size());
      depth.resize(count);
      if (shown() == FOCUS_VIEW)
        tints.resize(count * 3);
      // Where everything gets the same blur there is nothing to split, and the focus view counts every surface by itself.
      const bool whole = is_uniform() || shown() == FOCUS_VIEW;
      if (!read_deep(*deep, known, channels, deep_channels, deep_color.data(), depth.data(), whole ? nullptr : &behind,
                     whole ? nullptr : &clear, tints.data()))
        return;
      take_out(clear, behind, deep_color.data(), depth.data(), deep_channels.size());
      unbend(known, depth, behind, clear);
      if (added) {
        repeat_edge(known, source, deep_color, deep_channels.size());
        repeat_edge(known, source, depth, 1);
        if (!tints.empty())
          repeat_edge(known, source, tints, 3);
        repeat_edge(known, source, behind, deep_channels.size());
        repeat_edge(known, source, clear, deep_channels.size());
      }
    }

    // With deep, the image input can be smaller than the source area, or not needed at all.
    const Box flat_box = intersection(source, input0().info().box());
    ImagePlane input_plane(flat_box, true, flat_channels);
    const bool has_flat = !flat_channels.empty() && flat_box.w() > 0 && flat_box.h() > 0;
    if (has_flat)
      input0().fetchPlane(input_plane);
    if (aborted())
      return;

    if (!deep) {
      depth.resize(pixels);
      if (is_uniform())
        std::fill_n(depth.data(), pixels, 0.0f);
      else if (!read_depth(source, depth.data()))
        return;
    }

    std::vector<float> filter;
    int filter_w = 0, filter_h = 0;
    if (!read_filter(filter, filter_w, filter_h))
      return;

    std::vector<Channel> render, pass;
    for (const Channel z : channels) {
      const bool drawn = !is_view() || (ChannelSet(Mask_RGBA).contains(z) && !(previews() && z == Chan_Alpha));
      (_channels.contains(z) && drawn ? render : pass).push_back(z);
    }
    for (Channel z : pass) {
      const auto found = std::find(deep_channels.begin(), deep_channels.end(), z);
      if (found != deep_channels.end())
        write_out(deep_color.data() + (found - deep_channels.begin()), int(deep_channels.size()), source, plane, z, out);
      else if (has_flat)
        copy_out(input_plane, z, plane, out, flat_box);
      else
        plane.fillChannel(z, 0.0f);
    }

    if (shown() == FOCUS_VIEW) {
      draw_focus(plane, render, source, depth.data(), tints);
      return;
    }
    if (is_view()) {
      draw_view(plane, render, source, depth.data(), filter.data(), filter_w, filter_h);
      return;
    }

    // Positions are counted from the top left corner of the image.
    const Box &full = info_.box();
    const int full_region[4] = {source.x() - full.x(), full.t() - source.t(), source.r() - full.x(),
                                full.t() - source.y()};
    const Box kept = intersection(out, source);
    if (kept.w() <= 0 || kept.h() <= 0)
      return;
    const int region[4] = {kept.x() - full.x(), full.t() - kept.t(), kept.r() - full.x(), full.t() - kept.y()};

    Floats image, clear_image, light, clear_light;
    std::vector<float> behind_color, clear_behind, behind_light, clear_behind_light;
    // The focus overlay fills the picture whatever is in it, so a second one would only be counted twice.
    const bool has_clear = !clear.pixel.empty() && shown() != OVERLAY_VIEW;
    for (size_t first = 0, size = 0; first < render.size(); first += size) {
      size = std::min(size_t(MAX_CHANNELS), render.size() - first);
      // The engine adds the clear surfaces, and takes a fourth channel for the alpha then.
      if (has_clear && size == 4 && render[first + 3] != Chan_Alpha)
        size = 3;
      const std::vector<Channel> group(render.begin() + first, render.begin() + first + size);
      const bool is_rgba = group == std::vector<Channel>{Chan_Red, Chan_Green, Chan_Blue, Chan_Alpha};
      const bool split_here = splits_alpha && is_rgba;
      // The engine writes the alphas per colour behind the picture.
      image.resize(pixels * group.size() * (split_here ? 2 : 1));
      if (!deep) {
        copy_in(input_plane, group, source, image.data());
      } else if (group == deep_channels && !split_here) {
        std::swap(image, deep_color); // Nothing else needs the colours of the deep then.
      } else {
        const size_t width = size_t(source.w());
        for_rows(source.h(), [&](int top, int bottom) {
          std::fill(&image[top * width * group.size()], &image[0] + bottom * width * group.size(), 0.0f);
          for (size_t c = 0; c < group.size(); ++c) {
            const auto found = std::find(deep_channels.begin(), deep_channels.end(), group[c]);
            if (found != deep_channels.end()) {
              const size_t from = size_t(found - deep_channels.begin()), step = deep_channels.size();
              for (size_t i = top * width; i < bottom * width; ++i)
                image[i * group.size() + c] = deep_color[i * step + from];
            } else if (has_flat) {
              const int number = input_plane.chanNo(group[c]);
              for (int y = std::max(flat_box.y(), source.t() - bottom); y < std::min(flat_box.t(), source.t() - top); ++y)
                for (int x = flat_box.x(); x < flat_box.r(); ++x)
                  image[(size_t(source.t() - 1 - y) * width + (x - source.x())) * group.size() + c] =
                      input_plane.at(x, y, number);
            }
          }
        });
      }
      if (deep) {
        // A channel that the deep doesn't have is the same in front and behind.
        const size_t step = deep_channels.size();
        behind_color.resize(behind.pixel.size() * group.size());
        for (size_t c = 0; c < group.size(); ++c) {
          const auto found = std::find(deep_channels.begin(), deep_channels.end(), group[c]);
          const size_t from = size_t(found - deep_channels.begin());
          for (size_t i = 0; i < behind.pixel.size(); ++i)
            behind_color[i * group.size() + c] = found != deep_channels.end()
                                                     ? behind.color[i * step + from]
                                                     : image[behind.pixel[i] * group.size() + c];
        }
      }
      const OpenBokehBehind surfaces{behind.pixel.data(), behind.depth.data(), behind.front_coverage.data(),
                                     behind_color.data(), behind.pixel.size()};
      const int count = int(group.size());
      if (has_clear) {
        // Light adds up, so the clear surfaces are blurred as a picture of their own and added.
        std::vector<int> from(group.size(), -1);
        for (size_t c = 0; c < group.size(); ++c) {
          const auto found = std::find(deep_channels.begin(), deep_channels.end(), group[c]);
          if (found != deep_channels.end())
            from[c] = int(found - deep_channels.begin());
        }
        clear_image.resize(pixels * group.size());
        const size_t row = size_t(source.w()) * group.size();
        for_rows(source.h(), [&](int top, int bottom) {
          std::fill(&clear_image[top * row], &clear_image[0] + bottom * row, 0.0f);
        });
        clear_behind.assign(clear.near_pixel.size() * group.size(), 0.0f);
        for (size_t i = 0; i < clear.pixel.size(); ++i) {
          const int near = clear.near_index[i];
          float *const to = near < 0 ? &clear_image[clear.pixel[i] * group.size()] : &clear_behind[size_t(near) * group.size()];
          // The engine wants the colour of a back as if nothing was in front.
          const float open = near < 0 ? 1.0f : 1.0f - clear.near_coverage[size_t(near)];
          for (size_t c = 0; c < group.size(); ++c)
            if (from[c] >= 0)
              to[c] = clear.color[i * deep_channels.size() + size_t(from[c])] / open;
        }
      }
      const OpenBokehBehind hidden{clear.near_pixel.data(), clear.near_behind.data(), clear.near_coverage.data(),
                                   clear_behind.data(), clear.near_pixel.size()};
      // Blurs the picture and its clear surfaces in place, both with the colours that are given. False when it did not finish.
      const auto blur = [&](const OpenBokehParams &params, float *main, const float *main_back, float *glass,
                            const float *glass_back) {
        OpenBokehBehind back = surfaces, glass_hidden = hidden;
        back.color = main_back;
        glass_hidden.color = glass_back;
        const OpenBokehPicture pictures[] = {{main, depth.empty() ? nullptr : depth.data(), deep ? &back : nullptr},
                                             {glass, clear.depth.data(), &glass_hidden}};
        char message[512] = "";
        const int status = openbokeh_render_pictures(
            &params, pictures, has_clear ? 2 : 1, count, full_region, region, filter.empty() ? nullptr : filter.data(),
            filter_w, filter_h, 4, op_aborted, static_cast<Op *>(this), message, sizeof(message));
        if (status > 1)
          error("%s", message);
        return status == 0;
      };
      const bool has_light = first == 0 && writes_highlights(plane.channels());
      if (has_light) {
        // The same picture with only its highlights left, and the same alpha, so that it is blurred and hidden in the same way.
        const size_t values = pixels * group.size();
        light.resize(values);
        std::copy_n(image.data(), values, light.data());
        behind_light = behind_color;
        add_boost(group, source, light.data(), behind.pixel, behind_light, true, 0.0f, 1.0f);
        if (has_clear) {
          clear_light.resize(values);
          std::copy_n(clear_image.data(), values, clear_light.data());
          clear_behind_light = clear_behind;
          add_boost(group, source, clear_light.data(), clear.near_pixel, clear_behind_light, false, 0.0f, 1.0f);
        }
      }
      if (_lens_bloom > 0.0f || shown() == BOOST_VIEW) {
        const float kept = shown() == BOOST_VIEW ? 0.0f : 1.0f;
        add_boost(group, source, image.data(), behind.pixel, behind_color, true, kept, 0.0f);
        if (has_clear)
          add_boost(group, source, clear_image.data(), clear.near_pixel, clear_behind, false, kept, 0.0f);
      }
      OpenBokehParams params = _params;
      params.color_alphas = split_here;
      const auto alpha = std::find(group.begin(), group.end(), Chan_Alpha);
      params.alpha_channel = alpha == group.end() ? -1 : int(alpha - group.begin());
      if (!blur(params, image.data(), behind_color.data(), clear_image.data(), clear_behind.data()))
        return;
      if (is_rgba && (split_here || writes_chroma(plane.channels())))
        write_alphas(image, split_here ? pixels * group.size() : 0, source, plane, out);
      write_sum(image, has_clear ? &clear_image : nullptr, source, plane, group, out);
      if (has_light) {
        params.color_alphas = 0;
        params.bloom = params.diffusion = 0.0f;
        if (!blur(params, light.data(), behind_light.data(), clear_light.data(), clear_behind_light.data()))
          return;
        write_highlights(light, image, has_clear ? &clear_light : nullptr, has_clear ? &clear_image : nullptr, group.size(),
                         source, plane, out);
      }
    }
  }

private:
  // Name of the GPU for the panel. Looked up once, when the first panel is made.
  static const char *gpu_name(bool wanted) {
    static char name[256] = "";
    if (wanted && !name[0] && !openbokeh_gpu_name(name, sizeof(name)))
      std::strcpy(name, "none, renders on the CPU");
    return name;
  }

  // Whether everything gets the same blur, whatever its distance.
  bool is_uniform() const { return _mode == 1; }

  static bool overlap(ChannelSet a, const ChannelSet &b) {
    a &= b;
    return !a.empty();
  }

  // Finds out whether the colours move apart, and which layer gets their alphas. The layer is also there on a frame where an
  // animated aberration is 0, or a merge that reads it would lose the picture there.
  void find_fringes() {
    _chroma_channels = Mask_None;
    _has_fringes = false;
    const ChannelSet &have = info_.channels();
    for (const Channel z : {Chan_Red, Chan_Green, Chan_Blue, Chan_Alpha})
      if (!_channels.contains(z) || !have.contains(z))
        return;
    if (is_view() || shown() == OVERLAY_VIEW)
      return;
    _has_fringes = _lateral != 0.0f || _axial != 0.0f;
    if (!_per_channel_alpha || !uses_fringes())
      return;
    pick_chroma();
    for (const Channel z : _chroma_layer)
      if (z > Chan_Alpha && z != _depth)
        _chroma_channels += z;
  }

  // Whether the colours move apart, on this frame or on another.
  bool uses_fringes() const { return _lateral != 0.0f || _axial != 0.0f || is_animated("lateral") || is_animated("axial"); }

  // Work out where the alphas per colour and the highlights go: to the layer that is picked, or else to one that is made here
  // and not before. They say whether one was picked.
  bool pick_chroma() { return pick_layer(_chroma, CHROMA_CHANNELS, "apChroma", _chroma_layer); }
  bool pick_highlights() { return pick_layer(_highlights, HIGHLIGHT_CHANNELS, "highlights", _highlight_layer); }

  static bool pick_layer(const Channel *picked, int count, const char *otherwise, Channel *layer) {
    std::copy_n(picked, count, layer);
    if (std::any_of(picked, picked + count, [](Channel z) { return z != Chan_Black; }))
      return true;
    const char *const colours[] = {".red", ".green", ".blue", ".alpha"};
    for (int i = 0; i < count; ++i)
      layer[i] = getChannel((std::string(otherwise) + colours[i]).c_str());
    return false;
  }

  // Finds out which layer gets the highlights.
  void find_highlights() {
    _highlight_channels = Mask_None;
    if (!_export_highlights || is_view() || shown() == OVERLAY_VIEW)
      return;
    for (const Channel z : {Chan_Red, Chan_Green, Chan_Blue})
      if (!_channels.contains(z) || !info_.channels().contains(z))
        return;
    pick_highlights();
    for (const Channel z : _highlight_layer)
      if (z > Chan_Alpha && z != _depth)
        _highlight_channels += z;
    _highlight_channels -= _chroma_channels; // Both in one layer would be neither.
  }

  bool writes_highlights(const ChannelSet &channels) const { return overlap(_highlight_channels, channels); }

  bool is_animated(const char *name) const {
#ifdef NODE
    return false;
#else
    const Knob *const found = knob(name);
    return found && (found->isAnimated() || found->hasExpression());
#endif
  }

  bool writes_chroma(const ChannelSet &channels) const { return overlap(_chroma_channels, channels); }

  // The channels that are needed to make `channels`: all four of the picture for the alphas per colour, and those that it has
  // for the highlights.
  ChannelSet taken(const ChannelSet &channels) const {
    ChannelSet all(channels);
    all -= _chroma_channels;
    all -= _highlight_channels;
    if (writes_highlights(channels)) {
      ChannelSet colours(Mask_RGBA);
      if (!_channels.contains(Chan_Alpha) || !info_.channels().contains(Chan_Alpha))
        colours -= ChannelSet(Chan_Alpha);
      all += colours;
    }
    if (writes_chroma(channels) || (_has_fringes && _single_alpha && channels.contains(Chan_Alpha)))
      all += Mask_RGBA;
    return all;
  }

  // Makes the single alpha of `image` from the alphas per colour, which start at `from`, and writes them to their layer. Without
  // them, at 0, every colour has the alpha of the picture.
  void write_alphas(Floats &image, size_t from, const Box &source, ImagePlane &to, const Box &out) const {
    const float *const share = ALPHA_SHARES[std::min(std::max(_alpha_mode, 0), ALPHA_MAXIMUM - 1)];
    int number[CHROMA_CHANNELS];
    for (int c = 0; c < CHROMA_CHANNELS; ++c) {
      const Channel z = _chroma_layer[c];
      number[c] = _chroma_channels.contains(z) && to.channels().contains(z) ? to.chanNo(z) : -1;
    }
    for_rows(out.h(), [&](int first, int last) {
      for (int y = out.y() + first; y < out.y() + last; ++y)
        for (int x = out.x(); x < out.r(); ++x) {
          float alphas[CHROMA_CHANNELS] = {};
          if (x >= source.x() && x < source.r() && y >= source.y() && y < source.t()) {
            const size_t i = index_in(source, x, y) * MAX_CHANNELS;
            float &alpha = image[i + 3];
            for (int c = 0; c < 3; ++c)
              alphas[c] = from ? image[from + i + c] : alpha;
            if (from && _single_alpha)
              alpha = _alpha_mode == ALPHA_MAXIMUM ? std::max({alphas[0], alphas[1], alphas[2]})
                                                   : share[0] * alphas[0] + share[1] * alphas[1] + share[2] * alphas[2];
            alphas[3] = alpha;
          }
          for (int c = 0; c < CHROMA_CHANNELS; ++c)
            if (number[c] >= 0)
              to.writableAt(x, y, number[c]) = alphas[c];
        }
    });
  }

  // Writes red, green and blue of the blurred highlights to their layer, with those of the clear surfaces added if there are any.
  // Without them the blurred picture is between nothing and the threshold everywhere, as before the blur. The engine tells
  // some edges apart by how bright they are, so it can blur the highlights alone a little differently: a bright rail left
  // white beads in the picture that its highlights were taken from.
  void write_highlights(const Floats &light, const Floats &image, const Floats *clear, const Floats *clear_image, size_t count,
                        const Box &source, ImagePlane &to, const Box &out) const {
    // The view of Highlight Boost and the old bloom and diffusion have another picture than the one with the highlights.
    const bool is_limited = shown() != BOOST_VIEW && _bloom <= 0.0f && _diffusion <= 0.0f;
    // What is left of the picture without the layer. Clear surfaces and what is behind them share one threshold.
    const float most = std::max(_boost_threshold, 0.0f);
    for (size_t c = 0; c < HIGHLIGHT_CHANNELS; ++c) {
      const Channel z = _highlight_layer[c];
      if (!_highlight_channels.contains(z) || !to.channels().contains(z))
        continue;
      const int number = to.chanNo(z);
      for_rows(out.h(), [&](int first, int last) {
        for (int y = out.y() + first; y < out.y() + last; ++y)
          for (int x = out.x(); x < out.r(); ++x) {
            float value = 0.0f;
            if (x >= source.x() && x < source.r() && y >= source.y() && y < source.t()) {
              const size_t i = index_in(source, x, y) * count + c;
              value = clear ? light[i] + (*clear)[i] : light[i];
              const float whole = clear ? image[i] + (*clear_image)[i] : image[i];
              if (is_limited)
                value = std::min(std::max(value, whole - most), std::max(whole, 0.0f));
            }
            to.writableAt(x, y, number) = value;
          }
      });
    }
  }

  // Reads the aperture on the filter input, if it is used. Returns false when stopped.
  bool read_filter(std::vector<float> &filter, int &filter_w, int &filter_h) {
    if (!use_filter())
      return true;
    const Box box = input(FILTER)->info().box();
    ImagePlane filter_plane(box, true, Mask_RGBA);
    input(FILTER)->fetchPlane(filter_plane);
    if (aborted())
      return false;
    filter_w = box.w();
    filter_h = box.h();
    filter.resize(size_t(filter_w) * size_t(filter_h) * 4);
    copy_in(filter_plane, {Chan_Red, Chan_Green, Chan_Blue, Chan_Alpha}, box, filter.data());
    return true;
  }

  bool use_filter() const { return _kernel == 2 && node_input(FILTER) != nullptr; }

  static Box intersection(Box a, const Box &b) {
    a.intersect(b);
    return a;
  }

  Box source_box(const Box &box) const {
    Box source = box;
    source.expand(_padding);
    source.intersect(info_.box());
    // Pixels that were added around the picture repeat its edge, so that has to be there. With deep, how the edge is split
    // depends on what lies around it.
    if (has_added() && source.w() > 0 && source.h() > 0) {
      const int reach = deep_op() ? std::max(NARROW_REACH, EDGE_REACH) : 0;
      const auto x = [&](int at) { return std::min(std::max(at, _inner.x()), _inner.r() - 1); };
      const auto y = [&](int at) { return std::min(std::max(at, _inner.y()), _inner.t() - 1); };
      const int left = source.r() > _inner.r() ? _inner.r() - 1 - reach : source.r() - 1;
      const int bottom = source.t() > _inner.t() ? _inner.t() - 1 - reach : source.t() - 1;
      const int right = source.x() < _inner.x() ? _inner.x() + reach : source.x();
      const int top = source.y() < _inner.y() ? _inner.y() + reach : source.y();
      source.merge(Box(x(std::min(source.x(), left)), y(std::min(source.y(), bottom)), x(std::max(source.r() - 1, right)) + 1,
                       y(std::max(source.t() - 1, top)) + 1));
    }
    return source;
  }

  // Whether pixels are added around a picture that is not empty.
  bool has_added() const { return _add_pixels > 0 && _inner.w() > 0 && _inner.h() > 0; }

  // What is drawn. The preview of the depth comes before the choice of output.
  bool previews() const { return _preview && !is_uniform(); }
  int shown() const { return previews() ? -1 : _output; }
  // Whether something is drawn that is not a blurred picture.
  bool is_view() const {
    return previews() || _output == SHAPE_VIEW || _output == FOCUS_VIEW || _output == DISTANCE_VIEW || _output == MATTE_VIEW || shows_grid();
  }
  bool shows_grid() const { return shown() == DOTS_VIEW || shown() == GRID_VIEW; }

  // Whether the depth of the image input is expanded, and whether it needs the alpha.
  bool grows() const { return _expand && _grow > 0.0f && has_alpha(); }
  bool needs_alpha() const { return grows() || (_premultiplied && has_alpha()); }
  bool has_alpha() const { return !deep_op() && input0().channels().contains(Chan_Alpha); }
  float grow_size() const { return std::min(_grow, GROW_MOST) * _params.pixel_scale; }

  // The part of the image input that decides on the depth in `source`.
  Box depth_box(Box source) const {
    if (grows())
      source.expand(int(std::ceil(grow_size() * GROW_REACH)));
    return intersection(source, _inner);
  }

  // Reads the depth of the image input, with the top row first. Returns false when stopped.
  bool read_depth(const Box &source, float *depth) {
    const Box box = depth_box(source);
    if (box.w() <= 0 || box.h() <= 0)
      return false;
    ImagePlane depth_plane(box, true, ChannelSet(_depth));
    input0().fetchPlane(depth_plane);
    if (aborted())
      return false;
    if (!needs_alpha()) {
      copy_in(depth_plane, {_depth}, source, depth);
      return true;
    }
    ImagePlane alpha_plane(box, true, ChannelSet(Chan_Alpha));
    input0().fetchPlane(alpha_plane);
    if (aborted())
      return false;
    const Box area = grows() ? box : source;
    const size_t width = size_t(area.w());
    Floats values, alpha;
    values.resize(width * area.h());
    alpha.resize(values.size());
    copy_in(depth_plane, {_depth}, area, values.data());
    copy_in(alpha_plane, {Chan_Alpha}, area, alpha.data());
    if (_premultiplied)
      for (size_t i = 0; i < values.size(); ++i)
        values[i] = unpremultiplied(values[i], alpha[i]);
    if (!grows()) {
      std::copy_n(values.data(), values.size(), depth);
      return true;
    }
    if (_inverse_z)
      for (size_t i = 0; i < values.size(); ++i)
        values[i] = openbokeh_distance(values[i], 1);
    grow_depth(area, values, alpha);
    for (int y = source.t() - 1; y >= source.y(); --y)
      for (int x = source.x(); x < source.r(); ++x)
        *depth++ = values[index_in(area, std::min(std::max(x, area.x()), area.r() - 1),
                                   std::min(std::max(y, area.y()), area.t() - 1))];
    return !aborted();
  }

  static float unpremultiplied(float depth, float alpha) { return alpha > 1e-6f ? depth / alpha : depth; }

  // Carries the distances on past the edge of the alpha: a blur that counts each pixel by its alpha, and gives way to
  // the distance itself where the alpha is full.
  static void grow_distance_row(const std::vector<float> &weight, const float *from, float *to, int width) {
    const int reach = int(weight.size()) - 1;
    for (int x = 0; x < width; ++x) {
      float sum = 0.0f;
      for (int u = std::max(x - reach, 0); u <= std::min(x + reach, width - 1); ++u)
        sum += weight[size_t(std::abs(u - x))] * from[u];
      to[x] = sum;
    }
  }

  void grow_depth(const Box &area, Floats &values, const Floats &alpha) const {
    const int width = area.w(), height = area.h();
    const float sigma = std::max(grow_size() * GROW_SIGMA, 1e-3f);
    std::vector<float> weight(size_t(std::ceil(grow_size() * GROW_REACH)) + 1);
    for (size_t i = 0; i < weight.size(); ++i)
      weight[i] = std::exp(-0.5f * float(i * i) / (sigma * sigma));
    const int reach = int(weight.size()) - 1;
    Floats light, cover;
    light.resize(values.size());
    cover.resize(values.size());
    for_rows(height, [&](int top, int bottom) {
      std::vector<float> counted(size_t(width) * 2);
      for (int y = top; y < bottom; ++y) {
        const size_t row = size_t(y) * width;
        for (int x = 0; x < width; ++x) {
          const bool known = values[row + x] > 0.0f && std::isfinite(values[row + x]);
          counted[x] = known ? std::min(std::max(alpha[row + x], 0.0f), 1.0f) : 0.0f;
          counted[width + x] = known ? counted[x] * values[row + x] : 0.0f;
        }
        grow_distance_row(weight, counted.data(), &cover[row], width);
        grow_distance_row(weight, counted.data() + width, &light[row], width);
      }
    });
    for_rows(height, [&](int top, int bottom) {
      std::vector<float> sum(size_t(width) * 2);
      for (int y = top; y < bottom; ++y) {
        std::fill(sum.begin(), sum.end(), 0.0f);
        for (int v = std::max(y - reach, 0); v <= std::min(y + reach, height - 1); ++v) {
          const float share = weight[size_t(std::abs(v - y))];
          const float *const covers = &cover[size_t(v) * width], *const lights = &light[size_t(v) * width];
          for (int x = 0; x < width; ++x) {
            sum[x] += share * covers[x];
            sum[width + x] += share * lights[x];
          }
        }
        for (int x = 0; x < width; ++x) {
          float &value = values[size_t(y) * width + x];
          if (sum[x] <= 1e-12f)
            continue;
          const float keep = std::pow(std::min(std::max(alpha[size_t(y) * width + x], 0.0f), 1.0f), GROW_KEEP);
          const float carried = sum[width + x] / sum[x];
          // An infinite distance would not become 0 in the sum.
          value = keep > 0.0f ? value * keep + carried * (1.0f - keep) : carried;
        }
      }
    });
  }

  // Place of a pixel in a packed buffer with the top row first.
  static size_t index_in(const Box &box, int x, int y) { return size_t(box.t() - 1 - y) * box.w() + (x - box.x()); }

  // Makes a packed buffer of the part `known` of the picture as large as `source`, and repeats its edge in what is added.
  static void repeat_edge(const Box &known, const Box &source, Floats &data, size_t channels) {
    Floats all;
    all.resize(size_t(source.w()) * size_t(source.h()) * channels);
    for_rows(source.h(), [&](int first, int last) {
      float *to = all.data() + size_t(first) * source.w() * channels;
      for (int y = source.t() - 1 - first; y > source.t() - 1 - last; --y)
        for (int x = source.x(); x < source.r(); ++x, to += channels) {
          const int u = std::min(std::max(x, known.x()), known.r() - 1), v = std::min(std::max(y, known.y()), known.t() - 1);
          std::copy_n(data.data() + index_in(known, u, v) * channels, channels, to);
        }
    });
    std::swap(data, all);
  }

  // The same for a list of pixels in the order of the picture. Returns which old entry each of the new ones repeats.
  static std::vector<size_t> repeat_edge(const Box &known, const Box &source, std::vector<uint32_t> &pixel) {
    std::vector<uint32_t> all;
    std::vector<size_t> from;
    const uint32_t width = uint32_t(known.w());
    for (int y = source.t() - 1; y >= source.y(); --y) {
      const uint32_t row = uint32_t(index_in(known, known.x(), std::min(std::max(y, known.y()), known.t() - 1)));
      for (auto at = std::lower_bound(pixel.begin(), pixel.end(), row); at != pixel.end() && *at < row + width; ++at) {
        const int x = known.x() + int(*at - row);
        const int last = x == known.r() - 1 ? source.r() - 1 : x;
        for (int to = x == known.x() ? source.x() : x; to <= last; ++to) {
          all.push_back(uint32_t(index_in(source, to, y)));
          from.push_back(size_t(at - pixel.begin()));
        }
      }
    }
    pixel = std::move(all);
    return from;
  }

  // Puts the entries `from` of a list in the place of its own.
  template <class T> static void pick(std::vector<T> &list, const std::vector<size_t> &from, size_t channels = 1) {
    std::vector<T> all;
    all.reserve(from.size() * channels);
    for (const size_t i : from)
      all.insert(all.end(), list.begin() + i * channels, list.begin() + (i + 1) * channels);
    list = std::move(all);
  }

  // Draws the grid of dots and lines that the lens is tried on.
  void draw_grid(ImagePlane &plane) {
    std::vector<float> filter;
    int filter_w = 0, filter_h = 0;
    if (!read_filter(filter, filter_w, filter_h))
      return;
    const Box out = plane.bounds(), &full = info_.box();
    const Box area = intersection(out, full);
    for (const Channel z : plane.channels())
      if (area.w() <= 0 || area.h() <= 0 || !ChannelSet(Mask_RGBA).contains(z))
        plane.fillChannel(z, 0.0f);
    if (area.w() <= 0 || area.h() <= 0)
      return;
    const float seen = is_uniform() ? 1.0f : _overscan;
    const OpenBokehGrid grid{shown() == DOTS_VIEW,
                             _grid_lines,
                             std::max(_lens_bloom, 0.0f),
                             _towards_edges ? std::min(std::max(_boost_edges, 0.0f), 1.0f) : 0.0f,
                             std::max(_boost_threshold, 0.0f),
                             2.0f / (_params.format_w * seen),
                             2.0f / (_params.format_h * seen)};
    const int region[4] = {area.x() - full.x(), full.t() - area.t(), area.r() - full.x(), full.t() - area.y()};
    Floats image;
    image.resize(size_t(area.w()) * size_t(area.h()) * MAX_CHANNELS);
    char message[512] = "";
    if (openbokeh_dot_grid(&_params, &grid, image.data(), region, filter.empty() ? nullptr : filter.data(), filter_w, filter_h,
                           4, message, sizeof(message))) {
      error("%s", message);
      return;
    }
    for (const Channel z : plane.channels())
      if (ChannelSet(Mask_RGBA).contains(z))
        write_out(image.data() + (z - Chan_Red), MAX_CHANNELS, area, plane, z, out);
  }

  // Light above the threshold gets brighter. At the full `_boost_edges` it is the bloom of Nuke's Bokeh node, which grows
  // with the square of the distance from the centre of the picture, up to the middle of its sides, and at 0 it is the same
  // everywhere. A back gets as much brighter as its whole pixel with `whole`, so that the front can still be told from the two.
  // With `kept` 0 only the added light is left, for the view of it, and with `more` 1 as well all light above the threshold.
  void add_boost(const std::vector<Channel> &group, const Box &source, float *image, const std::vector<uint32_t> &pixels,
                 std::vector<float> &back, bool whole, float kept, float more) const {
    const size_t count = group.size(), width = size_t(source.w());
    const float seen = is_uniform() ? 1.0f : _overscan;
    const float wide = 2.0f / (_params.format_w * seen), tall = 2.0f / (_params.format_h * seen);
    const float left = float(source.x() - info_.box().x()) - _params.center_x;
    const float top = float(info_.box().t() - source.t()) + 1.0f - _params.center_y; // Rows count from the top here.
    const float edges = _towards_edges ? std::min(std::max(_boost_edges, 0.0f), 1.0f) : 0.0f;
    const float least = std::max(_boost_threshold, 0.0f);
    const auto share = [&](size_t pixel) {
      const float x = (left + float(pixel % width)) * wide, y = (top + float(pixel / width)) * tall;
      return more + _lens_bloom * ((1.0f - edges) + edges * std::min(x * x + y * y, 1.0f));
    };
    // How much brighter a value gets, as part of itself.
    const auto gain = [least](float value, float share) {
      return value > least ? std::isfinite(value) ? share * (value - least) / value : share : 0.0f;
    };
    for (size_t i = 0; i < pixels.size(); ++i)
      for (size_t c = 0; c < count; ++c)
        if (group[c] != Chan_Alpha) {
          float &value = back[i * count + c];
          value *= kept + gain(whole ? image[pixels[i] * count + c] : value, share(pixels[i]));
        }
    for_rows(source.h(), [&](int first, int last) {
      for (size_t pixel = first * width; pixel < last * width; ++pixel) {
        const float here = share(pixel);
        for (size_t c = 0; c < count; ++c)
          if (group[c] != Chan_Alpha)
            image[pixel * count + c] *= kept + gain(image[pixel * count + c], here);
      }
    });
  }

  // How many times closer than in the centre of the picture the focus is in a pixel. `Bend` in lib.rs works out the same.
  float bend_at(int x, int y) const {
    if (_params.field_curvature == 0.0f || _params.mode == 2)
      return 1.0f;
    const float aspect = _params.pixel_aspect;
    const float wide = _params.format_w * aspect, tall = _params.format_h;
    const float corner = 0.25f * (wide * wide + tall * tall);
    if (!(corner > 0.0f))
      return 1.0f;
    const float u = (float(x - info_.box().x()) + 0.5f - _params.center_x) * aspect;
    const float v = float(info_.box().t() - 1 - y) + 0.5f - _params.center_y; // Rows count from the top here.
    const float bent = _params.field_curvature * std::min((u * u + v * v) / corner, 1.0f);
    return bent < 0.0f ? 1.0f / (1.0f - bent) : 1.0f + bent;
  }

  // Counts a blur that covers `part` of a pixel in `to`: as red in front of the focus, green in it or blue behind it. `radius` is
  // above 0 in front, as the engine has it.
  void add_tint(float radius, float part, float *to) const {
    const float wide = std::fabs(radius) * 2.0f / std::max(_params.format_w, 1.0f);
    to[wide <= FOCUS_WIDEST ? 1 : radius > 0.0f ? 0 : 2] += part;
  }

  // Draws where the focus is: every pixel is red, green or blue, and black where there is nothing. With deep, `tints` has how much
  // of a pixel the surfaces in front of the focus, in it and behind it cover, each as far as it shows. The most counts.
  void draw_focus(ImagePlane &plane, const std::vector<Channel> &channels, const Box &source, const float *depth, Floats &tints) {
    const size_t pixels = size_t(source.w()) * source.h();
    if (tints.empty()) {
      std::vector<uint32_t> places(pixels);
      std::iota(places.begin(), places.end(), 0u);
      tints.resize(pixels * 3);
      std::fill_n(tints.data(), pixels * 3, 0.0f);
      add_tints(source, places, std::vector<float>(depth, depth + pixels), std::vector<float>(pixels, 1.0f), tints.data());
    }
    const Box &out = plane.bounds();
    for (const Channel z : channels) {
      const int number = plane.chanNo(z);
      for (int y = out.y(); number >= 0 && y < out.t(); ++y)
        for (int x = out.x(); x < out.r(); ++x) {
          float value = 0.0f;
          if (z <= Chan_Blue && x >= source.x() && x < source.r() && y >= source.y() && y < source.t()) {
            const float *const parts = tints.data() + index_in(source, x, y) * 3;
            const float *const most = std::max_element(parts, parts + 3);
            value = *most > 0.0f && most - parts == z - Chan_Red ? 1.0f : 0.0f;
          }
          plane.writableAt(x, y, number) = value;
        }
    }
  }

  // Adds the colours of surfaces at the distances `at`, each of which covers `shown` of the pixel `places`.
  void add_tints(const Box &box, const std::vector<uint32_t> &places, std::vector<float> at, const std::vector<float> &shown,
                 float *tints) const {
    if (at.empty())
      return;
    // As in `draw_view`: where the focus is bent, the distances are moved and the blur grows with the bend.
    const bool bends = _params.field_curvature != 0.0f;
    const auto bend = [&](size_t i) { return bends ? bend_at(box.x() + int(places[i] % uint32_t(box.w())), box.t() - 1 - int(places[i] / uint32_t(box.w()))) : 1.0f; };
    for (size_t i = 0; bends && i < at.size(); ++i)
      at[i] = _params.depth_math ? at[i] / bend(i) : at[i] * bend(i);
    std::vector<float> radius(at.size());
    if (!openbokeh_radii(&_params, at.data(), at.size(), radius.data()))
      return;
    for (size_t i = 0; i < at.size(); ++i)
      add_tint(radius[i] * bend(i), shown[i], tints + size_t(places[i]) * 3);
  }

  // Draws the depth, the size of the blur, the parts in front and behind, or the aperture.
  void draw_view(ImagePlane &plane, const std::vector<Channel> &channels, const Box &source, const float *depth,
                 const float *filter, int filter_w, int filter_h) {
    if (channels.empty())
      return;
    const Box out = plane.bounds();
    if (shown() == SHAPE_VIEW) {
      const Format &format = info_.format();
      const int size = std::max(std::min(format.width(), format.height()), 1);
      Floats shape;
      if (!filter_w) {
        shape.resize(size_t(size) * size * 4);
        if (_kernel == 2 || !openbokeh_filter_shape(&_params, shape.data(), size)) {
          error("%s", _kernel == 2 ? "connect an image to the filter input, or pick another aperture" : "The aperture cannot be drawn.");
          return;
        }
        filter = shape.data();
        filter_w = filter_h = size;
      }
      const int left = format.x() + (format.width() - size) / 2, top = format.t() - (format.height() - size) / 2;
      const float step = float(std::max(filter_w, filter_h)) / float(size);
      for (Channel z : channels)
        for (int y = out.y(); y < out.t(); ++y)
          for (int x = out.x(); x < out.r(); ++x) {
            const int u = int(std::floor((x - left + 0.5f) * step - 0.5f * float(std::max(filter_h - filter_w, 0))));
            const int v = int(std::floor((top - y - 0.5f) * step - 0.5f * float(std::max(filter_w - filter_h, 0))));
            const bool inside = u >= 0 && v >= 0 && u < filter_w && v < filter_h;
            plane.writableAt(x, y, plane.chanNo(z)) =
                inside ? filter[(size_t(v) * filter_w + u) * 4 + size_t(z - Chan_Red)] : 0.0f;
          }
      return;
    }
    Floats radius;
    const size_t pixels = size_t(source.w()) * source.h();
    radius.resize(pixels);
    // As on Nuke's Bokeh node, the values go above 1 where the blur would be larger than the largest one.
    OpenBokehParams unlimited = _params;
    unlimited.max_size = 1e6f;
    const bool bends = !previews() && _params.field_curvature != 0.0f;
    Floats moved;
    if (bends) {
      moved.resize(pixels);
      for (size_t i = 0; i < pixels; ++i) {
        const float bend = bend_at(source.x() + int(i % size_t(source.w())), source.t() - 1 - int(i / size_t(source.w())));
        moved[i] = _params.depth_math ? depth[i] / bend : depth[i] * bend;
      }
    }
    if (!previews() && !openbokeh_radii(&unlimited, bends ? moved.data() : depth, pixels, radius.data()))
      return;
    const float largest = std::max(_params.max_size * _params.pixel_scale * _params.pixel_aspect, 1e-6f);
    for (Channel z : channels)
      for (int y = out.y(); y < out.t(); ++y)
        for (int x = out.x(); x < out.r(); ++x) {
          float value = 0.0f;
          if (x >= source.x() && x < source.r() && y >= source.y() && y < source.t()) {
            const size_t i = index_in(source, x, y);
            const float blur = bends ? radius[i] * bend_at(x, y) : radius[i];
            if (previews())
              value = openbokeh_distance(depth[i], _params.depth_math);
            else if (shown() == MATTE_VIEW)
              value = z == Chan_Green ? float(blur > 0.0f) : z == Chan_Blue ? float(blur <= 0.0f) : 0.0f;
            else
              value = z == Chan_Red ? float(blur == 0.0f)
                      : z == Chan_Green ? std::max(blur, 0.0f) / largest
                      : z == Chan_Blue ? std::max(-blur, 0.0f) / largest : 0.0f;
          }
          plane.writableAt(x, y, plane.chanNo(z)) = value;
        }
  }

  // An empty row in the panel. Nuke leaves it out without a name.
  static void space(Knob_Callback f, const char *name) { Named_Text_knob(f, name, " ", " "); }

  DeepOp *deep_op() const { return dynamic_cast<DeepOp *>(Op::input(DEEP)); }

  // Deep channels needed to flatten `channels` and find the front surface.
  ChannelSet deep_request(const ChannelSet &channels) const {
    ChannelSet wanted(channels);
    wanted &= _deep_channels;
    wanted += Chan_Alpha;
    wanted += Mask_Deep;
    return wanted;
  }

  // The back of the pixels that hold two surfaces with a different blur, one in front of the other. See OpenBokehBehind.
  struct Behind {
    std::vector<uint32_t> pixel;
    std::vector<float> depth, front_coverage, color;

    void add(const Behind &other) {
      pixel.insert(pixel.end(), other.pixel.begin(), other.pixel.end());
      depth.insert(depth.end(), other.depth.begin(), other.depth.end());
      front_coverage.insert(front_coverage.end(), other.front_coverage.begin(), other.front_coverage.end());
      color.insert(color.end(), other.color.begin(), other.color.end());
    }
  };

  // Pixels that are only split when their front is narrow, and the distance of that front.
  struct Close {
    Behind behind;
    std::vector<float> front;

    void add(const Close &other) {
      behind.add(other.behind);
      front.insert(front.end(), other.front.begin(), other.front.end());
    }
  };

  // Clear surfaces behind the focus, such as glass, that have something with another blur behind them.
  struct Clear {
    std::vector<uint32_t> pixel;
    // Light and opacity of the surface as seen through what is in front of it, its distance, and the distance of what
    // lies behind it, 0 for nothing.
    std::vector<float> color, at, rest;
    // Position of each pixel in the lists of pixels with something in front of the focus, or -1.
    std::vector<int> near_index;
    // Whether the surface looks solid there and is clear only if it is clear in the pixels around, see `take_out`.
    std::vector<char> looks_solid;
    std::vector<uint32_t> near_pixel;
    std::vector<float> near_coverage, near_behind;
    // Per pixel, the blur of the surface that covers most of it as part of the largest blur, or -1 without one.
    Floats solid;
    int width = 0;
    // Distance per pixel in the picture of the clear surfaces.
    Floats depth;

    void add(const Clear &other) {
      const int start = int(near_pixel.size());
      pixel.insert(pixel.end(), other.pixel.begin(), other.pixel.end());
      color.insert(color.end(), other.color.begin(), other.color.end());
      at.insert(at.end(), other.at.begin(), other.at.end());
      rest.insert(rest.end(), other.rest.begin(), other.rest.end());
      looks_solid.insert(looks_solid.end(), other.looks_solid.begin(), other.looks_solid.end());
      for (const int index : other.near_index)
        near_index.push_back(index < 0 ? -1 : index + start);
      near_pixel.insert(near_pixel.end(), other.near_pixel.begin(), other.near_pixel.end());
      near_coverage.insert(near_coverage.end(), other.near_coverage.begin(), other.near_coverage.end());
      near_behind.insert(near_behind.end(), other.near_behind.begin(), other.near_behind.end());
    }
  };

  // Deep samples are read as if the focus was flat and they were moved instead, so that each pixel is split by its own
  // focus. This moves them back: the engine bends the focus itself.
  void unbend(const Box &box, Floats &depth, Behind &behind, Clear &clear) const {
    if (_params.field_curvature == 0.0f)
      return;
    const uint32_t width = uint32_t(box.w());
    const auto bend = [&](uint32_t pixel) { return bend_at(box.x() + int(pixel % width), box.t() - 1 - int(pixel / width)); };
    for_rows(box.h(), [&](int first, int last) {
      for (uint32_t i = uint32_t(first) * width; i < uint32_t(last) * width; ++i) {
        depth[i] /= bend(i);
        if (!clear.depth.empty())
          clear.depth[i] /= bend(i);
      }
    });
    for (size_t i = 0; i < behind.pixel.size(); ++i)
      behind.depth[i] /= bend(behind.pixel[i]);
    for (size_t i = 0; i < clear.near_pixel.size(); ++i)
      clear.near_behind[i] /= bend(clear.near_pixel[i]);
  }

  static void repeat_edge(const Box &known, const Box &source, Behind &behind, size_t channels) {
    const std::vector<size_t> from = repeat_edge(known, source, behind.pixel);
    pick(behind.depth, from);
    pick(behind.front_coverage, from);
    pick(behind.color, from, channels);
  }

  // After `take_out`, which is the last to need what else is in `clear`.
  static void repeat_edge(const Box &known, const Box &source, Clear &clear, size_t channels) {
    if (clear.pixel.empty())
      return;
    const std::vector<size_t> near = repeat_edge(known, source, clear.near_pixel);
    pick(clear.near_coverage, near);
    pick(clear.near_behind, near);
    const std::vector<size_t> from = repeat_edge(known, source, clear.pixel);
    pick(clear.color, from, channels);
    pick(clear.near_index, from);
    // Both lists follow the pixels in the same order.
    size_t next = 0;
    for (size_t i = 0; i < from.size(); ++i) {
      while (next < clear.near_pixel.size() && clear.near_pixel[next] < clear.pixel[i])
        ++next;
      if (clear.near_index[i] >= 0)
        clear.near_index[i] = int(next);
    }
    repeat_edge(known, source, clear.depth, 1);
  }

  // Focal length in units of depth, or 0 where the size of the blur is set by hand.
  float focal_distance() const { return _params.mode ? 0.0f : _params.focal_length / std::max(_params.unit_mm, 1e-6f); }

  // The distances between which everything is sharp, as in `Lens` in lib.rs.
  float sharp_from() const {
    const float from = _params.focus - std::max(_params.focus_range * 0.5f, 0.0f);
    return std::min(std::max({from, focal_distance() * 1.01f, _params.focus * 1e-3f}), _params.focus);
  }
  float sharp_to() const { return _params.focus + std::max(_params.focus_range * 0.5f, 0.0f); }

  // How many times as much the multipliers blur what lies in front of the focus as what lies behind it.
  float front_times() const {
    const float front = std::max(_params.front_mult, 0.0f), back = std::max(_params.back_mult, 0.0f);
    return front == back ? 1.0f : front / std::max(back, 1e-6f);
  }

  // Blur at a distance behind the focus as part of the largest blur, which is the one at infinity.
  float blur_share(float at) const { return at > 0.0f ? std::max(1.0f - sharp_to() / at, 0.0f) : 1.0f; }

  // The same in front of the focus, where it can be more than 1. A focus range is a lens that is focused on its near end
  // for what lies in front of it, and on its far end for what lies behind, and the closer focus blurs more. A back
  // multiplier makes the largest blur itself smaller or larger, so here only its ratio to the front one counts.
  float near_share(float at) const {
    if (at <= 0.0f)
      return 0.0f;
    const float from = sharp_from(), focal = _params.lens_model == 1 ? 0.0f : focal_distance();
    const float more = _params.mode ? 1.0f : (sharp_to() - focal) / (from - focal);
    return std::max((from / at - 1.0f) * more * front_times(), 0.0f);
  }

  // Whether the front of `pixel`, at `front`, ends within a few pixels on both sides in some direction. `back` is the
  // distance of what lies behind it.
  bool is_narrow(const float *depth, int width, int height, uint32_t pixel, float front, float back) const {
    const float least = 0.5f * (near_share(front) + near_share(back));
    const int x = int(pixel) % width, y = int(pixel) / width;
    const auto ends = [&](int dx, int dy) {
      for (int step = 1; step <= NARROW_REACH; ++step) {
        const int u = x + dx * step, v = y + dy * step;
        if (u < 0 || v < 0 || u >= width || v >= height)
          return false;
        if (near_share(depth[size_t(v) * width + u]) < least)
          return true;
      }
      return false;
    };
    constexpr int DIRECTIONS[][2] = {{1, 0}, {0, 1}, {1, 1}, {1, -1}};
    return std::any_of(std::begin(DIRECTIONS), std::end(DIRECTIONS),
                       [&](const int *d) { return ends(d[0], d[1]) && ends(-d[0], -d[1]); });
  }

  // Moves the pixels of `close` that have a narrow front to `behind`, in place of how they were split there. Both lists
  // follow the pixels in the same order.
  void add_narrow(const Close &close, int width, int height, float *depth, Behind &behind, size_t channels) const {
    std::vector<size_t> narrow;
    for (size_t i = 0; i < close.front.size(); ++i)
      if (is_narrow(depth, width, height, close.behind.pixel[i], close.front[i], close.behind.depth[i]))
        narrow.push_back(i);
    if (narrow.empty())
      return;
    Behind all;
    const auto take = [&](const Behind &from, size_t i) {
      all.pixel.push_back(from.pixel[i]);
      all.depth.push_back(from.depth[i]);
      all.front_coverage.push_back(from.front_coverage[i]);
      all.color.insert(all.color.end(), from.color.begin() + i * channels, from.color.begin() + (i + 1) * channels);
    };
    size_t next = 0;
    for (const size_t i : narrow) {
      const uint32_t pixel = close.behind.pixel[i];
      for (; next < behind.pixel.size() && behind.pixel[next] < pixel; ++next)
        take(behind, next);
      if (next < behind.pixel.size() && behind.pixel[next] == pixel)
        ++next;
      take(close.behind, i);
      depth[pixel] = close.front[i];
    }
    for (; next < behind.pixel.size(); ++next)
      take(behind, next);
    behind = std::move(all);
  }

  // Takes the clear surfaces out of the picture and leaves what lies behind them. The pixels around decide what is one: the soft
  // edge of a solid surface is not, and where a front leaves too little of a pixel to tell, a surface is what it is beside it.
  void take_out(Clear &clear, Behind &behind, float *color, float *depth, size_t channels) const {
    const int width = clear.width, height = int(clear.solid.size()) / std::max(width, 1);
    // Without a pixel that shows a surface clear, none of those where it looks solid is clear either.
    if (std::find(clear.looks_solid.begin(), clear.looks_solid.end(), 0) == clear.looks_solid.end()) {
      clear.pixel.clear();
      return;
    }
    // Per pixel the part that shows past its front, and the blur of its clear surface: -1 without one, and -2 less the blur
    // where it looks solid.
    Floats open, seen;
    open.resize(clear.solid.size());
    seen.resize(clear.solid.size());
    for_rows(height, [&](int top, int bottom) {
      std::fill(&open[size_t(top) * width], &open[0] + size_t(bottom) * width, 1.0f);
      std::fill(&seen[size_t(top) * width], &seen[0] + size_t(bottom) * width, -1.0f);
    });
    for (size_t i = 0; i < clear.near_pixel.size(); ++i)
      open[clear.near_pixel[i]] = 1.0f - clear.near_coverage[i];
    for (size_t i = 0; i < clear.pixel.size(); ++i)
      seen[clear.pixel[i]] = clear.looks_solid[i] ? -2.0f - blur_share(clear.at[i]) : blur_share(clear.at[i]);
    const auto is_solid = [&](size_t i) {
      const int x = int(clear.pixel[i]) % width, y = int(clear.pixel[i]) / width;
      const float share = blur_share(clear.at[i]);
      float as_solid = 0.0f, as_clear = 0.0f, without = 0.0f;
      for (int v = std::max(y - EDGE_REACH, 0); v <= std::min(y + EDGE_REACH, height - 1); ++v)
        for (int u = std::max(x - EDGE_REACH, 0); u <= std::min(x + EDGE_REACH, width - 1); ++u) {
          const size_t at = size_t(v) * width + u;
          if (clear.solid[at] >= 0.0f && std::fabs(clear.solid[at] - share) < EDGE_STEP)
            as_solid += open[at];
          else if (seen[at] >= 0.0f && std::fabs(seen[at] - share) < EDGE_STEP)
            as_clear += open[at];
          else if (clear.looks_solid[i] && seen[at] <= -2.0f && std::fabs(-2.0f - seen[at] - share) < EDGE_STEP)
            as_solid += open[at];
          else
            without += open[at];
        }
      return as_solid > EDGE_PART * std::max(as_clear - without, 0.0f);
    };
    std::vector<char> solid(clear.pixel.size());
    for_rows(int((solid.size() + CLEAR_BLOCK - 1) / CLEAR_BLOCK), [&](int first, int last) {
      for (size_t i = size_t(first) * CLEAR_BLOCK; i < std::min(size_t(last) * CLEAR_BLOCK, solid.size()); ++i)
        solid[i] = is_solid(i);
    });
    size_t kept = 0;
    for (size_t i = 0; i < clear.pixel.size(); ++i) {
      if (solid[i])
        continue;
      clear.pixel[kept] = clear.pixel[i];
      clear.at[kept] = clear.at[i];
      clear.rest[kept] = clear.rest[i];
      clear.near_index[kept] = clear.near_index[i];
      std::copy_n(clear.color.begin() + i * channels, channels, clear.color.begin() + kept * channels);
      ++kept;
    }
    clear.pixel.resize(kept);
    if (!kept)
      return;
    clear.depth.resize(clear.solid.size());
    for_rows(height, [&](int top, int bottom) {
      std::copy(depth + size_t(top) * width, depth + size_t(bottom) * width, &clear.depth[size_t(top) * width]);
    });
    // Both lists follow the pixels in the same order.
    size_t split = 0;
    for (size_t i = 0; i < kept; ++i) {
      const uint32_t pixel = clear.pixel[i];
      const float *const light = &clear.color[i * channels];
      for (size_t c = 0; c < channels; ++c)
        color[pixel * channels + c] -= light[c];
      while (split < behind.pixel.size() && behind.pixel[split] < pixel)
        ++split;
      if (clear.near_index[i] < 0) {
        depth[pixel] = clear.rest[i];
        clear.depth[pixel] = clear.at[i];
        // The clear surface was the front of the pixel, and has a picture of its own now.
        if (split < behind.pixel.size() && behind.pixel[split] == pixel)
          behind.front_coverage[split] = 0.0f;
        continue;
      }
      clear.near_behind[size_t(clear.near_index[i])] = clear.at[i];
      if (split == behind.pixel.size() || behind.pixel[split] != pixel)
        continue;
      // The back can also start in front of the focus, and then the clear surface is only a part of it.
      if (behind.depth[split] >= sharp_from())
        behind.depth[split] = clear.rest[i];
      const float open = std::max(1.0f - behind.front_coverage[split], 1e-4f);
      for (size_t c = 0; c < channels; ++c)
        behind.color[split * channels + c] -= light[c] / open;
    }
  }

  // One flattening of the deep input, shared by its threads.
  struct DeepRead {
    openBokeh &node;
    DeepOp &deep;
    const Box box;
    const ChannelSet wanted;
    const std::vector<Channel> &colors;
    float *const color;
    float *const depth;
    // Distance up to which a sample is in front of the focus: everything sharp counts as behind it. Negative when everything gets
    // the same blur.
    const float focus_end;
    // The pixels to split, by block of rows.
    std::vector<Behind> behind;
    std::vector<Close> close;
    // The clear surfaces, by block of rows, and the picture-wide buffer that says where solid surfaces are.
    std::vector<Clear> clear;
    float *const solid;
    // Three values per pixel for the focus view, or nothing.
    float *const tints;
    std::atomic<int> next_rows{0};
    std::atomic<bool> stopped{false};
  };

  // Flattens the deep input like DeepToImage, into tightly packed buffers with the top row first. `depth` gets the
  // distance of each pixel's front surface, or 0 where the deep is empty. `behind`, if given, gets the back of the pixels
  // that hold two surfaces with a different blur. Where the focus is bent, all distances are those for a flat one, which
  // `unbend` undoes. `tints`, if given, gets the colours of the focus view. Returns false when stopped.
  bool read_deep(DeepOp &deep, const Box &box, const ChannelSet &channels, const std::vector<Channel> &colors, float *color,
                 float *depth, Behind *behind, Clear *clear, float *tints = nullptr) {
    const unsigned blocks = unsigned((box.h() + DEEP_ROWS - 1) / DEEP_ROWS);
    // What lies within a focus range is as sharp as what lies just behind the focus, and counts as such. Counted as the front of its
    // pixels, the glass of a clock dome hid that a lamp shone through it, and the disc of the lamp went out as the range reached it.
    const float focus_end = !behind ? -1.0f : sharp_from();
    if (clear) {
      clear->width = box.w();
      clear->solid.resize(size_t(box.w()) * size_t(box.h()));
    }
    DeepRead read{*this, deep, box, deep_request(channels), colors, color, depth, focus_end, std::vector<Behind>(blocks),
                  std::vector<Close>(blocks), std::vector<Clear>(blocks), clear ? clear->solid.data() : nullptr, tints};
    const unsigned threads = std::min(blocks, std::max(Thread::numThreads, 1u));
    if (threads > 1) {
      Thread::spawn(read_deep_rows, threads, &read);
      Thread::wait(&read);
    }
    read_deep_rows(0, 1, &read); // Does everything when no thread was started, and otherwise finds nothing left.
    // The blocks run from the bottom of the picture up, and the pixels are counted from its top.
    if (behind) {
      for (auto part = read.behind.rbegin(); part != read.behind.rend(); ++part)
        behind->add(*part);
      Close close;
      for (auto part = read.close.rbegin(); part != read.close.rend(); ++part)
        close.add(*part);
      add_narrow(close, box.w(), box.h(), depth, *behind, colors.size());
    }
    if (clear)
      for (auto part = read.clear.rbegin(); part != read.clear.rend(); ++part)
        clear->add(*part);
    return !read.stopped;
  }

  static void read_deep_rows(unsigned, unsigned, void *data) {
    DeepRead &read = *static_cast<DeepRead *>(data);
    const Box &box = read.box;
    const size_t count = read.colors.size();
    Flattener flattener(count);
    DeepOutPixel separated;
    while (!read.stopped) {
      const int block = read.next_rows++;
      const int first = box.y() + block * DEEP_ROWS;
      if (first >= box.t())
        return;
      const Box rows(box.x(), first, box.r(), std::min(first + DEEP_ROWS, box.t()));
      DeepPlane plane;
      if (read.node.aborted() || !read.deep.deepEngine(rows, read.wanted, plane)) {
        read.stopped = true;
        return;
      }
      std::vector<uint32_t> places;
      std::vector<float> at, shown;
      for (int y = rows.t() - 1; y >= rows.y(); --y) {
        const size_t row = size_t(box.t() - 1 - y) * box.w();
        for (int x = rows.x(); x < rows.r(); ++x) {
          float *const to = read.color + (row + (x - box.x())) * count;
          float &distance = read.depth[row + (x - box.x())];
          std::fill(to, to + count, 0.0f);
          distance = 0.0f;
          if (read.solid)
            read.solid[row + (x - box.x())] = -1.0f;
          if (read.tints)
            std::fill_n(read.tints + (row + (x - box.x())) * 3, 3, 0.0f);
          const DeepPixel pixel = plane.getPixel(y, x);
          const float bend = read.node.bend_at(x, y);
          if (!pixel.getSampleCount() || !pixel.channels().contains(Chan_DeepFront))
            continue;
          if (pixel.channels().contains(Chan_DeepBack) && pixel.channels().contains(Chan_Alpha) &&
              DetectOverlappingSamples(pixel)) {
            separated.clear();
            CombineOverlappingSamples(plane.channels(), pixel, separated);
            flattener.run(read.node, separated.getPixel(plane.channels(), DeepPixel::eZAscending), read.colors,
                          read.focus_end, bend, to, distance);
          } else {
            flattener.run(read.node, pixel, read.colors, read.focus_end, bend, to, distance);
          }
          if (read.tints) {
            flattener.list(bend, at, shown);
            places.resize(at.size(), uint32_t(row + (x - box.x())));
          }
          if (read.solid && read.focus_end >= 0.0f)
            flattener.find_clear(read.node, read.clear[size_t(block)], uint32_t(row + (x - box.x())),
                                 read.solid[row + (x - box.x())]);
          if (flattener.is_split())
            flattener.add_to(read.behind[size_t(block)], uint32_t(row + (x - box.x())), distance);
          flattener.add_close(read.close[size_t(block)], uint32_t(row + (x - box.x())));
        }
      }
      if (read.tints)
        read.node.add_tints(box, places, std::move(at), shown, read.tints);
    }
  }

  // Finds the distance of the front surface among samples that are added nearest first.
  struct Front {
    float distance = 0.0f, best = 0.0f;
    bool found = false;

    // Adds a sample that covers `added` of the pixel, after which `through` of it is still open.
    void add(float at, float added, float through) {
      // Until enough has built up, keep the most opaque sample, for pixels that never get there.
      if (found || (distance != 0.0f && added <= best && 1.0f - through < FRONT_OPACITY))
        return;
      distance = at;
      best = added;
      found = 1.0f - through >= FRONT_OPACITY;
    }
  };

  // Composites the samples of one pixel, nearest first, and those behind the focus also on their own.
  class Flattener {
    std::vector<size_t> _order;
    // How a pixel is split: light of its back, how much of that is open, distance of the back, and distance and coverage
    // of the front.
    struct Split {
      std::vector<float> color;
      float through = 1.0f, back = 0.0f, front = 0.0f, coverage = 0.0f;
      // Whether the front holds surfaces behind the focus.
      bool front_is_far = false;

      // Nothing at all behind the front is a back as well: a lamp shines through a glass there as it does before a wall. Taken
      // for one surface, the glass of a window hid the disc of the lamp from the frame on in which it came into focus.
      bool is_split() const { return coverage > SPLIT_LEAST && coverage < SPLIT_MOST && (through < 1.0f || back == 0.0f); }
      void add_to(Behind &behind, uint32_t pixel) const {
        behind.pixel.push_back(pixel);
        behind.depth.push_back(back);
        behind.front_coverage.push_back(coverage);
        behind.color.insert(behind.color.end(), color.begin(), color.end());
      }
    };
    // The split of the pixel, and the one it gets when its front turns out to be narrow.
    Split _split, _narrow;
    bool _has_narrow = false;
    // Distance of the sample behind the focus that covers the most, and how much that is. The first one there may be clear
    // glass, whose small blur would shrink the disc of a light behind it.
    float _back_distance = 0.0f, _back_most = 0.0f;
    float _coverage = 0.0f;
    // The samples behind the focus: distance, part of the pixel that shows them, and light.
    std::vector<float> _far_at, _far_shown, _far_light;
    // The samples in front of the focus: distance and part of the pixel that shows them.
    std::vector<float> _near_at, _near_shown;

  public:
    explicit Flattener(size_t channels) {
      _split.color.resize(channels);
      _narrow.color.resize(channels);
    }

    // The distances of the samples are multiplied by `bend`, see `unbend`.
    void run(const openBokeh &node, const DeepPixel &pixel, const std::vector<Channel> &colors, float focus_end, float bend,
             float *to, float &distance) {
      _order.resize(pixel.getSampleCount());
      for (size_t i = 0; i < _order.size(); ++i)
        _order[i] = i;
      std::stable_sort(_order.begin(), _order.end(), [&](size_t a, size_t b) {
        return pixel.getUnorderedSample(a, Chan_DeepFront) < pixel.getUnorderedSample(b, Chan_DeepFront);
      });
      const bool has_alpha = pixel.channels().contains(Chan_Alpha);
      std::fill(_split.color.begin(), _split.color.end(), 0.0f);
      _split.through = 1.0f;
      _has_narrow = false;
      _back_distance = _back_most = 0.0f;
      _coverage = 0.0f;
      _far_at.clear();
      _far_shown.clear();
      _far_light.clear();
      _near_at.clear();
      _near_shown.clear();
      Front front, near_front;
      float through = 1.0f;
      for (const size_t i : _order) {
        const float at = pixel.getUnorderedSample(i, Chan_DeepFront) * bend;
        const float alpha = has_alpha ? std::min(std::max(pixel.getUnorderedSample(i, Chan_Alpha), 0.0f), 1.0f) : 1.0f;
        const bool is_near = at < focus_end;
        if (!is_near) {
          _far_at.push_back(at);
          _far_shown.push_back(through * alpha);
          for (const Channel z : colors)
            _far_light.push_back(pixel.channels().contains(z) ? through * pixel.getUnorderedSample(i, z) : 0.0f);
        } else {
          _near_at.push_back(at);
          _near_shown.push_back(through * alpha);
        }
        for (size_t c = 0; c < colors.size(); ++c) {
          if (!pixel.channels().contains(colors[c]))
            continue;
          const float value = pixel.getUnorderedSample(i, colors[c]);
          to[c] += through * value;
          if (!is_near)
            _split.color[c] += _split.through * value;
        }
        const float added = through * alpha;
        through -= added;
        front.add(at, added, through);
        if (is_near) {
          near_front.add(at, added, through);
          _coverage = 1.0f - through;
        } else {
          const float back_added = _split.through * alpha;
          _split.through -= back_added;
          if (back_added > _back_most) {
            _back_most = back_added;
            _back_distance = at;
          }
        }
        if (through <= 0.0f)
          break;
      }
      distance = front.distance;
      _split.coverage = _coverage;
      _split.back = _back_distance;
      _split.front = near_front.distance;
      _split.front_is_far = false;
      if (_near_at.size() + _far_at.size() > 1 &&
          !split_in_front(node, pixel, colors, has_alpha, HIDES_NEAR_TIMES, _split) && _near_at.size() > 1)
        _has_narrow = split_in_front(node, pixel, colors, has_alpha, NARROW_TIMES, _narrow);
    }

    // Adds the distances of all samples and the part of the pixel that shows each.
    void list(float bend, std::vector<float> &at, std::vector<float> &shown) const {
      for (const float near : _near_at)
        at.push_back(near / bend);
      for (const float far : _far_at)
        at.push_back(far / bend);
      shown.insert(shown.end(), _near_shown.begin(), _near_shown.end());
      shown.insert(shown.end(), _far_shown.begin(), _far_shown.end());
    }

    // Splits the pixel between two surfaces on the same side of the focus instead of at the focus, such as a wire and the
    // seat behind it, when that gives less of the pixel a wrong blur. Split at the focus only, the soft edge of a chair
    // leg stayed one piece while the leg was just behind the focus, and what shone through it was as sharp as the leg
    // until the leg passed the focus. In front of the focus, the front has to have `near_times` the blur of the back.
    // Returns false, and leaves `to` as it is, when the focus is the better place.
    bool split_in_front(const openBokeh &node, const DeepPixel &pixel, const std::vector<Channel> &colors, bool has_alpha,
                        float near_times, Split &to) const {
      const size_t near = _near_at.size(), solid = near + _far_at.size();
      // What stays open behind something in front of the focus counts as one more surface, without a distance. Left out, a pixel
      // was split between the two glasses of a dome, and the second one hid the lamps that shine through both.
      float open = 1.0f;
      for (const float part : _near_shown)
        open -= part;
      for (const float part : _far_shown)
        open -= part;
      const size_t count = solid + (near && open > SPLIT_LEAST ? 1 : 0);
      const auto shown = [&](size_t i) { return i < near ? _near_shown[i] : i < solid ? _far_shown[i - near] : open; };
      const auto at = [&](size_t i) { return i < near ? _near_at[i] : i < solid ? _far_at[i - near] : 0.0f; };
      const auto share = [&](size_t i) {
        return i < near ? node.near_share(at(i)) : i < solid ? node.blur_share(at(i)) : 1.0f;
      };
      // The part of the pixel that gets a wrong blur, times how wrong it is, when the first `from` samples are its front.
      Front front;
      float covered = 0.0f, least = 3.402823e+38f, far_most = 0.0f;
      size_t best = near, best_main = near;
      float best_front = 0.0f, best_covered = 0.0f;
      if (!near) {
        // The whole pixel gets the blur of its front.
        Front whole;
        float through = 1.0f;
        for (size_t i = 0; i < count; ++i) {
          through -= shown(i);
          whole.add(at(i), shown(i), through);
        }
        least = 0.0f;
        for (size_t i = 0; i < count; ++i)
          least += shown(i) * std::fabs(share(i) - node.blur_share(whole.distance));
      }
      // With something in front of the focus, the focus is as deep as the split goes: any deeper, the lights behind a mesh
      // became part of its front and lost their glow.
      const size_t last = near ? near : count - 1;
      for (size_t from = 1; from <= last; ++from) {
        covered += shown(from - 1);
        if (from > near)
          far_most = std::max(far_most, share(from - 1));
        front.add(at(from - 1), shown(from - 1), 1.0f - covered);
        size_t main = from;
        for (size_t i = from; i < count; ++i)
          if (shown(i) > shown(main))
            main = i;
        const float back_share = main < count ? share(main) : 0.0f;
        const float front_share =
            near && front.distance <= _near_at.back() ? node.near_share(front.distance) : node.blur_share(front.distance);
        if (from != near && (covered <= SPLIT_LEAST || covered >= SPLIT_MOST || shown(main) <= 0.0f))
          continue;
        if (from < near && front_share <= near_times * back_share)
          continue;
        if (from > near && back_share <= HIDES_TIMES * std::max(far_most, front_share))
          continue;
        float wrong = 0.0f;
        for (size_t i = 0; i < count; ++i)
          wrong += shown(i) * std::fabs(share(i) - (i < from ? front_share : back_share));
        if (wrong < least) {
          least = wrong;
          best = from;
          best_main = main;
          best_front = front.distance;
          best_covered = covered;
        }
      }
      if (best == near)
        return false;
      to.front = best_front;
      to.front_is_far = best > near;
      to.coverage = best_covered;
      to.back = at(best_main);
      std::fill(to.color.begin(), to.color.end(), 0.0f);
      float through = 1.0f;
      for (size_t i = best; i < solid; ++i) {
        const size_t sample = _order[i];
        for (size_t c = 0; c < colors.size(); ++c)
          if (pixel.channels().contains(colors[c]))
            to.color[c] += through * pixel.getUnorderedSample(sample, colors[c]);
        through *= 1.0f - (has_alpha ? std::min(std::max(pixel.getUnorderedSample(sample, Chan_Alpha), 0.0f), 1.0f) : 1.0f);
      }
      to.through = through;
      return true;
    }

    // Adds the clear surface behind the focus to `clear`, if the pixel has one, and notes what covers most of the pixel.
    void find_clear(const openBokeh &node, Clear &clear, uint32_t pixel, float &solid) const {
      const bool has_near = _coverage > SPLIT_LEAST;
      if (has_near) {
        clear.near_pixel.push_back(pixel);
        // Fully covered pixels are given an empty background as well, so that nothing is made up behind them.
        clear.near_coverage.push_back(std::min(_coverage, 0.997f));
        clear.near_behind.push_back(_back_distance);
      }
      const size_t count = _far_at.size(), channels = _split.color.size();
      if (!count)
        return;
      float shown = 0.0f;
      for (const float part : _far_shown)
        shown += part;
      const float left = std::max(1.0f - _coverage - shown, 0.0f);
      size_t most = 0, last = count;
      float step = CLEAR_STEP;
      for (size_t i = 0; i < count; ++i) {
        if (_far_shown[i] > _far_shown[most])
          most = i;
        const float next = i + 1 < count ? node.blur_share(_far_at[i + 1]) : left > SPLIT_LEAST ? 1.0f : 0.0f;
        if (next - node.blur_share(_far_at[i]) > step) {
          step = next - node.blur_share(_far_at[i]);
          last = i;
        }
      }
      const float share = node.blur_share(_far_at[most]);
      float same = 0.0f;
      for (size_t i = 0; i < count; ++i)
        if (std::fabs(node.blur_share(_far_at[i]) - share) < EDGE_STEP)
          same += _far_shown[i];
      // Counted within the part of the pixel that is open to what lies behind the focus.
      const float open = std::max(1.0f - _coverage, 1e-6f);
      solid = same > EDGE_SOLID * open ? share : -1.0f;
      if (has_near ? _split.front_is_far : last == count)
        return;
      const auto main_of = [&](size_t from, size_t to) {
        return size_t(std::max_element(_far_shown.begin() + from, _far_shown.begin() + to) - _far_shown.begin());
      };
      const auto covered = [&] { return last < count ? std::accumulate(_far_shown.begin(), _far_shown.begin() + last + 1, 0.0f) : 1.0f; };
      float covers = covered();
      const bool looks_solid = covers >= CLEAR_MOST * open;
      if (looks_solid && has_near) {
        for (last = most; last + 1 < count && std::fabs(node.blur_share(_far_at[last + 1]) - share) < EDGE_STEP;)
          ++last;
        covers = covered();
      } else if (looks_solid) {
        return;
      }
      if (covers <= SPLIT_LEAST)
        return;
      clear.looks_solid.push_back(looks_solid);
      clear.pixel.push_back(pixel);
      clear.at.push_back(_far_at[main_of(0, last + 1)]);
      clear.rest.push_back(last + 1 < count ? _far_at[main_of(last + 1, count)] : 0.0f);
      clear.near_index.push_back(has_near ? int(clear.near_pixel.size()) - 1 : -1);
      for (size_t c = 0; c < channels; ++c) {
        float light = 0.0f;
        for (size_t i = 0; i <= last; ++i)
          light += _far_light[i * channels + c];
        clear.color.push_back(light);
      }
    }

    // Whether the pixel holds something in front of the focus and something with another blur behind that.
    bool is_split() const { return _split.is_split(); }

    // Adds the back of the pixel to `behind` and leaves `distance` at its front.
    void add_to(Behind &behind, uint32_t pixel, float &distance) const {
      _split.add_to(behind, pixel);
      distance = _split.front;
    }

    // Adds how the pixel is split if its front is narrow, when that makes a difference. A front too faint to give the pixel
    // its distance does not count: where the engine leaves the pixel whole after all, it would get that distance.
    void add_close(Close &close, uint32_t pixel) const {
      if (!_has_narrow || !_narrow.is_split() || _narrow.coverage < FRONT_OPACITY)
        return;
      _narrow.add_to(close.behind, pixel);
      close.front.push_back(_narrow.front);
    }
  };

  // Writes a packed buffer of `channels` that covers `source`, with the picture of the clear surfaces added if there is
  // one, and 0 outside it.
  static void write_sum(const Floats &image, const Floats *clear, const Box &source, ImagePlane &to,
                        const std::vector<Channel> &channels, const Box &out) {
    const size_t count = channels.size();
    // The picture can hold more than Nuke asked for.
    std::vector<int> number;
    for (const Channel z : channels)
      number.push_back(to.channels().contains(z) ? to.chanNo(z) : -1);
    const size_t a = size_t(std::find(channels.begin(), channels.end(), Chan_Alpha) - channels.begin());
    for_rows(out.h(), [&](int first, int last) {
      for (int y = out.y() + first; y < out.y() + last; ++y)
        for (int x = out.x(); x < out.r(); ++x) {
          float sum[MAX_CHANNELS] = {};
          if (x >= source.x() && x < source.r() && y >= source.y() && y < source.t()) {
            const size_t i = (size_t(source.t() - 1 - y) * source.w() + (x - source.x())) * count;
            for (size_t c = 0; c < count; ++c)
              sum[c] = clear ? image[i + c] + (*clear)[i + c] : image[i + c];
            // Where the two overlap at an edge they can cover more than the whole pixel.
            if (clear && a < count && sum[a] > 1.0f) {
              const float over = sum[a];
              for (size_t c = 0; c < count; ++c)
                sum[c] /= over;
            }
          }
          for (size_t c = 0; c < count; ++c)
            if (number[c] >= 0)
              to.writableAt(x, y, number[c]) = sum[c];
        }
    });
  }

  // Writes one channel of a packed buffer that covers `source`, and 0 outside it.
  static void write_out(const float *from, int step, const Box &source, ImagePlane &to, Channel z, const Box &out) {
    const int number = to.chanNo(z);
    for (int y = out.y(); y < out.t(); ++y)
      for (int x = out.x(); x < out.r(); ++x) {
        const bool inside = x >= source.x() && x < source.r() && y >= source.y() && y < source.t();
        to.writableAt(x, y, number) =
            inside ? from[(size_t(source.t() - 1 - y) * source.w() + (x - source.x())) * step] : 0.0f;
      }
  }

  // Copies channels into a tightly packed buffer with the top row first. Repeats the edge of the plane outside it.
  static void copy_in(const ImagePlane &plane, const std::vector<Channel> &channels, const Box &box, float *to) {
    const int count = int(channels.size());
    const Box &have = plane.bounds();
    const bool whole = box.x() >= have.x() && box.r() <= have.r();
    for (int c = 0; c < count; ++c) {
      const int number = plane.chanNo(channels[c]);
      for (int y = box.y(); y < box.t(); ++y) {
        const int from = std::min(std::max(y, have.y()), have.t() - 1);
        float *row = to + size_t(box.t() - 1 - y) * box.w() * count + c;
        for (int x = box.x(); x < box.r(); ++x, row += count)
          *row = plane.at(whole ? x : std::min(std::max(x, have.x()), have.r() - 1), from, number);
      }
    }
  }

  // One channel of it, into every `step`th value.
  static void copy_channel(const ImagePlane &plane, Channel z, const Box &box, float *to, int step) {
    std::vector<float> one(size_t(box.w()) * size_t(box.h()));
    copy_in(plane, {z}, box, one.data());
    for (size_t i = 0; i < one.size(); ++i)
      to[i * step] = one[i];
  }

  static void copy_out(const ImagePlane &from, Channel z, ImagePlane &to, const Box &out, const Box &source) {
    const int a = from.chanNo(z), b = to.chanNo(z);
    for (int y = out.y(); y < out.t(); ++y)
      for (int x = out.x(); x < out.r(); ++x)
        to.writableAt(x, y, b) = (x >= source.x() && x < source.r() && y >= source.y() && y < source.t())
                                     ? from.at(x, y, a)
                                     : 0.0f;
  }

  void pick_focus() {
    validate(true);
    refresh_bend();
    const float distance = picked_focus();
    if (distance > 0.0f)
      knob("focus_plane")->set_value(distance);
  }

  // The knobs can be ahead of the last validation, for example when a script sets several in a row.
  void refresh_bend() {
    _params.mode = is_uniform() ? 2 : 0;
    _params.field_curvature = _field_curvature;
  }

  // The focus that makes the focal point sharp, or 0 where there is nothing to focus on.
  float picked_focus() {
    if (DeepOp *deep = deep_op()) {
      deep->validate(true);
      const Box area = deep->deepInfo().box();
      const int px = int(std::floor(_focal_point[0])), py = int(std::floor(_focal_point[1]));
      if (px < area.x() || px >= area.r() || py < area.y() || py >= area.t())
        return 0.0f;
      const Box spot(px, py, px + 1, py + 1);
      deep->deepRequest(spot, deep_request(Mask_None));
      float distance = 0.0f, none = 0.0f;
      return read_deep(*deep, spot, Mask_None, {}, &none, &distance, nullptr, nullptr) ? distance : 0.0f;
    }
    if (!node_input(IMAGE))
      return 0.0f;
    Iop &image = input0();
    image.validate(true);
    const int x = int(std::floor(_focal_point[0])), y = int(std::floor(_focal_point[1]));
    const Box &box = image.info().box();
    if (!image.channels().contains(_depth) || x < box.x() || x >= box.r() || y < box.y() || y >= box.t())
      return 0.0f;
    ChannelSet wanted(_depth);
    const bool divided = _premultiplied && has_alpha();
    if (divided)
      wanted += Chan_Alpha;
    image.request(x, y, x + 1, y + 1, wanted, 1);
    const float value = image.at(x, y, _depth);
    return openbokeh_distance(divided ? unpremultiplied(value, image.at(x, y, Chan_Alpha)) : value, _inverse_z) *
           bend_at(x, y);
  }
};

static Op *build(Node *node) { return new openBokeh(node); }
const Iop::Description openBokeh::description(CLASS, build);

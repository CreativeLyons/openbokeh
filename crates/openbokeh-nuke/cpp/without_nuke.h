// Fills in for what the stand-in for DDImage lacks, tests/stub/dd.h. Never part of the plugin.
#pragma once

namespace DD { namespace Image {
// The layers for the alphas per colour and for the highlights are the only ones that the node asks for by name.
// Nuke adds a layer to the script as soon as its name is asked for, so that is counted.
inline int asked_by_name = 0;
inline Channel getChannel(const char *name) {
  ++asked_by_name;
  const std::string channel(name);
  const char *const names[] = {"apChroma.red",   "apChroma.green",   "apChroma.blue",  "apChroma.alpha",
                               "highlights.red", "highlights.green", "highlights.blue"};
  for (int i = 0; i < 7; ++i)
    if (channel == names[i])
      return Channel(Chan_DeepBack + 1 + i);
  return Chan_Black;
}
template <class... A> void Channel_knob(A &&...) {}
inline void set_text(Knob *, const char *) {}
constexpr int MENU_ONLY = 0;
constexpr char INVISIBLE[] = ""; // The label of a knob that no panel shows.
}}

#ifndef DRAWS_GRID // The programs that never draw the dot grid don't have to say what it is.
extern "C" __attribute__((weak)) int openbokeh_dot_grid(const OpenBokehParams *, const OpenBokehGrid *, float *, const int *, const float *,
                                                        int, int, int, char *, int) {
  return 2;
}
#endif

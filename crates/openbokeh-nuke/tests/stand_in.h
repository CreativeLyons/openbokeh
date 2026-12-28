// What the test programs share: the stand-in for Nuke in tests/stub, and the parts it leaves to
// its users. The programs replace what the inputs give, which the stand-in does not foresee, so that is made virtual here.
#pragma once
#define NODE // node.cpp fills in for what the stand-in lacks then.
#define fetchPlane virtual fetchPlane
#define deepEngine virtual deepEngine
#include "dd.h"
#undef fetchPlane
#undef deepEngine

namespace DD { namespace Image {
const float *g_data;
const uint64_t *g_start;
int g_w, g_h;
Knob Knob::showPanel, Knob::inputChange;
unsigned Thread::numThreads = 2, Thread::numCPUs = 2;
std::mutex Thread::m;
std::vector<std::pair<void *, std::thread>> Thread::v;
}}

template <class T> static void write(const T *from, size_t count) { std::fwrite(from, sizeof(T), count, stdout); }
template <class T> static bool read(T *to, size_t count) { return std::fread(to, sizeof(T), count, stdin) == count; }

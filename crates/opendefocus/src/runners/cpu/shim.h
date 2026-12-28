// Lets the shaders, translated to Metal by naga in build.rs, compile as C++ for a CPU: vector types, maths and
// texture reads.
#pragma once
// Every system header belongs here: build.rs puts the other headers inside a namespace, where GCC's own do not compile.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <type_traits>
#include <vector>
#define AI inline __attribute__((always_inline))
namespace metal {
using uint = uint32_t;
template <class T, int N> using vec = T __attribute__((ext_vector_type(N)));
using float2 = vec<float, 2>; using float3 = vec<float, 3>; using float4 = vec<float, 4>;
using int2 = vec<int, 2>; using int3 = vec<int, 3>; using int4 = vec<int, 4>;
using uint2 = vec<uint, 2>; using uint3 = vec<uint, 3>; using uint4 = vec<uint, 4>;
// A bool vector is what comparing vectors gives: 0 or -1 in each lane.
using bool2 = int2; using bool3 = int3; using bool4 = int4;
// Words that several threads read and write, each word by itself.
using atomic_uint = uint; constexpr int memory_order_relaxed = __ATOMIC_RELAXED;
AI uint atomic_load_explicit(const uint *a, int) { return __atomic_load_n(a, __ATOMIC_RELAXED); }
AI void atomic_store_explicit(uint *a, uint b, int) { __atomic_store_n(a, b, __ATOMIC_RELAXED); }
template <class V> struct tr { static constexpr int n = 1; using e = V; };
template <class T, int N> struct tr<T __attribute__((ext_vector_type(N)))> { static constexpr int n = N; using e = T; };
#define VT template <class V, std::enable_if_t<(tr<V>::n > 1), int> = 0>
template <class V, class A> AI void put(V &v, int &i, A a) {
  using E = typename tr<V>::e;
  if constexpr (tr<A>::n == 1) v[i++] = E(a); else for (int k = 0; k < tr<A>::n; k++) v[i++] = E(a[k]);
}
template <class V, class... A> AI V mk(A... a) {
  using E = typename tr<V>::e;
  if constexpr (sizeof...(A) == 1 && ((tr<A>::n == 1) && ...)) return V(E((a, ...)));
  else { V v; int i = 0; (put(v, i, a), ...); return v; }
}
template <class V, class... A> AI V mkb(A... a) { return mk<V>(a...) != 0; }
template <class V, class A> AI V cv(A a) { if constexpr (tr<V>::n == 1) return V(a); else return __builtin_convertvector(a, V); }
template <class V, class A> AI V as(A a) { static_assert(sizeof(V) == sizeof(A)); V v; memcpy(&v, &a, sizeof v); return v; }
AI float min(float a, float b) { return __builtin_fminf(a, b); } AI float max(float a, float b) { return __builtin_fmaxf(a, b); }
AI int min(int a, int b) { return a < b ? a : b; } AI int max(int a, int b) { return a > b ? a : b; }
AI uint min(uint a, uint b) { return a < b ? a : b; } AI uint max(uint a, uint b) { return a > b ? a : b; }
VT AI V min(V a, V b) { return __builtin_elementwise_min(a, b); }
VT AI V max(V a, V b) { return __builtin_elementwise_max(a, b); }
template <class T> AI T clamp(T x, T a, T b) { return min(max(x, a), b); }
AI float abs(float a) { return __builtin_fabsf(a); } AI int abs(int a) { return a < 0 ? -a : a; }
VT AI V abs(V a) { return __builtin_elementwise_abs(a); }
#define F1(n, s, v) AI float n(float a) { return s(a); } VT AI V n(V a) { return v(a); }
F1(sqrt, __builtin_sqrtf, __builtin_elementwise_sqrt) F1(floor, __builtin_floorf, __builtin_elementwise_floor)
F1(ceil, __builtin_ceilf, __builtin_elementwise_ceil) F1(rint, __builtin_rintf, __builtin_elementwise_rint)
F1(trunc, __builtin_truncf, __builtin_elementwise_trunc) F1(exp2, __builtin_exp2f, __builtin_elementwise_exp2)
F1(log2, __builtin_log2f, __builtin_elementwise_log2) F1(exp, __builtin_expf, __builtin_elementwise_exp)
AI float acos(float a) { return __builtin_acosf(a); } AI float atan2(float a, float b) { return __builtin_atan2f(a, b); } AI float cos(float a) { return __builtin_cosf(a); }
AI float pow(float a, float b) { return __builtin_powf(a, b); } VT AI V pow(V a, V b) { return __builtin_elementwise_pow(a, b); }
template <class T> AI T rsqrt(T a) { return 1.0f / sqrt(a); } template <class T> AI T fract(T a) { return a - floor(a); }
AI float sign(float a) { return a > 0 ? 1.0f : a < 0 ? -1.0f : 0.0f; }
VT AI V sign(V a) { return __builtin_convertvector((a < 0.0f) - (a > 0.0f), V); }
AI float dot(float2 a, float2 b) { return a.x * b.x + a.y * b.y; }
AI float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
AI float dot(float4 a, float4 b) { float4 c = a * b; return (c.x + c.y) + (c.z + c.w); }
VT AI float length(V a) { return __builtin_sqrtf(dot(a, a)); } VT AI float distance(V a, V b) { return length(a - b); }
template <class T> AI T mix(T a, T b, T t) { return a + (b - a) * t; } VT AI V mix(V a, V b, float t) { return a + (b - a) * t; }
template <class T> AI T smoothstep(T a, T b, T x) { T t = clamp((x - a) / (b - a), T(0.0f), T(1.0f)); return t * t * (3.0f - 2.0f * t); }
AI bool all(int2 a) { return (a.x & a.y) != 0; } AI bool any(int2 a) { return (a.x | a.y) != 0; }
AI bool all(int3 a) { return a.x && a.y && a.z; } AI bool any(int3 a) { return (a.x | a.y | a.z) != 0; }
AI bool all(int4 a) { return __builtin_reduce_and(a) != 0; } AI bool any(int4 a) { return __builtin_reduce_or(a) != 0; }
template <class T> AI T select(T a, T b, bool c) { return c ? b : a; }
VT AI V select(V a, V b, vec<int, tr<V>::n> c) {
  using I = vec<int, tr<V>::n>; I m = c != 0; return as<V>((as<I>(b) & m) | (as<I>(a) & ~m));
}
VT AI V select(V a, typename tr<V>::e b, vec<int, tr<V>::n> c) { return select(a, V(b), c); }
VT AI V select(typename tr<V>::e a, V b, vec<int, tr<V>::n> c) { return select(V(a), b, c); }
VT AI V clamp(V x, typename tr<V>::e a, typename tr<V>::e b) { return min(max(x, V(a)), V(b)); }
struct float4x4 { float4 c[4]; float4x4() = default; AI float4x4(float4 a, float4 b, float4 d, float4 e) : c{a, b, d, e} {} AI float4 &operator[](int k) { return c[k]; } AI const float4 &operator[](int k) const { return c[k]; } };
AI uint popcount(uint a) { return __builtin_popcount(a); } AI uint ctz(uint a) { return a ? __builtin_ctz(a) : 32; } AI uint clz(uint a) { return a ? __builtin_clz(a) : 32; }
struct level { float v; explicit level(float l) : v(l) {} };
// Set for samplers that blend between mips; the others read the nearest one.
struct sampler { bool blend_mips; };
enum class access { sample }; enum class component { x, y, z, w };
// The invocations of a workgroup run one after the other, so nothing has to wait.
enum class mem_flags { mem_threadgroup, mem_device, mem_none }; AI void threadgroup_barrier(mem_flags) {}
// One texture view. Every format is held as four floats per texel; the layers of a mip follow each other. Views of
// layers also have the alpha on its own in `alpha`, with the edge texels of each layer repeated once around it.
struct Image { const float4 *px[16]; int32_t mw[16], mh[16]; int32_t mips, layers; const float *alpha[16]; };
// GPUs blend neighbouring texels in 256 steps. Doing the same brings the two pictures closer together.
AI float steps(float f) { return rint(f * 256.0f) / 256.0f; }
struct Quad { const float4 *a, *b; int x0, x1; float fx, fy; };
AI Quad quad(const Image *i, float2 uv, int layer, int m) {
  const int w = i->mw[m], h = i->mh[m];
  const float x = uv.x * w - 0.5f, y = uv.y * h - 0.5f, gx = floor(x), gy = floor(y);
  // Clamp as floats first, so far-off or broken positions stay inside the picture.
  const int ix = int(clamp(gx, -1.0f, float(w))), iy = int(clamp(gy, -1.0f, float(h)));
  const int y0 = clamp(iy, 0, h - 1), y1 = clamp(iy + 1, 0, h - 1);
  const float4 *base = i->px[m] + size_t(layer) * w * h;
  return {base + size_t(y0) * w, base + size_t(y1) * w, clamp(ix, 0, w - 1), clamp(ix + 1, 0, w - 1), steps(x - gx), steps(y - gy)};
}
AI float4 bilinear(const Image *i, float2 uv, int layer, int m) {
  const Quad q = quad(i, uv, layer, m);
  const float4 t = q.a[q.x0] + (q.a[q.x1] - q.a[q.x0]) * q.fx, u = q.b[q.x0] + (q.b[q.x1] - q.b[q.x0]) * q.fx;
  return t + (u - t) * q.fy;
}
AI float4 sample_level(const Image *i, sampler s, float2 uv, int layer, float l) {
  l = clamp(l, 0.0f, float(i->mips - 1));
  if (!s.blend_mips) return bilinear(i, uv, layer, int(l + 0.5f));
  const int m = int(l); const float f = l - float(m); const float4 a = bilinear(i, uv, layer, m);
  return f == 0.0f ? a : a + (bilinear(i, uv, layer, m + 1) - a) * f;
}
template <class T, access A = access::sample> struct texture2d {
  const Image *i;
  AI uint get_num_mip_levels() const { return i->mips; } AI uint get_width(uint m = 0) const { return i->mw[m]; } AI uint get_height(uint m = 0) const { return i->mh[m]; }
  AI float4 read(uint2 p, uint m = 0) const { return i->px[m][size_t(p.y) * i->mw[m] + p.x]; }
  AI float4 sample(sampler s, float2 uv, level l) const { return sample_level(i, s, uv, 0, l.v); }
  AI float4 gather(sampler, float2 uv, int2 = 0, component c = component::x) const {
    const Quad q = quad(i, uv, 0, 0); const int k = int(c); return float4{q.b[q.x0][k], q.b[q.x1][k], q.a[q.x1][k], q.a[q.x0][k]};
  }
};
template <class T, access A = access::sample> struct texture2d_array {
  const Image *i;
  AI uint get_num_mip_levels() const { return i->mips; } AI uint get_array_size() const { return i->layers; } AI uint get_width(uint m = 0) const { return i->mw[m]; } AI uint get_height(uint m = 0) const { return i->mh[m]; }
  AI float4 read(uint2 p, uint layer, uint m = 0) const { return i->px[m][(size_t(layer) * i->mh[m] + p.y) * i->mw[m] + p.x]; }
  AI float4 sample(sampler s, float2 uv, uint layer, level l) const { return sample_level(i, s, uv, min(int(layer), i->layers - 1), l.v); }
};
// What a kernel gets for each binding number. Mirrors `Binding` in device.rs.
struct Binding { void *data; size_t size; const Image *image; bool blend_mips; };
}
#define constant const
#define device
#define thread
#define kernel

// cuda_fp16.h — cumock half-precision support.
//
// Storage is IEEE binary16 in a 16-bit field (same layout as real __half);
// arithmetic goes through clang's native _Float16, which Apple Silicon
// converts in hardware. Covers the commonly used conversion, arithmetic,
// comparison, and __half2 intrinsics.
#pragma once

#include <cstring>

#include "cumock/types.h"

struct __half_raw {
  unsigned short x;
};

namespace cumock {
namespace detail {
#if defined(__FLT16_MANT_DIG__)
// Hardware/compiler-native binary16 (clang, gcc 12+ on x86-64/arm64).
inline unsigned short f2h(float f) {
  _Float16 h = (_Float16)f;
  unsigned short r;
  std::memcpy(&r, &h, 2);
  return r;
}
inline float h2f(unsigned short x) {
  _Float16 h;
  std::memcpy(&h, &x, 2);
  return (float)h;
}
#else
// Portable IEEE binary16 conversion (round-to-nearest-even) for toolchains
// without _Float16.
inline unsigned short f2h(float f) {
  unsigned u;
  std::memcpy(&u, &f, 4);
  unsigned sign = (u >> 16) & 0x8000u;
  unsigned exp8 = (u >> 23) & 0xFFu;
  unsigned man = u & 0x7FFFFFu;
  if (exp8 == 0xFFu) return (unsigned short)(sign | 0x7C00u | (man ? 0x200u : 0));
  int exp = (int)exp8 - 127 + 15;
  if (exp >= 0x1F) return (unsigned short)(sign | 0x7C00u);
  if (exp <= 0) {
    if (exp < -10) return (unsigned short)sign;
    man |= 0x800000u;
    unsigned shift = (unsigned)(14 - exp);
    unsigned half = man >> shift;
    unsigned rem = man & ((1u << shift) - 1u);
    unsigned halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (half & 1u))) half++;
    return (unsigned short)(sign | half);
  }
  unsigned half = ((unsigned)exp << 10) | (man >> 13);
  unsigned rem = man & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) half++;
  return (unsigned short)(sign | half);
}
inline float h2f(unsigned short x) {
  unsigned sign = (unsigned)(x & 0x8000u) << 16;
  unsigned exp = (x >> 10) & 0x1Fu;
  unsigned man = x & 0x3FFu;
  unsigned u;
  if (exp == 0) {
    if (man == 0) {
      u = sign;
    } else {
      unsigned e = 127 - 15 + 1;
      while (!(man & 0x400u)) {
        man <<= 1;
        e--;
      }
      u = sign | (e << 23) | ((man & 0x3FFu) << 13);
    }
  } else if (exp == 0x1Fu) {
    u = sign | 0x7F800000u | (man << 13);
  } else {
    u = sign | ((exp - 15 + 127) << 23) | (man << 13);
  }
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
#endif
}  // namespace detail
}  // namespace cumock

struct __half {
  unsigned short __x = 0;

  __half() = default;
  __half(const __half_raw& r) : __x(r.x) {}
  __half(float f) : __x(cumock::detail::f2h(f)) {}
  __half(double d) : __x(cumock::detail::f2h((float)d)) {}
  __half(int i) : __x(cumock::detail::f2h((float)i)) {}
  __half(unsigned u) : __x(cumock::detail::f2h((float)u)) {}

  operator float() const { return cumock::detail::h2f(__x); }
  operator __half_raw() const { return __half_raw{__x}; }
};

typedef __half half;

inline __half __float2half(float f) { return __half(f); }
inline __half __float2half_rn(float f) { return __half(f); }
inline __half __float2half_rz(float f) { return __half(f); }
inline __half __double2half(double d) { return __half(d); }
inline __half __int2half_rn(int i) { return __half(i); }
inline float __half2float(__half h) { return (float)h; }
inline int __half2int_rn(__half h) { return (int)((float)h + ((float)h < 0 ? -0.5f : 0.5f)); }
inline int __half2int_rz(__half h) { return (int)(float)h; }
inline short __half_as_short(__half h) { return (short)h.__x; }
inline unsigned short __half_as_ushort(__half h) { return h.__x; }
inline __half __short_as_half(short s) { __half h; h.__x = (unsigned short)s; return h; }
inline __half __ushort_as_half(unsigned short s) { __half h; h.__x = s; return h; }

inline __half operator+(__half a, __half b) { return __half((float)a + (float)b); }
inline __half operator-(__half a, __half b) { return __half((float)a - (float)b); }
inline __half operator*(__half a, __half b) { return __half((float)a * (float)b); }
inline __half operator/(__half a, __half b) { return __half((float)a / (float)b); }
inline __half operator-(__half a) { return __half(-(float)a); }
inline __half& operator+=(__half& a, __half b) { a = a + b; return a; }
inline __half& operator-=(__half& a, __half b) { a = a - b; return a; }
inline __half& operator*=(__half& a, __half b) { a = a * b; return a; }
inline __half& operator/=(__half& a, __half b) { a = a / b; return a; }
inline bool operator==(__half a, __half b) { return (float)a == (float)b; }
inline bool operator!=(__half a, __half b) { return (float)a != (float)b; }
inline bool operator<(__half a, __half b) { return (float)a < (float)b; }
inline bool operator>(__half a, __half b) { return (float)a > (float)b; }
inline bool operator<=(__half a, __half b) { return (float)a <= (float)b; }
inline bool operator>=(__half a, __half b) { return (float)a >= (float)b; }

inline __half __hadd(__half a, __half b) { return a + b; }
inline __half __hsub(__half a, __half b) { return a - b; }
inline __half __hmul(__half a, __half b) { return a * b; }
inline __half __hdiv(__half a, __half b) { return a / b; }
inline __half __hneg(__half a) { return -a; }
inline __half __habs(__half a) { float f = (float)a; return __half(f < 0 ? -f : f); }
inline __half __hfma(__half a, __half b, __half c) {
  return __half((float)a * (float)b + (float)c);
}
inline __half __hmax(__half a, __half b) { return (float)a < (float)b ? b : a; }
inline __half __hmin(__half a, __half b) { return (float)a < (float)b ? a : b; }
inline bool __heq(__half a, __half b) { return a == b; }
inline bool __hne(__half a, __half b) { return a != b; }
inline bool __hlt(__half a, __half b) { return a < b; }
inline bool __hgt(__half a, __half b) { return a > b; }
inline bool __hle(__half a, __half b) { return a <= b; }
inline bool __hge(__half a, __half b) { return a >= b; }

inline __half hsqrt(__half a) { return __half(__builtin_sqrtf((float)a)); }
inline __half hexp(__half a) { return __half(__builtin_expf((float)a)); }
inline __half hlog(__half a) { return __half(__builtin_logf((float)a)); }
inline __half hrcp(__half a) { return __half(1.0f / (float)a); }
inline __half hrsqrt(__half a) { return __half(1.0f / __builtin_sqrtf((float)a)); }

struct __half2 {
  __half x, y;
};
typedef __half2 half2;

inline __half2 make_half2(__half x, __half y) { return __half2{x, y}; }
inline __half2 __halves2half2(__half x, __half y) { return __half2{x, y}; }
inline __half2 __floats2half2_rn(float x, float y) { return __half2{__half(x), __half(y)}; }
inline __half2 __float2half2_rn(float f) { return __half2{__half(f), __half(f)}; }
inline __half __low2half(__half2 v) { return v.x; }
inline __half __high2half(__half2 v) { return v.y; }
inline float __low2float(__half2 v) { return (float)v.x; }
inline float __high2float(__half2 v) { return (float)v.y; }
inline float2 __half22float2(__half2 v) { return float2{(float)v.x, (float)v.y}; }
inline __half2 __float22half2_rn(float2 v) { return __half2{__half(v.x), __half(v.y)}; }

inline __half2 __hadd2(__half2 a, __half2 b) { return __half2{a.x + b.x, a.y + b.y}; }
inline __half2 __hsub2(__half2 a, __half2 b) { return __half2{a.x - b.x, a.y - b.y}; }
inline __half2 __hmul2(__half2 a, __half2 b) { return __half2{a.x * b.x, a.y * b.y}; }
inline __half2 __h2div(__half2 a, __half2 b) { return __half2{a.x / b.x, a.y / b.y}; }
inline __half2 __hfma2(__half2 a, __half2 b, __half2 c) {
  return __half2{__hfma(a.x, b.x, c.x), __hfma(a.y, b.y, c.y)};
}

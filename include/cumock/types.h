// cumock/types.h — dim3 and CUDA vector types.
#pragma once

#include <cstddef>
#include <cstdint>

struct dim3 {
  unsigned int x, y, z;
  constexpr dim3(unsigned int x_ = 1, unsigned int y_ = 1, unsigned int z_ = 1)
      : x(x_), y(y_), z(z_) {}
};

// CUDA aligns 2- and 4-element vectors to the vector size, capped at 16 bytes.
#define CUMOCK_VEC_FAMILY(tag, T)                                              \
  struct tag##1 { T x; };                                                      \
  struct alignas((2 * sizeof(T)) > 16 ? 16 : (2 * sizeof(T))) tag##2 {         \
    T x, y;                                                                    \
  };                                                                           \
  struct tag##3 { T x, y, z; };                                                \
  struct alignas((4 * sizeof(T)) > 16 ? 16 : (4 * sizeof(T))) tag##4 {         \
    T x, y, z, w;                                                              \
  };                                                                           \
  inline tag##1 make_##tag##1(T x) { return tag##1{x}; }                       \
  inline tag##2 make_##tag##2(T x, T y) { return tag##2{x, y}; }               \
  inline tag##3 make_##tag##3(T x, T y, T z) { return tag##3{x, y, z}; }       \
  inline tag##4 make_##tag##4(T x, T y, T z, T w) {                            \
    return tag##4{x, y, z, w};                                                 \
  }

CUMOCK_VEC_FAMILY(char, signed char)
CUMOCK_VEC_FAMILY(uchar, unsigned char)
CUMOCK_VEC_FAMILY(short, short)
CUMOCK_VEC_FAMILY(ushort, unsigned short)
CUMOCK_VEC_FAMILY(int, int)
CUMOCK_VEC_FAMILY(uint, unsigned int)
CUMOCK_VEC_FAMILY(longlong, long long)
CUMOCK_VEC_FAMILY(ulonglong, unsigned long long)
CUMOCK_VEC_FAMILY(float, float)
CUMOCK_VEC_FAMILY(double, double)

#undef CUMOCK_VEC_FAMILY

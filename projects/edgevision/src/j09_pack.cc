#include "edgevision/j09_pack.h"

#include <algorithm>
#include <array>

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(EV_J09_PACK_LUT)
#include <arm_neon.h>
#define EV_J09_PACK_NEON
#endif

namespace {
constexpr int kSide = 640;
constexpr int kPlane = kSide * kSide;
constexpr auto kUnit = [] {
  std::array<float, 256> table{};
  for (int i = 0; i < 256; ++i) table[i] = static_cast<float>(i) / 255.f;
  return table;
}();

#ifdef EV_J09_PACK_NEON
inline void store8(float* out, uint16x8_t values) {
  const float32x4_t divisor = vdupq_n_f32(255.f);
  // Multiplication by a rounded FP32 reciprocal changes some normalized bytes.
  vst1q_f32(out, vdivq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(values))), divisor));
  vst1q_f32(out + 4, vdivq_f32(vcvtq_f32_u32(vmovl_high_u16(values)), divisor));
}

inline void store16(float* out, uint8x16_t bytes) {
  store8(out, vmovl_u8(vget_low_u8(bytes)));
  store8(out + 8, vmovl_high_u8(bytes));
}
#endif
}

extern "C" int ev_j09_pack(const uint8_t* bgr, size_t bytes, int width, int height, int left,
                            int top, float* output, size_t elements) {
  if (!bgr || !output || width <= 0 || width > kSide || height <= 0 || height > kSide ||
      left < 0 || left > kSide - width || top < 0 || top > kSide - height ||
      bytes != static_cast<size_t>(width * height * 3) || elements != 3 * kPlane) return -1;

  // Fill only the padding. Each output element, including image pixels, is written once.
  for (int c = 0; c < 3; ++c) {
    float* plane = output + c * kPlane;
    std::fill_n(plane, top * kSide, kUnit[114]);
    std::fill(plane + (top + height) * kSide, plane + kPlane, kUnit[114]);
  }
  for (int y = 0; y < height; ++y) {
    const uint8_t* row = bgr + 3 * y * width;
    float* r = output + (top + y) * kSide + left;
    float* g = r + kPlane;
    float* b = g + kPlane;
    if (width < kSide) {
      for (float* dst : {r, g, b}) {
        std::fill_n(dst - left, left, kUnit[114]);
        std::fill_n(dst + width, kSide - left - width, kUnit[114]);
      }
    }
    int i = 0;
#ifdef EV_J09_PACK_NEON
    for (; i + 16 <= width; i += 16) {
      const uint8x16x3_t pixels = vld3q_u8(row + 3 * i);
      store16(r + i, pixels.val[2]);
      store16(g + i, pixels.val[1]);
      store16(b + i, pixels.val[0]);
    }
#endif
    for (; i < width; ++i) {
      r[i] = kUnit[row[3*i + 2]];
      g[i] = kUnit[row[3*i + 1]];
      b[i] = kUnit[row[3*i]];
    }
  }
  return 0;
}

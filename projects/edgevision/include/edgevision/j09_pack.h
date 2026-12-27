#ifndef EDGEVISION_J09_PACK_H
#define EDGEVISION_J09_PACK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Pack a resized, tightly packed BGR8 image into caller-owned RGB FP32 CHW.
 * Input and output must not overlap. No pointers are retained. Returns 0 on
 * success or -1 for invalid dimensions / buffer sizes, before any write. */
int ev_j09_pack(const uint8_t* bgr, size_t bytes, int width, int height, int left,
                int top, float* output, size_t elements);

#ifdef __cplusplus
}
#endif
#endif

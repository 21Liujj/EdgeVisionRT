#ifndef EDGEVISION_J09_CANDIDATES_H
#define EDGEVISION_J09_CANDIDATES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Contiguous FP32 [84,8400] -> int32 [2,8400], row 0 anchors, row 1 classes.
 * Buffers must not overlap. Lengths count elements, not bytes. Returns the
 * number of columns written, or -1 on invalid data (discard all output). */
int ev_j09_candidates(const float* raw, size_t elements, float confidence,
                      int32_t* selected, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif

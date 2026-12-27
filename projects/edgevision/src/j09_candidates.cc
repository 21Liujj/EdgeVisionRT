#include "edgevision/j09_candidates.h"

#include <cmath>

namespace {
constexpr int kAnchors = 8400;
constexpr int kClasses = 80;
// Seven tiles. Maxima and winning labels occupy less than 10 KiB per tile.
constexpr int kTile = 1200;
static_assert(kAnchors % kTile == 0);
}

extern "C" int ev_j09_candidates(const float* raw, size_t elements, float confidence,
                                 int32_t* selected, size_t capacity) {
  if (!raw || !selected || elements != (4 + kClasses) * kAnchors ||
      capacity < 2 * kAnchors) return -1;

  // Validate even anchors below the threshold. Negative centers are legal.
  unsigned invalid = 0;
  for (int i = 0; i < 2 * kAnchors; ++i)
    invalid |= !std::isfinite(raw[i]);
  for (int i = 2 * kAnchors; i < 4 * kAnchors; ++i) {
    invalid |= !std::isfinite(raw[i]);
    invalid |= raw[i] < 0.f;
  }

  int count = 0;
  for (int first = 0; first < kAnchors; first += kTile) {
    alignas(64) float best[kTile] = {};
    alignas(64) int32_t labels[kTile] = {};
    for (int c = 0; c < kClasses; ++c) {
      const float* row = raw + (4 + c) * kAnchors + first;
      for (int i = 0; i < kTile; ++i) {
        const float score = row[i];
        // Ordered comparisons also reject NaN and infinity without early exits.
        invalid |= !(score >= 0.f);
        invalid |= !(score <= 1.f);
        const bool wins = score > best[i];  // First class wins ties.
        labels[i] = wins ? c : labels[i];
        best[i] = wins ? score : best[i];
      }
    }
    for (int i = 0; i < kTile; ++i) {
      if (best[i] > confidence) {
        selected[count] = first + i;
        selected[kAnchors + count] = labels[i];
        ++count;
      }
    }
  }
  return invalid ? -1 : count;
}

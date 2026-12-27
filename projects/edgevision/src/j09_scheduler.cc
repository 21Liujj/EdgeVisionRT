#include "edgevision/j09_scheduler.h"

namespace {
// Experimental admission thresholds for the 30 Hz replay, not safety limits.
constexpr int kBudgetUs = 33333;
constexpr int kBusyPct = 85;
constexpr int kHotC = 80;
constexpr int kMinMemoryMiB = 4350;
constexpr int kFlags = EV_J09_TRACKS | EV_J09_CONFIRMED | EV_J09_LAST |
                       EV_J09_PROTECT | EV_J09_ONLINE | EV_J09_TEST;
}

extern "C" int ev_j09_choose(int mode, int frame_id, int skipped, int flags, int backlog,
                            int age_us, int cost_us, int cpu_pct, int gpu_pct, int temp_c,
                            int available_mib, int profile) {
  if (mode < EV_J09_FULL || mode > EV_J09_AGENT || frame_id < 0 || skipped < 0 ||
      (flags & ~kFlags) || profile < EV_J09_BALANCED || profile > EV_J09_ECO ||
      backlog < -1 || age_us < -1 || cost_us < -1 || available_mib < -1 ||
      cpu_pct < -1 || cpu_pct > 100 || gpu_pct < -1 || gpu_pct > 100 ||
      temp_c < -1 || temp_c > 150) {
    return -1;
  }

  const bool boundary = frame_id == 0 || (flags & EV_J09_LAST);
  const bool stable = (flags & EV_J09_TRACKS) && (flags & EV_J09_CONFIRMED);
  if (mode == EV_J09_FULL || (mode <= EV_J09_STABLE && boundary))
    return EV_J09_DETECT;
  if (mode == EV_J09_FIXED)
    return frame_id % 3 == 0 ? EV_J09_DETECT : EV_J09_TRACK;
  if (mode == EV_J09_STABLE)
    return stable && skipped < 2 ? EV_J09_TRACK : EV_J09_DETECT;

  const bool unknown = backlog < 0 || age_us < 0 || cost_us < 0 || cpu_pct < 0 ||
                       gpu_pct < 0 || temp_c < 0 || available_mib < 0;
  const bool expired = age_us > kBudgetUs;
  // Subtract rather than add potentially large signed microsecond counters.
  const bool projected = age_us >= 0 && cost_us >= 0 && cost_us > kBudgetUs - age_us;
  const bool pressure = backlog > 0 || expired || projected || cpu_pct >= kBusyPct ||
                        gpu_pct >= kBusyPct || temp_c >= kHotC ||
                        (available_mib >= 0 && available_mib < kMinMemoryMiB);
  const int state = (pressure ? EV_J09_PRESSURE : 0) | (unknown ? EV_J09_UNKNOWN : 0) |
                    (expired ? EV_J09_EXPIRED : 0);
  if (expired && (flags & EV_J09_ONLINE))
    return state | EV_J09_DROP;
  if (mode == EV_J09_AGENT && profile != EV_J09_BALANCED && (flags & EV_J09_PROTECT))
    return state | EV_J09_PROTECTED | EV_J09_DETECT;
  if (boundary || !stable || expired || age_us < 0)
    return state | EV_J09_DETECT;

  // Missing telemetry never justifies a longer tracking window on its own.
  const bool eco = mode == EV_J09_AGENT && profile == EV_J09_ECO && !unknown;
  const int limit = pressure || eco ? 2 : 1;
  return state | (skipped < limit ? EV_J09_TRACK : EV_J09_DETECT);
}

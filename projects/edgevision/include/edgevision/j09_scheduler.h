#ifndef EDGEVISION_J09_SCHEDULER_H
#define EDGEVISION_J09_SCHEDULER_H

#ifdef __cplusplus
extern "C" {
#endif

enum EvJ09Mode {
  EV_J09_FULL = 0, EV_J09_FIXED = 1, EV_J09_STABLE = 2,
  EV_J09_ADAPTIVE = 3, EV_J09_AGENT = 4
};
enum EvJ09Flag {
  EV_J09_TRACKS = 1, EV_J09_CONFIRMED = 2, EV_J09_LAST = 4,
  EV_J09_PROTECT = 8, EV_J09_ONLINE = 16, EV_J09_TEST = 32
};
enum EvJ09Profile {
  EV_J09_BALANCED = 0, EV_J09_PRIORITY = 1, EV_J09_ECO = 2
};
enum EvJ09Result {
  EV_J09_DETECT = 0, EV_J09_TRACK = 1, EV_J09_DROP = 2, EV_J09_ACTION_MASK = 3,
  EV_J09_PRESSURE = 4, EV_J09_UNKNOWN = 8, EV_J09_EXPIRED = 16,
  EV_J09_PROTECTED = 32
};

/* Pure per-frame decision. Start frame_id at 0 for each clip. skipped counts
 * consecutive tracked frames since detection. The caller owns track validity
 * and may fall back to detection on failed transport. -1 marks unknown values
 * for backlog, age, cost, CPU, GPU, temperature and available memory.
 * Returns -1 on invalid arguments; otherwise mask with EV_J09_ACTION_MASK.
 * Only O1/O2 can drop, and only when online and already past the deadline. */
int ev_j09_choose(int mode, int frame_id, int skipped, int flags, int backlog,
                  int age_us, int cost_us, int cpu_pct, int gpu_pct, int temp_c,
                  int available_mib, int profile);

#ifdef __cplusplus
}
#endif
#endif

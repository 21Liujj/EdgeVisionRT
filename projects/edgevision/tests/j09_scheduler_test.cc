#include "edgevision/j09_scheduler.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
void check(bool ok, int line) {
  if (!ok) {
    std::fprintf(stderr, "J09 check failed at line %d\n", line);
    std::exit(1);
  }
}
#define CHECK(x) check((x), __LINE__)

constexpr int stable = EV_J09_TRACKS | EV_J09_CONFIRMED;
struct Input {
  int mode = EV_J09_ADAPTIVE, id = 2, skipped = 1, flags = stable;
  int backlog = 0, age = 1000, cost = 5000, cpu = 25, gpu = 10;
  int temp = 45, memory = 5000, profile = EV_J09_BALANCED;
  int choose() const {
    return ev_j09_choose(mode, id, skipped, flags, backlog, age, cost, cpu, gpu,
                         temp, memory, profile);
  }
};

std::vector<int> replay(Input in) {
  std::vector<int> actions;
  in.skipped = 0;
  for (in.id = 0; in.id < 8; ++in.id) {
    if (in.id == 7) in.flags |= EV_J09_LAST;
    int result = in.choose();
    CHECK(result >= 0);
    int action = result & EV_J09_ACTION_MASK;
    in.skipped = action == EV_J09_TRACK ? in.skipped + 1 : 0;
    CHECK(in.skipped <= 2);
    actions.push_back(action);
  }
  return actions;
}
}

int main() {
  const std::vector<int> full(8, EV_J09_DETECT);
  const std::vector<int> third{0, 1, 1, 0, 1, 1, 0, 0};
  const std::vector<int> second{0, 1, 0, 1, 0, 1, 0, 0};
  for (int mode = 0; mode <= 2; ++mode) {
    Input in{mode};
    in.flags |= EV_J09_ONLINE | EV_J09_TEST | EV_J09_PROTECT;
    in.profile = EV_J09_PRIORITY;
    in.age = INT_MAX;
    in.backlog = 9;
    in.cpu = 100;
    in.memory = -1;
    CHECK(replay(in) == (mode == 0 ? full : third));
    CHECK(in.choose() == (mode == 0 ? EV_J09_DETECT : EV_J09_TRACK));
    in.flags = 0;  // Even empty frames stay on the fixed B1 cadence.
    CHECK(replay(in) == (mode == 1 ? third : full));
  }
  CHECK(replay(Input{}) == second);
  CHECK(replay(Input{EV_J09_ADAPTIVE, 1, 0, EV_J09_TRACKS}) == full);
  Input in;
  in.age = 28333;
  in.memory = 4350;
  in.cpu = in.gpu = 84;
  in.temp = 79;
  CHECK(in.choose() == EV_J09_DETECT);
  for (int Input::*field : {&Input::age, &Input::cost, &Input::cpu, &Input::gpu,
                            &Input::temp, &Input::backlog, &Input::memory}) {
    Input high = in;
    high.*field += field == &Input::memory ? -1 : 1;
    CHECK(high.choose() == (EV_J09_PRESSURE | EV_J09_TRACK));
    CHECK(replay(high) == third);
    high.*field = -1;
    CHECK(high.choose() == (EV_J09_UNKNOWN | EV_J09_DETECT));
    high.*field = -2;
    CHECK(high.choose() == -1);
  }
  in = Input{};
  in.cost = INT_MAX;
  in.flags |= EV_J09_ONLINE;
  CHECK(in.choose() == (EV_J09_PRESSURE | EV_J09_TRACK));
  in.age = 33334;
  CHECK(in.choose() == (EV_J09_PRESSURE | EV_J09_EXPIRED | EV_J09_DROP));
  in.flags = stable;
  CHECK(in.choose() == (EV_J09_PRESSURE | EV_J09_EXPIRED | EV_J09_DETECT));
  in = Input{EV_J09_AGENT};
  CHECK(replay(in) == second);
  in.profile = EV_J09_PRIORITY;
  CHECK(replay(in) == second);
  in.flags |= EV_J09_PROTECT;
  CHECK(replay(in) == full);
  in.profile = EV_J09_ECO;
  CHECK(in.choose() == EV_J09_PROTECTED);
  CHECK(replay(in) == full);
  in.flags = stable;
  CHECK(replay(in) == third);
  in.gpu = -1;
  CHECK(replay(in) == second);
  for (int Input::*field : {&Input::mode, &Input::id, &Input::skipped, &Input::flags, &Input::profile}) {
    Input bad;
    bad.*field = -1;
    CHECK(bad.choose() == -1);
  }
  for (int Input::*field : {&Input::mode, &Input::flags, &Input::profile, &Input::cpu,
                            &Input::gpu, &Input::temp}) {
    Input bad;
    bad.*field = INT_MAX;
    CHECK(bad.choose() == -1);
  }
  std::puts("J09 scheduler vectors passed");
}

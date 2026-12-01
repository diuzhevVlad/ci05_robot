// Test-only SDK symbols: no vendor library, sockets, power or brake operations.
#include "robotapi.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>

namespace {
std::mutex mutex;
std::array<double, 6> position{};
using Clock = std::chrono::steady_clock;
std::deque<std::pair<Clock::time_point, std::array<double, 6>>> delayed;
bool enabled(const char *name) {
  const char *value = std::getenv(name);
  return value && std::strcmp(value, "1") == 0;
}
} // namespace

BOOL API_Login(const char *, int, JTRHD &handle) {
  static JTRHD next = 0;
  if (!next && enabled("IIMT_TEST_SERVO_SEED"))
    position = {-.3, -1.3, 1.3, -1.2, -1.4, .2};
  handle = ++next;
  return TRUE;
}
BOOL API_Logout(JTRHD &handle) {
  handle = 0;
  return TRUE;
}
BOOL API_GetRobotJointRad(JTRHD, JointRad *state) {
  std::lock_guard<std::mutex> lock(mutex);
  const auto now = Clock::now();
  while (!delayed.empty() && delayed.front().first <= now) {
    position = delayed.front().second;
    delayed.pop_front();
  }
  std::copy(position.begin(), position.end(), state->robotRad);
  if (position[0] == .1 && enabled("IIMT_TEST_OSCILLATE")) {
    static double offset = .0008;
    state->robotRad[0] += offset;
    offset = -offset;
  }
  return TRUE;
}
BOOL API_Servoj(JTRHD, ServojParam *command) {
  if (command->q[0] == .1)
    std::fprintf(stderr, "fixture: final setpoint\n");
  if (enabled("IIMT_TEST_SERVO_FAIL"))
    return FALSE;
  if (enabled("IIMT_TEST_FEEDBACK_JUMP") && command->q[5] > .24) {
    std::lock_guard<std::mutex> lock(mutex);
    position[5] = .14;
  }
  if (enabled("IIMT_TEST_FOLLOW_COMMAND")) {
    std::lock_guard<std::mutex> lock(mutex);
    if (enabled("IIMT_TEST_DELAY_SERVO")) {
      auto &sample = delayed.emplace_back();
      sample.first = Clock::now() + std::chrono::milliseconds(330);
      std::copy_n(command->q, 6, sample.second.begin());
    } else {
      std::copy_n(command->q, 6, position.begin());
    }
  }
  return TRUE;
}
BOOL API_Stop(JTRHD) {
  std::fprintf(stderr, "fixture: stop\n");
  return enabled("IIMT_TEST_STOP_FAIL") ? FALSE : TRUE;
}
BOOL API_ClearUnfinishedTrajectory(JTRHD) {
  std::fprintf(stderr, "fixture: clear\n");
  return enabled("IIMT_TEST_CLEAR_FAIL") ? FALSE : TRUE;
}
BOOL API_GetRobotStatus(JTRHD, RobotStatus &status) {
  static unsigned samples = 0;
  status = samples++ == 0 ? ROBOT_AUTORUN : ROBOT_STANDBY;
  return TRUE;
}
BOOL API_GetRobotErrorCode(JTRHD, int &) {
  return FALSE;
}
BOOL API_GetProgramState(JTRHD, ProgramState *state) {
  static unsigned samples = 0;
  std::strcpy(state->description, samples++ == 0 ? "PLAYING l_arm" : "STOPPED l_arm");
  return TRUE;
}

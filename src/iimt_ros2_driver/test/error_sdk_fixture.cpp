// Test-only SDK symbols: no vendor library, sockets, power or brake operations.
#include "robotapi.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <mutex>
#include <thread>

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
  if (enabled("IIMT_TEST_NATIVE_SETTLING") || enabled("IIMT_TEST_NATIVE_UNSETTLED")) {
    static Clock::time_point first;
    static double offset = .00035;
    const char *trigger = std::getenv("IIMT_TEST_SETTLING_TRIGGER");
    if (first == Clock::time_point{} && trigger && std::filesystem::exists(trigger))
      first = now;
    if (first != Clock::time_point{}) {
      if (enabled("IIMT_TEST_NATIVE_UNSETTLED") || now - first < std::chrono::milliseconds(600)) {
        state->robotRad[0] += offset;
        offset = -offset;
      } else {
        static bool logged_quiet = false;
        if (!logged_quiet) {
          std::fprintf(stderr, "fixture: feedback settled\n");
          logged_quiet = true;
        }
      }
    }
  }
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
BOOL API_Movej(JTRHD, MovejParam *command, bool blocking, int timeout) {
  std::fprintf(stderr, "fixture: movej v=%.1f a=%.1f j=%.1f r=%.1f t=%.1f blocking=%d timeout=%d\n",
               command->v, command->a, command->j, command->r, command->t, blocking, timeout);
  if (enabled("IIMT_TEST_MOVEJ_FAIL"))
    return FALSE;
  if (enabled("IIMT_TEST_FOLLOW_COMMAND")) {
    std::lock_guard<std::mutex> lock(mutex);
    auto &sample = delayed.emplace_back();
    sample.first = Clock::now() + std::chrono::milliseconds(400);
    std::copy_n(command->q, 6, sample.second.begin());
  }
  if (blocking)
    std::this_thread::sleep_for(std::chrono::milliseconds(750));
  std::fprintf(stderr, "fixture: SDK MoveJ returned\n");
  return TRUE;
}

BOOL API_ForwardKin(JTRHD, const JointRad *joints, TcpPosition *pose) {
  std::copy_n(joints->robotRad, 6, pose->robotTcp);
  return TRUE;
}
BOOL API_InverseKin(JTRHD, const TcpPosition *pose, const JointRad *, JointRad *joints) {
  std::copy_n(pose->robotTcp, 6, joints->robotRad);
  if (enabled("IIMT_TEST_MOVEL_BRANCH"))
    joints->robotRad[5] += .2;
  return TRUE;
}
BOOL API_GetRobotTcpPosition(JTRHD, TcpPosition *pose) {
  std::lock_guard<std::mutex> lock(mutex);
  std::copy(position.begin(), position.end(), pose->robotTcp);
  return TRUE;
}
BOOL API_Movel(JTRHD handle, MovelParam *command, bool blocking, int timeout) {
  std::fprintf(stderr, "fixture: movel tool_v=%.1f tool_a=%.1f r=%.1f blocking=%d timeout=%d\n",
               command->tool_v, command->tool_a, command->r, blocking, timeout);
  MovejParam target{};
  std::copy_n(command->p, 6, target.q);
  return API_Movej(handle, &target, blocking, timeout);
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
  const bool from_stop = enabled("IIMT_TEST_HANDOFF_INITIAL_STOP");
  const bool stuck = enabled("IIMT_TEST_HANDOFF_STUCK");
  if (from_stop || stuck || enabled("IIMT_TEST_HANDOFF_STOP")) {
    if (samples++ == 0 && !from_stop) {
      status = ROBOT_AUTORUN;
    } else {
      static const auto first_stop = Clock::now();
      status = stuck || Clock::now() - first_stop < std::chrono::milliseconds(250) ? ROBOT_STOP : ROBOT_STANDBY;
    }
    std::fprintf(stderr, "fixture: robot status %d\n", static_cast<int>(status));
  } else {
    status = !enabled("IIMT_TEST_NATIVE_STANDBY") && samples++ == 0 ? ROBOT_AUTORUN : ROBOT_STANDBY;
  }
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

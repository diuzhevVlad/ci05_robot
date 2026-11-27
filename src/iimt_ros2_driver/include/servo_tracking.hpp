#pragma once

#include "trajectory.hpp"
#include <chrono>
#include <deque>
#include <utility>

namespace iimt_ros2_driver {
class ServoCommandHistory {
  using Time = std::chrono::steady_clock::time_point;
  using Joints = trajectory::Joints;
  std::deque<std::pair<Time, Joints>> sent_;

public:
  void reset(const Joints &measured) {
    sent_.clear();
    sent_.emplace_back(Time::min(), measured);
  }

  void record(Time dispatch, const Joints &position) {
    sent_.emplace_back(dispatch, position);
  }

  // Feedback samples are consumed in monotonic receive-time order.
  const Joints &expected_at(Time command_time) {
    while (sent_.size() > 1 && sent_[1].first <= command_time)
      sent_.pop_front();
    return sent_.front().second;
  }
};
}

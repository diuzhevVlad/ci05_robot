#pragma once

#include "trajectory.hpp"
#include <chrono>
#include <cmath>
#include <deque>
#include <utility>

namespace iimt_ros2_driver {
class ServoCommandHistory {
  using Time = std::chrono::steady_clock::time_point;
  using Joints = trajectory::Joints;
  std::deque<std::pair<Time, Joints>> sent_;
  Time confirmed_{};

  static bool near(const Joints &a, const Joints &b, double tolerance) {
    for (size_t i = 0; i < a.size(); ++i)
      if (std::abs(a[i] - b[i]) > tolerance)
        return false;
    return true;
  }

public:
  void reset(Time start, const Joints &measured) {
    sent_.clear();
    confirmed_ = start;
    sent_.emplace_back(start, measured);
  }

  void record(Time dispatch, const Joints &position) {
    sent_.emplace_back(dispatch, position);
    // Retain a second of commands to check outstanding motion at watchdog expiry. This window never schedules commands.
    const auto cutoff = dispatch - std::chrono::seconds(1);
    while (sent_.size() > 1 && sent_[1].first <= cutoff)
      sent_.pop_front();
  }

  // A matching endpoint alone cannot confirm a queued out-and-back motion.
  // Retire only consecutive positions actually observed after dispatch.
  void observe(Time read_started, const Joints &actual, double tolerance) {
    for (const auto &[time, q] : sent_) {
      if (time <= confirmed_)
        continue;
      if (time > read_started)
        break;
      if (!near(q, actual, tolerance))
        return;
      confirmed_ = time;
    }
  }

  bool endpoint_near(const Joints &measured, double tolerance) const {
    return !sent_.empty() && near(sent_.back().second, measured, tolerance);
  }

  bool all_near(const Joints &measured, double tolerance) const {
    for (const auto &[time, q] : sent_) {
      if (time <= confirmed_ && time != sent_.back().first)
        continue;
      if (!near(q, measured, tolerance))
        return false;
    }
    return !sent_.empty();
  }
};
}

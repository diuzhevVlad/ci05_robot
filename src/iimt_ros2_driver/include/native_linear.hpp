#pragma once

#include "robotapi.h"
#include "trajectory.hpp"

#include <algorithm>
#include <cmath>
#include <kdl/frames.hpp>
#include <stdexcept>
#include <vector>

namespace iimt_ros2_driver {

struct NativeLinearPlan {
  MovelParam command{};
  std::vector<trajectory::Joints> joints;
};

inline NativeLinearPlan prepare_linear_move(JTRHD handle, const trajectory::Joints &actual,
                                            const std::vector<trajectory::Point> &points,
                                            double speed, double acceleration,
                                            const trajectory::Joints &max_velocity,
                                            const trajectory::Joints &max_acceleration) {
  using KDL::Rotation;
  using KDL::Vector;
  const auto xyz = [](const TcpPosition &pose) {
    return Vector(pose.robotTcp[0], pose.robotTcp[1], pose.robotTcp[2]);
  };
  const auto rotation = [](const TcpPosition &pose) {
    return Rotation::RPY(pose.robotTcp[3], pose.robotTcp[4], pose.robotTcp[5]);
  };
  const auto joint_close = [](const auto &a, const auto &b, double tolerance) {
    for (size_t i = 0; i < 6; ++i)
      if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || std::abs(a[i] - b[i]) > tolerance)
        return false;
    return true;
  };
  const auto forward = [handle](const trajectory::Joints &q) {
    JointRad joints{};
    std::copy(q.begin(), q.end(), joints.robotRad);
    TcpPosition tcp{};
    if (!API_ForwardKin(handle, &joints, &tcp) ||
        !std::all_of(std::begin(tcp.robotTcp), std::end(tcp.robotTcp),
                     [](double value) { return std::isfinite(value); }))
      throw std::runtime_error("SDK forward kinematics failed");
    return tcp;
  };
  const auto start = forward(actual);
  const auto end = forward(points.back().position);
  TcpPosition live{};
  if (!API_GetRobotTcpPosition(handle, &live))
    throw std::runtime_error("SDK TCP feedback unavailable");
  if (!std::all_of(std::begin(live.robotTcp), std::end(live.robotTcp),
                   [](double value) { return std::isfinite(value); }))
    throw std::runtime_error("SDK TCP feedback is nonfinite");
  if ((xyz(live) - xyz(start)).Norm() > .001 ||
      (rotation(live).Inverse() * rotation(start)).GetRot().Norm() > .005)
    throw std::invalid_argument("controller TCP differs from forward kinematics at the start");

  const auto origin = xyz(start);
  const auto delta = xyz(end) - origin;
  const double length = delta.Norm();
  if (length < .005)
    throw std::invalid_argument("translation below 5 mm");
  const auto initial_rotation = rotation(start);
  KDL::Vector axis;
  const double angle = (initial_rotation.Inverse() * rotation(end)).GetRotAngle(axis);
  NativeLinearPlan plan;
  std::copy_n(end.robotTcp, 6, plan.command.p);
  plan.command.v = 100.;
  plan.command.tool_v = speed;
  plan.command.tool_a = acceleration;
  plan.joints.push_back(actual);

  double previous_progress = 0.;
  double previous_distance = 0., previous_interval = 0., scale = 1.;
  auto previous_joint = actual;
  trajectory::Joints previous_slope{};
  for (size_t i = 1; i < points.size(); ++i) {
    // Include interior spline samples, since the wire trajectory is quintic.
    for (const double fraction : {0.5, 1.0}) {
      const auto q = trajectory::sample(points, points[i - 1].time +
                   fraction * (points[i].time - points[i - 1].time)).position;
      const auto sdk_pose = forward(q);
      const double s = KDL::dot(xyz(sdk_pose) - origin, delta) / (length * length);
      const double progress = std::clamp(s, 0., 1.);
      const auto line_xyz = origin + progress * delta;
      const auto line_rotation = initial_rotation * Rotation::Rot2(axis, angle * progress);
      if ((xyz(sdk_pose) - line_xyz).Norm() > .002 ||
          (line_rotation.Inverse() * rotation(sdk_pose)).GetRot().Norm() > .012 ||
          (previous_progress - progress) * length > .0005)
        throw std::invalid_argument("checked trajectory differs from a controller TCP line");
      previous_progress = std::max(previous_progress, progress);

      // Start IK on the branch reached by the preceding point, as MoveL does.
      TcpPosition pose{};
      std::copy_n(line_xyz.data, 3, pose.robotTcp);
      line_rotation.GetRPY(pose.robotTcp[3], pose.robotTcp[4], pose.robotTcp[5]);
      JointRad seed{}, solution{};
      std::copy(plan.joints.back().begin(), plan.joints.back().end(), seed.robotRad);
      const bool endpoint = i + 1 == points.size() && fraction == 1.;
      if (!API_InverseKin(handle, &pose, &seed, &solution) ||
          !joint_close(q, solution.robotRad, endpoint ? .002 : .005))
        throw std::invalid_argument("controller line leaves the checked IK branch");
      plan.joints.push_back({});
      std::copy_n(solution.robotRad, 6, plan.joints.back().begin());
      const double distance = length * progress;
      const double interval = distance - previous_distance;
      if (interval >= .004 || (endpoint && previous_distance == 0.)) {
        // Bound joint rates from the checked SDK path and lower tool speed where needed.
        // Use millimetres for the SDK parameters and metres for the derivatives.
        for (size_t j = 0; j < 6; ++j) {
          const double slope = (solution.robotRad[j] - previous_joint[j]) / interval;
          const double curvature = previous_interval > 0. ?
              2. * std::abs(slope - previous_slope[j]) / (interval + previous_interval) : 0.;
          const double joint_v = std::abs(slope) * speed / 1000.;
          const double joint_a = std::abs(slope) * acceleration / 1000. +
              curvature * std::pow(speed / 1000., 2);
          if (joint_v > max_velocity[j])
            scale = std::min(scale, max_velocity[j] / joint_v);
          if (joint_a > max_acceleration[j])
            scale = std::min(scale, std::sqrt(max_acceleration[j] / joint_a));
          previous_slope[j] = slope;
        }
        previous_joint = plan.joints.back();
        previous_distance = distance;
        previous_interval = interval;
      }
    }
  }
  plan.command.tool_v *= scale;
  plan.command.tool_a *= scale * scale;
  return plan;
}

} // namespace iimt_ros2_driver

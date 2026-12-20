#pragma once

#include "trajectory.hpp"
#include <geometry_msgs/msg/pose.hpp>
#include <kdl/chainfksolverpos_recursive.hpp>
#include <kdl/chainjnttojacsolver.hpp>
#include <optional>

namespace iimt_ros2_driver {
// All poses and Jacobian rows use base_link axes at the gripper_tcp origin.
class CartesianServo {
public:
  using Joints = trajectory::Joints;
  CartesianServo(const std::string &urdf, const std::vector<std::string> &names,
                 const std::vector<double> &workspace, double wrist_min, double wrist_max,
                 double velocity_smoothing_s = .016,
                 const std::vector<double> &tool_envelope = {});
  void reset_velocity_filter();
  KDL::Frame target(const geometry_msgs::msg::Pose &pose) const;
  std::optional<trajectory::Point> step(const Joints &reference, const Joints &measured, const Joints &velocity,
                         const KDL::Frame &start, const KDL::Frame &target, double elapsed,
                         const Joints &vmax, const Joints &amax, double dt, double max_lead);
  std::optional<trajectory::Point> brake(const Joints &reference, const Joints &measured,
                          const Joints &velocity, const Joints &amax, double dt, double max_lead);
  KDL::Frame pose(const Joints &q);
private:
  double clearance(const KDL::Frame &frame) const;
  bool segment_clear(const Joints &from, const Joints &to, double start_clearance);
  KDL::Chain chain_;
  KDL::ChainFkSolverPos_recursive fk_;
  KDL::ChainJntToJacSolver jac_solver_;
  std::vector<double> table_;
  std::vector<KDL::Vector> tool_;
  double wrist_min_, wrist_max_;
  double velocity_smoothing_s_;
  Joints velocity_input_{}, velocity_filtered_{};
  double reach_ = 0.;
};
}

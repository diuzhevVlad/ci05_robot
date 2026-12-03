#include "cartesian_servo.hpp"
#include <Eigen/SVD>
#include <kdl_parser/kdl_parser.hpp>

namespace iimt_ros2_driver {
using trajectory::Joints;
namespace {
KDL::Chain tcp_chain(const std::string &description, const std::vector<std::string> &names) {
  KDL::Tree tree;
  KDL::Chain chain;
  if (!kdl_parser::treeFromString(description, tree) || !tree.getChain("base_link", "gripper_tcp", chain))
    throw std::invalid_argument("ServoL requires a base_link to gripper_tcp URDF chain");
  std::vector<std::string> joints;
  for (const auto &seg : chain.segments)
    if (seg.getJoint().getType() != KDL::Joint::Fixed)
      joints.push_back(seg.getJoint().getName());
  if (joints != names || joints.size() != 6)
    throw std::invalid_argument("ServoL chain does not match the six driver axes");
  return chain;
}

KDL::JntArray joints(const Joints &q) {
  KDL::JntArray result(6);
  for (unsigned i = 0; i < 6; ++i)
    result(i) = q[i];
  return result;
}
}

CartesianServo::CartesianServo(const std::string &urdf, const std::vector<std::string> &names,
                               const std::vector<double> &workspace, double velocity_smoothing_s)
    : chain_(tcp_chain(urdf, names)), fk_(chain_), jac_solver_(chain_), table_(workspace),
      velocity_smoothing_s_(velocity_smoothing_s) {
  if (table_.size() != 8 || !std::all_of(table_.begin(), table_.end(), [](double v){return std::isfinite(v);})
      || table_[2] <= 0 || table_[3] <= 0)
    throw std::invalid_argument("Invalid ServoL table bounds");
  if (!std::isfinite(velocity_smoothing_s_) || velocity_smoothing_s_ < 0.)
    throw std::invalid_argument("servol.velocity_smoothing_s must be finite and nonnegative");
  for (const auto &seg : chain_.segments)
    reach_ += seg.pose(0).p.Norm();
}

void CartesianServo::reset_velocity_filter() {
  velocity_input_.fill(0.);
  velocity_filtered_.fill(0.);
}

double CartesianServo::clearance(const KDL::Vector &p) const {
  const double x = p.x() - table_[0], y = p.y() - table_[1];
  const double c = std::cos(table_[4]), s = std::sin(table_[4]);
  const double surface_z = table_[5] + table_[6]*x + table_[7]*y;
  const double normal_length = std::hypot(1., std::hypot(table_[6], table_[7]));
  return std::min({table_[2] - std::abs(c*x + s*y), table_[3] - std::abs(-s*x + c*y),
                   (p.z() - surface_z) / normal_length});
}

KDL::Frame CartesianServo::target(const geometry_msgs::msg::Pose &pose) const {
  const auto &p = pose.position;
  const auto &q = pose.orientation;
  KDL::Vector point(p.x, p.y, p.z);
  if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) || clearance(point) < 0.)
    throw std::invalid_argument("ServoL target outside table bounds");
  const double norm = std::hypot(std::hypot(q.x, q.y), std::hypot(q.z, q.w));
  if (!std::isfinite(norm) || std::abs(norm - 1.) > 1e-4)
    throw std::invalid_argument("Invalid ServoL quaternion");
  return {KDL::Rotation::Quaternion(q.x/norm, q.y/norm, q.z/norm, q.w/norm), point};
}

KDL::Frame CartesianServo::pose(const Joints &q) {
  KDL::Frame result;
  if (fk_.JntToCart(joints(q), result) < 0)
    throw std::runtime_error("ServoL forward kinematics failed");
  return result;
}

void CartesianServo::check_segment(const Joints &from, const Joints &to) {
  // Bound displacement from the segment midpoint along a linear joint step.
  double travel = 0.;
  Joints middle{};
  for (size_t j = 0; j < 6; ++j) {
    travel += std::abs(to[j] - from[j]);
    middle[j] = (from[j] + to[j]) * .5;
  }
  if (clearance(pose(middle).p) < reach_ * travel * .5)
    throw std::runtime_error("ServoL joint segment reaches the calibrated table boundary");
}

trajectory::Point CartesianServo::step(const Joints &ref, const Joints &measured, const Joints &velocity,
                                       const KDL::Frame &start, const KDL::Frame &goal, double elapsed,
                                       const Joints &vmax, const Joints &amax, double dt, double max_lead) {
  if (clearance(pose(measured).p) < 0.)
    throw std::runtime_error("Measured TCP outside the calibrated table");
  KDL::Jacobian jac(6);
  if (jac_solver_.JntToJac(joints(ref), jac) < 0)
    throw std::runtime_error("ServoL Jacobian failed");
  Eigen::Matrix<double, 6, 6> scaled = jac.data;
  scaled.topRows<3>() /= .4;  // Same characteristic length and threshold as Planner.check_pose.
  Eigen::JacobiSVD<Eigen::Matrix<double, 6, 6>> svd(scaled, Eigen::ComputeFullU | Eigen::ComputeFullV);
  const auto &sigma = svd.singularValues();
  if (sigma.minCoeff() < .025)
    throw std::runtime_error("ServoL near joint singularity");
  // Linear translation and shortest-arc rotation over one policy interval.
  constexpr double horizon = .1;
  const auto feed = KDL::diff(start, goal, horizon);
  const auto waypoint = KDL::addDelta(start, feed, std::clamp(elapsed, 0., horizon));
  auto twist = KDL::diff(pose(ref), waypoint, horizon);
  if (elapsed < horizon)
    twist = twist + feed;
  const double speed_scale = 1. / std::max({1., twist.vel.Norm() / .72, twist.rot.Norm() / 1.});
  // Blend successive Cartesian velocity requests before enforcing joint limits.
  // Two cascaded first-order stages ramp acceleration at a velocity discontinuity.
  const double blend = velocity_smoothing_s_ == 0. ? 1. : -std::expm1(-dt / velocity_smoothing_s_);
  Eigen::Matrix<double, 6, 1> desired;
  for (unsigned j = 0; j < 6; ++j) {
    velocity_input_[j] += blend * (twist[j]*speed_scale - velocity_input_[j]);
    velocity_filtered_[j] += blend * (velocity_input_[j] - velocity_filtered_[j]);
    desired[j] = velocity_filtered_[j] / (j < 3 ? .4 : 1.);
  }
  // Resolve a damped Cartesian velocity towards the approved endpoint.
  Eigen::Matrix<double, 6, 1> dq = svd.matrixV() *
      (sigma.array() / (sigma.array().square() + .01*.01)).matrix().asDiagonal() *
      svd.matrixU().transpose() * desired;
  double fraction = 1.;
  for (size_t j = 0; j < 6; ++j) {
    // Leave room for the next step and braking even if feedback stops moving.
    // Only the distance in the requested direction constrains this axis.
    if (dq[j] == 0.)
      continue;
    const double direction = dq[j] > 0. ? 1. : -1.;
    // Round the braking boundary toward the measurement.
    const double bound = std::nextafter(measured[j] + direction * max_lead, measured[j]);
    const double room = std::max(0., direction * (bound - ref[j]));
    const double dv = amax[j] * dt;
    // v*dt + v^2/(2*a) <= room, in a form stable near zero room.
    const double braking_speed = 2. * amax[j] * room / (std::sqrt(dv*dv + 2.*amax[j]*room) + dv);
    fraction = std::min(fraction, std::min(vmax[j], braking_speed) / std::abs(dq[j]));
  }
  trajectory::Point next{};
  for (size_t j = 0; j < 6; ++j) {
    next.acceleration[j] = std::clamp((dq[j]*fraction - velocity[j])/dt, -amax[j], amax[j]);
    next.velocity[j] = velocity[j] + next.acceleration[j]*dt;
    next.position[j] = ref[j] + next.velocity[j]*dt;
  }
  check_segment(ref, next.position);
  return next;
}
}

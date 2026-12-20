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
                               const std::vector<double> &workspace, double wrist_min, double wrist_max,
                               double velocity_smoothing_s,
                               const std::vector<double> &tool_envelope)
    : chain_(tcp_chain(urdf, names)), fk_(chain_), jac_solver_(chain_), table_(workspace),
      wrist_min_(wrist_min), wrist_max_(wrist_max), velocity_smoothing_s_(velocity_smoothing_s) {
  // Leave half a degree for wrist tracking error. The driver still checks
  // every command and feedback sample against the full configured limits.
  constexpr double margin = 0.008726646259971648;
  wrist_min_ += margin;
  wrist_max_ -= margin;
  if (!std::isfinite(wrist_min_) || !std::isfinite(wrist_max_) || wrist_min_ >= wrist_max_)
    throw std::invalid_argument("Invalid ServoL wrist bounds");
  if (table_.size() != 8 || !std::all_of(table_.begin(), table_.end(), [](double v){return std::isfinite(v);})
      || table_[2] <= 0 || table_[3] <= 0)
    throw std::invalid_argument("Invalid ServoL table bounds");
  if (!std::isfinite(velocity_smoothing_s_) || velocity_smoothing_s_ < 0.)
    throw std::invalid_argument("servol.velocity_smoothing_s must be finite and nonnegative");
  for (const auto &seg : chain_.segments)
    reach_ += seg.pose(0).p.Norm();
  if (tool_envelope.size() % 3 ||
      !std::all_of(tool_envelope.begin(), tool_envelope.end(), [](double v){return std::isfinite(v);}))
    throw std::invalid_argument("Invalid ServoL gripper envelope");
  double radius = 0.;
  for (size_t i = 0; i < tool_envelope.size(); i += 3) {
    tool_.emplace_back(tool_envelope[i], tool_envelope[i+1], tool_envelope[i+2]);
    radius = std::max(radius, tool_.back().Norm());
  }
  reach_ += radius;
}

void CartesianServo::reset_velocity_filter() {
  velocity_input_.fill(0.);
  velocity_filtered_.fill(0.);
}

double CartesianServo::clearance(const KDL::Frame &frame) const {
  const auto &p = frame.p;
  const double x = p.x() - table_[0], y = p.y() - table_[1];
  const double c = std::cos(table_[4]), s = std::sin(table_[4]);
  const double surface_z = table_[5] + table_[6]*x + table_[7]*y;
  const double normal_length = std::hypot(1., std::hypot(table_[6], table_[7]));
  const KDL::Vector normal = KDL::Vector(-table_[6], -table_[7], 1.) / normal_length;
  const KDL::Vector tool_normal = frame.M.Inverse() * normal;
  double tool_offset = 0.;
  for (const auto &point : tool_)
    tool_offset = std::min(tool_offset, KDL::dot(point, tool_normal));
  return std::min({table_[2] - std::abs(c*x + s*y), table_[3] - std::abs(-s*x + c*y),
                   (p.z() - surface_z) / normal_length + tool_offset});
}

KDL::Frame CartesianServo::target(const geometry_msgs::msg::Pose &pose) const {
  const auto &p = pose.position;
  const auto &q = pose.orientation;
  KDL::Vector point(p.x, p.y, p.z);
  if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
    throw std::invalid_argument("Invalid ServoL target position");
  const double norm = std::hypot(std::hypot(q.x, q.y), std::hypot(q.z, q.w));
  if (!std::isfinite(norm) || std::abs(norm - 1.) > 1e-4)
    throw std::invalid_argument("Invalid ServoL quaternion");
  const KDL::Frame result{KDL::Rotation::Quaternion(q.x/norm, q.y/norm, q.z/norm, q.w/norm), point};
  if (clearance(result) < 0.)
    throw std::invalid_argument("ServoL target TCP or gripper outside table clearance");
  return result;
}

KDL::Frame CartesianServo::pose(const Joints &q) {
  KDL::Frame result;
  if (fk_.JntToCart(joints(q), result) < 0)
    throw std::runtime_error("ServoL forward kinematics failed");
  return result;
}

bool CartesianServo::segment_clear(const Joints &from, const Joints &to, double start_clearance) {
  // Along a linear joint step, a point's acceleration with respect to the
  // segment fraction is bounded by reach * total_joint_travel^2. The maximum
  // deviation from its endpoint chord is one eighth of that bound.
  double travel = 0.;
  for (size_t j = 0; j < 6; ++j) {
    travel += std::abs(to[j] - from[j]);
  }
  return std::min(start_clearance, clearance(pose(to))) >= reach_ * travel * travel / 8.;
}

std::optional<trajectory::Point> CartesianServo::brake(const Joints &ref, const Joints &measured,
                                      const Joints &velocity, const Joints &amax, double dt, double max_lead) {
  if (clearance(pose(measured)) < 0.)
    throw std::runtime_error("Measured TCP or gripper outside calibrated table clearance");
  trajectory::Point next{};
  for (size_t j = 0; j < 6; ++j) {
    const double change = amax[j] * dt;
    next.acceleration[j] = std::clamp(-velocity[j] / dt, -amax[j], amax[j]);
    next.velocity[j] = std::copysign(std::max(0., std::abs(velocity[j]) - change), velocity[j]);
    next.position[j] = ref[j] + next.velocity[j] * dt;
    if (std::abs(next.position[j] - measured[j]) > max_lead)
      return std::nullopt;
  }
  if (!segment_clear(ref, next.position, clearance(pose(ref))))
    return std::nullopt;
  return next;
}

std::optional<trajectory::Point> CartesianServo::step(const Joints &ref, const Joints &measured, const Joints &velocity,
                                       const KDL::Frame &start, const KDL::Frame &goal, double elapsed,
                                       const Joints &vmax, const Joints &amax, double dt, double max_lead) {
  if (clearance(pose(measured)) < 0.)
    throw std::runtime_error("Measured TCP or gripper outside calibrated table clearance");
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
  const auto reference_pose = pose(ref);
  auto twist = KDL::diff(reference_pose, waypoint, horizon);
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
    double bound = std::nextafter(measured[j] + direction * max_lead, measured[j]);
    if (j == 5)
      bound = direction > 0. ? std::min(bound, wrist_max_) : std::max(bound, wrist_min_);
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
  const double start_clearance = clearance(reference_pose);
  if (segment_clear(ref, next.position, start_clearance))
    return next;

  // Shorten the requested step while retaining the same swept clearance check.
  // A scalar below this floor would exceed at least one joint acceleration limit.
  double lower = 0.;
  for (size_t j = 0; j < 6; ++j) {
    if (next.velocity[j] == 0.)
      continue;
    const double directed_speed = std::copysign(1., next.velocity[j]) * velocity[j];
    lower = std::max(lower, (directed_speed - amax[j] * dt) / std::abs(next.velocity[j]));
  }
  auto clipped = [&](double scale) {
    trajectory::Point point{};
    for (size_t j = 0; j < 6; ++j) {
      point.velocity[j] = next.velocity[j] * scale;
      point.position[j] = ref[j] + point.velocity[j] * dt;
      point.acceleration[j] = (point.velocity[j] - velocity[j]) / dt;
    }
    return point;
  };
  double upper = 1.;
  auto safe = clipped(lower);
  if (lower >= upper || !segment_clear(ref, safe.position, start_clearance))
    return std::nullopt;
  for (int i = 0; i < 10; ++i) {
    const double middle = (lower + upper) * .5;
    const auto candidate = clipped(middle);
    if (segment_clear(ref, candidate.position, start_clearance)) {
      safe = candidate;
      lower = middle;
    } else {
      upper = middle;
    }
  }
  for (size_t j = 0; j < 6; ++j) {
    if (std::abs(safe.acceleration[j]) > amax[j])
      return std::nullopt;
  }
  return safe;
}
}

#include "cartesian_servo.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

using iimt_ros2_driver::CartesianServo;

int main(int argc, char **argv) {
  if (argc != 2)
    throw std::runtime_error("Expected the CI-05 URDF path");
  std::ifstream file(argv[1]);
  std::string urdf((std::istreambuf_iterator<char>(file)), {});
  urdf.insert(urdf.rfind("</robot>"), R"(
    <link name="gripper_tcp"/>
    <joint name="test_tcp" type="fixed">
      <parent link="flange"/><child link="gripper_tcp"/>
      <origin xyz="0 0 0.24751" rpy="0 0 1.57079632679"/>
    </joint>
  )");
  const std::vector<std::string> names{"joint1", "joint2", "joint3", "joint4", "joint5", "joint6"};
  const std::vector<double> tool{0., 0., .019};
  const CartesianServo::Joints q{2.329422, -1.310552, 1.752916, -1.996063, -1.697439, .326511};
  const CartesianServo::Joints speed{2., 2., 2., 2., 2., 2.};
  const CartesianServo::Joints acceleration{200., 200., 200., 200., 200., 200.};
  const CartesianServo::Joints rest{};
  constexpr double dt = .008;
  auto jaw_z = [](const KDL::Frame &tcp) { return (tcp * KDL::Vector(0., 0., .019)).z(); };
  CartesianServo open(urdf, names, {0., 0., 2., 2., 0., -1., 0., 0.}, 0., tool);
  const auto start = open.pose(q);
  auto goal = start;
  goal.p.z(goal.p.z() - .05);
  const auto free = open.step(q, q, rest, start, goal, .1, speed, acceleration, dt, .08);
  if (!free || jaw_z(open.pose(free->position)) >= jaw_z(start))
    throw std::runtime_error("The test step must move downward");

  const double clear_floor = jaw_z(open.pose(free->position)) - .005;
  CartesianServo near(urdf, names, {start.p.x(), start.p.y(), .66, .36, 0., clear_floor, 0., 0.}, 0., tool);
  const auto clear = near.step(q, q, rest, start, goal, .1, speed, acceleration, dt, .08);
  if (!clear || clear->position != free->position)
    throw std::runtime_error("A step with 5 mm of jaw clearance must keep its requested motion");

  const double floor = .5 * (jaw_z(start) + jaw_z(open.pose(free->position)));
  const std::vector<double> workspace{start.p.x(), start.p.y(), .66, .36, 0., floor, 0., 0.};
  CartesianServo guard(urdf, names, workspace, 0., tool);
  const auto clipped = guard.step(q, q, rest, start, goal, .1, speed, acceleration, dt, .08);
  if (!clipped || !(floor <= jaw_z(guard.pose(clipped->position)) &&
                    jaw_z(guard.pose(clipped->position)) < jaw_z(start)))
    throw std::runtime_error("The table guard must shorten the step before the jaws reach the plane");
  const CartesianServo::Joints slow_braking{.01, .01, .01, .01, .01, .01};
  if (guard.step(q, q, free->velocity, start, goal, .1, speed, slow_braking, dt, .08))
    throw std::runtime_error("A step that cannot be clipped within acceleration limits must request a pause");
  const auto braking = open.brake(q, q, free->velocity, slow_braking, dt, .08);
  if (!braking)
    throw std::runtime_error("Brake step should fit in the open workspace");
  for (size_t j = 0; j < q.size(); ++j) {
    const double expected = std::max(0., std::abs(free->velocity[j]) - slow_braking[j] * dt);
    if (std::abs(std::abs(braking->velocity[j]) - expected) > 1e-12 ||
        braking->velocity[j] * free->velocity[j] < 0.)
      throw std::runtime_error("Brake step must decelerate without reversing direction");
  }
  if (guard.brake(q, q, free->velocity, slow_braking, dt, .08))
    throw std::runtime_error("A braking step crossing the table boundary must be rejected");
  if (open.brake(q, q, free->velocity, slow_braking, dt, 1e-8))
    throw std::runtime_error("A braking step exceeding the feedback lead limit must be rejected");
  const auto held = open.brake(q, q, rest, slow_braking, dt, .08);
  if (!held || held->position != q || held->velocity != rest)
    throw std::runtime_error("Braking at rest must hold the dispatched position");
  std::cout << "Table clipping and checked braking verified\n";
}

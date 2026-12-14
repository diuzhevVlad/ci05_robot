#!/usr/bin/env python3
"""Exercise real ROS action/error paths against test-only, network-free SDK symbols."""

import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest

# Deliberately independent of the user's running launch/domain.
os.environ["ROS_DOMAIN_ID"] = "219"
os.environ["ROS_LOCALHOST_ONLY"] = "1"

import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint

EXECUTABLE = sys.argv.pop(1)
NAMES = [
    "right_" + name
    for name in (
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
    )
]


class DriverErrorsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def wait(self, future, node, timeout=8.0):
        rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
        self.assertTrue(future.done(), "ROS action future timed out")
        return future.result()

    def run_case(
        self, name, fixture, *, path_tolerance=None, target=0.1, start=0.0,
        cancel=False, smooth=False, native=False, linear=False, handoff=False, wrist_target=0.0
    ):
        namespace = f"/driver_error_test_{os.getpid()}_{name}"
        environment = os.environ.copy()
        for key in ("STOP_FAIL", "CLEAR_FAIL", "SERVO_FAIL", "FOLLOW_COMMAND", "OSCILLATE",
                    "DELAY_SERVO", "MOVEJ_FAIL", "MOVEL_BRANCH", "NATIVE_SETTLING", "NATIVE_UNSETTLED",
                    "HANDOFF_STOP", "HANDOFF_INITIAL_STOP", "HANDOFF_STUCK"):
            environment[f"IIMT_TEST_{key}"] = str(int(key in fixture))
        environment["IIMT_TEST_NATIVE_STANDBY"] = str(int((native or linear) and not handoff))
        command = [EXECUTABLE, "--ros-args", "-r", f"__ns:={namespace}"]
        for key, value in {
            "joint_prefix": "right_",
            "robot_ip": "127.0.0.1",
            "enable_motion": "true",
            "native_movej.enabled": str(native).lower(),
            "native_movel.enabled": str(linear).lower(),
            "use_mock_hardware": "false",
            "feedback_transport": "sdk",
            "command_rate": "100.0",
            "read_rate": "100.0",
            "state_timeout": "1.0",
            "max_lateness": "0.3",
            "goal_tolerance": "0.001",
            "goal_time_tolerance": "0.8" if "DELAY_SERVO" in fixture else "0.2",
        }.items():
            command.extend(["-p", f"{key}:={value}"])
        if path_tolerance is not None:
            command.extend(["-p", f"path_tolerance:={path_tolerance}"])
        node = rclpy.create_node("client", namespace=namespace)
        samples = []
        subscription = node.create_subscription(
            JointState, "joint_states", samples.append, qos_profile_sensor_data
        )
        endpoint = "interruptible_trajectory" if smooth else "follow_joint_trajectory"
        if native:
            endpoint = "native_movej"
        if linear:
            endpoint = "native_movel"
        client = ActionClient(
            node, FollowJointTrajectory, "iimt_group_controller/" + endpoint
        )
        result = None
        with tempfile.TemporaryFile(mode="w+") as log, tempfile.TemporaryDirectory() as fixture_dir:
            trigger = Path(fixture_dir) / "start-settling-test"
            environment["IIMT_TEST_SETTLING_TRIGGER"] = str(trigger)
            process = subprocess.Popen(
                command, env=environment, stdout=log, stderr=subprocess.STDOUT
            )
            try:
                self.assertTrue(
                    client.wait_for_server(timeout_sec=8), "No driver action server"
                )
                deadline = time.monotonic() + 5
                while not samples and time.monotonic() < deadline:
                    rclpy.spin_once(node, timeout_sec=0.05)
                self.assertTrue(samples, "Driver did not publish fake SDK state")
                if fixture & {"NATIVE_SETTLING", "NATIVE_UNSETTLED"}:
                    trigger.touch()
                    deadline = time.monotonic() + .5
                    while abs(samples[-1].velocity[0]) <= .005 and time.monotonic() < deadline:
                        rclpy.spin_once(node, timeout_sec=.01)
                    self.assertTrue(abs(samples[-1].velocity[0]) > .005, "Expected unsettled state at goal send")
                goal = FollowJointTrajectory.Goal()
                goal.trajectory.joint_names = NAMES
                for t, q in ((0, start), (0.8, target)):
                    point = JointTrajectoryPoint()
                    point.positions = [q, 0.0, 0.0, 0.0, 0.0, wrist_target if t else 0.0]
                    point.time_from_start.sec = int(t)
                    point.time_from_start.nanosec = round((t - int(t)) * 1e9)
                    goal.trajectory.points.append(point)
                handle = self.wait(client.send_goal_async(goal), node)
                if handle.accepted:
                    if cancel:
                        # Let at least a few commands execute before requesting stop.
                        until = time.monotonic() + 0.15
                        while time.monotonic() < until:
                            rclpy.spin_once(node, timeout_sec=0.01)
                        canceled = self.wait(handle.cancel_goal_async(), node)
                        self.assertEqual(len(canceled.goals_canceling), 1)
                    result = self.wait(handle.get_result_async(), node)
                    if native and cancel:
                        following = self.wait(client.send_goal_async(goal), node)
                        self.assertFalse(following.accepted, "A new goal took ownership before MoveJ returned")
                    if smooth and cancel:
                        distances = [sample.position[0] for sample in samples]
                        self.assertGreater(distances[-1], start + .01)
                        self.assertLess(distances[-1], target - .01)
                        self.assertEqual(distances[-1], distances[-3])
                    if name == "stop":
                        time.sleep(.8)  # Observe the fixture transitioning after the action has aborted.
            finally:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
                client.destroy()
                node.destroy_subscription(subscription)
                node.destroy_node()
            log.seek(0)
            output = log.read()
        self.assertEqual(process.returncode, 0, output)
        return result, output

    def test_native_movej_dispatches_once_and_waits_for_feedback(self):
        response, log = self.run_case("native", {"FOLLOW_COMMAND"}, native=True)
        self.assertEqual(response.status, 4)
        self.assertEqual(
            log.count("fixture: movej v=16.0 a=60.0 j=100.0 r=0.0 t=0.0 blocking=1 timeout=30"),
            1, log)
        self.assertNotIn("fixture: final setpoint", log)
        self.assertNotIn("fixture: stop", log)

    def test_native_movej_can_cancel_and_clears_after_sdk_failure(self):
        response, log = self.run_case("native_cancel", set(), native=True, cancel=True)
        self.assertEqual(response.status, 5)
        self.assertEqual(log.count("fixture: movej"), 1)
        self.assertIn("fixture: stop", log)
        self.assertIn("fixture: clear", log)
        self.assertLess(log.index("fixture: stop"), log.index("fixture: SDK MoveJ returned"))
        response, log = self.run_case("native_fail", {"MOVEJ_FAIL"}, native=True)
        self.assertEqual(response.status, 6)
        self.assertIn("API_Movej failed", response.result.error_string)
        self.assertIn("fixture: stop", log)
        self.assertIn("fixture: clear", log)

    def test_native_movej_rejects_a_goal_outside_the_configured_span(self):
        response, log = self.run_case("native_span", set(), native=True, target=.23)
        self.assertIsNone(response)
        self.assertIn("Native MoveJ exceeds the configured joint span", log)
        self.assertNotIn("fixture: movej", log)

    def test_native_movej_allows_one_wrist_roll_without_relaxing_mixed_moves(self):
        response, log = self.run_case("wrist_only", {"FOLLOW_COMMAND"}, native=True, target=0., wrist_target=.785)
        self.assertEqual(response.status, 4, log)
        self.assertEqual(log.count("fixture: movej v="), 1, log)
        for name, target, wrist in (("mixed_wrist", .05, .785), ("wrist_span", 0., .81)):
            with self.subTest(name=name):
                response, log = self.run_case(name, set(), native=True, target=target, wrist_target=wrist)
                self.assertIsNone(response)
                self.assertIn("Native MoveJ exceeds the configured joint span", log)
                self.assertNotIn("fixture: movej", log)

    def test_native_movel_uses_controller_ik_before_dispatch(self):
        response, log = self.run_case("native_linear", {"FOLLOW_COMMAND"}, linear=True)
        self.assertEqual(response.status, 4, log)
        self.assertEqual(log.count(
            "fixture: movel tool_v=200.0 tool_a=1000.0 r=0.0 blocking=0 timeout=0"), 1)
        response, log = self.run_case("native_linear_branch", {"MOVEL_BRANCH"}, linear=True)
        self.assertEqual(response.status, 6, log)
        self.assertIn("Native MoveL path check: controller line leaves the checked IK branch",
                      response.result.error_string)
        self.assertNotIn("fixture: movel", log)
        self.assertNotIn("fixture: stop", log)

    def test_native_waits_for_quiet_feedback_without_dispatching_early(self):
        response, log = self.run_case("native_settling", {"FOLLOW_COMMAND", "NATIVE_SETTLING"}, linear=True)
        self.assertEqual(response.status, 4, log)
        self.assertEqual(log.count("fixture: movel"), 1, log)
        self.assertLess(log.index("fixture: feedback settled"), log.index("fixture: movel"))

    def test_native_rejects_sustained_motion_and_shifted_start(self):
        response, log = self.run_case("native_unsettled", {"NATIVE_UNSETTLED"}, linear=True)
        self.assertEqual(response.status, 6, log)
        self.assertIn("Native motion start did not settle", response.result.error_string)
        self.assertIn("velocity_rad_s=", response.result.error_string)
        self.assertNotIn("fixture: movel", log)
        response, log = self.run_case("native_shifted_start", set(), native=True, start=.02)
        self.assertEqual(response.status, 6, log)
        self.assertIn("Native motion start position changed", response.result.error_string)
        self.assertNotIn("fixture: movej", log)

    def test_native_movel_hands_off_idle_autorun_before_dispatch(self):
        response, log = self.run_case("native_linear_handoff", {"FOLLOW_COMMAND"},
                                      linear=True, handoff=True)
        self.assertEqual(response.status, 4, log)
        self.assertLess(log.index("fixture: stop"), log.index("fixture: clear"))
        self.assertLess(log.index("fixture: clear"), log.index("fixture: movel"))

    def test_native_movel_waits_through_stop_until_standby(self):
        for flag, handoff_commands in (("HANDOFF_STOP", 1), ("HANDOFF_INITIAL_STOP", 0)):
            with self.subTest(flag=flag):
                response, log = self.run_case(flag.lower(), {"FOLLOW_COMMAND", flag}, linear=True, handoff=True)
                self.assertEqual(response.status, 4, log)
                self.assertEqual(log.count("fixture: stop"), handoff_commands, log)
                self.assertEqual(log.count("fixture: clear"), handoff_commands, log)
                self.assertLess(log.index("fixture: robot status 17"), log.index("fixture: robot status 4"))
                self.assertLess(log.index("fixture: robot status 4"), log.index("fixture: movel"))

    def test_native_movel_times_out_if_controller_stays_stopped(self):
        response, log = self.run_case("handoff_stuck", {"HANDOFF_STUCK"}, linear=True, handoff=True)
        self.assertEqual(response.status, 6, log)
        self.assertIn("Controller did not reach standby within 3 s after handoff, status=17",
                      response.result.error_string)
        self.assertEqual(log.count("fixture: stop"), 1, log)
        self.assertEqual(log.count("fixture: clear"), 1, log)
        self.assertNotIn("fixture: movel", log)

    def assert_snapshot(self, message):
        for field in (
            "arm=right",
            "feedback_stamp_ns=",
            "feedback_age_s=",
            "feedback_fresh=",
        ):
            self.assertIn(field, message)
        for joint in NAMES:
            self.assertIn(joint, message)

    def assert_joint_error(self, message):
        for field in (
            "joint=right_joint1",
            "sdk_axis=1",
            "desired_rad=",
            "actual_rad=",
            "error_rad=",
            "abs_error_rad=",
            "tolerance_rad=",
        ):
            self.assertIn(field, message)

    def joint_values(self, message):
        match = re.search(
            r"joint=right_joint1 sdk_axis=1 desired_rad=([-+0-9.e]+) "
            r"actual_rad=([-+0-9.e]+) error_rad=([-+0-9.e]+) "
            r"abs_error_rad=([-+0-9.e]+)(?: tolerance_rad=([-+0-9.e]+))?",
            message,
        )
        self.assertIsNotNone(match, message)
        return tuple(
            float(value) if value is not None else None for value in match.groups()
        )

    def test_path_failure_preserved_when_stop_fails(self):
        response, _ = self.run_case("path", {"STOP_FAIL"}, path_tolerance=0.015)
        self.assertIsNotNone(response)
        self.assertEqual(response.status, 6)  # STATUS_ABORTED
        message = response.result.error_string
        for field in (
            "original_code=-4",
            "original_reason=",
            "Path",
            "stop_failure=",
            "Stop=false",
            "Clear=true",
            "physical stop is NOT confirmed",
        ):
            self.assertIn(field, message)
        self.assert_joint_error(message)
        self.assert_snapshot(message)
        desired, actual, error, absolute, tolerance = self.joint_values(message)
        self.assertEqual(actual, 0.0)
        self.assertGreater(desired, actual)
        self.assertAlmostEqual(error, desired - actual, places=6)
        self.assertAlmostEqual(absolute, abs(error), places=6)
        self.assertAlmostEqual(tolerance, 0.015, places=6)
        self.assertGreater(absolute, tolerance)

    def test_goal_failure_preserved_when_clear_fails(self):
        response, _ = self.run_case("goal", {"CLEAR_FAIL"})
        self.assertIsNotNone(response)
        self.assertEqual(response.status, 6)
        message = response.result.error_string
        for field in (
            "original_code=-5",
            "original_reason=",
            "Stop=true",
            "Clear=false",
        ):
            self.assertIn(field, message)
        self.assert_joint_error(message)
        self.assert_snapshot(message)

    def test_failed_cancel_reports_stop_state(self):
        response, log = self.run_case("stop", {"STOP_FAIL"}, target=0.0, cancel=True)
        samples = re.findall(r"Stop observation elapsed_s=([\d.]+) RobotStatus=(\d+) ProgramState=(\w+) l_arm", log)
        self.assertEqual(samples[0][1:], ("12", "PLAYING"))
        self.assertTrue(any(float(t) >= .25 and (s, p) == ("4", "STOPPED") for t, s, p in samples))
        self.assertIsNotNone(response)
        self.assertEqual(response.status, 6)
        message = response.result.error_string
        for field in (
            "original_code=0",
            "Stop=false",
            "stop_ms=",
            "clear_ms=",
            "post_clear_status=12",
            "post_clear_error_code=unavailable",
            "joint_cause=not_reported_by_sdk",
        ):
            self.assertIn(field, message)
        self.assert_snapshot(message)
        desired, actual, error, absolute, _ = self.joint_values(message)
        self.assertEqual((desired, actual, error, absolute), (0.0, 0.0, 0.0, 0.0))

    def test_start_mismatch_rejection_logs_angles(self):
        response, output = self.run_case("start", set(), start=0.1)
        self.assertIsNone(response)
        self.assertIn("Reject trajectory", output)
        self.assertIn("Start position mismatch", output)
        self.assert_joint_error(output)
        self.assertIn("arm=right", output)

    def test_servoj_failure_has_snapshot_not_invented_joint_cause(self):
        response, _ = self.run_case("servo", {"SERVO_FAIL"})
        self.assertIsNotNone(response)
        self.assertEqual(response.status, 6)
        message = response.result.error_string
        self.assertIn("API_Servoj failed", message)
        self.assertIn("joint_cause=not_reported_by_sdk", message)
        self.assert_snapshot(message)

    def test_healthy_following_sdk_succeeds(self):
        response, output = self.run_case("healthy", {"FOLLOW_COMMAND", "STOP_FAIL", "CLEAR_FAIL"})
        self.assertNotIn("fixture: stop", output)
        self.assertNotIn("fixture: clear", output)
        self.assertEqual(output.count("fixture: final setpoint"), 1, output)
        self.assertIsNotNone(response)
        self.assertEqual(response.status, 4)  # STATUS_SUCCEEDED
        self.assertEqual(response.result.error_code, 0)
        self.assertNotIn("stop_failure=", response.result.error_string)
        self.assertNotIn("physical stop is NOT confirmed", response.result.error_string)

    def test_default_path_tolerates_lag_and_waits_for_endpoint(self):
        # 0.33 s of fixture lag on a 0.30 rad/s ramp exceeds both former
        # tracking thresholds (0.05 rad by default, 0.08 rad for reset).
        response, output = self.run_case("lag", {"FOLLOW_COMMAND", "DELAY_SERVO"}, target=.24)
        self.assertEqual(response.status, 4)
        self.assertEqual(response.result.error_code, 0)
        self.assertNotIn("fixture: stop", output)

    def test_motion_inside_goal_tolerance_does_not_succeed(self):
        response, log = self.run_case("oscillate", {"FOLLOW_COMMAND", "OSCILLATE"})
        self.assertEqual(response.status, 6)
        self.assertEqual(response.result.error_code, -5)
        self.assertIn("fixture: stop", log)
        self.assertIn("fixture: clear", log)

    def test_smooth_cancel_settles_on_path_without_program_stop(self):
        response, log = self.run_case("brake", {"FOLLOW_COMMAND", "STOP_FAIL", "CLEAR_FAIL"},
                                      cancel=True, smooth=True)
        self.assertEqual(response.status, 5)
        self.assertEqual(response.result.error_code, 0)
        self.assertNotIn("fixture: stop", log)
        self.assertNotIn("fixture: clear", log)

    def test_interruptible_goal_reaches_original_endpoint_without_cancel(self):
        response, log = self.run_case("return", {"FOLLOW_COMMAND"}, smooth=True)
        self.assertEqual(response.status, 4)
        self.assertEqual(log.count("fixture: final setpoint"), 1)

    def test_healthy_cancel_retains_canceled_status(self):
        response, _ = self.run_case("cancel", {"FOLLOW_COMMAND"}, cancel=True)
        self.assertIsNotNone(response)
        self.assertEqual(response.status, 5)  # STATUS_CANCELED
        self.assertEqual(response.result.error_code, 0)
        self.assertIn("Canceled", response.result.error_string)
        self.assertNotIn("stop_failure=", response.result.error_string)


if __name__ == "__main__":
    unittest.main()

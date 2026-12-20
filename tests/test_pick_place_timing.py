import unittest
import json
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml
from scipy.interpolate import BPoly
from control_msgs.action import FollowJointTrajectory
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from moveit_msgs.msg import RobotState

from ci05_pick_place.detection import CUBE
from ci05_pick_place.motion_limits import REDUCED_JOINT_SPEED, REDUCED_TCP_SPEED
from ci05_pick_place.views import view_coverage
from ci05_pick_place.reset import reset
from ci05_pick_place.node import (
    MissingSurveyDetection, PickPlace, PickupPlanRejected, UnobservableCarry, WaitTimeout, is_movej_path,
)
from ci05_pick_place.surface import Surface
from ci05_pick_place.episode import at, demonstrate, grasp_orientation, lift_to_target, survey, visible_turn_time

from ci05_manipulator.model import assemble
from ci05_pick_place.pilz import CUBE_CONTACT_TOLERANCE, PilzPlanner, check_tabletop_travel, motion_request, pose_msg
from ci05_pick_place.planning import JOINT_SPEED, TCP_SPEED, Planner, rotation, scale_timing


class NativeMoveJPathTest(unittest.TestCase):
    def test_accepts_single_line_and_rejects_bends_and_reversal(self):
        start = np.zeros(6)
        end = np.array([.18, .12, -.06, 0., 0., 0.])
        path = np.array([start, end / 2, end])
        times = np.array([0., .5, 1.])
        velocities = np.array([start, 1.5 * end, start])
        accelerations = np.zeros_like(path)
        self.assertTrue(is_movej_path(path, times, velocities, accelerations, max_span=.19))
        self.assertFalse(is_movej_path(path, times, velocities, accelerations, max_span=.15))
        accelerations[1, 5] = .2  # A bend between knots on an otherwise straight path.
        self.assertFalse(is_movej_path(path, times, velocities, accelerations, max_span=.19))
        accelerations[1, 5] = 0.
        velocities[1] *= -1
        self.assertFalse(is_movej_path(path, times, velocities, accelerations, max_span=.19))
        velocities[1] = 0.
        self.assertFalse(is_movej_path(path, times, velocities, accelerations, max_span=.19))

    def test_recording_keeps_timed_action_for_the_same_joint_move(self):
        path = np.array([np.zeros(6), [.18, .12, -.06, 0., 0., 0.]])
        times = np.array([0., 1.])
        node = Mock()
        node.planner.movej_max_span = .19
        node.movel.server_is_ready.return_value = False
        node.movej.server_is_ready.return_value = True
        node.get_clock.return_value.now.return_value.nanoseconds = 0
        handle = Mock(accepted=True)
        handle.goal_id.uuid = bytes(16)
        result = Mock(status=4)
        result.result.error_code = 0
        for bag, client in ((None, node.movej), (Mock(), node.arm)):
            node.bag = bag
            with patch('ci05_pick_place.node.resolve', side_effect=[handle, result]):
                PickPlace.send_trajectory(node, path, times, np.zeros_like(path), np.zeros_like(path))
            goal = client.send_goal_async.call_args.args[0]
            self.assertEqual(len(goal.trajectory.points[-1].velocities), 6 if bag else 0)
        node.movej.send_goal_async.assert_called_once()
        node.arm.send_goal_async.assert_called_once()

    def test_checked_timed_turn_retains_bounds_and_uses_streamed_action(self):
        node = Mock(bag=None, native_only=True, timed_turns=True)
        node.planner.native_movej_span.return_value = .19
        node.get_clock.return_value.now.return_value.nanoseconds = 0
        path = np.array([np.zeros(6), [.10, .02, 0., 0., 0., 0.]])
        times = np.array([0., 3.])
        zeros = np.zeros_like(path)
        result = Mock(status=4, result=FollowJointTrajectory.Result())
        with patch('ci05_pick_place.node.resolve', side_effect=[Mock(accepted=True), result]):
            PickPlace.send_trajectory(node, path, times, zeros, zeros, native_movej=True)
        node.arm.send_goal_async.assert_called_once()
        node.movej.send_goal_async.assert_not_called()
        node.movel.send_goal_async.assert_not_called()
        self.assertEqual(node.arm.send_goal_async.call_args.args[0].trajectory.points[-1].time_from_start.sec, 3)
        with self.assertRaisesRegex(ValueError, 'checked native joint line'):
            PickPlace.send_trajectory(node, path * 3, times, zeros, zeros, native_movej=True)
        node.planner.continuous_turns = True
        with self.assertRaisesRegex(ValueError, 'between knots'):
            PickPlace.send_trajectory(node, path * 3, times, zeros, zeros, native_movej=True)
        node.timed_turns = False
        with self.assertRaisesRegex(ValueError, 'checked native joint line'):
            PickPlace.send_trajectory(node, path * 3, times, zeros, zeros, native_movej=True)

    def test_driver_fault_explains_goal_rejection(self):
        path = np.array([np.zeros(6), [.3, .2, -.1, 0., 0., 0.]])
        node = Mock(bag=None)
        node.movej.server_is_ready.return_value = False
        node.movel.server_is_ready.return_value = False
        node.sample.return_value = DiagnosticArray(status=[
            DiagnosticStatus(level=DiagnosticStatus.ERROR, message='Controller speed limit fault')])
        handle = Mock(accepted=False)
        with patch('ci05_pick_place.node.resolve', return_value=handle):
            with self.assertRaisesRegex(RuntimeError, 'Controller speed limit fault'):
                PickPlace.send_trajectory(node, path, np.array([0., 1.]), np.zeros_like(path))
        handle.cancel_goal_async.assert_not_called()

    def test_linear_preflight_decline_reuses_the_original_timed_path(self):
        start = np.zeros(6)
        path = np.array([start, [.10, 0., 0., 0., 0., 0.]])
        times = np.array([0., 1.])
        node = Mock(bag=None)
        node.movej.server_is_ready.return_value = False
        node.movel.server_is_ready.return_value = True
        node.planner.frames.side_effect = lambda q: ({'gripper_tcp': at(q[:3], np.eye(3))}, None)
        node.send_trajectory.side_effect = lambda *a, **kw: PickPlace.send_trajectory(node, *a, **kw)
        node.get_clock.return_value.now.return_value.nanoseconds = 0
        handle = Mock(accepted=True)
        rejected = Mock(status=6, result=FollowJointTrajectory.Result(
            error_code=FollowJointTrajectory.Result.INVALID_GOAL,
            error_string='original_reason=Native MoveL path check: controller line leaves the checked IK branch'))
        success = Mock(status=4, result=FollowJointTrajectory.Result())
        with patch('ci05_pick_place.node.resolve', side_effect=[handle, rejected, handle, success]):
            node.send_trajectory(path, times, np.zeros_like(path), np.zeros_like(path))
        assert node.movel.send_goal_async.call_args.args[0].trajectory == node.arm.send_goal_async.call_args.args[0].trajectory

    def test_native_only_decline_does_not_send_a_streamed_goal(self):
        path = np.array([np.zeros(6), [.10, 0., 0., 0., 0., 0.]])
        node = Mock(bag=None, native_only=True)
        handle = Mock(accepted=True)
        rejected = Mock(status=6, result=FollowJointTrajectory.Result(
            error_code=FollowJointTrajectory.Result.INVALID_GOAL,
            error_string='original_reason=Native MoveL path check: controller line leaves the checked IK branch'))
        with patch('ci05_pick_place.node.resolve', side_effect=[handle, rejected]):
            with self.assertRaisesRegex(RuntimeError, 'controller line leaves the checked IK branch'):
                PickPlace.send_trajectory(node, path, np.array([0., 1.]), np.zeros_like(path), np.zeros_like(path))
        node.movel.send_goal_async.assert_called_once()
        node.arm.send_goal_async.assert_not_called()
        node.movej.send_goal_async.assert_not_called()
        node.retreat.send_goal_async.assert_not_called()


class CarryViewTest(unittest.TestCase):
    def setUp(self):
        self.node = Mock()
        self.node.planner.frames.side_effect = lambda q, opening=1.: (
            {'gripper_tcp': at(q[:3], np.eye(3))}, None)
        self.node.planner.execution_timing.side_effect = lambda motion, *, reduced_speed=False: motion
        self.node.planner.geometry = {}
        self.node.planner.workspace = dict(center=[.4, .15], yaw=0.,
                                           table_plane=dict(origin_xy=[0., 0.], z_m=0., slope_xy=[0., 0.]))
        self.node.planner.lower, self.node.planner.upper = -np.ones(6)*3., np.ones(6)*3.
        mount = at([.03, 0., .06], np.diag([1., -1., -1.]))
        k = np.array([[500., 0., 320.], [0., 500., 240.], [0., 0., 1.]])
        self.node.wrist_model = mount, (k, np.zeros(5), 640, 480)
        self.grasp = at([.4, .1, .027], np.eye(3))

    def test_blended_retreat_reveals_a_target_behind_the_gripper(self):
        def prepare(start, steps, opening, *, neutral_carry):
            self.assertTrue(neutral_carry)
            q = np.zeros((1 + len(steps), 6))
            q[0, :3] = start[:3]
            for row, (kind, waypoint) in zip(q[1:], steps):
                self.assertEqual(kind, 'LIN')
                row[:3] = waypoint[:3, 3]
            np.testing.assert_allclose(q[1, :2], q[0, :2])
            return q, np.arange(len(q), dtype=float), np.zeros_like(q), np.zeros_like(q)

        def path(distance):
            cube = self.grasp[:3, 3] - [0., 0., .007]
            target = cube + [0., -distance, -.02]
            approach = [('LIN', at(target + [0., 0., .10], np.eye(3)))]
            _, motion, turn = lift_to_target(self.node, prepare, np.r_[self.grasp[:3, 3], 0., 0., 0.],
                                          self.grasp, cube, 0., target, 0., 0., .375, approach)
            self.assertGreaterEqual(turn, .25)
            return motion[0]

        near = path(.03)
        self.assertAlmostEqual(near[1, 2], self.grasp[2, 3] + .04)
        far = path(.17)
        # At a fixed XY the paper is below the usable wrist image even at maximum lift.
        camera = at(self.grasp[:3, 3] + [0., 0., .273], np.eye(3)) @ self.node.wrist_model[0]
        nearest_corner = self.grasp[:3, 3] + [0., -.17 + .045, -.027]
        self.assertEqual(view_coverage(camera, nearest_corner[None], *self.node.wrist_model[1]), 0.)
        self.assertEqual(len(far), 4)
        self.assertLess(far[2, 1], far[1, 1] - .04)
        self.assertGreater(far[2, 2], far[1, 2])
        with self.assertRaises(UnobservableCarry):
            path(.65)

    def test_visibility_is_required_before_target_turn_but_not_before_backoff(self):
        q = np.zeros((4, 6))
        q[:, :3] = self.grasp[:3, 3] + [[0., 0., 0.], [0., 0., .06], [0., -.10, .16], [.12, -.02, .10]]
        v = np.zeros_like(q)
        v[1, 2] = .04
        motion = q, np.arange(4.), v, np.zeros_like(q)
        def turn(visible):
            return visible_turn_time(self.node.planner, motion, .375, q[2, :3], .008, visible)
        early = turn(lambda frames: frames['gripper_tcp'][1, 3] < self.grasp[1, 3] - .01)
        self.assertGreater(early, 1.)
        self.assertLess(early, 2.)
        self.assertIsNone(turn(lambda frames: frames['gripper_tcp'][1, 3] < self.grasp[1, 3] - .094))

    def test_commanded_wrist_is_zero_through_transfer_and_release(self):
        planner = self.node.planner
        planner.frames.side_effect = lambda q, opening=1.: ({'gripper_tcp': at(q[:3], np.eye(3))}, np.eye(6))
        planner.tcp_reach = 1.
        planner.tcp_speed_bound.side_effect = lambda *args: Planner.tcp_speed_bound(planner, *args)
        q = np.zeros((7, 6))
        q[:, 2] = [0., .02, .04, .06, .08, .08, .04]
        q[4:, 0] = [.01, .08, .12]
        q[:, -1] = [-.35, -.20, -.05, .01, -.04, -.06, 0.]
        path, t, v, a = Planner.cartesian_trajectory(planner, q, .3, .18, 0., .4, np.arange(7.),
                                                     neutral_carry=True)
        curve = BPoly.from_derivatives(t, np.stack((path, v, a), axis=1))
        self.assertAlmostEqual(path[0, -1], -.35)
        for order in (0, 1, 2):
            np.testing.assert_allclose(curve(np.linspace(t[3], t[-1], 100), nu=order)[:, -1], 0., atol=1e-12)
        q[-1, -1] = .5
        with self.assertRaisesRegex(ValueError, 'release pose'):
            Planner.cartesian_trajectory(planner, q, .3, .18, 0., .4, np.arange(7.), neutral_carry=True)


class TabletopReplanTest(unittest.TestCase):
    def test_joint_winding_and_reversal_with_short_tcp_path(self):
        for angles in ([140.9, -267.9], [0., 95., 0.]):
            path = np.zeros((len(angles), 6))
            path[:, 0] = np.deg2rad(angles)
            with self.assertRaisesRegex(ValueError, 'joint1 travels'):
                check_tabletop_travel(path, np.zeros((len(path), 3)), .01)

    def test_tcp_detour_relative_to_commanded_waypoints(self):
        points = np.array([[0., 0., 0.], [.1, .2, 0.], [.2, 0., 0.]])
        with self.assertRaisesRegex(ValueError, 'TCP travels'):
            check_tabletop_travel(np.zeros((3, 6)), points, .2)
        check_tabletop_travel(np.zeros((3, 6)), points, .45)

    def test_retry_changes_geometry_and_preserves_goal(self):
        p = Mock()
        p.prefer_linear = False
        q, pose = np.zeros(6), np.eye(4)
        steps = [('PTP', pose)]
        p._route.side_effect = [ValueError('long turn'), 'short plan']
        self.assertEqual(PilzPlanner.route(p, q, steps, .01, .4, home=q), 'short plan')
        self.assertEqual([c.kwargs['linear'] for c in p._route.call_args_list], [False, True])
        for c in p._route.call_args_list:
            self.assertIs(c.args[1], steps)
            self.assertIs(c.args[-1], q)
        p.timed_motion.side_effect = ValueError('spline leaves table')
        p.line.side_effect = ValueError('collision')
        with self.assertRaisesRegex(ValueError, 'collision'):
            PilzPlanner.ptp(p, q, pose[:3, 3], pose[:3, :3], .01, .4)


class TcpSpeedTest(unittest.TestCase):
    def setUp(self):
        src = Path(__file__).resolve().parents[1] / 'src'
        mount = yaml.safe_load((src / 'ci05_manipulator/config/mount.yaml').read_text())
        model = assemble(src / 'ci05_description', src / 'ctag2f90_description', mount)
        self.description = ET.tostring(model)
        self.planner = Planner(self.description)

    def test_continuous_turn_preserves_joint_line_and_reduced_limits(self):
        q = np.array([2.64, -.88, .91, -1.60, -1.57, -.13])
        center = self.planner.frames(q)[0]['gripper_tcp'][:2, 3]
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / 'workspace.json'
            file.write_text(json.dumps(dict(center=center.tolist(), yaw=0.)))
            planner = PilzPlanner(self.description, Mock(), file)
        planner.movej_max_span, planner.movej_max_wrist_span = .19, .80
        planner.execution_limits = np.full(6, 2.5), np.array([1.875, 2.5, 3.75, 3.125, 3.75, 3.75])
        planner.validate_motion = Mock()
        target = q + [0., 0., 0., 0., .04, .72]
        split = planner.native_joint_line(q, target, -1., 1.)
        self.assertEqual(len(split), 4)
        old_duration = sum(planner.execution_timing(m, reduced_speed=True)[1][-1] for m in split)
        planner.validate_motion.reset_mock()
        planner.continuous_turns = True
        turn, = planner.native_joint_line(q, target, -1., 1.)
        planner.validate_motion.assert_called_once()
        path, times, v, a = planner.execution_timing(turn, reduced_speed=True)
        self.assertLess(times[-1], old_duration)
        self.assertTrue(is_movej_path(path, times, v, a, max_span=np.pi/2))
        self.assertLessEqual(np.max(abs(np.diff(path, axis=0))), .19)
        np.testing.assert_allclose(path[[0, -1]], [q, target])
        curve = BPoly.from_derivatives(times, np.stack((path, v, a), axis=1))
        self.assertLessEqual(np.max(abs(curve.derivative().c)), REDUCED_JOINT_SPEED)
        self.assertLessEqual(planner.tcp_speed_bound(curve, 1.), REDUCED_TCP_SPEED)
        self.assertLessEqual(np.max(abs(curve.derivative(2).c) / planner.execution_limits[1]), .25)
        node = Mock(bag=None, native_only=True, timed_turns=True, planner=planner)
        node.get_clock.return_value.now.return_value.nanoseconds = 0
        handle = Mock(accepted=True)
        handle.get_result_async.return_value.done.return_value = True
        result = Mock(status=4, result=FollowJointTrajectory.Result())
        with patch('ci05_pick_place.node.resolve', side_effect=[handle, result]):
            PickPlace.send_trajectory(node, path, times, v, a, stop_when=node.holding, native_movej=True)
        node.retreat.send_goal_async.assert_called_once()
        node.movej.send_goal_async.assert_not_called()
        with self.assertRaisesRegex(ValueError, '90 degrees'):
            planner.native_joint_line(q, q + [0., 0., 0., 0., 0., 1.6], -1., 1.)

    def test_table_footprint_rejects_long_base_rotation_with_valid_endpoints(self):
        calibration = dict(center=[.35266, -.39694], yaw=-2.16574, table_plane=dict(origin_xy=[0., 0.], z_m=.01058, slope_xy=[0., 0.]))
        start = np.deg2rad([140.87, -60.99, 59.02, -88.03, -90., 19.93])
        end = np.deg2rad([-267.90, -117.64, 78.36, -53.47, -81.03, -53.85])
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / 'workspace.json'
            file.write_text(json.dumps(calibration))
            planner = PilzPlanner(self.description, Mock(), file)
        for q in (start, end):
            planner.check_pose(q, *planner.frames(q), calibration['table_plane']['z_m'])
        with self.assertRaisesRegex(ValueError, 'table footprint'):
            Planner.cartesian_trajectory(planner, np.array([start, end]), JOINT_SPEED, TCP_SPEED,
                                         calibration['table_plane']['z_m'], 1., np.array([0., 40.]))

    def test_legacy_table_bounds_and_between_sample_clearance(self):
        q = np.array([2.64, -.88, .91, -1.60, -1.57, -.13])
        frames, jac = self.planner.frames(q)
        xy = frames['gripper_tcp'][:2, 3]
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / 'workspace.json'
            file.write_text(json.dumps(dict(low=(xy - .1).tolist(), high=(xy - .049).tolist())))
            planner = PilzPlanner(self.description, Mock(), file)
        planner.check_pose(q, frames, jac, -1.)
        with self.assertRaisesRegex(ValueError, 'table footprint'):
            planner.check_pose(q, frames, jac, -1., tcp_margin=.002)

    def test_cartesian_lift_interpolation(self):
        planner = self.planner
        q = np.array([2.64, -.88, .91, -1.60, -1.57, -.13])
        tcp = planner.frames(q)[0]['gripper_tcp']
        table = tcp[2, 3] - .12
        up = np.linspace(q, q + [0, -.04, .03, .01, 0, 0], 16)
        back = np.linspace(up[-1], q, 12)
        node = Mock()
        planner.execution_limits = np.ones(6), np.ones(6)
        node.planner.execution_timing.side_effect = planner.execution_timing
        node.planner.cartesian_trajectory.side_effect = planner.cartesian_trajectory
        node.planner.state.return_value = RobotState()
        PickPlace.move(node, 'Lift', (up, np.linspace(0., 9., len(up))), (back, np.linspace(0., 8., len(back))), table=table, opening=.45, stop_when=node.visible)
        args, kwargs = node.send_trajectory.call_args
        self.assertIs(kwargs['stop_when'], node.visible)
        path, times, v, a = args
        expected_duration = sum(planner.execution_timing(planner.cartesian_trajectory(
                                points, JOINT_SPEED, TCP_SPEED, table, .45, knots))[1][-1]
                            for points, knots in [(up, np.linspace(0., 9., len(up))),
                                                  (back, np.linspace(0., 8., len(back)))])
        self.assertAlmostEqual(times[-1], expected_duration)
        self.assertTrue(np.all(np.diff(times) > 0))
        self.assertEqual(len(path), len(up) + len(back) - 1)
        np.testing.assert_allclose(path[len(up)-1], up[-1])
        np.testing.assert_allclose(v[[0, len(up)-1, -1]], 0.)
        np.testing.assert_allclose(a[[0, len(up)-1, -1]], 0.)
        for tcp_speed in (.15, .01):
            path, times, v, a = planner.cartesian_trajectory(up, np.deg2rad(10.), tcp_speed, table, .45)
            curve = BPoly.from_derivatives(times, np.stack((path, v, a), axis=1))
            t = np.linspace(0, times[-1], 301)
            self.assertLessEqual(abs(curve(t, 1)).max(), np.deg2rad(10.) + 1e-8)
            self.assertLessEqual(abs(curve(t, 2)).max(), np.deg2rad(25.) + 1e-8)
            self.assertLessEqual(abs(curve(t, 3)).max(), np.deg2rad(120.) + 1e-8)
            for joints, velocity in zip(curve(t), curve(t, 1)):
                _, jac = planner.frames(joints, .45)
                self.assertLessEqual(np.linalg.norm(jac[:3] @ velocity), tcp_speed + 1e-8)
        same, times, v, a = planner.cartesian_trajectory(np.array([q, q]), .1, .1, table, .45)
        np.testing.assert_equal(same, [q, q])
        self.assertGreater(times[-1], 0.)
        self.assertFalse(v.any() or a.any())

    def test_sequence_keeps_motion_at_interior_knots(self):
        start = np.array([2.64, -.88, .91, -1.60, -1.57, -.13])
        path = np.linspace(start, start + [0., -.04, .03, .01, 0., 0.], 5)
        times = np.arange(5.) * .2
        table = self.planner.frames(start)[0]['gripper_tcp'][2, 3] - .12
        q, t, v, a = self.planner.cartesian_trajectory(path, .17, .15, table, .45, times)
        np.testing.assert_array_equal(q, path)
        self.assertGreater(np.linalg.norm(v[2]), .001)
        np.testing.assert_allclose(v[[0, -1]], 0.)
        np.testing.assert_allclose(a[[0, -1]], 0.)
        np.testing.assert_allclose(t / t[-1], times / times[-1])

    def test_tasks_use_full_request_speed_and_independent_segment_limits(self):
        planner = self.planner
        q = np.array([2.64, -.88, .91, -1.60, -1.57, -.13])
        tcp = planner.frames(q)[0]['gripper_tcp']
        for kind in ('LIN', 'PTP'):
            req = motion_request(RobotState(), pose_msg(tcp[:3, 3], tcp[:3, :3]), kind, full_speed=True)
            self.assertEqual((req.max_velocity_scaling_factor, req.max_acceleration_scaling_factor), (1., 1.))
        vmax = np.full(6, .3)
        amax = np.full(6, .8)
        planner.execution_limits = vmax, amax
        node = Mock()
        node.planner.execution_limits = planner.execution_limits
        node.planner.execution_timing.side_effect = planner.execution_timing
        node.planner.state.return_value = RobotState()
        # Two identical paths with different nominal speeds should take equally long.
        path = np.stack([q, q + [0., .16, 0., 0., 0., 0.]])
        zeros = np.zeros_like(path)
        slow = path, np.array([0., 12.]), zeros, zeros
        back = path[::-1], np.array([0., 7.]), zeros, zeros
        PickPlace.move(node, 'Start', slow, back, table=tcp[2, 3]-.12, opening=1.)
        points, t, v, a = node.send_trajectory.call_args.args
        self.assertAlmostEqual(t[1], t[2]-t[1])
        self.assertLess(t[1], 12./4)
        curve = BPoly.from_derivatives(t, np.stack((points, v, a), axis=1))
        self.assertLessEqual(np.max(abs(curve.derivative().c)/vmax), 1.)
        self.assertLessEqual(np.max(abs(curve.derivative(2).c)/amax), 1.)
        self.assertLessEqual(np.max(abs(curve.derivative(3).c)), np.deg2rad(7680))
        self.assertLessEqual(planner.tcp_speed_bound(curve, 1.), .72)
        for t0 in t:
            np.testing.assert_allclose(curve(t0, 1), 0., atol=1e-10)
        hold = np.stack([q, q]), np.array([0., .04]), zeros, zeros
        self.assertEqual(planner.execution_timing(hold)[1][-1], .04)

    def test_fast_timing_bounds_jerk_for_short_moves(self):
        q = np.zeros((2, 6))
        q[1, 0] = .00002
        zeros = np.zeros_like(q)
        self.planner.execution_limits = np.ones(6), np.ones(6)
        q, t, v, a = self.planner.execution_timing((q, np.array([0., .1]), zeros, zeros))
        curve = BPoly.from_derivatives(t, np.stack((q, v, a), axis=1))
        self.assertAlmostEqual(np.max(abs(curve.derivative(3).c))/np.deg2rad(7680), 1., places=6)

    def test_supported_cube_has_clearance_only_on_its_bottom_face(self):
        planner = Mock()
        planner.workspace = dict(table_plane=dict(origin_xy=[.4, -.1], z_m=-.02, slope_xy=[.023, -.007]))
        planner.geometry = {}
        plane = Surface.from_workspace(planner.workspace)
        center = np.array([.4, -.1, -.02]) + plane.normal * (CUBE / 2)
        PilzPlanner.attach(planner, np.eye(4), center, .4)
        obj = planner.attached[0].object
        x, y, z = obj.primitives[0].dimensions
        p = obj.primitive_poses[0].position
        mid = plane.distance([p.x, p.y, p.z])
        np.testing.assert_allclose([x, y, mid-z/2, mid+z/2], [CUBE, CUBE, CUBE_CONTACT_TOLERANCE, CUBE])
        PilzPlanner.place(planner, center, .4)
        np.testing.assert_allclose(planner.objects[0].primitives[0].dimensions, [CUBE]*3)
        p = planner.objects[0].primitive_poses[0].position
        np.testing.assert_allclose([p.x, p.y, p.z], center)

    def test_carry_clearance_follows_plane_throughout_path(self):
        planner = Mock()
        pose = np.eye(4)
        planner.geometry = {}
        planner.workspace = dict(table_plane=dict(origin_xy=[0., 0.], z_m=.02, slope_xy=[-.2, 0.]))
        plane = Surface.from_workspace(planner.workspace)
        PilzPlanner.attach(planner, pose, np.zeros(3), 0.)
        def frames(q, opening):
            pose[:3, 3] = q[:3]
            return {'gripper_tcp': pose}, None
        planner.frames.side_effect = frames
        planner.clearance.return_value = 1.
        corner = np.array([.1, 0., .08])
        q = np.zeros((3, 6))
        q[:, :3] = [[0., 0., .08], corner, [.1, 0., .03]]
        times = np.array([0., 1., 2.])
        rest = np.zeros_like(q)
        PilzPlanner.check_work_surface(planner, (q, times, rest, rest), .45, plane)
        q[0, 2] = .035
        with self.assertRaisesRegex(ValueError, 'clearance'):
            PilzPlanner.check_work_surface(planner, (q, times, rest, rest), .45, plane)

    def test_survey_visits_only_cube(self):
        node = Mock()
        home = np.array([2.64, -.88, .91, -1.60, -1.57, -.13])
        cube = np.array([.4, -.1, .02])
        target = np.array([.5, -.2, 0.])
        node.planner.workspace = {'table_plane': dict(origin_xy=[0., 0.], z_m=0., slope_xy=[0., 0.]), 'center': [.4, -.1], 'yaw': 0.}
        node.planner.frames.side_effect = self.planner.frames
        node.approach_center.return_value = cube
        node.observation.return_value = target, 0.
        node.fresh.return_value = None
        node.settled_pose.return_value = cube, .3
        node.joints.return_value = home
        node.move.side_effect = [10., 20.]
        with patch('ci05_pick_place.episode.object_view') as view:
            _, _, saved, orientation, _ = survey(node, home)
        np.testing.assert_array_equal(view.call_args.args[2], cube)
        node.observation.assert_called_once_with('target')
        node.approach_center.assert_called_once_with()
        node.fresh.assert_not_called()
        node.settled_pose.assert_called_once_with('cube', 10.)
        self.assertEqual([c.args[0] for c in node.move.call_args_list], ['View cube', 'Return to start'])
        self.assertLess([c[0] for c in node.method_calls].index('observation'),
                        [c[0] for c in node.method_calls].index('move'))
        np.testing.assert_array_equal(saved, target)
        self.assertEqual(orientation.shape, (3, 3))

    def test_reset_separates_wrist_turns_from_movel_translations(self):
        node = Mock()
        q = np.array([2.64, -.88, .91, -1.60, -1.57, -.13])
        cube = np.array([.4, -.1, .02])
        node.joints.return_value = q
        node.fresh.return_value = 'cube-pose'
        node.pose.return_value = cube, .1
        node.opening.side_effect = [1., .3701]
        node.jaw_clearance.return_value = .01
        p = node.planner
        p.workspace = dict(center=cube[:2], yaw=0., table_plane=dict(origin_xy=[0., 0.], z_m=0., slope_xy=[0., 0.]))
        p.table_center, p.table_yaw = cube[:2], 0.
        p.line.side_effect = ['approach', 'lift', 'carry']
        p.native_turn.return_value = ('jaw-turn',)
        p.wrist_roll.return_value = ('cube-turn',)
        p.lower, p.upper = self.planner.lower, self.planner.upper
        xy = np.array([.58, -.1])
        turn = np.deg2rad(44.)
        rng = Mock()
        rng.uniform.return_value = 44.
        start = at([.4, -.1, .14], np.diag([1., -1., -1.]))
        grasp = at(cube + [.002, -.003, .007], grasp_orientation(start, .1))
        turn_matrix = rotation([0., 0., turn])
        rotated = at(grasp[:3, 3] + [0., 0., .08], turn_matrix @ grasp[:3, :3])
        jac = np.zeros((6, 6))
        jac[5, -1] = -1.
        p.frames.side_effect = [({'gripper_tcp': tcp}, jac) for tcp in (start, grasp, grasp, grasp, rotated, rotated)]
        with (patch('ci05_pick_place.reset.sample_reset_pose', return_value=xy),
              patch('ci05_pick_place.reset.np.random.default_rng', return_value=rng),
              patch('ci05_pick_place.reset.update_scene')):
            reset(node)
        node.pose.assert_called_once_with('cube-pose', 'cube')
        rng.uniform.assert_called_once_with(-45., 45.)
        self.assertEqual(p.line.call_count, 3)
        self.assertAlmostEqual(p.line.call_args_list[0].args[1][2], .027)
        np.testing.assert_array_equal(p.line.call_args_list[0].args[2], grasp[:3, :3])
        np.testing.assert_allclose(p.place.call_args.args[0], [.58, -.1, .02])
        self.assertAlmostEqual(p.place.call_args.args[1], .1 + turn)
        _, lift_xyz, lift_orientation, _, _ = p.line.call_args_list[1].args
        _, release_xyz, release_orientation, _, _ = p.line.call_args_list[2].args
        np.testing.assert_allclose(lift_xyz, grasp[:3, 3] + [0., 0., .08])
        np.testing.assert_array_equal(lift_orientation, grasp[:3, :3])
        np.testing.assert_array_equal(p.native_turn.call_args_list[0].args[1], grasp[:3, :3])
        p.wrist_roll.assert_called_once()
        self.assertAlmostEqual(p.wrist_roll.call_args.args[1], q[-1] - turn)
        np.testing.assert_array_equal(release_orientation, rotated[:3, :3])
        np.testing.assert_allclose(release_xyz + turn_matrix @ (cube - grasp[:3, 3]), [.58, -.1, .035])
        self.assertEqual([call.args[:2] for call in node.move.call_args_list],
                         [('Align jaws with cube', 'jaw-turn'), ('Approach cube', 'approach'),
                          ('Lift cube', 'lift'), ('Rotate cube at clearance', 'cube-turn'),
                          ('Move to reset position', 'carry')])
        self.assertEqual([call.args[0] for call in node.method_calls if call[0] in ('move', 'grip')],
                         ['Align jaws with cube', 'Approach cube', 'Grasp', 'Lift cube',
                          'Rotate cube at clearance', 'Move to reset position', 'Release'])
        self.assertEqual(p.check_work_surface.call_count, 3)
        self.assertEqual(node.move.call_args_list[3].kwargs['stop_when'], node.holding)
        self.assertEqual(node.move.call_args_list[4].kwargs['stop_when'], node.holding)

    def test_reset_offsets_from_low_pose_and_requires_a_new_cube_detection(self):
        node = Mock()
        node.opening.return_value = 1.
        node.joints.return_value = np.zeros(6)
        node.fresh.return_value = None
        node.move.return_value = 12.
        node.observation.side_effect = WaitTimeout('Missing fresh cube')
        planner = node.planner
        planner.workspace = dict(center=[.4, -.1], yaw=0.,
                                 table_plane=dict(origin_xy=[0., 0.], z_m=0., slope_xy=[0., 0.]))
        tcp = at([.4, -.1, .035], np.diag([1., -1., -1.]))
        mount = at([-.07, .01, -.216], np.eye(3))
        planner.frames.return_value = {'gripper_tcp': tcp}, None
        with patch('ci05_pick_place.reset.camera_model', return_value=(mount, None)):
            with self.assertRaises(MissingSurveyDetection):
                reset(node)
        planner.line.assert_called_once()
        np.testing.assert_allclose(planner.line.call_args.args[1], [.47, -.116, .144])
        np.testing.assert_array_equal(planner.line.call_args.args[2], tcp[:3, :3])
        node.move.assert_called_once()
        node.observation.assert_called_once_with('cube', 12.)
        node.grip.assert_not_called()

    def test_survey_does_not_open_loaded_jaws_on_restart(self):
        node = Mock()
        node.grip_state.return_value = None, dict(position='5669', torque_reached='1', position_reached='0')
        with self.assertRaisesRegex(RuntimeError, 'contact before survey'):
            PickPlace.grip(node, 'Open', 0, require_empty=True)
        node.command.publish.assert_not_called()

    def test_grasp_distinguishes_completed_closure_from_cube_contact(self):
        for position, torque in ((5867, '0'), (5686, '1')):
            with self.subTest(position=position):
                node = Mock()
                node.bag = None
                initial = dict(position='0', position_reached='1', torque_reached='0')
                end = dict(position=str(position), position_reached=str(int(torque == '0')), torque_reached=torque)
                node.grip_state.side_effect = [(Mock(message='idle'), initial),
                                               (Mock(message='moving'), initial),
                                               (Mock(message='idle'), end)]
                if torque == '0':
                    with self.assertRaisesRegex(RuntimeError, 'No grip contact: requested=5900, measured=5867'):
                        PickPlace.grip(node, 'Grasp', 5900)
                else:
                    PickPlace.grip(node, 'Grasp', 5900)
                node.command.publish.assert_called_once()

    def test_only_pickup_planning_rejection_requests_a_new_start(self):
        node = Mock()
        node.planner.workspace = {'table_plane': dict(origin_xy=[0., 0.], z_m=0., slope_xy=[0., 0.])}
        cube = np.array([.4, -.1, .02])
        with patch('ci05_pick_place.episode.survey', return_value=(cube, 0., cube, np.eye(3), 0.)):
            for failure, expected in ((ValueError('bad path'), PickupPlanRejected),
                                      (RuntimeError('service timeout'), RuntimeError)):
                node.planner.route.side_effect = failure
                with self.assertRaises(expected) as error:
                    demonstrate(node)
                self.assertIs(type(error.exception), expected)
        node.send_trajectory.assert_not_called()
        node.grip.assert_not_called()
        node.event.assert_not_called()

    def test_demonstration_finishes_at_release(self):
        node = Mock()
        q = np.array([2.64, -.88, .91, -1.60, -1.57, -.13])
        node.joints.return_value = q
        p = node.planner
        p.workspace = dict(table_plane=dict(origin_xy=[0., 0.], z_m=0., slope_xy=[0., 0.]), center=[.4, .15], yaw=0.)
        p.frames.side_effect = self.planner.frames
        path = np.stack([q, q])
        times = np.array([0., 4.])
        p.route.side_effect = [(path, times)] * 3
        p.cartesian_trajectory.return_value = path, np.array([0., 1.]), path * 0, path * 0
        p.execution_timing.side_effect = lambda motion, *, reduced_speed=False: scale_timing(motion, 5.)
        p.lower, p.upper = self.planner.lower, self.planner.upper
        view = self.planner.frames(q)[0]['gripper_tcp']
        cube = view[:3, 3] - [0., 0., .007]
        target = cube + [-.05, 0., -.02]
        p.workspace['table_plane']['z_m'] = target[2]
        node.approach_center.return_value = cube
        node.fresh.return_value = None
        node.observation.return_value = cube, .55 + np.pi/2
        node.opening.side_effect = [1., .375]
        node.settled_pose.side_effect = [(target + [0., 0., .02], 0.), (target, 0.)]
        p.line.return_value = path, times
        node.grip_state.return_value = (None, {'position': 5625})
        p.state.return_value = RobotState()
        p.table_center, p.table_yaw = (0., 0.), 0.
        with patch('ci05_pick_place.episode.survey', return_value=(
                cube, .2, target, view[:3, :3], 0.)):
            node.wrist_model = np.eye(4), (np.eye(3), np.zeros(5), 640, 480)
            with (patch('ci05_pick_place.episode.update_scene'), patch('ci05_pick_place.episode.object_view'),
                  patch('ci05_pick_place.episode.view_coverage', return_value=1.),
                  patch('ci05_pick_place.episode.visible_turn_time', return_value=.12) as visible_turn):
                demonstrate(node)
        node.approach_center.assert_not_called()
        node.observation.assert_not_called()
        for call in p.cartesian_trajectory.call_args_list:
            np.testing.assert_array_equal(call.args[-1], [0., 4.])
        self.assertIs(visible_turn.call_args.args[1][1], node.send_trajectory.call_args.args[1])
        steps = p.route.call_args.args[1]
        self.assertEqual([kind for kind, _ in steps], ['LIN'] * 3)
        np.testing.assert_allclose(steps[0][1][:3, 3], view[:3, 3] + [0., 0., .04])
        self.assertEqual(len(node.display.publish.call_args.args[0].trajectory), 2)
        for call in node.send_trajectory.call_args_list:
            np.testing.assert_allclose(call.args[1], [0., .2])
        self.assertEqual([c[0] for c in node.method_calls if c[0] in ('send_trajectory', 'grip')],
                         ['send_trajectory', 'grip', 'send_trajectory', 'grip'])
        self.assertEqual([call.args[0] for call in node.event.call_args_list],
                         ['start', 'grasp', 'planned_turn_offset_ns 120000000', 'carry_start', 'release',
                          'task_end', 'inspection', 'result success'])
        self.assertEqual(node.move.call_args.args[0], 'Inspect placement')

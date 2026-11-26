import unittest
import json
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml
from scipy.interpolate import BPoly
from moveit_msgs.msg import RobotState

from ci05_pick_place.node import PickPlace
from ci05_pick_place.episode import DEMO_PLAYBACK_RATE, demonstrate, survey

from ci05_manipulator.model import assemble
from ci05_pick_place.pilz import PilzPlanner
from ci05_pick_place.planning import JOINT_SPEED, TCP_SPEED, Planner, auxiliary_timing, scale_timing


class TcpSpeedTest(unittest.TestCase):
    def setUp(self):
        src = Path(__file__).resolve().parents[1] / 'src'
        mount = yaml.safe_load((src / 'ci05_manipulator/config/mount.yaml').read_text())
        model = assemble(src / 'ci05_description', src / 'ctag2f90_description', mount)
        self.description = ET.tostring(model)
        self.planner = Planner(self.description)

    def test_table_footprint_rejects_long_base_rotation_with_valid_endpoints(self):
        calibration = dict(center=[.35266, -.39694], yaw=-2.16574, table_z=.01058)
        start = np.deg2rad([140.87, -60.99, 59.02, -88.03, -90., 19.93])
        end = np.deg2rad([-267.90, -117.64, 78.36, -53.47, -81.03, -53.85])
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / 'workspace.json'
            file.write_text(json.dumps(calibration))
            planner = PilzPlanner(self.description, Mock(), file)
        for q in (start, end):
            planner.check_pose(q, *planner.frames(q), calibration['table_z'])
        with self.assertRaisesRegex(ValueError, 'table footprint'):
            Planner.cartesian_trajectory(planner, np.array([start, end]), JOINT_SPEED, TCP_SPEED,
                                         calibration['table_z'], 1., np.array([0., 40.]))

    def test_legacy_table_bounds_and_between_sample_clearance(self):
        q = np.array([2.64, -.88, .91, -1.60, -1.57, -.13])
        frames, jac = self.planner.frames(q)
        xy = frames['gripper_tcp'][:2, 3]
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / 'workspace.json'
            file.write_text(json.dumps(dict(low=(xy - .1).tolist(), high=(xy + .001).tolist())))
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
        node.planner.cartesian_trajectory.side_effect = planner.cartesian_trajectory
        node.planner.state.return_value = RobotState()
        PickPlace.move(node, 'Lift', (up, np.linspace(0., 9., len(up))), (back, np.linspace(0., 8., len(back))), table=table, opening=.45, stop_when=node.visible)
        args, kwargs = node.send_trajectory.call_args
        self.assertIs(kwargs['stop_when'], node.visible)
        path, times, v, a = args
        base_duration = sum(planner.cartesian_trajectory(points, JOINT_SPEED, TCP_SPEED, table, .45, knots)[1][-1]
                            for points, knots in [(up, np.linspace(0., 9., len(up))),
                                                  (back, np.linspace(0., 8., len(back)))])
        self.assertAlmostEqual(times[-1], base_duration / 3.)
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

    def test_auxiliary_jerk_can_limit_playback_before_acceleration(self):
        q = np.zeros((2, 6))
        q[1, 0] = .00002
        zeros = np.zeros_like(q)
        q, t, v, a = auxiliary_timing((q, np.array([0., .1]), zeros, zeros))
        curve = BPoly.from_derivatives(t, np.stack((q, v, a), axis=1))
        self.assertGreater(t[-1], .1 / 3)
        self.assertLess(np.max(abs(curve.derivative(2).c)), np.deg2rad(100))
        self.assertAlmostEqual(np.max(abs(curve.derivative(3).c)), np.deg2rad(960))

    def test_demo_doubles_playback_including_limit_bound_paths(self):
        start = np.array([2.64, -.88, .91, -1.60, -1.57, -.13])
        path = np.linspace(start, start + [0., -.04, .03, .01, 0., 0.], 5)
        table = self.planner.frames(start)[0]["gripper_tcp"][2, 3] - .12
        old = self.planner.cartesian_trajectory(path, .17, .15, table, .45, np.arange(5.) * .05)
        q, t, v, a = scale_timing(old, DEMO_PLAYBACK_RATE)
        np.testing.assert_allclose(t, old[1] / 2)
        old_curve = BPoly.from_derivatives(old[1], np.stack((old[0], old[2], old[3]), axis=1))
        curve = BPoly.from_derivatives(t, np.stack((q, v, a), axis=1))
        samples = np.linspace(0., t[-1], 101)
        for order in range(4):
            np.testing.assert_allclose(curve(samples, order), 2**order * old_curve(2*samples, order))

    def test_carry_clearance_uses_local_floor_only_at_objects(self):
        planner = Mock()
        pose = np.eye(4)
        planner.geometry = {}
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
        PilzPlanner.check_work_surface(planner, (q, times, rest, rest), .45,
                                          np.array([.4, 0., .02]), np.array([.1, 0., 0.]), .02)
        q[0, 2] = .035
        with self.assertRaisesRegex(ValueError, 'clearance'):
            PilzPlanner.check_work_surface(planner, (q, times, rest, rest), .45,
                                          np.array([.4, 0., .02]), np.array([.1, 0., 0.]), .02)

    def test_survey_visits_only_cube(self):
        node = Mock()
        home = np.array([2.64, -.88, .91, -1.60, -1.57, -.13])
        cube = np.array([.4, -.1, .02])
        target = np.array([.5, -.2, 0.])
        node.planner.workspace = {'table_z': 0.}
        node.planner.frames.side_effect = self.planner.frames
        node.approach_center.return_value = cube
        node.observation.return_value = target, 0.
        node.settled_pose.return_value = cube, .3
        node.joints.return_value = home
        node.move.side_effect = [10., 20.]
        _, _, saved, waypoint = survey(node, home)
        node.observation.assert_called_once_with('target')
        node.settled_pose.assert_called_once_with('cube', 10.)
        self.assertEqual([c.args[0] for c in node.move.call_args_list], ['View cube', 'Return to start'])
        self.assertLess([c[0] for c in node.method_calls].index('observation'),
                        [c[0] for c in node.method_calls].index('move'))
        np.testing.assert_array_equal(saved, target)
        np.testing.assert_allclose(waypoint[:3, 3], [.5, -.2, .125])

    def test_demonstration_finishes_at_release(self):
        node = Mock()
        q = np.array([2.64, -.88, .91, -1.60, -1.57, -.13])
        node.joints.return_value = q
        p = node.planner
        p.workspace = {'table_z': 0.}
        p.frames.side_effect = self.planner.frames
        path = np.stack([q, q])
        times = np.array([0., 4.])
        p.route.side_effect = [(path, times), (path, times)]
        p.cartesian_trajectory.return_value = path, np.array([0., 1.]), path * 0, path * 0
        node.grip_state.return_value = (None, {'position': 5625})
        p.state.return_value = RobotState()
        p.table_center, p.table_yaw = (0., 0.), 0.
        view = self.planner.frames(q)[0]['gripper_tcp']
        with patch('ci05_pick_place.episode.survey', return_value=(
                np.array([.6, -.3, .02]), .2, np.array([.5, -.2, 0.]), view)):
            with patch('ci05_pick_place.episode.update_scene'):
                demonstrate(node)
        for call in p.cartesian_trajectory.call_args_list:
            np.testing.assert_array_equal(call.args[-1], [0., 2.])
        self.assertEqual(len(node.display.publish.call_args.args[0].trajectory), 2)
        self.assertEqual([c[0] for c in node.method_calls if c[0] in ('send_trajectory', 'grip')],
                         ['send_trajectory', 'grip', 'send_trajectory', 'grip'])
        self.assertEqual(node.grip.call_args.args[0], 'Release')

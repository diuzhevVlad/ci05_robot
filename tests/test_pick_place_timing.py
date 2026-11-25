import unittest
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml
from scipy.interpolate import BPoly
from moveit_msgs.msg import RobotState

from ci05_pick_place.node import PickPlace
from ci05_pick_place.episode import DEMO_PLAYBACK_RATE, demonstrate

from ci05_manipulator.model import assemble
from ci05_pick_place.pilz import PilzPlanner
from ci05_pick_place.planning import JOINT_SPEED, TCP_SPEED, Planner, scale_timing


class TcpSpeedTest(unittest.TestCase):
    def setUp(self):
        src = Path(__file__).resolve().parents[1] / 'src'
        mount = yaml.safe_load((src / 'ci05_manipulator/config/mount.yaml').read_text())
        model = assemble(src / 'ci05_description', src / 'ctag2f90_description', mount)
        self.planner = Planner(ET.tostring(model))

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
        PickPlace.move(node, 'Lift', (up, np.linspace(0., 2., len(up))), (back, np.linspace(0., 1.5, len(back))), table=table, opening=.45, stop_when=node.visible)
        args, kwargs = node.send_trajectory.call_args
        self.assertIs(kwargs['stop_when'], node.visible)
        path, times, v, a = args
        base_duration = sum(planner.cartesian_trajectory(points, JOINT_SPEED, TCP_SPEED, table, .45, knots)[1][-1]
                            for points, knots in [(up, np.linspace(0., 2., len(up))),
                                                  (back, np.linspace(0., 1.5, len(back)))])
        self.assertAlmostEqual(times[-1], base_duration / 1.5)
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

    def test_failed_return_plan_prevents_demonstration(self):
        node = Mock()
        q = np.array([2.64, -.88, .91, -1.60, -1.57, -.13])
        node.joints.return_value = q
        p = node.planner
        p.workspace = {'table_z': 0.}
        p.frames.side_effect = self.planner.frames
        path = np.stack([q, q])
        times = np.array([0., 4.])
        p.route.side_effect = [(path, times), (path, times), ValueError('No return')]
        p.cartesian_trajectory.return_value = path, np.array([0., 1.]), path * 0, path * 0
        view = self.planner.frames(q)[0]['gripper_tcp']
        with patch('ci05_pick_place.episode.survey', return_value=(
                np.array([.6, -.3, .02]), .2, np.array([.5, -.2, 0.]), view)):
            with self.assertRaisesRegex(ValueError, 'No return'):
                demonstrate(node)
        for call in p.cartesian_trajectory.call_args_list:
            np.testing.assert_array_equal(call.args[-1], [0., 2.])
        node.send_trajectory.assert_not_called()
        node.grip.assert_not_called()
        p.clear_previous_cube.assert_called_once()

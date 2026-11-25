import unittest
from unittest.mock import Mock
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml
from scipy.interpolate import BPoly
from moveit_msgs.msg import RobotState

from ci05_pick_place.node import PickPlace

from ci05_manipulator.model import assemble
from ci05_pick_place.planning import Planner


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
        PickPlace.move(node, 'Lift', up, back, table=table, opening=.45, stop_when=node.visible)
        args, kwargs = node.send_trajectory.call_args
        self.assertIs(kwargs['stop_when'], node.visible)
        path, times, v, a = args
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
            self.assertLessEqual(abs(curve(t, 2)).max(), np.deg2rad(10.) + 1e-8)
            self.assertLessEqual(abs(curve(t, 3)).max(), np.deg2rad(40.) + 1e-8)
            for joints, velocity in zip(curve(t), curve(t, 1)):
                _, jac = planner.frames(joints, .45)
                self.assertLessEqual(np.linalg.norm(jac[:3] @ velocity), tcp_speed + 1e-8)
        same, times, v, a = planner.cartesian_trajectory(np.array([q, q]), .1, .1, table, .45)
        np.testing.assert_equal(same, [q, q])
        self.assertGreater(times[-1], 0.)
        self.assertFalse(v.any() or a.any())

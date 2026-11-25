from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from ci05_manipulator.model import assemble
from ci05_pick_place.planning import Planner
from ci05_pick_place.random_start import plan_start, table_grid, view_coverage
from ci05_pick_place.reset import TABLE_SIZE


class RandomStartTest(unittest.TestCase):
    def test_distinct_reachable_views(self):
        src = Path(__file__).resolve().parents[1] / 'src'
        config = yaml.safe_load((src / 'ci05_manipulator/config/mount.yaml').read_text())
        model = assemble(src / 'ci05_description', src / 'ctag2f90_description', config)
        planner = Planner(ET.tostring(model))
        q = np.array([2.26, -1.01, 1.10, -1.67, -1.57, -1.09])
        mount = np.array([[0, 1, 0, -.075], [-1, 0, 0, .01], [0, 0, 1, -.216], [0, 0, 0, 1.]])
        intrinsics = np.array([[392., 0, 315], [0, 392, 237], [0, 0, 1]]), np.zeros(5), 640, 480
        yaw = -2.16
        workspace = dict(center=[.35, -.4], yaw=yaw, table_z=.01)
        axes = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        grid = table_grid(workspace['center'], axes, TABLE_SIZE, .01)
        goals = []
        for seed in (2, 13):
            path = plan_start(planner, q, 1., mount, intrinsics, workspace, np.random.default_rng(seed))
            np.testing.assert_array_equal(path[0], q)
            camera = planner.frames(path[-1])[0]['gripper_tcp'] @ mount
            self.assertGreaterEqual(view_coverage(camera, grid, *intrinsics), .5)
            goals.append(camera[:3, 3])
        self.assertGreater(np.linalg.norm(goals[0] - goals[1]), .01)

    def test_points_behind_camera_do_not_count(self):
        points = np.array([[0., 0., -1.], [0., 0., -2.]])
        self.assertEqual(view_coverage(np.eye(4), points, np.eye(3), np.zeros(5), 640, 480), 0.)

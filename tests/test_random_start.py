import unittest
from unittest.mock import Mock

import numpy as np

from ci05_pick_place.random_start import plan_start, table_grid, view_coverage
from ci05_pick_place.reset import TABLE_SIZE
from ci05_pick_place.views import unoccluded


class RandomStartTest(unittest.TestCase):
    def test_distinct_views_with_table_coverage(self):
        q = np.zeros(6)
        mount = np.array([[0, 1, 0, -.075], [-1, 0, 0, .01], [0, 0, 1, -.216], [0, 0, 0, 1.]])
        intrinsics = np.array([[392., 0, 315], [0, 392, 237], [0, 0, 1]]), np.zeros(5), 640, 480
        yaw = -2.16
        workspace = dict(center=[.35, -.4], yaw=yaw, table_z=.01)
        axes = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        grid = table_grid(workspace['center'], axes, TABLE_SIZE, .01)
        goals = []
        # Isolate view selection from the external Pilz service.
        planner = Mock()
        tcp = np.eye(4)
        planner.frames.return_value = ({'gripper_tcp': tcp}, None)

        def plan(start, xyz, orientation, table, opening):
            tcp[:3, :3], tcp[:3, 3] = orientation, xyz
            return np.array([start, start + .1]), np.array([0., 1.])

        planner.ptp.side_effect = plan
        for seed in (2, 13):
            tcp[:] = np.diag([1., -1., -1., 1.])
            tcp[2, 3] = .3
            paths = plan_start(planner, q, 1., mount, intrinsics, workspace, np.random.default_rng(seed))
            np.testing.assert_array_equal(paths[0][0][0], q)
            camera = planner.frames(paths[-1][0][-1])[0]['gripper_tcp'] @ mount
            self.assertGreaterEqual(view_coverage(camera, grid, *intrinsics), .5)
            goals.append(camera[:3, 3])
        self.assertGreater(np.linalg.norm(goals[0] - goals[1]), .01)

    def test_finger_occludes_object_only_along_the_optical_ray(self):
        camera = np.eye(4)
        corners = np.array([[x, y, .4] for x in (-.03, .03) for y in (-.03, .03)])
        intrinsics = np.diag([400., 400., 1.]), np.zeros(5), 640, 480
        link = 'gripper_left_pad_link'
        geometry = {link: np.array([[x, y, .2] for x in (-.01, .01) for y in (-.01, .01)])}
        frames = {link: np.eye(4)}
        self.assertFalse(unoccluded(camera, corners, frames, geometry, intrinsics))
        frames[link][0, 3] = .10
        self.assertTrue(unoccluded(camera, corners, frames, geometry, intrinsics))
        frames['gripper_tcp'] = np.eye(4)
        self.assertFalse(unoccluded(camera, corners, frames, geometry, intrinsics, held_cube=geometry[link]))

    def test_points_behind_camera_do_not_count(self):
        points = np.array([[0., 0., -1.], [0., 0., -2.]])
        self.assertEqual(view_coverage(np.eye(4), points, np.eye(3), np.zeros(5), 640, 480), 0.)

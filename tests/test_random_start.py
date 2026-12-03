import unittest
from unittest.mock import Mock
import xml.etree.ElementTree as ET

import numpy as np

from ci05_manipulator.model import installed_model
from ci05_pick_place.planning import Planner
from ci05_pick_place.random_start import plan_start, table_grid
from ci05_pick_place.table_camera import TABLE_SIZE, table_bounds
from ci05_pick_place.views import native_view_motion, plan_retreat, unoccluded, view_coverage


class RandomStartTest(unittest.TestCase):
    def test_low_extended_elbow_retreats_toward_base_edge_and_requires_zero_roll(self):
        planner = Planner(ET.tostring(installed_model()[0]))
        planner.native_only = False
        q = np.deg2rad([154.088, -27.864, 8.784, -70.92, -90., -55.599])
        tcp = planner.frames(q)[0]['gripper_tcp']
        z = .001438
        center, half, _, axes = table_bounds(dict(center=[.59666, -.35991], yaw=-2.23645))
        neutral = q.copy()
        neutral[-1] = 0.
        ts = np.array([0., 1.])
        planner.line = Mock(side_effect=[(np.array([q, q]), ts), (np.array([q, neutral]), ts)])
        ((path, _),) = plan_retreat(planner, q, 1., tcp, z, center, half, axes)
        self.assertEqual(path[-1, -1], 0.)
        for call, distance in zip(planner.line.call_args_list, [.08, .14], strict=True):
            _, xyz, orientation, _, _ = call.args
            np.testing.assert_allclose(axes @ (xyz[:2] - tcp[:2, 3]), [0., -distance], atol=1e-8)
            self.assertAlmostEqual(xyz[2] - z, .13)
            np.testing.assert_allclose(orientation[:, 2], tcp[:3, 2], atol=1e-5)

    def test_native_view_translates_without_rotating_and_then_turns(self):
        planner = Mock()
        planner.frames.return_value = ({'gripper_tcp': np.eye(4)}, None)
        start, translated, turned = np.zeros(6), np.full(6, .1), np.full(6, .2)
        times = np.array([0., 1.])
        planner.line.return_value = (np.array([start, translated]), times)
        planner.native_turn.return_value = ((np.array([translated, turned]), times),)
        xyz = np.array([.5, -.2, .4])
        rotation = np.diag([1., -1., -1.])
        line, turn = native_view_motion(planner, start, xyz, rotation, 0., 1.)
        np.testing.assert_array_equal(planner.line.call_args.args[2], np.eye(3))
        np.testing.assert_array_equal(planner.native_turn.call_args.args[0], translated)
        np.testing.assert_array_equal(planner.native_turn.call_args.args[1], rotation)
        np.testing.assert_array_equal(line[0][-1], turn[0][0])

    def test_distinct_views_with_table_coverage(self):
        q = np.zeros(6)
        mount = np.array([[0, 1, 0, -.075], [-1, 0, 0, .01], [0, 0, 1, -.216], [0, 0, 0, 1.]])
        intrinsics = np.array([[392., 0, 315], [0, 392, 237], [0, 0, 1]]), np.zeros(5), 640, 480
        yaw = -2.16
        workspace = dict(center=[.35, -.4], yaw=yaw, table_plane=dict(origin_xy=[0., 0.], z_m=.01, slope_xy=[0., 0.]))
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
        planner.line.side_effect = plan
        zed = (np.array([[477.2, 0., 314.1], [0., 477.2, 177.4], [0., 0., 1.]]),
               np.zeros(5), 640, 360)
        for optics, seed in ((intrinsics, 2), (intrinsics, 13), (zed, 2)):
            tcp[:] = np.diag([1., -1., -1., 1.])
            tcp[2, 3] = .3
            paths = plan_start(planner, q, 1., mount, optics, workspace, np.random.default_rng(seed))
            np.testing.assert_array_equal(paths[0][0][0], q)
            camera = planner.frames(paths[-1][0][-1])[0]['gripper_tcp'] @ mount
            self.assertGreaterEqual(view_coverage(camera, grid, *optics), .5)
            goals.append(camera[:3, 3])
        self.assertGreater(np.linalg.norm(goals[0] - goals[1]), .01)
        self.assertGreater(goals[2][2], goals[0][2])  # Narrower usable view with the ZED.

        planner.native_only = True
        tcp[:] = np.diag([1., -1., -1., 1.])
        tcp[2, 3] = .3
        orientation = tcp[:3, :3].copy()
        paths = plan_start(planner, q, 1., mount, zed, workspace, np.random.default_rng(7),
                           min_coverage=.35)
        self.assertEqual(len(paths), 1)
        planner.native_turn.assert_not_called()
        np.testing.assert_allclose(tcp[:3, :3], orientation, atol=1e-12)
        self.assertGreaterEqual(view_coverage(tcp @ mount, grid, *zed), .35)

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

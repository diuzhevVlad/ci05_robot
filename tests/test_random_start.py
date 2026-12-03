import unittest
from unittest.mock import Mock, patch

import numpy as np

from ci05_pick_place.random_start import random_start
from ci05_pick_place.views import unoccluded, view_coverage


class RandomStartTest(unittest.TestCase):
    def test_one_fixed_orientation_movel_uses_coarse_detection(self):
        node = Mock()
        node.planner.workspace = dict(center=[.4, -.2], yaw=0.,
                                      table_plane=dict(origin_xy=[0., 0.], z_m=.01, slope_xy=[0., 0.]))
        tcp = np.diag([1., -1., -1., 1.])
        node.planner.frames.return_value = ({'gripper_tcp': tcp}, None)
        node.fresh.side_effect = lambda topic: {'/ci05_vision/approach_center': 'hint'}.get(topic)
        node.approach_center.return_value = np.array([.50, -.12, .03])
        rng = Mock()
        rng.uniform.side_effect = [np.zeros(2), .55]
        with (patch('ci05_pick_place.random_start.camera_model', return_value=(np.eye(4), None)),
              patch('ci05_pick_place.random_start.np.random.default_rng', return_value=rng)):
            random_start(node)
        node.approach_center.assert_called_once_with('hint')
        node.planner.placed_cube_center.assert_not_called()
        node.planner.line.assert_called_once()
        _, xyz, orientation, _, _ = node.planner.line.call_args.args
        np.testing.assert_allclose(xyz, [.45, -.16, .56])
        np.testing.assert_array_equal(orientation, tcp[:3, :3])
        node.move.assert_called_once()
        self.assertEqual(node.move.call_args.args, ('Start', node.planner.line.return_value))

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

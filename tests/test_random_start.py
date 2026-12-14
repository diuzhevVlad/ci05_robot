import unittest
from unittest.mock import Mock, patch

import numpy as np

from ci05_pick_place.node import StartPlanRejected
from ci05_pick_place.random_start import overview_pose, random_start, view_issue
from ci05_pick_place.surface import Surface
from ci05_pick_place.views import unoccluded, view_coverage


class RandomStartTest(unittest.TestCase):
    def setUp(self):
        self.node = Mock()
        self.node.planner.workspace = dict(center=[.515, -.264], yaw=-2.235,
                                           table_plane=dict(origin_xy=[0., 0.], z_m=.01, slope_xy=[0., 0.]))
        self.node.joints.return_value = np.zeros(6)
        self.node.planner.line.return_value = (np.zeros((2, 6)),)
        self.node.planner.frames.return_value = ({'gripper_tcp': np.eye(4)}, None)
        self.node.planner.endpoint_ik.return_value = np.zeros(6)
        self.node.fresh.return_value = None
        self.intrinsics = np.array([[477., 0., 320.], [0., 477., 180.], [0., 0., 1.]]), np.zeros(5), 640, 360

    def test_overview_translates_at_fixed_orientation_then_turns(self):
        node = self.node
        goal = np.diag([1., -1., -1., 1.])
        goal[2, 3] = .55
        end = np.full(6, .05)
        turn = (np.array([np.zeros(6), end]),)
        node.planner.endpoint_ik.return_value = end
        node.planner.native_joint_line.return_value = (turn,)
        with (patch('ci05_pick_place.random_start.camera_model', return_value=(np.eye(4), self.intrinsics)),
              patch('ci05_pick_place.random_start.overview_pose', return_value=goal),
              patch('ci05_pick_place.random_start.view_issue', return_value=None)):
            random_start(node)
        node.fresh.assert_called_once_with('/ci05_vision/target')
        node.planner.line.assert_called_once()
        self.assertAlmostEqual(node.planner.line.call_args.args[1][2], .48)
        np.testing.assert_array_equal(node.planner.line.call_args.args[2], np.eye(3))
        np.testing.assert_array_equal(node.planner.endpoint_ik.call_args.args[2], goal[:3, :3])
        self.assertEqual(node.move.call_args.args, ('Start', node.planner.line.return_value, turn))

    def test_rejected_view_reports_retryable_failure_before_motion(self):
        node = self.node
        node.planner.line.side_effect = ValueError('No collision-free endpoint IK')
        with patch('ci05_pick_place.random_start.camera_model', return_value=(np.eye(4), self.intrinsics)):
            with self.assertRaisesRegex(StartPlanRejected, 'No collision-free endpoint IK'):
                random_start(node)
        node.move.assert_not_called()

    def test_endpoint_wrist_roll_must_be_near_zero(self):
        node = self.node
        turn_joints = np.zeros((2, 6))
        turn_joints[-1, -1] = np.deg2rad(22.)
        node.planner.endpoint_ik.return_value = turn_joints[-1]
        node.planner.native_joint_line.return_value = ((turn_joints,),)
        with patch('ci05_pick_place.random_start.camera_model', return_value=(np.eye(4), self.intrinsics)):
            with self.assertRaisesRegex(StartPlanRejected, 'joint6'):
                random_start(node)
        node.move.assert_not_called()

    def test_overview_shows_most_of_table_and_checks_paper_occlusion(self):
        workspace = self.node.planner.workspace
        table = Surface.from_workspace(workspace)
        pose = overview_pose(workspace, table, np.eye(4), np.random.default_rng(42))
        frames = {'gripper_tcp': pose}
        args = frames, np.eye(4), self.intrinsics, {}, workspace, table
        self.assertIsNone(view_issue(*args, None))
        xyz = np.r_[workspace['center'], table.height(workspace['center'])]
        paper = xyz + np.array([(x, y, 0.) for x in (-.05, .05) for y in (-.05, .05)])
        with patch('ci05_pick_place.random_start.unoccluded', return_value=False):
            self.assertEqual(view_issue(*args, paper), 'Gripper overlaps the known paper target in the starting view')
        pose[2, 3] -= .25
        self.assertIn('below the 70% minimum', view_issue(*args, None))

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

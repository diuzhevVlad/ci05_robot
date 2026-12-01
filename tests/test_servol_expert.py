import unittest
from unittest.mock import Mock

import numpy as np
from geometry_msgs.msg import PoseStamped, TransformStamped
from scipy.spatial.transform import Rotation

from ci05_pick_place.servol_expert import ServoExpert, reframe_paper
from ci05_pick_place.table_camera import table_bounds


class PaperSearchTest(unittest.TestCase):
    def test_clipped_top_edge_reframes_camera_inside_tcp_bounds(self):
        overview = np.diag([1., -1., -1., 1.])
        overview[2, 3] = .32
        mount = np.eye(4)
        mount[:3, 3] = [-.075, .01, -.216]
        k = np.array([[392., 0., 315.], [0., 392., 237.], [0., 0., 1.]])
        intrinsics = k, np.zeros(5), 640, 480
        bounds = table_bounds(dict(center=[0., 0.], yaw=0.), tcp_projection=True)
        camera = overview @ mount
        centered = np.r_[camera[:2, 3], 0.]
        self.assertIsNone(reframe_paper(overview, mount, intrinsics, centered, bounds))
        hint = centered + [.10, .28, 0.]
        view = reframe_paper(overview, mount, intrinsics, hint, bounds)
        np.testing.assert_array_equal(view[:3, :3], overview[:3, :3])
        self.assertEqual(view[2, 3], overview[2, 3])
        self.assertTrue(np.all(np.abs(bounds[3] @ (view[:2, 3]-bounds[0])) <= bounds[1]-.01))
        self.assertIsNone(reframe_paper(view, mount, intrinsics, hint, bounds))


class MovingCubeViewTest(unittest.TestCase):
    def test_close_observation_uses_exposure_pose(self):
        expert = Mock(spec=ServoExpert)
        expert.node = Mock()
        expert.tcp_bounds = table_bounds(dict(center=[0., 0.], yaw=0.), tcp_projection=True)
        expert.node.wrist_model = np.eye(4), None
        cube = np.array([0., 0., .02])
        down = Rotation.from_euler('x', np.pi)
        msg = PoseStamped()
        msg.header.stamp.sec = 1
        expert.node.fresh.return_value = msg
        expert.node.pose.return_value = cube, 0.
        expert.node.get_clock.return_value.now.return_value.nanoseconds = 1_100_000_000
        tf = TransformStamped()
        tf.transform.rotation.x = 1.
        tf.transform.rotation.w = 0.
        expert.node.wrist_tf.lookup_transform.return_value = tf
        # Nominal view is at Z=.36. The camera has already moved since exposure.
        expert.drive_until_seen.side_effect = lambda name, goal, observe: observe(expert.feedback())
        for image_z, current_z, accepted in ((.388, .41, True), (.45, .36, False)):
            with self.subTest(image_z=image_z):
                tf.transform.translation.z = image_z
                expert.feedback.return_value = np.array([0., 0., current_z]), down
                result = ServoExpert.view_cube(expert, cube, 0.)
                self.assertEqual(result is not None, accepted)
                query_time = expert.node.wrist_tf.lookup_transform.call_args.args[2]
                self.assertEqual(query_time.nanoseconds, 1_000_000_000)

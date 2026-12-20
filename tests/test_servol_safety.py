import unittest
from unittest.mock import Mock

import numpy as np
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Pose, PoseStamped, Quaternion
from rclpy.time import Time as ClockTime
from scipy.spatial.transform import Rotation

from ci05_pick_place.servol_safety import ServoSafety, TableGuard
from ci05_pick_place.table_camera import cube_search_region, table_bounds
from ci05_pick_place.table_markers import markers


def pose(x=0., y=0., z=.1, yaw=0.):
    result = Pose()
    p, q = result.position, result.orientation
    p.x, p.y, p.z = x, y, z
    q.x, q.y, q.z, q.w = Rotation.from_euler('z', yaw).as_quat().tolist()
    return result


class ServoSafetyTest(unittest.TestCase):
    def setUp(self):
        self.guard = TableGuard([0., 0., .61, .31, .6, 0., 0., 0.], .005)

    def test_continue_in_acknowledged_tcp_frame(self):
        measured = pose()
        reference = pose(x=.010, yaw=.05)
        point, quat = self.guard.target(measured, pose(x=.005, z=0., yaw=.02), reference)
        np.testing.assert_allclose(point, [.01+.005*np.cos(.05), .005*np.sin(.05), .1])
        np.testing.assert_allclose(Rotation.from_quat(quat).as_rotvec(), [0, 0, .07])

    def test_hold_rechecks_and_repeats_only_the_exact_accepted_pose(self):
        node = Mock(spec=ServoSafety)
        node.pub = Mock()
        node.guard = self.guard
        node.last_command = 1_000_000_000
        now = 1_120_000_000
        node.get_clock.return_value.now.return_value = ClockTime(nanoseconds=now)
        node.poses = [(now - 10_000_000, pose())]
        node.accepted = PoseStamped(pose=pose(x=.01, yaw=.03))
        node.accepted.header.stamp.sec = 1
        request = PoseStamped(pose=pose(z=0.))
        request.header.frame_id = 'gripper_tcp_hold'
        request.header.stamp = Time(sec=1, nanosec=120_000_000)

        request.pose.position.x = .001
        ServoSafety.command(node, request)
        request.pose.position.x = 0.
        node.poses = [(now - 10_000_000, pose(x=-.1))]
        ServoSafety.command(node, request)
        node.pub.publish.assert_not_called()

        node.poses = [(now - 10_000_000, pose())]
        ServoSafety.command(node, request)
        node.pub.publish.assert_called_once()
        target = node.pub.publish.call_args.args[0]
        self.assertEqual(target.pose, node.accepted.pose)
        self.assertEqual(target.header.stamp, request.header.stamp)

    def test_table_correction_uses_accepted_origin_and_excludes_lead_limit(self):
        point, _, raised = self.guard.project(pose(z=.04), pose(z=-.01), pose(z=.006))
        self.assertAlmostEqual(point[2], .005)
        self.assertAlmostEqual(raised, .009)
        point, _, raised = self.guard.project(pose(z=.1), pose(z=-.2))
        self.assertAlmostEqual(point[2], .028)
        self.assertEqual(raised, 0.)

    def test_lead_is_bounded_relative_to_measured_tcp(self):
        measured = pose()
        point, quat = self.guard.target(measured, pose(x=.01, z=0., yaw=.05), pose(x=.070, yaw=.09))
        self.assertAlmostEqual(np.linalg.norm(point-[0, 0, .1]), .072)
        self.assertAlmostEqual(Rotation.from_quat(quat).magnitude(), .1)

    def test_reject_measured_tcp_below_table_and_invalid_quaternion(self):
        with self.assertRaises(ValueError):
            self.guard.target(pose(z=-.001), pose(z=0.))
        with self.assertRaises(ValueError):
            self.guard.target(pose(), Pose(orientation=Quaternion(w=0.)))

    def test_tilted_gripper_is_clamped_above_sloped_table(self):
        guard = TableGuard([0., 0., .61, .31, .6, 0., .02, -.01], .005,
                           [[-.05, 0., -.012], [.05, 0., -.012]])
        measured = pose(z=.08)
        tilt = Rotation.from_euler('y', .08)
        measured.orientation = Quaternion(**dict(zip('xyzw', tilt.as_quat())))
        request = pose(x=.015, z=-.07)
        point, quat = guard.target(measured, request)
        vertices = point + Rotation.from_quat(quat).apply(guard.tool)
        self.assertAlmostEqual(guard.surface.distance(vertices).min(), .005)
        self.assertGreater(point[2], guard.surface.height(point[:2]) + .005)

    def test_reject_low_fingers_with_tcp_still_above_table(self):
        guard = TableGuard([0., 0., .61, .31, 0., 0., 0., 0.], .005, [[0., 0., -.018]])
        with self.assertRaisesRegex(ValueError, 'Measured gripper'):
            guard.target(pose(z=.012), pose(z=.01))

    def test_rotated_table_projection_extension(self):
        workspace = dict(center=[.4, -.2], yaw=.8, table_plane=dict(origin_xy=[0., 0.], z_m=.01, slope_xy=[0., 0.]))
        center, half, yaw, axes = table_bounds(workspace, tcp_projection=True)
        np.testing.assert_allclose(half, [.66, .36])
        guard = TableGuard([*center, *half, yaw, .01, 0., 0.], .005)
        for axis, physical_half in zip(axes, (.61, .31)):
            for side in (-1., 1.):
                xy = center + side * axis * (physical_half+.049)
                self.assertFalse(cube_search_region(workspace, .04)(np.r_[xy, .03]))
                self.assertEqual(markers(workspace, xy, Time()).markers[1].color.g, 1.)
                point, _ = guard.target(pose(*xy), pose(z=0.))
                np.testing.assert_allclose(point[:2], center + side * axis * (physical_half+.045))
                beyond = center + side * axis * (physical_half+.051)
                with self.assertRaises(ValueError):
                    guard.target(pose(*beyond), pose(z=0.))
                self.assertEqual(markers(workspace, beyond, Time()).markers[1].color.r, 1.)

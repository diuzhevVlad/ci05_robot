import unittest

import numpy as np
from geometry_msgs.msg import Pose, Quaternion
from scipy.spatial.transform import Rotation

from ci05_pick_place.servol_safety import TableGuard


def pose(x=0., y=0., z=.1, yaw=0.):
    result = Pose()
    p, q = result.position, result.orientation
    p.x, p.y, p.z = x, y, z
    q.x, q.y, q.z, q.w = Rotation.from_euler('z', yaw).as_quat().tolist()
    return result


class ServoSafetyTest(unittest.TestCase):
    def setUp(self):
        self.guard = TableGuard([0., 0., .61, .31, .6, 0.], .005)

    def test_continue_in_acknowledged_tcp_frame(self):
        measured = pose()
        reference = pose(x=.010, yaw=.05)
        point, quat = self.guard.target(measured, pose(x=.005, z=0., yaw=.02), reference)
        np.testing.assert_allclose(point, [.01+.005*np.cos(.05), .005*np.sin(.05), .1])
        np.testing.assert_allclose(Rotation.from_quat(quat).as_rotvec(), [0, 0, .07])

    def test_lead_is_bounded_relative_to_measured_tcp(self):
        measured = pose()
        point, quat = self.guard.target(measured, pose(x=.01, z=0., yaw=.05), pose(x=.035, yaw=.09))
        self.assertAlmostEqual(np.linalg.norm(point-[0, 0, .1]), .036)
        self.assertAlmostEqual(Rotation.from_quat(quat).magnitude(), .1)

    def test_reject_measured_tcp_below_table_and_invalid_quaternion(self):
        with self.assertRaises(ValueError):
            self.guard.target(pose(z=-.001), pose(z=0.))
        with self.assertRaises(ValueError):
            self.guard.target(pose(), Pose(orientation=Quaternion(w=0.)))

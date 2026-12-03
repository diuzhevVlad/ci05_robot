import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ci05_pick_place.servo_motion import PERIOD, PosePID
from ci05_pick_place.servol_expert import point_tool_at


class ExpertSpeedTest(unittest.TestCase):
    def test_servo_ramps_up_to_speed_cap(self):
        gains = (2.5, 0., .05)
        pid = PosePID(gains, gains)
        pose = np.zeros(3), Rotation.identity()
        goal = np.eye(4)
        goal[0, 3] = .25
        steps = [pid.step(pose, pose, goal, PERIOD)[0][0] for _ in range(5)]
        np.testing.assert_allclose(steps, [.0015, .003, .0045, .006, .006])


class ApproachOrientationTest(unittest.TestCase):
    def test_tool_axis_updates_with_tcp_position(self):
        final = np.diag([1., -1., -1.])
        object_center = np.zeros(3)
        for x in (-.03, .03):
            point = np.array([x, 0., .20])
            orientation = point_tool_at(point, object_center, final, blend=1.)
            np.testing.assert_allclose(orientation[:, 2], -point / np.linalg.norm(point), atol=1e-8)

    def test_look_at_respects_tilt_limit_and_final_orientation(self):
        final = np.diag([1., -1., -1.])
        point = np.array([.30, 0., .05])
        orientation = point_tool_at(point, np.zeros(3), final, blend=1.)
        tilt = Rotation.from_matrix(orientation @ final.T).magnitude()
        self.assertAlmostEqual(tilt, np.deg2rad(25.))
        np.testing.assert_array_equal(point_tool_at(point, np.zeros(3), final, blend=0.), final)

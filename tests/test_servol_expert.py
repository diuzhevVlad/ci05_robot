import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ci05_pick_place.servo_motion import PERIOD, PosePID


class ExpertSpeedTest(unittest.TestCase):
    def test_servo_ramps_up_to_speed_cap(self):
        gains = (2.5, 0., .05)
        pid = PosePID(gains, gains)
        pose = np.zeros(3), Rotation.identity()
        goal = np.eye(4)
        goal[0, 3] = .25
        steps = [pid.step(pose, pose, goal, PERIOD)[0][0] for _ in range(5)]
        np.testing.assert_allclose(steps, [.0015, .003, .0045, .006, .006])

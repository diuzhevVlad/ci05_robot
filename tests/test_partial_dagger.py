import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ci05_pick_place.surface import Surface
from tools.collect_partial_dagger import Bounded, Takeover, gate


class HandoffTest(unittest.TestCase):
    def setUp(self):
        self.table = Surface([0., 0.], 0., [0., 0.])
        self.origin = np.array([0., 0., .21]), Rotation.identity()
        self.goal = np.zeros(3)

    def test_jaw_changes_require_the_expert(self):
        for carry in (False, True):
            with self.assertRaisesRegex(Takeover, 'jaw_vote'):
                gate([0.] * 6 + [int(not carry)], [self.origin], self.table, self.goal, carry)
        self.assertIsNone(Bounded.command_jaws(None, 1, 0))

    def test_check_both_measured_and_acknowledged_height(self):
        low = np.array([0., 0., .14]), Rotation.identity()
        origins = [self.origin, low]
        step = [0., 0., -.01, 0., 0., 0.]
        with self.assertRaisesRegex(Takeover, 'final_approach'):
            gate(step + [0], origins, self.table, self.goal, False)
        gate(step + [1], origins, self.table, self.goal, True)

    def test_lateral_deviation_near_the_table(self):
        offset = np.array([.15, 0., .19]), Rotation.identity()
        with self.assertRaisesRegex(Takeover, 'lateral_error'):
            gate([0.] * 7, [offset], self.table, self.goal, False)

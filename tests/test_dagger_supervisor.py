import unittest
from unittest.mock import Mock

import numpy as np
from builtin_interfaces.msg import Time
from scipy.spatial.transform import Rotation

from ci05_pick_place.dagger_supervisor import Disagreement
from ci05_pick_place.vla_provider import decode


class DisagreementTest(unittest.TestCase):
    def test_requires_continuous_disagreement_from_fresh_steps(self):
        motion = Mock(gains=((2.5, 0., .05), (2.5, 0., .05)))
        motion.feedback.return_value = (np.zeros(3), Rotation.identity())
        motion.node.latest = {}
        comparison = Disagreement(motion, lambda _: np.eye(4), 2., .005, .05)

        def observe(ms, shift, age=0):
            stamp = Time(sec=ms // 1000, nanosec=(ms % 1000) * 1_000_000)
            msg, _ = decode([shift, 0., 0., 0., 0., 0., 0.], stamp)
            motion.node.get_clock.return_value.now.return_value.nanoseconds = (ms + age) * 1_000_000
            return comparison.observe(msg)

        for ms in range(1000, 2600, 100):
            self.assertIsNone(observe(ms, .02))
        self.assertIsNone(observe(2600, 0.))
        for ms in range(2700, 4600, 100):
            self.assertIsNone(observe(ms, .02))
        self.assertIsNone(observe(4700, .02, age=160))
        self.assertIsNone(observe(5000, .02))
        for ms in range(5100, 7000, 100):
            self.assertIsNone(observe(ms, .02))
        self.assertIn('2.0 s', observe(7000, .02))

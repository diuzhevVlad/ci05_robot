import unittest
from unittest.mock import Mock

from builtin_interfaces.msg import Time
from sensor_msgs.msg import JointState
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
import numpy as np

from ci05_pick_place.vla_provider import decode, MAX_AGE_NS, PERIOD_NS, Provider, select_window


class ProviderTest(unittest.TestCase):
    def test_stop_fault_reaches_provider_warning(self):
        node = Mock(spec=Provider)
        node.get_clock.return_value.now.return_value.nanoseconds = 1_005_000_000
        node.status.side_effect = lambda msg, age: Provider.status(node, msg, age)
        node.arm_status = DiagnosticArray()
        node.arm_status.header.stamp.sec = 1
        node.arm_status.status = [DiagnosticStatus(level=DiagnosticStatus.ERROR, message='Stop=false Clear=true')]
        self.assertEqual(Provider.execution_blocker(node), 'Arm: Stop=false Clear=true')

    def test_expired_rgb_releases_next_fresh_window_without_dispatch(self):
        node = Mock(spec=Provider)
        node.live = True
        node.future = Mock()
        node.future.done.return_value = True
        node.decision = Mock(nanoseconds=1_000_000_000)
        node.last_used = node.decision.nanoseconds - MAX_AGE_NS + 5_000_000
        node.get_clock.return_value.now.return_value.nanoseconds = node.decision.nanoseconds + 15_000_000
        node.next_decision = node.decision.nanoseconds + PERIOD_NS
        node.arm = Mock()
        Provider.collect(node)
        self.assertIsNone(node.future)
        self.assertEqual(node.next_decision, 0)
        node.arm.publish.assert_not_called()

    def test_pair_uses_receipt_cutoffs_and_capture_freshness(self):
        t = 4 * PERIOD_NS
        frames = [(t + ms*10**6, t + (ms-8)*10**6, np.uint8(n))
                  for n, ms in enumerate([-121, -89, -55, -23, 4])]
        captured, pair = select_window(frames, t)
        self.assertEqual(captured, frames[3][1])
        self.assertEqual(pair.tolist(), [0, 3])
        self.assertIsNone(select_window(frames[:1], t))
        self.assertIsNone(select_window(frames, t + 4*PERIOD_NS))
        self.assertIsNone(select_window([(r, r-200_000_000, p) for r, _, p in frames], t))

    def test_turbo_uses_measured_joints_and_marks_stale_gripper(self):
        t = 2_000_000_000
        node = Mock(spec=Provider)
        node.frames = [(t, t-1, np.zeros((224, 224, 3), np.uint8))]
        node.arm_sample = (t-1, [1., 2., 3., 4., 5., 6.])
        node.jaw_sample = (t-MAX_AGE_NS, [.7])
        _, (_, state) = Provider.turbo_observation(node, t)
        np.testing.assert_allclose(state, [1, 2, 3, 4, 5, 6, .7, 1])
        _, (_, state) = Provider.turbo_observation(node, t+1)
        np.testing.assert_allclose(state[-2:], [0, 0])
        self.assertIsNone(Provider.turbo_observation(node, t+MAX_AGE_NS))

    def test_joint_feedback_is_ordered_by_name(self):
        msg = JointState(name=['joint2', 'joint1'], position=[2., 1.])
        sample = Provider.joint_sample(None, msg, ['joint1', 'joint2'])
        self.assertEqual(sample[1], [1., 2.])
        self.assertIsNone(Provider.joint_sample(None, msg, ['joint6']))

    def test_action_contract(self):
        delta, close = decode([.002, 0., 0., 0., 0., .1, 1], Time(sec=4))
        self.assertEqual((delta.header.stamp.sec, delta.header.frame_id, close), (4, 'gripper_tcp', 5900))
        self.assertEqual(delta.pose.position.x, .002)
        self.assertAlmostEqual(delta.pose.orientation.z, np.sin(.05))
        self.assertEqual(decode([0]*7, Time())[1], 0)
        for bad in ([0]*6, [np.nan]*7, [0]*6 + [.3]):
            with self.assertRaises(ValueError):
                decode(bad, Time())

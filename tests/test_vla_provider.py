import unittest
from unittest.mock import Mock

from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
import numpy as np
from rclpy.time import Time as ClockTime

from ci05_pick_place.vla_provider import (decode, MAX_AGE_NS, PERIOD_NS, INFERENCE_RESERVE_NS,
                                         Provider)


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
        node.command_jaws.assert_not_called()

    def test_current_prediction_commands_jaws_without_waiting_for_arm_ack(self):
        node = Mock(spec=Provider)
        node.live = True
        node.execution_blocker.return_value = ''
        node.arm, node.grip, node.preview, node.preview_grip = (Mock() for _ in range(4))
        node.grip_status = Mock()
        node.command_jaws.side_effect = lambda target, now: Provider.command_jaws(node, target, now)

        def step(index, close, position, phase):
            now = ClockTime(nanoseconds=2_000_000_000 + index * PERIOD_NS)
            node.get_clock.return_value.now.return_value = now
            node.decision = now
            node.last_used = now.nanoseconds
            node.future = Mock()
            node.future.result.return_value = [0.] * 6 + [close]
            state = dict(position=str(position), torque_reached=str(int(phase == 'torque_contact')))
            node.status.return_value = state, phase
            Provider.collect(node)

        step(0, 1, 8, 'idle')
        self.assertEqual(node.grip.publish.call_args.args[0].data, 5900)
        step(1, 0, 5700, 'torque_contact')
        self.assertEqual([c.args[0].data for c in node.grip.publish.call_args_list], [5900, 0])
        ack = PoseStamped()
        ack.header.frame_id = 'base_link'
        ack.header.stamp = Time(sec=2)
        Provider.accepted(node, ack)
        self.assertEqual(node.last_accepted_stamp, 2_000_000_000)
        step(2, 0, 8, 'idle')
        step(3, 1, 5700, 'torque_contact')
        step(4, 1, 3000, 'moving')
        node.execution_blocker.return_value = 'Gripper fault'
        step(5, 1, 8, 'idle')
        node.live = False
        step(6, 1, 8, 'idle')
        self.assertEqual(node.grip.publish.call_count, 2)
        self.assertEqual(node.arm.publish.call_count, 5)
        self.assertEqual(node.preview_grip.publish.call_count, 7)

    def test_smolvla_stamps_dispatch_and_holds_only_a_recent_acknowledged_target(self):
        node = Mock(spec=Provider)
        node.live = True
        node.execution_blocker.return_value = ''
        node.arm, node.grip, node.preview, node.preview_grip = (Mock() for _ in range(4))
        node.future = Mock()
        node.future.done.return_value = True
        node.future.result.return_value = [.001, 0., 0., 0., 0., 0., 0.]
        motion = 2_000_000_000
        node.decision = ClockTime(nanoseconds=motion - PERIOD_NS)
        node.last_used = motion - 130_000_000
        node.get_clock.return_value.now.return_value = ClockTime(nanoseconds=motion)
        Provider.collect(node)
        self.assertEqual(node.arm.publish.call_args.args[0].header.stamp, Time(sec=2))

        hold = motion + 120_000_000
        node.get_clock.return_value.now.return_value = ClockTime(nanoseconds=hold)
        node.last_capture = hold - 30_000_000
        node.arm_sample = (hold - 10_000_000, [0.] * 6)
        node.last_accepted_stamp = -1
        Provider.hold_between_results(node)
        self.assertEqual(node.arm.publish.call_count, 1)

        for offset in (120_000_000, 240_000_000, 360_000_000, 480_000_000):
            hold = motion + offset
            node.get_clock.return_value.now.return_value = ClockTime(nanoseconds=hold)
            node.last_capture = hold - 30_000_000
            node.arm_sample = (hold - 10_000_000, [0.] * 6)
            node.last_accepted_stamp = node.last_arm_stamp
            Provider.hold_between_results(node)
        self.assertEqual(node.arm.publish.call_count, 4)
        command = node.arm.publish.call_args.args[0]
        self.assertEqual(command.header.stamp, Time(sec=2, nanosec=360_000_000))
        self.assertEqual(command.header.frame_id, 'gripper_tcp_hold')
        self.assertEqual(command.pose.orientation.w, 1.)
        self.assertEqual(node.last_motion_stamp, motion)
        node.grip.publish.assert_not_called()

    def test_smolvla_waits_for_a_frame_with_enough_inference_time(self):
        t = 2_000_000_000
        node = Mock(spec=Provider)
        node.future = None
        node.get_clock.return_value.now.return_value.nanoseconds = t
        node.next_decision = t
        inputs = (Mock(), Mock())
        old = t - MAX_AGE_NS + INFERENCE_RESERVE_NS - 1
        node.last_capture, node.last_used = old, old - PERIOD_NS
        node.state_observation.return_value = old, inputs
        node.pool, node.predictor = Mock(), Mock()
        Provider.decide(node)
        node.pool.submit.assert_not_called()
        self.assertEqual(node.next_decision, t)
        self.assertEqual(node.last_used, old - PERIOD_NS)

        node.last_capture = old + 1
        node.next_decision = t - 10_000_000
        node.state_observation.return_value = node.last_capture, inputs
        Provider.decide(node)
        node.pool.submit.assert_called_once_with(node.predictor.predict, *inputs)
        self.assertEqual(node.last_used, node.last_capture)
        self.assertEqual(node.next_decision, t + PERIOD_NS - 10_000_000)

    def test_smolvla_uses_measured_joints_and_marks_stale_gripper(self):
        t = 2_000_000_000
        node = Mock(spec=Provider)
        node.last_capture = t - 1
        node.frame = np.zeros((360, 640, 3), np.uint8)
        node.arm_sample = (t-1, [1., 2., 3., 4., 5., 6.])
        node.jaw_sample = (t-MAX_AGE_NS, [.7])
        _, (_, state) = Provider.state_observation(node, t)
        np.testing.assert_allclose(state, [1, 2, 3, 4, 5, 6, .7, 1])
        _, (_, state) = Provider.state_observation(node, t+1)
        np.testing.assert_allclose(state[-2:], [0, 0])
        self.assertIsNone(Provider.state_observation(node, t+MAX_AGE_NS))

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

import unittest
from concurrent.futures import Future
from unittest.mock import Mock

from builtin_interfaces.msg import Time
from sensor_msgs.msg import JointState
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
import numpy as np
from rclpy.time import Time as ClockTime

from ci05_pick_place.vla_provider import (decode, MAX_AGE_NS, PERIOD_NS, STATE_POLICY_INFERENCE_RESERVE_NS,
                                         Provider, select_window, StepAndWait)


class ProviderTest(unittest.TestCase):
    def test_step_and_wait_uses_a_post_settle_frame_and_plays_six_actions_after_slow_inference(self):
        node = Mock(spec=Provider)
        node.live = False
        node.future = None
        node.last_used = -1
        node.arm_sample = (0, [0.] * 6)
        node.jaw_sample = None
        node.preview, node.preview_grip, node.pool, node.predictor = (Mock() for _ in range(4))
        node.get_parameter.return_value.value = False
        pending = Future()
        node.pool.submit.return_value = pending
        batch = StepAndWait(node)
        start = 2_000_000_000
        batch.quiet_since = start - PERIOD_NS - 20_000_000
        rgb = np.zeros((360, 640, 3), dtype=np.uint8)
        state = np.array([0.] * 6 + [1., 1.])

        def tick(now, capture):
            batch.joint_stamp = now
            node.state_observation.return_value = (capture, (rgb, state))
            node.get_clock.return_value.now.return_value = ClockTime(nanoseconds=now)
            batch.tick()

        tick(start, start - 30_000_000)
        node.pool.submit.assert_not_called()
        tick(start, start - 10_000_000)
        node.pool.submit.assert_called_once()
        pending.set_result([[.001, 0., 0., 0., 0., 0., 0.]] * 6)
        finished = start + 500_000_000
        node.get_clock.return_value.now.return_value = ClockTime(nanoseconds=finished)
        node.state_observation.return_value = None
        batch.tick()
        self.assertIs(node.future, pending)
        node.preview.publish.assert_not_called()
        for i in range(7):
            now = finished + i * PERIOD_NS
            tick(now, now - 10_000_000)
        self.assertEqual(node.preview.publish.call_count, 6)
        self.assertEqual(node.pool.submit.call_count, 1)
        self.assertEqual(batch.idle_after, finished + 6 * PERIOD_NS)

    def test_step_and_wait_discards_prediction_after_the_scene_changes(self):
        node = Mock(spec=Provider)
        node.live = False
        node.future = Future()
        node.future.set_result([[.001, 0., 0., 0., 0., 0., 0.]])
        node.last_used = 1_000_000_000
        node.jaw_sample = None
        node.preview = Mock()
        node.get_parameter.return_value.value = False
        batch = StepAndWait(node)
        batch.anchor = (np.zeros(6), 1., np.zeros((36, 64, 3), dtype=np.int16))
        batch.quiet_since, batch.joint_stamp = 1_000_000_000, 2_000_000_000
        node.get_clock.return_value.now.return_value = ClockTime(nanoseconds=batch.joint_stamp)
        rgb = np.zeros((360, 640, 3), dtype=np.uint8)
        rgb[50:150, 50:150] = 255
        node.state_observation.return_value = (batch.joint_stamp - 10, (rgb, [0.] * 6 + [1., 1.]))
        batch.tick()
        node.preview.publish.assert_not_called()
        self.assertIsNone(node.future)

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
        node.exec_steps = 1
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

    def test_smolvla_stamps_dispatch_and_holds_only_a_recent_acknowledged_target(self):
        node = Mock(spec=Provider)
        node.live = node.smolvla = True
        node.exec_steps = 1
        node.execution_blocker.return_value = ''
        node.arm, node.grip, node.preview, node.preview_grip = (Mock() for _ in range(4))
        node.future = Mock()
        node.future.done.return_value = True
        node.future.result.return_value = [.001, 0., 0., 0., 0., 0., 0.]
        motion = 2_000_000_000
        node.decision = ClockTime(nanoseconds=motion - PERIOD_NS)
        node.last_used = motion - 130_000_000
        node.previous_vote = None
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

    def test_turbo_waits_for_a_frame_with_enough_inference_time(self):
        t = 2_000_000_000
        node = Mock(spec=Provider)
        node.state_policy = True
        node.future = None
        node.get_clock.return_value.now.return_value.nanoseconds = t
        node.next_decision = t
        inputs = (Mock(), Mock())
        old = t - MAX_AGE_NS + STATE_POLICY_INFERENCE_RESERVE_NS - 1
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

    def test_turbo_uses_measured_joints_and_marks_stale_gripper(self):
        t = 2_000_000_000
        node = Mock(spec=Provider)
        node.wrist_crop = False
        node.frames = [(t, t-1, np.zeros((224, 224, 3), np.uint8))]
        node.arm_sample = (t-1, [1., 2., 3., 4., 5., 6.])
        node.jaw_sample = (t-MAX_AGE_NS, [.7])
        _, (_, state) = Provider.state_observation(node, t)
        np.testing.assert_allclose(state, [1, 2, 3, 4, 5, 6, .7, 1])
        _, (_, state) = Provider.state_observation(node, t+1)
        np.testing.assert_allclose(state[-2:], [0, 0])
        self.assertIsNone(Provider.state_observation(node, t+MAX_AGE_NS))

    def test_crop_hands_off_to_full_frame_once_the_jaws_close(self):
        t = 2_000_000_000
        node = Mock(spec=Provider)
        node.wrist_crop = True
        node.pickup_finished = False
        full = np.zeros((224, 224, 3), np.uint8)
        crop = np.ones_like(full)
        node.frames = [(t, t, (full, crop))]
        node.arm_sample = (t, [0.] * 6)
        node.jaw_sample = (t, [1.])
        _, (pixels, state) = Provider.state_observation(node, t)
        self.assertIs(pixels, crop)
        self.assertEqual(state[-1], 1)

        node.jaw_sample = (t, [.5])
        _, (pixels, state) = Provider.state_observation(node, t)
        self.assertIs(pixels, full)
        self.assertEqual(state[-1], 0)
        node.jaw_sample = (t, [1.])
        self.assertIs(Provider.state_observation(node, t)[1][0], full)

    def test_joint_feedback_is_ordered_by_name(self):
        msg = JointState(name=['joint2', 'joint1'], position=[2., 1.])
        sample = Provider.joint_sample(None, msg, ['joint1', 'joint2'])
        self.assertEqual(sample[1], [1., 2.])
        self.assertIsNone(Provider.joint_sample(None, msg, ['joint6']))

    def test_continuation_requires_acknowledgment_and_fresh_feedback_and_only_moves_arm(self):
        node = Mock(spec=Provider)
        t = 2_000_000_000
        due = t + PERIOD_NS
        source = t - 30_000_000
        queued = (t, source, [.001, 0., 0., 0., 0., 0., 0.])
        node.live = True
        node.next_arm_time = due
        node.next_jaw_time = 0
        node.get_clock.return_value.now.return_value = ClockTime(nanoseconds=due)
        node.last_capture = due - 30_000_000
        node.arm_sample = (due - 10_000_000, [0.] * 6)
        node.jaw_sample = (due - 10_000_000, [1.])
        node.execution_blocker.return_value = ''
        node.arm, node.grip, node.preview, node.preview_grip = (Mock() for _ in range(4))

        node.continuation, node.last_accepted_stamp = queued, -1
        Provider.continue_chunk(node)
        node.arm.publish.assert_not_called()
        self.assertIsNone(node.continuation)

        node.continuation, node.last_accepted_stamp = queued, t
        node.last_capture = source
        Provider.continue_chunk(node)
        node.arm.publish.assert_not_called()

        node.continuation = queued
        node.last_capture = due - 30_000_000
        Provider.continue_chunk(node)
        node.arm.publish.assert_called_once()
        node.grip.publish.assert_not_called()
        node.preview_grip.publish.assert_not_called()
        self.assertEqual(node.last_arm_stamp, due)
        self.assertIsNone(node.continuation)

    def test_action_contract(self):
        delta, close = decode([.002, 0., 0., 0., 0., .1, 1], Time(sec=4))
        self.assertEqual((delta.header.stamp.sec, delta.header.frame_id, close), (4, 'gripper_tcp', 5900))
        self.assertEqual(delta.pose.position.x, .002)
        self.assertAlmostEqual(delta.pose.orientation.z, np.sin(.05))
        self.assertEqual(decode([0]*7, Time())[1], 0)
        for bad in ([0]*6, [np.nan]*7, [0]*6 + [.3]):
            with self.assertRaises(ValueError):
                decode(bad, Time())

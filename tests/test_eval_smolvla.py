import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
from scipy.spatial.transform import Rotation

from ci05_pick_place import eval_smolvla as ev
from ci05_pick_place.reset import NoResetPose, choose_reset_pose, sample_reset_pose
from ci05_pick_place.surface import Surface


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.motion = Mock()
        self.node = self.motion.node
        self.motion.table = Surface([0., 0.], 0., [0., 0.])
        self.motion.bounds = np.zeros(2), np.array([.61, .31]), 0., np.eye(2)
        self.down = Rotation.from_euler('x', np.pi)
        self.low = np.array([0., 0., .045]), self.down
        self.high = np.array([0., 0., .2]), self.down
        self.args = SimpleNamespace(timeout=2., trials=2, skip_reset=False, no_video=True,
                                    fast_reset=False, reset_near=None)

    def test_deadline_blocks_arm_and_jaws(self):
        pub = Mock()
        with self.assertRaises(ev.Deadline):
            ev.TimedOutput(pub, 0).publish('late')
        pub.publish.assert_not_called()

    def test_gripper_feedback(self):
        def state(pos, torque, phase='idle'):
            return ev.jaw_state(SimpleNamespace(message=phase),
                                dict(position=str(pos), torque_reached=str(torque), position_reached='1'))
        self.assertEqual(state(0, 0), 'open')
        self.assertEqual(state(5900, 0), 'empty')
        self.assertEqual(state(4300, 1), 'holding')
        self.assertEqual(state(2000, 0), 'uncertain')
        self.assertEqual(state(5900, 1), 'uncertain')
        self.assertIsNone(state(4300, 1, 'moving'))

    def test_placement_needs_full_cube_and_model_lift_and_release(self):
        report = dict(reason='release_requested', grasp_confirmed=True, max_lift_m=.05)
        center = np.array([.022, 0., .02])
        self.assertEqual(ev.verdict(center, 0., np.zeros(3), 0., report), 'success')
        self.assertEqual(ev.verdict(center, np.pi/4, np.zeros(3), 0., report), 'failure')
        report['max_lift_m'] = .01
        self.assertEqual(ev.verdict(center, 0., np.zeros(3), 0., report), 'unknown')
        report.update(reason='timeout', max_lift_m=.10)
        self.assertEqual(ev.verdict(center, 0., np.zeros(3), 0., report), 'failure')

    def test_full_duration_scores_only_the_final_policy_release(self):
        commands = [dict(target=5900, settled='holding', lift_m=.08), dict(target=0, settled='open')]
        report = dict(full_duration=True, reason='timeout', grasp_confirmed=True, max_lift_m=.08,
                      jaws_at_stop='open', jaw_commands=commands)
        poses = np.array([0., 0., .02]), 0., np.zeros(3), 0.
        self.assertEqual(ev.verdict(*poses, report), 'success')
        commands.append(dict(target=5900, settled='holding', lift_m=.01))
        report['jaws_at_stop'] = 'holding'
        self.assertEqual(ev.verdict(*poses, report), 'failure')
        commands.append(dict(target=0))
        report['jaws_at_stop'] = 'open'
        self.assertEqual(ev.verdict(*poses, report), 'unknown')

    def test_full_duration_settles_again_for_every_jaw_command(self):
        provider = ev.TrialProvider.__new__(ev.TrialProvider)
        provider.motion = self.motion
        self.motion.feedback.return_value = self.low
        provider.get_clock = Mock()
        provider.get_clock.return_value.now.return_value.nanoseconds = 100
        provider.status = Mock()
        provider.terminal = None
        commands = []
        provider.report = dict(local_only=True, full_duration=True, jaw_commands=commands)
        for target, position, state in [(5900, 5900, 'empty'), (0, 8, 'open'), (5900, 5600, 'holding')]:
            commands.append(dict(time_ns=1, target=target))
            self.assertTrue(provider.closing_jaws())
            fields = dict(position=str(position), torque_reached=str(int(state=='holding')), position_reached='1')
            provider.status.return_value = fields, 'idle'
            msg = SimpleNamespace(status=[SimpleNamespace(message='idle')])
            with patch.object(ev, 'stamp_ns', side_effect=[1, 2]):
                provider.grip_diagnostics(msg)
                self.assertTrue(provider.closing_jaws())
                provider.grip_diagnostics(msg)
            self.assertEqual(commands[-1]['settled'], state)
            self.assertFalse(provider.closing_jaws())
            self.assertIsNone(provider.terminal)

    def test_avoid_target(self):
        rng = np.random.default_rng(42)
        target = np.array([.18, -.03])
        for _ in range(100):
            xy = sample_reset_pose(rng, np.zeros(3), dict(center=[0., 0.], yaw=.1), avoid=target)
            self.assertGreaterEqual(np.linalg.norm(xy-target), .12)

    def test_local_reset_stays_near_anchor_and_rejects_unreachable_sample(self):
        rng = np.random.default_rng(42)
        workspace = dict(center=[.52, -.34], yaw=-2.25)
        axes = ev.table_bounds(workspace)[3]
        cube = np.array([.609, -.212, -.004])
        anchor = np.array([.405, -.35])
        for _ in range(50):
            point = sample_reset_pose(rng, cube, workspace, near=anchor)
            self.assertLessEqual(np.max(abs(axes @ (point-anchor))), .020)
            self.assertLessEqual(np.linalg.norm(point-cube[:2]), .30)
        with self.assertRaises(ValueError):
            sample_reset_pose(rng, cube, workspace, near=cube[:2])

    def test_reset_tries_only_requested_regions_before_grasp(self):
        rng = np.random.default_rng(42)
        cube = np.array([.5126, -.0851, -.0065])
        workspace = dict(center=[.5179, -.3365], yaw=-2.2582)
        too_far, valid, too_close = [.49, -.49], [.38, -.31], [.465, -.17]
        args = rng, cube, workspace, cube[:2], too_far
        point, selected = choose_reset_pose(*args, [valid, too_close])
        self.assertEqual(selected, valid)
        self.assertTrue(.15 <= np.linalg.norm(point - cube[:2]) <= .30)
        with self.assertRaises(NoResetPose):
            choose_reset_pose(*args, [too_close])

    def test_optional_target_accepts_close_or_missing_paper_without_inventing_a_pose(self):
        self.node.joints.return_value = np.zeros(6)
        cube = np.array([0., 0., .02])
        report = dict(skip_reset=False, optional_target=True)
        for paper in (None, np.zeros(3)):
            with patch.object(ev, 'reset') as reset, patch.object(ev, 'require_open'), \
                    patch.object(ev, 'random_start'), \
                    patch.object(ev, 'starting_poses', return_value=(cube, 0., paper)):
                self.assertIs(ev.prepare(self.motion, report, [])[3], paper)
                self.assertIsNone(reset.call_args.kwargs['avoid'])
        report.update(target=None, start_cube=cube, local_only=True)
        self.assertEqual(ev.inspect(self.motion, report), 'unknown')
        self.node.move.assert_not_called()

    def test_manual_target_series_resets_then_waits_and_uses_only_new_frames(self):
        self.args.manual_target = self.args.optional_target = self.args.full_duration = True
        self.args.local_only = True
        self.node.joints.return_value = np.zeros(6)
        self.motion.feedback.return_value = self.high
        clock = self.node.get_clock.return_value.now.return_value
        clock.nanoseconds = 1_000_000_000
        events = []
        targets = [np.array([.01, 0., 0.]), None]

        def prompt(message):
            events.append('prompt')
            trial = events.count('prompt')
            clock.nanoseconds += 1_000_000_000
            return f'start {trial}'

        def fresh(topic, after):
            self.assertEqual(after, clock.nanoseconds / 1e9)
            if topic.endswith('/target'):
                return targets[events.count('prompt') - 1]
            return np.array([0., 0., .02])

        def policy(motion, predictor, timeout, report):
            events.append('policy')
            self.assertEqual(timeout, 2.)
            report.update(policy_start_ns=1, reason='timeout', jaw_commands=[dict(target=0)])
            return 'open'

        self.node.fresh.side_effect = fresh
        self.node.pose.side_effect = lambda point, name: (point, 0.)
        with tempfile.TemporaryDirectory() as output, patch.object(ev, 'check_workspace'), \
                patch.object(ev, 'require_open'), patch.object(ev, 'snapshot'), \
                patch.object(ev, 'reset', side_effect=lambda *a, **kw: events.append('reset')), \
                patch.object(ev, 'random_start', side_effect=lambda *a, **kw: events.append('view')), \
                patch.object(ev, 'sys'), patch.object(ev.termios, 'tcflush'), \
                patch('builtins.input', side_effect=prompt), patch.object(ev, 'set_depth'), \
                patch.object(ev, 'rollout', side_effect=policy), patch.object(ev, 'recover'), \
                patch.object(ev, 'inspect') as inspect, patch.object(ev, 'observe_result', return_value='unknown'):
            folder = Path(output)
            ev.run_trials(self.motion, None, self.args, folder)
            self.assertEqual(events, ['reset', 'view', 'prompt', 'policy'] * 2)
            inspect.assert_not_called()
            self.assertEqual(self.node.check_start.call_count, 2)
            first, second = [json.loads(p.read_text()) for p in sorted(folder.glob('trial_*/result.json'))]
            self.assertEqual(first['target'], targets[0].tolist())
            self.assertIsNone(second['target'])
            self.assertIn('target_wait_s', first)

    def test_manual_target_quit_never_starts_policy_or_another_reset(self):
        self.args.manual_target = self.args.optional_target = True
        self.motion.feedback.return_value = self.high
        self.node.joints.return_value = np.zeros(6)
        self.node.get_clock.return_value.now.return_value.nanoseconds = 1_000_000_000
        with tempfile.TemporaryDirectory() as output, patch.object(ev, 'check_workspace'), \
                patch.object(ev, 'require_open'), patch.object(ev, 'reset', return_value=None) as reset, \
                patch.object(ev, 'random_start'), patch.object(ev, 'sys'), patch.object(ev.termios, 'tcflush'), \
                patch('builtins.input', side_effect=['start 2', 'q']), patch.object(ev, 'rollout') as policy:
            ev.run_trials(self.motion, None, self.args, Path(output))
            reset.assert_called_once()
            policy.assert_not_called()
            summary = json.loads((Path(output)/'summary.json').read_text())
            self.assertEqual(summary['started'], 0)
            self.assertEqual(summary['outcomes']['cancelled'], 1)

    def test_low_transfer_between_distant_objects_requires_fresh_feedback(self):
        provider = ev.TrialProvider.__new__(ev.TrialProvider)
        provider.report = dict(local_only=True, start_cube=[-.2, 0., .02],
                               target=[.2, 0., 0.], predictions=[], jaw_commands=[])
        provider.motion = self.motion
        provider.future = Mock()
        provider.last_motion_stamp = 0
        provider.get_clock = Mock()
        provider.decision = Mock()
        provider.future.result.return_value = [.01, 0., 0., 0., 0., 0., 0.]
        provider.get_clock().now().nanoseconds = 123
        provider.decision.nanoseconds = provider.last_used = 100
        self.motion.feedback.return_value = self.low
        with patch.object(ev.Provider, 'collect') as dispatch:
            ev.TrialProvider.collect(provider)
            dispatch.assert_called_once()
            self.motion.feedback.side_effect = RuntimeError('Missing fresh measured ServoL TCP')
            with self.assertRaisesRegex(RuntimeError, 'Missing fresh'):
                ev.TrialProvider.collect(provider)
            dispatch.assert_called_once()

    def test_local_probe_still_limits_translation_and_rotation(self):
        provider = Mock()
        provider.report = dict(local_only=True)
        provider.closing_jaws.return_value = False
        for dx, angle in [(.021, 0.), (0., .101)]:
            provider.future.result.return_value = [dx, 0., 0., angle, 0., 0., 0.]
            with patch.object(ev.Provider, 'collect') as publish, self.assertRaisesRegex(
                    RuntimeError, 'Policy step exceeds'):
                ev.TrialProvider.collect(provider)
            publish.assert_not_called()

    def test_pending_closure_and_confirmed_grasp(self):
        provider = Mock()
        provider.report = dict(local_only=False, jaw_commands=[dict(target=5900)])
        self.assertFalse(ev.TrialProvider.closing_jaws(provider))
        provider.report['local_only'] = True
        self.assertTrue(ev.TrialProvider.closing_jaws(provider))
        provider.report['grasp_confirmed'] = True
        self.assertFalse(ev.TrialProvider.closing_jaws(provider))

    def test_local_trial_logs_only_dispatched_jaw_changes(self):
        provider = ev.TrialProvider.__new__(ev.TrialProvider)
        provider.motion = self.motion
        provider.report = dict(local_only=True, jaw_commands=[])
        provider.grip = Mock()
        provider.grip_status = Mock()
        provider.status = Mock(return_value=(dict(position='8', torque_reached='0'), 'idle'))
        provider.terminal = None
        self.assertFalse(provider.command_jaws(0, 10))
        self.assertIsNone(provider.terminal)
        self.assertTrue(provider.command_jaws(5900, 20))
        self.assertTrue(provider.closing_jaws())
        provider.report['grasp_confirmed'] = True
        provider.status.return_value = dict(position='5700', torque_reached='1'), 'torque_contact'
        self.motion.feedback.return_value = self.high
        with self.assertRaisesRegex(RuntimeError, 'Release requested above'):
            provider.command_jaws(0, 30)
        self.motion.feedback.return_value = self.low
        self.assertTrue(provider.command_jaws(0, 40))
        self.assertEqual(provider.terminal, 'release_requested')
        self.assertEqual(provider.report['jaw_commands'],
                         [dict(time_ns=20, target=5900), dict(time_ns=40, target=0)])
        self.assertEqual(provider.grip.publish.call_count, 2)

    def test_local_closure_pauses_ack_timer_until_first_settled_contact(self):
        provider = ev.TrialProvider.__new__(ev.TrialProvider)
        provider.get_clock = Mock()
        provider.status = Mock()
        provider.motion = self.motion
        self.motion.feedback.return_value = self.low
        provider.contact_z = None
        provider.last_accepted_stamp = 1_000_000_000
        provider.resumed_ns = 0
        provider.report = dict(local_only=True, acks=1, jaw_commands=[dict(target=5900, time_ns=1_001_000_000)])
        check = provider.check_acknowledgments
        check(3_034_000_000)
        with self.assertRaisesRegex(RuntimeError, 'Gripper did not settle'):
            check(6_002_000_000)
        msg = SimpleNamespace(status=[SimpleNamespace(message='torque_contact')])
        provider.status.return_value = (dict(torque_reached='1', position='5686'), 'torque_contact')
        for now in (3_050_000_000, 4_050_000_000):
            provider.get_clock().now().nanoseconds = now
            provider.grip_diagnostics(msg)
            check(now)
        self.assertEqual(provider.resumed_ns, 3_050_000_000)
        self.assertEqual(provider.last_accepted_stamp, 1_000_000_000)
        with self.assertRaisesRegex(RuntimeError, 'Lost ServoL'):
            check(5_051_000_000)
        provider.last_accepted_stamp = 4_900_000_000
        check(5_051_000_000)

    def test_timeout_lowers_before_opening_then_lifts(self):
        self.motion.feedback.side_effect = [self.high, self.low, self.low]
        report = dict(reason='timeout', local_only=True, start_cube=[-.2, 0., .02], target=[.2, 0., 0.])
        events = []
        self.node.grip.side_effect = lambda *a: events.append('release')
        with patch.object(ev, 'settled', side_effect=['holding', 'holding', 'open']), \
             patch.object(ev, 'vertical', side_effect=lambda m, h, holding=False: events.append((h, holding))):
            ev.recover(self.motion, 'holding', report)
        self.assertEqual(report['recovery'], 'lowered_and_opened')
        self.assertEqual(events[1:], ['release', (.15, False)])
        self.assertAlmostEqual(events[0][0], .045)
        self.assertTrue(events[0][1])

    def test_no_open_if_high_or_contact_lost(self):
        for feedback, jaws in [(self.high, 'holding'), (self.low, 'empty')]:
            self.motion.feedback.side_effect = [self.high, feedback]
            with patch.object(ev, 'settled', side_effect=['holding', jaws]), \
                 patch.object(ev, 'vertical'), self.assertRaises(RuntimeError):
                ev.recover(self.motion, 'holding', dict(reason='timeout'))
            self.node.grip.assert_not_called()

    def test_no_motion_if_over_edge_or_tilted(self):
        for feedback in [(np.array([.60, 0., .2]), self.down), (self.high[0], Rotation.identity())]:
            self.motion.feedback.return_value = feedback
            with patch.object(ev, 'settled', return_value='holding'), \
                 patch.object(ev, 'vertical') as move, self.assertRaises(RuntimeError):
                ev.recover(self.motion, 'holding', dict(reason='timeout'))
            move.assert_not_called()
            self.node.grip.assert_not_called()

    def test_close_reset_requires_complete_inspection_and_visible_cube(self):
        report = dict(trial=1, final_cube=[0., 0., .02], final_target=[0., 0., 0.])
        self.motion.feedback.return_value = self.high
        self.assertFalse(ev.can_reset_from_inspection(self.motion, self.args, report))
        self.args.fast_reset = True
        self.assertTrue(ev.can_reset_from_inspection(self.motion, self.args, report))
        self.motion.feedback.return_value = self.low
        self.assertFalse(ev.can_reset_from_inspection(self.motion, self.args, report))
        self.motion.feedback.return_value = self.high
        self.node.fresh.return_value = None
        self.assertFalse(ev.can_reset_from_inspection(self.motion, self.args, report))
        self.node.fresh.return_value = Mock()
        del report['final_target']
        self.assertFalse(ev.can_reset_from_inspection(self.motion, self.args, report))
        self.assertFalse(ev.can_reset_from_inspection(self.motion, self.args, dict(trial=1, reason='timeout')))

    def test_fast_series_returns_only_after_last_verified_trial(self):
        self.args.fast_reset = True
        self.motion.feedback.return_value = self.high
        self.node.get_clock.return_value.now.return_value.nanoseconds = 123456789
        start = np.zeros(6)
        self.node.joints.side_effect = [np.ones(6), start]

        def release(motion, predictor, timeout, report):
            report.update(policy_start_ns=1, reason='release_requested')
            return 'open'

        def inspect(motion, report):
            report.update(final_cube=[0., 0., .02], final_target=[0., 0., 0.])
            return 'success'

        with tempfile.TemporaryDirectory() as output, \
             patch.object(ev, 'check_workspace'), patch.object(ev, 'require_open'), \
             patch.object(ev, 'prepare', return_value=(start, np.zeros(3), None, np.ones(3))) as prepare, \
             patch.object(ev, 'snapshot'), patch.object(ev, 'rollout', side_effect=release), \
             patch.object(ev, 'set_depth'), patch.object(ev, 'recover'), \
             patch.object(ev, 'inspect', side_effect=inspect), patch.object(ev, 'random_start') as home:
            ev.run_trials(self.motion, None, self.args, Path(output))
            self.assertEqual([c.args[1]['skip_reset'] for c in prepare.call_args_list], [False, False])
            home.assert_called_once_with(self.node, return_joints=start, optional_target=False)
            with (Path(output) / 'summary.csv').open() as stream:
                first, last = csv.DictReader(stream)
            self.assertEqual(first['phase'], 'complete')
            self.assertEqual(first['return_skipped'], 'next_reset_from_inspection')
            self.assertEqual(first['returned'], 'False')
            self.assertEqual(last['returned'], 'True')
            self.assertGreaterEqual(float(last['total_s']), float(last['setup_s']))

    def test_recover_or_abort_and_preserve_record(self):
        start = np.zeros(6)
        self.node.get_clock.return_value.now.return_value.nanoseconds = 123456789
        for expected in ('aborted', 'failure'):
            interrupted = expected == 'aborted'
            def run(motion, predictor, timeout, report):
                report.update(policy_start_ns=1, reason='interrupted' if interrupted else 'timeout')
                if interrupted:
                    raise KeyboardInterrupt
                return 'open'
            self.node.joints.side_effect = [np.ones(6), start]
            self.args.trials = 1
            with tempfile.TemporaryDirectory() as output, \
                 patch.object(ev, 'check_workspace'), patch.object(ev, 'require_open'), \
                 patch.object(ev, 'prepare', return_value=(start, np.zeros(3), None, np.ones(3))), \
                 patch.object(ev, 'snapshot'), patch.object(ev, 'rollout', side_effect=run), \
                 patch.object(ev, 'set_depth') as depth, patch.object(ev, 'recover') as recover, \
                 patch.object(ev, 'random_start', return_value=2.) as home:
                folder = Path(output)
                if interrupted:
                    with self.assertRaises(KeyboardInterrupt):
                        ev.run_trials(self.motion, None, self.args, folder)
                    recover.assert_not_called()
                    home.assert_not_called()
                else:
                    ev.run_trials(self.motion, None, self.args, folder)
                    recover.assert_called_once()
                    home.assert_called_once_with(self.node, return_joints=start, optional_target=False)
                self.assertEqual(depth.call_args_list, [call(self.node, False), call(self.node, True)])
                data = json.loads((folder/'trial_001/result.json').read_text())
                self.assertEqual(data['returned'], not interrupted)
                with (folder/'summary.csv').open() as stream:
                    self.assertEqual(next(csv.DictReader(stream))['outcome'], expected)
                summary = json.loads((folder/'summary.json').read_text())
                self.assertEqual(summary['outcomes'][expected], 1)
                self.assertEqual(summary['started'], 1)

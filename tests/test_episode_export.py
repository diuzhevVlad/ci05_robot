from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.serialization import serialize_message
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String, UInt16
import yaml
from scipy.spatial.transform import Rotation

from ci05_manipulator.model import assemble
from ci05_pick_place.export import RGB, correction_windows, export, servo_poses
from ci05_pick_place.node import joint_trajectory
from ci05_pick_place.planning import Planner
from ci05_pick_place.recording import EpisodeBag


class ExportTest(unittest.TestCase):
    def test_servo_reference_uses_last_dispatched_target_and_marks_command_gaps(self):
        planner = Mock()
        planner.frames.side_effect = lambda q: ({'gripper_tcp': q},)
        grid = np.arange(6, dtype=np.int64) * 100_000_000
        joints = [(0, 0, [.1]*6)]
        samples = [(50_000_000, [.2]*6), (110_000_000, [.3]*6), (350_000_000, [.4]*6),
                   (450_000_000, [.5]*6)]
        poses, usable = servo_poses(planner, samples, joints, grid, 150)
        np.testing.assert_allclose(np.asarray(poses)[:, 0], [.1, .2, .3, .3, .4, .5])
        np.testing.assert_array_equal(usable, [True, False, False, False, True])

    def test_grasp_correction_survives_an_incomplete_placement(self):
        events = dict(dagger_policy_end=10, dagger_grasp_start=20, grasp=30, carry_start=31,
                      dagger_grasp_end=40, dagger_policy_resume_start=50, dagger_policy_resume_end=60,
                      dagger_place_start=70, target_visible=80)
        grasp = ('grasp', 20, 40, False, [1])
        self.assertEqual(correction_windows(events), [grasp])
        events.update(release=90, task_end=91, dagger_place_end=100)
        self.assertEqual(correction_windows(events), [grasp, ('place', 70, 100, True, [0])])

    def test_driver_clock_causal_images_and_local_action_roundtrip(self):
        for continuous in (False, True):
            with self.subTest(continuous=continuous):
                self.export_roundtrip(continuous)

    def export_roundtrip(self, continuous):
        src = Path(__file__).resolve().parents[1] / 'src'
        mount = yaml.safe_load((src / 'ci05_manipulator/config/mount.yaml').read_text())
        description = ET.tostring(assemble(src / 'ci05_description', src / 'ctag2f90_description', mount),
                                  encoding='unicode')
        planner = Planner(description)
        with TemporaryDirectory() as tmp:
            path, dest = Path(tmp) / 'bag', Path(tmp) / 'out'
            writer = EpisodeBag(Mock(), path)
            writer.active = True

            def write(topic, msg, ms):
                writer.receive(topic, serialize_message(msg), 10**9 + ms * 10**6)

            def event(name, ms):
                write('/pick_place/event', String(data=name), ms)

            write('/robot_description', String(data=description), 0)
            image = Image(width=2, height=1, encoding='rgb8', step=6, data=[255, 0, 0] * 2)
            image.header.stamp.sec = 1
            write(RGB, image, 10)
            arm = JointState(name=[f'joint{i}' for i in range(6, 0, -1)],
                             position=[.6, .5, .4, .3, .2, .1])
            arm.header.stamp.sec = 1
            write('/arm/joint_states', arm, 5)
            arm.header.stamp.nanosec = 115_000_000
            arm.position = [.7, .6, .5, .4, .3, .2]
            write('/arm/joint_states', arm, 121)
            jaw = JointState(name=['gripper_joint'], position=[1.])
            jaw.header.stamp.sec = 1
            write('/gripper/joint_states', jaw, 10)
            jaw.header.stamp.nanosec = 210_000_000
            jaw.position = [.41]
            write('/gripper/joint_states', jaw, 220)
            event('start', 20)
            q = np.array([2.47, -1.34, 1.61, -1.84, -1.57, .12])
            first = planner.frames(q)[0]['gripper_tcp']
            zeros = np.zeros((2, 6))
            for i, start in enumerate((200, 700) if continuous else (200, 700, 1200)):
                uid = str(i)
                event('goal ' + uid, start - 50)
                nxt = q + [.02, 0, 0, 0, .03, 0]
                write('/pick_place/trajectory', joint_trajectory(np.stack((q, nxt)), [0, .2], zeros, zeros),
                      start - 49)
                fields = dict(goal_uuid=uid, nominal_start_final='true', first_command_stamp_ns='1',
                              nominal_start_stamp_ns=str(10**9 + start * 10**6))
                timing = DiagnosticStatus(values=[KeyValue(key=k, value=v) for k, v in fields.items()])
                write('/iimt_ros2_driver/trajectory_timing', DiagnosticArray(status=[timing]), start)
                q = nxt
            write('/ctag2f90_driver/command', UInt16(data=5900), 550)
            event('grasp', 600)
            if continuous:
                event('carry_start', 650)
                event('planned_turn_offset_ns 50000000', 640)
            else:
                event('target_visible', 1000)
            write('/ctag2f90_driver/command', UInt16(data=0), 1450)
            event('release', 1510)
            event('task_end', 1520)
            event('inspection', 1580)
            event('result success', 1600)
            image.header.stamp.nanosec = 110_000_000
            write(RGB, image, 130)
            writer.writer.close()
            metadata = export(path, dest)
            self.assertEqual(metadata['result'], 'success')
            if continuous:
                self.assertEqual(metadata['turn_observation'], dict(row=7, image='1130000000.png', valid=False))
            else:
                self.assertNotIn('turn_observation', metadata)
            data = np.load(dest / 'steps.npz')
            np.testing.assert_array_equal(data['receipt_ns'][:3], [1010000000, 1010000000, 1130000000])
            np.testing.assert_allclose(data['joint_position'][:3, 0], [.1, .1, .2])
            np.testing.assert_allclose(data['joint_position'][0], [.1, .2, .3, .4, .5, .6])
            np.testing.assert_array_equal(data['joint_receipt_ns'][:3], [1005000000, 1005000000, 1121000000])
            np.testing.assert_array_equal(data['joint_stamp_ns'][:3], [1000000000, 1000000000, 1115000000])
            np.testing.assert_allclose(data['gripper_position'][:3, 0], [1., 1., .41])
            self.assertFalse(data['joint_valid'][3])
            self.assertTrue(data['gripper_valid'][3])
            self.assertFalse(data['valid'][-1])
            self.assertEqual(data['action'][5, 6], 1.)
            self.assertEqual(data['action'][-1, 6], 0.)
            pose = first.copy()
            for action in data['action']:
                step = np.eye(4)
                step[:3, 3] = action[:3]
                step[:3, :3] = Rotation.from_rotvec(action[3:6]).as_matrix()
                pose = pose @ step
            np.testing.assert_allclose(pose, planner.frames(q)[0]['gripper_tcp'], atol=1e-7)
            self.assertEqual({p.name for p in dest.glob('*.png')}, {f'{r}.png' for r in data['receipt_ns']})
            np.testing.assert_array_equal(cv2.imread(str(dest / '1010000000.png'))[0, 0], [0, 0, 255])

    def test_dagger_export_uses_only_expert_corrections(self):
        src = Path(__file__).resolve().parents[1] / 'src'
        mount = yaml.safe_load((src / 'ci05_manipulator/config/mount.yaml').read_text())
        model = ET.tostring(assemble(src / 'ci05_description', src / 'ctag2f90_description', mount),
                            encoding='unicode')
        for retreat in (False, True):
            with self.subTest(retreat=retreat), TemporaryDirectory() as tmp:
                path, dest = Path(tmp) / 'episode_001', Path(tmp) / 'out'
                writer = EpisodeBag(Mock(), path, servol=True, dagger=True)
                writer.active = True

                def write(topic, msg, ms):
                    if hasattr(msg, 'header'):
                        msg.header.stamp.sec = 1
                        msg.header.stamp.nanosec = ms * 1_000_000
                    writer.receive(topic, serialize_message(msg), 10**9 + ms * 10**6)

                def event(text, ms):
                    write('/pick_place/event', String(data=text), ms)

                write('/robot_description', String(data=model), 0)
                event('dagger', 1)
                event('dagger_policy_start', 2)
                arm = JointState(name=[f'joint{i}' for i in range(1, 7)], position=[0.] * 6)
                write('/iimt_ros2_driver/setpoint', arm, 100)
                write('/ctag2f90_driver/command', UInt16(data=5900 if retreat else 0), 110)
                event('dagger_policy_end', 150)
                event('dagger_retreat' if retreat else 'dagger_pickup', 398)
                event('dagger_expert_start', 400)
                image = Image(width=2, height=1, encoding='rgb8', step=6, data=[255, 0, 0] * 2)
                jaw = JointState(name=['gripper_joint'], position=[.5 if retreat else 1.])
                for ms in range(390, 801, 10):
                    arm.position = [1. + (ms - 390) / 1000] + [0.] * 5
                    write(RGB, image, ms)
                    write('/arm/joint_states', arm, ms)
                    write('/gripper/joint_states', jaw, ms)
                    if ms > 400:
                        write('/iimt_ros2_driver/setpoint', arm, ms)
                    if not retreat and ms == 500:
                        write('/ctag2f90_driver/command', UInt16(data=5900), ms)
                        event('grasp', ms)
                        event('carry_start', ms)
                    if ms == 600:
                        event('target_visible', ms)
                    if not retreat and ms == 700:
                        write('/ctag2f90_driver/command', UInt16(data=0), ms)
                        event('release', ms)
                        event('task_end', ms)
                event('dagger_expert_end', 801)
                writer.writer.close()
                meta = export(path, dest)
                self.assertEqual(meta['intervention'], 'retreat' if retreat else 'pickup')
                with np.load(dest / 'steps.npz') as data:
                    np.testing.assert_array_equal(data['time_ns'], [1400000000, 1500000000, 1600000000, 1700000000])
                    np.testing.assert_array_equal(data['action_valid'], [True] * 4)
                    np.testing.assert_array_equal(data['action'][:, 6], [1] * 4 if retreat else [1, 1, 0, 0])
                    self.assertLess(np.linalg.norm(data['action'][0, 3:6]), .15)

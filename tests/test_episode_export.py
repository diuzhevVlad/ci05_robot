from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.serialization import serialize_message
from sensor_msgs.msg import Image
from std_msgs.msg import String, UInt16
import yaml
from scipy.spatial.transform import Rotation

from ci05_manipulator.model import assemble
from ci05_pick_place.export import RGB, export
from ci05_pick_place.node import joint_trajectory
from ci05_pick_place.planning import Planner
from ci05_pick_place.recording import EpisodeBag


class ExportTest(unittest.TestCase):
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
            else:
                event('target_visible', 1000)
            write('/ctag2f90_driver/command', UInt16(data=0), 1450)
            event('release', 1510)
            event('task_end', 1520)
            event('inspection', 1580)
            event('result success', 1600)
            image.header.stamp.nanosec = 110_000_000
            write(RGB, image, 130)
            image.header.stamp.sec = 3
            write(RGB, image, 2010)
            writer.writer.close()
            metadata = export(path, dest)
            self.assertEqual(metadata['result'], 'success')
            data = np.load(dest / 'steps.npz')
            np.testing.assert_array_equal(data['receipt_ns'][:3], [1010000000, 1010000000, 1130000000])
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
            np.testing.assert_array_equal(cv2.imread(str(dest / 'inspection.png'))[0, 0], [0, 0, 255])

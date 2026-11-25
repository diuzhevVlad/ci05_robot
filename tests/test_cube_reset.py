import math
from pathlib import Path
import unittest
from unittest.mock import Mock
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from ci05_manipulator.model import assemble
from ci05_pick_place.planning import Planner, rotation
from ci05_pick_place.node import PickPlace
from ci05_pick_place.detection import POSE_WINDOW
from geometry_msgs.msg import PoseStamped
from ci05_pick_place.table_camera import table_workspace
from ci05_pick_place.reset import release_pose, sample_reset_pose


class CubeResetTest(unittest.TestCase):
    def test_samples_stay_in_the_taught_area(self):
        rng = np.random.default_rng(4)
        cube = np.array([.40, -.10, .025])
        low, high = [.2, -.35], [.65, .25]
        for _ in range(300):
            xy, yaw = sample_reset_pose(rng, cube, dict(low=low, high=high))
            self.assertTrue(np.all(low <= xy) and np.all(xy <= high))
            self.assertTrue(.15 <= np.linalg.norm(xy - cube[:2]) <= .45)
            self.assertLessEqual(abs(yaw), math.pi / 4)
        with self.assertRaises(ValueError):
            sample_reset_pose(rng, cube, dict(low=cube[:2] - .02, high=cube[:2] + .02))

    def test_descent_uses_refined_pose_after_approach(self):
        node = Mock()
        coarse = np.array([.4, -.1, .04])
        refined = np.array([.39, -.11, .025])
        node.approach_center.return_value = coarse
        node.move.return_value = 123.4
        node.observation.return_value = refined, .3
        node.joints.return_value = np.zeros(6)
        node.planner.descend.return_value = np.zeros((2, 6)), np.array([0., 1.])
        node.pose.return_value = refined, -.4
        for floor in [-math.inf, .012]:
            with self.subTest(floor=floor):
                node.fresh.return_value = None if floor < 0 else Mock()
                if node.fresh.return_value is not None:
                    node.fresh.return_value.header.frame_id = 'base_link'
                cube, _, _ = PickPlace.descend_to_cube(node, floor)
                self.assertEqual(node.planner.approach.call_args.args[-1], None if floor < 0 else -.4)
                node.observation.assert_called_with('cube', 123.4)
                _, planned, yaw, table = node.planner.descend.call_args.args
                np.testing.assert_allclose(planned, refined)
                np.testing.assert_equal(cube, planned)
                self.assertAlmostEqual(table, refined[2] - .02)
                self.assertEqual(yaw, .3)

    def test_survey_reads_only_post_arrival_frames(self):
        node = Mock()
        node.pose = PickPlace.pose
        frames = []
        for i in range(1, POSE_WINDOW + 1):
            msg = PoseStamped()
            msg.header.frame_id = 'base_link'
            msg.header.stamp.sec = 2
            msg.header.stamp.nanosec = i * 40_000_000
            msg.pose.position.x = .50 if i < POSE_WINDOW else .52
            frames.append(msg)
        node.sample.side_effect = frames
        target, _ = PickPlace.settled_pose(node, 'target', 2.)
        np.testing.assert_allclose(target, [.52, 0., 0.])
        for i, call in enumerate(node.sample.call_args_list):
            topic, after, timeout = call.args
            self.assertEqual(topic, '/ci05_vision/target')
            self.assertAlmostEqual(after, 2. + i * .04)
            self.assertLessEqual(timeout, 4.)

    def test_corner_calibration(self):
        k = np.array([[530., 0, 320], [0, 530., 240], [0, 0, 1.]])
        target = np.array([.43, -.18, .015])
        r = rotation([0., 0., 1.1]) @ rotation([math.radians(12), 0., 0.]) @ np.diag([1., -1., -1.])
        origin = target - .45 * r[:, 2]
        v, u = np.indices((480, 640))
        rays = np.stack(((u-320)/530, (v-240)/530, np.ones_like(u)), axis=-1) @ r.T
        z = (target[2]-origin[2]) / rays[:, :, 2]
        xy = (origin + rays * z[:, :, None])[:, :, :2]
        for yaw in (-2.4, -.5, 1.1, 2.9):
            long = np.array([math.cos(yaw), math.sin(yaw)])
            short = np.array([long[1], -long[0]])
            on_table = ((xy-target[:2]) @ long >= -.053) & ((xy-target[:2]) @ short >= -.053)
            depth = np.where(on_table, np.rint(z*1000), 950).astype(np.uint16)
            cfg = table_workspace(depth, k, np.zeros(5), r, origin, target,
                                  yaw % (math.pi/2), [1.22, .62])
            np.testing.assert_allclose(cfg['center'], target[:2]+.557*long+.257*short, atol=1e-8)
            self.assertAlmostEqual(math.cos(cfg['yaw']-yaw), 1.)
        with self.assertRaises(ValueError):
            table_workspace(np.rint(z*1000), k, np.zeros(5), r, origin, target, 0., [1.22,.62])

    def test_rotated_physical_table(self):
        rng = np.random.default_rng(42)
        center = np.array([.4, -.2])
        yaw = .7
        axes = rotation([0., 0., yaw])[:2, :2]
        cube = np.r_[center + axes @ [.1, .13], .02]
        workspace = dict(center=center, yaw=yaw)
        farthest = 0.
        for _ in range(500):
            xy, _ = sample_reset_pose(rng, cube, workspace)
            self.assertTrue(np.all(abs(axes.T @ (xy - center)) <= [.56, .26]))
            distance = np.linalg.norm(xy - cube[:2])
            self.assertTrue(.15 <= distance <= .45)
            farthest = max(farthest, distance)
        self.assertGreater(farthest, .44)

    def test_transfer_rotates_an_off_center_grasp(self):
        src = Path(__file__).resolve().parents[1] / 'src'
        mount = yaml.safe_load((src / 'ci05_manipulator/config/mount.yaml').read_text())
        model = assemble(src / 'ci05_description', src / 'ctag2f90_description', mount)
        planner = Planner(ET.tostring(model))
        q = np.array([2.47, -1.34, 1.61, -1.84, -1.57, .12])
        grasp = planner.frames(q)[0]['gripper_tcp']
        offset = np.array([.005, -.003, -.007])
        cube = grasp[:3, 3] + offset
        xy = cube[:2] + [-.12, .12]
        angle = math.radians(30)
        release, orientation = release_pose(grasp, cube, xy, angle)
        turn = rotation([0, 0, angle])
        np.testing.assert_allclose(orientation, turn @ grasp[:3, :3], atol=.0003)
        np.testing.assert_allclose(release + turn @ offset,
                                   np.r_[xy, cube[2] + .015], atol=.0003)

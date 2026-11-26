import unittest

import cv2
import numpy as np

from ci05_pick_place.detection import approach_center, find_cube, find_target, stable_pose


class TabletopTest(unittest.TestCase):
    def test_cube_and_printed_target(self):
        # Downward camera at 0.5 m; one millimetre per pixel on the table.
        k = np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1.]])
        image = np.full((480, 640, 3), (65, 150, 30), np.uint8)
        depth = np.full((480, 640), 500, np.uint16)
        cv2.rectangle(image, (370, 192), (466, 288), (0, 0, 0), -1)
        cv2.rectangle(image, (373, 195), (463, 285), (255, 255, 255), -1)
        cv2.rectangle(image, (198, 218), (242, 262), (0, 0, 180), -1)
        depth[218:263, 198:243] = 460
        args = image, depth, k, np.zeros(5), np.diag([1., -1., -1.]), np.array([0., 0., .5])
        center, _ = find_cube(*args)
        np.testing.assert_allclose(center, [-.092, 0., .020], atol=.002)
        center, _ = find_target(*args)
        np.testing.assert_allclose(center, [.098, 0., 0.], atol=.002)
        # A coherent depth bias on featureless surfaces must not shift the
        # recovered poses while the surrounding textured table remains visible.
        depth[195:286, 373:464] += 18
        depth[218:263, 198:243] += 12
        np.testing.assert_allclose(find_target(*args)[0], [.098, 0., 0.], atol=.002)
        np.testing.assert_allclose(find_cube(*args)[0], [-.092, 0., .020], atol=.002)
        depth[218:263, 198:243] = 400
        self.assertIsNone(find_cube(*args))
        depth[:] = 0
        self.assertIsNone(find_cube(*args))
        self.assertIsNone(find_target(*args))

    def test_warm_cube_face_in_close_d405_view(self):
        hsv = np.full((120, 160, 3), [79, 170, 150], np.uint8)
        hsv[40:85, 60:105] = [21, 117, 252]
        depth = np.full(hsv.shape[:2], 500, np.uint16)
        depth[40:85, 60:105] = 460
        k = np.array([[500., 0., 82.], [0., 500., 62.], [0., 0., 1.]])
        args = (cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), depth, k, np.zeros(5),
                np.diag([1., -1., -1.]), np.array([0., 0., .5]))
        np.testing.assert_allclose(approach_center(*args), [0., 0., .02], atol=.001)
        np.testing.assert_allclose(find_cube(*args)[0], [0., 0., .02], atol=.001)

    def test_cube_with_red_reflection_joined_to_face(self):
        hsv = np.zeros((120, 160, 3), np.uint8)
        hsv[:, :, 2] = 200
        hsv[40:85, 60:105] = [177, 220, 125]
        hsv[45:59, 38:60] = [177, 75, 125]
        depth = np.full(hsv.shape[:2], 500, np.uint16)
        depth[40:85, 60:105] = 460
        k = np.array([[500., 0., 82.], [0., 500., 62.], [0., 0., 1.]])
        pose = find_cube(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), depth, k, np.zeros(5),
                         np.diag([1., -1., -1.]), np.array([0., 0., .5]))
        np.testing.assert_allclose(pose[0], [0., 0., .02], atol=.001)

    def test_cube_with_corner_hidden_by_gripper(self):
        image = np.full((100, 100, 3), 170, np.uint8)
        depth = np.full((100, 100), 500, np.uint16)
        face = np.array([[28, 28], [72, 28], [72, 54], [54, 72], [28, 72]])
        cv2.fillPoly(image, [face], (40, 25, 140))
        cv2.fillPoly(depth, [face], 460)
        k = np.array([[500., 0., 50.], [0., 500., 50.], [0., 0., 1.]])
        center, yaw = find_cube(image, depth, k, np.zeros(5), np.diag([1., -1., -1.]),
                                np.array([0., 0., .5]))
        np.testing.assert_allclose(center, [0., 0., .02], atol=.001)
        self.assertAlmostEqual(np.sin(2 * yaw), 0.)

    def test_approach_accepts_partial_face(self):
        image = np.zeros((80, 100, 3), np.uint8)
        cv2.circle(image, (50, 40), 9, (60, 60, 180), -1)
        image[60:, :] = (40, 45, 30)  # Dark gripper housing.
        depth = np.full(image.shape[:2], 600, np.uint16)
        k = np.array([[500., 0., 50.], [0., 500., 40.], [0., 0., 1.]])
        args = image, depth, k, np.zeros(5), np.diag([1., -1., -1.]), np.array([0., 0., .64])
        np.testing.assert_allclose(approach_center(*args), [0., 0., .02], atol=.001)
        self.assertIsNone(find_cube(*args))
        depth[:] = 0
        self.assertIsNone(approach_center(*args))

    def test_large_warm_background_outside_table(self):
        from ci05_pick_place.table_camera import cube_search_region
        region = cube_search_region(dict(low=[-.2, -.2], high=[.2, .2], table_z=0.), .04)
        image = np.zeros((100, 140, 3), np.uint8)
        image[:30, :35] = (35, 75, 180)
        image[40:61, 60:81] = (20, 50, 165)
        depth = np.full(image.shape[:2], 460, np.uint16)
        depth[:30, :35] = 1700
        k = np.array([[300., 0., 70.], [0., 300., 50.], [0., 0., 1.]])
        args = image, depth, k, np.zeros(5), np.diag([1., -1., -1.]), np.array([0., 0., .5])
        np.testing.assert_allclose(approach_center(*args, on_table=region), [0., 0., .02], atol=.001)
        image[40:61, 60:81] = 0
        self.assertIsNone(approach_center(*args, on_table=region))

    def test_approach_with_wrist_camera_color_cast(self):
        hsv = np.zeros((80, 100, 3), np.uint8)
        hsv[:] = [79, 196, 154]
        hsv[25:56, 35:66] = [5, 138, 253]
        hsv[60:, :] = [79, 101, 40]  # Dark gripper also has a green hue.
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        depth = np.full((80, 100), 600, np.uint16)
        k = np.array([[500., 0., 50.], [0., 500., 40.], [0., 0., 1.]])
        center = approach_center(image, depth, k, np.zeros(5),
                                 np.diag([1., -1., -1.]), np.array([0., 0., .64]))
        np.testing.assert_allclose(center, [0., 0., .02], atol=.001)

    def test_square_symmetry_and_unstable_center(self):
        samples = [([0., 0., .02], a) for a in (0., np.pi / 2)] * 5
        self.assertAlmostEqual(stable_pose(samples)[1], 0.)
        samples[-1] = ([.02, 0., .02], 0.)
        self.assertIsNone(stable_pose(samples))

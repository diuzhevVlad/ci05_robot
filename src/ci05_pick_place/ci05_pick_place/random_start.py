"""Move the wrist camera to a random observation pose over the calibrated table."""
import argparse
import json
import sys

import cv2
import numpy as np
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import CameraInfo
from tf2_ros import Buffer, TransformException, TransformListener

from .node import run_node
from .planning import Planner
from .reset import TABLE_SIZE, workspace_file
from .table_camera import INFO, transform_matrix


def table_grid(center, axes, size, height):
    # Equal-area samples in the calibrated rectangle, including its outer strips.
    u, v = np.meshgrid((np.arange(24) + .5) / 24 - .5, (np.arange(12) + .5) / 12 - .5)
    xy = center + (np.c_[u.ravel(), v.ravel()] * size) @ axes.T
    return np.column_stack((xy, np.full(len(xy), height)))


def view_coverage(camera, points, k, distortion, width, height):
    optical = (points - camera[:3, 3]) @ camera[:3, :3]
    front = optical[optical[:, 2] > 0]
    if not len(front):
        return 0.
    pixels, _ = cv2.projectPoints(front, np.zeros(3), np.zeros(3), k, distortion)
    x, y = pixels.reshape(-1, 2).T
    # Reserve a border and the bottom quarter of the wrist image for the jaws.
    return np.count_nonzero((.05 * width < x) & (x < .95 * width) &
                            (.05 * height < y) & (y < .75 * height)) / len(points)


def plan_start(planner, q, opening, tcp_to_camera, intrinsics, workspace, rng):
    z = workspace.get('table_z')
    if z is None:
        raise ValueError('Teach the table first: reset_cube --teach')
    if 'center' in workspace:
        center, size, yaw = np.asarray(workspace['center']), TABLE_SIZE, workspace['yaw']
    else:
        low, high = np.asarray(workspace['low']), np.asarray(workspace['high'])
        center, size, yaw = (low + high) / 2, high - low, 0.
    axes = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    points = table_grid(center, axes, size, z)
    tcp = planner.frames(q)[0]['gripper_tcp']
    current_camera = tcp @ tcp_to_camera
    camera_to_tcp = np.linalg.inv(tcp_to_camera)
    # Leave the pickup area vertically before tilting the wrist.
    up = np.array([q])
    if tcp[2, 3] < z + .13:
        clear = tcp[:3, 3].copy()
        clear[2] = z + .13
        up = planner.line(q, clear, tcp[:3, :3], z, opening)

    for _ in range(64):
        aim_xy = center + axes @ (rng.uniform(-.12, .12, 2) * size)
        aim = np.r_[aim_xy, z]
        camera = np.eye(4)
        camera[:2, 3] = aim_xy * rng.uniform(.5, .9) + rng.uniform(-.09, .09, 2)
        camera[2, 3] = z + rng.uniform(.50, .70)
        forward = aim - camera[:3, 3]
        forward /= np.linalg.norm(forward)
        right = np.r_[axes[:, 0], 0.]
        right -= forward * (right @ forward)
        right /= np.linalg.norm(right)
        if right @ current_camera[:3, 0] < 0:
            right = -right
        camera[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
        if view_coverage(camera, points, *intrinsics) < .50:
            continue
        goal = camera @ camera_to_tcp
        try:
            path = planner.line(up[-1], goal[:3, 3], goal[:3, :3], z, opening)
        except ValueError:
            continue
        endpoint = planner.frames(path[-1])[0]['gripper_tcp'] @ tcp_to_camera
        if view_coverage(endpoint, points, *intrinsics) >= .50:
            return np.vstack((up[:-1], path))
    raise ValueError('No reachable starting pose with sufficient table coverage')


def random_start(node):
    file = workspace_file()
    if not file.is_file():
        raise ValueError('Teach the table first: reset_cube --teach')
    workspace = json.loads(file.read_text())
    node.planner = Planner(node.sample('/robot_description').data)
    tf = Buffer()
    listener = TransformListener(tf, node)
    node.subscribe(CameraInfo, INFO, qos_profile_sensor_data)
    info = node.sample(INFO)
    try:
        transform = tf.lookup_transform('gripper_tcp', info.header.frame_id, Time(),
                                        timeout=Duration(seconds=3)).transform
    except TransformException as error:
        raise ValueError('Missing TCP to D405 transform') from error
    opening = 1 - int(node.grip_state()[1]['position']) / 9000
    intrinsics = np.asarray(info.k).reshape(3, 3), np.asarray(info.d), info.width, info.height
    path = plan_start(node.planner, node.joints(), opening, transform_matrix(transform),
                      intrinsics, workspace, np.random.default_rng())
    node.move('Start', path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-y', action='store_true', help='Move without confirmation')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    run_node(random_start, args.y, 'random_start')

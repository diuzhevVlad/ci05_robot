"""Move the wrist camera to a random observation pose over the calibrated table."""
import argparse
import sys

import numpy as np
from rclpy.utilities import remove_ros_args

from .node import run_node
from .table_camera import TABLE_SIZE
from .views import camera_pose, camera_model, view_coverage


def table_grid(center, axes, size, height):
    # Equal-area samples in the calibrated rectangle, including its outer strips.
    u, v = np.meshgrid((np.arange(24) + .5) / 24 - .5, (np.arange(12) + .5) / 12 - .5)
    xy = center + (np.c_[u.ravel(), v.ravel()] * size) @ axes.T
    return np.column_stack((xy, np.full(len(xy), height)))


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
    # Leave the pickup area vertically before tilting the wrist.
    up = None
    start = q
    if tcp[2, 3] < z + .13:
        clear = tcp[:3, 3].copy()
        clear[2] = z + .13
        up = planner.line(q, clear, tcp[:3, :3], z, opening)
        start = up[0][-1]

    for _ in range(64):
        aim_xy = center + axes @ (rng.uniform(-.12, .12, 2) * size)
        aim = np.r_[aim_xy, z]
        xy = aim_xy * rng.uniform(.5, .9) + rng.uniform(-.09, .09, 2)
        position = np.r_[xy, z + rng.uniform(.50, .70)]
        camera = camera_pose(position, aim, np.r_[axes[:, 0], 0.])
        if camera[:3, 0] @ current_camera[:3, 0] < 0:
            camera[:3, :2] *= -1
        goal = camera @ np.linalg.inv(tcp_to_camera)
        if view_coverage(camera, points, *intrinsics) < .50:
            continue
        try:
            path = planner.ptp(start, goal[:3, 3], goal[:3, :3], z, opening)
        except ValueError:
            continue
        endpoint = planner.frames(path[0][-1])[0]['gripper_tcp'] @ tcp_to_camera
        if view_coverage(endpoint, points, *intrinsics) >= .50:
            return (up, path) if up is not None else (path,)
    raise ValueError('No reachable starting pose with sufficient table coverage')


def random_start(node):
    workspace = node.planner.workspace
    mount, intrinsics = camera_model(node)
    opening = node.opening()
    path = plan_start(node.planner, node.joints(), opening, mount,
                      intrinsics, workspace, np.random.default_rng())
    node.move('Start', *path, table=workspace['table_z'], opening=opening)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-y', action='store_true', help='Move without confirmation')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    run_node(random_start, args.y, 'random_start', planned=True)

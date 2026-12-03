"""Move to a sampled wrist-camera view with one native MoveL."""
import argparse
import sys

import numpy as np
from rclpy.utilities import remove_ros_args

from .detection import CUBE
from .node import run_node
from .surface import Surface
from .table_camera import cube_search_region, table_bounds
from .views import camera_model


def random_start(node):
    planner = node.planner
    workspace = planner.workspace
    table = Surface.from_workspace(workspace)
    q, opening = node.joints(), node.opening()
    tcp = planner.frames(q, opening)[0]['gripper_tcp']
    mount, _ = camera_model(node)
    optical_axis = (tcp @ mount)[:3, 2]
    if optical_axis[2] >= -.1:
        raise ValueError('Random start requires the wrist camera to face the tabletop')

    cube_msg = node.fresh('/ci05_vision/cube')
    hint = node.fresh('/ci05_vision/approach_center') if cube_msg is None else None
    cube = node.pose(cube_msg, 'cube')[0] if cube_msg is not None else None
    if hint is not None:
        coarse = node.approach_center(hint)
        if cube_search_region(workspace, CUBE)(coarse):
            cube = coarse
    if cube is None:
        cube = planner.placed_cube_center()
    target_msg = node.fresh('/ci05_vision/target')
    paper = node.pose(target_msg, 'target')[0] if target_msg is not None else None

    center, half, _, axes = table_bounds(workspace)
    objects = [point[:2] for point in (cube, paper) if point is not None]
    focus = (center + np.mean(objects, axis=0)) / 2 if objects else center
    rng = np.random.default_rng()
    aim_xy = focus + axes.T @ (half * rng.uniform(-.08, .08, 2))
    aim = np.r_[aim_xy, table.height(aim_xy)]
    rise = rng.uniform(.53, .57)
    camera_center = aim - (rise / abs(optical_axis[2])) * optical_axis
    xyz = camera_center - tcp[:3, :3] @ mount[:3, 3]
    motion = planner.line(q, xyz, tcp[:3, :3], table, opening)
    node.move('Start', motion, table=table, opening=opening)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-y', action='store_true', help='Move without confirmation')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    run_node(random_start, args.y, 'random_start', planned=True, native_only=True)

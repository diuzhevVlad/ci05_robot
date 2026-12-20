"""Move to a sampled overview of the calibrated tabletop."""
import argparse
import sys

import numpy as np
from rclpy.utilities import remove_ros_args

from .detection import PAPER_SIDE
from .node import StartPlanRejected, run_node
from .surface import Surface
from .table_camera import table_bounds
from .views import camera_model, camera_pose, square_patch, unoccluded, view_coverage


def overview_pose(workspace, table, mount, rng):
    center, _, _, axes = table_bounds(workspace)
    # Match the high, angled live view, with the TCP shifted inside the motion footprint.
    length = rng.uniform(-.103, -.077)
    width = rng.uniform(-.070, -.050)
    rise = rng.uniform(.80, .82)
    xy = center + axes.T @ [length, width]
    aim = np.r_[xy, table.height(xy)]
    camera_xyz = aim + np.r_[-axes[1] * (rise * np.tan(np.deg2rad(17.))), rise]
    return camera_pose(camera_xyz, aim, np.r_[axes[0], 0.]) @ np.linalg.inv(mount)


def view_issue(frames, mount, intrinsics, geometry, workspace, table, paper):
    center, half, _, axes = table_bounds(workspace)
    ticks = np.linspace(-.95, .95, 20)
    xy = center + (np.array([(x, y) for x in ticks for y in ticks]) * half) @ axes
    points = np.c_[xy, table.height(xy)]
    camera = frames['gripper_tcp'] @ mount
    coverage = view_coverage(camera, points, *intrinsics, bottom=.95)
    if coverage < .70:
        return f'Starting view shows {coverage:.0%} of the table, below the 70% minimum'
    if paper is not None:
        if view_coverage(camera, paper, *intrinsics, bottom=.95) < 1.:
            return 'Starting view clips the known paper target'
        if not unoccluded(camera, paper, frames, geometry, intrinsics):
            return 'Gripper overlaps the known paper target in the starting view'
    return None


def random_start(node, *, return_joints=None, optional_target=False):
    planner = node.planner
    workspace = planner.workspace
    table = Surface.from_workspace(workspace)
    q, opening = node.joints(), node.opening()
    mount, intrinsics = camera_model(node)
    paper = None
    target = None if optional_target else node.fresh('/ci05_vision/target')
    if target is not None:
        xyz, yaw = node.pose(target, 'target')
        paper = xyz + square_patch(np.zeros(3), PAPER_SIDE / 2) @ table.axes(yaw).T

    goal = (overview_pose(workspace, table, mount, np.random.default_rng()) if return_joints is None
            else planner.frames(return_joints, opening)[0]['gripper_tcp'])
    current = planner.frames(q, opening)[0]['gripper_tcp']
    approach = goal[:3, 3].copy()
    # Keep a nearly vertical wrist away from full extension before pitching the camera.
    approach[2] = np.clip(current[2, 3], goal[2, 3] - .07, goal[2, 3])
    if np.linalg.norm(approach - current[:3, 3]) < .01:
        approach = current[:3, 3]
    try:
        # The controller's coupled translation and tilt can leave the checked MoveL path.
        motion = planner.line(q, approach, current[:3, :3], table, opening)
        arrival = motion[0][-1]
        target = (planner.endpoint_ik(arrival, goal[:3, 3], goal[:3, :3], opening)
                  if return_joints is None else return_joints)
        span = np.max(np.abs(target - arrival))
        if span > np.pi / 2:
            raise ValueError('No short joint-space move into the starting view')
        turns = planner.native_joint_line(arrival, target, table, opening) if span >= .001 else ()
    except ValueError as error:
        raise StartPlanRejected(f'Starting view rejected before motion: {error}') from error
    end = turns[-1][0][-1] if turns else arrival
    if abs(end[-1]) > np.deg2rad(12.):
        raise StartPlanRejected(f'Starting view would put joint6 at {np.rad2deg(end[-1]):+.1f}°')
    frames = planner.frames(end, opening)[0]
    issue = view_issue(frames, mount, intrinsics, planner.geometry, workspace, table, paper)
    if issue and return_joints is None:
        raise StartPlanRejected(issue)
    return node.move('Start' if return_joints is None else 'Return to trial start',
                     motion, *turns, table=table, opening=opening)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-y', action='store_true', help='Move without confirmation')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    run_node(random_start, args.y, 'random_start', planned=True, native_only=True)

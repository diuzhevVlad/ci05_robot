"""Move the wrist camera to a random observation pose over the calibrated table."""
import argparse
import sys

import numpy as np
from rclpy.utilities import remove_ros_args

from .node import run_node
from .planning import neutral_wrist_pose
from .table_camera import table_bounds
from .views import camera_pose, camera_model, object_view, unoccluded, view_coverage


def table_grid(center, axes, size, height):
    # Equal-area samples in the calibrated rectangle, including its outer strips.
    u, v = np.meshgrid((np.arange(24) + .5) / 24 - .5, (np.arange(12) + .5) / 12 - .5)
    xy = center + (np.c_[u.ravel(), v.ravel()] * size) @ axes.T
    return np.column_stack((xy, np.full(len(xy), height)))


def base_edge_retreat(xy, center, half_size, axes):
    # The closest face to the base origin, in calibrated table coordinates.
    base = axes @ -center
    axis = np.argmax(np.abs(base) - half_size)
    normal = axes[axis] * (1. if base[axis] >= 0 else -1.)
    clearance = half_size[axis] - normal @ (xy - center)
    return normal, max(0., clearance - .05)


def plan_retreat(planner, q, opening, tcp, z, center, half_size, axes):
    normal, available = base_edge_retreat(tcp[:2, 3], center, half_size, axes)
    last_error = 'No reachable neutral wrist pose'
    for distance in dict.fromkeys(min(d, available) for d in (.08, .14, .04)):
        xyz = np.r_[tcp[:2, 3] + distance * normal, z + .13]

        try:
            pose = neutral_wrist_pose(planner, q, xyz, tcp[:3, 2])
            path = planner.line(q, xyz, pose[:3, :3], z, opening)
            if abs(path[0][-1, -1]) > .003:
                raise ValueError('Retreat endpoint missed joint6 zero')
            return path
        except ValueError as error:
            last_error = str(error)
    raise ValueError(f'No reachable retreat toward the base-side table edge: {last_error}')


def plan_start(planner, q, opening, tcp_to_camera, intrinsics, workspace, rng, *, patches=(), check_survey=None):
    z = workspace.get('table_z')
    if z is None:
        raise ValueError('Teach the table first: reset_cube --teach')
    center, half_size, _, table_axes = table_bounds(workspace)
    size, axes = 2 * half_size, table_axes.T
    points = table_grid(center, axes, size, z)
    tcp = planner.frames(q)[0]['gripper_tcp']
    retreat = None
    start = q
    if tcp[2, 3] < z + .13:
        retreat = plan_retreat(planner, q, opening, tcp, z, center, half_size, table_axes)
        start = retreat[0][-1]
    current_camera = planner.frames(start)[0]['gripper_tcp'] @ tcp_to_camera

    focus = center
    if patches:
        object_center = np.mean([patch[:, :2].mean(axis=0) for patch in patches], axis=0)
        focus = (center + object_center) / 2
    for _ in range(64):
        aim_xy = focus + axes @ (rng.uniform(-.12, .12, 2) * size)
        aim = np.r_[aim_xy, z]
        xy = aim_xy * rng.uniform(.5, .9) + rng.uniform(-.09, .09, 2)
        position = np.r_[xy, z + rng.uniform(.50, .70)]
        camera = camera_pose(position, aim, np.r_[axes[:, 0], 0.])
        if camera[:3, 0] @ current_camera[:3, 0] < 0:
            camera[:3, :2] *= -1
        goal = camera @ np.linalg.inv(tcp_to_camera)
        if (view_coverage(camera, points, *intrinsics) < .50 or
                any(view_coverage(camera, patch, *intrinsics) < 1. for patch in patches)):
            continue
        try:
            path = planner.ptp(start, goal[:3, 3], goal[:3, :3], z, opening)
            frames = planner.frames(path[0][-1], opening)[0]
            endpoint = frames['gripper_tcp'] @ tcp_to_camera
            if view_coverage(endpoint, points, *intrinsics) < .50 or any(
                    view_coverage(endpoint, patch, *intrinsics) < 1. or
                    not unoccluded(endpoint, patch, frames, planner.geometry, intrinsics) for patch in patches):
                continue
            if check_survey is not None:
                check_survey(path[0][-1])
            return (retreat, path) if retreat is not None else (path,)
        except ValueError:
            continue
    raise ValueError('No reachable starting pose with sufficient table coverage')


def observation_start(node, q, opening, cube, paper=None):
    workspace = node.planner.workspace
    mount, intrinsics = camera_model(node)
    patches = []
    for point, radius in ((cube, .03), (paper, np.sqrt(2) * .053)):
        if point is not None:
            patches.append(point + np.array([[x, y, 0.] for x in (-radius, radius) for y in (-radius, radius)]))
    def check_survey(start):
        object_view(node, start, cube, workspace['table_z'], opening)
    return plan_start(node.planner, q, opening, mount, intrinsics, workspace, np.random.default_rng(),
                      patches=patches, check_survey=check_survey if cube is not None else None)


def random_start(node):
    workspace = node.planner.workspace
    opening = node.opening()
    observed = node.fresh('/ci05_vision/cube')
    cube = node.pose(observed, 'cube')[0] if observed else node.planner.placed_cube_center()
    paper = node.fresh('/ci05_vision/target')
    path = observation_start(node, node.joints(), opening, cube, node.pose(paper, 'target')[0] if paper else None)
    node.move('Start', *path, table=workspace['table_z'], opening=opening)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-y', action='store_true', help='Move without confirmation')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    run_node(random_start, args.y, 'random_start', planned=True)

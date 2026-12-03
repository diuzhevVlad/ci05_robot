"""Move the wrist camera to a random observation pose over the calibrated table."""
import argparse
import sys

import numpy as np
from rclpy.utilities import remove_ros_args

from .node import run_node
from .surface import Surface, as_surface
from .table_camera import table_bounds
from .views import (VIEW_BORDER, VIEW_BOTTOM, camera_model, camera_pose, object_view,
                    plan_retreat, square_patch, unoccluded, view_coverage)


def table_grid(center, axes, size, height):
    # Equal-area samples in the calibrated rectangle, including its outer strips.
    u, v = np.meshgrid((np.arange(24) + .5) / 24 - .5, (np.arange(12) + .5) / 12 - .5)
    xy = center + (np.c_[u.ravel(), v.ravel()] * size) @ axes.T
    return np.column_stack((xy, as_surface(height).height(xy)))


def plan_start(planner, q, opening, tcp_to_camera, intrinsics, workspace, rng, *, patches=(), check_survey=None,
               min_coverage=.50):
    z = Surface.from_workspace(workspace)
    center, half_size, _, table_axes = table_bounds(workspace)
    size, axes = 2 * half_size, table_axes.T
    points = table_grid(center, axes, size, z)
    tcp = planner.frames(q)[0]['gripper_tcp']
    retreat = ()
    start = q
    if tcp[2, 3] < z.height(tcp[:2, 3]) + .13:
        retreat = plan_retreat(planner, q, opening, tcp, z, center, half_size, table_axes)
        start = retreat[-1][0][-1]
    current_camera = planner.frames(start)[0]['gripper_tcp'] @ tcp_to_camera
    native = planner.native_only is True
    optical_axis = current_camera[:3, 2]
    if native and optical_axis[2] >= -.1:
        raise ValueError('Random start requires the wrist camera to face the tabletop')

    focus = center
    if patches:
        object_center = np.mean([patch[:, :2].mean(axis=0) for patch in patches], axis=0)
        focus = (center + object_center) / 2
    # For a downward pinhole camera the footprint area scales as height squared.
    # This is a sampling scale. Check candidates with the actual projection.
    k, _, width, height = intrinsics
    usable_area_at_one_m = ((1 - 2*VIEW_BORDER) * width / k[0, 0]
                            * (VIEW_BOTTOM - VIEW_BORDER) * height / k[1, 1])
    half_table_height = np.sqrt(.50 * np.prod(size) / usable_area_at_one_m)
    camera_to_tcp = np.linalg.inv(tcp_to_camera)
    move = planner.line if native else planner.ptp
    best_coverage, plans = 0., 0
    last_error = 'no candidate met the image requirements'

    def covers_objects(camera):
        return all(view_coverage(camera, patch, *intrinsics) == 1. for patch in patches)

    for _ in range(256):
        aim_xy = focus + axes @ (rng.uniform(-.12, .12, 2) * size)
        aim = np.r_[aim_xy, z.height(aim_xy)]
        if native:
            # Place the same optical axis over a sampled table point. A start
            # view only needs coverage and visibility, so no high-reach turn.
            rise = half_table_height * rng.uniform(np.sqrt(min_coverage / .50) * .85, 1.10)
            camera = current_camera.copy()
            camera[:3, 3] = aim + (rise / optical_axis[2]) * optical_axis
        else:
            xy = aim_xy * rng.uniform(.5, .9) + rng.uniform(-.09, .09, 2)
            position = np.r_[xy, z.height(xy) + half_table_height * rng.uniform(.85, 1.10)]
            camera = camera_pose(position, aim, np.r_[axes[:, 0], 0.])
            if camera[:3, 0] @ current_camera[:3, 0] < 0:
                camera[:3, :2] *= -1
        coverage = view_coverage(camera, points, *intrinsics)
        best_coverage = max(best_coverage, coverage)
        if coverage < min_coverage or not covers_objects(camera):
            continue
        if plans >= 64:
            break
        plans += 1
        goal = camera @ camera_to_tcp
        try:
            motion = move(start, goal[:3, 3], goal[:3, :3], z, opening)
            end = motion[0][-1]
            frames = planner.frames(end, opening)[0]
            endpoint = frames['gripper_tcp'] @ tcp_to_camera
            if (view_coverage(endpoint, points, *intrinsics) < min_coverage or not covers_objects(endpoint)
                    or not all(unoccluded(endpoint, patch, frames, planner.geometry, intrinsics) for patch in patches)):
                last_error = 'planned endpoint did not meet visibility requirements'
                continue
            if check_survey is not None:
                check_survey(end)
            return (*retreat, motion)
        except ValueError as error:
            last_error = str(error)
    raise ValueError(f'No reachable starting pose (best table coverage {best_coverage:.0%}, '
                     f'required {min_coverage:.0%}, plans tried {plans}). Last rejection: {last_error}')


def observation_start(node, q, opening, cube, paper=None):
    workspace = node.planner.workspace
    mount, intrinsics = camera_model(node)
    native = node.planner.native_only is True
    objects = ((cube, .03), (paper, np.sqrt(2) * .053))
    patches = [square_patch(point, radius) for point, radius in objects if point is not None]

    def check_survey(start):
        object_view(node, start, cube, Surface.from_workspace(workspace), opening)
    return plan_start(node.planner, q, opening, mount, intrinsics, workspace, np.random.default_rng(),
                      patches=patches, check_survey=check_survey if cube is not None else None,
                      min_coverage=.35 if native and cube is not None and paper is not None else .50)


def random_start(node):
    workspace = node.planner.workspace
    opening = node.opening()
    observed = node.fresh('/ci05_vision/cube')
    cube = node.pose(observed, 'cube')[0] if observed else node.planner.placed_cube_center()
    target = node.fresh('/ci05_vision/target')
    paper = node.pose(target, 'target')[0] if target is not None else None
    path = observation_start(node, node.joints(), opening, cube, paper)
    node.move('Start', *path, table=Surface.from_workspace(workspace), opening=opening)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-y', action='store_true', help='Move without confirmation')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    run_node(random_start, args.y, 'random_start', planned=True, native_only=True)

"""Place the cube at a random reachable pose on the taught tabletop."""
import argparse
import sys

import numpy as np
from rclpy.utilities import remove_ros_args

from .detection import CUBE
from .episode import at, grasp_orientation, release_pose
from .node import CUBE_GRASP_TARGET, JAW_CLEARANCE, MissingSurveyDetection, WaitTimeout, run_node
from .pilz import table_box, update_scene
from .random_start import random_start
from .surface import Surface
from .table_camera import cube_search_region, table_bounds
from .table_plane import teach_footprint, teach_plane
from .views import camera_model


EDGE_MARGIN = .05  # cube center to table edge, including calibration uncertainty
MAX_RESET_DISTANCE = .30  # displacement in the table plane (m)


def sample_reset_pose(rng, cube, workspace):
    center, half, _, axes = table_bounds(workspace)
    if 'center' in workspace:
        half = half - EDGE_MARGIN
    current = axes @ (cube[:2] - center)
    low, high = -half, half
    lo = np.maximum(low, current - MAX_RESET_DISTANCE)
    hi = np.minimum(high, current + MAX_RESET_DISTANCE)
    if np.all(lo < hi):
        for _ in range(512):
            xy = rng.uniform(lo, hi)
            if .15 <= np.linalg.norm(xy - current) <= MAX_RESET_DISTANCE:
                return center + axes.T @ xy
    raise ValueError('No reset pose inside the workspace')


def reset_view(node, tcp, table, workspace):
    mount, _ = camera_model(node)
    camera = tcp @ mount
    if camera[2, 2] >= -.1:
        raise MissingSurveyDetection('Reset requires the wrist camera to face the tabletop')
    xy = tcp[:2, 3]
    hint = node.fresh('/ci05_vision/approach_center')
    if hint is not None:
        coarse = node.approach_center(hint)
        if cube_search_region(workspace, CUBE)(coarse):
            xy = coarse[:2]
    top = np.r_[xy, table.height(xy) + CUBE]
    # Aim above the image center so the cube stays clear of the jaws.
    camera_center = top - .32 * camera[:3, 2] + .026 * camera[:3, 1]
    return camera_center - tcp[:3, :3] @ mount[:3, 3]


def reset(node, next_start=False):
    planner = node.planner
    workspace = planner.workspace
    table = Surface.from_workspace(workspace)
    opening = node.opening()
    if opening < 1 - 100 / 9000:
        raise ValueError('Reset requires open, empty jaws')
    q = node.joints()
    tcp = planner.frames(q, opening)[0]['gripper_tcp']
    after = 0.
    if table.distance(tcp[:3, 3]) < .10 and node.fresh('/ci05_vision/cube') is None:
        view = reset_view(node, tcp, table, workspace)
        motion = planner.line(q, view, tcp[:3, :3], table, opening)
        after = node.move('Lift camera to see cube', motion, table=table, opening=opening)
        node.sample('/joint_states', after)
        q = node.joints()
        tcp = planner.frames(q, opening)[0]['gripper_tcp']
    try:
        cube, yaw = node.observation('cube', after)
    except WaitTimeout as error:
        raise MissingSurveyDetection('Reset needs a visible cube with a full pose') from error
    if not cube_search_region(workspace, CUBE)(cube) or not np.isfinite(yaw):
        raise MissingSurveyDetection('Reset cube pose is invalid or outside the tabletop')

    xyz = np.r_[cube[:2], max(cube[2] + .007, table.height(cube[:2]) + .006)]
    pick = at(xyz, grasp_orientation(tcp, yaw))
    clearance = node.jaw_clearance(q, opening, CUBE_GRASP_TARGET, table, tool_pose=pick)
    pick[2, 3] += max(0., JAW_CLEARANCE + .001 - clearance)
    xy = sample_reset_pose(np.random.default_rng(), cube, workspace)
    target = np.r_[xy, table.height(xy)]

    planner.clear_previous_cube()
    motion = planner.line(q, pick[:3, 3], pick[:3, :3], table, opening)
    arrived = node.move('Approach cube', motion, table=table, opening=opening)
    node.sample('/joint_states', arrived)
    node.grip('Grasp', CUBE_GRASP_TARGET, table)

    opening = node.opening()
    q = node.joints()
    grasp = planner.frames(q, opening)[0]['gripper_tcp']
    lift = grasp[:3, 3] + [0., 0., .080 + max(0., target[2] - table.height(cube[:2]))]
    release = release_pose(grasp, cube, target, 0.)
    planner.attach(grasp, cube, yaw)
    for step, destination in (('Lift cube', lift), ('Move to reset position', release[:3, 3])):
        node.holding()
        motion = planner.line(q, destination, grasp[:3, :3], table, opening)
        planner.check_work_surface(motion, opening, table)
        arrived = node.move(step, motion, table=table, opening=opening, stop_when=node.holding)
        node.sample('/joint_states', arrived)
        q = node.joints()
    node.grip('Release', 0, table, node.holding)
    planner.place(target + [0., 0., CUBE / 2], yaw)
    update_scene(planner.client, table_box(*planner.table_center, table, planner.table_yaw), planner.objects)
    if next_start:
        random_start(node)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--teach', action='store_true', help='Measure the tabletop plane with ChArUco at three corners')
    mode.add_argument('--check-plane', action='store_true', help='Check plane height at the unused fourth corner')
    mode.add_argument('--teach-footprint', action='store_true', help='Teach XY footprint with the printed target')
    mode.add_argument('-y', action='store_true', help='Run all steps without confirmation')
    parser.add_argument('--next-start', action='store_true', help='Run one additional MoveL to a random starting view')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    if args.teach or args.check_plane:
        run_node(lambda node: teach_plane(node, args.check_plane), False, 'reset_cube')
    elif args.teach_footprint:
        run_node(teach_footprint, False, 'reset_cube')
    else:
        run_node(lambda node: reset(node, args.next_start), args.y, 'reset_cube', planned=True, native_only=True)

"""Place the cube at a random reachable pose on the taught tabletop."""
import argparse
import sys

import numpy as np
from rclpy.utilities import remove_ros_args
from scipy.spatial.transform import Rotation

from .detection import CUBE
from .episode import RELEASE_CLEARANCE, at, grasp_orientation
from .node import CUBE_GRASP_TARGET, JAW_CLEARANCE, MissingSurveyDetection, WaitTimeout, run_node, wait
from .pilz import table_box, update_scene
from .random_start import random_start
from .surface import Surface
from .table_camera import base_edge_retreat, cube_search_region, table_bounds
from .table_plane import teach_footprint, teach_plane
from .views import camera_model


EDGE_MARGIN = .10
FAR_EDGE_MARGIN = .05
MAX_RESET_DISTANCE = .30  # displacement in the table plane (m)


class NoResetPose(ValueError):
    """No sample met the reset geometry constraints."""


def reset_bounds(workspace):
    center, half, _, axes = table_bounds(workspace)
    near, _ = base_edge_retreat(center, center, half, axes)
    far = -(axes @ near)
    low = -half + np.where(far < -.5, FAR_EDGE_MARGIN, EDGE_MARGIN)
    high = half - np.where(far > .5, FAR_EDGE_MARGIN, EDGE_MARGIN)
    return center, low, high, axes


def sample_reset_pose(rng, cube, workspace, *, avoid=None, near=None):
    center, low, high, axes = reset_bounds(workspace)
    current = axes @ (cube[:2] - center)
    lo = np.maximum(low, current - MAX_RESET_DISTANCE)
    hi = np.minimum(high, current + MAX_RESET_DISTANCE)
    if near is not None:
        anchor = axes @ (np.asarray(near) - center)
        lo = np.maximum(lo, anchor - .020)
        hi = np.minimum(hi, anchor + .020)
    if np.all(lo < hi):
        for _ in range(512):
            xy = rng.uniform(lo, hi)
            if .15 <= np.linalg.norm(xy - current) <= MAX_RESET_DISTANCE:
                point = center + axes.T @ xy
                if avoid is None or np.linalg.norm(point-avoid) >= .12:
                    return point
    raise NoResetPose('No reset pose inside the workspace')


def choose_reset_pose(rng, cube, workspace, avoid, near, alternatives):
    # Try only the supplied regions, before planning the grasp or moving the cube.
    for anchor in (near, *alternatives):
        try:
            return sample_reset_pose(rng, cube, workspace, avoid=avoid, near=anchor), anchor
        except NoResetPose:
            if anchor is None:
                raise
            distance = np.linalg.norm(cube[:2] - anchor)
            print(f'No valid reset near {anchor} ({distance*1000:.0f} mm from cube)', flush=True)
    raise NoResetPose(f'No supplied reset region fits the cube at {cube[:2].round(3)} '
                      'with 150–300 mm travel, table margins and target clearance')


def reset_view(node, tcp, table, xy):
    mount, _ = camera_model(node)
    camera = tcp @ mount
    if camera[2, 2] >= -.1:
        raise MissingSurveyDetection('Reset requires the wrist camera to face the tabletop')
    top = np.r_[xy, table.height(xy) + CUBE]
    # Aim above the image center so the cube stays clear of the jaws.
    camera_center = top - .32 * camera[:3, 2] + .026 * camera[:3, 1]
    return camera_center - tcp[:3, :3] @ mount[:3, 3]


def reset(node, next_start=False, *, avoid=None, near=None, refine=False, alternatives=()):
    planner = node.planner
    workspace = planner.workspace
    table = Surface.from_workspace(workspace)
    opening = node.opening()
    if opening < 1 - 100 / 9000:
        raise ValueError('Reset requires open, empty jaws')
    q = node.joints()
    tcp = planner.frames(q, opening)[0]['gripper_tcp']
    on_table = cube_search_region(workspace, CUBE)
    nearby = table.distance(tcp[:3, 3]) < .10

    def observe():
        pose = node.fresh('/ci05_vision/cube')
        if pose is not None:
            return pose, None
        hint = node.fresh('/ci05_vision/approach_center')
        if hint is not None:
            coarse = node.approach_center(hint)
            if on_table(coarse):
                return None, coarse[:2]
        if nearby:
            return None, tcp[:2, 3]
        return None

    try:
        pose, xy = wait(observe, 4., 'Waiting for cube pose or coarse center')
    except WaitTimeout as error:
        raise MissingSurveyDetection('Reset could not see a cube pose or coarse center') from error
    if pose is not None and refine and table.distance(tcp[:3, 3]) > .30:
        # A visible top in an overview still benefits from the standard close
        # survey before wrist alignment. Avoid turning at full extension.
        point, _ = node.pose(pose, 'cube')
        if not on_table(point):
            raise MissingSurveyDetection('Overview cube pose is outside the tabletop')
        pose, xy = None, point[:2]
    if pose is not None:
        cube, yaw = node.pose(pose, 'cube')
    else:
        view = reset_view(node, tcp, table, xy)
        motion = planner.line(q, view, tcp[:3, :3], table, opening)
        after = node.move('Get a close view of the cube', motion, table=table, opening=opening)
        try:
            cube, yaw = node.observation('cube', after)
        except WaitTimeout as error:
            raise MissingSurveyDetection('Reset could not get a full cube pose from the close view') from error
        q = node.joints()
        tcp = planner.frames(q, opening)[0]['gripper_tcp']
    if not on_table(cube) or not np.isfinite(yaw):
        raise MissingSurveyDetection('Reset cube pose is invalid or outside the tabletop')

    xyz = np.r_[cube[:2], max(cube[2] + .007, table.height(cube[:2]) + .006)]
    pick = at(xyz, grasp_orientation(tcp, yaw))
    clearance = node.jaw_clearance(q, opening, CUBE_GRASP_TARGET, table, tool_pose=pick)
    pick[2, 3] += max(0., JAW_CLEARANCE + .001 - clearance)
    rng = np.random.default_rng()
    xy, selected = choose_reset_pose(rng, cube, workspace, avoid, near, alternatives)
    if selected is not None:
        print(f'Resetting near {selected} at {xy.round(3)}', flush=True)
    turn = np.deg2rad(rng.uniform(-45., 45.))
    target = np.r_[xy, table.height(xy)]

    def translate(step, q, destination, opening, guard=None):
        if guard:
            guard()
        orientation = planner.frames(q, opening)[0]['gripper_tcp'][:3, :3]
        motion = planner.line(q, destination, orientation, table, opening)
        if guard:
            planner.check_work_surface(motion, opening, table)
        arrived = node.move(step, motion, table=table, opening=opening, stop_when=guard)
        node.sample('/joint_states', arrived)
        return node.joints()

    def execute_turn(step, q, motions, opening, guard=None):
        if not motions:
            return q
        if guard:
            for motion in motions:
                planner.check_work_surface(motion, opening, table)
        arrived = node.move(step, *motions, table=table, opening=opening, stop_when=guard)
        node.sample('/joint_states', arrived)
        return node.joints()

    planner.clear_previous_cube()
    angle = Rotation.from_matrix(tcp[:3, :3].T @ pick[:3, :3]).magnitude()
    if angle > .015 and table.distance(tcp[:3, 3]) < .10:
        xy = tcp[:2, 3]
        q = translate('Lift before aligning jaws', q, np.r_[xy, table.height(xy) + .13], opening)
    turns = planner.native_turn(q, pick[:3, :3], table, opening, max_span=np.pi / 2)
    q = execute_turn('Align jaws with cube', q, turns, opening)
    translate('Approach cube', q, pick[:3, 3], opening)
    node.grip('Grasp', CUBE_GRASP_TARGET, table)

    opening = node.opening()
    q = node.joints()
    frames, jac = planner.frames(q, opening)
    grasp = frames['gripper_tcp']
    offset = grasp[:3, :3].T @ (cube - grasp[:3, 3])
    lift = grasp[:3, 3] + [0., 0., .080 + max(0., target[2] - table.height(cube[:2]))]
    planner.attach(grasp, cube, yaw)
    q = translate('Lift cube', q, lift, opening, node.holding)
    # Joint6 points down at pickup, so its sign is opposite to yaw in base XY.
    roll = np.copysign(1., jac[5, -1]) * turn
    wrist_angle = q[-1] + roll
    # The placement line can change joint6 as the base turns to hold world orientation.
    if not planner.lower[-1] + .20 < wrist_angle < planner.upper[-1] - .20:
        wrist_angle -= np.copysign(np.pi / 2, wrist_angle)  # Equivalent for a square cube.
    node.holding()
    turns = planner.wrist_roll(q, wrist_angle, table, opening)
    q = execute_turn('Rotate cube at clearance', q, turns, opening, node.holding)
    orientation = planner.frames(q, opening)[0]['gripper_tcp'][:3, :3]
    drop = target + [0., 0., CUBE / 2 + RELEASE_CLEARANCE]
    translate('Move to reset position', q, drop - orientation @ offset, opening, node.holding)
    node.grip('Release', 0, table, node.holding)
    planner.place(target + [0., 0., CUBE / 2], yaw + turn)
    update_scene(planner.client, table_box(*planner.table_center, table, planner.table_yaw), planner.objects)
    if next_start:
        random_start(node)
    return selected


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

"""One feedback-controlled cube transfer through the VLA ServoL input."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
import time

import numpy as np
from geometry_msgs.msg import PointStamped
from rclpy.utilities import remove_ros_args
from scipy.spatial.transform import Rotation

from .detection import CUBE, PAPER_SIDE
from .episode import RELEASE_CLEARANCE, at, grasp_orientation, placement_result
from .node import (
    ARM_DIAGNOSTICS, CUBE_GRASP_TARGET, JAW_CLEARANCE, MissingSurveyDetection, ServoApproachInterrupted,
    WaitTimeout, run_node, wait,
)
from .planning import neutral_wrist_pose
from .recording import record_episode
from .servo_motion import ServoMotion, ServoStepTimeout, smoothstep
from .views import camera_model, camera_pose


def check_object(motion, point, height):
    center, half, _, axes = motion.bounds
    if (np.any(np.abs(axes @ (point[:2] - center)) > half - CUBE / 2)
            or abs(motion.table.distance(point) - height) > .06):
        raise ValueError('Object outside the calibrated tabletop')


def starting_poses(motion, *, optional_target=False):
    node = motion.node
    since = node.get_clock().now().nanoseconds * 1e-9
    target_deadline = time.monotonic() + 1.

    def observe():
        cube = node.fresh('/ci05_vision/cube', since)
        hint = node.fresh('/ci05_vision/approach_center', since)
        target = node.fresh('/ci05_vision/target', since)
        if (cube is not None or hint is not None) and (
                target is not None or (optional_target and time.monotonic() >= target_deadline)):
            return cube, hint, target
        return None

    try:
        cube_msg, hint, target_msg = wait(observe, 4., 'Waiting for starting detections')
    except WaitTimeout as error:
        missing = []
        if not optional_target and node.fresh('/ci05_vision/target', since) is None:
            missing.append('target pose')
        if all(node.fresh('/ci05_vision/' + name, since) is None for name in ('cube', 'approach_center')):
            missing.append('cube pose or coarse cube center')
        detail = ' and '.join(missing) or 'cube and target detections at the same time'
        raise MissingSurveyDetection('Starting view: missing fresh ' + detail) from error
    cube, yaw = node.pose(cube_msg, 'cube') if cube_msg is not None else (node.approach_center(hint), None)
    check_object(motion, cube, CUBE / 2)
    target = None
    if target_msg is not None:
        target, _ = node.pose(target_msg, 'target')
        check_object(motion, target, 0.)
    return cube, yaw, target


def cube_view(motion, cube, start):
    mount, _ = camera_model(motion.node)
    top = cube + [0., 0., CUBE / 2]
    right = np.r_[(start @ mount)[:2, 0], 0.]
    if np.linalg.norm(right) < .1:
        right = np.array([1., 0., 0.])
    camera_to_tcp = np.linalg.inv(mount)
    center, half, _, axes = motion.bounds
    for turn in (0., np.pi / 2, -np.pi / 2, np.pi):
        direction = Rotation.from_rotvec([0., 0., turn]).apply(right)
        camera = camera_pose(top + [0., 0., .32], top, direction)
        view = camera @ camera_to_tcp
        if np.all(np.abs(axes @ (view[:2, 3] - center)) <= half + .040):
            return view
    raise MissingSurveyDetection('No cube-centered camera view inside the calibrated TCP footprint')


def point_tool_at(point, object_center, final_orientation, blend):
    """Tilt TCP +Z toward the object while preserving the endpoint orientation nearby."""
    forward = final_orientation[:, 2]
    direction = object_center - point
    axis = np.cross(forward, direction)
    length = np.linalg.norm(axis)
    if length < 1e-9 or blend == 0.:
        return final_orientation
    angle = np.arctan2(length, forward @ direction)
    tilt = min(angle, np.deg2rad(15.)) * blend
    return Rotation.from_rotvec(axis * (tilt / length)).as_matrix() @ final_orientation


def grasp_approach(motion, start, cube, yaw):
    n = motion.node
    hint = cube
    view = cube_view(motion, hint, start) if yaw is None else None
    since = n.get_clock().now().nanoseconds * 1e-9
    view_deadline = None

    def grasp_pose(actual):
        if not np.isfinite(yaw):
            raise ValueError('Invalid cube yaw')
        point, axes = actual
        orient = grasp_orientation(at(point, axes.as_matrix()), yaw)
        pick = at(cube, orient)
        clearance = n.jaw_clearance(n.joints(), n.opening(), CUBE_GRASP_TARGET, motion.table, tool_pose=pick)
        pick[2, 3] += max(0., JAW_CLEARANCE + .001 - clearance)
        guard_floor = motion.table_guard.minimum_tcp_z(cube[:2], Rotation.from_matrix(orient))
        pick[2, 3] = max(pick[2, 3], motion.table.height(cube[:2]) + .006, guard_floor + .001)
        return pick

    pick = grasp_pose(motion.feedback()) if yaw is not None else None

    def approach(actual):
        nonlocal cube, yaw, pick
        point, axes = actual
        if pick is None:
            msg = n.fresh('/ci05_vision/cube', since)
            if msg is not None:
                refined, angle = n.pose(msg, 'cube')
                if np.linalg.norm(refined - hint) <= .050:
                    check_object(motion, refined, CUBE / 2)
                    cube, yaw = refined, angle
                    pick = grasp_pose(actual)
        if pick is None:
            if point[2] < motion.table.height(point[:2]) + .080 and point[2] < view[2, 3]:
                return at(np.r_[point[:2], view[2, 3]], axes.as_matrix())
            blend = smoothstep(np.linalg.norm(point - view[:3, 3]) / .080)
            return at(view[:3, 3], point_tool_at(point, hint, view[:3, :3], blend))
        xy = np.linalg.norm(point[:2] - cube[:2])
        tilt = (Rotation.from_matrix(pick[:3, :3]) * axes.inv()).magnitude()
        # Align the open fingers above the cube before lowering.
        blend = smoothstep((xy - .010) / .060)
        goal = at(pick[:3, 3], point_tool_at(point, cube, pick[:3, :3], blend))
        goal[2, 3] += .060 * smoothstep(max((xy - .002) / .040, (tilt - .025) / .18))
        return goal

    def grasp_ready():
        nonlocal view_deadline
        if pick is not None:
            return True
        now = time.monotonic()
        if view_deadline is None:
            view_deadline = now + 3.
        if now >= view_deadline:
            raise MissingSurveyDetection('Close view: missing fresh cube pose near the coarse center')
        return False

    return approach, grasp_ready, lambda: (cube, yaw, pick)


def grasp(motion, start, cube, yaw):
    n = motion.node
    approach, grasp_ready, solution = grasp_approach(motion, start, cube, yaw)
    try:
        motion.drive('Approach and descend to grasp', approach, position_tolerance=.001, goal_ready=grasp_ready)
    except ServoStepTimeout as error:
        try:
            motion.confirm_interrupted_approach_idle(error.stamp)
        except RuntimeError as recovery_error:
            raise RuntimeError(f'{error}. {recovery_error}') from recovery_error
        raise ServoApproachInterrupted(f'{error}. Arm idle and jaws open after interrupted approach') from error
    measured, _ = motion.feedback()
    n.get_logger().info(f'Grasp arrival (mm): measured TCP={np.round(measured * 1000, 1)}')
    n.grip('Grasp', CUBE_GRASP_TARGET, motion.table, guard=motion.ready, on_wait=motion.hold_step)
    n.holding()
    motion.carrying = True
    cube, yaw, pick = solution()
    return cube, yaw, pick[:3, 2]


def target_in_view(node, target, since=0):
    for topic in ('target_center', 'target'):
        msg = node.fresh('/ci05_vision/' + topic, since)
        if msg is None or msg.header.frame_id != 'base_link':
            continue
        p = msg.point if topic == 'target_center' else msg.pose.position
        dx, dy, dz = np.array([p.x, p.y, p.z]) - target
        # A clipped centroid can lie near the rim. Use it only as a visibility cue.
        if np.hypot(dx, dy) <= PAPER_SIDE / np.sqrt(2) + .020 and abs(dz) <= .025:
            return True
    return None


def retreat_approach(motion, start, grasp_point, grip_axes, held):
    turn = (Rotation.from_matrix(start[:3, :3]) * grip_axes.inv()).as_rotvec()

    def clearance(actual):
        point, axes = actual
        return motion.table.distance(point + axes.apply(held)).min()

    def retreat(actual):
        blend = smoothstep(clearance(actual) / .035)
        xy = grasp_point[:2] + blend * (start[:2, 3] - grasp_point[:2])
        heading = Rotation.from_rotvec(blend * turn) * grip_axes
        return at(np.r_[xy, start[2, 3]], heading.as_matrix())

    return retreat, clearance


def retreat_until_visible(motion, start, grasp_point, grip_axes, held, target):
    node = motion.node
    retreat, clearance = retreat_approach(motion, start, grasp_point, grip_axes, held)
    since = node.get_clock().now().nanoseconds * 1e-9

    def visible(actual):
        if clearance(actual) < .035:
            return None
        return target_in_view(node, target, since)

    motion.drive_until_seen('Return toward the starting view until the target is visible', retreat, visible)


def inspect_placement(motion, target):
    node = motion.node
    last_step = (motion.last_sent or 0) * 1e-9

    def servo_idle():
        msg = node.fresh(ARM_DIAGNOSTICS, last_step)
        if msg is not None and msg.status:
            fields = {item.key: item.value for item in msg.status[0].values}
            if fields.get('servol_active') == 'false' and fields.get('active_goal') == 'false':
                return True
        return None

    bag = node.bag
    bag.end_servo()
    node.bag = None
    try:
        # Stop refreshing ServoL targets and let the driver settle before native motion.
        wait(servo_idle, 4., 'ServoL did not go idle for inspection MoveL')
        q, opening = node.joints(), node.opening()
        tcp = motion.planner.frames(q, opening)[0]['gripper_tcp']
        mount, _ = camera_model(node)
        camera = tcp @ mount
        top = target + [0., 0., CUBE]
        camera_center = top - .35 * camera[:3, 2] + .028 * camera[:3, 1]
        xyz = camera_center - tcp[:3, :3] @ mount[:3, 3]
        path = motion.planner.line(q, xyz, tcp[:3, :3], motion.table, opening)
        arrived = node.move('Inspect placement with MoveL', path, table=motion.table, opening=opening)
    finally:
        node.bag = bag
    node.event('inspection')
    bag.result = placement_result(node, arrived)
    node.event('result ' + bag.result)
    node.get_logger().info('Placement estimate: ' + bag.result)


def pick_cube(motion, start, cube, yaw):
    n = motion.node
    cube, yaw, tool_axis = grasp(motion, start, cube, yaw)
    n.event('grasp')
    grasp_point, grip_axes = motion.feedback()
    offset = grip_axes.inv().apply(cube - grasp_point)
    n.event('carry_start')
    corners = np.array([(x, y, z) for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * CUBE
    cube_axes = motion.table.axes(yaw)
    held = grip_axes.inv().apply(corners @ cube_axes.T + cube - grasp_point)
    return grasp_point, grip_axes, held, tool_axis, offset


def placement_approach(motion, target, tool_axis, offset):
    n = motion.node
    drop = target + [0., 0., CUBE / 2 + RELEASE_CLEARANCE]
    release = neutral_wrist_pose(motion.planner, n.joints(), drop, tool_axis, offset)
    release_axes = Rotation.from_matrix(release[:3, :3])

    def place(actual):
        point, axes = actual
        held_center = point + axes.apply(offset)
        distance = np.linalg.norm(held_center[:2] - target[:2])
        angle = (release_axes * axes.inv()).magnitude()
        xy = np.linalg.norm(point[:2] - release[:2, 3])
        blend = smoothstep((xy - .010) / .060)
        goal = at(release[:3, 3], point_tool_at(point, target, release[:3, :3], blend))
        # Keep transit clearance until both position and orientation are aligned.
        goal[2, 3] += .060 * smoothstep(max((distance - .002) / .150, (angle - .025) / .18))
        goal[2, 3] += max(0., motion.table.height(held_center[:2])-target[2]) * smoothstep(distance / (PAPER_SIDE/2))
        return goal

    return place


def place_cube(motion, target, tool_axis, offset):
    n = motion.node
    place = placement_approach(motion, target, tool_axis, offset)
    # Wrist IK can outlast the stream watchdog. Begin the next phase from settled feedback.
    motion.resume_after_phase_gap()
    motion.drive('Approach target and descend to release', place, neutral=True)
    n.grip('Release', 0, motion.table, guard=motion.ready,
           on_wait=lambda: motion.hold_step(check_contact=False))
    motion.carrying = False
    n.event('release')
    n.event('task_end')


def transfer(motion, start, cube, yaw, target, *, demonstration=True):
    n = motion.node
    if demonstration and n.bag:
        n.bag.start_servo()
        n.event('servol')
        n.event('start')
    point, axes, held, tool_axis, offset = pick_cube(motion, start, cube, yaw)
    retreat_until_visible(motion, start, point, axes, held, target)
    n.event('target_visible')
    place_cube(motion, target, tool_axis, offset)
    if demonstration and n.bag:
        inspect_placement(motion, target)
    n.get_logger().info('Release confirmed; episode complete')


def run(n, gains, output=None):
    motion = ServoMotion(n, gains)
    n.subscribe(PointStamped, '/ci05_vision/target_center', 1)
    motion.start()
    cube, yaw, target = starting_poses(motion)
    point, axes = motion.feedback()
    start = at(point, axes.as_matrix())
    if output:
        camera_model(n)
    with record_episode(n, output, servol=True) if output else nullcontext():
        transfer(motion, start, cube, yaw, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-y', action='store_true', help='Skip the initial operator confirmation')
    parser.add_argument('--record', type=Path, help='Record and inspect one ServoL demonstration')
    parser.add_argument('--kp', type=float, default=2.5)
    parser.add_argument('--ki', type=float, default=0.)
    parser.add_argument('--kd', type=float, default=.05)
    parser.add_argument('--rot-kp', type=float, help='Angular proportional gain (defaults to --kp)')
    parser.add_argument('--rot-ki', type=float, help='Angular integral gain (defaults to --ki)')
    parser.add_argument('--rot-kd', type=float, help='Angular derivative gain (defaults to --kd)')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    position = (args.kp, args.ki, args.kd)
    rotation = tuple(p if r is None else r for p, r in zip(position, (args.rot_kp, args.rot_ki, args.rot_kd)))
    gains = (position, rotation)
    if any(not np.isfinite(g).all() or g[0] <= 0 or min(g[1:]) < 0 for g in gains):
        parser.error('Require finite gains with kp > 0 and ki, kd >= 0')
    run_node(lambda node: run(node, gains, args.record), args.y, 'servol_expert',
             planned=args.record is not None, native_only=args.record is not None)

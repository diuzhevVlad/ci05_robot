"""Survey the stationary scene, then execute a preplanned demonstration."""
from contextlib import nullcontext
import math

import numpy as np
from scipy.interpolate import BPoly

from moveit_msgs.msg import DisplayTrajectory, RobotTrajectory
from .surface import Surface
from .detection import CUBE, TARGET
from .node import (
    CUBE_GRASP_TARGET, MissingSurveyDetection, PickupPlanRejected, UnobservableCarry, WaitTimeout,
    is_movel_path, joint_trajectory,
)
from .pilz import NativeJointMotion, blend_radius, table_box, update_scene
from .planning import JOINT_SPEED, TCP_SPEED, neutral_wrist_pose, rotation
from .random_start import observation_start
from .table_camera import base_edge_retreat, cube_search_region, table_bounds
from .views import camera_model, object_view, unoccluded, view_coverage
from .recording import MAX_FRAME_AGE_MS, TRAINING_HZ, recording_path, record_episode


RELEASE_CLEARANCE = .015


class UnreachableDestination(ValueError):
    pass


def placement_result(node, arrived, *, on_wait=None):
    try:
        center, angle = node.settled_pose('cube', arrived, on_wait=on_wait)
        paper_center, paper_yaw = node.settled_pose('target', arrived, on_wait=on_wait)
        local = rotation([0, 0, -paper_yaw]) @ (center - paper_center)
        half_extent = CUBE / 2 * (abs(math.cos(angle-paper_yaw)) + abs(math.sin(angle-paper_yaw)))
        inside = max(abs(local[:2])) + half_extent <= TARGET / 2
        return 'success' if inside and abs(local[2] - CUBE / 2) <= .01 else 'failure'
    except WaitTimeout:
        return 'unknown'


def at(xyz, orientation):
    pose = np.eye(4)
    pose[:3, 3], pose[:3, :3] = xyz, orientation
    return pose


def grasp_orientation(tcp, yaw):
    side = round((math.atan2(tcp[1, 0], tcp[0, 0]) - yaw) / (math.pi / 2))
    return rotation([0, 0, yaw + side * math.pi / 2]) @ rotation([math.pi, 0, 0])


def pickup_poses(cube, orientation, transit, *, grasp_z_offset=.007):
    pick = at(cube + [0, 0, grasp_z_offset], orientation)
    above = at(np.r_[cube[:2], max(transit + .080, pick[2, 3] + .060)], orientation)
    return above, pick


def release_pose(grasp, cube, target, angle):
    turn = rotation([0, 0, angle])
    center = target + [0, 0, CUBE / 2 + RELEASE_CLEARANCE]
    return at(center - turn @ (cube - grasp[:3, 3]), turn @ grasp[:3, :3])


def visible_turn_time(planner, motion, opening, corner, radius, visible):
    """Check visibility on the commanded quintic at entry to the target-bound blend."""
    q, times, v, a = motion
    curve = BPoly.from_derivatives(times, np.stack((q, v, a), axis=1))
    samples = np.linspace(0., times[-1], math.ceil(times[-1] / .01) + 1)
    visible_since = None
    required_visibility = 1 / TRAINING_HZ + MAX_FRAME_AGE_MS / 1000
    previous = 0.
    for t, joints in zip(samples, curve(samples)):
        frames, _ = planner.frames(joints, opening)
        if not visible(frames):
            visible_since = None
        elif visible_since is None:
            visible_since = t
        if np.linalg.norm(frames['gripper_tcp'][:3, 3] - corner) <= radius + .0003:
            # One decision interval plus the maximum age of a valid training frame.
            if abs(joints[-1]) < 1e-9 and visible_since is not None and previous - visible_since >= required_visibility:
                return previous
            return None
        previous = t
    return None


def lift_to_target(node, prepare, grasp_q, grasp, cube, yaw, target, target_yaw, transit, opening, approach, *, recording=False):
    """Raise the cube, then back toward the base-side edge until the paper is visible."""
    planner = node.planner
    mount, intrinsics = camera_model(node)
    # One corner with portions of both adjoining paper edges gives a recognizable cue.
    edge = TARGET / 2
    surface = Surface.from_workspace(planner.workspace)
    axes = surface.axes(target_yaw)
    patches = [target + np.array([[sx*x, sy*y, 0.] for x in (edge/2, edge)
                                  for y in (edge/2, edge)]) @ axes.T
               for sx in (-1, 1) for sy in (-1, 1)]
    vertices = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * CUBE
    held_cube = (vertices @ surface.axes(yaw).T + cube - grasp[:3, 3]) @ grasp[:3, :3]

    def visible(frames):
        camera = frames['gripper_tcp'] @ mount
        return any(view_coverage(camera, patch, *intrinsics) == 1. and
                   unoccluded(camera, patch, frames, planner.geometry, intrinsics, held_cube=held_cube)
                   for patch in patches)

    low = max(grasp[2, 3] + .040, transit + .050)
    high = transit + .300
    planning_error = None
    checked_motion = False
    center, half, _, table_axes = table_bounds(planner.workspace)
    back, available = base_edge_retreat(grasp[:2, 3], center, half, table_axes)
    if low <= high:
        clearance = neutral_wrist_pose(planner, grasp_q, np.r_[grasp[:2, 3], low], grasp[:3, 2])
        for z in np.r_[np.arange(low, high, .020), high]:
            distance = min(z - low, available)
            xyz = np.r_[grasp[:2, 3] + distance * back, z]
            try:
                waypoint = clearance if z == low else neutral_wrist_pose(planner, grasp_q, xyz, grasp[:3, 2])
                retreat = [('LIN', clearance)] if distance > 0. else []
                if not any(view_coverage(waypoint @ mount, patch, *intrinsics) == 1. for patch in patches):
                    continue
                motion = prepare(grasp_q, [*retreat, ('LIN', waypoint), *approach], opening, neutral_carry=True)
            except ValueError as error:
                planning_error = error
                continue
            checked_motion = True
            corner = waypoint[:3, 3]
            previous = clearance if retreat else grasp
            radius = blend_radius(previous[:3, 3], corner, approach[0][1][:3, 3])
            timed = planner.execution_timing(motion, reduced_speed=recording)
            turn = visible_turn_time(planner, timed, opening, corner, radius, visible)
            if turn is not None:
                return motion, timed, turn
    if planning_error is not None and not checked_motion:
        raise planning_error
    raise UnobservableCarry('No visible target corner before turning toward the target on the base-side retreat up to 300 mm high')


def survey(node, home, paper=True):
    p = node.planner
    node.grip('Open', 0, require_empty=True)
    try:
        cube_hint = node.approach_center()
        if not cube_search_region(p.workspace, CUBE)(cube_hint):
            raise MissingSurveyDetection(f'Coarse cube center {cube_hint.round(3)} outside taught tabletop')
        target, target_yaw = node.observation('target') if paper else (cube_hint, None)
    except WaitTimeout as error:
        raise MissingSurveyDetection(f'Starting view: {error}') from error
    floor = Surface.from_workspace(p.workspace)
    try:
        path = object_view(node, home, cube_hint, floor, 1.)
    except ValueError as error:
        raise MissingSurveyDetection(f'No reachable close cube view from this start: {error}') from error
    arrived = node.move('View cube', path, table=floor, opening=1.)
    try:
        cube, yaw = node.settled_pose('cube', arrived)
    except WaitTimeout as error:
        raise MissingSurveyDetection(f'Close cube view after approach: {error}') from error

    q = node.joints()
    tcp = p.frames(q)[0]['gripper_tcp']
    orientation = grasp_orientation(tcp, yaw)
    if paper:
        start = p.frames(home)[0]['gripper_tcp']
        path = None
        if p.prefer_linear is True:
            try:
                line = p.line(q, start[:3, 3], start[:3, :3], floor, 1.)
                if np.max(abs(line[0][-1] - home)) <= .0002:
                    path = line
            except ValueError as error:
                node.get_logger().info(f'LIN return rejected: {error}')
        if path is None:
            path = p.route(q, [('PTP', start)], floor, 1., home=home)
        arrived = node.move('Return to start', path, table=floor, opening=1.)
        node.sample('/joint_states', arrived)
        node.check_start(home)
    p.clear_previous_cube()
    return cube, yaw, target, orientation, target_yaw


def demonstrate(node, output=None):
    p = node.planner
    Surface.from_workspace(p.workspace)
    if output:
        output = recording_path(output)
    home = node.joints()
    cube, yaw, target, orient, target_yaw = survey(node, home)
    try:
        transfer(node, cube, yaw, target, orient, 0., output, target_yaw=target_yaw)
    except UnreachableDestination as error:
        raise UnobservableCarry(f'Layout rejected before pickup: {error}') from error


def preview_exit(node, release_q, release, above_place, target, yaw, floor, placing_on_target, known_paper):
    """Plan from the future placement, then restore the carry scene even on a rejected candidate."""
    p = node.planner
    saved_objects, saved_attached = p.objects, p.attached
    placed = target + [0., 0., CUBE / 2]
    try:
        p.place(placed, yaw)
        up = p.line(release_q, above_place[:3, 3], release[:3, :3], floor, 1.)
        if placing_on_target:
            view = (object_view(node, up[0][-1], target, floor, 1., radius=.065),)
        else:
            view = observation_start(node, up[0][-1], 1., placed, known_paper)
        return up, view
    finally:
        p.objects, p.attached = saved_objects, saved_attached
        p.clear_previous_cube()
        update_scene(p.client, table_box(*p.table_center, floor, p.table_yaw), saved_objects)


def transfer(node, cube, yaw, target, orient, turn_angle, output=None, *, target_yaw=None, known_paper=None):
    """Plan pickup and transfer before starting the demonstration or reset."""
    p = node.planner
    pick_floor, place_floor = cube[2] - CUBE / 2, target[2]
    floor = Surface.from_workspace(p.workspace)
    transit = max(floor.height(cube[:2]), floor.height(target[:2]), pick_floor, place_floor)
    above_pick, pick = pickup_poses(cube, orient, transit)
    placing_on_target = target_yaw is not None

    def prepare(q, steps, opening, *, neutral_carry=False):
        path, times = p.route(q, steps, floor, opening)
        trajectory = p.cartesian_trajectory(path, JOINT_SPEED, TCP_SPEED, floor, opening, times,
                                            neutral_carry=neutral_carry)
        p.check_work_surface(trajectory, opening, floor)
        return trajectory

    def prepare_linear(q, poses, opening):
        required = p.native_only is True
        if output or (p.prefer_linear is not True and not required):
            return None
        motions = []
        try:
            for pose in poses:
                # The controller schedules translation and rotation separately.
                # At the checked waypoints, align in joint space before translating.
                if required:
                    for turn in p.native_turn(q, pose[:3, :3], floor, opening):
                        p.check_work_surface(turn, opening, floor)
                        motions.append(turn)
                        q = turn[0][-1]
                motion = p.line(q, pose[:3, 3], pose[:3, :3], floor, opening)
                p.check_work_surface(motion, opening, floor)
                if not required and not is_movel_path(p, *motion):
                    return None
                motions.append(motion)
                q = motion[0][-1]
        except ValueError as error:
            if required:
                raise
            node.get_logger().info(f'Independent LIN segments unavailable: {error}')
            return None
        return tuple(motions)

    def time_motion(motion):
        timed = p.execution_timing(motion, reduced_speed=bool(output))
        return NativeJointMotion(*timed) if isinstance(motion, NativeJointMotion) else timed

    start_q = node.joints()
    try:
        pickup = (prepare_linear(start_q, (above_pick, pick), 1.) or
                  (prepare(start_q, [('PTP', above_pick), ('LIN', pick)], 1.),))
    except ValueError as error:
        if placing_on_target:
            raise PickupPlanRejected(f'Pickup approach rejected before execution: {error}') from error
        raise
    grasp_q = pickup[-1][0][-1]
    grasp = p.frames(grasp_q)[0]['gripper_tcp']
    if placing_on_target:
        offset = grasp[:3, :3].T @ (cube - grasp[:3, 3])
        try:
            release = neutral_wrist_pose(p, grasp_q, target + [0., 0., CUBE / 2 + RELEASE_CLEARANCE], grasp[:3, 2], offset)
        except ValueError as error:
            raise UnreachableDestination(f'Target release: {error}') from error
        delta = release[:3, :3] @ grasp[:3, :3].T
        turn_angle = math.atan2(delta[1, 0], delta[0, 0])
    else:
        release = release_pose(grasp, cube, target, turn_angle)
    above_place = at(release[:3, 3] + [0, 0, .060], release[:3, :3])
    opening = .375
    approach = [('LIN' if placing_on_target else 'PTP', above_place), ('LIN', release)]
    p.attach(grasp, cube, yaw)
    try:
        p.check_carry_start(grasp_q, opening)
        if placing_on_target:
            carry_for_validation, carry, turn = lift_to_target(node, prepare, grasp_q, grasp, cube, yaw, target, target_yaw,
                                         transit, opening, approach, recording=bool(output))
            carry_geometry, carry_motions = (carry_for_validation,), (carry,)
        else:
            carry_geometry = (prepare_linear(grasp_q, (above_pick, above_place, release), opening) or
                              (prepare(grasp_q, [('LIN', above_pick), *approach], opening),))
            carry_motions = tuple(time_motion(motion) for motion in carry_geometry)
        up, next_view = preview_exit(node, carry_motions[-1][0][-1], release, above_place, target, yaw + turn_angle,
                                     floor, placing_on_target, known_paper)
    except ValueError as error:
        raise UnreachableDestination(str(error)) from error
    finally:
        p.attached = []
    pickup_motions = tuple(time_motion(motion) for motion in pickup)
    preview = [RobotTrajectory(joint_trajectory=joint_trajectory(*motion))
               for motion in (*pickup_motions, *carry_motions)]
    pickup_start = pickup_motions[0][0][0]
    node.display.publish(DisplayTrajectory(trajectory_start=p.state(pickup_start, 1.), trajectory=preview))
    node.confirm('Demonstration')
    node.check_start(pickup_start)
    with (record_episode(node, output) if output else nullcontext()):
        opening_before_pick = node.opening()
        if opening_before_pick < 1 - 100 / 9000:
            raise ValueError(f'Pickup requires open jaws, measured opening {opening_before_pick:.1%}')
        node.event('start')
        for motion in pickup_motions:
            if isinstance(motion, NativeJointMotion):
                node.send_trajectory(*motion, native_movej=True)
            else:
                node.send_trajectory(*motion)
        measured_tcp = p.frames(node.joints())[0]['gripper_tcp'][:3, 3]
        node.get_logger().info(
            f'Grasp in base_link (mm): cube={(1000*cube).round(1)}, requested TCP={(1000*pick[:3, 3]).round(1)}, '
            f'measured TCP={(1000*measured_tcp).round(1)}, local surface={1000*pick_floor:.1f}, '
            f'taught table={1000*floor.height(cube[:2]):.1f}')
        node.grip('Grasp', CUBE_GRASP_TARGET, floor, lambda: node.check_start(grasp_q))
        node.event('grasp')
        actual_opening = node.opening()
        p.attach(grasp, cube, yaw)
        node.holding()
        if actual_opening != opening:
            try:
                for motion in carry_geometry:
                    p.validate_motion(motion, actual_opening)
                    p.check_work_surface(motion, actual_opening, floor)
            except ValueError as error:
                raise ValueError(f'Carry rejected after grasp (jaw opening {actual_opening:.1%}): {error}') from error
        node.confirm('Carry')
        if placing_on_target:
            node.event(f'planned_turn_offset_ns {round(turn * 1e9)}')
        node.event('carry_start')
        for motion in carry_motions:
            node.holding()
            if isinstance(motion, NativeJointMotion):
                node.send_trajectory(*motion, stop_when=node.holding, native_movej=True)
            else:
                node.send_trajectory(*motion, stop_when=node.holding)
        node.grip('Release', 0, floor, node.holding)
        node.event('release')
        node.event('task_end')
        p.place(target + [0, 0, CUBE / 2], yaw + turn_angle)
        update_scene(p.client, table_box(*p.table_center, floor, p.table_yaw), p.objects)
        if not placing_on_target:
            node.move('Retract', up, table=floor, opening=1.)
            return next_view
        arrived = node.move('Inspect placement', up, *next_view, table=floor, opening=1.)
        node.event('inspection')
        result = placement_result(node, arrived)
        node.event('result ' + result)
        node.get_logger().info('Placement estimate: ' + result)

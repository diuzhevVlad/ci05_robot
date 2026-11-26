"""Survey the stationary scene, then execute a preplanned demonstration."""
from contextlib import nullcontext
import math

import numpy as np

from moveit_msgs.msg import DisplayTrajectory, RobotTrajectory
from .detection import CUBE, TARGET
from .node import MissingSurveyDetection, WaitTimeout, joint_trajectory
from .pilz import table_box, update_scene
from .planning import JOINT_SPEED, TCP_SPEED, rotation, scale_timing
from .table_camera import cube_search_region
from .views import camera_model, object_view, unoccluded, view_coverage
from .recording import recording_path, record_episode


PILZ_TIME_FACTOR = 0.5
DEMO_PLAYBACK_RATE = 2.0


class UnreachableDestination(ValueError):
    pass


def at(xyz, orientation):
    pose = np.eye(4)
    pose[:3, 3], pose[:3, :3] = xyz, orientation
    return pose


def release_pose(grasp, cube, target, angle):
    turn = rotation([0, 0, angle])
    center = target + [0, 0, CUBE / 2 + .015]
    return at(center - turn @ (cube - grasp[:3, 3]), turn @ grasp[:3, :3])


def central_carry(node, prepare, grasp_q, grasp, cube, yaw, target, target_yaw, transit, opening, steps):
    """Blend a vertical lift, a table-centred overview and the approach to the target."""
    planner = node.planner
    mount, intrinsics = camera_model(node)
    # One corner with portions of both adjoining paper edges gives a recognizable cue.
    edge = TARGET / 2
    axes = rotation([0., 0., target_yaw])
    patches = [target + np.array([[sx*x, sy*y, 0.] for x in (edge/2, edge)
                                  for y in (edge/2, edge)]) @ axes.T
               for sx in (-1, 1) for sy in (-1, 1)]
    vertices = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * CUBE
    held_cube = (vertices @ rotation([0., 0., yaw]).T + cube - grasp[:3, 3]) @ grasp[:3, :3]
    center = np.asarray(planner.table_center)
    retreat = center - cube[:2]
    offset = retreat * min(1., .10 / max(np.linalg.norm(retreat), 1e-9))
    last_error = 'paper outside the usable RGB area or occluded'
    positions = [center]
    if np.linalg.norm(offset) > .001:
        positions.extend([center - offset, center + offset])
    for xy in positions:
        for height in (.18, .24, .30):
            waypoint = at(np.r_[xy, transit + height], grasp[:3, :3])
            if not any(view_coverage(waypoint @ mount, patch, *intrinsics) == 1. for patch in patches):
                continue
            try:
                motion = prepare(grasp_q, [steps[0], ('LIN', waypoint), *steps[1:]], opening)
            except ValueError as error:
                last_error = str(error)
                continue
            # Pilz rounds interior corners. Verify the view on the planned path.
            frames = min((planner.frames(q, opening)[0] for q in motion[0]),
                         key=lambda f: np.linalg.norm(f['gripper_tcp'][:3, 3] - waypoint[:3, 3]))
            camera = frames['gripper_tcp'] @ mount
            for patch in patches:
                if (view_coverage(camera, patch, *intrinsics) == 1. and
                        unoccluded(camera, patch, frames, planner.geometry, intrinsics, held_cube=held_cube)):
                    return motion
            last_error = 'paper outside the usable RGB area or occluded on the blended path'
    raise ValueError(f'No visible central carry waypoint: {last_error}')


def survey(node, home, paper=True):
    p = node.planner
    p.clear_previous_cube()
    node.grip('Open', 0)
    try:
        cube_hint = node.approach_center()
        if not cube_search_region(p.workspace, CUBE)(cube_hint):
            raise MissingSurveyDetection(f'Coarse cube center {cube_hint.round(3)} outside taught tabletop')
        target, target_yaw = node.observation('target') if paper else (cube_hint, None)
    except WaitTimeout as error:
        raise MissingSurveyDetection(f'Starting view: {error}') from error
    floor = max(p.workspace['table_z'], cube_hint[2] - CUBE / 2)
    if paper:
        floor = max(floor, target[2])
    path = object_view(node, home, cube_hint, floor, 1.)
    arrived = node.move('View cube', path, table=floor, opening=1.)
    try:
        cube, yaw = node.settled_pose('cube', arrived)
    except WaitTimeout as error:
        raise MissingSurveyDetection(f'Close cube view after approach: {error}') from error

    q = node.joints()
    tcp = p.frames(q)[0]['gripper_tcp']
    side = round((math.atan2(tcp[1, 0], tcp[0, 0]) - yaw) / (math.pi / 2))
    orientation = rotation([0, 0, yaw + side * math.pi / 2]) @ rotation([math.pi, 0, 0])
    if paper:
        start = p.frames(home)[0]['gripper_tcp']
        path = p.route(q, [('PTP', start)], floor, 1., home=home)
        arrived = node.move('Return to start', path, table=floor, opening=1.)
        node.sample('/joint_states', arrived)
        node.check_start(home)
    return cube, yaw, target, orientation, target_yaw


def demonstrate(node, output=None):
    p = node.planner
    if 'table_z' not in p.workspace:
        raise ValueError('Teach the table first: reset_cube --teach')
    if output:
        output = recording_path(output)
    home = node.joints()
    cube, yaw, target, orient, target_yaw = survey(node, home)
    transfer(node, cube, yaw, target, orient, 0., output, target_yaw=target_yaw)


def transfer(node, cube, yaw, target, orient, turn_angle, output=None, *, target_yaw=None):
    """Execute the same pickup, overview, placement and inspection for either destination."""
    p = node.planner
    pick_floor, place_floor = cube[2] - CUBE / 2, target[2]
    transit = max(p.workspace['table_z'], pick_floor, place_floor)
    floor = min(pick_floor, place_floor) - .0002
    pick = at(cube + [0, 0, .007], orient)
    above_pick = at(np.r_[cube[:2], max(transit + .080, pick[2, 3] + .060)], orient)

    def prepare(q, steps, opening):
        path, times = p.route(q, steps, floor, opening)
        if times is not None:
            times = times * PILZ_TIME_FACTOR
        trajectory = p.cartesian_trajectory(path, JOINT_SPEED, TCP_SPEED, floor, opening, times)
        p.check_work_surface(trajectory, opening, cube, target, transit)
        return scale_timing(trajectory, DEMO_PLAYBACK_RATE)

    pick_motion = prepare(node.joints(), [('PTP', above_pick), ('LIN', pick)], 1.)
    grasp_q = pick_motion[0][-1]
    grasp = p.frames(grasp_q)[0]['gripper_tcp']
    release = release_pose(grasp, cube, target, turn_angle)
    above_place = at(release[:3, 3] + [0, 0, .060], release[:3, :3])
    opening = .375
    carry_steps = [('LIN', above_pick), ('LIN' if target_yaw is not None else 'PTP', above_place), ('LIN', release)]
    p.attach(grasp, cube, yaw)
    try:
        if target_yaw is not None:
            carry = central_carry(node, prepare, grasp_q, grasp, cube, yaw, target, target_yaw,
                                  transit, opening, carry_steps)
        else:
            carry = prepare(grasp_q, carry_steps, opening)
    except ValueError as error:
        raise UnreachableDestination(str(error)) from error
    finally:
        p.attached = []
    preview = [RobotTrajectory(joint_trajectory=joint_trajectory(*motion))
               for motion in (pick_motion, carry)]
    node.display.publish(DisplayTrajectory(trajectory_start=p.state(pick_motion[0][0], 1.), trajectory=preview))
    node.confirm('Demonstration')
    node.check_start(pick_motion[0][0])
    with (record_episode(node, output) if output else nullcontext()):
        opening_before_pick = node.opening()
        if opening_before_pick < 1 - 100 / 9000:
            raise ValueError(f'Pickup requires open jaws, measured opening {opening_before_pick:.1%}')
        node.event('start')
        node.send_trajectory(*pick_motion)
        node.grip('Grasp', 5900, pick_floor, lambda: node.check_start(grasp_q))
        node.event('grasp')
        actual_opening = node.opening()
        p.attach(grasp, cube, yaw)
        node.holding()
        if actual_opening != opening:
            p.validate_motion(carry, actual_opening)
            p.check_work_surface(carry, actual_opening, cube, target, transit)
        node.confirm('Carry')
        node.holding()
        node.event('carry_start')
        node.send_trajectory(*carry, stop_when=node.holding)
        node.grip('Release', 0, place_floor, node.holding)
        node.event('release')
        node.event('task_end')
        p.place(target + [0, 0, CUBE / 2], yaw + turn_angle)
        update_scene(p.client, table_box(*p.table_center, floor, p.table_yaw), p.objects)
        up = p.line(node.joints(), above_place[:3, 3], release[:3, :3], floor, 1.)
        if target_yaw is None:
            node.move('Retract', up, table=floor, opening=1.)
            return
        inspect = object_view(node, up[0][-1], target, floor, 1., radius=.065)
        arrived = node.move('Inspect placement', up, inspect, table=floor, opening=1.)
        node.event('inspection')
        try:
            center, angle = node.settled_pose('cube', arrived)
            paper_center, paper_yaw = node.settled_pose('target', arrived)
            local = rotation([0, 0, -paper_yaw]) @ (center - paper_center)
            half_extent = CUBE / 2 * (abs(math.cos(angle-paper_yaw)) + abs(math.sin(angle-paper_yaw)))
            inside = max(abs(local[:2])) + half_extent <= TARGET / 2
            result = 'success' if inside and abs(local[2] - CUBE / 2) <= .01 else 'failure'
        except WaitTimeout:
            result = 'unknown'
        node.event('result ' + result)
        node.get_logger().info('Placement estimate: ' + result)

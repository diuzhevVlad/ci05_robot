"""Survey the stationary scene, then execute a preplanned demonstration."""
from contextlib import nullcontext
import math

import numpy as np

from moveit_msgs.msg import DisplayTrajectory, RobotTrajectory
from .detection import CUBE
from .node import joint_trajectory
from .pilz import table_box, update_scene
from .planning import JOINT_SPEED, TCP_SPEED, rotation, scale_timing
from .recording import recording_path, record_episode


PILZ_TIME_FACTOR = 0.5
DEMO_PLAYBACK_RATE = 2.0


def at(xyz, orientation):
    pose = np.eye(4)
    pose[:3, 3], pose[:3, :3] = xyz, orientation
    return pose


def survey(node, home):
    p = node.planner
    p.clear_previous_cube()
    node.grip('Open', 0)
    cube_hint = node.approach_center()
    target_hint, _ = node.observation('target')
    floor = max(p.workspace['table_z'], cube_hint[2] - CUBE / 2, target_hint[2])
    path = p.approach(home, cube_hint, floor)
    arrived = node.move('View cube', path, table=floor, opening=1.)
    cube, yaw = node.settled_pose('cube', arrived)

    q = node.joints()
    tcp = p.frames(q)[0]['gripper_tcp']
    side = round((math.atan2(tcp[1, 0], tcp[0, 0]) - yaw) / (math.pi / 2))
    orientation = rotation([0, 0, yaw + side * math.pi / 2]) @ rotation([math.pi, 0, 0])
    view = at(np.r_[target_hint[:2], floor + .125], orientation)
    path = p.ptp(q, view[:3, 3], orientation, floor, 1.)
    arrived = node.move('View target', path, table=floor, opening=1.)
    target, _ = node.settled_pose('target', arrived)
    q = node.joints()
    view = p.frames(q)[0]['gripper_tcp'].copy()
    start = p.frames(home)[0]['gripper_tcp']
    path = p.route(q, [('PTP', start)], floor, 1., home=home)
    arrived = node.move('Return to start', path, table=floor, opening=1.)
    node.sample('/joint_states', arrived)
    node.check_start(home)
    return cube, yaw, target, view


def demonstrate(node, output=None):
    p = node.planner
    if 'table_z' not in p.workspace:
        raise ValueError('Teach the table first: reset_cube --teach')
    if output:
        output = recording_path(output)
    home = node.joints()
    cube, yaw, target, view = survey(node, home)
    start = p.frames(home)[0]['gripper_tcp']
    pick_floor, place_floor = cube[2] - CUBE / 2, target[2]
    transit = max(p.workspace['table_z'], pick_floor, place_floor)
    floor = min(pick_floor, place_floor) - .0002
    orient = view[:3, :3]
    pick = at(cube + [0, 0, .007], orient)
    above_pick = at(np.r_[cube[:2], max(transit + .080, pick[2, 3] + .060)], orient)

    def prepare(q, steps, opening, home_goal=None):
        path, times = p.route(q, steps, floor, opening, home=home_goal)
        if times is not None:
            times = times * PILZ_TIME_FACTOR
        trajectory = p.cartesian_trajectory(path, JOINT_SPEED, TCP_SPEED, floor, opening, times)
        p.check_work_surface(trajectory, opening, cube, target, transit)
        return scale_timing(trajectory, DEMO_PLAYBACK_RATE)

    pick_motion = prepare(node.joints(), [('PTP', above_pick), ('LIN', pick)], 1.)
    grasp_q = pick_motion[0][-1]
    grasp = p.frames(grasp_q)[0]['gripper_tcp']
    offset = cube - grasp[:3, 3]
    release = at(target + [0, 0, CUBE / 2 + .015] - offset, orient)
    above_place = at(release[:3, 3] + [0, 0, .060], orient)
    opening = .375  # The URDF pad gap is 40 mm at this joint angle.
    p.attach(grasp, cube, yaw)
    carry_motion = prepare(grasp_q, [('LIN', above_pick), ('PTP', view),
                                     ('LIN', above_place), ('LIN', release)], opening)
    release_q = carry_motion[0][-1]
    p.place(target + [0, 0, CUBE / 2], yaw)
    placed = p.objects
    try:
        return_motion = prepare(release_q, [('LIN', above_place), ('PTP', start)], 1., home)
    finally:
        p.clear_previous_cube()
        p.objects = []

    preview = [RobotTrajectory(joint_trajectory=joint_trajectory(*motion))
               for motion in (pick_motion, carry_motion, return_motion)]
    node.display.publish(DisplayTrajectory(trajectory_start=p.state(pick_motion[0][0], 1.), trajectory=preview))
    node.confirm('Demonstration')
    node.check_start(pick_motion[0][0])
    with (record_episode(node, output) if output else nullcontext()):
        node.send_trajectory(*pick_motion)
        node.grip('Grasp', 5900, pick_floor, lambda: node.check_start(grasp_q))
        actual_opening = 1 - int(node.grip_state()[1]['position']) / 9000
        p.attach(grasp, cube, yaw)
        node.holding()
        if actual_opening != opening:
            p.validate_motion(carry_motion, actual_opening)
            p.check_work_surface(carry_motion, actual_opening, cube, target, transit)
        node.confirm('Carry')
        node.holding()
        node.send_trajectory(*carry_motion, stop_when=node.holding)
        node.grip('Release', 0, place_floor, node.holding)
        p.attached, p.objects = [], placed
        update_scene(p.client, table_box(*p.table_center, floor, p.table_yaw), placed)
        node.confirm('Return')
        arrived = node.send_trajectory(*return_motion)
        node.sample('/joint_states', arrived)
        node.check_start(home)

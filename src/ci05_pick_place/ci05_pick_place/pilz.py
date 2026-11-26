from copy import deepcopy
import json
import math
import time
from itertools import batched

import numpy as np
from scipy.interpolate import BPoly
from scipy.spatial.transform import Rotation

import rclpy
from rclpy.executors import SingleThreadedExecutor
from geometry_msgs.msg import Pose
from moveit_msgs.msg import AttachedCollisionObject, PlanningSceneComponents, RobotState, CollisionObject, Constraints, JointConstraint, MotionPlanRequest, MotionSequenceItem, MoveItErrorCodes, OrientationConstraint, PositionConstraint
from moveit_msgs.srv import ApplyPlanningScene, GetMotionPlan, GetMotionSequence, GetStateValidity, GetPlanningScene
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive

from .planning import JOINTS, Planner, rotation
from .detection import CUBE
from .table_camera import TABLE_SIZE


def call(node, service, name, request):
    client = next((c for c in node.clients if c.srv_name == node.resolve_service_name(name)), None)
    if client is None:
        client = node.create_client(service, name)
    if not client.wait_for_service(timeout_sec=8.):
        raise RuntimeError(f'Unavailable service: {name}')
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=15.)
    if not future.done():
        raise RuntimeError(f'Service timed out: {name}')
    return future.result()


def table_box(x, y, z, yaw):
    table = CollisionObject(id='table', operation=CollisionObject.ADD)
    table.header.frame_id = 'base_link'
    table.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[*TABLE_SIZE, .04])]
    center = Pose()
    center.orientation.z, center.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    center.position.x, center.position.y, center.position.z = x, y, z - .02
    table.primitive_poses = [center]
    return table


def update_scene(node, table, objects):
    scene = ApplyPlanningScene.Request()
    scene.scene.is_diff = scene.scene.robot_state.is_diff = True
    scene.scene.world.collision_objects = [table, *objects]
    if not call(node, ApplyPlanningScene, 'apply_planning_scene', scene).success:
        raise RuntimeError('Could not update the table')


def motion_request(state, tcp, motion):
    pos = PositionConstraint(link_name='gripper_tcp', weight=1.)
    pos.header.frame_id = 'base_link'
    pos.constraint_region.primitives = [SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[.0002])]
    pos.constraint_region.primitive_poses = [tcp]
    rot = OrientationConstraint(header=pos.header, link_name=pos.link_name, orientation=tcp.orientation,
                                absolute_x_axis_tolerance=.001, absolute_y_axis_tolerance=.001,
                                absolute_z_axis_tolerance=.001, weight=1.)
    req = MotionPlanRequest(pipeline_id='pilz', planner_id=motion, group_name='arm', start_state=state,
                            num_planning_attempts=1, allowed_planning_time=5.,
                            max_velocity_scaling_factor=.30 if motion == 'LIN' else .60,
                            max_acceleration_scaling_factor=.25 if motion == 'LIN' else .35)
    req.goal_constraints = [Constraints(position_constraints=[pos], orientation_constraints=[rot])]
    return req


def plan_pose(node, state, tcp, motion, table, objects=()):
    update_scene(node, table, objects)
    req = motion_request(state, tcp, motion)
    response = call(node, GetMotionPlan, 'plan_kinematic_path',
                    GetMotionPlan.Request(motion_plan_request=req)).motion_plan_response
    if response.error_code.val != 1:
        raise ValueError(f'{motion} planning failed: {response.error_code.val} {response.error_code.message}')
    return response.trajectory.joint_trajectory


def pose_msg(xyz, rotation):
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = xyz
    quat = Rotation.from_matrix(rotation).as_quat()
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = quat
    return pose


class PilzPlanner(Planner):
    def __init__(self, description, client, workspace):
        super().__init__(description)
        self.client = client
        self.validity = client.create_client(GetStateValidity, 'check_state_validity')
        if not workspace.is_file():
            raise ValueError('Teach the table first: reset_cube --teach')
        self.workspace = json.loads(workspace.read_text())
        if {'center', 'yaw'} <= self.workspace.keys():
            self.table_center = np.asarray(self.workspace['center'])
            self.table_half_size = TABLE_SIZE / 2
            self.table_yaw = self.workspace['yaw']
        elif {'low', 'high'} <= self.workspace.keys():
            self.table_center = (np.asarray(self.workspace['low']) + self.workspace['high']) / 2
            self.table_half_size = (np.asarray(self.workspace['high']) - self.workspace['low']) / 2
            self.table_yaw = 0.
        else:
            raise ValueError('Teach the table first: reset_cube --teach')
        c, s = math.cos(self.table_yaw), math.sin(self.table_yaw)
        self.table_axes = np.array([[c, s], [-s, c]])
        self.attached = []
        self.objects = []
        self.lifting_off = False

    def check_pose(self, q, frames, jac, table, tcp_margin=0.):
        xy = frames['gripper_tcp'][:2, 3]
        local_xy = self.table_axes @ (xy - self.table_center)
        if not np.all(abs(local_xy) + tcp_margin <= self.table_half_size):
            raise ValueError('TCP path exceeds the calibrated table footprint')
        super().check_pose(q, frames, jac, table, tcp_margin)

    def clear_previous_cube(self):
        query = GetPlanningScene.Request()
        query.components.components = PlanningSceneComponents.WORLD_OBJECT_NAMES
        scene = call(self.client, GetPlanningScene, 'get_planning_scene', query).scene
        if any(obj.id == 'ci05_episode_cube' for obj in scene.world.collision_objects):
            update = ApplyPlanningScene.Request()
            update.scene.is_diff = update.scene.robot_state.is_diff = True
            update.scene.world.collision_objects = [CollisionObject(id='ci05_episode_cube', operation=CollisionObject.REMOVE)]
            if not call(self.client, ApplyPlanningScene, 'apply_planning_scene', update).success:
                raise RuntimeError('Could not clear previous cube pose')

    def state(self, q, opening):
        return RobotState(joint_state=JointState(name=JOINTS + ['gripper_joint'], position=[*q, opening]),
                          attached_collision_objects=self.attached)

    def attach(self, tcp, center, yaw):
        cube = CollisionObject(id='ci05_episode_cube')
        cube.header.frame_id = 'gripper_tcp'
        cube.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[CUBE] * 3)]
        cube.primitive_poses = [pose_msg(tcp[:3, :3].T @ (center - tcp[:3, 3]),
                                         tcp[:3, :3].T @ Rotation.from_euler('z', yaw).as_matrix())]
        fingers = [name for name in self.geometry if name.startswith(('gripper_left_', 'gripper_right_'))]
        self.attached = [AttachedCollisionObject(link_name='gripper_tcp', object=cube, touch_links=fingers)]

    def place(self, center, yaw):
        cube = deepcopy(self.attached[0].object)
        cube.header.frame_id = 'base_link'
        cube.primitive_poses = [pose_msg(center, Rotation.from_euler('z', yaw).as_matrix())]
        self.objects = [cube]
        self.attached = []

    def motion(self, kind, q, xyz, orientation, table, opening):
        tcp = self.frames(q)[0]['gripper_tcp']
        if np.linalg.norm(xyz - tcp[:3, 3]) < .0001 and np.linalg.norm(orientation - tcp[:3, :3]) < .0001:
            return np.array([q]), np.array([0.])
        # Allow numerical contact with the support at lift-off.
        support = table_box(*self.table_center, table - (.0002 if self.lifting_off else 0.),
                            self.table_yaw)
        plan = plan_pose(self.client, self.state(q, opening), pose_msg(xyz, orientation), kind, support, self.objects)
        return self.checked_path(plan, q, xyz, orientation, table, opening)

    def checked_path(self, plan, q, xyz, orientation, table, opening):
        path = np.array([pt.positions for pt in plan.points])[:, [plan.joint_names.index(n) for n in JOINTS]]
        if np.max(abs(path[0] - q)) > .0002:
            raise ValueError('Unexpected Pilz start')
        end = self.frames(path[-1])[0]['gripper_tcp']
        if (np.linalg.norm(end[:3, 3] - xyz) > .0005 or
                Rotation.from_matrix(end[:3, :3] @ orientation.T).magnitude() > .003):
            raise ValueError('Unexpected Pilz endpoint')
        for joints in path:
            self.check_pose(joints, *self.frames(joints, opening), table)
        times = np.array([pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9 for pt in plan.points])
        return path, times

    def line(self, q, xyz, orientation, table, opening):
        return self.motion('LIN', q, xyz, orientation, table, opening)

    def approach(self, q, cube, table, cube_yaw=None):
        tcp = self.frames(q)[0]['gripper_tcp']
        yaw = cube_yaw if cube_yaw is not None else np.arctan2(tcp[1, 0], tcp[0, 0])
        paths = []
        for side in range(4):
            orientation = rotation([0, 0, yaw + side * np.pi / 2]) @ rotation([np.pi, 0, 0])
            try:
                paths.append(self.ptp(q, cube + [0, 0, .060], orientation, table, 1.))
            except ValueError:
                continue
        if not paths:
            if cube_yaw is not None:
                return self.approach(q, cube, table)
            raise ValueError('No valid approach')
        return min(paths, key=lambda path: abs(np.diff(path[0], axis=0)).sum())

    def descend(self, q, cube, yaw, table):
        tcp = self.frames(q)[0]['gripper_tcp']
        wrist_yaw = np.arctan2(tcp[1, 0], tcp[0, 0])
        side = round((wrist_yaw - yaw) / (np.pi / 2))
        orientation = rotation([0, 0, yaw + side * np.pi / 2]) @ rotation([np.pi, 0, 0])
        goal = cube + [0, 0, .007]
        if (np.linalg.norm(cube[:2] - tcp[:2, 3]) < .0002 and
                Rotation.from_matrix(orientation @ tcp[:3, :3].T).magnitude() < .001):
            return self.line(q, goal, orientation, table, 1.)
        # Align while approaching the cube; finish the turn above its top face.
        above = cube + [0, 0, .040]
        return self.blended_lower('LIN', q, above, goal, orientation, table, 1.)

    def blended_lower(self, kind, q, corner, goal, orientation, table, opening):
        start = self.frames(q)[0]['gripper_tcp']
        distance = np.linalg.norm(corner - start[:3, 3])
        if distance < .0001 and np.linalg.norm(orientation - start[:3, :3]) < .0001:
            return self.line(q, goal, orientation, table, opening)
        radius = min(.012 if kind == 'LIN' else .020, .4 * distance, .4 * (corner[2] - goal[2]))
        support = table_box(*self.table_center, table, self.table_yaw)
        update_scene(self.client, support, self.objects)
        first = motion_request(self.state(q, opening), pose_msg(corner, orientation), kind)
        lower = motion_request(RobotState(), pose_msg(goal, orientation), 'LIN')
        request = GetMotionSequence.Request()
        request.request.items = [
            MotionSequenceItem(req=first, blend_radius=radius),
            MotionSequenceItem(req=lower)]
        return self.sequence_result(request, q, goal, orientation, table, opening)

    def sequence_result(self, request, q, goal, orientation, table, opening):
        result = call(self.client, GetMotionSequence, 'plan_sequence_path', request).response
        if result.error_code.val == MoveItErrorCodes.FAILURE:
            # Pilz reports blend acceleration failures as generic FAILURE.
            for item in request.request.items:
                item.req.max_velocity_scaling_factor *= .5
                item.req.max_acceleration_scaling_factor *= .25
            result = call(self.client, GetMotionSequence, 'plan_sequence_path', request).response
        if result.error_code.val != 1 or len(result.planned_trajectories) != 1:
            raise ValueError(f'Pilz sequence failed: {result.error_code.val} {result.error_code.message}')
        plan = result.planned_trajectories[0].joint_trajectory
        return self.checked_path(plan, q, goal, orientation, table, opening)

    def route(self, q, steps, table, opening, home=None):
        """Plan one continuous arm motion. Only the final waypoint may be a joint goal."""
        start = self.frames(q)[0]['gripper_tcp']
        poses = [start]
        kinds = []
        for i, (kind, pose) in enumerate(steps):
            joint_goal = home is not None and i == len(steps) - 1
            if not joint_goal and np.allclose(pose, poses[-1], atol=1e-5):
                continue
            poses.append(pose)
            kinds.append(kind)
        if not kinds:
            return np.array([q]), None
        req = GetMotionSequence.Request()
        for i, kind in enumerate(kinds, 1):
            pose = poses[i]
            state = self.state(q, opening) if i == 1 else RobotState()
            item = motion_request(state, pose_msg(pose[:3, 3], pose[:3, :3]), kind)
            radius = 0.
            if i < len(kinds):
                radius = min(.008, .35 * np.linalg.norm(pose[:3, 3] - poses[i-1][:3, 3]),
                             .35 * np.linalg.norm(pose[:3, 3] - poses[i+1][:3, 3]))
            elif home is not None:
                item.goal_constraints = [Constraints(joint_constraints=[
                    JointConstraint(joint_name=name, position=float(value), tolerance_above=.0001,
                                    tolerance_below=.0001, weight=1.) for name, value in zip(JOINTS, home)])]
            req.request.items.append(MotionSequenceItem(req=item, blend_radius=radius))
        update_scene(self.client, table_box(*self.table_center, table, self.table_yaw), self.objects)
        path, times = self.sequence_result(req, q, pose[:3, 3], pose[:3, :3], table, opening)
        if home is not None and np.max(abs(path[-1] - home)) > .0002:
            raise ValueError('Unexpected return joint pose')
        return path, times

    def ptp(self, q, xyz, orientation, table, opening):
        return self.motion('PTP', q, xyz, orientation, table, opening)

    def check_work_surface(self, trajectory, opening, cube, target, transit):
        q, times, v, a = trajectory
        curve = BPoly.from_derivatives(times, np.stack((q, v, a), axis=1))
        samples = np.union1d(times, np.linspace(0., times[-1], int(np.ceil(times[-1] / .04)) + 1))
        if self.attached:
            box = self.attached[0].object.primitive_poses[0]
            offset = np.array([box.position.x, box.position.y, box.position.z])
            r = box.orientation
            axes = Rotation.from_quat([r.x, r.y, r.z, r.w]).as_matrix()
        for joints in curve(samples):
            frames, _ = self.frames(joints, opening)
            tcp = frames['gripper_tcp']
            height = transit
            if np.linalg.norm(tcp[:2, 3] - cube[:2]) < .015:
                height = cube[2] - CUBE / 2
            elif np.linalg.norm(tcp[:2, 3] - target[:2]) < .015:
                height = target[2]
            if self.clearance(frames, height) < .005:
                raise ValueError('Insufficient table clearance')
            if self.attached:
                bottom = tcp[2, 3] + tcp[2, :3] @ offset - CUBE / 2 * np.abs(tcp[2, :3] @ axes).sum()
                if bottom < height - .0002:
                    raise ValueError('Insufficient cube clearance')

    def cartesian_trajectory(self, path, joint_speed, tcp_speed, table, opening, knot_times=None):
        q, times, v, a = super().cartesian_trajectory(path, joint_speed, tcp_speed, table, opening, knot_times)
        self.validate_motion((q, times, v, a), opening)
        return q, times, v, a

    def validate_motion(self, trajectory, opening):
        q, times, v, a = trajectory
        curve = BPoly.from_derivatives(times, np.stack((q, v, a), axis=1))
        if not self.validity.wait_for_service(timeout_sec=8.):
            raise RuntimeError('Unavailable service: check_state_validity')
        samples = curve(np.linspace(0., times[-1], int(np.ceil(times[-1] / .04)) + 1))
        with SingleThreadedExecutor() as executor:
            executor.add_node(self.client)
            for batch in batched(samples, 8):
                pending = [self.validity.call_async(GetStateValidity.Request(
                    group_name='arm', robot_state=self.state(joints, opening))) for joints in batch]
                deadline = time.monotonic() + 15.
                for future in pending:
                    executor.spin_until_future_complete(future, timeout_sec=max(0., deadline - time.monotonic()))
                    if not future.done():
                        raise RuntimeError('State validity check timed out')
                    if not future.result().valid:
                        raise ValueError('Smoothed motion is in collision')

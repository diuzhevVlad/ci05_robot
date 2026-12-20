from copy import deepcopy
import json
import math
import time
from itertools import batched
from typing import NamedTuple

import numpy as np
from scipy.interpolate import BPoly
from scipy.spatial.transform import Rotation

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rcl_interfaces.srv import GetParameters
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.msg import AttachedCollisionObject, PlanningSceneComponents, RobotState, CollisionObject, Constraints, JointConstraint, MotionPlanRequest, MotionSequenceItem, MoveItErrorCodes, OrientationConstraint, PositionConstraint
from moveit_msgs.srv import ApplyPlanningScene, GetMotionPlan, GetMotionSequence, GetPositionIK, GetStateValidity, GetPlanningScene
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive

from .surface import Surface, as_surface
from .planning import JOINTS, JOINT_SPEED, TCP_SPEED, Planner
from .detection import CUBE
from .table_camera import TABLE_SIZE, edge_clearances, table_bounds
from .controller_kinematics import ControllerKinematics


# FCL treats touching solids as a collision. Inset only the attached cube's
# support face by the existing tolerance of the full-size cube/plane check.
CUBE_CONTACT_TOLERANCE = .0002


class NativeJointMotion(NamedTuple):
    path: np.ndarray
    times: np.ndarray
    velocities: np.ndarray
    accelerations: np.ndarray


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
    plane = as_surface(z)
    axes = plane.axes(yaw)
    horizontal = Rotation.from_euler('z', yaw).as_matrix()[:2, :2]
    corners = np.array([[-1,-1], [-1,1], [1,-1], [1,1]]) * (TABLE_SIZE / 2) @ horizontal.T
    size = np.ptp(np.column_stack((corners, corners @ plane.slope)) @ axes[:, :2], axis=0)
    table.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[*size, .04])]
    top = np.array([x, y, plane.height([x, y])])
    table.primitive_poses = [pose_msg(top - .02 * plane.normal, axes)]
    return table


def update_scene(node, table, objects):
    scene = ApplyPlanningScene.Request()
    scene.scene.is_diff = scene.scene.robot_state.is_diff = True
    scene.scene.world.collision_objects = [table, *objects]
    if not call(node, ApplyPlanningScene, 'apply_planning_scene', scene).success:
        raise RuntimeError('Could not update the table')


def motion_request(state, tcp, motion, *, full_speed=True):
    pos = PositionConstraint(link_name='gripper_tcp', weight=1.)
    pos.header.frame_id = 'base_link'
    pos.constraint_region.primitives = [SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[.0002])]
    pos.constraint_region.primitive_poses = [tcp]
    rot = OrientationConstraint(header=pos.header, link_name=pos.link_name, orientation=tcp.orientation,
                                absolute_x_axis_tolerance=.001, absolute_y_axis_tolerance=.001,
                                absolute_z_axis_tolerance=.001, weight=1.)
    velocity, acceleration = (.30, .25) if motion == 'LIN' else (.60, .35)
    if full_speed:
        velocity = acceleration = 1.
    req = MotionPlanRequest(pipeline_id='pilz', planner_id=motion, group_name='arm', start_state=state,
                            num_planning_attempts=1, allowed_planning_time=5.,
                            max_velocity_scaling_factor=velocity, max_acceleration_scaling_factor=acceleration)
    req.goal_constraints = [Constraints(position_constraints=[pos], orientation_constraints=[rot])]
    return req


def plan_pose(node, state, tcp, motion, table, objects=(), *, full_speed=True):
    update_scene(node, table, objects)
    # Some Cartesian paths exceed Pilz joint limits at full planning speed.
    # A slower geometric seed still receives the same execution timing.
    attempts = (True, False) if full_speed and motion == 'LIN' else (full_speed,)
    for use_full_speed in attempts:
        req = motion_request(state, tcp, motion, full_speed=use_full_speed)
        response = call(node, GetMotionPlan, 'plan_kinematic_path',
                        GetMotionPlan.Request(motion_plan_request=req)).motion_plan_response
        if response.error_code.val != MoveItErrorCodes.FAILURE:
            break
    if response.error_code.val != 1:
        raise ValueError(f'{motion} planning failed: {response.error_code.val} {response.error_code.message}')
    return response.trajectory.joint_trajectory


def pose_msg(xyz, rotation):
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = xyz
    quat = Rotation.from_matrix(rotation).as_quat()
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = quat
    return pose


def blend_radius(before, corner, after):
    return min(.008, .35 * np.linalg.norm(corner - before), .35 * np.linalg.norm(after - corner))


def check_tabletop_travel(path, tcp_positions, requested_length):
    # Evaluate the angles the controller actually follows, including reversals.
    travel = np.abs(np.diff(path, axis=0)).sum(axis=0)
    axis = int(np.argmax(travel))
    if travel[axis] > np.pi:
        raise ValueError(f'{JOINTS[axis]} travels {np.rad2deg(travel[axis]):.1f} deg (limit 180 deg)')
    length = np.linalg.norm(np.diff(tcp_positions, axis=0), axis=1).sum()
    limit = 1.6 * requested_length + .06
    if length > limit:
        raise ValueError(f'TCP travels {length:.3f} m for {requested_length:.3f} m of waypoints '
                         f'(limit {limit:.3f} m)')


class PilzPlanner(Planner):
    def __init__(self, description, client, workspace):
        super().__init__(description)
        self.client = client
        self.validity = client.create_client(GetStateValidity, 'check_state_validity')
        if not workspace.is_file():
            raise ValueError('Teach the table footprint first: reset_cube --teach-footprint')
        self.workspace = json.loads(workspace.read_text())
        self.table_center, self.table_half_size, self.table_yaw, self.table_axes = table_bounds(self.workspace, tcp_projection=True)
        self.attached = []
        self.objects = []
        self.prefer_linear = False
        self.native_only = False
        self.continuous_turns = False
        self.controller_kinematics = None

    def load_execution_limits(self):
        names = ['limits.max_velocity', 'limits.max_acceleration', 'limits.max_step', 'command_rate',
                 'native_movej.max_joint_span_rad']
        params = call(self.client, GetParameters, '/iimt_ros2_driver/get_parameters',
                      GetParameters.Request(names=names)).values
        velocity, acceleration, step = (np.asarray(p.double_array_value) for p in params[:3])
        rate = params[3].double_value
        if (any(v.shape != (6,) or not np.isfinite(v).all() or (v <= 0).any()
                for v in (velocity, acceleration, step)) or not np.isfinite(rate) or rate <= 0):
            raise ValueError('Invalid arm driver limits for trajectory timing')
        self.execution_limits = np.minimum(velocity, step * rate), acceleration
        self.movej_max_span = params[4].double_value
        self.movej_max_wrist_span = self.movej_max_span

    def require_native_movel(self):
        self.native_only = True
        names = ['use_mock_hardware', 'robot_ip', 'port']
        params = call(self.client, GetParameters, '/iimt_ros2_driver/get_parameters',
                      GetParameters.Request(names=names)).values
        # Older drivers return an empty response for requests that include an undeclared parameter.
        wrist = call(self.client, GetParameters, '/iimt_ros2_driver/get_parameters',
                     GetParameters.Request(names=['native_movej.max_wrist_span_rad'])).values
        if wrist:
            self.movej_max_wrist_span = max(self.movej_max_span, wrist[0].double_value)
        if not params[0].bool_value:
            self.controller_kinematics = ControllerKinematics(params[1].string_value, params[2].integer_value)

    def check_footprint(self, xy, margin=0.):
        clearance = edge_clearances(xy, self.table_center, self.table_half_size, self.table_axes)
        if clearance.min() < margin:
            raise ValueError('TCP path exceeds the extended table footprint: '
                             f'base XY ({xy[0]:.3f}, {xy[1]:.3f}) m, '
                             f'edge clearance {clearance.min()*1000:.1f} mm, required {margin*1000:.1f} mm')

    def check_pose(self, q, frames, jac, table, tcp_margin=0.):
        self.check_footprint(frames['gripper_tcp'][:2, 3], tcp_margin)
        super().check_pose(q, frames, jac, table, tcp_margin)

    def placed_cube_center(self):
        query = GetPlanningScene.Request()
        query.components.components = PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        scene = call(self.client, GetPlanningScene, 'get_planning_scene', query).scene
        for obj in scene.world.collision_objects:
            if obj.id == 'ci05_episode_cube' and obj.header.frame_id == 'base_link' and obj.primitive_poses:
                # MoveIt may normalize the object pose and express primitives relative to it.
                p, r = obj.pose.position, obj.pose.orientation
                offset = obj.primitive_poses[0].position
                xyz = np.array([offset.x, offset.y, offset.z])
                quat = np.array([r.x, r.y, r.z, r.w])
                if np.linalg.norm(quat) > 0:
                    xyz = Rotation.from_quat(quat).apply(xyz)
                return xyz + [p.x, p.y, p.z]
        return None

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
        axes = Surface.from_workspace(self.workspace).axes(yaw)
        box_center = center + axes[:, 2] * (CUBE_CONTACT_TOLERANCE / 2)
        cube.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[CUBE, CUBE, CUBE - CUBE_CONTACT_TOLERANCE])]
        cube.primitive_poses = [pose_msg(tcp[:3, :3].T @ (box_center - tcp[:3, 3]), tcp[:3, :3].T @ axes)]
        fingers = [name for name in self.geometry if name.startswith(('gripper_left_', 'gripper_right_'))]
        self.attached = [AttachedCollisionObject(link_name='gripper_tcp', object=cube, touch_links=fingers)]

    def place(self, center, yaw):
        cube = deepcopy(self.attached[0].object)
        cube.primitives[0].dimensions = [CUBE] * 3
        cube.header.frame_id = 'base_link'
        cube.primitive_poses = [pose_msg(center, Surface.from_workspace(self.workspace).axes(yaw))]
        self.objects = [cube]
        self.attached = []

    def motion(self, kind, q, xyz, orientation, table, opening):
        tcp = self.frames(q)[0]['gripper_tcp']
        if np.linalg.norm(xyz - tcp[:3, 3]) < .0001 and np.linalg.norm(orientation - tcp[:3, :3]) < .0001:
            return np.array([q]), np.array([0.])
        support = table_box(*self.table_center, table, self.table_yaw)
        plan = plan_pose(self.client, self.state(q, opening), pose_msg(xyz, orientation), kind, support, self.objects)
        return self.checked_path(plan, q, xyz, orientation, table, opening)

    def checked_path(self, plan, q, xyz, orientation, table, opening, requested_length=None):
        path = np.array([pt.positions for pt in plan.points])[:, [plan.joint_names.index(n) for n in JOINTS]]
        if np.max(abs(path[0] - q)) > .0002:
            raise ValueError('Unexpected Pilz start')
        end = self.frames(path[-1])[0]['gripper_tcp']
        if (np.linalg.norm(end[:3, 3] - xyz) > .0005 or
                Rotation.from_matrix(end[:3, :3] @ orientation.T).magnitude() > .003):
            raise ValueError('Unexpected Pilz endpoint')
        positions = []
        for joints in path:
            frames, jac = self.frames(joints, opening)
            self.check_pose(joints, frames, jac, table)
            positions.append(frames['gripper_tcp'][:3, 3])
        if requested_length is None:
            requested_length = np.linalg.norm(xyz - positions[0])
        check_tabletop_travel(path, positions, requested_length)
        times = np.array([pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9 for pt in plan.points])
        return path, times

    def timed_motion(self, kind, q, xyz, orientation, table, opening):
        path, times = self.motion(kind, q, xyz, orientation, table, opening)
        return self.cartesian_trajectory(path, JOINT_SPEED, TCP_SPEED, table, opening, times)

    def line(self, q, xyz, orientation, table, opening):
        if self.native_only and self.controller_kinematics is not None:
            return self.controller_line(q, xyz, orientation, table, opening)
        return self.timed_motion('LIN', q, xyz, orientation, table, opening)

    def controller_line(self, q, xyz, orientation, table, opening):
        update_scene(self.client, table_box(*self.table_center, table, self.table_yaw), self.objects)
        start = self.frames(q, opening)[0]['gripper_tcp']
        if np.linalg.norm(start[:3, 3] - xyz) < .0001 and np.linalg.norm(start[:3, :3] - orientation) < .0001:
            return self.cartesian_trajectory(np.array([q]), JOINT_SPEED, TCP_SPEED, table, opening)
        target = self.endpoint_ik(q, xyz, orientation, opening)
        path = self.controller_kinematics.line(q, target)
        positions = []
        for sample in path:
            frames, jac = self.frames(sample, opening)
            self.check_pose(sample, frames, jac, table)
            positions.append(frames['gripper_tcp'][:3, 3])
        endpoint = frames['gripper_tcp']
        if (np.linalg.norm(positions[-1] - xyz) > .001 or
                Rotation.from_matrix(endpoint[:3, :3] @ orientation.T).magnitude() > .006):
            raise ValueError('Controller MoveL misses the requested tool pose')
        check_tabletop_travel(path, positions, np.linalg.norm(xyz - positions[0]))
        # Uniform controller path fractions give the SDK an equivalent joint reference.
        times = np.linspace(0., max(.1, np.linalg.norm(xyz - positions[0]) / TCP_SPEED), len(path))
        return self.cartesian_trajectory(path, JOINT_SPEED, TCP_SPEED, table, opening, times)

    def endpoint_ik(self, q, xyz, orientation, opening):
        request = GetPositionIK.Request()
        ik = request.ik_request
        ik.group_name = 'arm'
        ik.ik_link_name = 'gripper_tcp'
        ik.robot_state = self.state(q, opening)
        ik.avoid_collisions = True
        ik.timeout.nanosec = 200_000_000
        ik.pose_stamped = PoseStamped(pose=pose_msg(xyz, orientation))
        ik.pose_stamped.header.frame_id = 'base_link'
        result = call(self.client, GetPositionIK, 'compute_ik', request)
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise ValueError(f'No collision-free endpoint IK ({result.error_code.val})')
        joints = result.solution.joint_state
        return np.array([joints.position[joints.name.index(name)] for name in JOINTS])

    def native_movej_span(self, start, target):
        if np.all(np.abs(target[:-1] - start[:-1]) <= 1e-8):
            return self.movej_max_wrist_span
        return self.movej_max_span

    def native_joint_line(self, q, target, table, opening):
        span = np.max(abs(target - q))
        limit = self.native_movej_span(q, target)
        if not np.isfinite(limit) or limit <= 0.:
            raise ValueError('Invalid native MoveJ span')
        if self.continuous_turns and span > 0.:
            if span > np.pi / 2:
                raise ValueError('Continuous turn exceeds 90 degrees')
            # One rest-to-rest quintic along the same joint line. Peak normalized
            # slope is 1.875. Extra knots tighten the Bernstein speed bounds.
            t = np.linspace(0., 1., max(16, math.ceil(2 * span / limit)) + 1)
            progress = t**3 * (10. - 15. * t + 6. * t**2)
            path = q + progress[:, None] * (target - q)
            return (NativeJointMotion(*self.cartesian_trajectory(
                path, JOINT_SPEED, TCP_SPEED, table, opening, t)),)
        stops = np.linspace(q, target, int(np.ceil(span / limit)) + 1)
        return tuple(NativeJointMotion(*self.cartesian_trajectory(
            np.array([before, after]), JOINT_SPEED, TCP_SPEED, table, opening, np.array([0., 1.])))
            for before, after in zip(stops, stops[1:]))

    def wrist_roll(self, q, angle, table, opening):
        if abs(angle - q[-1]) <= .003:
            return ()
        if not self.lower[-1] < angle < self.upper[-1]:
            raise ValueError('Wrist roll exceeds joint6 limits')
        target = q.copy()
        target[-1] = angle
        update_scene(self.client, table_box(*self.table_center, table, self.table_yaw), self.objects)
        return self.native_joint_line(q, target, table, opening)

    def native_turn(self, q, orientation, table, opening, *, max_span=.6):
        frames, jac = self.frames(q, opening)
        start = frames['gripper_tcp']
        turn = Rotation.from_matrix(orientation @ start[:3, :3].T).as_rotvec()
        if np.linalg.norm(turn) <= .015:
            return ()
        # Use the known wrist axis for a pure roll instead of asking IK to choose a branch.
        wrist_axis = jac[3:, -1]
        roll = turn @ wrist_axis
        wrist_angle = q[-1] + roll
        if np.linalg.norm(turn - roll * wrist_axis) <= .001 and self.lower[-1] < wrist_angle < self.upper[-1]:
            wrist = q.copy()
            wrist[-1] = wrist_angle
            end = self.frames(wrist, opening)[0]['gripper_tcp']
            if np.linalg.norm(end[:3, 3] - start[:3, 3]) <= .0002 and abs(roll) <= max_span:
                return self.wrist_roll(q, wrist_angle, table, opening)
        update_scene(self.client, table_box(*self.table_center, table, self.table_yaw), self.objects)
        target = self.endpoint_ik(q, start[:3, 3], orientation, opening)
        if not .001 < np.max(abs(target - q)) <= max_span:
            raise ValueError('No short native joint turn to the required tool orientation')
        return self.native_joint_line(q, target, table, opening)

    def sequence_result(self, request, q, goal, orientation, table, opening, length):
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
        return self.checked_path(plan, q, goal, orientation, table, opening, length)

    def route(self, q, steps, table, opening, home=None):
        """Plan one continuous arm motion. Only the final waypoint may be a joint goal."""
        try:
            return self._route(q, steps, table, opening, home, linear=False)
        except ValueError as error:
            if not any(kind == 'PTP' for kind, _ in steps):
                raise
            self.client.get_logger().warning(f'PTP sequence rejected: {error}. Trying LIN through the same waypoints.')
        return self._route(q, steps, table, opening, home, linear=True)

    def _route(self, q, steps, table, opening, home, linear):
        start = self.frames(q)[0]['gripper_tcp']
        poses = [start]
        kinds = []
        for i, (kind, pose) in enumerate(steps):
            joint_goal = home is not None and i == len(steps) - 1
            if not joint_goal and np.allclose(pose, poses[-1], atol=1e-5):
                continue
            poses.append(pose)
            kinds.append('LIN' if linear else kind)
        if not kinds:
            return np.array([q]), None
        req = GetMotionSequence.Request()
        for i, kind in enumerate(kinds, 1):
            pose = poses[i]
            state = self.state(q, opening) if i == 1 else RobotState()
            item = motion_request(state, pose_msg(pose[:3, 3], pose[:3, :3]), kind)
            radius = 0.
            if i < len(kinds):
                radius = blend_radius(poses[i-1][:3, 3], pose[:3, 3], poses[i+1][:3, 3])
            elif home is not None and not linear:
                item.goal_constraints = [Constraints(joint_constraints=[
                    JointConstraint(joint_name=name, position=float(value), tolerance_above=.0001,
                                    tolerance_below=.0001, weight=1.) for name, value in zip(JOINTS, home)])]
            req.request.items.append(MotionSequenceItem(req=item, blend_radius=radius))
        update_scene(self.client, table_box(*self.table_center, table, self.table_yaw), self.objects)
        length = sum(np.linalg.norm(b[:3, 3] - a[:3, 3]) for a, b in zip(poses, poses[1:]))
        path, times = self.sequence_result(req, q, pose[:3, 3], pose[:3, :3], table, opening, length)
        if home is not None and np.max(abs(path[-1] - home)) > .0002:
            raise ValueError('Unexpected return joint pose')
        return path, times

    def ptp(self, q, xyz, orientation, table, opening):
        if self.native_only is True:
            return self.line(q, xyz, orientation, table, opening)
        if self.prefer_linear:
            try:
                return self.line(q, xyz, orientation, table, opening)
            except ValueError as error:
                self.client.get_logger().info(f'LIN rejected: {error}. Trying PTP to the same pose.')
            return self.timed_motion('PTP', q, xyz, orientation, table, opening)
        try:
            return self.timed_motion('PTP', q, xyz, orientation, table, opening)
        except ValueError as error:
            self.client.get_logger().warning(f'PTP rejected: {error}. Trying LIN to the same pose.')
        return self.line(q, xyz, orientation, table, opening)

    def check_carry_start(self, q, opening):
        request = GetStateValidity.Request(group_name='arm', robot_state=self.state(q, opening))
        result = call(self.client, GetStateValidity, 'check_state_validity', request)
        if not result.valid:
            pairs = sorted({f'{c.contact_body_1} / {c.contact_body_2}' for c in result.contacts})
            raise RuntimeError('Invalid carry start after grasp: ' + (', '.join(pairs) or 'no contacts reported'))

    def check_work_surface(self, trajectory, opening, plane):
        q, times, v, a = trajectory
        curve = BPoly.from_derivatives(times, np.stack((q, v, a), axis=1))
        samples = np.union1d(times, np.linspace(0., times[-1], int(np.ceil(times[-1] / .04)) + 1))
        if self.attached:
            box = self.attached[0].object.primitive_poses[0]
            offset = np.array([box.position.x, box.position.y, box.position.z])
            r = box.orientation
            axes = Rotation.from_quat([r.x, r.y, r.z, r.w]).as_matrix()
            # Recover the physical center for the full-size swept cube.
            offset -= axes[:, 2] * (CUBE_CONTACT_TOLERANCE / 2)
        for joints in curve(samples):
            frames, _ = self.frames(joints, opening)
            tcp = frames['gripper_tcp']
            if self.clearance(frames, plane) < .005:
                raise ValueError('Insufficient table clearance')
            if self.attached:
                center = tcp[:3, 3] + tcp[:3, :3] @ offset
                extent = CUBE / 2 * np.abs(plane.normal @ tcp[:3, :3] @ axes).sum()
                if plane.distance(center) - extent < -CUBE_CONTACT_TOLERANCE:
                    raise ValueError('Insufficient cube clearance')

    def cartesian_trajectory(self, path, joint_speed, tcp_speed, table, opening, knot_times=None, *, neutral_carry=False):
        q, times, v, a = super().cartesian_trajectory(path, joint_speed, tcp_speed, table, opening, knot_times,
                                                    neutral_carry=neutral_carry)
        self.validate_motion((q, times, v, a), opening)
        return q, times, v, a

    def validate_motion(self, trajectory, opening):
        q, times, v, a = trajectory
        curve = BPoly.from_derivatives(times, np.stack((q, v, a), axis=1))
        if not self.validity.wait_for_service(timeout_sec=8.):
            raise RuntimeError('Unavailable service: check_state_validity')
        sample_times = np.linspace(0., times[-1], int(np.ceil(times[-1] / .04)) + 1)
        if self.native_only is True:
            sample_times = np.union1d(sample_times, times)
        with SingleThreadedExecutor() as executor:
            executor.add_node(self.client)
            for batch in batched(sample_times, 8):
                pending = [self.validity.call_async(GetStateValidity.Request(
                    group_name='arm', robot_state=self.state(joints, opening))) for joints in curve(list(batch))]
                deadline = time.monotonic() + 15.
                for stamp, future in zip(batch, pending):
                    executor.spin_until_future_complete(future, timeout_sec=max(0., deadline - time.monotonic()))
                    if not future.done():
                        raise RuntimeError('State validity check timed out')
                    result = future.result()
                    if not result.valid:
                        pairs = sorted({f'{c.contact_body_1} / {c.contact_body_2}' for c in result.contacts})
                        detail = ', '.join(pairs) or 'no contact pair reported'
                        raise ValueError(f'MoveIt rejected smoothed motion at t={stamp:.3f}s: {detail}')

"""Project a VLA TCP delta onto the calibrated tabletop before controller dispatch."""
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Vector3Stamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .surface import Surface
from .motion_limits import MAX_TCP_SPEED, SERVO_ANGULAR_SPEED, TRAINING_HZ
from .planning import Planner
from .table_camera import edge_clearances


def components(pose):
    p, q = pose.position, pose.orientation
    point = np.array([p.x, p.y, p.z])
    quat = np.array([q.x, q.y, q.z, q.w])
    if not np.isfinite(point).all() or not np.isfinite(quat).all() or abs(np.linalg.norm(quat) - 1) > 1e-4:
        raise ValueError('Expected finite translation and a unit quaternion')
    return point, Rotation.from_quat(quat)


def gripper_envelope(description):
    """Convex hull of the gripper's collision meshes over all jaw openings, in TCP axes."""
    planner = Planner(description)
    points = []
    for opening in np.linspace(0., 1., 41):
        frames, _ = planner.frames(np.zeros(6), opening)
        tcp_inverse = np.linalg.inv(frames['gripper_tcp'])
        for name, vertices in planner.geometry.items():
            if name.startswith('gripper_'):
                pose = tcp_inverse @ frames[name]
                points.append(vertices @ pose[:3, :3].T + pose[:3, 3])
    vertices = np.concatenate(points)
    hull = vertices[ConvexHull(vertices).vertices]
    # Pad the sampled opening sweep by half a millimetre in each tool axis.
    padding = .0005 * np.array(np.meshgrid(*[[-1., 1.]] * 3)).reshape(3, -1).T
    expanded = (hull[:, None, :] + padding).reshape(-1, 3)
    return expanded[ConvexHull(expanded).vertices]


class TableGuard:
    def __init__(self, workspace, margin, tool_envelope=()):
        if len(workspace) != 8 or not np.isfinite(workspace).all():
            raise ValueError('ServoL needs calibrated table center, half sizes, yaw, height at center and XY slopes')
        self.center, self.half = np.array(workspace[:2]), np.array(workspace[2:4])
        yaw = workspace[4]
        self.surface = Surface(self.center, workspace[5], workspace[6:])
        c, s = np.cos(yaw), np.sin(yaw)
        self.axes = np.array([[c, s], [-s, c]])
        if not np.isfinite(margin) or margin <= 0 or np.any(self.half <= margin):
            raise ValueError('ServoL margin must be positive and smaller than the table half sizes')
        self.margin = margin
        tool = np.asarray(tool_envelope, dtype=float).reshape(-1, 3)
        self.tool = np.vstack((np.zeros((1, 3)), tool[np.any(tool != 0., axis=1)]))
        if not np.isfinite(self.tool).all():
            raise ValueError('Invalid ServoL gripper envelope')

    def tool_height_offset(self, orientation):
        return (self.tool @ orientation.inv().apply(self.surface.normal)).min()

    def minimum_tcp_z(self, xy, orientation):
        clearance = self.margin - self.tool_height_offset(orientation)
        return self.surface.height(xy) + clearance / self.surface.normal[2]

    def target(self, measured, delta, reference=None):
        point, quaternion, _ = self.project(measured, delta, reference)
        return point, quaternion

    def project(self, measured, delta, reference=None):
        """Return the guarded target and the upward correction after lead and XY limits."""
        start, orientation = components(measured)
        local, rotation = components(delta)
        if np.min(edge_clearances(start[:2], self.center, self.half, self.axes)) < 0:
            raise ValueError('Measured TCP is outside calibrated workspace')
        if self.surface.distance(start) + self.tool_height_offset(orientation) < 0.:
            raise ValueError('Measured gripper reaches below the calibrated table')
        origin, axes = components(reference) if reference is not None else (start, orientation)
        end = origin + axes.apply(local)
        goal_rotation = axes * rotation
        if not np.isfinite(end).all():
            raise ValueError('Invalid ServoL target')
        # Limit accumulated lead to one policy interval at the Cartesian speed caps.
        lead = end - start
        distance = np.linalg.norm(lead)
        if distance > MAX_TCP_SPEED / TRAINING_HZ:
            end = start + lead * (MAX_TCP_SPEED / TRAINING_HZ / distance)
        angular_lead = (orientation.inv() * goal_rotation).as_rotvec()
        angle = np.linalg.norm(angular_lead)
        if angle > SERVO_ANGULAR_SPEED / TRAINING_HZ:
            goal_rotation = orientation * Rotation.from_rotvec(angular_lead * (SERVO_ANGULAR_SPEED / TRAINING_HZ / angle))
        xy = self.axes @ (end[:2] - self.center)
        bound = self.half - self.margin
        end[:2] = self.center + self.axes.T @ np.clip(xy, -bound, bound)
        before_z = end[2]
        end[2] = max(end[2], self.minimum_tcp_z(end[:2], goal_rotation))
        if len(self.tool) > 1 and np.linalg.norm(end - start) > MAX_TCP_SPEED / TRAINING_HZ + 1e-9:
            raise ValueError('Safe gripper clearance exceeds the ServoL lead limit')
        return end, goal_rotation.as_quat(), float(end[2] - before_z)


class ServoSafety(Node):
    def __init__(self):
        super().__init__('servol_safety')
        self.guard = TableGuard(self.declare_parameter('workspace', [0.] * 8).value,
                                self.declare_parameter('margin_m', .005).value,
                                self.declare_parameter('tool_envelope', [0.] * 3).value)
        self.corrections = self.create_publisher(Vector3Stamped, '/servol_safety/table_correction', 10)
        self.poses = deque(maxlen=64)
        self.last_command = -1
        self.accepted = None
        self.create_subscription(PoseStamped, '/iimt_ros2_driver/servol_accepted', self.acknowledge, 1)
        self.create_subscription(PoseStamped, '/iimt_ros2_driver/servol_tcp', self.feedback, qos_profile_sensor_data)
        self.pub = self.create_publisher(PoseStamped, '/iimt_ros2_driver/servol_target', 1)
        self.create_subscription(PoseStamped, '/vla/tcp_delta', self.command, 1)

    def feedback(self, msg):
        if msg.header.frame_id == 'base_link':
            self.poses.append((Time.from_msg(msg.header.stamp).nanoseconds, msg.pose))

    def acknowledge(self, msg):
        if msg.header.frame_id == 'base_link':
            self.accepted = msg

    def command(self, msg):
        try:
            stamp = Time.from_msg(msg.header.stamp).nanoseconds
            age = self.get_clock().now().nanoseconds - stamp
            hold = msg.header.frame_id == 'gripper_tcp_hold'
            if (not hold and msg.header.frame_id != 'gripper_tcp') or stamp <= self.last_command or not 0 <= age <= 150_000_000:
                raise ValueError('Invalid, expired or repeated TCP delta header')
            measured = next((p for t, p in reversed(self.poses) if 0 <= stamp - t <= 150_000_000), None)
            if measured is None:
                raise ValueError('Missing fresh TCP at decision time')
            reference = None
            if self.accepted is not None:
                accepted_stamp = Time.from_msg(self.accepted.header.stamp).nanoseconds
                if accepted_stamp == self.last_command and 0 < stamp - accepted_stamp <= 150_000_000:
                    reference = self.accepted.pose
            if hold:
                delta, rotation = components(msg.pose)
                if reference is None or np.any(delta) or rotation.magnitude() != 0.:
                    raise ValueError('ServoL hold needs a recent accepted target and a zero delta')
            point, quat, raise_m = self.guard.project(measured, msg.pose, reference)
            if hold:
                target_point, target_rotation = components(reference)
                angle = (target_rotation.inv() * Rotation.from_quat(quat)).magnitude()
                if np.linalg.norm(point - target_point) > 1e-9 or angle > 1e-9:
                    raise ValueError('Accepted target no longer passes the ServoL hold check')
        except ValueError as error:
            self.get_logger().warning(str(error), throttle_duration_sec=1.)
            return
        target = PoseStamped()
        target.header.frame_id = 'base_link'
        target.header.stamp = msg.header.stamp
        if hold:
            target.pose = reference
        else:
            target.pose.position.x, target.pose.position.y, target.pose.position.z = point.tolist()
            q = target.pose.orientation
            q.x, q.y, q.z, q.w = quat.tolist()
        self.pub.publish(target)
        self.last_command = stamp
        if not hold and self.corrections.get_subscription_count():
            correction = Vector3Stamped(header=target.header)
            correction.vector.z = raise_m
            self.corrections.publish(correction)


def main():
    with rclpy.init():
        node = ServoSafety()
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
            pass
        finally:
            node.destroy_node()

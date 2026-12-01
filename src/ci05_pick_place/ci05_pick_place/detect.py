from collections import deque
import json
import math

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped, PoseStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener

from .surface import Surface
from .table_camera import DEPTH, INFO, RGB, cube_search_region, depth_millimetres, table_bounds, workspace_file
from .detection import CUBE, POSE_WINDOW, approach_center, find_cube, find_target, stable_pose, white_target_center


class Vision(Node):
    def __init__(self):
        super().__init__('ci05_vision')
        self.bridge = CvBridge()
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.info = None
        self.workspace_path = workspace_file()
        self.workspace_stamp = None
        self.on_table = None
        self.table = None
        self.create_subscription(CameraInfo, INFO,
                                 self.set_info, qos_profile_sensor_data)
        self.images = [Subscriber(self, Image, topic, qos_profile=qos_profile_sensor_data)
                       for topic in (RGB, DEPTH)]
        self.sync = ApproximateTimeSynchronizer(self.images, queue_size=5, slop=.015)
        self.colors = deque(maxlen=8)
        self.images[0].registerCallback(lambda rgb: self.colors.append((rgb, None)))
        self.pending = deque(maxlen=8)
        self.sync.registerCallback(lambda rgb, depth: self.pending.append((rgb, depth)))
        self.history = {name: deque(maxlen=POSE_WINDOW) for name in ('cube', 'target')}
        self.poses = {name: self.create_publisher(PoseStamped, '~/' + name, 1) for name in self.history}
        self.center_pub = self.create_publisher(PointStamped, '~/approach_center', 1)
        self.target_center_pub = self.create_publisher(PointStamped, '~/target_center', 1)
        self.last_stamp = None
        self.create_timer(.04, self.process)

    def set_info(self, info):
        self.info = info

    def latest_frame(self, queue):
        # Wrist feedback can arrive just after the image. Keep a short queue for TF.
        for rgb, depth in reversed(queue):
            stamp = Time.from_msg(rgb.header.stamp)
            try:
                tf = self.tf.lookup_transform('base_link', rgb.header.frame_id, stamp).transform
                break
            except TransformException:
                continue
        else:
            return None
        while queue and Time.from_msg(queue[0][0].header.stamp) <= stamp:
            queue.popleft()
        if self.info.header.frame_id != rgb.header.frame_id:
            return None
        q = tf.rotation
        axis = np.array([q.x, q.y, q.z])
        norm = np.linalg.norm(axis)
        rotation = cv2.Rodrigues(axis * (2 * math.atan2(norm, q.w) / norm))[0] if norm else np.eye(3)
        t = tf.translation
        camera = (np.asarray(self.info.k).reshape(3, 3), np.asarray(self.info.d), rotation, np.array([t.x, t.y, t.z]))
        return rgb, depth, camera

    def publish_point(self, pub, stamp, center):
        if center is not None:
            msg = PointStamped()
            msg.header.frame_id, msg.header.stamp = 'base_link', stamp
            msg.point.x, msg.point.y, msg.point.z = map(float, center)
            pub.publish(msg)

    def process(self):
        if self.info is None:
            return
        try:
            modified = self.workspace_path.stat().st_mtime_ns
        except FileNotFoundError:
            modified = None
        if modified != self.workspace_stamp:
            self.on_table = None
            self.table = None
            if modified is not None:
                workspace = json.loads(self.workspace_path.read_text())
                if 'table_plane' in workspace:
                    self.table = (Surface.from_workspace(workspace), table_bounds(workspace))
                    self.on_table = cube_search_region(workspace, CUBE)
            for history in self.history.values():
                history.clear()
            self.workspace_stamp = modified
        color = self.latest_frame(self.colors) if self.table is not None else None
        if color is not None:
            rgb, _, camera = color
            bgr = self.bridge.imgmsg_to_cv2(rgb, 'bgr8')
            self.publish_point(self.target_center_pub, rgb.header.stamp, white_target_center(bgr, *camera, *self.table))
        pair = self.latest_frame(self.pending)
        if pair is None:
            return
        rgb, depth, camera = pair
        stamp = Time.from_msg(rgb.header.stamp)
        if self.last_stamp is not None and (stamp - self.last_stamp).nanoseconds > 1_000_000_000:
            for history in self.history.values():
                history.clear()
        self.last_stamp = stamp
        if (rgb.header.frame_id != depth.header.frame_id
                or (rgb.width, rgb.height) != (depth.width, depth.height) or depth.encoding not in ('16UC1', '32FC1')):
            self.get_logger().warning('Expected 32FC1 (m) or 16UC1 (mm) depth aligned to wrist RGB', throttle_duration_sec=5.)
            return
        args = (self.bridge.imgmsg_to_cv2(rgb, 'bgr8'), depth_millimetres(depth, self.bridge), *camera)
        self.publish_point(self.center_pub, rgb.header.stamp, approach_center(*args, on_table=self.on_table))
        for name, detect in [('cube', find_cube), ('target', find_target)]:
            sample = detect(*args, surface=self.table[0] if self.table else None)
            history = self.history[name]
            history.append(sample)
            if sample is not None and len(history) == history.maxlen:
                visible = [s for s in history if s is not None]
                pose = stable_pose(visible) if len(visible) >= 6 else None
                if pose is not None:
                    self.publish_pose(name, rgb.header.stamp, *pose)

    def publish_pose(self, name, stamp, center, yaw):
        msg = PoseStamped()
        msg.header.frame_id, msg.header.stamp = 'base_link', stamp
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, center)
        msg.pose.orientation.z, msg.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.poses[name].publish(msg)


def main():
    with rclpy.init():
        node = Vision()
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
            pass
        finally:
            node.destroy_node()

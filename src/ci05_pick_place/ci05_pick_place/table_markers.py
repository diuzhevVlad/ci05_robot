"""Display the planner's calibrated XY footprint and measured TCP projection."""
import json

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .surface import Surface
from .table_camera import edge_clearances, table_bounds, workspace_file


def markers(workspace, xy, stamp):
    outline, dot, limit = Marker(), Marker(), Marker()
    for index, marker in enumerate((outline, dot, limit)):
        marker.header.frame_id = 'base_link'
        marker.header.stamp = stamp
        marker.ns, marker.id = 'table', index
        marker.pose.orientation.w = 1.
        marker.action = Marker.DELETE
    if workspace is not None:
        center, half, _, axes = table_bounds(workspace)
        _, tcp_half, _, _ = table_bounds(workspace, tcp_projection=True)
        surface = Surface.from_workspace(workspace)
        outline.color.b, outline.color.g, outline.color.a = 1., .8, 1.
        limit.color.r, limit.color.g, limit.color.a = 1., .65, 1.
        for line, size in ((outline, half), (limit, tcp_half)):
            line.type, line.action = Marker.LINE_STRIP, Marker.ADD
            line.scale.x = .006
            for corner in ((-1,-1), (1,-1), (1,1), (-1,1), (-1,-1)):
                x, y = center + axes.T @ (corner * size)
                height = surface.height([x, y])
                line.points.append(Point(x=float(x), y=float(y), z=height))
        if xy is not None:
            dot.type, dot.action = Marker.SPHERE, Marker.ADD
            dot.scale.x = dot.scale.y = dot.scale.z = .025
            dot.pose.position = Point(x=float(xy[0]), y=float(xy[1]), z=surface.height(xy))
            inside = np.all(edge_clearances(xy, center, tcp_half, axes) >= 0.)
            dot.color.r, dot.color.g, dot.color.a = float(not inside), float(inside), 1.
    return MarkerArray(markers=[outline, dot, limit])


class TableMarkers(Node):
    def __init__(self):
        super().__init__('ci05_workspace')
        self.path = workspace_file()
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.pub = self.create_publisher(MarkerArray, '~/markers', 1)
        self.create_timer(.2, self.publish_markers)

    def publish_markers(self):
        xy = None
        now = self.get_clock().now()
        try:
            pose = self.tf.lookup_transform('base_link', 'gripper_tcp', Time())
            if 0 <= (now - Time.from_msg(pose.header.stamp)).nanoseconds < 500_000_000:
                xy = np.array([pose.transform.translation.x, pose.transform.translation.y])
        except TransformException:
            pass
        try:
            msg = markers(json.loads(self.path.read_text()), xy, now.to_msg())
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.get_logger().warning(f'Table calibration unavailable: {error}', throttle_duration_sec=10.)
            msg = markers(None, None, now.to_msg())
        self.pub.publish(msg)


def main():
    with rclpy.init():
        node = TableMarkers()
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
            pass
        finally:
            node.destroy_node()

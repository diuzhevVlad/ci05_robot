"""One-shot table calibration in base_link."""
import math
import os
from pathlib import Path
import time

import cv2
from cv_bridge import CvBridge
import numpy as np
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener

from .surface import Surface

TABLE_SIZE = np.array([1.22, .62])  # metres along the long and short edges
RGB = '/zed/left/image_rect_color'
DEPTH = '/zed/depth/image'
INFO = '/zed/left/camera_info'


def depth_millimetres(image, bridge):
    if image.encoding == '16UC1':
        return bridge.imgmsg_to_cv2(image, 'passthrough')
    if image.encoding != '32FC1':
        raise ValueError(f'Unsupported aligned depth encoding: {image.encoding}')
    meters = bridge.imgmsg_to_cv2(image, 'passthrough')
    return np.where(np.isfinite(meters) & (meters > 0), meters, 0.) * 1000.


def workspace_file():
    config = Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config')
    return config / 'ci05_pick_place' / 'workspace.json'


def table_bounds(workspace, *, tcp_projection=False):
    """Calibrated rectangle in base XY, optionally extended for TCP motion."""
    if {'center', 'yaw'} <= workspace.keys():
        center = np.asarray(workspace['center'])
        half_size = TABLE_SIZE / 2
        yaw = workspace['yaw']
    elif {'low', 'high'} <= workspace.keys():
        center = (np.asarray(workspace['low']) + workspace['high']) / 2
        half_size = (np.asarray(workspace['high']) - workspace['low']) / 2
        yaw = 0.
    else:
        raise ValueError('Teach the table footprint first: reset_cube --teach-footprint')
    c, s = math.cos(yaw), math.sin(yaw)
    axes = np.array([[c, s], [-s, c]])
    if tcp_projection:
        half_size = half_size + .050  # 50 mm outside each physical table edge
    return center, half_size, yaw, axes


def base_edge_retreat(xy, center, half_size, axes):
    # The closest face to the base origin, in calibrated table coordinates.
    base = axes @ -center
    axis = np.argmax(np.abs(base) - half_size)
    normal = axes[axis] * (1. if base[axis] >= 0 else -1.)
    clearance = half_size[axis] - normal @ (xy - center)
    return normal, max(0., clearance - .05)


def edge_clearances(xy, center, half_size, axes):
    """Signed clearance to the nearer edge along each table axis, in metres."""
    return half_size - np.abs(axes @ (xy - center))


def cube_search_region(workspace, cube_size):
    surface = Surface.from_workspace(workspace)
    center, half_size, _, axes = table_bounds(workspace)
    def contains(point):
        # The coarse estimate uses wrist depth and may see a side face.
        within_xy = np.all(edge_clearances(point[:2], center, half_size, axes) >= 0.)
        return within_xy and abs(point[2] - (surface.height(point[:2]) + cube_size / 2)) <= .06
    return contains


def table_workspace(depth, k, distortion, rot, origin, target, yaw, size):
    # Each side of the square either continues onto the tabletop or faces
    # over its edge. Probe just beyond the 106 mm cutout at table height.
    axes = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
    along, across = np.meshgrid(np.linspace(.065, .12, 12), np.linspace(-.03, .03, 11))
    inward = []
    for axis, transverse in ((axes[0], axes[1]), (axes[1], axes[0])):
        scores = []
        for sign in (1, -1):
            xy = target[:2] + sign * along.reshape(-1, 1) * axis + across.reshape(-1, 1) * transverse
            world = np.column_stack((xy, np.full(len(xy), target[2])))
            camera = (world - origin) @ rot
            pixels, _ = cv2.projectPoints(camera, np.zeros(3), np.zeros(3), k, distortion)
            x, y = np.rint(pixels.reshape(-1, 2)).astype(int).T
            visible = (camera[:, 2] > 0) & (x >= 0) & (x < depth.shape[1]) & (y >= 0) & (y < depth.shape[0])
            if visible.sum() < len(x) / 2:
                raise ValueError('Keep the target and both table edges in view')
            measured = depth[y[visible], x[visible]] * .001
            scores.append(np.mean((measured > 0) & (abs(measured - camera[visible, 2]) < .025)))
        if max(scores) < .5 or abs(scores[0] - scores[1]) < .3:
            raise ValueError('Cannot distinguish the table edges around the target')
        inward.append(axis if scores[0] > scores[1] else -axis)

    long, short = inward
    # From the far-left corner the short edge runs clockwise from the long edge.
    if long[0] * short[1] - long[1] * short[0] > 0:
        long, short = short, long
    center = target[:2] + (size[0]/2 - .053) * long + (size[1]/2 - .053) * short
    return dict(center=center.tolist(), yaw=math.atan2(long[1], long[0]))


def transform_matrix(transform):
    q, t = transform.rotation, transform.translation
    axis = np.array([q.x, q.y, q.z])
    norm = np.linalg.norm(axis)
    pose = np.eye(4)
    if norm:
        pose[:3, :3] = cv2.Rodrigues(axis * (2 * math.atan2(norm, q.w) / norm))[0]
    pose[:3, 3] = [t.x, t.y, t.z]
    return pose


class TableCamera:
    def __init__(self, node, image_topic=DEPTH):
        self.node = node
        self.bridge = CvBridge()
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, node)
        for kind, topic in ((CameraInfo, INFO), (Image, image_topic)):
            node.subscribe(kind, topic, qos_profile_sensor_data)

    def frame(self, topic, after):
        return self.stamped_frame(topic, after)[1:]

    def stamped_frame(self, topic, after):
        info = self.node.sample(INFO)
        deadline = time.monotonic() + 4
        while True:
            image = self.node.sample(topic, after)
            if (image.width, image.height, image.header.frame_id) != (info.width, info.height, info.header.frame_id):
                raise ValueError('Image and color camera calibration do not match')
            stamp = Time.from_msg(image.header.stamp)
            try:
                transform = self.tf.lookup_transform('base_link', image.header.frame_id, stamp,
                                                     timeout=Duration(seconds=.25)).transform
                break
            except TransformException as error:
                if time.monotonic() >= deadline:
                    raise ValueError(f'Missing camera transform at image time: {error}') from error
                after = stamp.nanoseconds * 1e-9
        pose = transform_matrix(transform)
        pixels = depth_millimetres(image, self.bridge) if topic == DEPTH else self.bridge.imgmsg_to_cv2(image)
        return stamp.nanoseconds * 1e-9, pixels, np.asarray(info.k).reshape(3, 3), np.asarray(info.d), pose[:3, :3], pose[:3, 3]

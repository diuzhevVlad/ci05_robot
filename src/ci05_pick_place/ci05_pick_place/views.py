"""Calibrated wrist-camera views for tabletop motions."""
import cv2
import numpy as np
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo
from tf2_ros import Buffer, TransformException, TransformListener

from .planning import neutral_wrist_pose
from .surface import as_surface
from .table_camera import INFO, base_edge_retreat, transform_matrix


# Usable image bounds exclude the border and the region usually occupied by jaws.
VIEW_BORDER = .05
VIEW_BOTTOM = .75


def view_coverage(camera, points, k, distortion, width, height, *, bottom=VIEW_BOTTOM):
    optical = (points - camera[:3, 3]) @ camera[:3, :3]
    front = optical[optical[:, 2] > 0]
    if not len(front):
        return 0.
    pixels, _ = cv2.projectPoints(front, np.zeros(3), np.zeros(3), k, distortion)
    x, y = pixels.reshape(-1, 2).T
    # By default reserve the bottom quarter for the jaws.
    return np.count_nonzero((VIEW_BORDER * width < x) & (x < (1. - VIEW_BORDER) * width) &
                            (VIEW_BORDER * height < y) & (y < bottom * height)) / len(points)


def camera_pose(camera_xyz, aim, right_hint):
    forward = aim - camera_xyz
    forward = forward / np.linalg.norm(forward)
    right = right_hint - forward * (right_hint @ forward)
    right /= np.linalg.norm(right)
    camera = np.eye(4)
    camera[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
    camera[:3, 3] = camera_xyz
    return camera


def camera_model(node):
    if hasattr(node, 'wrist_model'):
        return node.wrist_model
    tf = Buffer()
    node.wrist_listener = TransformListener(tf, node)
    node.subscribe(CameraInfo, INFO, qos_profile_sensor_data)
    info = node.sample(INFO)
    try:
        transform = tf.lookup_transform('gripper_tcp', info.header.frame_id, Time(),
                                        timeout=Duration(seconds=3)).transform
    except TransformException as error:
        raise ValueError(f'Missing gripper_tcp to {info.header.frame_id} transform') from error
    intrinsics = np.asarray(info.k).reshape(3, 3), np.asarray(info.d), info.width, info.height
    node.wrist_tf = tf
    node.wrist_model = transform_matrix(transform), intrinsics
    return node.wrist_model


def unoccluded(camera, corners, frames, geometry, intrinsics, *, held_cube=None):
    k, distortion, _, _ = intrinsics
    def hull(points):
        pixels, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), k, distortion)
        return cv2.convexHull(pixels.astype(np.float32))
    target = (corners - camera[:3, 3]) @ camera[:3, :3]
    footprint = hull(target)
    occluders = [(name, verts) for name, verts in geometry.items()
                 if name.startswith(('gripper_left_', 'gripper_right_'))]
    if held_cube is not None:
        occluders.append(('gripper_tcp', held_cube))
    for name, vertices in occluders:
        transform = np.linalg.solve(camera, frames[name])
        points = vertices @ transform[:3, :3].T + transform[:3, 3]
        points = points[(points[:, 2] > .001) & (points[:, 2] < target[:, 2].max())]
        if len(points) >= 3 and cv2.intersectConvexConvex(footprint, hull(points))[0] > 0:
            return False
    return True


def square_patch(point, radius):
    return point + np.array([(x, y, 0.) for x in (-radius, radius) for y in (-radius, radius)])


def native_view_motion(planner, q, xyz, orientation, table, opening, *, max_turn=.6):
    # Keep MoveL at a fixed orientation. Firmware schedules rotation and
    # translation independently when both are included in the same command.
    start = planner.frames(q, opening)[0]['gripper_tcp']
    line = planner.line(q, xyz, start[:3, :3], table, opening)
    turns = planner.native_turn(line[0][-1], orientation, table, opening, max_span=max_turn)
    return (line, *turns)


def plan_retreat(planner, q, opening, tcp, z, center, half_size, axes):
    normal, available = base_edge_retreat(tcp[:2, 3], center, half_size, axes)
    last_error = 'No reachable neutral wrist pose'
    for distance in dict.fromkeys(min(d, available) for d in (.08, .14, .04)):
        xy = tcp[:2, 3] + distance * normal
        xyz = np.r_[xy, as_surface(z).height(xy) + .13]

        try:
            pose = neutral_wrist_pose(planner, q, xyz, tcp[:3, 2])
            if planner.native_only is True:
                motions = native_view_motion(planner, q, xyz, pose[:3, :3], z, opening, max_turn=.8)
            else:
                motions = (planner.line(q, xyz, pose[:3, :3], z, opening),)
            if abs(motions[-1][0][-1, -1]) > .003:
                raise ValueError('Retreat endpoint missed joint6 zero')
            return motions
        except ValueError as error:
            last_error = str(error)
    raise ValueError(f'No reachable retreat toward the base-side table edge: {last_error}')


def object_view(node, q, point, floor, opening, radius=.03):
    mount, intrinsics = camera_model(node)
    planner = node.planner
    tcp = planner.frames(q)[0]['gripper_tcp']
    try:
        planner.check_footprint(tcp[:2, 3])
    except ValueError as error:
        raise ValueError(f'Camera move starts outside the table: {error}') from error
    current = tcp @ mount
    corners = square_patch(point, radius)
    right = np.r_[current[:2, 0], 0.]
    if np.linalg.norm(right) < .1:
        right = np.array([1., 0., 0.])
    for height in (.35, .42, .50):
        for yaw in (0., np.pi / 4, -np.pi / 4, np.pi / 2, -np.pi / 2, np.pi):
            hint = np.cos(yaw) * right + np.sin(yaw) * np.array([-right[1], right[0], 0.])
            # Vary wrist yaw near a workspace edge. Offset the aim to frame
            # the object in the upper half, clear of the projected jaws.
            camera = camera_pose(point + [0., 0., height], point, hint)
            camera[:3, 3] += camera[:3, 1] * (.08 * height)
            goal = camera @ np.linalg.inv(mount)
            if view_coverage(camera, corners, *intrinsics) < 1.:
                continue
            try:
                path = planner.ptp(q, goal[:3, 3], goal[:3, :3], floor, opening)
            except ValueError:
                continue
            frames = planner.frames(path[0][-1], opening)[0]
            endpoint = frames['gripper_tcp'] @ mount
            if (view_coverage(endpoint, corners, *intrinsics) == 1. and
                    unoccluded(endpoint, corners, frames, planner.geometry, intrinsics)):
                return path
    raise ValueError('No reachable unobstructed camera view of the object')

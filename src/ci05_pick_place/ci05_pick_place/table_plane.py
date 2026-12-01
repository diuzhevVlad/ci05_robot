"""Measure the tabletop plane from three stationary wrist-camera ChArUco observations."""
import time

import cv2
import numpy as np

from .surface import Surface
from .table_camera import RGB, table_bounds


def board_detector(board, k, distortion):
    scaled = k.copy()
    scaled[:2] *= 2
    scaled[:2, 2] += .5
    params = cv2.aruco.CharucoParameters()
    params.cameraMatrix, params.distCoeffs = scaled, distortion
    params.tryRefineMarkers = True
    markers = cv2.aruco.DetectorParameters()
    markers.adaptiveThreshWinSizeMax = 45
    return cv2.aruco.CharucoDetector(board, params, markers)


def board_center(image, k, distortion, rotation, origin, detector, board):
    corners, ids, _, _ = detector.detectBoard(cv2.resize(image, None, fx=2, fy=2))
    if ids is None or len(ids) < 12:
        return None
    obj = board.getChessboardCorners()[ids.ravel()].astype(float)
    uv = (corners.reshape(-1, 2).astype(float) + .5) / 2 - .5
    ok, r, t = cv2.solvePnP(obj, uv, k, distortion)
    if not ok or t[2, 0] <= 0:
        return None
    predicted = cv2.projectPoints(obj, r, t, k, distortion)[0].reshape(-1, 2)
    if np.sqrt(np.mean(np.sum((predicted - uv)**2, axis=1))) > 1.:
        return None
    center = cv2.Rodrigues(r)[0] @ [.0875, .1225, 0.] + t.ravel()
    return rotation @ center + origin


def measure(camera):
    cv2.setNumThreads(2)
    board = cv2.aruco.CharucoBoard((5, 7), .035, .025,
                                  cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
    detector = None
    after = camera.node.get_clock().now().nanoseconds * 1e-9
    end = time.monotonic() + 8
    points = []
    while time.monotonic() < end and len(points) < 12:
        after, *frame = camera.stamped_frame(RGB, after)
        if detector is None:
            detector = board_detector(board, frame[1], frame[2])
        point = board_center(*frame, detector, board)
        if point is not None:
            points.append(point)
    if len(points) < 12:
        raise ValueError('Too few ChArUco detections. Show the complete board and hold still.')
    center = np.median(points, axis=0)
    if np.percentile(np.linalg.norm(points - center, axis=1), 90) > .003:
        raise ValueError('Board position varied by more than 3 mm. Hold the board and camera still.')
    return center


def corner_id(point, workspace):
    center, half, _, axes = table_bounds(workspace)
    local = axes @ (point[:2] - center)
    if np.any(np.abs(local) > half + .02) or np.any(np.abs(local) < half * .35):
        raise ValueError('Place the board closer to a corner of the calibrated footprint.')
    return tuple(np.sign(local))


def fit_plane(points, workspace):
    points = np.asarray(points, dtype=float)
    if points.shape != (3, 3) or not np.isfinite(points).all():
        raise ValueError('Need three finite board centers.')
    if len({corner_id(point, workspace) for point in points}) != 3:
        raise ValueError('Need three distinct table corners.')
    origin = table_bounds(workspace)[0]
    xy = points[:, :2] - origin
    design = np.column_stack((xy, np.ones(3)))
    if np.linalg.cond(design) > 25:
        raise ValueError('The three board centers are too close to a line.')
    sx, sy, height = np.linalg.solve(design, points[:, 2])
    return dict(origin_xy=origin.tolist(), z_m=float(height), slope_xy=[float(sx), float(sy)],
                samples_base_m=points.tolist())


def plane_height(plane, xy):
    return Surface(plane['origin_xy'], plane['z_m'], plane['slope_xy']).height(xy)

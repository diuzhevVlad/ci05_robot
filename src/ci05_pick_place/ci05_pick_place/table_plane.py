"""Measure the tabletop plane from three stationary wrist-camera ChArUco observations."""
import json
import math
import os
from tempfile import NamedTemporaryFile
import time

import cv2
import numpy as np

from .node import WaitTimeout
from .surface import Surface
from .table_camera import DEPTH, RGB, TABLE_SIZE, TableCamera, table_bounds, table_workspace, workspace_file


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


def teach_footprint(node):
    camera = TableCamera(node)
    node.confirm('Target at far-left corner')
    stamp = node.get_clock().now().nanoseconds * 1e-9
    target, yaw = node.observation('target', stamp)
    config = table_workspace(*camera.frame(DEPTH, stamp), target, yaw, TABLE_SIZE)
    print(f"Table center in base_link: {config['center'][0]:.3f}, {config['center'][1]:.3f} m; "
          f"long axis: {math.degrees(config['yaw']):.1f} deg")
    save_workspace(config)


def save_workspace(config):
    path = workspace_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as tmp:
        json.dump(config, tmp)
    os.replace(tmp.name, path)


def teach_plane(node, check=False):
    path = workspace_file()
    if not path.is_file():
        raise ValueError('Teach the XY footprint first with reset_cube --teach-footprint.')
    original = path.read_text()
    workspace = json.loads(original)
    plane = workspace.get('table_plane')
    if check and plane is None:
        raise ValueError('Measure three corners first with reset_cube --teach.')
    camera = TableCamera(node, RGB)
    points = []
    used = {corner_id(np.asarray(p), workspace) for p in plane['samples_base_m']} if check else set()
    for label in (['unused fourth corner'] if check else ['first corner', 'second corner', 'third corner']):
        while True:
            node.confirm(f'ChArUco flat at {label}, camera aimed and stationary')
            try:
                point = measure(camera)
                key = corner_id(point, workspace)
                if key in used:
                    raise ValueError('This corner was already measured.')
                break
            except (ValueError, WaitTimeout) as error:
                print(f'{error} Retry this corner, or answer n to quit.', flush=True)
        used.add(key)
        points.append(point)
        print(f'{label}: base XYZ (mm) = {np.round(1000 * point, 1)}', flush=True)
    if check:
        expected = plane_height(plane, point[:2])
        print(f'Predicted Z {expected*1000:.1f} mm, measured Z {point[2]*1000:.1f} mm, '
              f'measured minus predicted {(point[2]-expected)*1000:+.1f} mm')
        return
    plane = fit_plane(points, workspace)
    print(f"Plane height at table center {plane['z_m']*1000:.1f} mm, "
          f"slope base X/Y (mm/m) {np.round(1000*np.asarray(plane['slope_xy']), 1)}")
    if path.read_text() != original:
        raise ValueError('Workspace changed during measurement. Run calibration again.')
    workspace.pop('table_z', None)
    save_workspace({**workspace, 'table_plane': plane})
    print(f'Saved measured plane to {path}. Verify with reset_cube --check-plane.')

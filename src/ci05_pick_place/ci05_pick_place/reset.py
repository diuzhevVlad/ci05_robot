"""Place the cube at a random reachable pose on the taught tabletop."""
import argparse
import json
import math
import os
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from rclpy.utilities import remove_ros_args

from .surface import Surface
from .table_plane import corner_id, fit_plane, measure, plane_height
from .detection import CUBE
from .episode import UnreachableDestination, survey, transfer
from .node import WaitTimeout, run_node
from .table_camera import DEPTH, RGB, TABLE_SIZE, TableCamera, table_bounds, table_workspace, workspace_file


EDGE_MARGIN = .05  # cube center to table edge, including calibration uncertainty
MAX_RESET_DISTANCE = .30  # displacement in the table plane (m)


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


def sample_reset_pose(rng, cube, workspace):
    if 'center' in workspace:
        origin = np.asarray(workspace['center'])
        yaw = workspace['yaw']
        axes = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        high = TABLE_SIZE / 2 - EDGE_MARGIN
        low = -high
    else:  # Older calibrations store explicit base-frame bounds.
        origin, axes = np.zeros(2), np.eye(2)
        low, high = workspace['low'], workspace['high']
    current = axes.T @ (cube[:2] - origin)
    lo = np.maximum(low, current - MAX_RESET_DISTANCE)
    hi = np.minimum(high, current + MAX_RESET_DISTANCE)
    if np.all(lo < hi):
        for _ in range(512):
            xy = rng.uniform(lo, hi)
            if .15 <= np.linalg.norm(xy - current) <= MAX_RESET_DISTANCE:
                return origin + axes @ xy, rng.uniform(-math.pi / 4, math.pi / 4)
    raise ValueError('No reset pose inside the workspace')


def reset(node, next_start=False):
    home = node.joints()
    paper = node.fresh('/ci05_vision/target')
    known_paper = node.pose(paper, 'target')[0] if paper else None
    cube, yaw, _, orient, _ = survey(node, home, paper=False)
    rng = np.random.default_rng()
    _, _, _, axes = table_bounds(node.planner.workspace)
    surface = Surface.from_workspace(node.planner.workspace)
    # Retry destination planning only, before any transfer commands have been sent.
    for attempt in range(24):
        xy, angle = sample_reset_pose(rng, cube, node.planner.workspace)
        along, across = 1000 * (axes @ (xy - cube[:2]))
        candidate = f'Reset candidate {attempt + 1}/24 (table displacement: long {along:+.0f}, short {across:+.0f} mm)'
        # The sampled destination has no local surface measurement.
        target = np.r_[xy, surface.height(xy)]
        try:
            start = transfer(node, cube, yaw, target, orient, angle, known_paper=known_paper)
        except UnreachableDestination as error:
            node.get_logger().info(f'{candidate} rejected: {error}')
            if attempt == 23:
                raise
            continue
        node.get_logger().info(f'{candidate} executed')
        if next_start:
            node.move('Start', *start, table=surface, opening=1.)
        return


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--teach', action='store_true', help='Measure the tabletop plane with ChArUco at three corners')
    mode.add_argument('--check-plane', action='store_true', help='Check plane height at the unused fourth corner')
    mode.add_argument('--teach-footprint', action='store_true', help='Teach XY footprint with the printed target')
    mode.add_argument('-y', action='store_true', help='Run all steps without confirmation')
    parser.add_argument('--next-start', action='store_true', help='Continue to the prevalidated recording view')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    if args.teach or args.check_plane:
        run_node(lambda node: teach_plane(node, args.check_plane), False, 'reset_cube')
    elif args.teach_footprint:
        run_node(teach_footprint, False, 'reset_cube')
    else:
        run_node(lambda node: reset(node, args.next_start), args.y, 'reset_cube', planned=True)

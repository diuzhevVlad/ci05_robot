"""Place the cube at a random reachable pose on the taught tabletop."""
import argparse
import json
import math
import os
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from rclpy.utilities import remove_ros_args

from .detection import CUBE
from .episode import UnreachableDestination, survey, transfer
from .node import run_node
from .table_camera import DEPTH, TABLE_SIZE, TableCamera, table_workspace, workspace_file


EDGE_MARGIN = .05  # cube center to table edge, including calibration uncertainty


def teach(node):
    camera = TableCamera(node)
    node.confirm('Target at far-left corner')
    stamp = node.get_clock().now().nanoseconds * 1e-9
    target, yaw = node.observation('target', stamp)
    config = table_workspace(*camera.frame(DEPTH, stamp), target, yaw, TABLE_SIZE)
    print(f"Table center in base_link: {config['center'][0]:.3f}, {config['center'][1]:.3f} m; "
          f"long axis: {math.degrees(config['yaw']):.1f} deg")
    path = workspace_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as tmp:
        json.dump(config, tmp)
    os.replace(tmp.name, path)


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
    lo = np.maximum(low, current - .45)
    hi = np.minimum(high, current + .45)
    if np.all(lo < hi):
        for _ in range(512):
            xy = rng.uniform(lo, hi)
            if .15 <= np.linalg.norm(xy - current) <= .45:
                return origin + axes @ xy, rng.uniform(-math.pi / 4, math.pi / 4)
    raise ValueError('No reset pose inside the workspace')


def reset(node):
    home = node.joints()
    cube, yaw, _, orient, _ = survey(node, home, paper=False)
    rng = np.random.default_rng()
    # Retry destination planning only, before any transfer commands have been sent.
    for attempt in range(24):
        xy, angle = sample_reset_pose(rng, cube, node.planner.workspace)
        target = np.r_[xy, cube[2] - CUBE / 2]
        try:
            transfer(node, cube, yaw, target, orient, angle)
            return
        except UnreachableDestination:
            if attempt == 23:
                raise


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--teach', action='store_true', help='Calibrate from the target at the far-left corner')
    mode.add_argument('-y', action='store_true', help='Run all steps without confirmation')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    run_node(teach if args.teach else reset, args.y, 'reset_cube', planned=not args.teach)

"""Place the cube at a random reachable pose on the taught tabletop."""
import argparse
import math
import sys

import numpy as np
from rclpy.utilities import remove_ros_args

from .surface import Surface
from .table_plane import teach_footprint, teach_plane
from .episode import UnreachableDestination, survey, transfer
from .node import run_node
from .table_camera import table_bounds


EDGE_MARGIN = .05  # cube center to table edge, including calibration uncertainty
MAX_RESET_DISTANCE = .30  # displacement in the table plane (m)


def sample_reset_pose(rng, cube, workspace):
    center, half, _, axes = table_bounds(workspace)
    if 'center' in workspace:
        half = half - EDGE_MARGIN
    current = axes @ (cube[:2] - center)
    low, high = -half, half
    lo = np.maximum(low, current - MAX_RESET_DISTANCE)
    hi = np.minimum(high, current + MAX_RESET_DISTANCE)
    if np.all(lo < hi):
        for _ in range(512):
            xy = rng.uniform(lo, hi)
            if .15 <= np.linalg.norm(xy - current) <= MAX_RESET_DISTANCE:
                return center + axes.T @ xy, rng.uniform(-math.pi / 4, math.pi / 4)
    raise ValueError('No reset pose inside the workspace')


def reset(node, next_start=False):
    home = node.joints()
    workspace = node.planner.workspace
    paper = node.fresh('/ci05_vision/target')
    known_paper = node.pose(paper, 'target')[0] if paper else None
    cube, yaw, _, orient, _ = survey(node, home, paper=False)
    rng = np.random.default_rng()
    _, _, _, axes = table_bounds(workspace)
    surface = Surface.from_workspace(workspace)
    # Retry destination planning only, before any transfer commands have been sent.
    for attempt in range(24):
        xy, angle = sample_reset_pose(rng, cube, workspace)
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
        run_node(lambda node: reset(node, args.next_start), args.y, 'reset_cube', planned=True, native_only=True)

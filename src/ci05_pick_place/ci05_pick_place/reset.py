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
from .node import TRANSFER_HEIGHT, run_node
from .planning import rotation
from .table_camera import DEPTH, TableCamera, table_workspace, workspace_file


TABLE_SIZE = np.array([1.22, .62])  # metres along the long and short edges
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


def release_pose(grasp, cube, xy, angle):
    turn = rotation([0, 0, angle])
    center = np.r_[xy, cube[2] + .015]
    return center - turn @ (cube - grasp[:3, 3]), turn @ grasp[:3, :3]


def reset(node):
    planner = node.planner
    workspace = planner.workspace
    cube, yaw, _ = node.descend_to_cube(workspace.get('table_z', -math.inf))
    q = node.joints()
    grasp = planner.frames(q)[0]['gripper_tcp']
    table = cube[2] - CUBE / 2
    lifted = grasp[:3, 3] + [0, 0, TRANSFER_HEIGHT]

    def drop_paths(start, release, orientation, opening):
        corner = np.r_[release[:2], lifted[2]]
        if node.assume_yes:
            plan = planner.blended_lower('PTP', start, corner, release, orientation, table, opening)
            return [('Transfer', plan)]
        across = planner.ptp(start, corner, orientation, table, opening)
        down = planner.line(across[0][-1], release, orientation, table, opening)
        return [('Transfer', across), ('Lower', down)]

    rng = np.random.default_rng()
    up = planner.line(q, lifted, grasp[:3, :3], table, 1.)
    for _ in range(24):
        xy, angle = sample_reset_pose(rng, cube, workspace)
        release, orientation = release_pose(grasp, cube, xy, angle)
        try:
            moves = drop_paths(up[0][-1], release, orientation, 1.)
            _, (last_path, _) = moves[-1]
            planner.line(last_path[-1], release + [0, 0, .060], orientation, table, 1.)
            break
        except ValueError:
            continue
    else:
        raise ValueError('No reachable reset pose')

    node.grip('Grasp', 5900, table, lambda: node.check_start(q))
    opening = 1 - int(node.grip_state()[1]['position']) / 9000
    q = node.joints()
    grasp = planner.frames(q)[0]['gripper_tcp']
    release, orientation = release_pose(grasp, cube, xy, angle)
    planner.attach(grasp, cube, yaw)
    planner.lifting_off = True
    up = planner.line(q, lifted, grasp[:3, :3], table, opening)
    node.move('Lift', up, table=table, opening=opening, guard=node.holding, timing_factor=.5)
    planner.lifting_off = False
    for step, path in drop_paths(node.joints(), release, orientation, opening):
        node.move(step, path, table=table, opening=opening, guard=node.holding, timing_factor=.5,
                  stop_when=node.holding if node.assume_yes else None)
    node.grip('Release', 0, table, node.holding)
    planner.place(np.r_[xy, cube[2]], yaw + angle)
    back = planner.line(node.joints(), release + [0, 0, .060], orientation, table, 1.)
    node.move('Retract', back, table=table, opening=1., timing_factor=.5)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--teach', action='store_true', help='Calibrate from the target at the far-left corner')
    mode.add_argument('-y', action='store_true', help='Run all steps without confirmation')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    run_node(teach if args.teach else reset, args.y, 'reset_cube', planned=not args.teach)

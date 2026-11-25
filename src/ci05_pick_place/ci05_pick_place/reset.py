"""Place the cube at a random reachable pose on the taught tabletop."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from rclpy.utilities import remove_ros_args

from .detection import CUBE
from .node import TRANSFER_HEIGHT, run_node
from .planning import Planner, rotation
from .table_camera import DEPTH, TableCamera, table_workspace


TABLE_SIZE = np.array([1.22, .62])  # metres along the long and short edges
EDGE_MARGIN = .05  # cube center to table edge, including calibration uncertainty


def workspace_file():
    config = Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config')
    return config / 'ci05_pick_place' / 'workspace.json'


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


def reset_paths(planner, q, cube, xy, angle, opening):
    pose = planner.frames(q)[0]['gripper_tcp']
    table = cube[2] - CUBE / 2
    turn = rotation([0, 0, angle])
    orientation = turn @ pose[:3, :3]
    release = np.r_[xy, cube[2] + .015] - turn @ (cube - pose[:3, 3])
    lifted = pose[:3, 3] + [0, 0, TRANSFER_HEIGHT]
    up = planner.line(q, lifted, pose[:3, :3], table, opening)
    across = planner.line(up[-1], np.r_[release[:2], lifted[2]], orientation, table, opening)
    down = planner.line(across[-1], release, orientation, table, opening)
    back = planner.line(down[-1], release + [0, 0, .060], orientation, table, 1.)
    return up, across, down, back


def reset(node):
    path = workspace_file()
    if not path.is_file():
        raise ValueError('Teach the workspace first: reset_cube --teach')
    config = json.loads(path.read_text())
    node.planner = Planner(node.sample('/robot_description').data)
    cube, _ = node.descend_to_cube()
    q = node.joints()
    rng = np.random.default_rng()
    for _ in range(24):
        xy, angle = sample_reset_pose(rng, cube, config)
        try:
            reset_paths(node.planner, q, cube, xy, angle, 1.)
            break
        except ValueError:
            continue
    else:
        raise ValueError('No reachable reset pose')

    table = cube[2] - CUBE / 2
    node.grip('Grasp', 5900, table, lambda: node.check_start(q))
    opening = 1 - int(node.grip_state()[1]['position']) / 9000
    up, across, down, back = reset_paths(node.planner, node.joints(), cube, xy, angle, opening)
    node.move('Lift', up, node.holding)
    node.move('Transfer', across, node.holding)
    node.move('Lower', down, node.holding)
    node.grip('Release', 0, table, node.holding)
    node.move('Retract', back)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--teach', action='store_true', help='Calibrate from the target at the far-left corner')
    mode.add_argument('-y', action='store_true', help='Run all steps without confirmation')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    run_node(teach if args.teach else reset, args.y, 'reset_cube')

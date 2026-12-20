"""Estimate clearance from evaluation snapshots. This script never starts ROS nodes.

Usage: pixi run python tools/analyze_smolvla_clearance.py PATH [PATH ...] > clearance.csv
Each path contains result.json. The session snapshot may be next to it or one level up.
Projected corrections assume a measured origin. Historical reports omit the accepted
reference, so only logged table_raise_mm is an actual safety-node intervention.
"""
import argparse
import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from geometry_msgs.msg import Pose
from scipy.spatial.transform import Rotation

from ci05_manipulator.model import installed_model
from ci05_pick_place.servol_safety import TableGuard, gripper_envelope
from ci05_pick_place.surface import Surface
from ci05_pick_place.table_camera import table_bounds


def pose(xyz, xyzw):
    msg = Pose()
    msg.position.x, msg.position.y, msg.position.z = xyz
    q = msg.orientation
    q.x, q.y, q.z, q.w = xyzw
    return msg


def rows(path, tool):
    session = path / 'session.json'
    if not session.exists():
        session = path.parent / 'session.json'
    workspace = json.loads(session.read_text())['workspace']
    plane = Surface.from_workspace(workspace)
    center, half, yaw, _ = table_bounds(workspace, tcp_projection=True)
    guard = TableGuard([*center, *half, yaw, plane.height(center), *plane.slope], .005, tool)
    result = json.loads((path / 'result.json').read_text())
    samples = result.get('measured_tcp', [])
    if not samples:
        return
    times = np.array([s['sampled_ns'] for s in samples])
    for step in result['predictions']:
        if not step['published']:
            continue
        stamp = step.get('dispatch_ns') or step['decision_ns'] + round(step['latency_ms'] * 1e6)
        i = int(np.argmin(abs(times - stamp)))
        if abs(times[i] - stamp) > 100_000_000:
            continue
        sample = samples[i]
        p = np.array(sample['xyz_m'])
        axes = Rotation.from_quat(sample['xyzw'])
        gap = p[2] - guard.minimum_tcp_z(p[:2], axes)
        action = step['action']
        dz = axes.apply(action[:3])[2]
        delta = pose(action[:3], Rotation.from_rotvec(action[3:6]).as_quat().tolist())
        try:
            _, _, raise_m = guard.project(pose(sample['xyz_m'], sample['xyzw']), delta)
            correction = round(1000 * raise_m, 4)
        except ValueError:
            correction = None
        yield dict(trial=str(path), t_s=round((stamp-result['policy_start_ns'])/1e9, 4),
                   sample_offset_ms=round((times[i]-stamp)/1e6, 2), close=int(action[6]),
                   height_mm=round(plane.distance(p)*1000, 3), gap_mm=round(gap*1000, 3),
                   dz_mm=round(dz*1000, 4), estimated_table_raise_mm=correction,
                   table_raise_mm=step.get('table_raise_mm'), accepted=step.get('accepted'),
                   target_xy_mm=round(np.linalg.norm(p[:2]-result['target'][:2])*1000, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+', type=Path)
    args = parser.parse_args()
    tool = gripper_envelope(ET.tostring(installed_model(package_uris=True)[0]))
    writer = None
    for path in args.paths:
        for row in rows(path, tool):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)


if __name__ == '__main__':
    main()

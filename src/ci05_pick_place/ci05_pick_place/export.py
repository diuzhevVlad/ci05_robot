"""Export one completed MCAP demonstration as causal RGB observations and local TCP actions."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from cv_bridge import CvBridge
import numpy as np
from rclpy.serialization import deserialize_message
import rosbag2_py as bag
from scipy.interpolate import BPoly
from scipy.spatial.transform import Rotation

from .planning import JOINTS, Planner
from .recording import COMMANDS, DRIVER, STREAMS

RGB = '/camera/d405/color/image_raw'


def messages(path, topics):
    reader = bag.SequentialReader()
    reader.open(bag.StorageOptions(uri=str(path), storage_id='mcap'), bag.ConverterOptions('', ''))
    reader.set_filter(bag.StorageFilter(topics=list(topics)))
    types = STREAMS | DRIVER | COMMANDS
    while reader.has_next():
        topic, data, receipt, _ = reader.read_next_ext()
        yield topic, deserialize_message(data, types[topic]), receipt


def nanos(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


def cartesian_actions(poses, grips):
    relative = np.linalg.inv(poses[:-1]) @ poses[1:]
    return np.column_stack((relative[:, :3, 3], Rotation.from_matrix(relative[:, :3, :3]).as_rotvec(), grips))


def export(path, dest, hz=10, max_age_ms=150):
    if dest.exists() or path.name.endswith('.partial'):
        raise ValueError('Require a complete recording and a new output directory')
    if not (0 < hz <= 1000 and np.isfinite(max_age_ms) and max_age_ms > 0):
        raise ValueError('Invalid rate or maximum frame age')
    events, starts, trajectories, commands, frames = {}, {}, {}, [], []
    goal = description = result = None
    for topic, msg, receipt in messages(path, set(COMMANDS) | {RGB, '/iimt_ros2_driver/trajectory_timing'}):
        if topic == RGB:
            frames.append((receipt, nanos(msg.header.stamp)))
        elif topic == '/robot_description':
            description = msg.data
        elif topic.endswith('/event'):
            kind, _, value = msg.data.partition(' ')
            if kind == 'goal':
                goal = value
            elif kind == 'result':
                result = value
            else:
                events[kind] = receipt
        elif topic.endswith('/trajectory_timing'):
            fields = {pair.key: pair.value for pair in msg.status[0].values}
            if fields['nominal_start_final'] == 'true' and int(fields['first_command_stamp_ns']) > 0:
                starts[fields['goal_uuid']] = int(fields['nominal_start_stamp_ns'])
        elif topic.endswith('/trajectory'):
            if goal is None:  # Legacy recordings have no goal identity or nominal clock.
                continue
            if 'task_end' not in events:
                trajectories[goal] = msg
            goal = None
        elif topic.endswith('/command'):
            commands.append((receipt, int(msg.data != 0)))
    continuous = 'carry_start' in events
    transfer_event = 'carry_start' if continuous else 'target_visible'
    required = ('start', 'grasp', transfer_event, 'release', 'task_end', 'inspection')
    if not (description and all(k in events for k in required) and result in ('success', 'failure', 'unknown')):
        raise ValueError('Missing synchronized episode metadata (legacy or incomplete recording)')
    if any(events[a] > events[b] for a, b in zip(required, required[1:])):
        raise ValueError('Episode events out of order')
    if len(trajectories) != (2 if continuous else 3) or trajectories.keys() - starts.keys():
        raise ValueError('Missing goal or driver start for pickup, lift or placement')
    if [v for _, v in commands] != [1, 0]:
        raise ValueError('Missing or unexpected gripper commands')
    planner = Planner(description)
    step = round(1e9 / hz)
    grid = np.arange(events['start'], events['task_end'] + 1, step, dtype=np.int64)
    if len(grid) < 2:
        raise ValueError('Empty episode')
    segments = []
    for uid, msg in trajectories.items():
        order = [msg.joint_names.index(name) for name in JOINTS]
        times = [nanos(p.time_from_start) / 1e9 for p in msg.points]
        values = [np.asarray([p.positions, p.velocities, p.accelerations])[:, order] for p in msg.points]
        segments.append((starts[uid], times[-1], BPoly.from_derivatives(times, values)))
    segments.sort(key=lambda x: x[0])
    beginnings = [s[0] for s in segments]
    poses = []
    for t in grid:
        start, duration, curve = segments[max(0, bisect_right(beginnings, t) - 1)]
        q = curve(np.clip((t-start) / 1e9, 0., duration))
        poses.append(planner.frames(q)[0]['gripper_tcp'])
    grip = (grid[1:] >= commands[0][0]) & (grid[1:] < commands[1][0])
    actions = cartesian_actions(np.asarray(poses), grip).astype(np.float32)
    frames.sort()
    receipts = np.array([r for r, _ in frames], dtype=np.int64)
    captures = np.array([c for _, c in frames], dtype=np.int64)
    idx = np.searchsorted(receipts, grid[:-1], side='right') - 1
    if not len(frames) or np.any(idx < 0):
        raise ValueError('Missing initial RGB observation')
    ages = grid[:-1] - captures[idx]
    valid = (ages >= 0) & (ages <= max_age_ms * 1e6)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / 'episode'
        root.mkdir()
        selected = set(receipts[idx].tolist())
        bridge = CvBridge()
        last = None
        for _, msg, receipt in messages(path, [RGB]):
            if receipt in selected:
                image = bridge.imgmsg_to_cv2(msg, 'bgr8')
                if not cv2.imwrite(str(root / f'{receipt}.png'), image):
                    raise OSError('Could not write RGB frame')
                selected.remove(receipt)
            if nanos(msg.header.stamp) >= events['inspection']:
                last = msg
        if selected or last is None:
            raise ValueError('Missing RGB data or inspection frame')
        if not cv2.imwrite(str(root / 'inspection.png'), bridge.imgmsg_to_cv2(last, 'bgr8')):
            raise OSError('Could not write inspection frame')
        np.savez(root / 'steps.npz', time_ns=grid[:-1], receipt_ns=receipts[idx], capture_ns=captures[idx],
                 valid=valid, action=actions)
        metadata = dict(task='Place the cube on the target', result=result, fps=hz, max_age_ms=max_age_ms,
                        events_ns=events, rows=len(actions), stale_rows=int((~valid).sum()))
        (root / 'episode.json').write_text(json.dumps(metadata, indent=2))
        root.rename(dest)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--hz', type=int, default=10)
    parser.add_argument('--max-age-ms', type=float, default=150)
    args = parser.parse_args()
    try:
        print(json.dumps(export(args.recording, args.output, args.hz, args.max_age_ms)))
    except ValueError as error:
        parser.exit(1, f'{error}\n')

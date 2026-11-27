"""Export causal RGB and measured joint observations alongside local TCP actions."""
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
from .recording import COMMANDS, DRIVER, MAX_FRAME_AGE_MS, STREAMS, TRAINING_HZ

RGB = '/camera/d405/color/image_raw'
JOINT_STREAMS = {
    '/arm/joint_states': ('joint', JOINTS),
    '/gripper/joint_states': ('gripper', ['gripper_joint']),
}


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


def causal_samples(samples, times, max_age_ms, stream):
    samples.sort(key=lambda sample: sample[0])
    receipts = np.array([s[0] for s in samples], dtype=np.int64)
    captures = np.array([s[1] for s in samples], dtype=np.int64)
    idx = np.searchsorted(receipts, times, side='right') - 1
    if np.any(idx < 0):
        raise ValueError(f'Missing initial {stream} observation')
    age = times - captures[idx]
    return idx, receipts[idx], captures[idx], (age >= 0) & (age <= max_age_ms * 1e6)


def export(path, dest, hz=TRAINING_HZ, max_age_ms=MAX_FRAME_AGE_MS):
    if dest.exists() or path.name.endswith('.partial'):
        raise ValueError('Require a complete recording and a new output directory')
    if not (0 < hz <= 1000 and np.isfinite(max_age_ms) and max_age_ms > 0):
        raise ValueError('Invalid rate or maximum frame age')
    events, starts, trajectories, commands, frames = {}, {}, {}, [], []
    joint_samples = {topic: [] for topic in JOINT_STREAMS}
    goal = description = result = None
    turn_offset_ns = None
    topics = set(COMMANDS) | set(JOINT_STREAMS) | {RGB, '/iimt_ros2_driver/trajectory_timing'}
    for topic, msg, receipt in messages(path, topics):
        if topic == RGB:
            frames.append((receipt, nanos(msg.header.stamp)))
        elif topic in JOINT_STREAMS:
            _, names = JOINT_STREAMS[topic]
            available = set(msg.name)
            if (len(msg.name) != len(msg.position) or len(available) != len(msg.name)
                    or not available.issuperset(names)):
                raise ValueError(f'Invalid named joint positions on {topic}')
            position = [msg.position[msg.name.index(name)] for name in names]
            if not np.isfinite(position).all():
                raise ValueError(f'Nonfinite joint position on {topic}')
            joint_samples[topic].append((receipt, nanos(msg.header.stamp), position))
        elif topic == '/robot_description':
            description = msg.data
        elif topic.endswith('/event'):
            kind, _, value = msg.data.partition(' ')
            if kind == 'goal':
                goal = value
            elif kind == 'result':
                result = value
            elif kind == 'planned_turn_offset_ns':
                turn_offset_ns = int(value)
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
    _, receipts, captures, valid = causal_samples(frames, grid[:-1], max_age_ms, 'RGB')
    observations = {}
    for topic, samples in joint_samples.items():
        prefix, _ = JOINT_STREAMS[topic]
        idx, received, measured, fresh = causal_samples(samples, grid[:-1], max_age_ms, topic)
        observations[f'{prefix}_position'] = np.asarray([s[2] for s in samples], dtype=np.float32)[idx]
        observations[f'{prefix}_receipt_ns'] = received
        observations[f'{prefix}_stamp_ns'] = measured
        observations[f'{prefix}_valid'] = fresh
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / 'episode'
        root.mkdir()
        selected = set(receipts.tolist())
        bridge = CvBridge()
        for _, msg, receipt in messages(path, [RGB]):
            if receipt in selected:
                image = bridge.imgmsg_to_cv2(msg, 'bgr8')
                if not cv2.imwrite(str(root / f'{receipt}.png'), image):
                    raise OSError('Could not write RGB frame')
                selected.remove(receipt)
                if not selected:
                    break
        if selected:
            raise ValueError('Missing selected RGB frames')
        np.savez(root / 'steps.npz', time_ns=grid[:-1], receipt_ns=receipts, capture_ns=captures,
                 valid=valid, action=actions, **observations)
        metadata = dict(task='Place the cube on the target', result=result, fps=hz, max_age_ms=max_age_ms,
                        events_ns=events, rows=len(actions), stale_rows=int((~valid).sum()))
        if turn_offset_ns is not None:
            start, duration, _ = segments[1]
            row = int(np.searchsorted(grid, start + turn_offset_ns, side='right') - 1)
            if not continuous or not 0 <= turn_offset_ns <= round(duration * 1e9) or not 0 <= row < len(actions):
                raise ValueError('Planned carry turn outside the recorded trajectory')
            metadata['turn_observation'] = dict(row=row, image=f'{receipts[row]}.png', valid=bool(valid[row]))
        (root / 'episode.json').write_text(json.dumps(metadata, indent=2))
        root.rename(dest)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--hz', type=int, default=TRAINING_HZ)
    parser.add_argument('--max-age-ms', type=float, default=MAX_FRAME_AGE_MS)
    args = parser.parse_args()
    try:
        print(json.dumps(export(args.recording, args.output, args.hz, args.max_age_ms)))
    except ValueError as error:
        parser.exit(1, f'{error}\n')

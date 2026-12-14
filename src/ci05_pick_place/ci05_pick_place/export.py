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
from .recording import COMMANDS, DRIVER, MAX_FRAME_AGE_MS, RGB, STREAMS, TRAINING_HZ
from .table_camera import INFO

JOINT_STREAMS = {
    '/arm/joint_states': ('joint', JOINTS),
    '/gripper/joint_states': ('gripper', ['gripper_joint']),
}


def recorded_camera_topics(reader):
    names = {entry.name for entry in reader.get_all_topics_and_types()}
    for image, info in ((RGB, INFO), ('/camera/d405/color/image_raw', '/camera/d405/color/camera_info')):
        if image in names:
            return {RGB: image, INFO: info}
    raise ValueError('Recording has no supported wrist RGB stream')


def messages(path, topics):
    reader = bag.SequentialReader()
    reader.open(bag.StorageOptions(uri=str(path), storage_id='mcap'), bag.ConverterOptions('', ''))
    topics = set(topics)
    camera = recorded_camera_topics(reader) if {RGB, INFO}.intersection(topics) else {}
    channels = {camera.get(topic, topic): topic for topic in topics}
    reader.set_filter(bag.StorageFilter(topics=list(channels)))
    types = STREAMS | DRIVER | COMMANDS
    while reader.has_next():
        topic, data, receipt, _ = reader.read_next_ext()
        topic = channels[topic]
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


def planned_poses(planner, trajectories, starts, grid):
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
    return poses, segments


def servo_poses(planner, setpoints, arm_samples, grid, max_age_ms):
    # The driver stamps each joint target when dispatching it to the SDK.
    # Sample and hold on that clock. A close view may already be available at
    # startup, before the driver has issued a first command.
    idx, _, _, fresh = causal_samples(arm_samples, grid[:1], max_age_ms, 'arm')
    if not setpoints:
        raise ValueError('Missing ServoL driver setpoints')
    times = np.asarray([stamp for stamp, _ in setpoints], dtype=np.int64)
    if np.any(np.diff(times) <= 0):
        raise ValueError('Nonmonotonic ServoL driver setpoints')
    rows = np.searchsorted(times, grid, side='right') - 1
    joints = np.asarray([q for _, q in setpoints])[rows.clip(min=0)]
    joints[rows < 0] = arm_samples[idx[0]][2]
    poses = [planner.frames(q)[0]['gripper_tcp'] for q in joints]
    recent = np.where(rows >= 0, grid - times[rows] <= 150_000_000,
                      fresh[0] & (grid-grid[0] <= 150_000_000))
    usable = recent[1:] & recent[:-1]
    for i in np.flatnonzero(np.diff(times) > 150_000_000):
        start, end = times[i:i+2]
        usable &= (grid[1:] <= start) | (grid[:-1] >= end)
    return poses, usable


def correction_window(events):
    start, end = events.get('dagger_expert_start'), events.get('dagger_expert_end')
    policy_end = events.get('dagger_policy_end')
    if None in (start, end, policy_end) or not policy_end < start < end:
        raise ValueError('Recording has no completed expert correction')
    pickup, retreat = 'dagger_pickup' in events, 'dagger_retreat' in events
    if pickup == retreat:
        raise ValueError('Recording must identify one correction phase')
    required = ('target_visible',) if retreat else ('grasp', 'carry_start', 'target_visible', 'release', 'task_end')
    ordered = [start, *(events.get(name) for name in required), end]
    if None in ordered or ordered != sorted(ordered):
        raise ValueError('Missing or out-of-order expert phase events')
    return start, end, retreat


def correction_windows(events):
    if 'dagger_grasp_start' not in events:
        start, end, carrying = correction_window(events)
        return [('retreat', start, end, True, []) if carrying else ('pickup', start, end, False, [1, 0])]

    windows = []
    phases = [
        ('grasp', 'dagger_policy_end', ('grasp', 'carry_start'), False, [1]),
        ('place', 'dagger_policy_resume_end', ('target_visible', 'release', 'task_end'), True, [0]),
    ]
    for kind, predecessor, required, holding, commands in phases:
        start, end = events.get(f'dagger_{kind}_start'), events.get(f'dagger_{kind}_end')
        if end is None:
            continue  # Keep earlier completed corrections from an interrupted rollout.
        order = [events.get(predecessor), start, *(events.get(name) for name in required), end]
        if None in order or not order[0] < start < end or order != sorted(order):
            raise ValueError(f'Missing or out-of-order {kind} correction events')
        if kind == 'place':
            resume = events.get('dagger_policy_resume_start')
            if not windows or resume is None or not windows[-1][2] < resume < order[0]:
                raise ValueError('Missing policy handoff between grasp and placement corrections')
        windows.append((kind, start, end, holding, commands))
    if not windows:
        raise ValueError('Recording has no completed expert correction')
    return windows


def servo_actions(planner, setpoints, arm_samples, grid, commands, holding, waits, events, max_age_ms):
    poses, usable = servo_poses(planner, setpoints, arm_samples, grid, max_age_ms)
    if len(waits) % 2:
        raise ValueError('Incomplete target observation wait')
    for (first, begin), (last, end) in zip(waits[::2], waits[1::2]):
        if (first != 'target_wait_start' or last != 'target_wait_end'
                or not events.get('carry_start', grid[0]) <= begin <= end <= events['target_visible']):
            raise ValueError('Invalid target observation wait')
        usable &= (grid[1:] <= begin) | (grid[:-1] >= end)
    grip = np.full(len(grid) - 1, holding, dtype=bool)
    for stamp, value in commands:
        grip[grid[1:] >= stamp] = bool(value)
    return cartesian_actions(np.asarray(poses), grip), usable


def export(path, dest, hz=TRAINING_HZ, max_age_ms=MAX_FRAME_AGE_MS):
    if dest.exists():
        raise ValueError('Require a new output directory')
    if not (0 < hz <= 1000 and np.isfinite(max_age_ms) and max_age_ms > 0):
        raise ValueError('Invalid rate or maximum frame age')
    events, starts, trajectories, commands, frames = {}, {}, {}, [], []
    target_waits = []
    joint_samples = {topic: [] for topic in JOINT_STREAMS}
    goal = description = result = None
    turn_offset_ns = None
    topics = set(COMMANDS) | set(JOINT_STREAMS) | {RGB, '/iimt_ros2_driver/trajectory_timing'}
    markers = {msg.data for _, msg, _ in messages(path, ['/pick_place/event'])}
    dagger = 'dagger' in markers
    if path.name.endswith('.partial') and not dagger:
        raise ValueError('Require a complete recording')
    servo = dagger or 'servol' in markers
    setpoints = []
    if servo:
        topics.add('/iimt_ros2_driver/setpoint')
    for topic, msg, receipt in messages(path, topics):
        if topic == RGB:
            frames.append((receipt, nanos(msg.header.stamp)))
        elif topic in JOINT_STREAMS or topic.endswith('/setpoint'):
            names = JOINT_STREAMS[topic][1] if topic in JOINT_STREAMS else JOINTS
            available = set(msg.name)
            if (len(msg.name) != len(msg.position) or len(available) != len(msg.name)
                    or not available.issuperset(names)):
                raise ValueError(f'Invalid named joint positions on {topic}')
            position = [msg.position[msg.name.index(name)] for name in names]
            if not np.isfinite(position).all():
                raise ValueError(f'Nonfinite joint position on {topic}')
            if topic in JOINT_STREAMS:
                joint_samples[topic].append((receipt, nanos(msg.header.stamp), position))
            else:
                setpoints.append((nanos(msg.header.stamp), position))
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
                if kind in ('target_wait_start', 'target_wait_end'):
                    target_waits.append((kind, receipt))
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
    if not description:
        raise ValueError('Missing robot model in the recording')
    planner = Planner(description)
    step = round(1e9 / hz)
    action_masks = {}
    if dagger:
        windows = correction_windows(events)
        result = 'correction'
        grids, labels, masks = [], [], []
        for kind, start, end, holding, expected in windows:
            points = [(stamp, q) for stamp, q in setpoints if start <= stamp <= end]
            jaws = [(stamp, value) for stamp, value in commands if start <= stamp <= end]
            if [value for _, value in jaws] != expected:
                raise ValueError(f'Missing or unexpected expert gripper commands for {kind}')
            if not points:
                raise ValueError(f'No dispatched expert setpoints for {kind}')
            local_grid = np.arange(start, points[-1][0] + 1, step, dtype=np.int64)
            if len(local_grid) < 2:
                raise ValueError(f'No full action interval for {kind}')
            waits = [(name, stamp) for name, stamp in target_waits if start <= stamp <= end]
            action, usable = servo_actions(planner, points, joint_samples['/arm/joint_states'],
                                           local_grid, jaws, holding, waits, events, max_age_ms)
            grids.append(local_grid[:-1])
            labels.append(action)
            masks.append(usable)
        decision_times = np.concatenate(grids)
        actions = np.concatenate(labels)
        action_masks['action_valid'] = np.concatenate(masks)
        action_masks['segment_id'] = np.repeat(np.arange(len(grids)), [len(grid) for grid in grids])
    else:
        continuous = 'carry_start' in events
        transfer_event = 'carry_start' if continuous else 'target_visible'
        required = ('start', 'grasp', transfer_event, 'release', 'task_end', 'inspection')
        if servo:
            required = ('start', 'grasp', 'carry_start', 'target_visible', 'release', 'task_end', 'inspection')
        if not (all(k in events for k in required) and result in ('success', 'failure', 'unknown')):
            raise ValueError('Missing synchronized episode metadata (legacy or incomplete recording)')
        if any(events[a] > events[b] for a, b in zip(required, required[1:])):
            raise ValueError('Episode events out of order')
        if not servo and (len(trajectories) != (2 if continuous else 3) or trajectories.keys() - starts.keys()):
            raise ValueError('Missing goal or driver start for pickup, lift or placement')
        if [v for _, v in commands] != [1, 0]:
            raise ValueError('Missing or unexpected gripper commands')
        grid = np.arange(events['start'], events['task_end'] + 1, step, dtype=np.int64)
        if len(grid) < 2:
            raise ValueError('Empty episode')
        decision_times = grid[:-1]
        if servo:
            actions, action_masks['action_valid'] = servo_actions(
                planner, setpoints, joint_samples['/arm/joint_states'], grid, commands, False,
                target_waits, events, max_age_ms)
        else:
            poses, segments = planned_poses(planner, trajectories, starts, grid)
            grip = (grid[1:] >= commands[0][0]) & (grid[1:] < commands[1][0])
            actions = cartesian_actions(np.asarray(poses), grip)
    actions = actions.astype(np.float32)
    _, receipts, captures, valid = causal_samples(frames, decision_times, max_age_ms, 'RGB')
    observations = {}
    for topic, samples in joint_samples.items():
        prefix, _ = JOINT_STREAMS[topic]
        idx, received, measured, fresh = causal_samples(samples, decision_times, max_age_ms, topic)
        observations[f'{prefix}_position'] = np.asarray([s[2] for s in samples], dtype=np.float32)[idx]
        observations[f'{prefix}_receipt_ns'] = received
        observations[f'{prefix}_stamp_ns'] = measured
        observations[f'{prefix}_valid'] = fresh
    if dagger and not (valid & action_masks['action_valid'] & observations['joint_valid']).any():
        raise ValueError('No synchronized expert correction rows')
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
        np.savez(root / 'steps.npz', time_ns=decision_times, receipt_ns=receipts, capture_ns=captures,
                 valid=valid, action=actions, **action_masks, **observations)
        metadata = dict(task='Place the cube on the target', result=result, fps=hz, max_age_ms=max_age_ms,
                        events_ns=events, rows=len(actions), stale_rows=int((~valid).sum()))
        if servo:
            metadata['expert'] = 'servol'
        if dagger:
            phases = [window[0] for window in windows]
            metadata['intervention'] = phases[0] if len(phases) == 1 else 'grasp_and_place'
            metadata['correction_phases'] = phases
        elif not servo and turn_offset_ns is not None:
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

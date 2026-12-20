"""Supervised SmolVLA trials with randomized cube reset and automatic return."""
import argparse
from contextlib import closing, contextmanager
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import termios
import threading
import time

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import Vector3Stamped
import numpy as np
from rcl_interfaces.srv import GetParameters, SetParametersAtomically
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from .collect import START_VIEW_TRIALS
from .detection import CUBE
from .episode import placement_inside
from .node import (CUBE_GRASP_TARGET, MissingSurveyDetection, StartPlanRejected,
                   WaitTimeout, resolve, run_node, wait)
from .random_start import random_start
from .reset import reset, reset_view
from .servo_motion import ServoMotion
from .servol_expert import starting_poses
from .servol_safety import components
from .table_camera import DEPTH, RGB, edge_clearances, table_bounds, workspace_file
from .views import camera_model
from .vla_provider import ARM, MAX_AGE_NS, Predictor, Provider, stamp_ns

CHECKPOINT = Path('weights/all_real')
SETTLED = ('idle', 'torque_contact', 'position_reached')


def write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def service(node, kind, path, request):
    client = node.create_client(kind, path)
    try:
        if not client.wait_for_service(timeout_sec=3.):
            raise RuntimeError(f'Unavailable service: {path}')
        return resolve(client.call_async(request), 4.)
    finally:
        node.destroy_client(client)


def set_depth(node, enabled):
    param = Parameter('depth_active', value=enabled).to_parameter_msg()
    result = service(node, SetParametersAtomically, '/zed_stereo_depth/set_parameters_atomically',
                     SetParametersAtomically.Request(parameters=[param])).result
    if not result.successful:
        raise RuntimeError(f'Cannot switch depth. Launch with zed_depth:=true. {result.reason}')


@contextmanager
def rgb_only(node):
    try:
        set_depth(node, False)
        yield
    finally:
        set_depth(node, True)


def check_workspace(motion):
    n = motion.node
    workspace = json.loads(workspace_file().read_text())
    if workspace != n.planner.workspace:
        raise RuntimeError('Table calibration changed during the session. Restart bringup and evaluation.')
    center, half, yaw, _ = table_bounds(workspace, tcp_projection=True)
    expected = [*center, *half, yaw, motion.table.height(center), *motion.table.slope]
    for path, key in [('/servol_safety/', 'workspace'), (ARM, 'servol.workspace')]:
        values = service(n, GetParameters, path+'get_parameters', GetParameters.Request(names=[key])).values
        if not values or len(values[0].double_array_value) != 8 or not np.allclose(
                values[0].double_array_value, expected, rtol=0., atol=1e-8):
            raise RuntimeError(f'{path} does not match the taught table. Restart bringup.')


def jaw_state(status, fields):
    if status.message not in SETTLED:
        return None
    pos = int(fields['position'])
    if fields['torque_reached'] == '1':
        if 500 < pos < CUBE_GRASP_TARGET:
            return 'holding'
    elif fields['position_reached'] == '1':
        if 0 <= pos < 100:
            return 'open'
        if abs(pos-CUBE_GRASP_TARGET) < 100:
            return 'empty'
    return 'uncertain'


def settled(node):
    state = wait(lambda: jaw_state(*node.grip_state()), 18., 'Gripper did not settle')
    if state == 'uncertain':
        raise RuntimeError('Ambiguous jaw feedback. Check the cube and gripper manually.')
    return state


def require_open(node):
    if settled(node) != 'open':
        raise RuntimeError('Expected open, empty jaws')


def wait_for_target(motion, start, report):
    """Keep the evaluator idle until the operator explicitly starts this trial."""
    node = motion.node
    motion.wait_idle(node.get_clock().now().nanoseconds)
    require_open(node)
    if motion.table.distance(motion.feedback()[0]) < .13:
        raise RuntimeError('Expected a raised overview before target placement')
    report['phase'] = 'target_setup'
    started = time.monotonic()
    # Discard input entered while the robot was still moving.
    termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    token = f"start {report['trial']}"
    print('Evaluator paused at the overview. Use the cell safeguards before placing the target. '
          'Keep clear during policy, recovery and the next automatic reset.', flush=True)
    while True:
        reply = input(f'Once everyone is clear and the cell is ready, type "{token}" to run or q to quit: ')
        if reply.strip().lower() == token:
            break
        if reply.strip().lower() == 'q':
            raise EOFError('Operator ended evaluation before policy start')
    report['target_wait_s'] = time.monotonic() - started
    confirmed = node.get_clock().now().nanoseconds
    check_workspace(motion)
    motion.wait_idle(confirmed)
    require_open(node)
    node.sample('/joint_states', confirmed * 1e-9)
    node.check_start(start)
    node.sample(RGB, confirmed * 1e-9)

    # Detections are metadata only. Never aim the robot at a manually placed target.
    def observed(name):
        msg = node.fresh('/ci05_vision/' + name, confirmed * 1e-9)
        if msg is not None:
            try:
                point, yaw = node.pose(msg, name)
                if math.isfinite(yaw):
                    return point, yaw
            except ValueError:
                pass
        return None, None

    cube, yaw = observed('cube')
    target, _ = observed('target')
    return cube, yaw, target


def prepare(motion, report, anchors):
    node = motion.node
    skip_reset = report['skip_reset']
    manual = report.get('manual_target', False)
    optional = manual or report.get('optional_target', False)
    if anchors:
        first = (report['trial'] - 1) % len(anchors)
        anchors = anchors[first:] + anchors[:first]
        report['preferred_reset_near'] = anchors[0]
    if skip_reset and motion.table.distance(motion.feedback()[0]) < .13:
        raise ValueError('Use --skip-reset only from a raised overview')
    if not skip_reset:
        for i in range(START_VIEW_TRIALS):
            try:
                paper = None if optional else node.fresh('/ci05_vision/target')
                avoid = node.pose(paper, 'target')[0][:2] if paper is not None else None
                # The previous placement can occlude the paper. Reset still requires
                # a measured cube. Reacquire the scene before policy action.
                selected = reset(node, avoid=avoid, near=report.get('preferred_reset_near'),
                                 alternatives=anchors[1:], refine=True)
                if selected is not None:
                    report['reset_near'] = selected
                break
            except MissingSurveyDetection:
                if i+1 == START_VIEW_TRIALS:
                    raise
                require_open(node)
                for attempt in range(START_VIEW_TRIALS):
                    try:
                        random_start(node, optional_target=optional)
                        break
                    except StartPlanRejected:
                        if attempt+1 == START_VIEW_TRIALS:
                            raise
        require_open(node)
    for i in range(START_VIEW_TRIALS):
        try:
            if not skip_reset:
                arrived = random_start(node, optional_target=optional)
                node.sample('/joint_states', arrived)
            if abs(node.joints()[-1]) > np.deg2rad(12.):
                raise StartPlanRejected('Expected a neutral wrist in the starting view')
            if not manual:
                cube, yaw, target = starting_poses(motion, optional_target=optional)
                if not optional and np.linalg.norm(cube[:2]-target[:2]) < .10:
                    raise ValueError('Cube starts too close to the target. Reposition it before testing.')
            node.planner.clear_previous_cube()
            node.planner.objects = []
            start = node.joints()
            break
        except (StartPlanRejected, MissingSurveyDetection):
            if skip_reset or i+1 == START_VIEW_TRIALS:
                raise
    if manual:
        cube, yaw, target = wait_for_target(motion, start, report)
    return start, cube, yaw, target


class TimedOutput:
    """Only the main-thread policy executor can publish through these handles."""
    def __init__(self, publisher, deadline):
        self.publisher = publisher
        self.topic_name = publisher.topic_name
        self.deadline = deadline

    def get_subscription_count(self):
        return self.publisher.get_subscription_count()

    def publish(self, message):
        if time.monotonic() >= self.deadline:
            raise Deadline
        self.publisher.publish(message)


class Deadline(Exception):
    pass


class TrialProvider(Provider):
    """Wrap the deployed provider with trial logging and optional local constraints."""
    def __init__(self, motion, predictor, deadline, report):
        self.motion = motion
        self.report = report
        self.terminal = None
        self.contact_z = None
        self.resumed_ns = 0
        outputs = tuple(TimedOutput(p, deadline) for p in (motion.steps, motion.node.command))
        super().__init__(predictor=predictor, outputs=outputs)
        self.dispatched = {}
        self.create_subscription(Vector3Stamped, '/servol_safety/table_correction', self.table_correction, 10)

    def table_correction(self, msg):
        prediction = self.dispatched.get(stamp_ns(msg))
        if prediction is not None and msg.header.frame_id == 'base_link':
            prediction['table_raise_mm'] = msg.vector.z * 1000.

    def closing_jaws(self):
        if self.report.get('full_duration'):
            commands = self.report['jaw_commands']
            return bool(commands) and 'settled' not in commands[-1]
        # Local probes wait for contact or an empty grasp before moving again.
        return (self.report.get('local_only', False) and bool(self.report['jaw_commands'])
                and not self.report.get('grasp_confirmed'))

    def check_acknowledgments(self, now):
        # A local close suspends arm publication.
        # Bound that wait separately, then allow one normal ACK interval to resume.
        if self.closing_jaws():
            if now - self.report['jaw_commands'][-1]['time_ns'] > 5_000_000_000:
                raise RuntimeError('Gripper did not settle during jaw command')
            return
        if self.report['acks'] and now - max(self.last_accepted_stamp, self.resumed_ns) > 2_000_000_000:
            raise RuntimeError('Lost ServoL acknowledgments')

    def decide(self):
        if self.terminal is None and not self.closing_jaws():
            super().decide()

    def hold_between_results(self):
        if self.terminal is None and not self.closing_jaws():
            super().hold_between_results()

    def collect(self):
        if self.future is None or not self.future.done():
            return
        action = self.future.result()
        if self.closing_jaws():
            self.future = None
            return
        if self.report.get('local_only'):
            if np.linalg.norm(action[:3]) > .020 or np.linalg.norm(action[3:6]) > .10:
                raise RuntimeError('Policy step exceeds the local probe limit')
            self.motion.feedback()  # Require fresh measured TCP before dispatch.
        stamp = self.decision.nanoseconds
        before = self.last_motion_stamp
        super().collect()
        completed = self.get_clock().now().nanoseconds
        step = dict(
            decision_ns=stamp, image_ns=self.last_used, action=action,
            latency_ms=(completed-stamp)/1e6, rgb_age_ms=(completed-self.last_used)/1e6,
            published=self.last_motion_stamp != before)
        if step['published']:
            step.update(dispatch_ns=self.last_motion_stamp, table_raise_mm=None, accepted=False)
            self.dispatched[self.last_motion_stamp] = step
        self.report['predictions'].append(step)

    def command_jaws(self, target, now):
        if self.report.get('local_only') and not target and self.report.get('grasp_confirmed'):
            if self.motion.table.distance(self.motion.feedback()[0]) > .09:
                raise RuntimeError('Release requested above the local probe limit')
        if not super().command_jaws(target, now):
            return False
        self.report['jaw_commands'].append(dict(time_ns=now, target=target))
        if self.closing_jaws():
            self.next_decision = 0
        if target == 0 and not self.report.get('full_duration'):
            self.terminal = 'release_requested'
        return True

    def grip_diagnostics(self, msg):
        super().grip_diagnostics(msg)
        state, _ = self.status(msg, MAX_AGE_NS)
        if not state or not self.report['jaw_commands']:
            return
        kind = jaw_state(msg.status[0], state)
        if self.report.get('full_duration'):
            command = self.report['jaw_commands'][-1]
            if kind == 'uncertain':
                raise RuntimeError('Ambiguous gripper state during trial')
            if 'settled' in command:
                if command['settled'] == 'holding' and kind in ('open', 'empty'):
                    raise RuntimeError('Lost confirmed grip contact during carry')
                return
            expected = ('holding', 'empty') if command['target'] else ('open',)
            if kind not in expected or stamp_ns(msg) <= command['time_ns']:
                return
            self.resumed_ns = self.get_clock().now().nanoseconds
            command.update(settled=kind, settled_ns=self.resumed_ns)
            if kind == 'holding':
                self.contact_z = float(self.motion.table.distance(self.motion.feedback()[0]))
                self.report.update(grasp_confirmed=True, grasp_confirmed_ns=self.resumed_ns,
                                   contact_tcp_height_m=self.contact_z)
                command['lift_m'] = 0.
            else:
                self.contact_z = None
            return
        if kind == 'holding':
            if self.closing_jaws():
                self.resumed_ns = self.get_clock().now().nanoseconds
                self.report['grasp_confirmed_ns'] = self.resumed_ns
            self.report['grasp_confirmed'] = True
        if (self.contact_z is None and state['torque_reached'] == '1'
                and 500 < int(state['position']) < CUBE_GRASP_TARGET):
            self.contact_z = float(self.motion.table.distance(self.motion.feedback()[0]))
            self.report['contact_tcp_height_m'] = self.contact_z
        elif kind == 'empty':
            self.terminal = 'missed_grasp'
        elif kind == 'uncertain':
            raise RuntimeError('Ambiguous gripper state during trial')

    def accepted(self, msg):
        super().accepted(msg)
        if msg.header.frame_id == 'base_link':
            point, axes = components(msg.pose)
            self.report['acks'] += 1
            step = self.dispatched.get(stamp_ns(msg))
            if step is not None:
                step['accepted'] = True
                step['accepted_m'] = point.tolist()
                step['accepted_xyzw'] = axes.as_quat().tolist()


def rollout(motion, predictor, timeout, report):
    node = motion.node
    motion.ready()
    require_open(node)
    started = time.monotonic()
    deadline = started + timeout
    report.update(policy_start_ns=node.get_clock().now().nanoseconds, predictions=[],
                  acks=0, jaw_commands=[], measured_tcp=[], max_lift_m=0., reason='interrupted')
    provider = TrialProvider(motion, predictor, deadline, report)
    try:
        with SingleThreadedExecutor() as executor:
            executor.add_node(provider)
            next_check = started
            while provider.terminal is None:
                now = time.monotonic()
                if now >= deadline:
                    raise Deadline
                if now >= next_check:
                    motion.ready()
                    point, axes = motion.feedback()
                    report['measured_tcp'].append(dict(
                        sampled_ns=node.get_clock().now().nanoseconds,
                        xyz_m=point.tolist(), xyzw=axes.as_quat().tolist()))
                    if provider.contact_z is not None:
                        height = float(motion.table.distance(point))
                        report['max_lift_m'] = max(report['max_lift_m'], height-provider.contact_z)
                        if report.get('full_duration'):
                            command = report['jaw_commands'][-1]
                            if command.get('settled') == 'holding':
                                command['lift_m'] = max(command['lift_m'], height-provider.contact_z)
                    if now-started > 5. and not report['acks']:
                        raise RuntimeError('No accepted ServoL commands in 5 s. Check camera and driver.')
                    provider.check_acknowledgments(node.get_clock().now().nanoseconds)
                    next_check = now + .05
                executor.spin_once(timeout_sec=min(.02, deadline-now))
            report['reason'] = provider.terminal
    except Deadline:
        report['reason'] = 'timeout'
    finally:
        # The predictor has no ROS handles. A late future can never dispatch a command.
        report['policy_end_ns'] = node.get_clock().now().nanoseconds
        report['duration_s'] = round(time.monotonic()-started, 3)
        provider.pool.shutdown(wait=False, cancel_futures=True)
        provider.destroy_node()
    stopped = node.get_clock().now().nanoseconds
    motion.wait_idle(stopped)
    node.sample('/ctag2f90_driver/diagnostics', stopped*1e-9)
    if provider.future is not None and not provider.future.cancelled():
        try:
            provider.future.result(timeout=3.)
        except TimeoutError as error:
            raise RuntimeError('Stuck inference worker') from error
    return settled(node)


def vertical(motion, height, holding=False):
    node, table = motion.node, motion.table
    q, opening = node.joints(), node.opening()
    tcp = node.planner.frames(q, opening)[0]['gripper_tcp']
    goal = tcp[:3, 3].copy()
    goal[2] = table.height(goal[:2]) + height
    if abs(goal[2]-tcp[2, 3]) < .006:
        return
    path = node.planner.line(q, goal, tcp[:3, :3], table, opening)
    node.planner.check_work_surface(path, opening, table)
    if holding:
        # Without a measured grasp transform reserve a 40 mm half-extent around the TCP.
        for sample in path[0]:
            frame = node.planner.frames(sample, opening)[0]['gripper_tcp']
            point = frame[:3, 3]
            lower = release_height(motion, point, frame[:3, :3])
            if (np.linalg.norm(point[:2]-goal[:2]) > .003 or
                    point[2] < table.height(point[:2]) + lower - .002):
                raise ValueError('Held cube recovery path exceeds bounds')
    guard = node.holding if holding else None
    arrived = node.move('Lower held cube' if holding else 'Lift clear of cube', path,
                        table=table, opening=opening, guard=guard, stop_when=guard, reduced_speed=True)
    node.sample('/joint_states', arrived)
    node.sample(ARM+'servol_tcp', arrived)


def release_height(motion, point, axes):
    center, half, _, basis = motion.bounds
    if min(edge_clearances(point[:2], center, half, basis)) < .09:
        raise RuntimeError('Held cube too near the table edge. Operator recovery required.')
    if -(axes[:, 2] @ motion.table.normal) < .90:
        raise RuntimeError('Wrist too tilted for vertical recovery. Operator recovery required.')
    return (.005 + CUBE * np.abs(motion.table.normal @ axes).sum()) / motion.table.normal[2]


def lower_held(motion, report):
    node = motion.node
    point, axes = motion.feedback()
    height = release_height(motion, point, axes.as_matrix())
    report['recovery_start_tcp'] = point.tolist()
    if point[2] > motion.table.height(point[:2]) + height:
        vertical(motion, height, holding=True)
    point, axes = motion.feedback()
    bound = release_height(motion, point, axes.as_matrix())
    if point[2] > motion.table.height(point[:2]) + bound + .007 or settled(node) != 'holding':
        raise RuntimeError('Cannot confirm low, held cube. Check manually.')
    report['recovery_release_tcp'] = point.tolist()
    node.grip('Release timed-out cube over the table', 0, motion.table, node.holding)
    report['recovery'] = 'lowered_and_opened'


def recover(motion, jaws, report):
    node = motion.node
    motion.ready()
    if settled(node) != jaws:
        raise RuntimeError('Gripper state changed after the policy stopped')
    if jaws == 'holding':
        if report['reason'] != 'timeout':
            raise RuntimeError('Release unconfirmed. Check held cube manually.')
        lower_held(motion, report)
    elif jaws == 'empty':
        node.grip('Reopen empty jaws', 0, motion.table, require_empty=True)
        report['recovery'] = 'opened_empty'
    require_open(node)
    point, _ = motion.feedback()
    if motion.table.distance(point) < .13:
        vertical(motion, .15)


def inspect(motion, report):
    node = motion.node
    if report['target'] is None:
        report['inspection_skipped'] = 'No initial target pose. Check from the return view.'
        return 'unknown'
    q, opening = node.joints(), node.opening()
    tcp = node.planner.frames(q, opening)[0]['gripper_tcp']
    try:
        xyz = reset_view(node, tcp, motion.table, np.asarray(report['target'])[:2])
        path = node.planner.line(q, xyz, tcp[:3, :3], motion.table, opening)
    except (ValueError, MissingSurveyDetection) as error:
        report['inspection_skipped'] = str(error)
        return 'unknown'
    arrived = node.move('Inspect target', path, table=motion.table, opening=opening)
    node.sample('/joint_states', arrived)
    return observe_result(node, arrived, report)


def observe_result(node, arrived, report):
    try:
        cube, angle = node.settled_pose('cube', arrived)
        target, yaw = node.settled_pose('target', arrived)
    except WaitTimeout:
        return 'unknown'
    except ValueError as error:
        if not report.get('manual_target'):
            raise
        report['inspection_skipped'] = str(error)
        return 'unknown'
    report.update(final_cube=cube.tolist(), final_cube_yaw=angle,
                  final_target=target.tolist(), final_target_yaw=yaw,
                  error_mm=float(1000*np.linalg.norm(cube[:2]-target[:2])))
    return verdict(cube, angle, target, yaw, report)


def policy_released(report):
    if not report.get('full_duration'):
        return report['reason'] == 'release_requested'
    commands = report['jaw_commands']
    return (report['reason'] == 'timeout' and report['jaws_at_stop'] == 'open'
            and bool(commands) and commands[-1]['target'] == 0)


def verdict(cube, angle, target, yaw, report):
    if not policy_released(report) or not placement_inside(cube, angle, target, yaw):
        return 'failure'
    if report.get('full_duration'):
        commands = report['jaw_commands']
        if len(commands) < 2 or commands[-2].get('lift_m', 0.) < .035:
            return 'unknown'
    if not report.get('grasp_confirmed') or report['max_lift_m'] < .035:
        return 'unknown'
    return 'success'


@contextmanager
def video(node, directory, report, enabled):
    """Sample the latest wrist image off the executor thread. Exclude automatic recovery."""
    if not enabled:
        yield
        return
    stop = threading.Event()
    report['video_stamps_ns'] = []

    def record():
        try:
            bridge = CvBridge()
            with subprocess.Popen([
                    'ffmpeg', '-loglevel', 'error', '-nostdin', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                    '-s', '640x360', '-r', '10', '-i', '-', '-an', '-c:v', 'libx264', '-threads', '2',
                    '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                    str(directory / 'policy.mp4')], stdin=subprocess.PIPE) as encoder:
                tick = time.monotonic()
                while not stop.is_set():
                    msg = node.fresh(RGB)
                    if msg is not None:
                        frame = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                        if frame.shape != (360, 640, 3):
                            raise ValueError(f'Unexpected wrist RGB shape {frame.shape}')
                        encoder.stdin.write(frame.tobytes())
                        report['video_stamps_ns'].append(stamp_ns(msg))
                    tick = max(tick + .1, time.monotonic())
                    stop.wait(max(0., tick-time.monotonic()))
            if encoder.returncode or not report['video_stamps_ns']:
                raise RuntimeError('No valid video')
        except Exception as error:
            report['video_error'] = str(error)

    thread = threading.Thread(target=record, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=2.)
        if thread.is_alive():
            report['video_error'] = 'Encoder flush timeout'


def snapshot(node, path, report):
    try:
        msg = node.sample(RGB, node.get_clock().now().nanoseconds*1e-9, timeout=1.)
        if not cv2.imwrite(str(path), CvBridge().imgmsg_to_cv2(msg, desired_encoding='bgr8')):
            raise RuntimeError('Image write failed')
    except Exception as error:
        report[path.stem + '_error'] = str(error)


def can_reset_from_inspection(motion, args, report):
    if (not args.fast_reset or report['trial'] >= args.trials or
            'final_cube' not in report or 'final_target' not in report):
        return False
    # Stay in the close survey range used by reset(). It will acquire a
    # fresh pose itself, including after any delay between trials.
    height = motion.table.distance(motion.feedback()[0])
    return .10 <= height <= .30 and motion.node.fresh('/ci05_vision/cube') is not None


def trial(motion, predictor, args, folder, report):
    setup_start = time.monotonic()
    node = motion.node
    check_workspace(motion)
    motion.wait_idle(node.get_clock().now().nanoseconds)
    require_open(node)
    node.sample(DEPTH, node.get_clock().now().nanoseconds*1e-9)
    start, cube, yaw, target = prepare(motion, report, args.reset_near or [])
    report.update(start_joints=start.tolist(), start_cube=cube.tolist() if cube is not None else None, start_yaw=yaw,
                  target=target.tolist() if target is not None else None)
    motion.wait_idle(node.get_clock().now().nanoseconds)
    snapshot(node, folder / 'before.jpg', report)
    with rgb_only(node):
        node.sample(RGB, node.get_clock().now().nanoseconds*1e-9)
        report.update(outcome='aborted', phase='policy',
                      setup_s=time.monotonic() - setup_start - report.get('target_wait_s', 0.))
        write_json(folder / 'result.json', report)
        print('Running SmolVLA', flush=True)
        with video(node, folder, report, not args.no_video):
            jaws = rollout(motion, predictor, args.timeout, report)
        if jaws == 'holding':
            report['grasp_confirmed'] = True
        report.update(jaws_at_stop=jaws, phase='recovery')
        report['outcome'] = 'unknown' if policy_released(report) else 'failure'
        write_json(folder / 'result.json', report)
    print(f"Policy stopped ({report['reason']}), jaws {jaws}", flush=True)
    recover(motion, jaws, report)
    if policy_released(report) and not report.get('manual_target'):
        report['phase'] = 'inspection'
        report['outcome'] = inspect(motion, report)
        snapshot(node, folder / 'inspection.jpg', report)
    report['phase'] = 'return'
    write_json(folder / 'result.json', report)
    motion.wait_idle(node.get_clock().now().nanoseconds)
    require_open(node)
    if can_reset_from_inspection(motion, args, report):
        report['return_skipped'] = 'next_reset_from_inspection'
        snapshot(node, folder / 'after.jpg', report)
        report['phase'] = 'complete'
        return
    if np.max(abs(start - node.joints())) > .004:
        arrived = random_start(node, return_joints=start, optional_target=report['optional_target'])
        node.sample('/joint_states', arrived)
    else:
        arrived = node.get_clock().now().nanoseconds*1e-9
    motion.wait_idle(node.get_clock().now().nanoseconds)
    error = float(np.max(abs(start - node.joints())))
    report['return_error_rad'] = error
    if not math.isfinite(error) or error > .015:
        raise RuntimeError(f'Start pose not confirmed ({error:.4f} rad)')
    report['returned'] = True
    snapshot(node, folder / 'after.jpg', report)
    if report['outcome'] == 'unknown' and 'final_cube' not in report:
        report['outcome'] = observe_result(node, arrived, report)
    report['phase'] = 'complete'


COLUMNS = ('trial', 'outcome', 'reason', 'duration_s', 'grasp_confirmed', 'max_lift_m',
           'error_mm', 'published', 'acks', 'latency_p50_ms', 'latency_p95_ms',
           'jaws_at_stop', 'recovery', 'returned', 'phase', 'skip_reset', 'error', 'video_error',
           'return_skipped', 'setup_s', 'total_s', 'manual_target', 'target_wait_s')


def run_trials(motion, predictor, args, directory):
    started = 0
    outcomes = dict(success=0, failure=0, unknown=0, aborted=0, setup_error=0)
    with (directory / 'summary.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, extrasaction='ignore')
        writer.writeheader()
        for index in range(1, args.trials+1):
            folder = directory / f'trial_{index:03d}'
            folder.mkdir()
            print(f'Trial {index}/{args.trials}  {folder}', flush=True)
            report = dict(trial=index, skip_reset=args.skip_reset and index == 1, phase='setup',
                          local_only=getattr(args, 'local_only', False),
                          optional_target=getattr(args, 'optional_target', False),
                          manual_target=getattr(args, 'manual_target', False),
                          full_duration=getattr(args, 'full_duration', False),
                          outcome='setup_error', grasp_confirmed=False, returned=False, recovery='none')
            trial_start = time.monotonic()
            try:
                trial(motion, predictor, args, folder, report)
            except EOFError:
                if report['phase'] != 'target_setup':
                    raise
                report['outcome'] = 'cancelled'
                outcomes['cancelled'] = 0
                return
            except BaseException as error:
                report['error'] = f'{type(error).__name__}: {error}'
                raise
            finally:
                report['total_s'] = time.monotonic() - trial_start
                predictions = report.get('predictions', [])
                if predictions:
                    latency = [p['latency_ms'] for p in predictions]
                    report['published'] = sum(p['published'] for p in predictions)
                    report['latency_p50_ms'], report['latency_p95_ms'] = np.percentile(latency, [50, 95]).tolist()
                write_json(folder / 'result.json', report)
                writer.writerow(report)
                stream.flush()
                outcomes[report['outcome']] += 1
                started += 'policy_start_ns' in report
                rate = outcomes['success']/started if started else None
                write_json(directory / 'summary.json', dict(started=started, outcomes=outcomes,
                                                             confirmed_success_rate=rate))
                print(f"{report['outcome']} ({report['phase']}) | confirmed successes "
                      f"{outcomes['success']}/{started} started trials", flush=True)
                if 'video_error' in report:
                    print('Video warning:', report['video_error'], flush=True)


def evaluate(node, args):
    node.timed_turns = args.timed_turns or args.fast_reset
    node.planner.continuous_turns = args.fast_reset
    motion = ServoMotion(node, ((2.5, 0., .05),)*2)
    for topic in (DEPTH, RGB):
        node.subscribe(Image, topic, qos_profile_sensor_data)
    motion.start()
    check_workspace(motion)
    require_open(node)
    set_depth(node, True)
    node.sample(DEPTH, node.get_clock().now().nanoseconds*1e-9)
    mount, intrinsics = camera_model(node)
    directory = args.output.resolve() / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    directory.mkdir(parents=True)
    print('Evaluation directory:', directory, flush=True)
    run = args.run_dir.resolve()
    with (run / 'model.safetensors').open('rb') as weights:
        digest = hashlib.file_digest(weights, 'sha256').hexdigest()
    write_json(directory / 'session.json', dict(
        checkpoint=str(run), sha256=digest, workspace=node.planner.workspace,
        tcp_to_optical=mount.tolist(), k=intrinsics[0].tolist(), dist=intrinsics[1].tolist(),
        fast_attention=True, denoise_steps=1, exec_steps=1, timeout_s=args.timeout, trials=args.trials,
        timed_turns=node.timed_turns, fast_reset=args.fast_reset, optional_target=args.optional_target,
        full_duration=args.full_duration, local_only=args.local_only, manual_target=args.manual_target,
        object_radius_limit_m=None))
    model = Path('smolvla_ci05').resolve()
    os.environ.update(CI05_SMOLVLA_FAST_ATTENTION='1', CI05_SMOLVLA_DENOISE_STEPS='1', HF_HUB_OFFLINE='1')
    print('Warming up SmolVLA before moving', flush=True)
    with closing(Predictor(model/'policy-python', model, run)) as predictor:
        run_trials(motion, predictor, args, directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', required=True,
                        help='Authorize physical motion for the entire supervised series')
    parser.add_argument('--trials', type=int, default=1)
    parser.add_argument('--timeout', type=float, default=45., help='Policy deadline in seconds per trial')
    parser.add_argument('--full-duration', action='store_true',
                        help='Continue after misses and releases until the deadline. Safety stops still apply.')
    parser.add_argument('--skip-reset', action='store_true',
                        help='Use current cube and overview for trial 1 only')
    parser.add_argument('--local-only', action='store_true',
                        help='Limit step size and release height and wait for jaw closure. '
                             'No distance cutoff around the cube or target.')
    parser.add_argument('--optional-target', action='store_true',
                        help='Allow a missing or nearby paper target during setup. Always require cube detection.')
    parser.add_argument('--manual-target', action='store_true',
                        help='Pause at the overview after each automatic cube reset for target placement. '
                             'Implies --optional-target --full-duration --local-only. Score from the return view.')
    parser.add_argument('--reset-near', type=float, nargs=2, action='append', metavar=('X', 'Y'),
                        help='Sample within +/-20 mm in table axes around base XY in metres. Repeated regions '
                             'rotate by trial, trying the next if no sample fits.')
    parser.add_argument('--timed-turns', action='store_true',
                        help='Use reduced-speed timed joint trajectories for checked turns instead of native MoveJ')
    parser.add_argument('--fast-reset', action='store_true',
                        help='Stream each checked turn continuously at reduced speed and reuse close inspection '
                             'views between trials. Implies --timed-turns.')
    parser.add_argument('--no-video', action='store_true', help='Save still images without encoding MP4')
    parser.add_argument('--run-dir', type=Path, default=CHECKPOINT)
    parser.add_argument('--output', type=Path, default=Path('evaluations_smolvla'))
    args = parser.parse_args()
    if args.manual_target:
        if not sys.stdin.isatty():
            parser.error('--manual-target requires an interactive terminal for every trial')
        args.optional_target = args.full_duration = args.local_only = True
        print('Manual target mode. Keep clear now. The robot will prepare the scene before each prompt.',
              flush=True)
    if args.reset_near and (args.skip_reset or not np.isfinite(args.reset_near).all()):
        parser.error('Use finite reset locations without --skip-reset')
    if args.trials < 1 or not math.isfinite(args.timeout) or args.timeout <= 0.:
        parser.error('Expected a positive trial count and finite positive timeout')
    if not args.no_video and not shutil.which('ffmpeg'):
        parser.error('Install ffmpeg or use --no-video')
    if args.local_only:
        print('--local-only limits steps and release height. The cube and target do not bound travel.', flush=True)
    run_node(lambda node: evaluate(node, args), True, 'eval_smolvla', planned=True, native_only=True)

"""Record supervised TurboVLA rollouts and expert interventions in one bag."""
import argparse
from contextlib import ExitStack, contextmanager
import json
import math
from pathlib import Path
from select import select
import os
import signal
import subprocess
import sys
import termios
from threading import Lock
import time
import tty

import numpy as np
from geometry_msgs.msg import PointStamped, PoseStamped
from rcl_interfaces.srv import SetParametersAtomically
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import UInt16

from .dagger_supervisor import Disagreement, carry_approach
from .detection import CUBE
from .episode import at
from .node import ARM_DIAGNOSTICS, CUBE_GRASP_TARGET, MissingSurveyDetection, resolve, run_node, wait
from .recording import DAGGER_ARM, DAGGER_JAWS, record_episode, recording_path
from .servo_motion import ServoMotion
from .servol_expert import (
    check_object, grasp_approach, pick_cube, place_cube, retreat_until_visible, starting_poses, target_in_view, transfer,
)
from .table_camera import DEPTH
from .views import camera_model
from .vla_provider import ARM, JAWS, MAX_AGE_NS, RAW, stamp_ns


PREVIEW = '/dagger_policy/tcp_delta'
ZED_NODE = 'zed_stereo_depth'


class PolicyGate:
    def __init__(self, motion):
        self.motion = motion
        self.node = motion.node
        self.lock = Lock()
        self.enabled = False
        self.started = 0
        self.step = self.jaw_intervention = None
        self.node.create_subscription(PoseStamped, DAGGER_ARM, self.arm, 1)
        self.node.create_subscription(UInt16, DAGGER_JAWS, self.gripper, 1)

    def start(self, jaw_intervention=None):
        with self.lock:
            self.started = self.node.get_clock().now().nanoseconds
            self.step = None
            self.jaw_intervention = jaw_intervention
            self.intervene = False
            self.enabled = True

    def stop(self):
        with self.lock:
            self.enabled = False
            return self.node.get_clock().now().nanoseconds

    def exclusive(self):
        return all(pub.get_subscription_count() and self.node.count_publishers(pub.topic_name) == 1
                   for pub in (self.motion.steps, self.node.command))

    def arm(self, msg):
        with self.lock:
            stamp = stamp_ns(msg)
            age = self.node.get_clock().now().nanoseconds - stamp
            if self.enabled and stamp >= self.started and 0 <= age <= MAX_AGE_NS and self.exclusive():
                self.step = msg, self.node.latest.get(ARM + 'servol_accepted')
                self.motion.steps.publish(msg)

    def gripper(self, msg):
        with self.lock:
            if self.enabled and msg.data in (0, CUBE_GRASP_TARGET) and self.exclusive():
                if self.jaw_intervention is not None:
                    if msg.data == self.jaw_intervention:
                        self.enabled = False
                        self.intervene = True
                    return
                self.node.bag.command(JAWS, msg)
                self.node.command.publish(msg)


@contextmanager
def policy(args):
    command = [sys.executable, '-c', 'from ci05_pick_place.vla_provider import main; main()',
               '--ros-args', '-p', 'backend:=turbo', '-p', 'execute:=true',
               '-p', f'model_dir:={args.model_dir}', '-p', f'run_dir:={args.run_dir}',
               '-p', f'turbo_python:={args.turbo_python}',
               '-r', '__node:=dagger_policy', '-r', f'{RAW}:={DAGGER_ARM}', '-r', f'{JAWS}:={DAGGER_JAWS}']
    with subprocess.Popen(command, start_new_session=True) as process:
        try:
            yield process
        finally:
            stop_policy(process)


def stop_policy(process):
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=5.)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


@contextmanager
def pause_zed_depth(node):
    zed = next((namespace.rstrip('/') + '/' + name
                for name, namespace in node.get_node_names_and_namespaces() if name == ZED_NODE), None)
    if zed is None:
        yield
        return
    client = node.create_client(SetParametersAtomically, zed + '/set_parameters_atomically')

    def set_depth(active):
        request = SetParametersAtomically.Request(
            parameters=[Parameter('depth_active', value=active).to_parameter_msg()])
        response = resolve(client.call_async(request), 4.)
        if not response.result.successful:
            raise RuntimeError(f'Cannot switch ZED runtime depth. Restart bringup with the updated camera node. '
                               f'{response.result.reason}')

    try:
        if not client.wait_for_service(timeout_sec=2.):
            raise RuntimeError('ZED runtime depth service unavailable')
        try:
            set_depth(False)
        except BaseException:
            # A timed-out request may still have reached the camera.
            try:
                set_depth(True)
            except RuntimeError as error:
                node.get_logger().error(f'Could not confirm depth restoration: {error}')
            raise
        node.get_logger().info('ZED depth paused for the policy rollout')
        try:
            yield
        finally:
            set_depth(True)
            node.get_logger().info('ZED depth restored')
    finally:
        node.destroy_client(client)


def pause_policy(node, paused):
    client = node.create_client(SetParametersAtomically, '/dagger_policy/set_parameters_atomically')
    try:
        if not client.wait_for_service(timeout_sec=2.):
            raise RuntimeError('TurboVLA pause service unavailable')
        request = SetParametersAtomically.Request(
            parameters=[Parameter('paused', value=paused).to_parameter_msg()])
        response = resolve(client.call_async(request), 3.)
        if not response.result.successful:
            raise RuntimeError('Could not change TurboVLA pause state: ' + response.result.reason)
    finally:
        node.destroy_client(client)


def choose_intervention(process, node, timeout, keys, gate, supervisor, auto_key):
    deadline = math.inf if timeout is None else time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'TurboVLA provider exited ({process.returncode})')
        diag = node.latest.get(ARM_DIAGNOSTICS)
        if diag and diag.status and ord(diag.status[0].level) >= 2:
            raise RuntimeError('Arm unavailable during DAgger rollout: ' + diag.status[0].message)
        if select([sys.stdin], [], [], .05)[0]:
            key = sys.stdin.read(1).lower()
            if key and key in keys:
                return key
            if not key:
                return 'q'
        if supervisor is not None:
            with gate.lock:
                requested, step = gate.intervene, gate.step
            reason = 'policy proposed a jaw transition' if requested else None
            if reason is None and step is not None:
                reason = supervisor.observe(*step)
            if reason:
                gate.stop()
                node.event(f'dagger_auto_takeover {auto_key} {reason}')
                node.get_logger().info(f'Automatic takeover ({auto_key}): {reason}')
                return auto_key
    print('Policy time limit reached. Ending the rollout.', flush=True)
    return 'q'


def correct(motion, mode, start, cube, yaw, target):
    node = motion.node
    _, state = wait(lambda: settled_jaws(node), 3., 'Gripper did not settle after the policy stopped')
    if mode in ('p', 'g'):
        if int(state['position']) >= 100 or state['torque_reached'] == '1':
            raise ValueError('Pickup takeover requires open jaws. Intervene before the policy closes.')
        pose = node.fresh('/ci05_vision/cube')
        if pose is not None:
            cube, yaw = node.pose(pose, 'cube')
            check_object(motion, cube, CUBE / 2)
        if mode == 'g':
            node.event('dagger_grasp_start')
            geometry = pick_cube(motion, start, cube, yaw)
            node.event('dagger_grasp_end')
            return geometry
        node.event('dagger_pickup')
        node.event('dagger_expert_start')
        transfer(motion, start, cube, yaw, target, demonstration=False)
    else:
        require_cube_contact(state, 'Retreat')
        point, axes = motion.feedback()
        # The policy grasp did not measure the cube-to-TCP transform. Only retreat,
        # using a bounding box for a 40 mm cube held between the jaws.
        held = np.array([(x, y, z) for x in (-CUBE, CUBE)
                         for y in (-CUBE, CUBE) for z in (-CUBE, CUBE)])
        motion.carrying = True
        node.event('dagger_retreat')
        node.event('dagger_expert_start')
        retreat_until_visible(motion, start, point, axes, held, target)
        node.event('target_visible')
    node.event('dagger_expert_end')


def correct_placement(motion, start, target, geometry):
    node = motion.node
    _, state = wait(lambda: settled_jaws(node), 3., 'Gripper did not settle after the policy stopped')
    require_cube_contact(state, 'Target')
    _, _, held, tool_axis, offset = geometry
    point, axes = motion.feedback()
    motion.carrying = True
    node.event('dagger_place_start')
    if not target_in_view(node, target):
        retreat_until_visible(motion, start, point, axes, held, target)
    node.event('target_visible')
    place_cube(motion, target, tool_axis, offset)
    node.event('dagger_place_end')
    node.get_logger().info('Expert release confirmed')


def require_cube_contact(state, takeover):
    position, torque = int(state['position']), state['torque_reached']
    if torque != '1' or not 500 < position < CUBE_GRASP_TARGET:
        raise ValueError(f'{takeover} takeover requires confirmed cube contact '
                         f'(position={position}, torque_reached={torque})')


def settled_jaws(node):
    status = node.grip_state()
    return status if status[0].message in ('idle', 'position_reached', 'torque_contact') else None


def survey(motion):
    node = motion.node
    depth_received = False

    def depth(_):
        nonlocal depth_received
        depth_received = True

    subscription = node.create_subscription(Image, DEPTH, depth, qos_profile_sensor_data, raw=True)
    try:
        return starting_poses(motion)
    except MissingSurveyDetection as error:
        if not depth_received:
            raise MissingSurveyDetection(
                f'{error}. No aligned wrist depth frames on {DEPTH}. '
                'For DAgger, launch bringup with zed_depth:=true.'
            ) from error
        raise
    finally:
        node.destroy_subscription(subscription)


def wait_policy(node, process, since):
    def preview():
        if process.poll() is not None:
            raise RuntimeError(f'TurboVLA provider exited ({process.returncode})')
        return node.fresh(PREVIEW, since)

    wait(preview, 60., 'No fresh TurboVLA wrist RGB prediction')


def policy_segment(rollout, process, gate, args, *, resumed=False, supervisor=None):
    motion, node = gate.motion, gate.node
    motion.ready()
    event = 'dagger_policy_resume' if resumed else 'dagger_policy'
    terminal = termios.tcgetattr(sys.stdin)
    try:
        tty.setcbreak(sys.stdin.fileno())
        node.event(event + '_start')
        if supervisor is not None:
            node.get_logger().info('Automatic target takeover enabled' if resumed else 'Automatic grasp takeover enabled')
        if resumed:
            print('Policy resumed with the cube held. Press t for target correction or q to end.', flush=True)
        else:
            print('Policy running. Press g for grasp then resume, p for full pickup correction, '
                  'r for retreat correction, or q to end.', flush=True)
        auto_key = 't' if resumed else 'g'
        jaw = (0 if resumed else CUBE_GRASP_TARGET) if supervisor is not None else None
        gate.start(jaw)
        mode = choose_intervention(process, node, args.timeout, 'tq' if resumed else 'gprq',
                                   gate, supervisor, auto_key)
    finally:
        stopped = gate.stop()
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, terminal)
        node.event(event + '_end')
    pause_policy(node, True)
    rollout.close()
    motion.wait_idle(stopped)
    motion.last_sent = None
    return mode


def run(node, args):
    recording_path(args.output)
    motion = ServoMotion(node, ((2.5, 0., .05), (2.5, 0., .05)))
    gate = PolicyGate(motion)
    node.subscribe(PointStamped, '/ci05_vision/target_center', 1)
    node.subscribe(PoseStamped, PREVIEW, 1)
    cube, yaw, target = survey(motion)
    point, axes = motion.feedback()
    start = at(point, axes.as_matrix())
    camera_model(node)
    with ExitStack() as worker, ExitStack() as rollout:
        rollout.enter_context(pause_zed_depth(node))
        since = node.get_clock().now().nanoseconds * 1e-9
        process = worker.enter_context(policy(args))
        wait_policy(node, process, since)
        motion.start()
        position, orientation = motion.feedback()
        if np.linalg.norm(position - point) > .002 or (orientation.inv() * axes).magnitude() > .025:
            raise ValueError('TCP moved after the starting survey. Restart from a settled starting view.')
        with record_episode(node, args.output, servol=True, dagger=True):
            node.bag.start_servo()
            node.event('dagger')
            survey_metadata = dict(start_tcp=start.tolist(), cube=cube.tolist(), cube_yaw=yaw,
                          target=target.tolist(), run=str(args.run_dir))
            node.event('dagger_survey ' + json.dumps(survey_metadata))
            supervisor = None
            if args.auto:
                thresholds = dict(seconds=args.disagreement_seconds, mm=args.disagreement_mm,
                                  degrees=args.disagreement_deg)
                node.event('dagger_auto_config ' + json.dumps(thresholds))
                approach, _, _ = grasp_approach(motion, start, cube, yaw)
                supervisor = Disagreement(motion, approach, args.disagreement_seconds,
                                          args.disagreement_mm / 1000, np.deg2rad(args.disagreement_deg),
                                          compare_rotation=yaw is not None)
            mode = policy_segment(rollout, process, gate, args, supervisor=supervisor)
            if mode != 'q':
                geometry = correct(motion, mode, start, cube, yaw, target)
                if motion.last_sent is not None:
                    motion.wait_idle(motion.last_sent)
                if mode == 'g':
                    node.get_logger().info('Expert grasp confirmed. Resuming TurboVLA for the target approach.')
                    with ExitStack() as carry_rollout:
                        carry_rollout.enter_context(pause_zed_depth(node))
                        since = node.get_clock().now().nanoseconds * 1e-9
                        pause_policy(node, False)
                        wait_policy(node, process, since)
                        motion.ready()
                        motion.carrying = False
                        supervisor = None
                        if args.auto:
                            supervisor = Disagreement(motion, carry_approach(motion, start, target, geometry),
                                                      args.disagreement_seconds, args.disagreement_mm / 1000,
                                                      np.deg2rad(args.disagreement_deg))
                        next_mode = policy_segment(carry_rollout, process, gate, args, resumed=True,
                                                   supervisor=supervisor)
                    if next_mode == 't':
                        correct_placement(motion, start, target, geometry)
                        if motion.last_sent is not None:
                            motion.wait_idle(motion.last_sent)
                elif mode == 'r':
                    print('Target visible. Rollout ended with the cube still held.', flush=True)
    print(f'Recorded {args.output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New bag directory, e.g. recordings_dagger/episode_001')
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--turbo-python', required=True, type=Path)
    parser.add_argument('--model-dir', default=Path('../turbo_ci05'), type=Path)
    parser.add_argument('--timeout', type=float, help='Optional policy rollout time limit in seconds')
    parser.add_argument('--auto', action='store_true', help='Enable automatic expert grasp and placement takeovers')
    parser.add_argument('--disagreement-seconds', type=float, default=2., help='Continuous disagreement duration')
    parser.add_argument('--disagreement-mm', type=float, default=5., help='Translation discrepancy per policy step')
    parser.add_argument('--disagreement-deg', type=float, default=3., help='Rotation discrepancy per policy step')
    args = parser.parse_args()
    if not sys.stdin.isatty():
        parser.error('Require an interactive terminal')
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error('Require a finite positive timeout')
    if any(not math.isfinite(value) or value <= 0 for value in
           (args.disagreement_seconds, args.disagreement_mm, args.disagreement_deg)):
        parser.error('Require finite positive disagreement thresholds')
    for key in ('run_dir', 'turbo_python', 'model_dir'):
        setattr(args, key, getattr(args, key).expanduser().absolute())
    run_node(lambda node: run(node, args), False, 'collect_dagger')

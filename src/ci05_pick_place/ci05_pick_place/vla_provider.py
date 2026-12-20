"""Run the CI-05 wrist-RGB policy on the 10 Hz decision grid."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess

import cv2
from cv_bridge import CvBridge, CvBridgeError
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import PoseStamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import UInt16

from .node import CUBE_GRASP_TARGET
from .planning import JOINTS
from .recording import MAX_FRAME_AGE_MS, RGB, TRAINING_HZ

PERIOD_NS = round(1e9 / TRAINING_HZ)
MAX_AGE_NS = int(MAX_FRAME_AGE_MS * 1e6)
INFERENCE_RESERVE_NS = 45_000_000
HOLD_INTERVAL_NS = 110_000_000
HOLD_LIMIT_NS = 450_000_000
ARM = '/iimt_ros2_driver/'
RAW = '/vla/tcp_delta'
JAWS = '/ctag2f90_driver/command'


def stamp_ns(msg):
    return Time.from_msg(msg.header.stamp).nanoseconds


def decode(action, stamp):
    values = np.asarray(action, dtype=float)
    if values.shape != (7,) or not np.isfinite(values).all() or values[6] not in (0., 1.):
        raise ValueError('Expected six finite Cartesian components and binary closure')
    msg = PoseStamped()
    msg.header.frame_id = 'gripper_tcp'
    msg.header.stamp = stamp
    p, q = msg.pose.position, msg.pose.orientation
    p.x, p.y, p.z = values[:3].tolist()
    q.x, q.y, q.z, q.w = Rotation.from_rotvec(values[3:6]).as_quat().tolist()
    return msg, CUBE_GRASP_TARGET if values[6] else 0


class Predictor:
    def __init__(self, python, model, run):
        env = os.environ.copy()
        env.setdefault('CI05_SMOLVLA_FAST_ATTENTION', '1')
        env.setdefault('CI05_SMOLVLA_DENOISE_STEPS', '1')
        self.proc = subprocess.Popen(
            [str(Path(python).expanduser().resolve()), str(model / 'worker.py'), str(model), str(run)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        try:
            if self.proc.stdout.readline().strip() != b'ready':
                raise RuntimeError('SmolVLA worker failed during warm-up. See worker stderr.')
        except BaseException:
            self.close()
            raise

    def predict(self, rgb, state):
        self.proc.stdin.write(rgb.tobytes())
        self.proc.stdin.write(state.astype('<f4').tobytes())
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError('SmolVLA worker exited')
        return json.loads(line)

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                self.proc.kill()
                self.proc.wait()
        self.proc.stdin.close()
        self.proc.stdout.close()


class Provider(Node):
    def __init__(self, *, predictor=None, outputs=None):
        super().__init__('vla_provider')
        self.live = self.declare_parameter('execute', outputs is not None).value
        self.declare_parameter('paused', False)
        backend = self.declare_parameter('backend', 'smolvla').value
        if backend != 'smolvla':
            raise ValueError(f'Unsupported policy backend: {backend}. Use smolvla.')
        model = Path(self.declare_parameter('model_dir', 'smolvla_ci05').value).expanduser()
        run = self.declare_parameter('run_dir', 'weights/combined_6k').value
        python = self.declare_parameter('smolvla_python', str(model / 'policy-python')).value
        self.last_arm_stamp = self.last_accepted_stamp = self.last_motion_stamp = -1
        self.arm_sample = self.jaw_sample = None
        self.create_subscription(JointState, '/arm/joint_states', self.arm_joints, qos_profile_sensor_data)
        self.create_subscription(JointState, '/gripper/joint_states', self.jaw_joints, qos_profile_sensor_data)
        self.bridge = CvBridge()
        self.frame = None
        self.last_capture = self.last_used = -1
        self.next_decision = 0
        self.future = None
        self.arm_status = self.grip_status = None
        self.preview = self.create_publisher(PoseStamped, '~/tcp_delta', 1)
        self.preview_grip = self.create_publisher(UInt16, '~/gripper_target', 1)
        if self.live:
            if outputs is None:
                self.arm = self.create_publisher(PoseStamped, RAW, 1)
                self.grip = self.create_publisher(UInt16, JAWS, 1)
            else:
                # The evaluation loop already owns the two exclusive command publishers.
                self.arm, self.grip = outputs
            self.create_subscription(DiagnosticArray, ARM+'diagnostics', self.arm_diagnostics, 1)
            self.create_subscription(DiagnosticArray, '/ctag2f90_driver/diagnostics', self.grip_diagnostics, 1)
            self.create_subscription(PoseStamped, ARM+'servol_accepted', self.accepted, 1)
        self.get_logger().info('Loading SmolVLA policy')
        self.predictor = predictor if predictor is not None else Predictor(python, model, run)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.rgb_sub = None
        self.configure_rgb()
        self.create_timer(1., self.configure_rgb)
        self.create_timer(.005, self.tick)
        self.get_logger().info(f'SmolVLA ready ({"EXECUTE" if self.live else "preview"}), waiting for fresh wrist RGB')

    def configure_rgb(self):
        offers = self.get_publishers_info_by_topic(self.resolve_topic_name(RGB))
        reliable = offers and all(p.qos_profile.reliability == ReliabilityPolicy.RELIABLE for p in offers)
        policy = ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT
        if self.rgb_sub is not None:
            if not offers or self.rgb_sub.qos_profile.reliability == policy:
                return
            self.destroy_subscription(self.rgb_sub)
        self.rgb_sub = self.create_subscription(Image, RGB, self.image, QoSProfile(depth=1, reliability=policy))
        self.get_logger().info(f'Wrist RGB subscription: {policy.name}')

    def image(self, msg):
        now = self.get_clock().now().nanoseconds
        captured = stamp_ns(msg)
        if captured <= self.last_capture or not 0 <= now - captured <= MAX_AGE_NS:
            return
        try:
            rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
            if rgb.shape != (360, 640, 3):
                raise ValueError(f'SmolVLA expects 640x360 wrist RGB, got {rgb.shape}')
        except (CvBridgeError, cv2.error, ValueError) as error:
            self.get_logger().warning(str(error), throttle_duration_sec=2.)
            return
        self.frame = rgb
        self.last_capture = captured
        if not self.get_parameter('paused').value:
            # Start on an arriving frame when the decision grid is due.
            self.collect()
            self.decide()

    def joint_sample(self, msg, names):
        if len(msg.name) != len(msg.position) or len(set(msg.name)) != len(msg.name):
            return None
        positions = dict(zip(msg.name, msg.position))
        if any(name not in positions or not np.isfinite(positions[name]) for name in names):
            return None
        return stamp_ns(msg), [positions[name] for name in names]

    def arm_joints(self, msg):
        self.arm_sample = self.joint_sample(msg, JOINTS)

    def jaw_joints(self, msg):
        self.jaw_sample = self.joint_sample(msg, ['gripper_joint'])

    def state_observation(self, t):
        if self.frame is None or self.arm_sample is None:
            return None
        capture = self.last_capture
        arm_stamp, angles = self.arm_sample
        if not (0 <= t - capture <= MAX_AGE_NS and 0 <= t - arm_stamp <= MAX_AGE_NS):
            return None
        jaw_fresh = self.jaw_sample is not None and 0 <= t - self.jaw_sample[0] <= MAX_AGE_NS
        opening = self.jaw_sample[1][0] if jaw_fresh else 0.
        state = np.array([*angles, opening, jaw_fresh], dtype=np.float32)
        return capture, (self.frame, state)

    def arm_diagnostics(self, msg):
        self.arm_status = msg

    def grip_diagnostics(self, msg):
        self.grip_status = msg

    def status(self, msg, max_age):
        if msg is None or not msg.status:
            return {}, 'no diagnostics received'
        age = self.get_clock().now().nanoseconds - stamp_ns(msg)
        if not 0 <= age <= max_age:
            return {}, f'diagnostic age {age/1e6:.0f} ms (limit {max_age/1e6:.0f} ms)'
        entry = msg.status[0]
        if ord(entry.level) >= 2:
            return {}, entry.message
        return {v.key: v.value for v in entry.values}, entry.message

    def execution_blocker(self):
        arm, reason = self.status(self.arm_status, 2_000_000_000)
        if not arm:
            return 'Arm: ' + reason
        if arm.get('enable_motion') != 'true' or arm.get('active_goal') != 'false':
            return f"Arm: enable_motion={arm.get('enable_motion')}, active_goal={arm.get('active_goal')}"
        grip, reason = self.status(self.grip_status, MAX_AGE_NS)
        if not grip:
            return 'Gripper: ' + reason
        if grip.get('enable_motion') != 'True' or grip.get('enabled') != '1':
            return f"Gripper: enable_motion={grip.get('enable_motion')}, enabled={grip.get('enabled')}"
        for pub in (self.arm, self.grip):
            if not pub.get_subscription_count():
                return f'No subscriber on {pub.topic_name}'
            if self.count_publishers(pub.topic_name) != 1:
                peers = self.get_publishers_info_by_topic(pub.topic_name)
                return f'{pub.topic_name} publishers: ' + ', '.join(p.node_name for p in peers)
        return ''

    def tick(self):
        if self.get_parameter('paused').value:
            self.last_motion_stamp = -1
            self.next_decision = 0
            if self.future is not None and self.future.done():
                self.future.result()
                self.future = None
            return
        self.collect()
        if self.live:
            self.hold_between_results()

    def decide(self):
        if self.future is not None:
            return  # No inference backlog, even if the model misses a deadline.
        stamp = self.get_clock().now()
        if stamp.nanoseconds < self.next_decision or self.last_capture == self.last_used:
            return
        window = self.state_observation(stamp.nanoseconds)
        if window is None and 0 <= stamp.nanoseconds - self.last_capture <= MAX_AGE_NS:
            age = None if self.arm_sample is None else stamp.nanoseconds - self.arm_sample[0]
            reason = 'no joint sample' if age is None else f'joint sample age {age / 1e6:.0f} ms'
            self.get_logger().warning(f'Waiting for fresh arm feedback: {reason}', throttle_duration_sec=2.)
        if window is None or window[0] == self.last_used:
            return
        # Leave time for the worker and executor before the camera frame expires.
        if stamp.nanoseconds - window[0] > MAX_AGE_NS - INFERENCE_RESERVE_NS:
            return
        self.last_used, inputs = window
        if self.next_decision:
            # Keep the 10 Hz clock through camera jitter, with a bounded catch-up interval.
            self.next_decision = max(self.next_decision + PERIOD_NS, stamp.nanoseconds + 3 * PERIOD_NS // 4)
        else:
            self.next_decision = stamp.nanoseconds + PERIOD_NS
        self.decision = stamp
        self.future = self.pool.submit(self.predictor.predict, *inputs)

    def collect(self):
        if self.future is None or not self.future.done():
            return
        dispatch = self.get_clock().now()
        now = dispatch.nanoseconds
        action = self.future.result()
        self.future = None
        t = self.decision.nanoseconds
        if not 0 <= now - t <= MAX_AGE_NS or not 0 <= now - self.last_used <= MAX_AGE_NS:
            # This step was never published. Use the next fresh image as soon as it arrives.
            self.next_decision = 0
            self.get_logger().warning(f'Discarded policy result: decision age {(now-t)/1e6:.0f} ms, '
                                      f'RGB age {(now-self.last_used)/1e6:.0f} ms', throttle_duration_sec=2.)
            return
        # Stamp dispatch separately so the watchdog measures time since publication.
        delta, jaws = decode(action, dispatch.to_msg())
        self.preview.publish(delta)
        self.preview_grip.publish(UInt16(data=jaws))
        if self.live:
            blocker = self.execution_blocker()
            if blocker:
                self.get_logger().warning('Execution blocked: ' + blocker, throttle_duration_sec=2.)
                return
            self.arm.publish(delta)
            self.last_motion_stamp = now
            self.last_arm_stamp = now
            self.command_jaws(jaws, now)

    def hold_between_results(self):
        stamp = self.get_clock().now()
        now = stamp.nanoseconds
        if self.last_arm_stamp != self.last_accepted_stamp or not (
                HOLD_INTERVAL_NS <= now - self.last_arm_stamp <= MAX_AGE_NS
                and 0 <= now - self.last_motion_stamp <= HOLD_LIMIT_NS):
            return
        if not 0 <= now - self.last_capture <= MAX_AGE_NS:
            return
        if self.arm_sample is None or not 0 <= now - self.arm_sample[0] <= MAX_AGE_NS:
            return
        if self.execution_blocker():
            return
        hold = PoseStamped()
        hold.header.frame_id = 'gripper_tcp_hold'
        hold.header.stamp = stamp.to_msg()
        hold.pose.orientation.w = 1.
        self.arm.publish(hold)
        self.last_arm_stamp = now

    def accepted(self, msg):
        if msg.header.frame_id == 'base_link':
            self.last_accepted_stamp = stamp_ns(msg)

    def command_jaws(self, target, now):
        """Publish the current jaw target once if the driver is ready for a change."""
        state, phase = self.status(self.grip_status, MAX_AGE_NS)
        if not state or phase not in ('idle', 'position_reached', 'torque_contact'):
            return False
        position = int(state['position'])
        if abs(position - target) < 100 or (target and state.get('torque_reached') == '1' and position > 500):
            return False
        self.grip.publish(UInt16(data=target))
        return True

    def close(self):
        self.predictor.close()
        self.pool.shutdown()
        self.destroy_node()


def main():
    with rclpy.init():
        node = Provider()
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
            pass
        finally:
            node.close()

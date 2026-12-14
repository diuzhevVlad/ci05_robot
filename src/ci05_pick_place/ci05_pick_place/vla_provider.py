"""Run the CI-05 wrist-RGB policy on the 10 Hz decision grid."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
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
from .servol_safety import components
from .wrist_crop import MIN_PICKUP_OPENING, pickup_crop

PERIOD_NS = round(1e9 / TRAINING_HZ)
MAX_AGE_NS = int(MAX_FRAME_AGE_MS * 1e6)
STATE_POLICY_INFERENCE_RESERVE_NS = 45_000_000
CONTINUATION_SLACK_NS = 25_000_000
HOLD_INTERVAL_NS = 110_000_000
HOLD_LIMIT_NS = 450_000_000
ARM = '/iimt_ros2_driver/'
RAW = '/vla/tcp_delta'
JAWS = '/ctag2f90_driver/command'


def stamp_ns(msg):
    return Time.from_msg(msg.header.stamp).nanoseconds


def select_window(frames, decision):
    # Match the exporter's last-received image at each of two decision times.
    pair = []
    for t in (decision - PERIOD_NS, decision):
        sample = next((sample for sample in reversed(frames) if sample[0] <= t), None)
        if sample is None or not 0 <= t - sample[1] <= MAX_AGE_NS:
            return None
        pair.append(sample)
    if pair[0][1] >= pair[1][1]:
        return None
    return pair[1][1], np.stack([frame[2] for frame in pair])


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
    def __init__(self, python, model, run, worker, worker_args=()):
        self.proc = subprocess.Popen([str(Path(python).expanduser().resolve()),
                                      str(worker),
                                      str(model), str(run), *worker_args], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            handshake = self.proc.stdout.readline().strip()
            if handshake not in (b'ready', b'ready wrist_crop'):
                raise RuntimeError('Policy worker failed during warm-up. See worker stderr.')
            self.wrist_crop = handshake == b'ready wrist_crop'
        except BaseException:
            self.close()
            raise

    def predict(self, window, state=None):
        self.proc.stdin.write(window.tobytes())
        if state is not None:
            self.proc.stdin.write(state.astype('<f4').tobytes())
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError('Policy worker exited')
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
    def __init__(self):
        super().__init__('vla_provider')
        self.live = self.declare_parameter('execute', False).value
        self.declare_parameter('paused', False)
        backend = self.declare_parameter('backend', 'octo').value
        if backend not in ('octo', 'turbo', 'smolvla'):
            raise ValueError(f'Unknown VLA backend: {backend}')
        self.state_policy = backend != 'octo'
        self.smolvla = backend == 'smolvla'
        self.exec_steps = self.declare_parameter('smolvla_exec_steps', 1).value if self.smolvla else 1
        if self.exec_steps not in (1, 2):
            raise ValueError('smolvla_exec_steps must be 1 or 2')
        step_and_wait = self.declare_parameter('smolvla_step_and_wait', False).value
        if step_and_wait and (not self.smolvla or self.exec_steps != 1):
            raise ValueError('smolvla_step_and_wait requires SmolVLA and selects its own chunk length')
        self.batch = StepAndWait(self) if step_and_wait else None
        self.continuation = None
        self.next_arm_time = 0
        self.last_arm_stamp = self.last_accepted_stamp = -1
        self.last_motion_stamp = self.last_continuation_stamp = -1
        self.arm_sample = self.jaw_sample = None
        if self.state_policy:
            default_model = '../smolvla_ci05' if self.smolvla else '../turbo_ci05'
            model = Path(self.declare_parameter('model_dir', default_model).value).expanduser()
            run = self.declare_parameter('run_dir', str(model)).value
            python_key, default_python = (('smolvla_python', '../smolvla_ci05/policy-python') if self.smolvla else
                                          ('turbo_python', 'tools/turbo-python'))
            python = self.declare_parameter(python_key, default_python).value
            worker = model / 'worker.py'
            self.create_subscription(JointState, '/arm/joint_states', self.arm_joints, qos_profile_sensor_data)
            self.create_subscription(JointState, '/gripper/joint_states', self.jaw_joints, qos_profile_sensor_data)
        else:
            model = Path(self.declare_parameter('model_dir', '../octo_ci05_head').value).expanduser()
            run = self.declare_parameter('run_dir', str(model / 'transitions')).value
            python = self.declare_parameter('octo_python', 'tools/octo-python').value
            worker = Path(__file__).with_name('octo_worker.py')
        self.bridge = CvBridge()
        self.frames = deque(maxlen=24)
        self.last_capture = self.last_used = -1
        self.next_decision = 0
        self.future = self.pending_jaws = self.previous_vote = None
        self.next_jaw_time = 0
        self.arm_status = self.grip_status = None
        self.preview = self.create_publisher(PoseStamped, '~/tcp_delta', 1)
        self.preview_grip = self.create_publisher(UInt16, '~/gripper_target', 1)
        if self.live:
            self.arm = self.create_publisher(PoseStamped, RAW, 1)
            self.grip = self.create_publisher(UInt16, JAWS, 1)
            self.create_subscription(DiagnosticArray, ARM+'diagnostics', self.arm_diagnostics, 1)
            self.create_subscription(DiagnosticArray, '/ctag2f90_driver/diagnostics', self.grip_diagnostics, 1)
            self.create_subscription(PoseStamped, ARM+'servol_accepted', self.accepted, 1)
            if self.batch is not None:
                self.create_subscription(PoseStamped, ARM+'servol_tcp', self.batch.tcp_feedback, qos_profile_sensor_data)
        self.get_logger().info(f'Loading {backend} policy')
        worker_args = ('half',) if step_and_wait else ('2',) if self.exec_steps == 2 else ()
        self.predictor = Predictor(python, model, run, worker, worker_args)
        self.wrist_crop = self.predictor.wrist_crop
        self.pickup_finished = False
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.rgb_sub = None
        self.configure_rgb()
        self.create_timer(1., self.configure_rgb)
        self.create_timer(.005, self.tick)
        self.get_logger().info(f'{backend} ready ({"EXECUTE" if self.live else "preview"}), waiting for fresh wrist RGB')
        if step_and_wait:
            self.get_logger().info('Step-and-wait enabled with 10 denoising steps and half of each action chunk')

    def configure_rgb(self):
        offers = self.get_publishers_info_by_topic(self.resolve_topic_name(RGB))
        reliable = offers and all(p.qos_profile.reliability == ReliabilityPolicy.RELIABLE for p in offers)
        policy = ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT
        if self.rgb_sub is not None:
            if not offers or self.rgb_sub.qos_profile.reliability == policy:
                return
            self.destroy_subscription(self.rgb_sub)
        depth = 1 if self.state_policy else 5
        self.rgb_sub = self.create_subscription(Image, RGB, self.image, QoSProfile(depth=depth, reliability=policy))
        self.get_logger().info(f'Wrist RGB subscription: {policy.name}')

    def image(self, msg):
        now = self.get_clock().now().nanoseconds
        captured = stamp_ns(msg)
        if captured <= self.last_capture or not 0 <= now - captured <= MAX_AGE_NS:
            return
        try:
            rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
            if self.smolvla:
                if rgb.shape != (360, 640, 3):
                    raise ValueError(f'SmolVLA expects 640x360 wrist RGB, got {rgb.shape}')
                frame = rgb
            else:
                size = 224 if self.state_policy else 128
                frame = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
            if self.wrist_crop:
                frame = frame, None if self.pickup_finished else pickup_crop(rgb)
        except (CvBridgeError, cv2.error, ValueError) as error:
            self.get_logger().warning(str(error), throttle_duration_sec=2.)
            return
        self.frames.append((now, captured, frame))
        self.last_capture = captured
        if self.smolvla and self.batch is None and not self.get_parameter('paused').value:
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
        if self.batch is not None:
            self.batch.joint_feedback(msg)

    def jaw_joints(self, msg):
        self.jaw_sample = self.joint_sample(msg, ['gripper_joint'])

    def state_observation(self, t):
        if not self.frames or not self.arm_sample:
            return None
        _, capture, pixels = self.frames[-1]
        arm_stamp, angles = self.arm_sample
        if not (0 <= t - capture <= MAX_AGE_NS and 0 <= t - arm_stamp <= MAX_AGE_NS):
            return None
        jaw_fresh = self.jaw_sample is not None and 0 <= t - self.jaw_sample[0] <= MAX_AGE_NS
        opening = self.jaw_sample[1][0] if jaw_fresh else 0.
        state = np.array([*angles, opening, jaw_fresh], dtype=np.float32)
        if self.wrist_crop:
            if jaw_fresh and opening < MIN_PICKUP_OPENING:
                self.pickup_finished = True
            full, crop = pixels
            use_crop = jaw_fresh and not self.pickup_finished and crop is not None
            return capture, (crop if use_crop else full, np.append(state, np.float32(use_crop)))
        return capture, (pixels, state)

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
        if self.batch is not None:
            self.batch.tick()
            return
        if self.get_parameter('paused').value:
            self.previous_vote = self.pending_jaws = None
            self.continuation = None
            self.last_motion_stamp = -1
            self.next_decision = 0
            if self.future is not None and self.future.done():
                self.future.result()
                self.future = None
            return
        self.collect()
        if self.exec_steps == 2:
            self.continue_chunk()
        if self.smolvla and self.live:
            self.hold_between_results()
        if not self.smolvla:
            self.decide()

    def decide(self):
        if self.future is not None:
            return  # No inference backlog, even if the model misses a deadline.
        stamp = self.get_clock().now()
        if stamp.nanoseconds < self.next_decision or self.last_capture == self.last_used:
            return
        if self.state_policy:
            window = self.state_observation(stamp.nanoseconds)
            if window is None and 0 <= stamp.nanoseconds - self.last_capture <= MAX_AGE_NS:
                age = None if self.arm_sample is None else stamp.nanoseconds - self.arm_sample[0]
                reason = 'no joint sample' if age is None else f'joint sample age {age / 1e6:.0f} ms'
                self.get_logger().warning(f'Waiting for fresh arm feedback: {reason}', throttle_duration_sec=2.)
        else:
            pair = select_window(self.frames, stamp.nanoseconds)
            window = (pair[0], (pair[1],)) if pair else None
        if window is None or window[0] == self.last_used:
            return
        # Leave time for the worker and executor before the camera frame expires.
        if self.state_policy and stamp.nanoseconds - window[0] > MAX_AGE_NS - STATE_POLICY_INFERENCE_RESERVE_NS:
            return
        self.last_used, inputs = window
        if self.state_policy and self.next_decision:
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
        if self.exec_steps == 2 and now < self.next_arm_time:
            return
        action = self.future.result()
        self.future = None
        t = self.decision.nanoseconds
        if self.exec_steps == 2 and t <= self.last_continuation_stamp:
            return  # The continuation already advanced the arm beyond this decision.
        if not 0 <= now - t <= MAX_AGE_NS or not 0 <= now - self.last_used <= MAX_AGE_NS:
            # This step was never published. Use the next fresh image as soon as it arrives.
            self.next_decision = 0
            self.get_logger().warning(f'Discarded policy result: decision age {(now-t)/1e6:.0f} ms, '
                                      f'RGB age {(now-self.last_used)/1e6:.0f} ms', throttle_duration_sec=2.)
            return
        followup = None
        if self.exec_steps == 2:
            action, followup = action
            self.continuation = None
        # Check the inference age above. Stamp dispatch separately so the
        # driver's watchdog measures time since we actually sent a command.
        header_time = dispatch if self.smolvla else self.decision
        delta, jaws = decode(action, header_time.to_msg())
        self.preview.publish(delta)
        self.preview_grip.publish(UInt16(data=jaws))
        if self.live:
            blocker = self.execution_blocker()
            if blocker:
                self.get_logger().warning('Execution blocked: ' + blocker, throttle_duration_sec=2.)
                self.previous_vote = self.pending_jaws = None
                return
            previous = self.previous_vote
            self.previous_vote = (t, jaws)
            stable = previous and previous[1] == jaws and 0 < t - previous[0] <= MAX_AGE_NS
            self.pending_jaws = (header_time.nanoseconds, self.last_used, jaws) if stable else None
            self.arm.publish(delta)
            self.last_motion_stamp = now
        if self.smolvla:
            self.last_arm_stamp = now
        if self.exec_steps == 2:
            self.next_arm_time = now + PERIOD_NS
            if followup[6] == action[6]:
                self.continuation = (now, self.last_used, followup)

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

    def continue_chunk(self):
        if self.continuation is None:
            return
        stamp = self.get_clock().now()
        now = stamp.nanoseconds
        if now < self.next_arm_time:
            return
        first_stamp, capture, action = self.continuation
        self.continuation = None
        if now - self.next_arm_time > CONTINUATION_SLACK_NS or now - capture > MAX_AGE_NS + PERIOD_NS:
            return
        if not (capture < self.last_capture <= now and now - self.last_capture <= MAX_AGE_NS):
            return
        if self.arm_sample is None or not 0 <= now - self.arm_sample[0] <= MAX_AGE_NS:
            return
        if self.jaw_sample is None or not 0 <= now - self.jaw_sample[0] <= MAX_AGE_NS:
            return
        closed = self.jaw_sample[1][0] < MIN_PICKUP_OPENING
        if closed != bool(action[6]) or now < self.next_jaw_time:
            return  # Wait for a fresh prediction around a jaw transition.
        if self.live and (self.last_accepted_stamp != first_stamp or self.execution_blocker()):
            return
        delta, _ = decode(action, stamp.to_msg())
        self.preview.publish(delta)
        if self.live:
            self.arm.publish(delta)
            self.last_motion_stamp = now
        self.last_arm_stamp = now
        self.last_continuation_stamp = now
        self.next_arm_time = now + PERIOD_NS

    def accepted(self, msg):
        if msg.header.frame_id != 'base_link':
            return
        ack_stamp = stamp_ns(msg)
        self.last_accepted_stamp = ack_stamp
        if self.batch is not None:
            self.batch.acknowledge(msg, ack_stamp)
            return
        if self.pending_jaws is None or self.get_parameter('paused').value:
            return
        t, capture, target = self.pending_jaws
        if ack_stamp != t:
            return
        self.pending_jaws = None
        now = self.get_clock().now().nanoseconds
        if not 0 <= now - capture <= MAX_AGE_NS or now < self.next_jaw_time or self.execution_blocker():
            return
        self.command_jaws(target, now)

    def command_jaws(self, target, now):
        if now < self.next_jaw_time:
            return
        state, phase = self.status(self.grip_status, MAX_AGE_NS)
        if phase not in ('idle', 'position_reached', 'torque_contact'):
            return
        position = int(state['position'])
        if abs(position - target) < 100 or (target and state.get('torque_reached') == '1' and position > 500):
            return
        self.grip.publish(UInt16(data=target))
        if self.wrist_crop and target:
            self.pickup_finished = True
        self.next_jaw_time = now + 300_000_000

    def close(self):
        self.predictor.close()
        self.pool.shutdown()
        self.destroy_node()


class StepAndWait:
    """Observe an idle arm, replay one chunk, then confirm the arm is idle again."""

    def __init__(self, node):
        self.node = node
        self.actions = deque()
        self.quiet_since = self.joint_stamp = self.idle_after = -1
        self.sent = self.move_end = -1
        self.ack = self.tcp = self.anchor = self.jaw_request = self.previous_jaw = None
        self.changed = self.failed = False

    def joint_feedback(self, msg):
        stamp = stamp_ns(msg)
        sample = self.node.arm_sample
        if stamp <= self.joint_stamp:
            return
        if (sample is None or sample[0] != stamp or len(msg.velocity) != len(msg.name)
                or not all(abs(msg.velocity[msg.name.index(joint)]) <= .01 for joint in JOINTS)):
            self.quiet_since = -1
        elif self.quiet_since < 0 or stamp - self.joint_stamp > MAX_AGE_NS:
            self.quiet_since = stamp
        self.joint_stamp = stamp
        if self.anchor is not None and (sample is None or np.max(np.abs(sample[1] - self.anchor[0])) > .003):
            self.changed = True

    def tcp_feedback(self, msg):
        if msg.header.frame_id == 'base_link':
            self.tcp = msg

    def acknowledge(self, msg, stamp):
        if stamp == self.sent:
            self.ack = msg

    def stationary(self, now):
        return (self.quiet_since >= 0 and self.joint_stamp - self.quiet_since >= PERIOD_NS
                and 0 <= now - self.joint_stamp <= MAX_AGE_NS)

    def idle(self, now):
        node = self.node
        if not self.stationary(now):
            return False
        if not node.live:
            return True
        arm, _ = node.status(node.arm_status, 2_000_000_000)
        _, jaw_phase = node.status(node.grip_status, MAX_AGE_NS)
        return (arm.get('servol_active') == 'false' and stamp_ns(node.arm_status) > self.idle_after
                and jaw_phase in ('idle', 'position_reached', 'torque_contact'))

    def fail(self, reason):
        self.actions.clear()
        self.failed = True
        self.node.get_logger().error(f'Step-and-wait stopped: {reason}')

    @staticmethod
    def thumbnail(rgb):
        return cv2.resize(rgb, (64, 36), interpolation=cv2.INTER_AREA).astype(np.int16)

    def tick(self):
        node = self.node
        stamp = node.get_clock().now()
        now = stamp.nanoseconds
        if node.get_parameter('paused').value:
            self.actions.clear()
            self.anchor = self.jaw_request = None
            if self.sent >= 0:
                self.idle_after, self.sent = now, -1
                self.quiet_since = -1
            if node.future is not None and node.future.done():
                node.future.result()
                node.future = None
            return
        if self.failed or (node.future is not None and self.anchor is None):
            # Drain a prediction abandoned by a pause before opening another request.
            if node.future is not None and node.future.done():
                node.future.result()
                node.future = None
            return
        if node.live and (reason := node.execution_blocker()):
            if self.sent >= 0:
                self.fail(reason)
            else:
                node.get_logger().warning('Execution blocked: ' + reason, throttle_duration_sec=2.)
            return
        if self.sent >= 0 or self.actions:
            self.play(stamp)
        else:
            self.observe(stamp)

    def observe(self, stamp):
        node = self.node
        now = stamp.nanoseconds
        observation = node.state_observation(now)
        idle = self.idle(now)
        if node.future is not None:
            if (self.anchor[1] is not None and node.jaw_sample is not None
                    and abs(node.jaw_sample[1][0] - self.anchor[1]) > .02):
                self.changed = True
            if not node.future.done():
                return
            if not self.changed and (not idle or observation is None or observation[0] <= node.last_used):
                # The result can wait for fresh verification feedback. The arm is idle.
                return
            actions = node.future.result()
            node.future = None
            anchor, self.anchor = self.anchor, None
            if self.changed:
                node.get_logger().warning('Discarded step-and-wait chunk: arm or gripper moved', throttle_duration_sec=2.)
                return
            rgb, state = observation[1]
            if node.live and not state[7]:
                return
            change = self.thumbnail(rgb) - anchor[2]
            # A uniform exposure shift is common under the lab lights.
            light_change = np.median(change, axis=(0, 1))
            if np.mean(np.max(np.abs(change - light_change), axis=2) > 30) > .01:
                node.get_logger().warning('Discarded step-and-wait chunk: wrist scene changed', throttle_duration_sec=2.)
                return
            # Validate the whole chunk before any motion.
            if not actions:
                raise ValueError('SmolVLA returned an empty action chunk')
            for action in actions:
                decode(action, stamp.to_msg())
            self.previous_jaw = None
            self.actions.extend(actions)
            self.play(stamp)
            return
        ready_since = max(self.idle_after, self.quiet_since + PERIOD_NS, node.last_used)
        if idle and node.live:
            ready_since = max(ready_since, stamp_ns(node.arm_status))
        if idle and observation is not None and observation[0] > ready_since:
            capture, (rgb, state) = observation
            if node.live and not state[7]:
                return
            self.changed = False
            self.anchor = (np.array(node.arm_sample[1]), state[6] if state[7] else None, self.thumbnail(rgb))
            node.last_used = capture
            node.future = node.pool.submit(node.predictor.predict, rgb, state)

    def play(self, stamp):
        node = self.node
        now = stamp.nanoseconds
        elapsed = now - self.sent
        if node.live and self.sent >= 0:
            if self.ack is None or not 0 <= now - self.joint_stamp <= MAX_AGE_NS:
                if elapsed >= MAX_AGE_NS:
                    self.fail('missing action acknowledgment or fresh joint feedback')
                return
            if not 0 <= now - node.last_capture <= MAX_AGE_NS:
                self.fail('lost wrist RGB during chunk execution')
                return
            if self.jaw_request is not None:
                node.command_jaws(self.jaw_request, now)
                self.jaw_request = None
        if elapsed < PERIOD_NS:
            return
        if self.actions:
            if node.live and self.sent >= 0 and elapsed > MAX_AGE_NS:
                self.fail('missed the action chunk playback interval')
                return
            delta, jaws = decode(self.actions.popleft(), stamp.to_msg())
            node.preview.publish(delta)
            node.preview_grip.publish(UInt16(data=jaws))
            if node.live:
                self.jaw_request = jaws if self.previous_jaw == jaws else None
                self.previous_jaw = jaws
                node.arm.publish(delta)
            self.sent = self.move_end = now
            self.ack = None
            self.quiet_since = -1
            return
        if not node.live or self.arrived(now):
            self.idle_after, self.sent = now, -1
        elif elapsed > MAX_AGE_NS or now - self.move_end > 3_000_000_000:
            self.fail('final action did not settle')
        elif elapsed >= HOLD_INTERVAL_NS:
            hold = PoseStamped()
            hold.header.frame_id, hold.header.stamp = 'gripper_tcp_hold', stamp.to_msg()
            hold.pose.orientation.w = 1.
            node.arm.publish(hold)
            self.sent, self.ack = now, None

    def arrived(self, now):
        if not self.stationary(now) or self.tcp is None or not 0 <= now - stamp_ns(self.tcp) <= MAX_AGE_NS:
            return False
        goal, desired = components(self.ack.pose)
        point, actual = components(self.tcp.pose)
        return np.linalg.norm(point - goal) <= .002 and (actual.inv() * desired).magnitude() <= .035


def main():
    with rclpy.init():
        node = Provider()
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
            pass
        finally:
            node.close()

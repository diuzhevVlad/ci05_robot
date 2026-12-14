"""Feedback and acknowledged TCP steps for the ServoL expert."""
import json
import time

import numpy as np
from geometry_msgs.msg import PoseStamped
from rcl_interfaces.srv import GetParameters
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation

from .motion_limits import EXPERT_ANGULAR_SPEED, EXPERT_TCP_SPEED, TRAINING_HZ
from .node import WaitTimeout, resolve, wait
from .planning import Planner
from .servol_safety import TableGuard, components
from .surface import Surface
from .table_camera import table_bounds, workspace_file
from .vla_provider import ARM, MAX_AGE_NS, RAW, decode, stamp_ns


PERIOD = 1 / TRAINING_HZ
WATCHDOG_NS = 200_000_000  # Driver's ServoL decision deadline.


class ServoStepTimeout(WaitTimeout):
    def __init__(self, stamp, message):
        super().__init__(message)
        self.stamp = stamp


def limit(vector, maximum):
    return vector * min(1., maximum / max(np.linalg.norm(vector), 1e-12))


def smoothstep(fraction):
    u = np.clip(fraction, 0., 1.)
    return u*u*(3.-2.*u)


class PosePID:
    """Position and rotation-vector errors in base axes, with saturation per vector."""
    def __init__(self, position_gains, rotation_gains):
        self.gains = position_gains, rotation_gains
        self.integral = np.zeros((2, 3))
        self.previous = None
        self.command_velocity = np.zeros((2, 3))

    def step(self, measured, reference, goal, dt):
        point, axes = measured
        origin, basis = reference
        desired = Rotation.from_matrix(goal[:3, :3])
        error = np.stack((goal[:3, 3] - origin, (desired * basis.inv()).as_rotvec()))
        measured_error = (np.linalg.norm(goal[:3, 3] - point), (desired * axes.inv()).magnitude())
        rate = np.zeros_like(error) if self.previous is None else (error-self.previous) / dt
        self.previous = error
        steps = []
        for j, (speed, accel) in enumerate(((EXPERT_TCP_SPEED, .15), (EXPERT_ANGULAR_SPEED, .75))):
            trial = self.integral[j] + error[j] * dt
            kp, ki, kd = self.gains[j]
            velocity = kp * error[j] + ki * trial + kd * rate[j]
            if ki and np.linalg.norm(velocity) < speed:
                self.integral[j] = trial
            distance = np.linalg.norm(error[j])
            requested = limit(velocity, min(speed, np.sqrt(2 * accel * distance)))
            previous = self.command_velocity[j]
            step = limit((previous + limit(requested - previous, accel * dt)) * PERIOD, distance)
            self.command_velocity[j] = step / PERIOD
            steps.append(step)
        # Advance from the accepted reference. Arrival and contact use measured feedback.
        shift = basis.inv().apply(steps[0])
        turn = basis.inv().apply(steps[1])
        return [*shift, *turn, 0.], measured_error


class ServoMotion:
    def __init__(self, node, gains):
        self.node = node
        self.gains = gains
        if not hasattr(node, 'planner'):
            node.planner = Planner(node.sample('/robot_description').data)
            node.planner.workspace = json.loads(workspace_file().read_text())
        self.planner = node.planner
        self.table = Surface.from_workspace(self.planner.workspace)
        self.bounds = table_bounds(self.planner.workspace)
        node.subscribe(PoseStamped, ARM+'servol_tcp', qos_profile_sensor_data)
        node.subscribe(PoseStamped, ARM+'servol_accepted', 1)
        self.steps = node.create_publisher(PoseStamped, RAW, 1)
        self.last_sent = None
        self.carrying = False

    def start(self):
        n = self.node
        n.sample(ARM+'servol_tcp')
        n.sample(ARM+'diagnostics')
        for topic in (ARM+'diagnostics', '/ctag2f90_driver/diagnostics'):
            count = n.count_publishers(topic)
            if count > 1:
                raise RuntimeError(f'{topic} has {count} publishers. Stop the duplicate driver before starting.')
        n.confirm('Start ServoL cube transfer')
        n.assume_yes = True
        # Topic discovery can lag the first diagnostics when launched with -y.
        wait(lambda: True if all(pub.get_subscription_count() for pub in (self.steps, n.command)) else None,
             3., 'Waiting for ServoL and gripper command subscribers')
        self.ready()
        if n.opening() < 1 - 100/9000:
            raise ValueError('Start with open, empty jaws')
        client = n.create_client(GetParameters, '/servol_safety/get_parameters')
        try:
            if not client.wait_for_service(timeout_sec=3.):
                raise RuntimeError('ServoL safety parameters unavailable')
            request = GetParameters.Request(names=['workspace', 'margin_m', 'tool_envelope'])
            workspace, margin, tool = resolve(client.call_async(request), 3.).values
            self.table_guard = TableGuard(workspace.double_array_value, margin.double_value,
                                          tool.double_array_value)
        finally:
            n.destroy_client(client)

    def feedback(self):
        msg = self.node.latest.get(ARM+'servol_tcp')
        now = self.node.get_clock().now().nanoseconds
        if msg is None or msg.header.frame_id != 'base_link' or not 0 <= now-stamp_ns(msg) <= MAX_AGE_NS:
            raise RuntimeError('Missing fresh measured ServoL TCP')
        return components(msg.pose)

    def ready(self, *, check_contact=True):
        n = self.node
        diag = n.latest.get(ARM+'diagnostics')
        now = n.get_clock().now().nanoseconds
        if not diag or not diag.status or not 0 <= now-stamp_ns(diag) <= 2_000_000_000:
            raise RuntimeError('Missing arm diagnostics')
        entry = diag.status[0]
        fields = {v.key: v.value for v in entry.values}
        if ord(entry.level) >= 2:
            raise RuntimeError('Arm unavailable: ' + entry.message)
        if fields.get('enable_motion') != 'true' or fields.get('active_goal') != 'false':
            raise RuntimeError(f"Arm unavailable: enable_motion={fields.get('enable_motion')}, "
                               f"active_goal={fields.get('active_goal')}")
        for pub in (self.steps, n.command):
            subscribers, publishers = pub.get_subscription_count(), n.count_publishers(pub.topic_name)
            if not subscribers or publishers != 1:
                raise RuntimeError(f'{pub.topic_name} needs one publisher and a subscriber '
                                   f'(found {publishers} publishers, {subscribers} subscribers)')
        if self.carrying and check_contact:
            n.holding()
        else:
            n.grip_state()

    def drive(self, name, goal, *, until=None, neutral=False, position_tolerance=.002, goal_ready=None):
        n = self.node
        n.get_logger().info(name)
        pid = PosePID(*self.gains)
        deadline = time.monotonic() + 45.
        previous = time.monotonic() - PERIOD
        settled = 0
        while time.monotonic() < deadline:
            self.ready()
            actual = self.feedback()
            start = time.monotonic()
            now = n.get_clock().now()
            reference = actual
            if self.last_sent is not None and 0 < now.nanoseconds-self.last_sent <= MAX_AGE_NS:
                ack = self.accepted(self.last_sent)
                if ack is None:
                    raise RuntimeError('Previous ServoL step was not acknowledged')
                reference = components(ack.pose)
            if until is not None:
                observation = until(actual)
                if observation is not None:
                    return observation
            desired = goal(actual) if callable(goal) else goal
            action, errors = pid.step(actual, reference, desired, max(.001, min(.15, start-previous)))
            at_goal = errors[0] <= position_tolerance and errors[1] <= .025
            settled = settled + 1 if at_goal else 0
            if settled >= 3 and (goal_ready is None or goal_ready()):
                if neutral and abs(n.joints()[-1]) > .045:
                    raise ValueError('Neutral Cartesian goal reached on a different wrist branch')
                return None
            self.send(action, n.get_clock().now())
            previous = start
            time.sleep(max(0., start + PERIOD - time.monotonic()))
        raise RuntimeError(f'{name}: TCP did not converge within 45 s '
                           f'(position error {errors[0] * 1000:.2f} mm, '
                           f'orientation error {np.degrees(errors[1]):.2f} deg)')

    def send(self, action, now):
        if self.last_sent is not None and now.nanoseconds - self.last_sent >= WATCHDOG_NS:
            gap_ms = (now.nanoseconds - self.last_sent) / 1e6
            raise ServoStepTimeout(self.last_sent, f'ServoL command gap reached {gap_ms:.0f} ms')
        delta, _ = decode(action, now.to_msg())
        self.steps.publish(delta)
        # Check acceptance even if the next phase starts after a long pause.
        try:
            wait(lambda: self.accepted(now.nanoseconds), .145,
                 'ServoL step was not accepted by the driver')
        except WaitTimeout as error:
            raise ServoStepTimeout(now.nanoseconds, str(error)) from error
        self.last_sent = now.nanoseconds

    def wait_idle(self, stamp):
        n = self.node

        def idle():
            msg = n.latest.get(ARM+'diagnostics')
            if not msg or not msg.status or stamp_ns(msg) <= stamp + WATCHDOG_NS:
                return None
            entry = msg.status[0]
            if ord(entry.level) >= 2:
                raise RuntimeError('Arm unavailable after ServoL interruption: ' + entry.message)
            fields = {v.key: v.value for v in entry.values}
            if all(fields.get(key) == 'false' for key in ('servol_active', 'active_goal', 'stop_pending')):
                return True
            return None

        wait(idle, 3., 'Could not confirm an idle arm after the ServoL watchdog')
        self.ready()
        self.feedback()

    def resume_after_phase_gap(self):
        stamp = self.last_sent
        age = self.node.get_clock().now().nanoseconds - stamp if stamp is not None else 0
        if age >= MAX_AGE_NS:
            self.wait_idle(stamp)
            self.last_sent = None

    def confirm_interrupted_approach_idle(self, stamp):
        self.wait_idle(stamp)
        if self.node.opening() < 1 - 100/9000:
            raise RuntimeError('Could not confirm open jaws after the ServoL interruption')

    def hold_step(self, *, check_contact=True):
        # A zero local step repeats the controller-acknowledged pose. Stamp it
        # anew only while this task is actively waiting and feedback is healthy.
        now = self.node.get_clock().now()
        if self.last_sent is not None and 0 <= now.nanoseconds-self.last_sent < PERIOD*1e9:
            return
        self.ready(check_contact=check_contact)
        self.feedback()
        self.send([0.] * 7, self.node.get_clock().now())

    def accepted(self, stamp):
        ack = self.node.latest.get(ARM+'servol_accepted')
        if ack is not None and ack.header.frame_id == 'base_link' and stamp_ns(ack) == stamp:
            return ack
        return None

    def drive_until_seen(self, name, goal, observe):
        result = self.drive(name, goal, until=observe)
        if result is not None:
            return result

        def observe_while_holding():
            self.hold_step()
            return observe(self.feedback())

        if self.carrying:
            self.node.event('target_wait_start')
        result = wait(observe_while_holding, 3., name + ': required view was not confirmed')
        if self.carrying:
            self.node.event('target_wait_end')
        return result

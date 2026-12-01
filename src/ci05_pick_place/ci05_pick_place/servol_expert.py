"""One feedback-controlled cube transfer through the VLA ServoL input."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time

import numpy as np
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import PointStamped, PoseStamped
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from rclpy.utilities import remove_ros_args
from scipy.spatial.transform import Rotation
from tf2_ros import TransformException

from .surface import Surface
from .detection import CUBE, PAPER_SIDE
from .episode import RELEASE_CLEARANCE, at, grasp_orientation, placement_result
from .node import CUBE_GRASP_TARGET, JAW_CLEARANCE, MissingSurveyDetection, WaitTimeout, run_node, wait
from .motion_limits import MAX_TCP_SPEED, SERVO_ANGULAR_SPEED, TRAINING_HZ
from .planning import Planner, neutral_wrist_pose
from .random_start import base_edge_retreat
from .recording import record_episode
from .servol_safety import components
from .table_camera import table_bounds, transform_matrix, workspace_file
from .views import camera_model, camera_pose, unoccluded, view_coverage
from .vla_provider import ARM, MAX_AGE_NS, RAW, decode, stamp_ns


PERIOD = 1 / TRAINING_HZ
SEARCH_RISE_SPEED = .080  # m/s along base Z


def limit(vector, maximum):
    return vector * min(1., maximum / max(np.linalg.norm(vector), 1e-12))


def smoothstep(fraction):
    u = np.clip(fraction, 0., 1.)
    return u*u*(3.-2.*u)


def reframe_paper(overview, mount, intrinsics, hint, tcp_bounds):
    """Shift an overhead TCP goal when the visible paper may extend out of frame."""
    camera = overview @ mount
    # The centroid of a clipped sheet can be near its rim. Reserve one full
    # side around the hint, in the camera's image-plane axes.
    offsets = np.array([[x, y] for x in (-PAPER_SIDE, PAPER_SIDE) for y in (-PAPER_SIDE, PAPER_SIDE)])
    footprint = hint + offsets @ camera[:3, :2].T
    if view_coverage(camera, footprint, *intrinsics) == 1.:
        return None
    goal = overview.copy()
    goal[:2, 3] += hint[:2] - camera[:2, 3]
    center, half, _, axes = tcp_bounds
    local = axes @ (goal[:2, 3] - center)
    goal[:2, 3] = center + axes.T @ np.clip(local, -half + .01, half - .01)
    return goal if np.linalg.norm(goal[:2, 3] - overview[:2, 3]) > .002 else None


class PosePID:
    """Position and rotation-vector errors in base axes, with saturation per vector."""
    def __init__(self, position_gains, rotation_gains):
        self.gains = position_gains, rotation_gains
        self.integral = np.zeros((2, 3))
        self.previous = None

    def step(self, measured, reference, goal, dt, max_rise_speed=MAX_TCP_SPEED):
        point, axes = measured
        origin, basis = reference
        desired = Rotation.from_matrix(goal[:3, :3])
        error = np.stack((goal[:3, 3] - origin, (desired * basis.inv()).as_rotvec()))
        measured_error = (np.linalg.norm(goal[:3, 3] - point), (desired * axes.inv()).magnitude())
        rate = np.zeros_like(error) if self.previous is None else (error-self.previous) / dt
        self.previous = error
        steps = []
        for j, speed in enumerate((MAX_TCP_SPEED, SERVO_ANGULAR_SPEED)):
            trial = self.integral[j] + error[j] * dt
            kp, ki, kd = self.gains[j]
            velocity = kp * error[j] + ki * trial + kd * rate[j]
            if ki and np.linalg.norm(velocity) < speed:
                if j == 0 and velocity[2] > max_rise_speed:
                    trial[2] = self.integral[j, 2]
                self.integral[j] = trial
            step = limit(velocity * PERIOD, min(speed * PERIOD, np.linalg.norm(error[j])))
            if j == 0:
                step[2] = min(step[2], max_rise_speed * PERIOD)
            steps.append(step)
        # Advance from the accepted reference. Arrival and contact use measured feedback.
        shift = basis.inv().apply(steps[0])
        turn = basis.inv().apply(steps[1])
        return [*shift, *turn, 0.], measured_error


class ServoExpert:
    def __init__(self, node, gains):
        self.node = node
        self.gains = gains
        workspace = json.loads(workspace_file().read_text())
        self.table = Surface.from_workspace(workspace)
        self.bounds = table_bounds(workspace)
        self.tcp_bounds = table_bounds(workspace, tcp_projection=True)
        self.planner = node.planner = Planner(node.sample('/robot_description').data)
        self.planner.workspace = workspace
        node.subscribe(PoseStamped, ARM+'servol_tcp', qos_profile_sensor_data)
        node.subscribe(PoseStamped, ARM+'servol_accepted', 1)
        node.subscribe(DiagnosticArray, ARM+'diagnostics', 1)
        node.subscribe(PointStamped, '/ci05_vision/target_center', 1)
        self.steps = node.create_publisher(PoseStamped, RAW, 1)
        self.last_sent = None
        self.carrying = False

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

    def drive(self, name, goal, *, until=None, neutral=False, position_tolerance=.002,
              max_rise_speed=MAX_TCP_SPEED):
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
            ack = n.latest.get(ARM+'servol_accepted')
            reference = actual
            if self.last_sent is not None and 0 < now.nanoseconds-self.last_sent <= MAX_AGE_NS:
                if ack is None or stamp_ns(ack) != self.last_sent or ack.header.frame_id != 'base_link':
                    raise RuntimeError('Previous ServoL step was not acknowledged')
                reference = components(ack.pose)
            if until is not None:
                observation = until(actual)
                if observation is not None:
                    return observation
            desired = goal(actual) if callable(goal) else goal
            action, errors = pid.step(actual, reference, desired, max(.001, min(.15, start-previous)), max_rise_speed)
            at_goal = errors[0] <= position_tolerance and errors[1] <= .025
            settled = settled + 1 if at_goal else 0
            if settled >= 3:
                if neutral and abs(n.joints()[-1]) > .045:
                    raise ValueError('Neutral Cartesian goal reached on a different wrist branch')
                return None
            self.send(action, n.get_clock().now())
            previous = start
            time.sleep(max(0., start + PERIOD - time.monotonic()))
        raise RuntimeError(name + ': TCP did not converge within 45 s')

    def send(self, action, now):
        delta, _ = decode(action, now.to_msg())
        self.steps.publish(delta)
        # Check acceptance even if the next phase starts after a long pause.
        wait(lambda: True if self.acknowledged(now.nanoseconds) else None, .145,
             'ServoL step was not accepted by the driver')
        self.last_sent = now.nanoseconds

    def hold_step(self, *, check_contact=True):
        # A zero local step repeats the controller-acknowledged pose. Stamp it
        # anew only while this task is actively waiting and feedback is healthy.
        now = self.node.get_clock().now()
        if self.last_sent is not None and 0 <= now.nanoseconds-self.last_sent < PERIOD*1e9:
            return
        self.ready(check_contact=check_contact)
        self.feedback()
        self.send([0.] * 7, self.node.get_clock().now())

    def acknowledged(self, stamp):
        ack = self.node.latest.get(ARM+'servol_accepted')
        return ack is not None and ack.header.frame_id == 'base_link' and stamp_ns(ack) == stamp

    def check_object(self, point, height):
        center, half, _, axes = self.bounds
        if np.any(np.abs(axes @ (point[:2]-center)) > half - CUBE/2) or abs(point[2]-height) > .06:
            raise ValueError('Object outside the calibrated tabletop')

    def view_cube(self, cube, yaw):
        mount, intrinsics = camera_model(self.node)
        point, axes = self.feedback()
        top = cube + [0., 0., CUBE/2]
        if yaw is None:
            tool_x = axes.as_matrix()[:, 0]
            yaw = np.arctan2(tool_x[1], tool_x[0])
        grasp = grasp_orientation(at(point, axes.as_matrix()), yaw)
        center, half, _, table_axes = self.tcp_bounds
        # Any of the four cube-edge alignments works. Prefer the nearest yaw
        # whose camera-centered view leaves the TCP inside the tabletop.
        for turn in (0., np.pi/2, -np.pi/2, np.pi):
            heading = Rotation.from_rotvec([0., 0., turn]).as_matrix() @ grasp
            right = (heading @ mount[:3, :3])[:, 0]
            camera = camera_pose(top + [0., 0., .32], top, right)
            view = camera @ np.linalg.inv(mount)
            if np.all(np.abs(table_axes @ (view[:2, 3]-center)) < half-.01):
                break
        else:
            raise ValueError('No cube-centered camera view inside the tabletop')

        def looking_at_cube(actual):
            point, axes = actual
            if point[2] < self.table.height(point[:2]) + .080 and point[2] < view[2, 3]:
                return at(np.r_[point[:2], view[2, 3]], axes.as_matrix())
            measured_camera = at(point, axes.as_matrix()) @ mount
            camera = camera_pose(measured_camera[:3, 3], top, right)
            # Recenter before advancing if the cube leaves the usable image
            # region (including the lower strip occupied by the jaws).
            visible = view_coverage(measured_camera, top[None], *intrinsics)
            destination = view[:3, 3] if visible else np.r_[point[:2], max(point[2], view[2, 3])]
            return at(destination, camera[:3, :3] @ mount[:3, :3].T)

        pending = None

        def close_pose(_actual):
            nonlocal pending
            now = self.node.get_clock().now().nanoseconds
            if pending is None or now - stamp_ns(pending) >= 500_000_000:
                pending = self.node.fresh('/ci05_vision/cube')
            if pending is None:
                return None
            # Judge the actual image while moving, even if its TF arrives later.
            try:
                tf = self.node.wrist_tf.lookup_transform('base_link', 'gripper_tcp',
                                                         Time.from_msg(pending.header.stamp))
            except TransformException:
                return None
            observed, yaw = self.node.pose(pending, 'cube')
            pending = None
            camera = transform_matrix(tf.transform) @ mount
            ray = observed + [0., 0., CUBE/2] - camera[:3, 3]
            distance = np.linalg.norm(ray)
            if (.29 <= distance <= .35 and camera[:3, 2] @ ray >= distance * np.cos(np.deg2rad(3))
                    and -ray[2] >= distance * np.cos(np.deg2rad(25))):
                return observed, yaw
            return None

        return self.drive_until_seen('Approach with wrist camera aimed at cube', looking_at_cube, close_pose)

    def drive_until_seen(self, name, goal, observe, *, max_rise_speed=MAX_TCP_SPEED):
        result = self.drive(name, goal, until=observe, max_rise_speed=max_rise_speed)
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

    def grasp(self, cube, yaw):
        n = self.node
        pick_floor = cube[2] - CUBE/2
        point, axes = self.feedback()
        orient = grasp_orientation(at(point, axes.as_matrix()), yaw)
        pick = at(cube, orient)
        clearance = n.jaw_clearance(n.joints(), n.opening(), CUBE_GRASP_TARGET, self.table, tool_pose=pick)
        pick[2, 3] += max(0., JAW_CLEARANCE + .001 - clearance)
        # Keep the grasp reachable through the TCP guard.
        pick[2, 3] = max(pick[2, 3], self.table.height(cube[:2]) + .006)
        n.get_logger().info(f'Grasp in base_link (mm): cube={np.round(cube*1000, 1)}, '
                            f'local surface={pick_floor*1000:.1f}, TCP Z={pick[2,3]*1000:.1f}')

        def approach(actual):
            point, axes = actual
            xy = np.linalg.norm(point[:2]-cube[:2])
            tilt = (Rotation.from_matrix(orient) * axes.inv()).magnitude()
            # Blend down as measured XY and orientation align. Keep the open
            # fingers above the cube during the lateral part of the approach.
            goal = pick.copy()
            goal[2, 3] += .060 * smoothstep(max((xy-.002)/.040, (tilt-.025)/.18))
            return goal

        self.drive('Approach and descend to grasp', approach, position_tolerance=.001)
        measured, _ = self.feedback()
        n.get_logger().info(f'Grasp arrival (mm): measured TCP={np.round(measured*1000, 1)}')
        n.grip('Grasp', CUBE_GRASP_TARGET, self.table, guard=self.ready, on_wait=self.hold_step)
        n.holding()
        self.carrying = True
        return orient

    def find_paper(self, grasp, grip_axes, cube, yaw):
        n = self.node
        mount, intrinsics = camera_model(n)
        center = np.r_[self.bounds[0], self.table.height(self.bounds[0])]
        right = (grip_axes.as_matrix() @ mount[:3, :3])[:, 0]
        camera = camera_pose(center + [0., 0., .54], center, right)
        overview = camera @ np.linalg.inv(mount)
        table_xy, half, _, table_axes = self.bounds
        back, tcp_room = base_edge_retreat(overview[:2, 3], table_xy, half, table_axes)
        _, camera_room = base_edge_retreat(table_xy, table_xy, half, table_axes)
        # Sweep past the central view, including when the grasp is already
        # on the base side. Keep both the TCP and optical center inside the edge.
        distance = max(.160, (grasp[:2]-overview[:2, 3]) @ back + .080)
        overview[:2, 3] += min(distance, tcp_room, camera_room) * back
        frames = self.planner.frames(n.joints(), n.opening())[0]
        to_tcp = np.linalg.inv(frames['gripper_tcp'])
        tool_frames = {name: to_tcp @ pose for name, pose in frames.items()}
        vertices = np.array([[x, y, z] for x in (-.5,.5) for y in (-.5,.5) for z in (-.5,.5)]) * CUBE
        held = grip_axes.inv().apply(vertices @ self.table.axes(yaw).T + cube-grasp)
        corners = np.array([[x, y, 0.] for x in (-.5,.5) for y in (-.5,.5)]) * PAPER_SIDE
        turn = (Rotation.from_matrix(overview[:3, :3]) * grip_axes.inv()).as_rotvec()

        def retreat(actual):
            point, axes = actual
            clearance = self.table.distance(point + axes.apply(held)).min()
            blend = smoothstep(clearance / .035)
            # Grow lateral travel and rotation as the lowest cube corner clears.
            xy = grasp[:2] + blend * (overview[:2, 3]-grasp[:2])
            heading = Rotation.from_rotvec(blend * turn) * grip_axes
            return at(np.r_[xy, overview[2, 3]], heading.as_matrix())

        since = None
        reason = 'no full-target detection'
        pending = None

        def visible(actual):
            nonlocal pending, reason, since
            if self.table.distance(actual[0]) < .080:
                return None
            # A newer image can arrive before TF catches up with the previous one.
            now = n.get_clock().now().nanoseconds
            if since is None:
                since = now * 1e-9
            if pending is None or now - stamp_ns(pending) >= 500_000_000:
                pending = n.fresh('/ci05_vision/target', since)
            msg = pending
            if msg is None:
                return None
            target, angle = n.pose(msg, 'target')
            try:
                tf = n.wrist_tf.lookup_transform('base_link', 'gripper_tcp', Time.from_msg(msg.header.stamp))
            except TransformException:
                if reason == 'no full-target detection':
                    reason = 'missing camera pose at image time'
                return None
            pending = None
            tcp = transform_matrix(tf.transform)
            if (tcp @ mount)[2, 2] > -np.cos(np.deg2rad(8)):
                reason = 'camera is still tilted'
                return None
            world = corners @ self.table.axes(angle).T + target
            patch = (world-tcp[:3, 3]) @ tcp[:3, :3]
            if view_coverage(mount, patch, *intrinsics, bottom=.95) < 1.:
                reason = 'target corners outside the usable image'
                return None
            if unoccluded(mount, patch, tool_frames, self.planner.geometry, intrinsics, held_cube=held):
                self.check_object(target, self.table.height(target[:2]))
                return target, tcp
            reason = 'jaws or held cube overlap the target'
            return None

        def look_from_overview(actual):
            result = visible(actual)
            if result is not None:
                return result
            if since is None or np.linalg.norm(actual[0] - overview[:3, 3]) > .035:
                return None
            msg = n.fresh('/ci05_vision/target_center', since)
            if msg is None or msg.header.frame_id != 'base_link':
                return None
            hint = np.array([msg.point.x, msg.point.y, msg.point.z])
            if not np.isfinite(hint).all():
                return None
            view = reframe_paper(overview, mount, intrinsics, hint, self.tcp_bounds)
            if view is not None:
                return None, view
            return None

        try:
            target, view = self.drive_until_seen('Retreat toward base-side edge until whole target is visible from above',
                                                 retreat, look_from_overview, max_rise_speed=SEARCH_RISE_SPEED)
            if target is not None:
                return target, view
            return self.drive_until_seen('Recenter overhead camera on visible paper', view, visible,
                                         max_rise_speed=SEARCH_RISE_SPEED)
        except WaitTimeout as error:
            raise RuntimeError(f'{error}: {reason}') from error

    def starting_cube(self):
        n = self.node

        def observed():
            pose = n.fresh('/ci05_vision/cube')
            if pose is not None:
                return n.pose(pose, 'cube')
            hint = n.fresh('/ci05_vision/approach_center')
            if hint is not None:
                return n.approach_center(hint), None
            return None

        try:
            return wait(observed, 4., 'Starting view: no fresh cube pose or approach center')
        except WaitTimeout as error:
            raise MissingSurveyDetection(str(error)) from error

    def run(self, output=None):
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
        cube, yaw = self.starting_cube()
        self.check_object(cube, self.table.height(cube[:2])+CUBE/2)
        if output:
            camera_model(n)
        with record_episode(n, output, servol=True) if output else nullcontext():
            self.transfer(cube, yaw)

    def transfer(self, cube, yaw):
        n = self.node
        cube, yaw = self.view_cube(cube, yaw)
        self.check_object(cube, self.table.height(cube[:2])+CUBE/2)
        if n.bag:
            n.bag.start_servo()
            n.event('servol')
            n.event('start')
        orient = self.grasp(cube, yaw)
        n.event('grasp')
        grasp, grip_axes = self.feedback()
        offset = grip_axes.inv().apply(cube-grasp)
        n.event('carry_start')
        target, inspection = self.find_paper(grasp, grip_axes, cube, yaw)
        n.event('target_visible')
        drop = target + [0., 0., CUBE/2 + RELEASE_CLEARANCE]
        release = neutral_wrist_pose(self.planner, n.joints(), drop, orient[:, 2], offset)

        def place(actual):
            point, axes = actual
            held_center = point + axes.apply(offset)
            distance = np.linalg.norm(held_center[:2]-target[:2])
            goal = release.copy()
            # Taper transit clearance while following the tabletop slope.
            goal[2, 3] += .060 * smoothstep(distance / .150)
            goal[2, 3] += max(0., self.table.height(held_center[:2])-target[2]) * smoothstep(distance / (PAPER_SIDE/2))
            return goal

        self.drive('Carry and descend to release while neutralizing wrist', place, neutral=True)
        n.grip('Release', 0, self.table, guard=self.ready,
               on_wait=lambda: self.hold_step(check_contact=False))
        self.carrying = False
        n.event('release')
        n.event('task_end')
        if n.bag:
            n.bag.end_servo()
            clear = release.copy()
            clear[2, 3] += .060
            self.drive('Clear released cube for inspection', clear)
            self.drive('Inspect placement from the target view', inspection)
            n.event('inspection')
            arrived = n.get_clock().now().nanoseconds * 1e-9
            result = placement_result(n, arrived, on_wait=self.hold_step)
            n.bag.result = result
            n.event('result ' + result)
            n.get_logger().info('Placement estimate: ' + result)
        n.get_logger().info('Release confirmed; episode complete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-y', action='store_true', help='Skip the initial operator confirmation')
    parser.add_argument('--record', type=Path, help='Record and inspect one ServoL demonstration')
    parser.add_argument('--kp', type=float, default=2.5)
    parser.add_argument('--ki', type=float, default=0.)
    parser.add_argument('--kd', type=float, default=.05)
    parser.add_argument('--rot-kp', type=float, help='Angular proportional gain (defaults to --kp)')
    parser.add_argument('--rot-ki', type=float, help='Angular integral gain (defaults to --ki)')
    parser.add_argument('--rot-kd', type=float, help='Angular derivative gain (defaults to --kd)')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    position = (args.kp, args.ki, args.kd)
    rotation = tuple(p if r is None else r for p, r in zip(position, (args.rot_kp, args.rot_ki, args.rot_kd)))
    gains = (position, rotation)
    if any(not np.isfinite(g).all() or g[0] <= 0 or min(g[1:]) < 0 for g in gains):
        parser.error('Require finite gains with kp > 0 and ki, kd >= 0')
    run_node(lambda node: ServoExpert(node, gains).run(args.record), args.y, 'servol_expert')

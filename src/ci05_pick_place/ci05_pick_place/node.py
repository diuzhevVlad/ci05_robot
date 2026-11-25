"""One operator-confirmed pick-and-place episode."""
import argparse
import math
import sys
import threading
import time

import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import PointStamped, PoseStamped
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import JointState
from std_msgs.msg import String, UInt16
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .detection import CUBE
from .planning import JOINTS
from .pilz import PilzPlanner
from .table_camera import workspace_file
from moveit_msgs.msg import DisplayTrajectory, RobotTrajectory


JOINT_SPEED_DEG_S = 10.0
TCP_SPEED_MM_S = 150.0
TRANSFER_HEIGHT = .100  # metres above the pickup pose


def joint_trajectory(path, times, velocities, accelerations=None):
    trajectory = JointTrajectory(joint_names=JOINTS)
    for i, q in enumerate(path):
        pt = JointTrajectoryPoint(positions=q.tolist())
        pt.time_from_start.sec, pt.time_from_start.nanosec = divmod(round(times[i] * 1e9), 10**9)
        pt.velocities = velocities[i].tolist()
        if accelerations is not None:
            pt.accelerations = accelerations[i].tolist()
        trajectory.points.append(pt)
    return trajectory


class WaitTimeout(RuntimeError):
    pass


def wait(read, timeout, error):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = read()
        if result is not None:
            return result
        time.sleep(.02)
    raise WaitTimeout(error)


def resolve(future, timeout):
    wait(lambda: True if future.done() else None, timeout, 'Controller timeout')
    return future.result()


class PickPlace(Node):
    def __init__(self, assume_yes=False, name='pick_place'):
        super().__init__(name)
        self.assume_yes = assume_yes
        self.latest = {}
        self.subscribe(String, '/robot_description', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.subscribe(JointState, '/joint_states', qos_profile_sensor_data)
        self.subscribe(PointStamped, '/ci05_vision/approach_center', 1)
        for name in ('cube', 'target'):
            self.subscribe(PoseStamped, '/ci05_vision/' + name, 1)
        self.subscribe(DiagnosticArray, '/ctag2f90_driver/diagnostics', 1)
        self.command = self.create_publisher(UInt16, '/ctag2f90_driver/command', 1)
        self.retreat = ActionClient(self, FollowJointTrajectory, '/iimt_group_controller/interruptible_trajectory')
        self.arm = ActionClient(self, FollowJointTrajectory, '/iimt_group_controller/follow_joint_trajectory')

    def confirm(self, step):
        if not self.assume_yes and input(f'{step}? [y/N] ').strip().lower() != 'y':
            raise EOFError

    def subscribe(self, kind, topic, qos):
        self.create_subscription(kind, topic, lambda msg: self.latest.update({topic: msg}), qos)

    def fresh(self, topic, after=0):
        msg = self.latest.get(topic)
        if msg is None or not hasattr(msg, 'header'):
            return msg
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        age = self.get_clock().now().nanoseconds * 1e-9 - stamp
        return msg if -.05 <= age < .5 and stamp > after else None

    def sample(self, topic, after=0, timeout=4):
        return wait(lambda: self.fresh(topic, after), timeout, 'Missing fresh ' + topic)

    def joints(self):
        msg = self.sample('/joint_states')
        return np.array([msg.position[msg.name.index(name)] for name in JOINTS])

    def observation(self, name, after=0, timeout=4):
        msg = self.sample('/ci05_vision/' + name, after, timeout)
        return self.pose(msg, name)

    @staticmethod
    def pose(msg, name):
        p, r = msg.pose.position, msg.pose.orientation
        xyz = np.array([p.x, p.y, p.z])
        if msg.header.frame_id != 'base_link' or not np.isfinite(xyz).all():
            raise ValueError('Invalid ' + name)
        return xyz, 2 * math.atan2(r.z, r.w)

    def grip_state(self):
        msg = self.sample('/ctag2f90_driver/diagnostics').status[0]
        fields = {v.key: v.value for v in msg.values}
        if msg.level != msg.OK or fields.get('enabled') != '1' or fields.get('enable_motion') != 'True':
            raise RuntimeError('Gripper unavailable')
        return msg, fields

    def grip(self, step, target, table=None, guard=None):
        self.confirm(step)
        _, state = self.grip_state()
        if target == 0 and state["position_reached"] == "1" and int(state["position"]) < 100:
            if guard:
                guard()
            return
        if table is not None:
            before = self.joints()
            for opening in np.linspace(1. - int(state['position']) / 9000, 1. - target / 9000, 15):
                frames, _ = self.planner.frames(before, opening)
                if self.planner.clearance(frames, table) < .005:
                    raise ValueError('Insufficient jaw clearance')
            self.check_start(before)
        if guard:
            guard()
        self.command.publish(UInt16(data=target))
        moving = False

        def completed():
            nonlocal moving
            msg, state = self.grip_state()
            moving |= msg.message == 'moving'
            position = int(state['position'])
            if not target and state["position_reached"] == "1" and position < 100 and msg.message != "moving":
                return True
            if moving and msg.message in ('position_reached', 'torque_contact', 'idle'):
                if target and state['torque_reached'] == '1' and 500 < position < target:
                    return True
                raise RuntimeError('No grip contact' if target else 'Gripper did not open')
        try:
            wait(completed, 18, 'Gripper timeout')
        except KeyboardInterrupt:
            raise RuntimeError('Gripper command may still be active') from None

    def check_start(self, q):
        if max(abs(self.joints() - q)) > .004:
            raise ValueError('Arm moved')

    def move(self, step, *paths, table, opening, guard=None, stop_when=None):
        segments = []
        elapsed = 0.
        for path in paths:
            q, t, v, a = self.planner.cartesian_trajectory(
                path, math.radians(JOINT_SPEED_DEG_S), TCP_SPEED_MM_S / 1000, table, opening)
            first = 1 if segments else 0
            segments.append((q[first:], elapsed + t[first:], v[first:], a[first:]))
            elapsed += t[-1]
        trajectory = tuple(np.concatenate(parts) for parts in zip(*segments))
        state = self.planner.state(trajectory[0][0], opening)
        self.display.publish(DisplayTrajectory(trajectory_start=state,
                             trajectory=[RobotTrajectory(joint_trajectory=joint_trajectory(*trajectory))]))
        self.confirm(step)
        if guard:
            guard()
        return self.send_trajectory(*trajectory, stop_when=stop_when)

    def send_trajectory(self, path, times, velocities, accelerations=None, stop_when=None):
        self.check_start(path[0])
        client = self.retreat if stop_when else self.arm
        if not client.wait_for_server(timeout_sec=2):
            raise RuntimeError('Arm unavailable')
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = joint_trajectory(path, times, velocities, accelerations)
        elapsed = times[-1]
        sent = client.send_goal_async(goal)
        requested_stop = False
        try:
            handle = resolve(sent, 4)
            if not handle.accepted:
                raise RuntimeError('Trajectory rejected')
            finished = handle.get_result_async()
            if stop_when:
                deadline = time.monotonic() + elapsed + 5
                while not finished.done() and time.monotonic() < deadline:
                    if stop_when():
                        reply = resolve(handle.cancel_goal_async(), 3)
                        requested_stop = bool(reply.goals_canceling)
                        break
                    time.sleep(.02)
                result = resolve(finished, max(.1, deadline - time.monotonic()))
            else:
                result = resolve(finished, elapsed + 5)
        except (KeyboardInterrupt, RuntimeError, ValueError):
            handle = resolve(sent, 4)
            if handle.accepted:
                resolve(handle.cancel_goal_async(), 3)
                resolve(handle.get_result_async(), 4)
            raise
        completed = result.status == 4 or (requested_stop and result.status == 5)
        if not completed or result.result.error_code:
            raise RuntimeError(result.result.error_string or 'Trajectory failed')
        return self.get_clock().now().nanoseconds * 1e-9

    def approach_center(self):
        msg = self.sample('/ci05_vision/approach_center')
        center = np.array([msg.point.x, msg.point.y, msg.point.z])
        if msg.header.frame_id != 'base_link' or not np.isfinite(center).all():
            raise ValueError('Invalid approach center')
        return center

    def holding(self):
        if self.grip_state()[1]['torque_reached'] != '1':
            raise ValueError('Grip contact lost')

    def descend_to_cube(self, approach_floor=-math.inf):
        self.planner.clear_previous_cube()
        self.grip('Open', 0)
        center = self.approach_center()
        table = max(center[2] - CUBE / 2, approach_floor)
        center = np.r_[center[:2], table + CUBE / 2]

        def cube_present():
            current, angle = self.observation('cube')
            delta = current - cube
            if np.linalg.norm(delta) > .016 or abs(math.sin(2 * (angle - yaw))) > .35:
                raise ValueError(f'Cube moved (XY {np.linalg.norm(delta[:2])*1000:.0f} mm, '
                                 f'Z {delta[2]*1000:+.0f} mm, yaw {math.degrees(angle-yaw+math.pi/4)%90-45:+.0f} deg)')
            if int(self.grip_state()[1]['position']) > 100:
                raise ValueError('Gripper moved')

        start_q = self.joints()
        arrived = self.move('Approach', self.planner.approach(start_q, center, table), table=table, opening=1.)
        cube, yaw = self.observation('cube', arrived)
        table = cube[2] - CUBE / 2
        descent = self.planner.descend(self.joints(), cube, yaw, table)
        self.move('Descend', *descent, table=table, opening=1., guard=cube_present)

        return cube, yaw, descent[-1][-1]

    def run_planned(self, task):
        client = Node(self.get_name() + '_planning_client')
        try:
            self.planner = PilzPlanner(self.sample('/robot_description').data, client, workspace_file())
            self.display = self.create_publisher(DisplayTrajectory, '/display_planned_path', 1)
            task(self)
        finally:
            client.destroy_node()

    def episode(self):
        start = self.planner.frames(self.joints())[0]['gripper_tcp'].copy()
        min_table_z = self.planner.workspace.get('table_z')
        if min_table_z is None:
            raise ValueError('Teach the table first: reset_cube --teach')
        cube, cube_yaw, pickup_q = self.descend_to_cube(min_table_z)
        table = cube[2] - CUBE / 2

        def plan_line(xyz, opening):
            q = self.joints()
            orientation = self.planner.frames(q)[0]['gripper_tcp'][:3, :3]
            return self.planner.line(q, xyz, orientation, table, opening)

        def tcp_position():
            return self.planner.frames(self.joints())[0]['gripper_tcp'][:3, 3]

        self.grip('Grasp', 5900, table)
        grasp_pose = self.planner.frames(self.joints())[0]['gripper_tcp']
        pickup = grasp_pose[:3, 3]
        grasp_orientation = grasp_pose[:3, :3]

        cube_offset = cube - pickup
        self.check_start(pickup_q)
        self.holding()
        opening = 1 - int(self.grip_state()[1]['position']) / 9000
        self.planner.attach(grasp_pose, cube, cube_yaw)
        self.planner.lifting_off = True
        raised = pickup + [0, 0, .060]
        up = plan_line(raised, opening)
        retreat = np.r_[start[:2, 3], max(start[2, 3], raised[2])]
        back = self.planner.ptp(up[-1], retreat, start[:3, :3], table, opening)
        lift_started = self.get_clock().now().nanoseconds * 1e-9
        target = None
        cleared = False

        def target_visible():
            nonlocal target, cleared
            self.holding()
            if not cleared:
                cleared = tcp_position()[2] >= pickup[2] + .059
            msg = self.fresh('/ci05_vision/target', lift_started)
            if cleared and msg is not None:
                target, _ = self.pose(msg, 'target')
                return True
            return False

        arrived = self.move('Lift', up, back, table=table, opening=opening,
                            stop_when=target_visible, guard=self.holding)
        self.planner.lifting_off = False
        if target is None:
            target, _ = self.observation('target', arrived)

        table = target[2]
        height = min(tcp_position()[2], pickup[2] + TRANSFER_HEIGHT)
        above = np.r_[target[:2] - cube_offset[:2], height]

        def target_present():
            self.holding()
            if np.linalg.norm(self.observation('target')[0] - target) > .008:
                raise ValueError('Target moved')

        opening = 1 - int(self.grip_state()[1]['position']) / 9000
        transit_table = max(table, min_table_z)
        across = self.planner.ptp(self.joints(), above, grasp_orientation, transit_table, opening)
        self.move('Transfer', across, table=transit_table, opening=opening, guard=target_present)
        release = tcp_position()
        release_z = table + CUBE / 2 + .015 - cube_offset[2]
        if not 0 < release[2] - release_z < TRANSFER_HEIGHT + .025:
            raise ValueError('Unexpected release height')
        release[2] = release_z
        self.move('Lower', plan_line(release, opening), table=table, opening=opening, guard=self.holding)
        self.grip('Release', 0, table, self.holding)
        self.planner.place(np.r_[release[:2] + cube_offset[:2], table + CUBE / 2], cube_yaw)
        self.move('Retract', plan_line(tcp_position() + [0, 0, .035], 1.), table=table, opening=1.)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-y', action='store_true', help='Run all steps without confirmation')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    run_node(PickPlace.episode, args.y, 'pick_place', planned=True)


def run_node(task, assume_yes, name, planned=False):
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = PickPlace(assume_yes, name)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
        if planned:
            node.run_planned(task)
        else:
            task(node)
    except EOFError:
        pass
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (RuntimeError, ValueError) as error:
        sys.exit(str(error))
    finally:
        executor.shutdown()
        thread.join()
        node.destroy_node()
        rclpy.shutdown()

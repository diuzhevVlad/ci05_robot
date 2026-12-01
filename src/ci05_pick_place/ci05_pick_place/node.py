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
from rclpy.task import Future
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import JointState
from std_msgs.msg import String, UInt16
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .detection import POSE_WINDOW
from .planning import JOINTS, JOINT_SPEED, TCP_SPEED
from .pilz import PilzPlanner
from .table_camera import workspace_file
from moveit_msgs.msg import DisplayTrajectory, RobotTrajectory

CUBE_GRASP_TARGET = 5900
JAW_CLEARANCE = .005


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


class MissingSurveyDetection(WaitTimeout):
    exit_code = 3


class UnobservableCarry(RuntimeError):
    exit_code = 4


class PickupPlanRejected(RuntimeError):
    exit_code = 5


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
        self.bag = None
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

    def sample(self, topic, after=0, timeout=4, *, on_wait=None):
        def read():
            if on_wait:
                on_wait()
            return self.fresh(topic, after)
        return wait(read, timeout, 'Missing fresh ' + topic)

    def joints(self):
        msg = self.sample('/joint_states')
        return np.array([msg.position[msg.name.index(name)] for name in JOINTS])

    def observation(self, name, after=0, timeout=4):
        msg = self.sample('/ci05_vision/' + name, after, timeout)
        return self.pose(msg, name)

    def settled_pose(self, name, stopped, *, on_wait=None):
        # Flush moving-camera frames from the detector's rolling estimate.
        after = stopped
        deadline = time.monotonic() + 8
        for count in range(POSE_WINDOW):
            try:
                msg = self.sample('/ci05_vision/' + name, after, min(4., deadline - time.monotonic()),
                                  on_wait=on_wait)
            except WaitTimeout as error:
                raise WaitTimeout(f'{error} ({count}/{POSE_WINDOW} fresh post-arrival poses)') from error
            stamp = msg.header.stamp
            after = stamp.sec + stamp.nanosec * 1e-9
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

    def opening(self):
        return 1 - int(self.grip_state()[1]["position"]) / 9000

    def event(self, name):
        if self.bag:
            self.bag.command("/pick_place/event", String(data=name))

    def jaw_clearance(self, joints, start_opening, target, table, *, tool_pose=None):
        def clearance(opening):
            frames = self.planner.frames(joints, opening)[0]
            if tool_pose is None:
                return self.planner.clearance(frames, table)
            # Only the gripper is rigidly relocated to the proposed TCP pose.
            move = tool_pose @ np.linalg.inv(frames['gripper_tcp'])
            gripper = {name: move @ frames[name] for name in self.planner.geometry if name.startswith('gripper_')}
            return self.planner.clearance(gripper, table, gripper)
        return min(clearance(opening) for opening in np.linspace(start_opening, 1. - target / 9000, 15))

    def grip(self, step, target, table=None, guard=None, *, require_empty=False, on_wait=None):
        self.confirm(step)
        if on_wait:
            on_wait()
        _, state = self.grip_state()
        if require_empty and state['torque_reached'] == '1' and int(state['position']) >= 100:
            raise RuntimeError('Gripper reports contact before survey; secure the object and start with empty jaws')
        if target == 0 and state["position_reached"] == "1" and int(state["position"]) < 100:
            if guard:
                guard()
            return
        if table is not None:
            before = self.joints()
            if self.jaw_clearance(before, 1. - int(state['position']) / 9000, target, table) < JAW_CLEARANCE:
                raise ValueError('Insufficient jaw clearance')
            self.check_start(before)
        if guard:
            guard()
        command = UInt16(data=target)
        issued = self.get_clock().now().nanoseconds
        self.command.publish(command)
        if self.bag:
            self.bag.command('/ctag2f90_driver/command', command, issued)
        moving = False

        def completed():
            nonlocal moving
            if on_wait:
                on_wait()
            msg, state = self.grip_state()
            moving |= msg.message == 'moving'
            position = int(state['position'])
            if not target and state["position_reached"] == "1" and position < 100 and msg.message != "moving":
                return True
            if moving and msg.message in ('position_reached', 'torque_contact', 'idle'):
                if target and state['torque_reached'] == '1' and 500 < position < target:
                    return True
                reason = 'No grip contact' if target else 'Gripper did not open'
                raise RuntimeError(f'{reason}: requested={target}, measured={position}, '
                                   f'position_reached={state["position_reached"]}, torque_reached={state["torque_reached"]}')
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
        for segment in paths:
            if len(segment) == 4:
                q, t, v, a = segment
            else:
                path, times = segment
                q, t, v, a = self.planner.cartesian_trajectory(
                    path, JOINT_SPEED, TCP_SPEED, table, opening, times)
            q, t, v, a = self.planner.execution_timing((q, t, v, a))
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
            if self.bag:
                self.event('goal ' + bytes(handle.goal_id.uuid).hex())
                self.bag.command('/pick_place/trajectory', goal.trajectory)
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

    def approach_center(self, msg=None):
        if msg is None:
            msg = self.sample('/ci05_vision/approach_center')
        center = np.array([msg.point.x, msg.point.y, msg.point.z])
        if msg.header.frame_id != 'base_link' or not np.isfinite(center).all():
            raise ValueError('Invalid approach center')
        return center

    def holding(self):
        if self.grip_state()[1]['torque_reached'] != '1':
            raise ValueError('Grip contact lost')

    def run_planned(self, task):
        client = Node(self.get_name() + '_planning_client')
        try:
            self.planner = PilzPlanner(self.sample('/robot_description').data, client, workspace_file())
            self.planner.load_execution_limits()
            self.display = self.create_publisher(DisplayTrajectory, '/display_planned_path', 1)
            task(self)
        finally:
            client.destroy_node()


def main():
    from .episode import demonstrate
    parser = argparse.ArgumentParser()
    parser.add_argument('-y', action='store_true', help='Run all steps without confirmation')
    parser.add_argument('--record', metavar='DIR', help='Save the demonstration as an MCAP bag')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    run_node(lambda node: demonstrate(node, args.record), args.y, 'pick_place', planned=True)


def run_node(task, assume_yes, name, planned=False):
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = PickPlace(assume_yes, name)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    finished = Future()
    thread = threading.Thread(target=executor.spin_until_future_complete, args=(finished,), daemon=True)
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
    except (MissingSurveyDetection, UnobservableCarry, PickupPlanRejected) as error:
        print(error, file=sys.stderr)
        raise SystemExit(error.exit_code) from None
    except (RuntimeError, ValueError) as error:
        node.get_logger().error(str(error))
        raise SystemExit(1) from None
    finally:
        finished.set_result(None)
        thread.join()
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()

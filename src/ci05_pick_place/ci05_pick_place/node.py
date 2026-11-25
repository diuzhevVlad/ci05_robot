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
from trajectory_msgs.msg import JointTrajectoryPoint

from .detection import CUBE
from .planning import JOINTS, Planner


JOINT_SPEED_DEG_S = 10.0
TCP_SPEED_MM_S = 150.0
TRANSFER_HEIGHT = .100  # metres above the pickup pose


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

    def move(self, step, path, guard=None):
        self.confirm(step)
        if guard:
            guard()
        return self.execute(path)

    def execute(self, path, stop_when=None, corner=None):
        self.check_start(path[0])
        client = self.retreat if stop_when else self.arm
        if not client.wait_for_server(timeout_sec=2):
            raise RuntimeError('Arm unavailable')
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINTS
        times, velocities = self.planner.trajectory_timing(
            path, math.radians(JOINT_SPEED_DEG_S), TCP_SPEED_MM_S / 1000, corner)
        for i, q in enumerate(path):
            pt = JointTrajectoryPoint(positions=q.tolist())
            pt.time_from_start.sec, pt.time_from_start.nanosec = divmod(round(times[i] * 1e9), 10**9)
            if velocities is not None:
                pt.velocities = velocities[i].tolist()
            goal.trajectory.points.append(pt)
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

    def descend_to_cube(self):
        self.grip('Open', 0)
        self.confirm('Approach')
        center = self.approach_center()
        table = center[2] - CUBE / 2

        def cube_present():
            current, angle = self.observation('cube')
            delta = current - cube
            if np.linalg.norm(delta) > .016 or abs(math.sin(2 * (angle - yaw))) > .35:
                raise ValueError(f'Cube moved (XY {np.linalg.norm(delta[:2])*1000:.0f} mm, '
                                 f'Z {delta[2]*1000:+.0f} mm, yaw {math.degrees(angle-yaw+math.pi/4)%90-45:+.0f} deg)')
            if int(self.grip_state()[1]['position']) > 100:
                raise ValueError('Gripper moved')

        start_q = self.joints()
        arrived = self.execute(self.planner.approach(start_q, center, table))
        cube, yaw = self.observation('cube', arrived)
        table = cube[2] - CUBE / 2
        descent = self.planner.descend(self.joints(), cube, yaw, table)
        self.move('Descend', descent, cube_present)

        return cube, descent[-1]

    def run(self):
        self.planner = Planner(self.sample('/robot_description').data)
        start = self.planner.frames(self.joints())[0]['gripper_tcp'].copy()
        cube, pickup_q = self.descend_to_cube()
        table = cube[2] - CUBE / 2

        def plan_line(xyz, orientation=None):
            q = self.joints()
            if orientation is None:
                orientation = self.planner.frames(q)[0]['gripper_tcp'][:3, :3]
            _, state = self.grip_state()
            opening = 1 - int(state['position']) / 9000
            return self.planner.line(q, xyz, orientation, table, opening)

        def tcp_position():
            return self.planner.frames(self.joints())[0]['gripper_tcp'][:3, 3]

        self.grip('Grasp', 5900, table)
        grasp_pose = self.planner.frames(self.joints())[0]['gripper_tcp']
        pickup = grasp_pose[:3, 3]
        grasp_orientation = grasp_pose[:3, :3]

        cube_offset = cube - pickup
        self.confirm('Lift')
        self.check_start(pickup_q)
        self.holding()
        up = plan_line(pickup + [0, 0, .060])
        opening = 1 - int(self.grip_state()[1]['position']) / 9000
        back = self.planner.line(up[-1], start[:3, 3], start[:3, :3], table, opening)
        path = np.vstack((up, back[1:]))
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

        arrived = self.execute(path, stop_when=target_visible, corner=len(up) - 1)
        if target is None:
            target, _ = self.observation('target', arrived)

        table = target[2]
        height = min(tcp_position()[2], pickup[2] + TRANSFER_HEIGHT)
        above = np.r_[target[:2] - cube_offset[:2], height]

        def target_present():
            self.holding()
            if np.linalg.norm(self.observation('target')[0] - target) > .008:
                raise ValueError('Target moved')

        self.move('Transfer', plan_line(above, grasp_orientation), target_present)
        release = tcp_position()
        release_z = table + CUBE / 2 + .015 - cube_offset[2]
        if not 0 < release[2] - release_z < TRANSFER_HEIGHT + .025:
            raise ValueError('Unexpected release height')
        release[2] = release_z
        self.move('Lower', plan_line(release), self.holding)
        self.grip('Release', 0, table, self.holding)
        self.move('Retract', plan_line(tcp_position() + [0, 0, .035]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-y', action='store_true', help='Run all steps without confirmation')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    run_node(PickPlace.run, args.y, 'pick_place')


def run_node(task, assume_yes, name):
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = PickPlace(assume_yes, name)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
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

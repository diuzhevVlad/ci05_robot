#!/usr/bin/env python3
"""Launch mock-only CI-05, check portable assets and execute a small fake goal."""
import os
import signal
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ['ROS_DOMAIN_ID'] = '218'
os.environ['ROS_LOCALHOST_ONLY'] = '1'

import rclpy
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint


def main():
    with tempfile.TemporaryFile(mode='w+') as log:
        process = subprocess.Popen([
            'ros2', 'launch', 'ci05_description', 'ci05.launch.py',
            'mode:=mock', 'enable_motion:=true', 'rviz:=false'],
            stdout=log, stderr=log, start_new_session=True)
        rclpy.init()
        node = rclpy.create_node('ci05_mock_smoke')
        latest = {}
        node.create_subscription(JointState, '/joint_states',
                                 lambda msg: latest.update(joints=msg), qos_profile_sensor_data)
        node.create_subscription(String, '/robot_description',
                                 lambda msg: latest.update(description=msg.data),
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        client = ActionClient(node, FollowJointTrajectory,
                              '/iimt_group_controller/follow_joint_trajectory')
        try:
            deadline = time.monotonic() + 15
            while len(latest) < 2 and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.1)
                if process.poll() is not None:
                    raise RuntimeError('Bringup exited')
            assert len(latest) == 2, 'Missing joint states or robot description'
            model = ET.fromstring(latest['description'])
            names = [j.get('name') for j in model.findall("joint[@type='revolute']")]
            assert list(latest['joints'].name) == names
            for mesh in model.findall('.//mesh'):
                filename = mesh.get('filename')
                assert filename.startswith('file://') and Path(filename[7:]).is_file()
            assert client.wait_for_server(timeout_sec=5)
            q = list(latest['joints'].position)
            goal = FollowJointTrajectory.Goal()
            goal.trajectory.joint_names = names
            # This speed exposes accidental hardware pre-roll in an instantaneous
            # mock: a 320 ms shift would exceed the default 0.05 rad path bound.
            for seconds, position in [(0, q), (2, q[:-1] + [q[-1] + .6])]:
                point = JointTrajectoryPoint()
                point.positions = position
                point.time_from_start.sec = seconds
                goal.trajectory.points.append(point)
            future = client.send_goal_async(goal)
            rclpy.spin_until_future_complete(node, future, timeout_sec=5)
            assert future.done() and future.result().accepted
            future = future.result().get_result_async()
            rclpy.spin_until_future_complete(node, future, timeout_sec=10)
            assert future.done(), 'Goal result timeout'
            result = future.result()
            assert result.status == 4 and result.result.error_code == 0, str(result)
            print('PASS: mock bringup, matching joints, resolved meshes, trajectory success')
        except BaseException:
            log.seek(0)
            print(log.read())
            raise
        finally:
            node.destroy_node()
            rclpy.shutdown()
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


if __name__ == '__main__':
    main()

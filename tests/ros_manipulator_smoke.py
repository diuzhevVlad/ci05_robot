#!/usr/bin/env python3
"""End-to-end arm + gripper mock test, including TF and portable URDF export."""
import os
import signal
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ['ROS_DOMAIN_ID'] = '216'
os.environ['ROS_LOCALHOST_ONLY'] = '1'

import rclpy
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String, UInt16
from tf2_msgs.msg import TFMessage
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from ci05_manipulator.model import export


def main():
    with tempfile.TemporaryFile(mode='w+') as log:
        process = subprocess.Popen(['ros2', 'launch', 'ci05_manipulator', 'manipulator.launch.py',
                                    'mode:=mock', 'enable_motion:=true', 'rviz:=false'],
                                   stdout=log, stderr=log, start_new_session=True)
        rclpy.init()
        node = rclpy.create_node('manipulator_smoke')
        latest, tf = {}, {}
        node.create_subscription(JointState, '/joint_states', lambda msg: latest.update(state=msg), qos_profile_sensor_data)
        node.create_subscription(String, '/robot_description', lambda msg: latest.update(description=msg.data),
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        node.create_subscription(TFMessage, '/tf', lambda msg: tf.update({t.child_frame_id: t for t in msg.transforms}), 50)
        node.create_subscription(TFMessage, '/tf_static', lambda msg: tf.update({t.child_frame_id: t for t in msg.transforms}),
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        command = node.create_publisher(UInt16, '/ctag2f90_driver/command', 1)
        client = ActionClient(node, FollowJointTrajectory, '/iimt_group_controller/follow_joint_trajectory')

        def wait(condition, timeout=12):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.05)
                if condition():
                    return
                if process.poll() is not None:
                    raise AssertionError('Bringup exited')
            raise AssertionError('Condition timeout')

        try:
            wait(lambda: 'state' in latest and 'description' in latest and command.get_subscription_count() == 1)
            expected = [f'joint{i}' for i in range(1, 7)] + ['gripper_joint']
            assert list(latest['state'].name) == expected
            links = {link.get('name') for link in ET.fromstring(latest['description']).findall('link')}
            camera_links = {'zed_left_raw_optical_frame', 'zed_left_rectified_optical_frame'}
            assert camera_links <= links and len(links - camera_links) == 20
            wait(lambda: {'gripper_left_pad_link', 'link6', *camera_links} <= tf.keys())
            assert client.wait_for_server(timeout_sec=5)
            q = list(latest['state'].position[:6])
            goal = FollowJointTrajectory.Goal()
            goal.trajectory.joint_names = expected[:6]
            for seconds, positions in [(0, q), (2, q[:-1] + [q[-1] + .02])]:
                point = JointTrajectoryPoint()
                point.positions = positions
                point.time_from_start.sec = seconds
                goal.trajectory.points.append(point)
            future = client.send_goal_async(goal)
            rclpy.spin_until_future_complete(node, future, timeout_sec=5)
            assert future.done() and future.result().accepted
            result = future.result().get_result_async()
            command.publish(UInt16(data=1000))
            rclpy.spin_until_future_complete(node, result, timeout_sec=10)
            assert result.done() and result.result().status == 4 and result.result().result.error_code == 0
            wait(lambda: abs(latest['state'].position[5] - (q[5] + .02)) < .003
                 and abs(latest['state'].position[6] - (1 - 1000 / 9000)) < 1e-8)
            with tempfile.TemporaryDirectory() as directory:
                path = export(Path(directory) / 'asset')
                root = ET.parse(path).getroot()
                assert {link.get('name') for link in root.findall('link')} == links
                for mesh in root.findall('.//mesh'):
                    assert '://' not in mesh.get('filename')
                    assert (path.parent / mesh.get('filename')).is_file()
            print('PASS: 7-joint state, gripper TF, concurrent mock commands, self-contained export')
        except BaseException:
            log.seek(0)
            print(log.read())
            raise
        finally:
            node.destroy_node()
            rclpy.shutdown()
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


if __name__ == '__main__':
    main()

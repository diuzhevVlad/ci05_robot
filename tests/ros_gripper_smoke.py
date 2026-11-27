#!/usr/bin/env python3
"""Standalone gripper integration test: mock only, never opens a serial port."""
import os
import signal
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ['ROS_DOMAIN_ID'] = '217'
os.environ['ROS_LOCALHOST_ONLY'] = '1'

import rclpy
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from std_msgs.msg import UInt16, String
from sensor_msgs.msg import JointState
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus


def stop(process):
    if process.poll() is None:
        process.send_signal(signal.SIGINT)  # ros2 launch forwards the signal to its child.
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def main():
    with tempfile.TemporaryFile(mode='w+') as log:
        processes = []

        def start(package, launch, *arguments):
            process = subprocess.Popen(['ros2', 'launch', package, launch, *arguments],
                                       stdout=log, stderr=log, start_new_session=True)
            processes.append(process)
            return process

        rclpy.init()
        node = rclpy.create_node('gripper_smoke')
        latest = {}
        node.create_subscription(UInt16, '/ctag2f90_driver/state',
                                 lambda m: latest.update(raw=m.data), qos_profile_sensor_data)
        node.create_subscription(JointState, '/joint_states',
                                 lambda m: latest.update(joints=m), qos_profile_sensor_data)
        node.create_subscription(DiagnosticArray, '/ctag2f90_driver/diagnostics',
                                 lambda m: latest.update(diag=m.status[0]), 10)
        node.create_subscription(String, '/robot_description',
                                 lambda m: latest.update(description=m.data),
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        command = node.create_publisher(UInt16, '/ctag2f90_driver/command', 1)

        def wait(condition, timeout=10):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.05)
                if condition():
                    return
            raise AssertionError(f'Condition timeout; state={latest}')

        try:
            start('ctag2f90_description', 'display.launch.py', 'gui:=false', 'rviz:=false')
            driver = start('ctag2f90_driver', 'gripper.launch.py', 'use_mock_hardware:=true')
            wait(lambda: all(k in latest for k in ['raw', 'joints', 'diag', 'description'])
                 and command.get_subscription_count() == 1)
            for mesh in ET.fromstring(latest['description']).findall('.//mesh'):
                self_path = mesh.get('filename')
                assert self_path.startswith('file://') and Path(self_path[7:]).is_file()
            command.publish(UInt16(data=1000))
            end = time.monotonic() + 1
            wait(lambda: time.monotonic() >= end)
            assert latest['raw'] == 0, 'Disabled motion accepted a command'
            assert latest['joints'].name == ['gripper_joint']
            assert list(latest['joints'].position) == [1.]
            stop(driver)
            latest.pop('diag')
            driver = start('ctag2f90_driver', 'gripper.launch.py', 'use_mock_hardware:=true', 'enable_motion:=true')
            wait(lambda: 'diag' in latest and any(v.key == 'enable_motion' and v.value == 'True'
                                                for v in latest['diag'].values)
                 and command.get_subscription_count() == 1)
            command.publish(UInt16(data=9001))
            end = time.monotonic() + .5
            wait(lambda: time.monotonic() >= end)
            assert latest['raw'] == 0, 'Invalid target was accepted'
            for target in [1000, 0]:
                command.publish(UInt16(data=target))
                wait(lambda: latest['raw'] == target and latest['diag'].message in ['idle', 'position_reached'])
                wait(lambda: abs(latest['joints'].position[0] - (1 - target / 9000)) < 1e-8)
                assert latest['diag'].level == DiagnosticStatus.OK
                fields = {v.key: v.value for v in latest['diag'].values}
                assert fields['command_speed_percent'] == '100'
                assert fields['command_torque_percent'] == '20'
            print('PASS: standalone description, disabled/range rejection, mock close/open, raw and joint feedback')
        except BaseException:
            log.seek(0)
            print(log.read())
            raise
        finally:
            for process in reversed(processes):
                stop(process)
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()

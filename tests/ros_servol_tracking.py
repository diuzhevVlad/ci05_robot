"""Exercise ServoL following error and command lead against a network-free SDK."""
import os
import signal
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ['ROS_DOMAIN_ID'] = '213'
os.environ['ROS_LOCALHOST_ONLY'] = '1'

import rclpy
import yaml
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import PoseStamped
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState

from ci05_manipulator.model import installed_model
from ci05_pick_place.servol_safety import components


def run_case(config, name, increment, expected_fault):
    fixture = Path('build/iimt_ros2_driver/iimt_driver_error_fixture').resolve()
    env = dict(os.environ, IIMT_TEST_SERVO_SEED='1', IIMT_TEST_DELAY_SERVO='1',
               IIMT_TEST_FOLLOW_COMMAND=str(int(name == 'following')))
    node = rclpy.create_node('test_' + name)
    feedback, commands, statuses, poses = [], [], [], []
    root = '/' + name + '/iimt_ros2_driver/'
    node.create_subscription(JointState, '/' + name + '/joint_states', feedback.append, qos_profile_sensor_data)
    node.create_subscription(JointState, root + 'setpoint', commands.append, qos_profile_sensor_data)
    node.create_subscription(DiagnosticArray, root + 'diagnostics', statuses.append, 1)
    node.create_subscription(PoseStamped, root + 'servol_tcp', poses.append, qos_profile_sensor_data)
    pub = node.create_publisher(PoseStamped, root + 'servol_target', 1)

    def pump(duration):
        end = time.monotonic() + duration
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.004)

    with tempfile.TemporaryFile(mode='w+') as log:
        proc = subprocess.Popen([fixture, '--ros-args', '--params-file', config,
                                 '-r', '__ns:=/' + name], env=env, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 8
            while not (poses and feedback and pub.get_subscription_count()) and time.monotonic() < deadline:
                pump(.05)
            assert poses and feedback and pub.get_subscription_count(), 'No fixture feedback'
            target = poses[-1]
            _, initial = components(target.pose)
            initial_joint = feedback[-1].position[5]
            peak_lead = 0.
            for i in range(22):
                # Hold a blocked axis at 0.065 rad: inside the lead cap but outside tracking tolerance.
                angle = min((i + 1) * increment, .065 if name == 'stuck' else .20)
                q = target.pose.orientation
                q.x, q.y, q.z, q.w = (initial * Rotation.from_rotvec([0., 0., angle])).as_quat().tolist()
                target.header.stamp = node.get_clock().now().to_msg()
                pub.publish(target)
                pump(.1)
                if commands:
                    peak_lead = max(peak_lead, abs(commands[-1].position[5] - feedback[-1].position[5]))
            assert commands and statuses
            status = statuses[-1].status[0]
            if expected_fault:
                assert ord(status.level) == 2 and expected_fault in status.message, status.message
                assert 'joint=joint6' in status.message, status.message
                assert all(abs(cmd.position[5]-initial_joint) <= .08 for cmd in commands)
                count = len(commands)
                pump(.25)
                assert count == len(commands), 'Fault did not stop ServoJ dispatch'
            else:
                assert ord(status.level) < 2, status.message
                assert abs(feedback[-1].position[5]-initial_joint) > .18
                assert peak_lead > .05, 'Scenario did not exceed the old tracking threshold'
            print(f'PASS: {name}, peak joint6 lead {peak_lead:.3f} rad')
        except BaseException:
            log.seek(0)
            print(log.read()[-4000:])
            raise
        finally:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            node.destroy_node()


def main():
    params = dict(enable_motion=True, feedback_transport='sdk', command_rate=125., read_rate=125.,
                  trajectory_advance_ms=330., diagnostics_period=.05,
                  robot_description=ET.tostring(installed_model(None)[0], encoding='unicode'),
                  servol=dict(enabled=True, workspace=[0., 0., 1., 1., 0., -1.]))
    with rclpy.init(), tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / 'params.yaml'
        config.write_text(yaml.safe_dump({'/**': {'ros__parameters': params}}))
        run_case(config, 'following', .018, None)
        run_case(config, 'stuck', .012, 'ServoL delayed tracking error')
        run_case(config, 'excess_lead', .055, 'ServoL joint command lead exceeded')


if __name__ == '__main__':
    main()

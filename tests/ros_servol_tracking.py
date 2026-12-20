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


def run_case(config, name, increment, *, blocked=False):
    fixture = Path('build/iimt_ros2_driver/iimt_driver_error_fixture').resolve()
    env = dict(os.environ, IIMT_TEST_SERVO_SEED='1', IIMT_TEST_DELAY_SERVO=str(int(name != 'prompt')),
               IIMT_TEST_FOLLOW_COMMAND=str(int(not blocked)))
    if name == 'excess_lead':
        env['IIMT_TEST_FEEDBACK_JUMP'] = '1'
    if name == 'following':
        trigger = config.parent / 'unsettled'
        env.update(IIMT_TEST_STOP_FAIL='1', IIMT_TEST_NATIVE_UNSETTLED='1',
                   IIMT_TEST_SETTLING_TRIGGER=str(trigger))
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
                # Hold the blocked axis beyond the old 0.05 rad fault threshold.
                angle = min((i + 1) * increment, .065 if name == 'stuck' else .20)
                q = target.pose.orientation
                q.x, q.y, q.z, q.w = (initial * Rotation.from_rotvec([0., 0., angle])).as_quat().tolist()
                target.header.stamp = node.get_clock().now().to_msg()
                pub.publish(target)
                pump(.1)
                if commands:
                    peak_lead = max(peak_lead, abs(commands[-1].position[5] - feedback[-1].position[5]))
            assert commands and statuses
            fields = {v.key: v.value for v in statuses[-1].status[0].values}
            assert 'servol_feedback_delay_ms' not in fields

            status = statuses[-1].status[0]
            assert ord(status.level) < 2 and fields['servol_active'] == 'true', status.message
            if blocked:
                assert peak_lead > (.08 if name == 'excess_lead' else .05)
                assert all(abs(cmd.position[5]-initial_joint) <= .080001 for cmd in commands)
                assert abs(commands[-1].position[5]-commands[-8].position[5]) < .001
                count = len(commands)
                target.header.stamp = node.get_clock().now().to_msg()
                pub.publish(target)
                pump(.1)
                assert len(commands) > count, 'Tracking difference stopped the stream'
            else:
                assert abs(feedback[-1].position[5]-initial_joint) > .18
                if name == 'prompt':
                    speed = max(abs(b.position[5] - a.position[5]) /
                                ((rclpy.time.Time.from_msg(b.header.stamp) -
                                  rclpy.time.Time.from_msg(a.header.stamp)).nanoseconds * 1e-9)
                                for a, b in zip(commands, commands[1:]))
                    assert speed > .28, f'Prompt joint motion was rate-limited to {speed:.3f} rad/s'
                else:
                    assert peak_lead > .05, 'Delayed fixture did not exercise the lead budget'
            if name == 'following':
                # A verified stationary pause can resume without SDK Stop.
                for _ in range(8):
                    target.header.stamp = node.get_clock().now().to_msg()
                    pub.publish(target)
                    pump(.1)
                pump(.5)
                entry = statuses[-1].status[0]
                assert ord(entry.level) < 2 and dict((v.key, v.value) for v in entry.values)['servol_active'] == 'false'
                count = len(commands)
                pump(.1)
                assert len(commands) == count
                q.x, q.y, q.z, q.w = initial.as_quat().tolist()
                target.header.stamp = node.get_clock().now().to_msg()
                pub.publish(target)
                pump(.15)
                assert len(commands) > count, 'Fresh target did not resume after stationary timeout'
                # Queued commands alone can settle under checked braking. Keep
                # feedback moving so the watchdog must request Stop/Clear.
                trigger.touch()
                deadline = time.monotonic() + 2.5
                while ord(statuses[-1].status[0].level) < 2 and time.monotonic() < deadline:
                    pump(.05)
                error = statuses[-1].status[0]
                assert ord(error.level) == 2 and 'Stop=false Clear=true' in error.message, error.message
                print('PASS: stationary watchdog resumes; moving watchdog retains failed stop')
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
                  servol=dict(enabled=True, workspace=[0., 0., 1., 1., 0., -1., 0., 0.]))
    with rclpy.init(), tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / 'params.yaml'
        config.write_text(yaml.safe_dump({'/**': {'ros__parameters': params}}))
        run_case(config, 'prompt', .055)
        run_case(config, 'following', .018)
        run_case(config, 'fast_following', .055)
        run_case(config, 'stuck', .012, blocked=True)
        run_case(config, 'stuck_at_limit', .055, blocked=True)
        run_case(config, 'excess_lead', .055, blocked=True)


if __name__ == '__main__':
    main()

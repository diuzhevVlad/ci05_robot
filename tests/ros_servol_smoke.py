#!/usr/bin/env python3
"""Exercise the VLA topic, table projection, differential IK and watchdog on a mock arm."""
import json
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path
import xml.etree.ElementTree as ET

os.environ['ROS_DOMAIN_ID'] = '214'
os.environ['ROS_LOCALHOST_ONLY'] = '1'

import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint

from ci05_manipulator.model import installed_model
from ci05_pick_place.planning import JOINTS, Planner
from ci05_pick_place.servol_safety import components
from ci05_pick_place.surface import Surface
from ci05_pick_place.table_camera import table_bounds, edge_clearances


def check_keyboard(node, measured, approved, sets):
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    from python_qt_binding.QtCore import QEvent, Qt
    from python_qt_binding.QtTest import QTest
    from python_qt_binding.QtWidgets import QApplication
    from ci05_pick_place.servol_teleop import Keyboard, RELEASE_HOLD_S, Teleop

    app = QApplication([])
    keyboard_node = Teleop()
    window = Keyboard(keyboard_node)

    def pump(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            app.processEvents()
            rclpy.spin_once(node, timeout_sec=.002)

    try:
        window.show()
        window.activateWindow()
        window.setFocus()
        deadline = time.monotonic() + 8.
        while not window.status.text().startswith('Ready') and time.monotonic() < deadline:
            pump(.1)
        assert window.status.text().startswith('Ready'), window.status.text()
        for key in 'wsadqe':
            before, rot = components(measured[-1].pose)
            count = len(approved)
            qt_key = getattr(Qt.Key, 'Key_' + key.upper())
            QTest.keyPress(window, qt_key)
            pump(.26)
            moving_count = len(approved)
            assert 1 <= moving_count-count <= 3, (key, window.status.text())
            target, target_rotation = components(approved[-1].pose)
            QTest.keyRelease(window, qt_key)
            pump(RELEASE_HOLD_S + .25)
            assert len(approved) > moving_count, 'Key release sent no holds'
            for frame in approved[moving_count:]:
                held, held_rotation = components(frame.pose)
                np.testing.assert_allclose(held, target, atol=1e-8)
                assert (target_rotation.inv()*held_rotation).magnitude() < 1e-8
            after, new_rot = components(measured[-1].pose)
            if key in 'wsad':
                axis = 2 if key in 'ws' else 1
                sign = 1 if key in 'wa' else -1
                local = rot.inv().apply(after-before)
                assert local[axis] * sign > .001, (key, local)
                assert np.linalg.norm(np.delete(local, axis)) < .001, (key, local)
            else:
                moved = (rot.inv()*new_rot).as_rotvec()
                assert moved[2] * (1 if key == 'q' else -1) > .01
                assert np.linalg.norm(after-before) < .001
            stopped = (len(approved), len(sets))
            pump(.12)
            assert stopped == (len(approved), len(sets)), 'Motion continued after key release'
        QTest.keyPress(window, Qt.Key.Key_W)
        pump(.12)
        app.sendEvent(window, QEvent(QEvent.Type.WindowDeactivate))
        pump(.35)
        count = len(approved)
        pump(.15)
        assert not window.keys and len(approved) == count
        print('PASS: all six keyboard directions, release, focus loss and watchdog')
    finally:
        window.close()
        keyboard_node.destroy_node()


def main(with_octo=False):
    seed = [-.3, -1.3, 1.3, -1.2, -1.4, .2]
    model = installed_model(None)[0]
    tcp = Planner(ET.tostring(model)).frames(seed)[0]['gripper_tcp']
    yaw = .6
    outward = np.array([np.cos(yaw), np.sin(yaw)])
    center = tcp[:2, 3] - outward * (.61 + .050 - .012)
    calibration = dict(center=center.tolist(), yaw=yaw,
                       table_plane=dict(origin_xy=tcp[:2, 3].tolist(), z_m=float(tcp[2, 3] - .012),
                                        slope_xy=[.025, -.008]))
    surface = Surface.from_workspace(calibration)
    center, half, _, axes = table_bounds(calibration, tcp_projection=True)

    with tempfile.TemporaryDirectory() as temp, tempfile.TemporaryFile(mode='w+') as log:
        path = Path(temp) / 'ci05_pick_place' / 'workspace.json'
        path.parent.mkdir()
        path.write_text(json.dumps(calibration))
        proc = subprocess.Popen(['ros2', 'launch', 'ci05_moveit_config', 'bringup.launch.py',
                                 'mode:=mock', 'camera:=false', 'planning_preview:=false', 'enable_motion:=true', 'enable_servol:=true'],
                                env=dict(os.environ, XDG_CONFIG_HOME=temp), stdout=log, stderr=log,
                                start_new_session=True)
        rclpy.init()
        node = rclpy.create_node('servol_test')
        sets, measured, approved = [], [], []
        root = '/iimt_ros2_driver/'
        node.create_subscription(JointState, root+'setpoint', sets.append, qos_profile_sensor_data)
        node.create_subscription(PoseStamped, root+'servol_tcp', measured.append, qos_profile_sensor_data)
        node.create_subscription(PoseStamped, root+'servol_target', approved.append, 1)
        pub = node.create_publisher(PoseStamped, '/vla/tcp_delta', 1)
        client = ActionClient(node, FollowJointTrajectory, '/iimt_group_controller/follow_joint_trajectory')

        def spin(duration):
            end = time.monotonic() + duration
            while time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=.01)

        def wait(future, limit):
            rclpy.spin_until_future_complete(node, future, timeout_sec=limit)
            assert future.done(), 'Mock action timed out'
            return future.result()

        def request():
            delta = PoseStamped()
            delta.header.frame_id = 'gripper_tcp'
            delta.header.stamp = node.get_clock().now().to_msg()
            delta.pose.orientation.w = 1.
            local = tcp[:3, :3].T @ np.r_[outward * .04, -.04]
            delta.pose.position.x, delta.pose.position.y, delta.pose.position.z = local.tolist()
            return delta

        try:
            assert client.wait_for_server(timeout_sec=20)
            goal = FollowJointTrajectory.Goal()
            goal.trajectory.joint_names = JOINTS
            for t, q in [(0, [0.]*6), (4, seed)]:
                point = JointTrajectoryPoint(positions=q, velocities=[0.]*6, accelerations=[0.]*6)
                point.time_from_start.sec = t
                goal.trajectory.points.append(point)
            handle = wait(client.send_goal_async(goal), 3)
            assert handle.accepted
            assert wait(handle.get_result_async(), 8).result.error_code == 0
            spin(.3)
            np.testing.assert_allclose(components(measured[-1].pose)[0], tcp[:3, 3], atol=1e-6)
            sets.clear()
            measured.clear()
            stale = request()
            stale.header.stamp.sec -= 1
            pub.publish(stale)
            spin(.2)
            assert not approved and not sets, 'Stale input reached the controller'
            for i in range(6):
                pub.publish(request())
                spin(.07)
                if i == 0:
                    assert approved and sets, 'No filtered target or servo commands'
                    assert not wait(client.send_goal_async(goal), 1).accepted
                spin(.03)
            assert len(sets) > 15
            for frame in approved:
                point, _ = components(frame.pose)
                np.testing.assert_allclose([min(edge_clearances(point[:2], center, half, axes)),
                                            surface.distance(point)], [.005, .005], atol=1e-6)
            spin(.35)
            final_count = len(sets)
            spin(.2)
            assert len(sets) == final_count, 'Setpoints continued after watchdog'
            for frame in measured:
                point, _ = components(frame.pose)
                assert min(edge_clearances(point[:2], center, half, axes)) >= 0.
                assert surface.distance(point) >= 0.
            end, _ = components(measured[-1].pose)
            assert (end[:2]-tcp[:2, 3]) @ outward > .001 and end[2] < tcp[2, 3]-.001
            # Restart after the watchdog, then advance from acknowledged references.
            # The mock moves between decisions, so rebasing every delta on feedback
            # would lose part of each increment.
            step = np.r_[-outward * .002, .002]
            for i in range(4):
                before = len(approved)
                msg = request()
                _, rot = components(measured[-1].pose)
                local = rot.inv().apply(step)
                msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = local.tolist()
                pub.publish(msg)
                spin(.09)
                assert len(approved) == before + 1
                point, _ = components(approved[-1].pose)
                if i > 0:
                    prev, prev_rot = components(approved[-2].pose)
                    np.testing.assert_allclose(point, prev + prev_rot.apply(local), atol=1e-7)
            last_target = approved[-1].pose
            before_holds = len(approved)
            for _ in range(3):
                spin(.02)
                hold = PoseStamped()
                hold.header.frame_id = 'gripper_tcp_hold'
                hold.header.stamp = node.get_clock().now().to_msg()
                hold.pose.orientation.w = 1.
                pub.publish(hold)
                spin(.09)
            assert len(approved) == before_holds + 3, 'Holds were not forwarded through the safety node'
            assert all(frame.pose == last_target for frame in approved[before_holds:]), 'A hold moved the target'
            spin(.3)
            node.destroy_publisher(pub)
            check_keyboard(node, measured, approved, sets)
            if with_octo:
                from provider_replay import check_provider
                check_provider(node, spin, sets, approved)
            print(f'PASS: clamped XY/Z, {final_count} ServoJ setpoints, watchdog, reference continuity')
        except BaseException:
            log.seek(0)
            print(log.read()[-8000:])
            raise
        finally:
            node.destroy_node()
            rclpy.shutdown()
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGINT)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--octo', action='store_true', help='Also replay wrist RGB through the local Octo checkpoint')
    main(parser.parse_args().octo)

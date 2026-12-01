"""One full ServoL expert episode with a mock arm and synthetic object/contact feedback."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
from tempfile import TemporaryDirectory
import time
import xml.etree.ElementTree as ET

os.environ['ROS_DOMAIN_ID'] = '206'
os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'

import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import PointStamped, PoseStamped, TransformStamped
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import UInt16
from sensor_msgs.msg import CameraInfo, Image, JointState
from tf2_ros import StaticTransformBroadcaster
from ci05_pick_place.table_camera import INFO
from ci05_manipulator.model import installed_model
from ci05_pick_place.episode import grasp_orientation
from ci05_pick_place.export import export
from ci05_pick_place.recording import RGB
from ci05_pick_place.node import CUBE_GRASP_TARGET, joint_trajectory
from ci05_pick_place.planning import Planner
from ci05_pick_place.servol_safety import components


def main(no_contact, no_close_view, no_full_target, record=False):
    model = Planner(ET.tostring(installed_model(None)[0]))
    seed = [-.3, -1.3, 1.3, -1.2, -1.4, .2]
    home_pose = model.frames(seed)[0]['gripper_tcp']
    home = home_pose[:3, 3]
    floor = home[2] - .12
    cube = np.r_[home[:2] + [.02, .01], floor + .020]
    camera_down = grasp_orientation(home_pose, 0.)[:2, 0]
    target = np.r_[home[:2] + .14 * camera_down, floor]
    with TemporaryDirectory() as temp:
        config = Path(temp) / 'ci05_pick_place/workspace.json'
        config.parent.mkdir()
        config.write_text(json.dumps(dict(center=home[:2].tolist(), table_plane=dict(origin_xy=[0., 0.], z_m=floor, slope_xy=[0., 0.]), yaw=0.)))
        env = dict(os.environ, XDG_CONFIG_HOME=temp)
        processes = []

        def start(*cmd):
            proc = subprocess.Popen(cmd, env=env, start_new_session=True)
            processes.append(proc)
            return proc

        rclpy.init()
        node = rclpy.create_node('expert_test_scene')
        cube_pub = node.create_publisher(PoseStamped, '/ci05_vision/cube', 1)
        hint_pub = node.create_publisher(PointStamped, '/ci05_vision/approach_center', 1)
        target_pub = node.create_publisher(PoseStamped, '/ci05_vision/target', 1)
        center_pub = node.create_publisher(PointStamped, '/ci05_vision/target_center', 1)
        info_pub = node.create_publisher(CameraInfo, INFO, qos_profile_sensor_data)
        info = CameraInfo(width=640, height=480, k=[392., 0., 315., 0., 392., 237., 0., 0., 1.])
        info.header.frame_id = 'mock_wrist_optical'
        broadcaster = StaticTransformBroadcaster(node)
        tf = TransformStamped(child_frame_id=info.header.frame_id)
        tf.header.frame_id = 'gripper_tcp'
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = -.075, .01, -.216
        tf.transform.rotation.z, tf.transform.rotation.w = -2**-.5, 2**-.5
        broadcaster.sendTransform(tf)
        bag = Path(temp) / 'episode_001'
        if record:
            rgb_pub = node.create_publisher(Image, RGB, qos_profile_sensor_data)
            jaw_pub = node.create_publisher(JointState, '/test/grip_joints', qos_profile_sensor_data)
            image = Image(width=2, height=2, step=6, encoding='rgb8', data=[255, 0, 0]*4)
        camera_centered = False
        glimpsed = False
        overhead_stamp = None
        waiting_at_view = None
        diag = node.create_publisher(DiagnosticArray, '/test/grip_status', 1)
        feedback, commands, accepted_targets = [], [], []
        feedback_times = []
        node.create_subscription(PoseStamped, '/iimt_ros2_driver/servol_accepted',
                                 lambda m: accepted_targets.append((time.monotonic(), components(m.pose))), 10)
        measured_axes = None
        def measured(m):
            nonlocal measured_axes
            point, measured_axes = components(m.pose)
            feedback.append(point)
            feedback_times.append(time.monotonic())
        node.create_subscription(PoseStamped, '/iimt_ros2_driver/servol_tcp', measured, qos_profile_sensor_data)

        def command(m):
            commands.append((time.monotonic(), m.data, feedback[-1].copy()))
        node.create_subscription(UInt16, '/test/grip_command', command, 1)

        def sensors():
            nonlocal glimpsed, camera_centered, overhead_stamp, waiting_at_view
            stamp = node.get_clock().now().to_msg()
            info.header.stamp = stamp
            info_pub.publish(info)
            closing = commands and commands[-1][1] > 0
            moving = commands and time.monotonic()-commands[-1][0] < 1.2
            position = (CUBE_GRASP_TARGET if no_contact else 4800) if closing else 0
            if record:
                image.header.stamp = stamp
                rgb_pub.publish(image)
                jaw = JointState(name=['gripper_joint'], position=[1.-position/9000])
                jaw.header.stamp = stamp
                jaw_pub.publish(jaw)
            status = DiagnosticStatus(level=DiagnosticStatus.OK, name='synthetic_contact',
                                      message='moving' if moving else 'idle')
            values = dict(enabled='1', enable_motion='True', position=str(position),
                          torque_reached='1' if closing and not moving and not no_contact else '0', position_reached='1')
            status.values = [KeyValue(key=k, value=v) for k,v in values.items()]
            m = DiagnosticArray(status=[status])
            m.header.stamp = stamp
            diag.publish(m)
            if not commands and (not feedback or feedback[-1][2] >= floor+.08):
                pose = PoseStamped()
                pose.header.stamp, pose.header.frame_id = stamp, 'base_link'
                pose.pose.orientation.w = 1.
                # A distant view is biased in XY and Z. Supply the close estimate
                # only when the measured optical axis actually points at the cube.
                looking = False
                if measured_axes is not None:
                    tcp, axes = feedback[-1], measured_axes
                    origin = tcp + axes.apply([-.075, .01, -.216])
                    ray = cube + [0., 0., .020] - origin
                    looking = (.29 < np.linalg.norm(ray) < .35 and
                               axes.apply([0, 0, 1]) @ ray / np.linalg.norm(ray) > .998)
                    camera_centered |= looking
                xyz = cube if camera_centered else cube + [.007, -.006, .008]
                pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = xyz.tolist()
                if record and not camera_centered:
                    hint = PointStamped(header=pose.header)
                    hint.point.x, hint.point.y, hint.point.z = xyz.tolist()
                    hint_pub.publish(hint)
                if (not record and not camera_centered) or (looking and not no_close_view):
                    cube_pub.publish(pose)
            if record and len(commands) == 2 and not moving:
                for pub, xyz in ((target_pub, target), (cube_pub, target + [0., 0., .020])):
                    placed = PoseStamped()
                    placed.header.stamp, placed.header.frame_id = stamp, 'base_link'
                    placed.pose.orientation.w = 1.
                    placed.pose.position.x, placed.pose.position.y, placed.pose.position.z = xyz.tolist()
                    pub.publish(placed)
            if closing and feedback:
                origin = feedback[-1] + measured_axes.apply([-.075, .01, -.216])
                if feedback[-1][2] > floor+.045:
                    msg = PointStamped()
                    msg.header.stamp, msg.header.frame_id = stamp, 'base_link'
                    msg.point.x, msg.point.y, msg.point.z = (target + [.018, .016, 0.]).tolist()
                    center_pub.publish(msg)
                    glimpsed = True
                # In this workspace +X points toward the base-side table edge.
                if (origin[0] > home[0]+.125 and abs(origin[1]-home[1]) < .025 and origin[2] > floor+.46
                        and measured_axes.apply([0, 0, 1])[2] < -.996):
                    if overhead_stamp is None:
                        overhead_stamp = time.monotonic()
                    if record:
                        # Deliver the full detection after the arm has reached
                        # the search endpoint, so a recorded perception wait occurs.
                        if origin[2] < floor+.5375:
                            return
                        if waiting_at_view is None:
                            waiting_at_view = time.monotonic()
                        if time.monotonic()-waiting_at_view < 1.:
                            return
                    if no_full_target:
                        # The paper center can be estimated while its outer rim is
                        # behind the held cube. This must not trigger a release.
                        ray = feedback[-1] - origin
                        candidate = origin + ray * ((floor-origin[2]) / ray[2])
                    else:
                        candidate = target
                    pose = PoseStamped()
                    pose.header.stamp, pose.header.frame_id = stamp, 'base_link'
                    pose.pose.orientation.w = 1.
                    pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = candidate.tolist()
                    target_pub.publish(pose)

        node.create_timer(.04, sensors)
        try:
            start('ros2','launch','ci05_moveit_config','bringup.launch.py','mode:=mock','camera:=false',
                  'planning_preview:=false','enable_servol:=true','enable_motion:=true')
            deadline = time.monotonic() + 15
            while not feedback and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.05)
            assert feedback, 'Mock arm unavailable'
            client = ActionClient(node, FollowJointTrajectory, '/iimt_group_controller/follow_joint_trajectory')
            assert client.wait_for_server(timeout_sec=10)
            goal = FollowJointTrajectory.Goal()
            points = np.array([[0.] * 6, seed])
            goal.trajectory = joint_trajectory(points, [0., 4.], np.zeros_like(points), np.zeros_like(points))
            accepted = client.send_goal_async(goal)
            rclpy.spin_until_future_complete(node, accepted, timeout_sec=3.)
            assert accepted.result().accepted
            done = accepted.result().get_result_async()
            rclpy.spin_until_future_complete(node, done, timeout_sec=8.)
            assert done.result().result.error_code == 0
            expert = start('ros2','run','ci05_pick_place','servol_expert','-y', *(['--record', str(bag)] if record else []), '--ros-args',
                           '-r','/gripper/joint_states:=/test/grip_joints',
                           '-r','/ctag2f90_driver/diagnostics:=/test/grip_status',
                           '-r','/ctag2f90_driver/command:=/test/grip_command')
            deadline = time.monotonic() + 100
            while expert.poll() is None and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.05)
            if no_close_view:
                assert expert.poll() == 1 and camera_centered and not commands
                assert feedback[-1][2] > floor+.08
                print('PASS: missing close cube pose stops above the table before grasp', flush=True)
                return
            assert commands, 'No grasp command'
            assert camera_centered, 'Wrist camera missed the cube'
            np.testing.assert_allclose(commands[0][2][:2], cube[:2], atol=.001)
            assert floor+.022 <= commands[0][2][2] <= floor+.025, commands[0][2]
            approach = [pose[0] for t, pose in accepted_targets if t < commands[0][0]]
            assert any(np.linalg.norm(p1[:2]-p0[:2]) > .0005 and p1[2] < p0[2]-.0005
                       and np.linalg.norm(p1[:2]-cube[:2]) < .04
                       for p0, p1 in zip(approach, approach[1:])), 'Expected descent while aligning XY'
            for issued, _, _ in commands:
                holds = [(t, pose) for t, pose in accepted_targets if issued + .05 < t < issued + 1.15]
                assert len(holds) >= 8, 'Missing hold commands during jaw motion'
                assert max(np.diff([issued, *(t for t, _ in holds), issued + 1.2])) <= .2
                point, axes = holds[0][1]
                for _, (xyz, rot) in holds:
                    np.testing.assert_allclose(xyz, point, atol=1e-8)
                    assert (axes.inv() * rot).magnitude() < 1e-8
            if no_contact:
                assert expert.poll() == 1
                if record:
                    assert not bag.exists() and bag.with_suffix('.partial').is_dir()
                assert [c[1] for c in commands] == [CUBE_GRASP_TARGET]
                np.testing.assert_allclose(feedback[-1], commands[0][2], atol=.003)
                print('PASS: empty grasp aborts at the cube without lifting or opening', flush=True)
                return
            assert glimpsed and overhead_stamp is not None, 'Camera did not reach the base-side overhead view'
            search_z = [pose[0][2] for t, pose in accepted_targets if commands[0][0] < t < overhead_stamp]
            assert len(search_z) > 1 and np.max(np.diff(search_z)) <= .00801, 'Search exceeded 8 mm rise per step'
            retreat = [point for t, point in zip(feedback_times, feedback)
                       if commands[0][0] < t < overhead_stamp and point[2] < floor+.070]
            assert any(np.linalg.norm(point[:2]-commands[0][2][:2]) > .003 for point in retreat), (
                'Expected lateral retreat during the initial lift')
            if no_full_target:
                assert expert.poll() == 1 and [c[1] for c in commands] == [CUBE_GRASP_TARGET]
                print('PASS: partial and occluded targets cannot trigger placement', flush=True)
                return
            assert expert.poll() == 0, expert.poll()
            assert commands[1][0] > overhead_stamp
            assert [c[1] for c in commands] == [CUBE_GRASP_TARGET, 0], commands
            np.testing.assert_allclose(commands[1][2], target + [0, 0, .038], atol=.005)
            drop = commands[1][2]
            descent = [point for t, point in zip(feedback_times, feedback)
                       if overhead_stamp < t < commands[1][0] and .015 < point[2]-drop[2] < .045]
            assert any(np.linalg.norm(point[:2]-drop[:2]) > .003 for point in descent), (
                'Expected lateral approach during the final descent')
            assert glimpsed
            carry = [pose for t, pose in accepted_targets if commands[0][0]+1.2 < t < commands[1][0]]
            assert any(np.linalg.norm(p1[:2]-p0[:2]) > .0001 and (r0.inv()*r1).magnitude() > .001
                       for (p0, r0), (p1, r1) in zip(carry, carry[1:])), 'Expected rotation while translating'
            if record:
                dest = Path(temp) / 'exported'
                meta = export(bag, dest)
                assert meta['expert'] == 'servol' and meta['result'] == 'success'
                with np.load(dest/'steps.npz') as rows:
                    assert np.all(np.diff(rows['time_ns']) == 100_000_000)
                    assert np.all(rows['receipt_ns'] <= rows['time_ns'])
                    assert rows['joint_position'].shape == (meta['rows'], 6)
                    assert np.array_equal(np.diff(rows['action'][:, 6])[np.diff(rows['action'][:, 6]) != 0], [1, -1])
                    assert np.linalg.norm(rows['action'][rows['action_valid'], :3], axis=1).max() > .001
                    assert rows['time_ns'][-1] < meta['events_ns']['task_end'] < meta['events_ns']['inspection']
                    events = meta['events_ns']
                    paused = ((rows['time_ns'] < events['target_wait_end']) &
                              (rows['time_ns']+100_000_000 > events['target_wait_start']))
                    assert paused.any() and not rows['action_valid'][paused].any()
                print('PASS: recorded ServoL MCAP, inspected placement and synchronized training export', flush=True)
            print('PASS: continuous grasp over the calibrated surface, partial target ignored, overhead view and release', flush=True)
        finally:
            for proc in reversed(processes):
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
                    try:
                        proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--no-contact', action='store_true')
    group.add_argument('--no-close-view', action='store_true')
    group.add_argument('--no-full-target', action='store_true')
    parser.add_argument('--record', action='store_true')
    args = parser.parse_args()
    main(args.no_contact, args.no_close_view, args.no_full_target, args.record)

"""Observe ServoL or send one 2 mm base-up step and measure the response."""
import argparse
import json
import time

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import PoseStamped
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import JointState

from ci05_pick_place.surface import Surface
from ci05_pick_place.servol_safety import components
from ci05_pick_place.table_camera import edge_clearances, table_bounds, workspace_file


def probe(node, move):
    tcp, accepted, setpoints, statuses = [], [], [], []
    driver = '/iimt_ros2_driver/'
    node.create_subscription(PoseStamped, driver+'servol_tcp', tcp.append, qos_profile_sensor_data)
    node.create_subscription(PoseStamped, driver+'servol_accepted', accepted.append, 1)
    node.create_subscription(JointState, driver+'setpoint', setpoints.append, qos_profile_sensor_data)
    node.create_subscription(DiagnosticArray, driver+'diagnostics', statuses.append, 1)
    raw = '/vla/tcp_delta'
    publisher = node.create_publisher(PoseStamped, raw, 1) if move else None

    def spin(seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.01)

    def status():
        message = statuses[-1]
        age = (node.get_clock().now() - Time.from_msg(message.header.stamp)).nanoseconds * 1e-9
        if not 0 <= age < 1.5:
            raise ValueError('Stale driver diagnostics')
        entry, = message.status
        if ord(entry.level) >= 2:
            raise ValueError(entry.message)
        return {v.key: v.value for v in entry.values}

    deadline = time.monotonic() + 7.
    while time.monotonic() < deadline:
        spin(.1)
        if statuses and tcp and node.count_subscribers(raw) == 1:
            break
    else:
        raise ValueError(f'ServoL unavailable (diagnostics={bool(statuses)}, TCP={bool(tcp)}, '
                         f'delta subscribers={node.count_subscribers(raw)}). Check enable_servol and ROS domain.')
    diag = status()
    stamp = node.get_clock().now()
    pose_age = (stamp - Time.from_msg(tcp[-1].header.stamp)).nanoseconds * 1e-9
    if not 0 <= pose_age < .15 or diag['have_state'] != 'true':
        raise ValueError('Stale TCP feedback')
    if any(diag[k] != 'false' for k in ('active_goal', 'servol_active', 'stop_pending')):
        raise ValueError('Arm controller is busy')
    workspace = json.loads(workspace_file().read_text())
    center, half, _, axes = table_bounds(workspace, tcp_projection=True)
    point, rotation = components(tcp[-1].pose)
    clearance = min(edge_clearances(point[:2], center, half, axes))
    height = point[2] - Surface.from_workspace(workspace).height(point[:2])
    print(f'TCP base XYZ (m) {point.round(4)}, TCP workspace edge {1000*clearance:.1f} mm, '
          f'above table {1000*height:.1f} mm, mock={diag["use_mock_hardware"]}, '
          f'enable_motion={diag["enable_motion"]}', flush=True)
    if not move:
        return
    if diag['enable_motion'] != 'true' or min(clearance, height) <= .005:
        raise ValueError('Probe requires enabled motion and a TCP inside the 5 mm guard')
    if node.count_publishers(raw) != 1 or node.count_publishers(driver+'servol_target') != 1:
        raise ValueError('Expected only this probe and the safety layer to publish motion')
    msg = PoseStamped()
    msg.header.frame_id = 'gripper_tcp'
    msg.header.stamp = stamp.to_msg()
    pos = msg.pose.position
    pos.x, pos.y, pos.z = rotation.inv().apply([0., 0., .002]).tolist()
    msg.pose.orientation.w = 1.
    tcp.clear()
    setpoints.clear()
    publisher.publish(msg)
    spin(2.2)  # Include the watchdog, tracking lag and a subsequent diagnostic.
    diag = status()
    if not any(m.header.stamp == msg.header.stamp for m in accepted):
        raise ValueError('No controller acknowledgment for this step')
    if not tcp or not setpoints or diag['servol_active'] != 'false' or diag['stop_pending'] != 'false':
        raise ValueError('Missing feedback, setpoints or idle acknowledgment')
    offsets = np.array([components(m.pose)[0] - point for m in tcp]) * 1000
    print(f'Accepted one +2 mm base-Z target, {len(setpoints)} ServoJ setpoints. '
          f'Measured final delta XYZ (mm) {offsets[-1].round(2)}, '
          f'peak upward travel {offsets[:, 2].max():.2f} mm. Controller idle.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--move', action='store_true', help='Send exactly one upward step')
    args = parser.parse_args()
    with rclpy.init():
        node = rclpy.create_node('servol_probe')
        try:
            probe(node, args.move)
        except ValueError as e:
            parser.exit(1, f'{e}\n')
        finally:
            node.destroy_node()

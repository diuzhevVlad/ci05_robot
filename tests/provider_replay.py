"""Optional GPU regression called by the isolated ServoL mock smoke test."""
import os
from pathlib import Path
import signal
import subprocess
import time

from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import UInt16

from ci05_pick_place.vla_provider import JAWS, RGB, stamp_ns


def check_provider(node, spin, sets, approved):
    with np.load(Path('../octo_replay/rgb_windows.npz')) as data:
        close, opened = [data[key][-1] for key in ('011_lift', '010_near_grasp')]
    bridge = CvBridge()
    pub = node.create_publisher(Image, RGB, qos_profile_sensor_data)
    ages, grip = [], []
    node.create_subscription(PoseStamped, '/vla_provider/tcp_delta',
                             lambda msg: ages.append((node.get_clock().now().nanoseconds-stamp_ns(msg))/1e6), 1)
    node.create_subscription(UInt16, JAWS, lambda msg: grip.append(msg.data), 1)

    def feed(image, seconds, stale=False):
        deadline = time.monotonic() + seconds
        msg = bridge.cv2_to_imgmsg(image, encoding='rgb8')
        while time.monotonic() < deadline:
            msg.header.stamp = node.get_clock().now().to_msg()
            if stale:
                msg.header.stamp.sec -= 1
            pub.publish(msg)
            spin(1/30)

    for live in (False, True):
        before = len(sets), len(approved)
        proc = subprocess.Popen(['ros2', 'run', 'ci05_pick_place', 'vla_provider', '--ros-args',
                                 '-p', 'execute:=' + str(live).lower()], start_new_session=True)
        try:
            ages.clear()
            deadline = time.monotonic() + 60
            while not ages and time.monotonic() < deadline:
                assert proc.poll() is None, 'Provider exited'
                feed(close, .15)
            assert ages, 'No fresh GPU predictions'
            feed(close, 1.8)
            feed(opened, 1.8)
            if live:
                assert len(sets) > before[0] and len(approved) > before[1]
                assert grip == [5900, 0], grip
            else:
                assert before == (len(sets), len(approved)) and not grip
            spin(.4)
            counts = len(ages), len(sets), len(approved), len(grip)
            feed(opened, .5, stale=True)
            assert counts == (len(ages), len(sets), len(approved), len(grip))
            print(f'PASS: Octo {"execute" if live else "preview"}, {len(ages)} predictions, '
                  f'decision to ROS p50/p95 {np.percentile(ages, [50, 95]).round(1)} ms', flush=True)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGINT)
                try:
                    proc.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()

"""SmolVLA rollout checks for the isolated ServoL smoke test with a mock driver."""
import os
from pathlib import Path
import tempfile
import threading
from unittest.mock import patch

from cv_bridge import CvBridge
import numpy as np
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image

from ci05_pick_place.eval_smolvla import RGB, check_workspace, rgb_only, rollout, video, settled
from ci05_pick_place.node import PickPlace
from ci05_pick_place.servo_motion import ServoMotion


def check_eval(temp):
    assert os.environ['ROS_DOMAIN_ID'] == '214'
    n = PickPlace(True, 'eval_mock')
    camera = CvBridge().cv2_to_imgmsg(np.zeros((360, 640, 3), np.uint8), encoding='bgr8')
    zed = Node('zed_stereo_depth')
    zed.declare_parameter('depth_active', True)
    frames = zed.create_publisher(Image, RGB, 1)
    n.subscribe(Image, RGB, 1)

    def publish():
        camera.header.stamp = n.get_clock().now().to_msg()
        frames.publish(camera)

    class Zero:
        def predict(self, rgb, state):
            assert state.shape == (8,) and rgb.shape == (360, 640, 3)
            return [0.] * 7

    zed.create_timer(.033, publish)
    executor = SingleThreadedExecutor()
    executor.add_node(n)
    executor.add_node(zed)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
        with patch.dict(os.environ, XDG_CONFIG_HOME=temp):
            motion = ServoMotion(n, ((2.5, 0., .05),)*2)
            motion.start()
            check_workspace(motion)
            motion.wait_idle(n.get_clock().now().nanoseconds)
        with rgb_only(n):
            assert not zed.get_parameter('depth_active').value
        assert zed.get_parameter('depth_active').value
        center = motion.feedback()[0].tolist()
        for local in (False, False, True):
            report = dict(local_only=local, start_cube=center, target=center)
            with tempfile.TemporaryDirectory() as output:
                with video(n, Path(output), report, True):
                    jaws = rollout(motion, Zero(), 2., report)
                assert jaws == 'open' and report['reason'] == 'timeout', report
                assert report['acks'] > 3 and not report['jaw_commands'], report
                assert any(p.get('accepted') and p.get('table_raise_mm') == 0.
                           for p in report['predictions']), report
                assert not report.get('video_error') and (Path(output)/'policy.mp4').stat().st_size, report
            print(f"PASS: shared publishers, timeout, idle and video, {report['acks']} acks", flush=True)
        class Close:
            def predict(self, rgb, state):
                return [0.] * 6 + [1.]

        for local in (False, True):
            report = dict(local_only=local, start_cube=center, target=center)
            assert rollout(motion, Close(), 8., report) == 'empty', report
            assert report['reason'] == 'missed_grasp', report
            n.grip('Reopen mock', 0, require_empty=True)
            assert settled(n) == 'open'
        print('PASS: depth switch, empty grasp, reopen', flush=True)
        class Retry:
            def __init__(self):
                self.close = True

            def predict(self, rgb, state):
                self.close = not self.close
                return [0.] * 6 + [float(self.close)]

        # The low TCP is midway between detections 400 mm apart.
        report = dict(local_only=True, full_duration=True,
                      start_cube=(np.array(center)-[.2, 0., 0.]).tolist(),
                      target=(np.array(center)+[.2, 0., 0.]).tolist())
        assert motion.table.distance(center) < .20
        jaws = rollout(motion, Retry(), 9., report)
        assert report['reason'] == 'timeout' and report['duration_s'] >= 8.95, report['reason']
        commands = report['jaw_commands']
        assert [c.get('settled') for c in commands[:2]] == ['empty', 'open'], commands
        assert len(commands) >= 3, commands
        if jaws == 'empty':
            n.grip('Reopen mock', 0, require_empty=True)
        assert settled(n) == 'open'
        print('PASS: full duration, miss, reopen and retry', flush=True)
    finally:
        executor.shutdown()
        thread.join()
        n.destroy_node()
        zed.destroy_node()

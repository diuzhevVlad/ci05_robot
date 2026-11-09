import time
import unittest
from unittest.mock import patch

import rclpy
from diagnostic_msgs.msg import DiagnosticStatus
from std_msgs.msg import UInt16
from ctag2f90_driver.node import GripperNode


class FeedbackTest(unittest.TestCase):
    def test_stream_replaces_inflight_target_with_latest_value(self):
        rclpy.init(domain_id=214, args=['--ros-args', '-p', 'use_mock_hardware:=true',
                                      '-p', 'enable_motion:=true', '-p', 'allow_retarget:=true',
                                      '-p', 'speed_percent:=1'])
        with patch('ctag2f90_driver.node.serial.Serial', side_effect=AssertionError('Hardware access in mock')):
            node = GripperNode()
            try:
                def wait(condition, timeout=4):
                    deadline = time.monotonic() + timeout
                    while time.monotonic() < deadline:
                        if condition():
                            return
                        time.sleep(.01)
                    self.fail(f'Condition timeout: {node.phase}, {node.fault}')
                wait(lambda: node.snapshot is not None)
                node.command(UInt16(data=9000))
                wait(lambda: node.phase == 'moving')
                node.command(UInt16(data=1000))
                node.command(UInt16(data=200))
                wait(lambda: node.snapshot[0]['position'] == 200 and not node.busy)
                self.assertFalse(node.fault)
                self.assertTrue(node.commands.empty())
            finally:
                node.destroy_node()
                rclpy.shutdown()

    def test_stale_sample_is_not_republished_as_current(self):
        rclpy.init(domain_id=214, args=['--ros-args', '-p', 'use_mock_hardware:=true'])
        with patch('ctag2f90_driver.node.serial.Serial', side_effect=AssertionError('Hardware access in mock')):
            node = GripperNode()
            try:
                deadline = time.monotonic() + 2
                while node.snapshot is None and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertIsNotNone(node.snapshot)
                self.assertFalse(node.fault)
                node.stop_event.set()
                node.worker.join(timeout=2)

                class Sink:
                    def __init__(self):
                        self.messages = []

                    def publish(self, message):
                        self.messages.append(message)

                node.state_pub, node.joints_pub, node.diagnostics_pub = Sink(), Sink(), Sink()
                state, _, stamp = node.snapshot
                node.snapshot = (state, time.monotonic() - 2, stamp)
                node.publish()
                self.assertFalse(node.state_pub.messages)
                self.assertFalse(node.joints_pub.messages)
                diagnostic = node.diagnostics_pub.messages[-1].status[0]
                self.assertEqual(diagnostic.level, DiagnosticStatus.ERROR)
                self.assertEqual(diagnostic.message, 'Stale feedback')
            finally:
                node.destroy_node()
                rclpy.shutdown()


if __name__ == '__main__':
    unittest.main()

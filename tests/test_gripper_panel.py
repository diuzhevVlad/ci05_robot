import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import unittest
import inspect
from unittest.mock import patch
from python_qt_binding.QtWidgets import QApplication
from std_msgs.msg import UInt16
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from ctag2f90_rqt.plugin import GripperPanel


class Publisher:
    def __init__(self):
        self.commands = []

    def publish(self, message):
        self.commands.append(message.data)

    def get_subscription_count(self):
        return 1


class Node:
    def create_publisher(self, *args):
        self.publisher = Publisher()
        return self.publisher

    def create_subscription(self, *args):
        inspect.signature(args[2]).bind(object())  # rclpy requires an inspectable callback.
        return object()

    def destroy_subscription(self, subscription):
        pass

    def destroy_publisher(self, publisher):
        pass


class PanelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_slider_stream_is_coalesced_and_never_replayed_after_stale_feedback(self):
        node = Node()
        panel = GripperPanel(node)
        try:
            panel.on_state(UInt16(data=966))
            diagnostic = DiagnosticStatus()
            diagnostic.level = DiagnosticStatus.OK
            diagnostic.message = 'idle'
            diagnostic.hardware_id = 'mock'
            diagnostic.values = [KeyValue(key=k, value=v) for k, v in {
                'enable_motion': 'False', 'enabled': '1', 'alarm': '0', 'allow_retarget': 'True'}.items()]
            panel.on_diagnostic(DiagnosticArray(status=[diagnostic]))
            panel.slider.setValue(1200)
            self.assertEqual(node.publisher.commands, [])
            diagnostic.values[0].value = 'True'
            panel.on_diagnostic(DiagnosticArray(status=[diagnostic]))
            self.assertTrue(panel.slider.isEnabled())
            self.assertEqual(node.publisher.commands, [])
            panel.slider.setValue(1000)
            self.assertEqual(node.publisher.commands, [1000])
            panel.slider.setValue(1500)
            panel.slider.setValue(2000)
            self.assertEqual(node.publisher.commands, [1000])
            diagnostic.message = 'moving'
            panel.on_diagnostic(DiagnosticArray(status=[diagnostic]))
            self.assertTrue(panel.slider.isEnabled())
            with patch('ctag2f90_rqt.plugin.time.monotonic', return_value=panel.last_sent + .21):
                panel.refresh()
            self.assertEqual(node.publisher.commands, [1000, 2000])
            panel.slider.setValue(2500)
            panel.last_state = 0.
            panel.refresh()
            panel.on_state(UInt16(data=2000))
            panel.on_diagnostic(DiagnosticArray(status=[diagnostic]))
            panel.refresh()
            self.assertEqual(node.publisher.commands, [1000, 2000])
        finally:
            panel.shutdown()
            panel.close()


if __name__ == '__main__':
    unittest.main()

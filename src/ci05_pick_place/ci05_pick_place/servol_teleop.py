"""Hold-to-move keyboard control through the VLA Cartesian safety input."""
import time

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import PoseStamped
from python_qt_binding.QtCore import QEvent, Qt, QTimer
from python_qt_binding.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation

# Qt key codes are independent of Shift/Ctrl at release.
KEYS = {ord(key.upper()): action for layout in ('wsadqe', 'цыфвйу')
        for key, action in zip(layout, 'wsadqe')}
RELEASE_HOLD_S = 1.5  # Allow the physical controller's queued motion to settle.


def key_delta(keys):
    lateral = int('a' in keys) - int('d' in keys)
    forward = int('w' in keys) - int('s' in keys)
    direction = np.array([0., lateral, forward])
    roll = int('q' in keys) - int('e' in keys)
    if not np.any(direction) and not roll:
        return None
    delta = PoseStamped()
    delta.header.frame_id = 'gripper_tcp'
    translation = direction * (.002 / max(1., np.linalg.norm(direction)))
    p = delta.pose.position
    p.x, p.y, p.z = translation.tolist()
    q = delta.pose.orientation
    q.x, q.y, q.z, q.w = Rotation.from_euler('z', roll, degrees=True).as_quat().tolist()
    return delta


class Teleop(Node):
    def __init__(self):
        super().__init__('servol_teleop')
        self.tcp = self.diagnostic = None
        self.raw = '/vla/tcp_delta'
        self.pub = self.create_publisher(PoseStamped, self.raw, 1)
        driver = '/iimt_ros2_driver/'
        self.create_subscription(PoseStamped, driver+'servol_tcp', self.feedback, qos_profile_sensor_data)
        self.create_subscription(DiagnosticArray, driver+'diagnostics', self.status, 1)

    def feedback(self, msg):
        self.tcp = msg

    def status(self, msg):
        self.diagnostic = msg

    def unavailable(self, now):
        if not self.pub.get_subscription_count() or self.tcp is None:
            return 'Waiting for ServoL and the safety layer'
        if self.count_publishers(self.raw) != 1:
            return 'Another publisher is using the VLA input'
        def age(msg):
            return (now - Time.from_msg(msg.header.stamp)).nanoseconds
        if self.tcp.header.frame_id != 'base_link' or not 0 <= age(self.tcp) <= 150_000_000:
            return 'Waiting for fresh TCP feedback'
        if self.diagnostic is None or not self.diagnostic.status or not 0 <= age(self.diagnostic) <= 2_000_000_000:
            return 'Waiting for driver status'
        entry = self.diagnostic.status[0]
        state = {v.key: v.value for v in entry.values}
        if ord(entry.level) >= 2:
            return entry.message
        if state.get('enable_motion') != 'true':
            return 'Arm motion disabled'
        if state.get('active_goal') != 'false':
            return 'Arm trajectory active'
        return ''

    def send(self, keys, now, *, hold=False):
        delta = key_delta(keys)
        if delta is None:
            if not hold:
                return False
            delta = PoseStamped()
            delta.header.frame_id = 'gripper_tcp'
            delta.pose.orientation.w = 1.
        delta.header.stamp = now.to_msg()
        self.pub.publish(delta)
        return True


class Keyboard(QWidget):
    def __init__(self, node):
        super().__init__()
        self.node = node
        self.executor = SingleThreadedExecutor(context=node.context)
        self.executor.add_node(node)
        self.keys = set()
        self.last_send = -1.
        self.next_step = 0.
        self.hold_until = 0.
        self.setWindowTitle('CI-05 ServoL teleop')
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('Hold W / S   Advance / retract along fingers (+Z / −Z in TCP)'))
        layout.addWidget(QLabel('Hold A / D   Left / right (+Y / −Y in TCP)'))
        layout.addWidget(QLabel('Hold Q / E   Flange roll (+Z / −Z about tool axis)'))
        self.status = QLabel('Waiting for ServoL')
        layout.addWidget(self.status)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_control)
        self.timer.start(8)

    def keyPressEvent(self, event):
        if event.isAutoRepeat():
            return
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            return
        key = KEYS.get(event.key())
        if key and self.isActiveWindow() and event.modifiers() == Qt.KeyboardModifier.NoModifier:
            self.keys.add(key)
            self.hold_until = 0.
            self.next_step = 0.
            self.update_control()

    def keyReleaseEvent(self, event):
        key = KEYS.get(event.key())
        if not event.isAutoRepeat() and key in self.keys:
            self.keys.remove(key)
            tick = time.monotonic()
            if not self.keys and tick - self.last_send <= .15:
                self.hold_until = tick + RELEASE_HOLD_S

    def closeEvent(self, event):
        self.timer.stop()
        self.keys.clear()
        self.executor.shutdown()
        super().closeEvent(event)

    def event(self, event):
        if event.type() in (QEvent.Type.WindowDeactivate, QEvent.Type.FocusOut, QEvent.Type.Hide):
            self.keys.clear()
            self.hold_until = 0.
        return super().event(event)

    def update_control(self):
        if not rclpy.ok():
            self.close()
            return
        for _ in range(4):  # Service 125 Hz feedback alongside diagnostics.
            self.executor.spin_once(timeout_sec=0.)
        tick = time.monotonic()
        if tick < self.next_step:
            return
        self.next_step = tick + .1
        now = self.node.get_clock().now()
        reason = self.node.unavailable(now)
        if reason or not self.isActiveWindow():
            self.keys.clear()
            self.hold_until = 0.
        holding = tick < self.hold_until
        moving = bool(self.keys)
        if (moving or holding) and tick >= self.last_send + .1:
            if self.node.send(self.keys, now, hold=holding):
                self.last_send = tick
        self.status.setText(reason or ('Moving · ' + ' '.join(sorted(self.keys)).upper()
                                      if moving else 'Settling at the last target' if holding
                                      else 'Ready · release keys to stop · Esc to exit'))


def main():
    with rclpy.init():
        node = Teleop()
        app = QApplication([])
        try:
            window = Keyboard(node)
            window.show()
            app.exec()
        finally:
            node.destroy_node()

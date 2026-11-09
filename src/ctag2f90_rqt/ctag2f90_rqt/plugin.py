"""rqt slider which commands the driver, never publishes synthetic joint states."""
import time

from python_qt_binding.QtCore import Qt, QTimer, Signal, Slot
from python_qt_binding.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSlider, QSpinBox
from rqt_gui_py.plugin import Plugin
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import UInt16
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus


class GripperPanel(QWidget):
    state_received = Signal(object)
    diagnostic_received = Signal(object)

    def __init__(self, node):
        super().__init__()
        self.node = node
        self.setWindowTitle('CTAG2F90-C')
        self.setMinimumWidth(440)
        self.last_state = self.last_diag = 0.
        self.pending_target = None
        self.last_sent = 0.
        self.initialized = False
        self.diagnostic = None
        self.publisher = node.create_publisher(UInt16, '/ctag2f90_driver/command', 1)
        self.subscriptions = [
            node.create_subscription(UInt16, '/ctag2f90_driver/state', lambda msg: self.state_received.emit(msg), qos_profile_sensor_data),
            node.create_subscription(DiagnosticArray, '/ctag2f90_driver/diagnostics', lambda msg: self.diagnostic_received.emit(msg), 10),
        ]
        layout = QVBoxLayout(self)
        self.status = QLabel('Waiting for driver feedback')
        self.actual = QLabel('Actual position: —')
        layout.addWidget(self.status)
        layout.addWidget(self.actual)
        layout.addWidget(QLabel('Target: 0 = open, 9000 = closed'))
        row = QHBoxLayout()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 9000)
        self.slider.setSingleStep(100)
        self.value = QSpinBox()
        self.value.setRange(0, 9000)
        row.addWidget(self.slider)
        row.addWidget(self.value)
        layout.addLayout(row)
        layout.addWidget(QLabel('Follows the slider, up to 5 commands/s. Opening the panel sends nothing.'))
        self.slider.valueChanged.connect(self.value.setValue)
        self.value.valueChanged.connect(self.slider.setValue)
        self.slider.valueChanged.connect(self.target_changed)
        self.state_received.connect(self.on_state)
        self.diagnostic_received.connect(self.on_diagnostic)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(100)
        self.refresh()

    @Slot(object)
    def on_state(self, message):
        self.last_state = time.monotonic()
        self.actual.setText(f'Actual position: {message.data}')
        if not self.initialized:
            self.slider.setValue(message.data)
            self.initialized = True

    @Slot(object)
    def on_diagnostic(self, message):
        if message.status:
            self.diagnostic = message.status[0]
            self.last_diag = time.monotonic()
            self.refresh()

    def ready(self):
        now = time.monotonic()
        if not self.initialized or now - self.last_state > .5 or now - self.last_diag > .5:
            return False, 'Waiting for fresh feedback'
        d = self.diagnostic
        if d is None or d.level != DiagnosticStatus.OK:
            return False, d.message if d else 'Waiting for diagnostics'
        values = {v.key: v.value for v in d.values}
        if values.get('enable_motion') != 'True':
            return False, 'Motion disabled: restart driver with enable_motion:=true'
        if values.get('enabled') != '1' or values.get('alarm') != '0':
            return False, 'Drive disabled or alarm active'
        if values.get('allow_retarget') != 'True':
            return False, 'Continuous control requires driver allow_retarget:=true'
        if self.publisher.get_subscription_count() != 1:
            return False, 'Expected exactly one driver subscriber'
        mode = 'MOCK' if d.hardware_id == 'mock' else 'REAL HARDWARE'
        speed = values.get('command_speed_percent', values.get('speed_percent', '?'))
        force = values.get('command_torque_percent', values.get('torque_percent', '?'))
        return True, f'{mode} · {d.message} · speed {speed}% · force {force}%'

    @Slot()
    def refresh(self):
        enabled, message = self.ready()
        self.status.setText(message)
        for widget in [self.slider, self.value]:
            widget.setEnabled(enabled)
        if not enabled:
            self.pending_target = None  # Never replay an old gesture after reconnect.
        elif self.pending_target is not None and time.monotonic() - self.last_sent >= .2:
            self.publisher.publish(UInt16(data=self.pending_target))
            self.pending_target = None
            self.last_sent = time.monotonic()

    @Slot(int)
    def target_changed(self, value):
        if self.initialized and self.ready()[0]:
            self.pending_target = value
            self.refresh()

    def shutdown(self):
        self.timer.stop()
        for subscription in self.subscriptions:
            self.node.destroy_subscription(subscription)
        self.node.destroy_publisher(self.publisher)


class GripperPlugin(Plugin):
    def __init__(self, context):
        super().__init__(context)
        self.setObjectName('CTAG2F90')
        self.panel = GripperPanel(context.node)
        context.add_widget(self.panel)

    def shutdown_plugin(self):
        self.panel.shutdown()

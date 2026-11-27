"""Raw-register ROS interface; serial I/O is owned by one worker thread.

Command/state units: 0..9000 encoder units (0 open, 9000 closed).
JointState is an approximate visualization mapping, not calibrated jaw width.
"""
import math
import queue
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import JointState
from std_msgs.msg import UInt16
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
import serial

from .modbus import Gripper


class GripperNode(Node):
    def __init__(self):
        super().__init__('ctag2f90_driver')
        defaults = dict(port='/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0',
                        slave_id=1, baudrate=115200, serial_timeout=.3, state_timeout=.5, poll_rate=10.,
                        use_mock_hardware=False, enable_motion=False, allow_retarget=False, speed_percent=100,
                        torque_percent=20, motion_timeout=15., joint_name='gripper_joint')
        for name, value in defaults.items():
            self.declare_parameter(name, value, ParameterDescriptor(read_only=True))
        self.cfg = {name: self.get_parameter(name).value for name in defaults}
        self.cfg['closing_speed_percent'] = self.declare_parameter(
            'closing_speed_percent', self.cfg['speed_percent'], ParameterDescriptor(read_only=True)).value
        for name in ['serial_timeout', 'state_timeout', 'poll_rate', 'motion_timeout']:
            if not math.isfinite(self.cfg[name]) or self.cfg[name] <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if self.cfg['serial_timeout'] > self.cfg['state_timeout']:
            raise ValueError('serial_timeout must not exceed state_timeout')
        if self.cfg['poll_rate'] > 100 or self.cfg['baudrate'] <= 0 or not 1 <= self.cfg['slave_id'] <= 247:
            raise ValueError('Invalid poll rate, baudrate or slave ID')
        if any(not 1 <= self.cfg[k] <= 100 for k in ['speed_percent', 'closing_speed_percent', 'torque_percent']):
            raise ValueError('Speed and torque must be 1..100 percent')
        if not self.cfg['joint_name']:
            raise ValueError('joint_name must not be empty')
        if not self.cfg['use_mock_hardware'] and self.get_parameter('use_sim_time').value:
            raise ValueError('Real hardware cannot use simulated time')
        self.lock = threading.Lock()
        self.commands = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.snapshot = None
        self.command_speed = self.cfg['speed_percent']
        self.busy = False
        self.fault = ''
        self.phase = 'connecting'
        self.last_stamp = None
        self.state_pub = self.create_publisher(UInt16, '~/state', qos_profile_sensor_data)
        self.joints_pub = self.create_publisher(JointState, 'joint_states', qos_profile_sensor_data)
        self.diagnostics_pub = self.create_publisher(DiagnosticArray, '~/diagnostics', 10)
        self.create_subscription(UInt16, '~/command', self.command, 1)
        self.create_timer(1 / self.cfg['poll_rate'], self.publish)
        self.worker = threading.Thread(target=self.run_worker, daemon=True)
        self.worker.start()

    def command(self, message):
        with self.lock:
            if not self.cfg['enable_motion']:
                self.get_logger().warning('Command rejected: enable_motion=false')
                return
            if message.data > 9000 or (self.busy and not self.cfg['allow_retarget']) or self.fault or self.snapshot is None:
                self.get_logger().warning('Command rejected: range 0..9000, idle healthy state required')
                return
            if time.monotonic() - self.snapshot[1] > self.cfg['state_timeout']:
                self.get_logger().warning('Command rejected: stale feedback')
                return
            self.busy = True
            # One pending target only; a slider update replaces an older queued value.
            try:
                self.commands.get_nowait()
            except queue.Empty:
                pass
            self.commands.put_nowait(message.data)

    def run_worker(self):
        port = None
        try:
            device = None
            if not self.cfg['use_mock_hardware']:
                port = serial.Serial(self.cfg['port'], self.cfg['baudrate'], timeout=self.cfg['serial_timeout'],
                                     write_timeout=self.cfg['serial_timeout'], exclusive=True)
                device = Gripper(port, self.cfg['slave_id'])
            position, target, started, stable, dispatched = 0., None, 0., 0, 0.
            previous = time.monotonic()
            while not self.stop_event.is_set():
                now = time.monotonic()
                if target is not None and device is None:
                    step = self.command_speed * 250 * (now - previous)
                    position += max(-step, min(step, target - position))
                previous = now
                sampled, stamp = time.monotonic(), self.get_clock().now().to_msg()
                if device:
                    state = device.status()
                else:
                    state = dict(position=round(position), enabled=1, alarm=0,
                                 position_reached=int(target is None or abs(position - target) < 1),
                                 torque_reached=0, speed_percent=self.command_speed,
                                 torque_percent=self.cfg['torque_percent'])
                if not 0 <= state['position'] <= 9000 or state['alarm']:
                    raise RuntimeError(f'Invalid position or device alarm: {state}')
                if time.monotonic() - sampled > self.cfg['state_timeout']:
                    raise RuntimeError('Status read exceeded state_timeout; sample rejected')
                with self.lock:
                    self.snapshot = (state, sampled, stamp)
                    if target is None and not self.busy:
                        self.phase = 'idle'
                if target is not None:
                    if state['enabled'] != 1:
                        raise RuntimeError('Drive disabled during motion')
                    stable = stable + 1 if now - started > 1 and (state['position_reached'] or state['torque_reached']) else 0
                    if stable >= 5:
                        target = None
                        with self.lock:
                            self.busy = not self.commands.empty()
                            self.phase = 'position_reached' if state['position_reached'] else 'torque_contact'
                    elif now - started > self.cfg['motion_timeout']:
                        raise RuntimeError('Motion completion timeout; hardware may continue moving')
                if (target is None or self.cfg['allow_retarget']) and time.monotonic() - dispatched >= .2:
                    try:
                        request = self.commands.get_nowait()
                    except queue.Empty:
                        request = None
                    if request is not None:
                        if self.stop_event.is_set():
                            break
                        speed = self.cfg['closing_speed_percent' if request > state['position'] else 'speed_percent']
                        if device:
                            device.start_move(request, speed, self.cfg['torque_percent'],
                                              cancelled=self.stop_event.is_set,
                                              allow_retarget=self.cfg['allow_retarget'])
                        target, started, stable = request, time.monotonic(), 0
                        dispatched = time.monotonic()
                        with self.lock:
                            self.busy = True
                            self.command_speed = speed
                            self.phase = 'moving'
                self.stop_event.wait(1 / self.cfg['poll_rate'])
        except Exception as error:
            with self.lock:
                self.fault = str(error)
                self.phase = 'fault'
            self.get_logger().error(f'{error}; no automatic retry/reset/return sent')
        finally:
            if port is not None:
                port.close()

    def publish(self):
        with self.lock:
            snapshot, phase, fault, speed = self.snapshot, self.phase, self.fault, self.command_speed
        stale = snapshot is not None and time.monotonic() - snapshot[1] > self.cfg['state_timeout']
        if snapshot and not stale:
            state, received, stamp = snapshot
            if received != self.last_stamp:
                self.last_stamp = received
                self.state_pub.publish(UInt16(data=state['position']))
                joint = JointState()
                joint.header.stamp = stamp
                joint.name = [self.cfg['joint_name']]
                joint.position = [1. - state['position'] / 9000.]
                self.joints_pub.publish(joint)
        diagnostic = DiagnosticStatus()
        diagnostic.name = self.get_fully_qualified_name()
        diagnostic.hardware_id = 'mock' if self.cfg['use_mock_hardware'] else self.cfg['port']
        diagnostic.level = DiagnosticStatus.ERROR if fault or stale else DiagnosticStatus.WARN if not snapshot else DiagnosticStatus.OK
        diagnostic.message = fault or ('Stale feedback' if stale else phase)
        diagnostic.values = [KeyValue(key='enable_motion', value=str(self.cfg['enable_motion'])),
                             KeyValue(key='allow_retarget', value=str(self.cfg['allow_retarget'])),
                             KeyValue(key='command_speed_percent', value=str(speed)),
                             KeyValue(key='command_torque_percent', value=str(self.cfg['torque_percent'])),
                             KeyValue(key='joint_mapping', value='approximate q=1-raw/9000 rad')]
        if snapshot:
            diagnostic.values += [KeyValue(key=k, value=str(v)) for k, v in snapshot[0].items()]
            diagnostic.values.append(KeyValue(key='feedback_age_s', value=str(time.monotonic() - snapshot[1])))
        array = DiagnosticArray()
        array.header.stamp = self.get_clock().now().to_msg()
        array.status = [diagnostic]
        self.diagnostics_pub.publish(array)

    def destroy_node(self):
        self.stop_event.set()
        self.worker.join(timeout=8)
        return super().destroy_node()


def main():
    rclpy.init()
    node = None
    try:
        node = GripperNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

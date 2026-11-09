"""Merge fresh, partial hardware states; never fill missing joints with zeros."""
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import JointState

ARM = [f'joint{i}' for i in range(1, 7)]
GRIPPER = ['gripper_joint']


class StateMerger(Node):
    def __init__(self):
        super().__init__('manipulator_joint_states')
        self.declare_parameter('state_timeout', .5, ParameterDescriptor(read_only=True))
        self.timeout = self.get_parameter('state_timeout').value
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError('state_timeout must be finite and positive')
        self.states = {}
        self.last_pair = None
        self.publisher = self.create_publisher(JointState, 'joint_states', qos_profile_sensor_data)
        for source in ['arm', 'gripper']:
            self.create_subscription(JointState, source + '/joint_states',
                                     lambda msg, key=source: self.receive(key, msg), qos_profile_sensor_data)
        self.create_timer(.02, self.publish)

    def receive(self, source, message):
        expected = ARM if source == 'arm' else GRIPPER
        stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        age = (self.get_clock().now().nanoseconds - stamp) / 1e9
        valid = (len(message.name) == len(expected) and set(message.name) == set(expected)
                 and len(message.position) == len(expected) and all(math.isfinite(v) for v in message.position)
                 and -.1 <= age <= self.timeout)
        if not valid:
            self.states.pop(source, None)
            return
        values = dict(zip(message.name, message.position))
        self.states[source] = (values, time.monotonic(), message.header.stamp, stamp)

    def publish(self):
        if len(self.states) != 2:
            return
        now, ros_now = time.monotonic(), self.get_clock().now().nanoseconds
        if any(now - s[1] > self.timeout or not -.1 <= (ros_now - s[3]) / 1e9 <= self.timeout
               for s in self.states.values()):
            return
        pair = tuple(self.states[k][3] for k in ['arm', 'gripper'])
        if pair == self.last_pair:
            return
        self.last_pair = pair
        message = JointState()
        # Conservative timestamp: samples are fresh, but not time-synchronized.
        message.header.stamp = min(self.states.values(), key=lambda s: s[3])[2]
        message.name = ARM + GRIPPER
        values = {**self.states['arm'][0], **self.states['gripper'][0]}
        message.position = [values[name] for name in message.name]
        self.publisher.publish(message)


def main():
    rclpy.init()
    node = StateMerger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

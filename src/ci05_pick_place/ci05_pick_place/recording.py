"""Write one demonstration using the rosbag2 MCAP storage plugin."""
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

from diagnostic_msgs.msg import DiagnosticArray
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import serialize_message
from rosbag2_py import ConverterOptions, SequentialWriter, StorageOptions, TopicMetadata
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import UInt16
from trajectory_msgs.msg import JointTrajectory

from .node import wait
from .table_camera import DEPTH, INFO


STREAMS = {
    '/camera/d405/color/image_raw': Image, DEPTH: Image, INFO: CameraInfo,
    '/joint_states': JointState, '/ctag2f90_driver/diagnostics': DiagnosticArray,
}
COMMANDS = {'/pick_place/trajectory': JointTrajectory, '/ctag2f90_driver/command': UInt16}


class EpisodeBag:
    def __init__(self, node, directory):
        self.node = node
        self.lock = Lock()
        self.active = False
        self.seen = set()
        self.error = None
        self.writer = SequentialWriter()
        self.writer.open(StorageOptions(uri=str(directory), storage_id='mcap'), ConverterOptions('', ''))
        for topic, cls in (STREAMS | COMMANDS).items():
            ros_type = f"{cls.__module__.split('.')[0]}/msg/{cls.__name__}"
            self.writer.create_topic(TopicMetadata(id=0, name=topic, type=ros_type, serialization_format='cdr'))

    def receive(self, topic, data):
        with self.lock:
            self.seen.add(topic)
            if self.active and self.error is None:
                try:
                    self.writer.write(topic, data, self.node.get_clock().now().nanoseconds)
                except RuntimeError as error:
                    self.error = error

    def command(self, topic, msg):
        self.receive(topic, serialize_message(msg))
        if self.error:
            raise self.error


def recording_path(output):
    path = Path(output)
    partial = path.with_name(path.name + '.partial')
    if path.exists() or partial.exists():
        raise ValueError(f'Recording path already exists: {path}')
    return path


@contextmanager
def record_episode(node, output):
    path = recording_path(output)
    partial = path.with_name(path.name + '.partial')
    path.parent.mkdir(parents=True, exist_ok=True)
    bag = EpisodeBag(node, partial)
    subscriptions = []
    try:
        for topic, cls in STREAMS.items():
            def callback(data, *, name=topic):
                bag.receive(name, data)
            subscriptions.append(node.create_subscription(cls, topic, callback, qos_profile_sensor_data, raw=True))
        wait(lambda: True if STREAMS.keys() <= bag.seen else None, 5, 'Recording streams unavailable')
        with bag.lock:
            bag.seen.clear()
            bag.active = True
        wait(lambda: True if STREAMS.keys() <= bag.seen else None, 5, 'Missing initial recording samples')
        node.bag = bag
        yield
        with bag.lock:
            bag.seen.clear()
        wait(lambda: True if STREAMS.keys() <= bag.seen else None, 5, 'Missing terminal recording samples')
    finally:
        node.bag = None
        with bag.lock:
            bag.active = False
            bag.writer.close()
        for sub in subscriptions:
            node.destroy_subscription(sub)
    if bag.error:
        raise bag.error
    partial.rename(path)

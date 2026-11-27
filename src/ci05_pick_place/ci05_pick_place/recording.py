"""Write one demonstration using the rosbag2 MCAP storage plugin."""
from contextlib import contextmanager
import json
from pathlib import Path
from threading import Lock

from diagnostic_msgs.msg import DiagnosticArray
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import serialize_message
from rosbag2_py import ConverterOptions, SequentialWriter, StorageOptions, TopicMetadata
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String, UInt16
from trajectory_msgs.msg import JointTrajectory

from .node import wait
from .table_camera import INFO


TRAINING_HZ = 10
MAX_FRAME_AGE_MS = 150

STREAMS = {
    '/camera/d405/color/image_raw': Image, INFO: CameraInfo,
    '/arm/joint_states': JointState, '/gripper/joint_states': JointState, '/ctag2f90_driver/diagnostics': DiagnosticArray,
}
DRIVER = {'/iimt_ros2_driver/trajectory_timing': DiagnosticArray,
          '/iimt_ros2_driver/setpoint': JointState}
COMMANDS = {
    '/pick_place/event': String, '/pick_place/calibration': String, '/robot_description': String,
    '/pick_place/trajectory': JointTrajectory, '/ctag2f90_driver/command': UInt16,
}


class EpisodeBag:
    def __init__(self, node, directory):
        self.node = node
        self.lock = Lock()
        self.active = False
        self.seen = set()
        self.error = None
        self.writer = SequentialWriter()
        self.writer.open(StorageOptions(uri=str(directory), storage_id='mcap'), ConverterOptions('', ''))
        for topic, cls in (STREAMS | DRIVER | COMMANDS).items():
            ros_type = f"{cls.__module__.split('.')[0]}/msg/{cls.__name__}"
            self.writer.create_topic(TopicMetadata(id=0, name=topic, type=ros_type, serialization_format='cdr'))

    def receive(self, topic, data, stamp):
        with self.lock:
            self.seen.add(topic)
            if self.active and self.error is None:
                try:
                    self.writer.write(topic, data, stamp)
                except RuntimeError as error:
                    self.error = error

    def command(self, topic, msg, stamp=None):
        if stamp is None:
            stamp = self.node.get_clock().now().nanoseconds
        self.receive(topic, serialize_message(msg), stamp)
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
        for topic, cls in (STREAMS | DRIVER).items():
            def callback(data, *, name=topic):
                bag.receive(name, data, node.get_clock().now().nanoseconds)
            qos = 10 if topic.endswith("trajectory_timing") else qos_profile_sensor_data
            subscriptions.append(node.create_subscription(cls, topic, callback, qos, raw=True))
        wait(lambda: True if STREAMS.keys() <= bag.seen else None, 5, 'Recording streams unavailable')
        with bag.lock:
            bag.seen.clear()
            bag.active = True
        wait(lambda: True if STREAMS.keys() <= bag.seen else None, 5, 'Missing initial recording samples')
        bag.command("/robot_description", node.sample("/robot_description"))
        calibration = dict(workspace=node.planner.workspace, tcp_to_optical=node.wrist_model[0].tolist())
        bag.command("/pick_place/calibration", String(data=json.dumps(calibration)))
        node.bag = bag
        yield
        if DRIVER.keys() - bag.seen:
            raise ValueError("Missing driver timing or setpoints in recording")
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

"""Write one demonstration using the rosbag2 MCAP storage plugin."""
from contextlib import contextmanager
import json
from pathlib import Path
from threading import Lock

from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import PointStamped, PoseStamped
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import serialize_message
from rosbag2_py import ConverterOptions, SequentialWriter, StorageOptions, TopicMetadata
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String, UInt16
from trajectory_msgs.msg import JointTrajectory

from .motion_limits import TRAINING_HZ
from .node import wait
from .table_camera import INFO, RGB


MAX_FRAME_AGE_MS = 150

STREAMS = {
    RGB: Image, INFO: CameraInfo,
    '/arm/joint_states': JointState, '/gripper/joint_states': JointState, '/ctag2f90_driver/diagnostics': DiagnosticArray,
}
DRIVER = {'/iimt_ros2_driver/trajectory_timing': DiagnosticArray,
          '/iimt_ros2_driver/setpoint': JointState}
SERVO = {'/iimt_ros2_driver/setpoint': JointState, '/vla/tcp_delta': PoseStamped,
         '/iimt_ros2_driver/servol_accepted': PoseStamped, '/iimt_ros2_driver/servol_tcp': PoseStamped}
DAGGER_ARM = '/dagger/policy_arm'
DAGGER_JAWS = '/dagger/policy_jaws'
DAGGER = {
    DAGGER_ARM: PoseStamped, DAGGER_JAWS: UInt16,
    '/dagger_policy/tcp_delta': PoseStamped, '/dagger_policy/gripper_target': UInt16,
    '/ci05_vision/cube': PoseStamped, '/ci05_vision/target': PoseStamped,
    '/ci05_vision/approach_center': PointStamped, '/ci05_vision/target_center': PointStamped,
    '/iimt_ros2_driver/diagnostics': DiagnosticArray,
}
COMMANDS = {
    '/pick_place/event': String, '/pick_place/calibration': String, '/robot_description': String,
    '/pick_place/trajectory': JointTrajectory, '/ctag2f90_driver/command': UInt16,
}


class EpisodeBag:
    def __init__(self, node, directory, *, servol=False, dagger=False):
        self.node = node
        self.lock = Lock()
        self.active = False
        self.preroll = {} if servol else None
        self.seen = set()
        self.error = None
        self.result = None
        self.writer = SequentialWriter()
        self.writer.open(StorageOptions(uri=str(directory), storage_id='mcap'), ConverterOptions('', ''))
        for topic, cls in (recording_streams(servol, dagger) | COMMANDS).items():
            ros_type = f"{cls.__module__.split('.')[0]}/msg/{cls.__name__}"
            self.writer.create_topic(TopicMetadata(id=0, name=topic, type=ros_type, serialization_format='cdr'))

    def receive(self, topic, data, stamp):
        with self.lock:
            self.seen.add(topic)
            if self.preroll is not None and (topic in STREAMS or topic == '/iimt_ros2_driver/setpoint'):
                self.preroll[topic] = (data, stamp)
            if self.active and self.error is None:
                try:
                    self.writer.write(topic, data, stamp)
                except RuntimeError as error:
                    self.error = error

    def command(self, topic, msg, stamp=None):
        if stamp is None:
            stamp = self.node.get_clock().now().nanoseconds
        with self.lock:
            if self.error:
                raise self.error
            self.writer.write(topic, serialize_message(msg), stamp)

    def start_servo(self):
        with self.lock:
            for topic, (data, stamp) in sorted(self.preroll.items(), key=lambda item: item[1][1]):
                self.writer.write(topic, data, stamp)
            self.preroll = None
            self.seen.clear()
            self.active = True

    def end_servo(self):
        with self.lock:
            if (STREAMS | SERVO).keys() - self.seen:
                raise ValueError('Missing observation or ServoL command streams during demonstration')
            self.active = False


def recording_path(output):
    path = Path(output)
    if any(path.with_name(path.name + suffix).exists() for suffix in ('', '.partial', '.failure', '.unknown')):
        raise ValueError(f'Recording path already exists: {path}')
    return path


def recording_streams(servol, dagger):
    return STREAMS | (SERVO if servol else DRIVER) | (DAGGER if dagger else {})


@contextmanager
def record_episode(node, output, *, servol=False, dagger=False):
    path = recording_path(output)
    partial = path.with_name(path.name + '.partial')
    path.parent.mkdir(parents=True, exist_ok=True)
    bag = EpisodeBag(node, partial, servol=servol, dagger=dagger)
    subscriptions = []
    try:
        for topic, cls in recording_streams(servol, dagger).items():
            def callback(data, *, name=topic):
                bag.receive(name, data, node.get_clock().now().nanoseconds)
            qos = 10 if topic.endswith("trajectory_timing") else qos_profile_sensor_data
            subscriptions.append(node.create_subscription(cls, topic, callback, qos, raw=True))
        wait(lambda: True if STREAMS.keys() <= bag.seen else None, 5, 'Recording streams unavailable')
        if not servol:
            with bag.lock:
                bag.seen.clear()
                bag.active = True
            wait(lambda: True if STREAMS.keys() <= bag.seen else None, 5, 'Missing initial recording samples')
        bag.command("/robot_description", node.sample("/robot_description"))
        calibration = dict(workspace=node.planner.workspace, tcp_to_optical=node.wrist_model[0].tolist())
        bag.command("/pick_place/calibration", String(data=json.dumps(calibration)))
        node.bag = bag
        yield
        if not servol:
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
    if servol and not dagger:
        if bag.result not in ('success', 'failure', 'unknown'):
            raise ValueError('Missing placement inspection result')
        if bag.result != 'success':
            path = path.with_name(path.name + '.' + bag.result)
    partial.rename(path)

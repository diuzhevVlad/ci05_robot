"""Compare fresh policy steps with the shadow ServoL expert."""
import numpy as np

from .recording import TRAINING_HZ
from .servo_motion import PosePID
from .servol_expert import placement_approach, retreat_approach, target_in_view
from .servol_safety import components
from .vla_provider import MAX_AGE_NS, stamp_ns


class Disagreement:
    def __init__(self, motion, goal, duration, distance, angle, compare_rotation=True):
        self.motion = motion
        self.goal = goal
        self.duration_ns = round(duration * 1e9)
        self.distance = distance
        self.angle = angle
        self.compare_rotation = compare_rotation
        self.pid = PosePID(*motion.gains)
        self.previous_stamp = None
        self.since = None

    def observe(self, msg, previous_ack=None):
        stamp = stamp_ns(msg)
        now = self.motion.node.get_clock().now().nanoseconds
        if not 0 <= now - stamp <= MAX_AGE_NS or stamp == self.previous_stamp:
            return None
        interval = 0 if self.previous_stamp is None else stamp - self.previous_stamp
        if not 0 < interval <= 300_000_000:
            self.since = None
            self.pid = PosePID(*self.motion.gains)
        self.previous_stamp = stamp
        actual = self.motion.feedback()
        reference = actual
        if previous_ack is not None and 0 < stamp - stamp_ns(previous_ack) <= MAX_AGE_NS:
            reference = components(previous_ack.pose)
        dt = np.clip(interval * 1e-9, .001, .15) if interval > 0 else 1 / TRAINING_HZ
        expert, _ = self.pid.step(actual, reference, self.goal(actual), dt)
        position, rotation = components(msg.pose)
        error_m = np.linalg.norm(position - expert[:3])
        error_rad = np.linalg.norm(rotation.as_rotvec() - expert[3:6])
        if error_m < self.distance and (not self.compare_rotation or error_rad < self.angle):
            self.since = None
            return None
        if self.since is None:
            self.since = stamp
        if stamp - self.since >= self.duration_ns:
            return f'action disagreement for {(stamp-self.since)*1e-9:.1f} s ({error_m*1000:.1f} mm, {np.degrees(error_rad):.1f} deg)'
        return None


def carry_approach(motion, start, target, geometry):
    point, axes, held, tool_axis, offset = geometry
    retreat, clearance = retreat_approach(motion, start, point, axes, held)
    place = None

    def goal(actual):
        nonlocal place
        if place is None and clearance(actual) >= .035 and target_in_view(motion.node, target):
            place = placement_approach(motion, target, tool_axis, offset)
        return (place or retreat)(actual)

    return goal

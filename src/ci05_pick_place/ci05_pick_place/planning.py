"""Robot geometry and time parameterization of planned joint paths."""
from itertools import product
from pathlib import Path
from urllib.parse import unquote, urlparse
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import cv2
import numpy as np
from ruckig import InputParameter, Ruckig, Trajectory
from scipy.interpolate import BPoly, make_interp_spline
from scipy.optimize import least_squares

from .surface import as_surface
from .motion_limits import MAX_TCP_SPEED, REDUCED_JOINT_SPEED, REDUCED_TCP_SPEED

JOINTS = [f'joint{i}' for i in range(1, 7)]


TCP_SPEED = .18  # m/s
JOINT_SPEED = np.deg2rad(18.)
JOINT_ACCEL = np.deg2rad(25.)
JOINT_JERK = np.deg2rad(120.)


MAX_JOINT_JERK = 4**3 * JOINT_JERK


def scale_timing(trajectory, rate):
    positions, times, velocities, accelerations = trajectory
    return positions, times / rate, velocities * rate, accelerations * rate**2


def neutral_wrist_pose(planner, seed, xyz, tool_axis, offset=None):
    """Solve a tool point and axis with joint6 fixed to zero."""
    def residual(arm):
        pose = planner.frames(np.r_[arm, 0.])[0]['gripper_tcp']
        point = pose[:3, 3] if offset is None else pose[:3, 3] + pose[:3, :3] @ offset
        return np.r_[point - xyz, pose[:3, 2] - tool_axis]

    solution = least_squares(residual, seed[:-1], bounds=(planner.lower[:-1], planner.upper[:-1]))
    if np.linalg.norm(solution.fun[:3]) > .0002 or np.linalg.norm(solution.fun[3:]) > .001:
        raise ValueError('No reachable neutral wrist pose')
    return planner.frames(np.r_[solution.x, 0.])[0]['gripper_tcp']


def motion_profile(distance, speed, acceleration, jerk):
    limits = InputParameter(1)
    limits.target_position = [distance]
    limits.max_velocity = [speed]
    limits.max_acceleration = [acceleration]
    limits.max_jerk = [jerk]
    profile = Trajectory(1)
    Ruckig(1).calculate(limits, profile)
    return profile


def rotation(vector):
    return cv2.Rodrigues(np.asarray(vector, dtype=float))[0]


def origin(element):
    pose = np.eye(4)
    if element is not None:
        x, y, z = np.fromstring(element.get('rpy', '0 0 0'), sep=' ')
        pose[:3, :3] = rotation([0, 0, z]) @ rotation([0, y, 0]) @ rotation([x, 0, 0])
        pose[:3, 3] = np.fromstring(element.get('xyz', '0 0 0'), sep=' ')
    return pose


def collision_vertices(collision):
    shape = collision.find('geometry')[0]
    if shape.tag == 'mesh':
        uri = urlparse(shape.get('filename'))
        path = Path(unquote(uri.path))
        if uri.scheme == 'package':
            path = Path(get_package_share_directory(uri.netloc)) / path.relative_to('/')
        facets = np.dtype([('normal', '<f4', 3), ('vertices', '<f4', (3, 3)), ('flags', '<u2')])
        points = np.fromfile(path, dtype=facets, offset=84)['vertices'].reshape(-1, 3)
        points = np.unique(points, axis=0) * np.fromstring(shape.get('scale', '1 1 1'), sep=' ')
    else:
        if shape.tag == 'box':
            size = np.fromstring(shape.get('size'), sep=' ')
        elif shape.tag == 'cylinder':
            size = [2 * float(shape.get('radius'))] * 2 + [float(shape.get('length'))]
        else:
            raise ValueError(f'Unsupported collision shape: {shape.tag}')
        points = np.array(list(product([-.5, .5], repeat=3))) * size
    pose = origin(collision.find('origin'))
    return points @ pose[:3, :3].T + pose[:3, 3]


class Planner:
    def __init__(self, description):
        self.execution_limits = None
        robot = ET.fromstring(description)
        self.joints = []
        self.limits = {}
        self.geometry = {}
        for link in robot.findall('link'):
            parts = [collision_vertices(c) for c in link.findall('collision')]
            if parts and link.get('name') not in ('base_link', 'link1'):
                self.geometry[link.get('name')] = np.vstack(parts)
        remaining = list(robot.findall('joint'))
        known = {'base_link'}
        while remaining:
            joint = next(j for j in remaining if j.find('parent').get('link') in known)
            remaining.remove(joint)
            parent, child = (joint.find(k).get('link') for k in ('parent', 'child'))
            known.add(child)
            name = joint.get('name')
            axis = joint.find('axis')
            mimic = joint.find('mimic')
            self.joints.append((parent, child, origin(joint.find('origin')), name,
                                None if axis is None else np.fromstring(axis.get('xyz'), sep=' '),
                                float(mimic.get('multiplier', 1)) if mimic is not None else 1.))
            if name in JOINTS:
                self.limits[name] = [float(joint.find('limit').get(k)) for k in ('lower', 'upper')]
        # Sum only offsets on the arm-to-TCP chain. This bounds its reach in every pose.
        offsets = {child: (parent, np.linalg.norm(transform[:3, 3]))
                   for parent, child, transform, *_ in self.joints}
        self.tcp_reach = 0.
        link = 'gripper_tcp'
        while link != 'base_link':
            link, length = offsets[link]
            self.tcp_reach += length
        self.lower, self.upper = np.array([self.limits[n] for n in JOINTS]).T

    def frames(self, q, opening=1.):
        frames = {'base_link': np.eye(4)}
        axes, pivots = [], []
        for parent, child, transform, name, axis, multiplier in self.joints:
            pose = frames[parent] @ transform
            if axis is not None:
                angle = opening * multiplier
                if name in JOINTS:
                    axes.append(pose[:3, :3] @ axis)
                    pivots.append(pose[:3, 3])
                    angle = q[JOINTS.index(name)]
                pose[:3, :3] = pose[:3, :3] @ rotation(axis * angle)
            frames[child] = pose
        tcp = frames['gripper_tcp']
        jacobian = np.vstack((np.cross(axes, tcp[:3, 3] - pivots).T, np.array(axes).T))
        return frames, jacobian

    def cartesian_trajectory(self, path, joint_speed, tcp_speed, table, opening, knot_times=None, *, neutral_carry=False):
        """Time a Cartesian IK path and bound the quintic interpolation sent to ROS."""
        if not all(np.isfinite(v) and v > 0 for v in (joint_speed, tcp_speed)):
            raise ValueError('Speed limits must be finite and positive')
        steps = np.max(np.abs(np.diff(path, axis=0)), axis=1)
        keep = np.r_[True, steps > 1e-9]
        path = path[keep]
        zeros = np.zeros(len(JOINTS))
        if len(path) == 1:
            self.check_pose(path[0], *self.frames(path[0], opening), table)
            return np.repeat(path, 2, axis=0), np.array([0., .04]), np.zeros((2, 6)), np.zeros((2, 6))

        if knot_times is None:
            arc = np.r_[0., np.cumsum(np.max(np.abs(np.diff(path, axis=0)), axis=1))]
            profile = motion_profile(arc[-1], joint_speed, JOINT_ACCEL, JOINT_JERK)
            times = np.array([0., *(profile.get_first_time_at_position(0, s) for s in arc[1:-1]),
                              profile.duration])
        else:
            times = knot_times[keep] - knot_times[0]
            if np.any(np.diff(times) <= 0):
                raise ValueError('Invalid Pilz sequence timing')
        rest = [(1, zeros), (2, zeros)]
        spline = make_interp_spline(times, path, k=5, bc_type=(rest, rest))
        velocity, acceleration = spline(times, 1), spline(times, 2)
        velocity[[0, -1]] = acceleration[[0, -1]] = 0.
        if neutral_carry:
            if abs(path[-1, -1]) > .003:
                raise ValueError('Placement IK missed the neutral wrist release pose')
            # Finish unwinding on a vertical-lift knot before the rounded corner.
            xy = np.array([self.frames(q)[0]['gripper_tcp'][:2, 3] for q in path])
            departing = np.flatnonzero(np.linalg.norm(xy - xy[0], axis=1) > .0003)
            if not len(departing) or departing[0] < 2:
                raise ValueError('No vertical lift interval for neutral wrist carry')
            end = max(1, departing[0] - 2)
            wrist = BPoly.from_derivatives([0., times[end]], [[path[0, -1], 0., 0.], [0., 0., 0.]])
            for order, values in enumerate((path, velocity, acceleration)):
                values[:end, -1] = wrist(times[:end], nu=order)
                values[end:, -1] = 0.
        # The driver reconstructs these same quintics from q, dq and ddq.
        curve = BPoly.from_derivatives(times, np.stack((path, velocity, acceleration), axis=1))
        dq = curve.derivative().c
        scale = max(1., np.max(abs(dq)) / joint_speed,
                    np.sqrt(np.max(abs(curve.derivative(2).c)) / JOINT_ACCEL),
                    np.cbrt(np.max(abs(curve.derivative(3).c)) / JOINT_JERK))
        scale = max(scale, self.tcp_speed_bound(curve, opening, table) / tcp_speed)
        return path, times * scale, velocity / scale, acceleration / scale**2

    def tcp_speed_bound(self, curve, opening, table=None):
        dq = curve.derivative().c
        peak = 0.
        for i, dt in enumerate(np.diff(curve.x)):
            # Bernstein controls bound the whole segment, including between IK knots.
            speed = np.max(np.sum(abs(dq[:, i]), axis=1))
            samples = max(1, int(np.ceil(dt * speed / .01)))
            # Max TCP travel from the nearest sample, including between samples.
            tcp_margin = self.tcp_reach * speed * dt / (2 * samples)
            for q in curve(np.linspace(curve.x[i], curve.x[i+1], samples + 1)):
                frames, jac = self.frames(q, opening)
                if table is not None:
                    self.check_pose(q, frames, jac, table, tcp_margin)
                tcp = np.linalg.norm(dq[:, i] @ jac[:3].T, axis=1).max()
                bound = tcp + self.tcp_reach * speed**2 * dt / samples
                peak = max(peak, bound)
        return peak

    def execution_timing(self, trajectory, *, reduced_speed=False):
        """Fastest uniform playback of this checked path within the execution limits."""
        q, times, v, a = trajectory
        curve = BPoly.from_derivatives(times, np.stack((q, v, a), axis=1))
        vmax, amax = self.execution_limits
        jerk, tcp_speed = MAX_JOINT_JERK, MAX_TCP_SPEED
        if reduced_speed:
            vmax = np.minimum(vmax, REDUCED_JOINT_SPEED)
            amax = amax * .25
            jerk *= .125
            tcp_speed = REDUCED_TCP_SPEED
        stretch = max(np.max(abs(curve.derivative().c) / vmax),
                      np.sqrt(np.max(abs(curve.derivative(2).c) / amax)),
                      np.cbrt(np.max(abs(curve.derivative(3).c)) / jerk),
                      self.tcp_speed_bound(curve, 1.) / tcp_speed)
        if stretch == 0.:
            return trajectory
        # Round inside the sampled driver's strict derivative limits.
        return scale_timing(trajectory, (1. - 1e-8) / stretch)

    def clearance(self, frames, table, links=None):
        plane = as_surface(table)
        return min(np.min(self.geometry[name] @ (plane.normal @ frames[name][:3, :3]))
                   + plane.distance(frames[name][:3, 3])
                   for name in (self.geometry if links is None else links))

    def check_pose(self, q, frames, jac, table, tcp_margin=0.):
        sigma = np.linalg.svd(np.vstack((jac[:3] / .4, jac[3:])), compute_uv=False)[-1]
        if (not np.all((self.lower < q) & (q < self.upper)) or sigma < .025
                or self.clearance(frames, table) < .005):
            raise ValueError('Path exceeds joint, singularity or table limits')

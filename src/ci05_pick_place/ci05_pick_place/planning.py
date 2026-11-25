"""Slow Cartesian paths for a clear tabletop, using the active robot description."""
from itertools import product
from pathlib import Path
from urllib.parse import unquote, urlparse
import xml.etree.ElementTree as ET

import cv2
import numpy as np

JOINTS = [f'joint{i}' for i in range(1, 7)]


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
        path = Path(unquote(urlparse(shape.get('filename')).path))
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

    def trajectory_timing(self, path, joint_speed, tcp_speed, corner=None):
        """Time the driver’s linear or cubic segments. Speeds are in rad/s and m/s."""
        if not all(np.isfinite(v) and v > 0 for v in (joint_speed, tcp_speed)):
            raise ValueError('Speed limits must be finite and positive')
        delta = np.diff(path, axis=0)
        durations = []
        jacobians = []
        for i, step in enumerate(delta, start=1):
            jac = self.frames(path[i - 1])[1][:3]
            jacobians.append(jac)
            ramp = min(1., i / 4, (len(path) - i) / 4)
            if corner is not None:
                ramp = min(ramp, max(1, abs(i - corner)) / 4)
            durations.append(max(.04, max(abs(step)) / joint_speed,
                                 np.linalg.norm(jac @ step) / tcp_speed) / ramp)

        durations = np.asarray(durations)
        slopes = delta / durations[:, None]
        velocities = None
        if corner is not None:
            velocities = np.zeros_like(path, dtype=float)
            left, right = slopes[:-1], slopes[1:]
            np.divide(2 * left * right, left + right, out=velocities[1:-1], where=left * right > 0)
            velocities[corner] = 0

        scale = 1.
        for i, (jac, slope) in enumerate(zip(jacobians, slopes)):
            travel = np.abs(delta[i]).sum()
            if velocities is None:
                controls = [slope]
            else:
                # The cubic's velocity is a quadratic Bezier. Split it at the
                # midpoint for a tighter convex-hull bound between waypoints.
                a, c = velocities[i:i + 2]
                b = 3 * slope - a - c
                ab, bc = (a + b) / 2, (b + c) / 2
                controls = [a, ab, (ab + bc) / 2, bc, c]
                # Bound joint displacement from the start using position controls.
                travel = max(travel, np.abs(durations[i] * a / 3).sum(),
                             np.abs(delta[i] - durations[i] * c / 3).sum())
            for dq in controls:
                # For a revolute chain each second position derivative is bounded
                # by total chain length. Account for J changing inside the segment.
                speed = np.linalg.norm(jac @ dq) + self.tcp_reach * travel * np.abs(dq).sum()
                scale = max(scale, speed / tcp_speed, max(abs(dq)) / joint_speed)
        # Uniform final stretch preserves the cubic geometry and shared knot velocities.
        times = np.r_[0., np.cumsum(durations * scale)]
        return times, None if velocities is None else velocities / scale

    def clearance(self, frames, table):
        return min(np.min(points @ frames[name][2, :3]) + frames[name][2, 3] - table
                   for name, points in self.geometry.items())

    def line(self, q, xyz, orientation, table, opening):
        start = self.frames(q)[0]['gripper_tcp']
        delta = xyz - start[:3, 3]
        turn = cv2.Rodrigues(orientation @ start[:3, :3].T)[0].ravel()
        steps = max(1, int(np.ceil(max(np.linalg.norm(delta) / .003, np.linalg.norm(turn) / .02))))
        path = [q.copy()]
        for u in np.linspace(0., 1., steps + 1)[1:]:
            desired = rotation(u * turn) @ start[:3, :3]
            for _ in range(35):
                frames, jac = self.frames(q, opening)
                tcp = frames['gripper_tcp']
                error = np.r_[start[:3, 3] + u * delta - tcp[:3, 3],
                              cv2.Rodrigues(desired @ tcp[:3, :3].T)[0].ravel()]
                if np.linalg.norm(error) < .0002:
                    break
                dq = jac.T @ np.linalg.solve(jac @ jac.T + .0001 * np.eye(6), error)
                q = q + dq * min(1., .06 / max(1e-9, max(abs(dq))))
            else:
                raise ValueError('Unreachable pose')
            sigma = np.linalg.svd(np.vstack((jac[:3] / .4, jac[3:])), compute_uv=False)[-1]
            if (not np.all((self.lower < q) & (q < self.upper)) or sigma < .025
                    or max(abs(path[-1] - q)) > .09 or self.clearance(frames, table) < .005):
                raise ValueError('Path exceeds joint, singularity or table limits')
            path.append(q.copy())
        return np.asarray(path)

    def approach(self, q, cube, table):
        tcp = self.frames(q)[0]['gripper_tcp']
        yaw = np.arctan2(tcp[1, 0], tcp[0, 0])
        paths = []
        for side in range(4):
            orientation = rotation([0, 0, yaw + side * np.pi / 2]) @ rotation([np.pi, 0, 0])
            try:
                paths.append(self.line(q, cube + [0, 0, .060], orientation, table, 1.))
            except ValueError:
                continue
        if not paths:
            raise ValueError('No valid approach')
        return min(paths, key=lambda path: abs(np.diff(path, axis=0)).sum())

    def descend(self, q, cube, yaw, table):
        tcp = self.frames(q)[0]['gripper_tcp']
        wrist_yaw = np.arctan2(tcp[1, 0], tcp[0, 0])
        side = round((wrist_yaw - yaw) / (np.pi / 2))
        orientation = rotation([0, 0, yaw + side * np.pi / 2]) @ rotation([np.pi, 0, 0])
        above = np.r_[cube[:2], max(tcp[2, 3], cube[2] + .060)]
        aligned = self.line(q, above, orientation, table, 1.)
        down = self.line(aligned[-1], cube + [0, 0, .007], orientation, table, 1.)
        return np.vstack((aligned, down[1:]))

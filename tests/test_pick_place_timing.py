import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

from ci05_manipulator.model import assemble
from ci05_pick_place.planning import Planner


class TcpSpeedTest(unittest.TestCase):
    def test_interpolated_tcp_speed(self):
        src = Path(__file__).resolve().parents[1] / 'src'
        mount = yaml.safe_load((src / 'ci05_manipulator/config/mount.yaml').read_text())
        model = assemble(src / 'ci05_description', src / 'ctag2f90_description', mount)
        planner = Planner(ET.tostring(model))
        q = np.array([1., -.7, .9, -1., -.7, .1])
        path = np.array([q + s * np.array([1., -.3, .5, 0., 0., .2])
                         for s in np.linspace(0., .3, 11)])
        for corner in (None, 3):
            with self.subTest(corner=corner):
                times, velocities = planner.trajectory_timing(path, .5, .03, corner)
                slower, _ = planner.trajectory_timing(path, .5, .01, corner)
                self.assertGreater(slower[-1], times[-1])
                speeds = []
                for i, dt in enumerate(np.diff(times)):
                    u = np.linspace(0., 1., 31)[:, None]
                    step = path[i + 1] - path[i]
                    if velocities is None:
                        samples = path[i] + u * step
                    else:
                        samples = (path[i] + (3*u**2 - 2*u**3) * step
                                   + dt * u*(1-u)**2 * velocities[i]
                                   - dt * u**2*(1-u) * velocities[i+1])
                    tcp = [planner.frames(q)[0]['gripper_tcp'][:3, 3] for q in samples]
                    speeds.extend(np.linalg.norm(np.diff(tcp, axis=0), axis=1) * 30 / dt)
                self.assertGreater(max(speeds), .01)
                self.assertLessEqual(max(speeds), .03)

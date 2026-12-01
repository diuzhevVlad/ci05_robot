"""Measured tabletop geometry in base_link, in metres."""
import numpy as np


class Surface:
    def __init__(self, origin_xy, z_m, slope_xy):
        origin = np.asarray(origin_xy, dtype=float)
        self.slope = np.asarray(slope_xy, dtype=float)
        if origin.shape != (2,) or self.slope.shape != (2,) or not np.isfinite([*origin, z_m, *self.slope]).all():
            raise ValueError('Invalid tabletop plane')
        self.intercept = float(z_m - origin @ self.slope)
        self.normal = np.r_[-self.slope, 1.]
        self.normal /= np.linalg.norm(self.normal)

    @classmethod
    def from_workspace(cls, workspace):
        if 'table_plane' not in workspace:
            raise ValueError('Teach the tabletop plane with reset_cube --teach')
        plane = workspace['table_plane']
        return cls(plane['origin_xy'], plane['z_m'], plane['slope_xy'])

    @classmethod
    def from_recording(cls, workspace):
        """Decode the calibration stored at capture time, including pre-plane recordings."""
        if 'table_plane' in workspace:
            return cls.from_workspace(workspace)
        return cls(workspace['center'], workspace['table_z'], [0., 0.])

    def height(self, xy):
        return self.intercept + np.asarray(xy) @ self.slope

    def distance(self, points):
        return np.asarray(points) @ self.normal - self.intercept * self.normal[2]

    def axes(self, yaw):
        heading = np.array([np.cos(yaw), np.sin(yaw)])
        x = np.r_[heading, heading @ self.slope]
        x /= np.linalg.norm(x)
        return np.column_stack((x, np.cross(self.normal, x), self.normal))


def as_surface(value):
    """Allow explicit level planes in geometry calls and offline fixtures."""
    return value if isinstance(value, Surface) else Surface([0., 0.], float(value), [0., 0.])

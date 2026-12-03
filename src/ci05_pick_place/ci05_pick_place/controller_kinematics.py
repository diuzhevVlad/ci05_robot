"""Read-only SDK kinematics for planning the controller's Cartesian line."""

import ctypes
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from ament_index_python.packages import get_package_prefix
from scipy.spatial.transform import Rotation


Vector = ctypes.c_double * 6
Handle = ctypes.c_long


class ControllerKinematics:
    def __init__(self, ip, port):
        prefix = Path(get_package_prefix('iimt_ros2_driver'))
        self.sdk = ctypes.CDLL(str(prefix / 'lib/iimt_ros2_driver/libiimtcl.so'))
        self.ip, self.port = ip, port
        vector = ctypes.POINTER(Vector)
        handle = ctypes.POINTER(Handle)
        signatures = {
            'API_Login': [ctypes.c_char_p, ctypes.c_int, handle],
            'API_Logout': [handle],
            'API_ForwardKin': [Handle, vector, vector],
            'API_InverseKin': [Handle, vector, vector, vector],
        }
        for name, args in signatures.items():
            method = getattr(self.sdk, name)
            method.argtypes = args
            method.restype = ctypes.c_int

    @contextmanager
    def connection(self):
        handle = Handle()
        if not self.sdk.API_Login(self.ip.encode(), self.port, ctypes.byref(handle)):
            raise RuntimeError('Cannot connect to the controller for MoveL planning')
        try:
            yield handle
        finally:
            self.sdk.API_Logout(ctypes.byref(handle))

    def line(self, start, target):
        """Sample the SDK TCP translation and orientation interpolation on one IK branch."""
        with self.connection() as handle:
            ends = []
            for q in (start, target):
                pose = Vector()
                if not self.sdk.API_ForwardKin(handle, ctypes.byref(Vector(*q)), ctypes.byref(pose)):
                    raise ValueError('Controller forward kinematics failed')
                ends.append(np.array(pose))
            first, final = ends
            if not np.isfinite(ends).all():
                raise ValueError('Controller returned a nonfinite TCP pose')
            translation = final[:3] - first[:3]
            distance = np.linalg.norm(translation)
            if distance < .005:
                raise ValueError('Native MoveL needs at least 5 mm of translation')
            initial, end = Rotation.from_euler('xyz', [first[3:], final[3:]])
            rotation = (initial.inv() * end).as_rotvec()
            count = max(4, int(np.ceil(max(distance / .006, np.linalg.norm(rotation) / .025,
                                           np.max(abs(target - start)) / .018))))
            path = [np.asarray(start)]
            for fraction in np.linspace(0., 1., count + 1)[1:]:
                xyz = first[:3] + fraction * translation
                angles = (initial * Rotation.from_rotvec(fraction * rotation)).as_euler('xyz')
                pose = Vector(*xyz, *angles)
                previous = Vector(*path[-1])
                joints = Vector()
                if not self.sdk.API_InverseKin(handle, ctypes.byref(pose), ctypes.byref(previous),
                                               ctypes.byref(joints)):
                    raise ValueError('Controller has no IK along the native MoveL line')
                measured = np.array(joints)
                if not np.isfinite(measured).all() or np.max(abs(measured - path[-1])) > .06:
                    raise ValueError('Controller IK jumped between MoveL waypoints')
                path.append(measured)
        if np.max(abs(path[-1] - target)) > .012:
            raise ValueError('Controller MoveL reaches a different endpoint joint branch')
        return np.array(path)

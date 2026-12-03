"""Compare a recorded base-Z stroke with one native IIMT SDK MoveL."""

import argparse
from collections import deque
from contextlib import contextmanager
import csv
import ctypes as c
import json
import math
from pathlib import Path
import threading
import time


SDK_PATH = Path(__file__).resolve().parents[1] / 'src/iimt_ros2_driver/lib/lib64/libiimtcl.so'
Vector = c.c_double * 6
VectorPtr = c.POINTER(Vector)
Handle = c.c_long
STANDBY = 4
AUTORUN = 12
SAMPLE_PERIOD = 0.008


class MovelParam(c.Structure):
    # These fields have the same offsets in the packed vendor header on Linux x86-64.
    _fields_ = [('p', Vector), ('v', c.c_float), ('tool_v', c.c_float),
                ('tool_a', c.c_float), ('r', c.c_float)]


@contextmanager
def sdk_connection(ip, port):
    sdk = c.CDLL(str(SDK_PATH))
    signatures = {
        'API_Login': [c.c_char_p, c.c_int, c.POINTER(Handle)],
        'API_Logout': [c.POINTER(Handle)],
        'API_GetRobotStatus': [Handle, c.POINTER(c.c_int)],
        'API_GetRunSpeed': [Handle, c.POINTER(c.c_int)],
        'API_GetRobotJointRad': [Handle, VectorPtr],
        'API_GetRobotTcpPosition': [Handle, VectorPtr],
        'API_ForwardKin': [Handle, VectorPtr, VectorPtr],
        'API_InverseKin': [Handle, VectorPtr, VectorPtr, VectorPtr],
        'API_Movel': [Handle, c.POINTER(MovelParam), c.c_bool, c.c_int],
        'API_Stop': [Handle],
    }
    for name, signature in signatures.items():
        function = getattr(sdk, name)
        function.argtypes = signature
        function.restype = c.c_int
    handle = Handle()
    if not sdk.API_Login(ip.encode(), port, c.byref(handle)):
        raise RuntimeError(f'SDK login failed at {ip}:{port}')
    try:
        yield sdk, handle
    finally:
        sdk.API_Logout(c.byref(handle))


def read(sdk, handle, name, output, *inputs):
    if not getattr(sdk, name)(handle, *inputs, c.byref(output)):
        raise RuntimeError(f'{name} failed')
    if isinstance(output, Vector):
        if not all(math.isfinite(value) for value in output):
            raise RuntimeError(f'{name} returned a nonfinite value')
        return list(output)
    return output.value


def make_plan(sdk, handle, reference):
    rows = json.loads(reference.read_text())['joints']
    joints = read(sdk, handle, 'API_GetRobotJointRad', Vector())
    current = read(sdk, handle, 'API_GetRobotTcpPosition', Vector())
    high, low = [read(sdk, handle, 'API_ForwardKin', Vector(), c.byref(Vector(*row[1:])))
                 for row in (rows[0], rows[-1])]
    stroke = high[2] - low[2]
    if not .20 <= stroke <= .35 or math.dist(high[:2], low[:2]) > .003:
        raise RuntimeError('Expected a recorded 200–350 mm base-Z downstroke')
    if (math.dist(current[:2], high[:2]) > .003 or math.dist(current[3:], high[3:]) > .03
            or not low[2] - .002 <= current[2] <= high[2] + .002):
        raise RuntimeError(f'Current TCP is outside the recorded stroke corridor: {current}')

    top, bottom = current.copy(), current.copy()
    top[2], bottom[2] = high[2], low[2]
    for target, row in ((top, rows[0]), (bottom, rows[-1])):
        solution = read(sdk, handle, 'API_InverseKin', Vector(),
                        c.byref(Vector(*target)), c.byref(Vector(*joints)))
        if max(abs(expected - actual) for expected, actual in zip(row[1:], solution)) > .10:
            raise RuntimeError(f'Target IK differs from the recorded joint configuration: {solution}')
    return current, top, bottom


def capture_imu(path, ready, stop, errors):
    try:
        from pyzed import sl

        camera = sl.Camera()
        options = sl.InitParameters(camera_resolution=sl.RESOLUTION.HD720, camera_fps=15,
                                    depth_mode=sl.DEPTH_MODE.NONE, coordinate_units=sl.UNIT.METER)
        options.camera_disable_self_calib = True
        result = camera.open(options)
        if result != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f'Cannot open wrist ZED: {result}')
        try:
            data = sl.SensorsData()
            last_stamp, count = 0, 0
            with path.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['sensor_epoch_ns', 'receipt_epoch_ns', 'ax', 'ay', 'az', 'gx', 'gy', 'gz'])
                while not stop.is_set():
                    result = camera.get_sensors_data(data, sl.TIME_REFERENCE.CURRENT)
                    received = time.time_ns()
                    if result == sl.ERROR_CODE.SUCCESS:
                        imu = data.get_imu_data()
                        stamp = imu.timestamp.get_nanoseconds()
                        if imu.is_available and stamp > last_stamp:
                            writer.writerow([stamp, received, *imu.get_linear_acceleration(), *imu.get_angular_velocity()])
                            last_stamp = stamp
                            count += 1
                            if count == 30:
                                ready.set()
                    stop.wait(.001)
        finally:
            camera.close()
    except Exception as error:
        errors.append(error)
        ready.set()


def sample(sdk, handle, writer, phase, until):
    next_sample = time.monotonic()
    while next_sample < until:
        time.sleep(max(0., next_sample - time.monotonic()))
        timestamp = time.time_ns()
        xyzr = read(sdk, handle, 'API_GetRobotTcpPosition', Vector())
        joints = read(sdk, handle, 'API_GetRobotJointRad', Vector())
        writer.writerow([timestamp, phase, *xyzr, *joints])
        yield next_sample, xyzr
        next_sample = max(next_sample + SAMPLE_PERIOD, time.monotonic())


def move(sdk, handle, target, speed, accel, writer, phase, initial_xyzr, initial_status, timeout):
    status = read(sdk, handle, 'API_GetRobotStatus', c.c_int())
    if status != initial_status:
        raise RuntimeError(f'Robot status changed before {phase}: {initial_status} → {status}')
    actual = read(sdk, handle, 'API_GetRobotTcpPosition', Vector())
    if math.dist(initial_xyzr[:3], actual[:3]) > .002 or math.dist(initial_xyzr[3:], actual[3:]) > .02:
        raise RuntimeError(f'TCP changed since preflight for {phase}: {actual}')
    print(f'{phase}: Z {actual[2] * 1000:.2f} → {target[2] * 1000:.2f} mm, '
          f'target {speed:g} mm/s, acceleration {accel:g} mm/s²', flush=True)
    params = MovelParam(Vector(*target), 100., speed, accel, 0.)
    command_ns = time.time_ns()
    recent = deque()
    try:
        if not sdk.API_Movel(handle, c.byref(params), False, 0):
            raise RuntimeError('API_Movel did not acknowledge the command')
        for now, pose in sample(sdk, handle, writer, phase, time.monotonic() + timeout):
            recent.append((now, pose[2]))
            while recent[0][0] < now - .24:
                recent.popleft()
            if (math.dist(pose[:3], target[:3]) <= .001 and now - recent[0][0] >= .20
                    and max(z for _, z in recent) - min(z for _, z in recent) <= .00025):
                final_status = read(sdk, handle, 'API_GetRobotStatus', c.c_int())
                return {'command_ns': command_ns, 'settled_ns': time.time_ns(),
                        'final_tcp_m_rad': pose, 'final_robot_status': final_status,
                        'endpoint_error_mm': math.dist(pose[:3], target[:3]) * 1000}
        raise RuntimeError(f'MoveL did not settle at the target within {timeout:g} s')
    except BaseException:
        if not sdk.API_Stop(handle):
            print('SDK stop request failed', flush=True)
        raise


def run(sdk, handle, args):
    current, top, bottom = make_plan(sdk, handle, args.reference)
    status = read(sdk, handle, 'API_GetRobotStatus', c.c_int())
    override = read(sdk, handle, 'API_GetRunSpeed', c.c_int())
    print(f'SDK TCP (m/rad) {current}, status {status}, speed override {override}%')
    print(f'Reference Z {top[2] * 1000:.2f} → {bottom[2] * 1000:.2f} mm', flush=True)
    if not args.move:
        return
    if status != STANDBY:
        raise RuntimeError('The arm must be in standby before the test')

    args.output.mkdir(parents=True, exist_ok=False)
    stop, ready = threading.Event(), threading.Event()
    errors = []
    camera = threading.Thread(target=capture_imu, args=(args.output / 'imu.csv', ready, stop, errors), daemon=True)
    camera.start()
    try:
        if not ready.wait(10.) or errors:
            raise RuntimeError(f'Wrist IMU unavailable: {errors[0] if errors else "timed out"}')
        with (args.output / 'motion.csv').open('w', newline='', buffering=1) as stream:
            writer = csv.writer(stream)
            writer.writerow(['epoch_ns', 'phase', 'x', 'y', 'z', 'rx', 'ry', 'rz',
                             'q1', 'q2', 'q3', 'q4', 'q5', 'q6'])
            if abs(current[2] - top[2]) > .001:
                setup = move(sdk, handle, top, 60., 250., writer, 'reposition', current, status, 9.)
                status = setup['final_robot_status']
            for _ in sample(sdk, handle, writer, 'baseline', time.monotonic() + .75):
                pass
            if errors:
                raise RuntimeError(f'Wrist IMU capture failed: {errors[0]}')
            result = move(sdk, handle, bottom, args.speed, args.accel, writer, 'benchmark', top, status, 12.)
            for _ in sample(sdk, handle, writer, 'settled', time.monotonic() + .4):
                pass
        metadata = {**result, 'start_tcp_m_rad': top, 'target_tcp_m_rad': bottom,
                    'tool_v_mm_s': args.speed, 'tool_a_mm_s2': args.accel, 'speed_override_pct': override}
        (args.output / 'result.json').write_text(json.dumps(metadata, indent=2) + '\n')
        print(f'Endpoint error {result["endpoint_error_mm"]:.2f} mm. Capture saved to {args.output}', flush=True)
        # Native MoveL can leave the controller in autorun after the arm has settled.
        if result['final_robot_status'] == AUTORUN:
            if not sdk.API_Stop(handle):
                raise RuntimeError('Could not exit autorun after the completed test')
            if read(sdk, handle, 'API_GetRobotStatus', c.c_int()) != STANDBY:
                raise RuntimeError('Expected standby after ending the completed test')
    finally:
        stop.set()
        camera.join(timeout=3.)
    if errors:
        raise RuntimeError(f'Wrist IMU capture failed: {errors[0]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True, type=Path, help='JSON capture with timestamped joint rows')
    parser.add_argument('--ip', default='192.168.50.95')
    parser.add_argument('--port', type=int, default=29999)
    parser.add_argument('--move', action='store_true', help='Reposition to the top, then run one downstroke')
    parser.add_argument('--output', type=Path, help='New directory for capture files')
    parser.add_argument('--speed', type=float, default=200., help='Target TCP speed in mm/s')
    parser.add_argument('--accel', type=float, default=1000., help='Target TCP acceleration in mm/s²')
    args = parser.parse_args()
    if args.move and args.output is None:
        parser.error('--move requires --output')
    if not (0 < args.speed <= 200. and 0 < args.accel <= 1500.):
        parser.error('This probe accepts up to 200 mm/s and 1500 mm/s²')
    try:
        with sdk_connection(args.ip, args.port) as (sdk, handle):
            run(sdk, handle, args)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()

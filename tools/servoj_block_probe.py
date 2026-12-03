"""Stream a recorded CI-05 Z stroke as acceleration-limited ServoJ blocks."""

import argparse
import csv
import ctypes as c
import json
import math
from pathlib import Path
import threading
import time

import numpy as np
from scipy.optimize import linprog

from movel_probe import (AUTORUN, Handle, STANDBY, Vector, capture_imu, make_plan,
                         move, read, sample, sdk_connection)


BLOCK_SECONDS = .250
CRUISE_MM_S = 200.


class ServojParam(c.Structure):
    _fields_ = [('q', Vector), ('a', c.c_float), ('v', c.c_float), ('t', c.c_float),
                ('lookahead_time', c.c_float), ('gain', c.c_float)]


def block_speeds(distance_mm, count, initial_speed=0., cruise_blocks=2):
    # Minimize the largest velocity step, including the transitions from and to rest.
    differences = np.diff(np.pad(np.eye(count), ((1, 1), (0, 0))), axis=0)
    inequalities = np.column_stack((np.concatenate((differences, -differences)),
                                    -np.ones(2 * (count + 1))))
    change_limits = np.zeros(2 * (count + 1))
    change_limits[0], change_limits[count + 1] = initial_speed, -initial_speed
    limits = [(0., CRUISE_MM_S)] * count
    cruise_start = (count - cruise_blocks) // 2
    limits[cruise_start:cruise_start + cruise_blocks] = [(CRUISE_MM_S, CRUISE_MM_S)] * cruise_blocks
    solution = linprog([0.] * count + [1.], A_ub=inequalities, b_ub=change_limits,
                       A_eq=[[BLOCK_SECONDS] * count + [0.]], b_eq=[distance_mm],
                       bounds=[*limits, (0., None)], method='highs')
    if not solution.success:
        raise RuntimeError(f'Cannot retime the stroke: {solution.message}')
    return solution.x[:-1]


def joint_targets(sdk, handle, start, speeds, seed):
    depths = start[2] - np.cumsum(speeds) * BLOCK_SECONDS / 1000.
    result = []
    for z in depths:
        pose = start.copy()
        pose[2] = z
        joints = read(sdk, handle, 'API_InverseKin', Vector(), c.byref(Vector(*pose)),
                      c.byref(Vector(*seed)))
        if max(abs(a - b) for a, b in zip(joints, seed)) > .30:
            raise RuntimeError('Adjacent ServoJ targets differ by more than 0.30 rad')
        result.append((pose, joints))
        seed = joints
    return result


def stream(sdk, state_handle, servo_handle, blocks, speeds, retarget_mm, writer, events):
    send = sdk.API_Servoj
    send.argtypes = [Handle, c.POINTER(ServojParam)]
    send.restype = c.c_int

    def queue(index, observed_z):
        target, joints = blocks[index]
        command = ServojParam(Vector(*joints), 7., 3., .008, .012, 0.)
        stamp = time.time_ns()
        if not send(servo_handle, c.byref(command)):
            raise RuntimeError(f'API_Servoj rejected block {index}')
        events.writerow([stamp, index, target[2], observed_z, *joints])
        return stamp

    initial, _ = blocks[0]
    current = read(sdk, state_handle, 'API_GetRobotTcpPosition', Vector())
    if (math.dist(current[:3], initial[:3]) > .001
            or read(sdk, state_handle, 'API_GetRobotStatus', c.c_int()) != STANDBY):
        raise RuntimeError('Expected the arm in standby at the upper endpoint before ServoJ')
    # Send the measured starting joints first to establish the interpolation anchor.
    actual_joints = read(sdk, state_handle, 'API_GetRobotJointRad', Vector())
    blocks[0] = (initial, actual_joints)
    queue(0, current[2])
    for _ in sample(sdk, state_handle, writer, 'baseline', time.monotonic() + .75):
        pass
    command_ns = queue(1, current[2])
    latest = 1
    deadline = time.monotonic() + max(6., len(blocks) * .5)
    last_send = time.monotonic()
    final_since = None
    final = blocks[-1][0]
    retarget = None
    retarget_block = len(speeds) // 2
    for now, pose in sample(sdk, state_handle, writer, 'benchmark', deadline):
        if latest < len(blocks) - 1:
            start_z, end_z = (blocks[index][0][2] for index in (latest - 1, latest))
            # Queue one target after the active block has started and before it completes.
            if pose[2] <= start_z + .35 * (end_z - start_z):
                if retarget_mm and latest == retarget_block:
                    received_ns = time.time_ns()
                    start, seed = blocks[latest]
                    revised_z = final[2] + retarget_mm / 1000.
                    tail = block_speeds((start[2] - revised_z) * 1000., len(speeds) - latest,
                                        initial_speed=speeds[latest - 1], cruise_blocks=0)
                    blocks[latest + 1:] = joint_targets(sdk, state_handle, start, tail, seed)
                    speeds[latest:] = tail
                    final = blocks[-1][0]
                    retarget = {'received_ns': received_ns, 'active_block': latest,
                                'measured_z_m': pose[2], 'new_target_z_m': revised_z}
                latest += 1
                sent_ns = queue(latest, pose[2])
                if retarget and latest == retarget['active_block'] + 1:
                    retarget['first_revised_send_ns'] = sent_ns
                    print(f'Revised endpoint {retarget_mm:g} mm earlier during block {latest - 1}', flush=True)
                last_send = now
            elif now - last_send > .65:
                raise RuntimeError(f'No measured progress on ServoJ block {latest}')
        elif math.dist(pose[:3], final[:3]) <= .001:
            if final_since is None:
                final_since = now
            elif now - final_since >= .30:
                return {'command_ns': command_ns, 'settled_ns': time.time_ns(),
                        'final_tcp_m_rad': pose, 'target_tcp_m_rad': final,
                        'retarget': retarget,
                        'endpoint_error_mm': math.dist(pose[:3], final[:3]) * 1000}
        else:
            final_since = None
    raise RuntimeError('ServoJ stream did not reach the lower endpoint')


def run(sdk, handle, args):
    current, top, bottom = make_plan(sdk, handle, args.reference)
    speeds = block_speeds((top[2] - bottom[2]) * 1000., args.blocks)
    print(f'SDK Z {top[2] * 1000:.2f} → {bottom[2] * 1000:.2f} mm. '
          f'Block speeds (mm/s) {speeds.round(1).tolist()}', flush=True)
    if not args.move:
        return
    if read(sdk, handle, 'API_GetRobotStatus', c.c_int()) != STANDBY:
        raise RuntimeError('The arm must be in standby before the test')

    args.output.mkdir(parents=True, exist_ok=False)
    stop, ready = threading.Event(), threading.Event()
    errors = []
    camera = threading.Thread(target=capture_imu, args=(args.output / 'imu.csv', ready, stop, errors), daemon=True)
    camera.start()
    try:
        if not ready.wait(10.) or errors:
            raise RuntimeError(f'Wrist IMU unavailable: {errors[0] if errors else "timed out"}')
        with ((args.output / 'motion.csv').open('w', newline='', buffering=1) as feedback,
              (args.output / 'blocks.csv').open('w', newline='', buffering=1) as commands):
            writer, events = csv.writer(feedback), csv.writer(commands)
            writer.writerow(['epoch_ns', 'phase', 'x', 'y', 'z', 'rx', 'ry', 'rz',
                             'q1', 'q2', 'q3', 'q4', 'q5', 'q6'])
            events.writerow(['epoch_ns', 'block', 'target_z', 'measured_z', 'q1', 'q2', 'q3', 'q4', 'q5', 'q6'])
            if abs(current[2] - top[2]) > .001:
                setup = move(sdk, handle, top, 60., 250., writer, 'reposition', current, STANDBY, 12.)
                if setup['final_robot_status'] == AUTORUN and not sdk.API_Stop(handle):
                    raise RuntimeError('Could not exit native MoveL after repositioning')
            seed = read(sdk, handle, 'API_GetRobotJointRad', Vector())
            blocks = [(top, seed), *joint_targets(sdk, handle, top, speeds, seed)]
            if errors:
                raise RuntimeError(f'Wrist IMU capture failed: {errors[0]}')
            with sdk_connection(args.ip, args.port) as (servo_sdk, servo_handle):
                try:
                    result = stream(servo_sdk, handle, servo_handle, blocks, speeds, args.retarget_mm, writer, events)
                    for _ in sample(sdk, handle, writer, 'settled', time.monotonic() + .4):
                        pass
                except BaseException:
                    if not sdk.API_Stop(handle):
                        print('SDK stop failed while ending the ServoJ test', flush=True)
                    raise
                if not sdk.API_Stop(handle):
                    raise RuntimeError('SDK stop failed while ending the ServoJ test')
        (args.output / 'result.json').write_text(json.dumps({**result, 'block_speed_mm_s': speeds.tolist()},
                                                            indent=2) + '\n')
        print(f'Endpoint error {result["endpoint_error_mm"]:.2f} mm. Capture saved to {args.output}', flush=True)
    finally:
        stop.set()
        camera.join(timeout=3.)
    if errors:
        raise RuntimeError(f'Wrist IMU capture failed: {errors[0]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True, type=Path, help='Matched trajectory JSON from the reference run')
    parser.add_argument('--ip', default='192.168.50.95')
    parser.add_argument('--port', type=int, default=29999)
    parser.add_argument('--blocks', type=int, choices=(8, 10), default=8)
    parser.add_argument('--retarget-mm', type=float, default=0., help='Stop this much earlier after an in-flight goal update')
    parser.add_argument('--move', action='store_true', help='Reposition to the top, then run one downstroke')
    parser.add_argument('--output', type=Path, help='New directory for capture files')
    args = parser.parse_args()
    if args.move and args.output is None:
        parser.error('--move requires --output')
    if not 0. <= args.retarget_mm <= 40.:
        parser.error('--retarget-mm must be between 0 and 40 mm')
    try:
        with sdk_connection(args.ip, args.port) as (sdk, handle):
            run(sdk, handle, args)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()

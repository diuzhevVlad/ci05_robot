import numpy as np
from moveit_msgs.msg import DisplayTrajectory, RobotTrajectory
from scipy.interpolate import BPoly
from scipy.spatial.transform import Rotation

from ci05_pick_place.node import joint_trajectory, run_node
from ci05_pick_place.planning import AUXILIARY_PLAYBACK_RATE, JOINTS, JOINT_SPEED, TCP_SPEED, scale_timing


def test_motion(node, motion):
    model = node.planner
    z = model.workspace.get('table_z')
    if z is None:
        raise ValueError('Teach the table first: reset_cube --teach')
    js = node.sample('/joint_states')
    measured = dict(zip(js.name, js.position))
    q = np.array([measured[n] for n in JOINTS])
    opening = measured['gripper_joint']
    start = model.frames(q, opening)[0]['gripper_tcp']
    offset = np.array([0., 0., .010])
    prompt = 'Lift 10 mm'
    if motion == 'PTP':
        sign = 1 if model.table_center[1] >= start[1, 3] else -1
        offset = np.array([0., sign * .020, 0.])
        prompt = f'PTP {20 * sign:+d} mm Y'
    knots, knot_times = model.motion(motion, q, start[:3, 3] + offset, start[:3, :3], z, opening)
    path, times, v, a = model.cartesian_trajectory(knots, JOINT_SPEED, TCP_SPEED, z, opening, knot_times)
    curve = BPoly.from_derivatives(times, np.stack((path, v, a), axis=1))
    final_xyz = model.frames(path[-1])[0]['gripper_tcp'][:3, 3]
    if np.linalg.norm(final_xyz - start[:3, 3] - offset) > .0005:
        raise ValueError('Unexpected motion endpoint')
    for joints in curve(np.linspace(0., times[-1], int(np.ceil(times[-1] / .04)) + 1)):
        pose = model.frames(joints, opening)[0]['gripper_tcp']
        delta = pose[:3, 3] - start[:3, 3]
        nearest = offset * np.clip(delta @ offset / (offset @ offset), 0., 1.)
        if (np.linalg.norm(delta - nearest) > .0005
                or Rotation.from_matrix(pose[:3, :3] @ start[:3, :3].T).magnitude() > .003):
            raise ValueError('Unexpected motion path')
    path, times, v, a = scale_timing((path, times, v, a), AUXILIARY_PLAYBACK_RATE)
    trajectory = joint_trajectory(path, times, v, a)
    node.display.publish(DisplayTrajectory(trajectory_start=model.state(q, opening),
                         trajectory=[RobotTrajectory(joint_trajectory=trajectory)]))
    node.confirm(prompt)
    js = node.sample('/joint_states')
    if abs(js.position[js.name.index('gripper_joint')] - opening) > .01:
        raise ValueError('Gripper moved')
    arrived = node.send_trajectory(path, times, v, a)
    js = node.sample('/joint_states', after=arrived)
    actual = model.frames([js.position[js.name.index(n)] for n in JOINTS])[0]['gripper_tcp'][:3, 3]
    print(f'Measured TCP displacement (mm): {np.round((actual - start[:3, 3]) * 1000, 1)}')


def run_test(motion):
    run_node(lambda node: test_motion(node, motion), False, 'pilz_test_motion', planned=True)

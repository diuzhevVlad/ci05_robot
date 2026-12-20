"""Collect expert corrections after two supervised, bounded SmolVLA approaches."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import shutil
import time

from geometry_msgs.msg import PointStamped
import numpy as np
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from ci05_pick_place.episode import at
from ci05_pick_place.eval_smolvla import (
    CHECKPOINT,
    Deadline,
    TrialProvider,
    check_workspace,
    prepare,
    require_open,
    rgb_only,
    settled,
    snapshot,
    write_json,
)
from ci05_pick_place.node import run_node
from ci05_pick_place.random_start import random_start
from ci05_pick_place.recording import record_episode, recording_path
from ci05_pick_place.servo_motion import ServoMotion
from ci05_pick_place.servol_expert import (
    pick_cube,
    place_cube,
    inspect_placement,
    target_in_view,
    retreat_approach,
)
from ci05_pick_place.servol_safety import components
from ci05_pick_place.table_camera import DEPTH, RGB
from ci05_pick_place.views import camera_model
from ci05_pick_place.vla_provider import Predictor


class Takeover(Exception):
    pass


def gate(action, origins, table, goal, carry):
    v = np.asarray(action, dtype=float)
    if v.shape != (7,) or not np.isfinite(v).all() or v[6] not in (0, 1):
        raise ValueError('Bad policy output')
    if np.linalg.norm(v[:3]) > 0.020 or np.linalg.norm(v[3:6]) > 0.10:
        raise Takeover('step_limit')
    if bool(v[6]) != carry:
        raise Takeover('jaw_vote')
    for origin, basis in origins:
        end = origin + basis.apply(v[:3])
        for p in (origin, end):
            h = table.distance(p)
            if h < (0.120 if carry else 0.135):
                raise Takeover('final_approach')
            if h < 0.205 and np.linalg.norm(p[:2] - goal[:2]) > 0.112:
                raise Takeover('lateral_error')
            if h > 0.63:
                raise Takeover('high')


class Bounded(TrialProvider):
    reference = None

    def accepted(self, msg):
        super().accepted(msg)
        if msg.header.frame_id == "base_link":
            self.reference = components(msg.pose)

    def command_jaws(self, target, now):
        # There is no gripper publication from either policy phase.
        return

    def collect(self):
        if self.future is None or not self.future.done():
            return
        action = self.future.result()
        origins = [self.motion.feedback()]
        if self.reference is not None:
            origins.append(self.reference)
        self.motion.ready()
        try:
            gate(action, origins, self.motion.table, self.goal, self.carry)
        except Takeover:
            self.report['handoff_vote'] = action
            raise
        super().collect()


def segment(m, predictor, info, carry):
    n = m.node
    goal = np.array(info['target' if carry else 'start_cube'])
    expected = 'holding' if carry else 'open'
    if settled(n) != expected:
        raise RuntimeError('Unexpected jaws')
    m.ready()
    tag = 'dagger_policy_resume' if carry else 'dagger_policy'
    r = info[tag] = dict(
        local_only=True,
        start_cube=info['start_cube'],
        target=info['target'],
        predictions=[],
        acks=0,
        jaw_commands=[],
        grasp_confirmed=carry,
    )
    print(tag, 'starting', flush=True)
    with rgb_only(n):
        n.sample(RGB, n.get_clock().now().nanoseconds * 1e-9)
        started = time.monotonic()
        limit = started + (11 if carry else 14)
        v = Bounded(m, predictor, limit, r)
        v.goal = goal
        v.carry = carry
        n.event(tag + '_start')
        try:
            with SingleThreadedExecutor() as ex:
                ex.add_node(v)
                while True:
                    now = time.monotonic()
                    if now >= limit:
                        raise Takeover('budget')
                    m.ready()
                    pt, rot = m.feedback()
                    if m.table.distance(pt) < (0.120 if carry else 0.135):
                        raise Takeover('measured_height')
                    if not r['acks'] and now - started > 4:
                        raise RuntimeError('No accepted steps')
                    if r['acks'] and n.get_clock().now().nanoseconds - v.last_accepted_stamp > 800000000:
                        raise Takeover('stream_gap')
                    ex.spin_once(timeout_sec=0.015)
        except (Takeover, Deadline) as stop:
            r['reason'] = str(stop) or type(stop).__name__
        finally:
            n.event(tag + '_end')
            v.pool.shutdown(wait=False, cancel_futures=True)
            v.destroy_node()
        m.wait_idle(n.get_clock().now().nanoseconds)
        m.last_sent = None
        if v.future is not None and not v.future.cancelled():
            v.future.result(timeout=3.0)
        if settled(n) != expected:
            raise RuntimeError('Jaws changed')
        if not any(a.get('accepted') for a in r['predictions']):
            raise RuntimeError('No model action before takeover')
    n.sample(DEPTH, n.get_clock().now().nanoseconds * 1e-9)
    m.ready()
    p, axes = m.feedback()
    h = m.table.distance(p)
    if h < 0.096 or h > 0.64:
        raise RuntimeError('Unexpected handoff height')
    if -axes.apply([0.0, 0.0, 1.0]) @ m.table.normal < 0.88:
        raise RuntimeError('Unexpected handoff tilt')
    r.update(height_mm=float(h * 1000), xy_mm=float(np.linalg.norm(p[:2] - goal[:2]) * 1000), tcp=p.tolist())
    print(tag, r['reason'], len(r['predictions']), round(r['height_mm']), round(r['xy_mm']), flush=True)
    n.event('takeover_' + tag + ' ' + r['reason'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--execute', action='store_true', required=True)
    ap.add_argument('--start', type=int, required=True)
    ap.add_argument('--target', type=float, nargs=2, required=True)
    ap.add_argument('--anchors', type=json.loads, required=True)
    ap.add_argument('--return-view', action='store_true')
    ap.add_argument("--run-dir", type=Path, default=CHECKPOINT)
    ap.add_argument("--output", type=Path, default=Path("recordings_dagger"))
    args = ap.parse_args()
    anchors = args.anchors
    if (
        not isinstance(anchors, list)
        or not anchors
        or any(a is not None and (np.shape(a) != (2,) or not np.isfinite(a).all()) for a in anchors)
    ):
        ap.error("Expected a JSON list of base-frame XY pairs or null to skip reset")
    if not np.isfinite(args.target).all():
        ap.error("Target must be finite")
    here = args.output / "metadata"
    here.mkdir(parents=True, exist_ok=True)

    def task(n):
        n.timed_turns = True
        for topic in (RGB, DEPTH):
            n.subscribe(Image, topic, qos_profile_sensor_data)
        n.subscribe(PointStamped, '/ci05_vision/target_center', 1)
        m = ServoMotion(n, ((2.5, 0.0, 0.05),) * 2)
        m.start()
        camera_model(n)

        def idle():
            m.wait_idle(n.get_clock().now().nanoseconds)
            require_open(n)
            m.last_sent = None

        for j, anchor in enumerate(args.anchors):
            idx = args.start + j
            path = recording_path(args.output / f'episode_{idx}')
            if shutil.disk_usage(args.output).free < 1_900_000_000:
                raise RuntimeError('Local space low')
            check_workspace(m)
            idle()
            print('Prepare', idx, anchor, flush=True)
            q, cube, yaw, target = prepare(
                m, dict(trial=1, skip_reset=anchor is None), [] if anchor is None else [anchor]
            )
            idle()
            if np.linalg.norm(np.array(args.target) - target[:2]) > 0.035 or yaw is None:
                raise ValueError('Check layout')
            point, axes = m.feedback()
            start = at(point, axes.as_matrix())
            info = dict(
                episode=idx,
                start_cube=cube.tolist(),
                yaw=yaw,
                target=target.tolist(),
                q=q.tolist(),
                run=str(args.run_dir),
            )
            log = here / (path.name + '.json')
            write_json(log, info)
            snapshot(n, here / (path.name + '_start.jpg'), {})
            try:
                with record_episode(n, path, servol=True, dagger=True):
                    n.bag.start_servo()
                    n.event('dagger')
                    n.event('dagger_survey ' + json.dumps(info))
                    segment(m, predictor, info, False)
                    require_open(n)
                    n.event('dagger_grasp_start')
                    pt, rot, held, tool_axis, offset = pick_cube(m, start, cube, yaw)
                    retreat, clearance = retreat_approach(m, start, pt, rot, held)
                    since = n.get_clock().now().nanoseconds * 1e-9

                    def visible(actual):
                        if clearance(actual) > 0.070 and m.table.distance(actual[0]) > 0.205:
                            return target_in_view(n, target, since)
                        return None

                    m.drive_until_seen('Expert lift to a clear view', retreat, visible)
                    n.event('dagger_grasp_end')
                    m.wait_idle(n.get_clock().now().nanoseconds)
                    m.last_sent = None
                    n.holding()
                    segment(m, predictor, info, True)
                    n.holding()
                    n.event('dagger_place_start')
                    n.event('target_visible')
                    place_cube(m, target, tool_axis, offset)
                    n.event('dagger_place_end')
                    inspect_placement(m, target)
                    info['inspection'] = n.bag.result
                idle()
                snapshot(n, here / (path.name + '_finish.jpg'), {})
                if info['inspection'] != 'success':
                    raise RuntimeError('Check placement')
                print('Verified', idx, flush=True)
                write_json(log, info)
                if j == len(args.anchors) - 1 and args.return_view:
                    random_start(n, return_joints=q)
                    idle()
                    if np.max(abs(n.joints() - q)) > 0.015:
                        raise RuntimeError('Return unconfirmed')
                    snapshot(n, here / (path.name + '_raised.jpg'), {})
            finally:
                write_json(log, info)
            print('Complete', idx, flush=True)

    model = Path('smolvla_ci05').resolve()
    with closing(Predictor(model / 'policy-python', model, args.run_dir.resolve())) as predictor:
        run_node(task, True, 'partial_smolvla', planned=True, native_only=True)


if __name__ == '__main__':
    main()

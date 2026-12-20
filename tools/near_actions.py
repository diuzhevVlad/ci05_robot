"""Select actual near-grasp and near-release expert windows for export_dataset.py write.

Read exported ServoL episodes and original 640 x 360 PNG staging files.
No ROS nodes, hardware commands, relabeling, interpolation or gap filling.
"""
import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from ci05_manipulator.model import installed_model
from ci05_pick_place.planning import Planner
from ci05_pick_place.export import messages
from ci05_pick_place.surface import Surface


def extract(staged, reference, output, bags):
    planner = Planner(ET.tostring(installed_model(package_uris=True)[0]))
    seen = set()
    summary = []
    output.mkdir(parents=True, exist_ok=True)
    for path in sorted(staged.glob('*/servol/episode_*.npz')):
        split = path.parents[1].name
        if split not in ('train', 'heldout'):
            continue
        if path.name in seen:
            raise ValueError(f'Overlapping split at {path.name}')
        seen.add(path.name)
        folder = reference / path.stem
        if folder.is_dir():
            result = json.loads((folder / 'episode.json').read_text())['result']
            source = folder / 'steps.npz'
        else:
            # Older collections stored the result alongside the arrays.
            result = None
            source = reference / path.name
        with np.load(source) as raw:
            if (result if result is not None else str(raw['result'])) != 'success':
                continue
            labels = raw['action']
            transitions = np.flatnonzero(np.diff(labels[:, 6])) + 1
            if len(transitions) != 2 or not np.array_equal(labels[transitions, 6], [1., 0.]):
                raise ValueError(f'Unexpected jaw transitions in {path.name}')
            mask = raw['action_valid'] & raw['valid'] & raw['joint_valid']
            joints = raw['joint_position']
            opening = raw['gripper_position'][:, 0]
            jaw_fresh = raw['gripper_valid']
            times = raw['time_ns']
        calibration = next(messages(bags/path.stem, ['/pick_place/calibration']))[1]
        table = Surface.from_workspace(json.loads(calibration.data)['workspace'])
        with np.load(path) as src:
            rows, bounds = src['rows'], src['bounds']
            if not np.array_equal(np.flatnonzero(mask), rows):
                raise ValueError(f'Row mismatch in {path.name}')
            np.testing.assert_allclose(src['actions'], labels[rows], atol=1e-6)
            np.testing.assert_allclose(src['state'][:, :6], joints[rows], atol=1e-6)
            lookup, offsets, png = src['lookup'], src['offsets'], src['png']
            for name, event in zip(('grasp', 'release'), transitions):
                # Include approach corrections and eight rows including the switch.
                i = np.flatnonzero((rows >= event-20) & (rows < event+8))
                if not i.size:
                    raise ValueError(f'No valid samples for {name} in {path.name}')
                retained = rows[i]
                cuts = bounds[(bounds > i[0]) & (bounds <= i[-1])] - i[0]
                for clip in np.split(retained, cuts):
                    if np.any(np.diff(times[clip]) != 100_000_000):
                        raise ValueError('Non-contiguous clip')
                frames, local = np.unique(lookup[i], return_inverse=True)
                payload = [png[offsets[k]:offsets[k+1]] for k in frames]
                for image in payload:
                    if cv2.imdecode(image, cv2.IMREAD_COLOR).shape != (360, 640, 3):
                        raise ValueError(f'Unexpected RGB dimensions in {path}')
                folder = output/split/name
                folder.mkdir(parents=True, exist_ok=True)
                dest = folder/path.name
                if dest.exists():
                    raise FileExistsError(dest)
                np.savez(dest, state=src['state'][i], actions=src['actions'][i],
                         bounds=cuts, rows=retained, lookup=local, png=np.concatenate(payload),
                         offsets=np.cumsum([0, *map(len, payload)]))
                point = planner.frames(joints[event], opening[event])[0]['gripper_tcp'][:3, 3]
                summary.append(dict(bag=path.stem, split=split, phase=name, event_row=event,
                                    event_valid=int(mask[event]), event_jaw_fresh=int(jaw_fresh[event]),
                                    paired=int(mask[event-1] and mask[event]),
                                    tcp_height_mm=round(1000*table.distance(point), 3),
                                    rows=len(i), clips=len(cuts)+1,
                                    full_chunks=sum(max(0,len(c)-11) for c in np.split(i,cuts))))
        print(split, path.name, flush=True)
    if not summary:
        raise ValueError('No successful ServoL recordings')
    with (output/'windows.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('staged','reference','output','bags'):
        parser.add_argument(arg, type=Path)
    cv2.setNumThreads(1)
    extract(**vars(parser.parse_args()))

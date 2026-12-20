"""Rank CI-05 checkpoints on held-out expert actions using LeRobot inference."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from lerobot.datasets import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

OBS = ('observation.images.camera1', 'observation.state', 'task')


def pickup_windows(labels, states, bags):
    """Use the first open-to-close transition and ignore recordings with no pickup."""
    groups = defaultdict(list)
    for i, bag in enumerate(bags):
        groups[bag].append(i)
    for name, rows in groups.items():
        rows = np.asarray(rows)
        wants_close = labels[rows, 6] >= .5
        transitions = np.flatnonzero(~wants_close[:-1] & wants_close[1:]) + 1
        if wants_close[0] or not len(transitions):
            continue
        onset = transitions[0]
        open_jaws = (states[rows, 6] >= .75) & (states[rows, 7] >= .5)
        approach = rows[:onset][open_jaws[:onset]]
        stop = min(onset + 3, len(rows))
        close = rows[onset:stop][open_jaws[onset:stop] & wants_close[onset:stop]]
        if len(approach):
            yield name, approach, close


def metrics(values, labels, windows):
    votes = values[:, 6] >= .5
    approach = np.concatenate([a for _, a, _ in windows])
    near = np.concatenate([a[-15:] for _, a, _ in windows])
    close_events = [c for _, _, c in windows if len(c)]
    if not close_events:
        raise ValueError('No eligible open-jaw close events in the held-out dataset')
    errors = values[:, :6] - labels[:, :6]
    missed = sum(not votes[c].any() for c in close_events)
    return {
        'pickup_bags': len(windows), 'approach_rows': len(approach), 'late_approach_rows': len(near),
        'approach_mm': float(np.linalg.norm(errors[approach, :3], axis=1).mean() * 1000),
        'late_approach_mm': float(np.linalg.norm(errors[near, :3], axis=1).mean() * 1000),
        'late_rotation_deg': float(np.rad2deg(np.linalg.norm(errors[near, 3:6], axis=1)).mean()),
        'early_close_rate': float(votes[near].mean()),
        'close_events': len(close_events), 'missed_close_events': missed,
    }


@torch.inference_mode()
def replay(path, loader, seed, denoise_steps):
    policy = SmolVLAPolicy.from_pretrained(path).eval().cuda()
    if denoise_steps is not None:
        policy.config.num_steps = denoise_steps
    pre, post = make_pre_post_processors(policy.config, pretrained_path=path)
    generator = torch.Generator(device='cuda').manual_seed(seed)
    chunks, labels, states, episodes = [], [], [], []
    for batch in loader:
        batch_size = len(batch['action'])
        noise = torch.randn((batch_size, policy.config.chunk_size, policy.config.max_action_dim),
                            generator=generator, device='cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            raw = policy.predict_action_chunk(pre({key: batch[key] for key in OBS}), noise=noise)
        decoded = post(raw[:, 0].float()).cpu().numpy()
        if decoded.shape != (batch_size, 7) or not np.isfinite(decoded).all():
            raise ValueError(f'{path}: invalid action shape or values')
        chunks.append(decoded)
        labels.append(batch['action'].numpy())
        states.append(batch['observation.state'].numpy())
        episodes.append(batch['episode_index'].numpy())
    return tuple(np.concatenate(group) for group in (chunks, labels, states, episodes))


def main(dataset, output, checkpoints, batch, seed, denoise_steps):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    ds = LeRobotDataset('ci05/pick_place_heldout', root=dataset)
    loader = DataLoader(ds, batch_size=batch, num_workers=4, persistent_workers=True)
    manifest = json.loads((dataset/'source_episodes.json').read_text())
    bag_keys = {d['episode']: (d['source'], d['bag']) for d in manifest}
    tested = []
    for path in checkpoints:
        start = time.monotonic()
        values, labels, states, episodes = replay(path.resolve(), loader, seed, denoise_steps)
        windows = list(pickup_windows(labels, states, [bag_keys[int(i)] for i in episodes]))
        result = metrics(values, labels, windows)
        # Compare approach accuracy with penalties for premature closing and missed grasps.
        score = (result['late_approach_mm'] + 4 * result['early_close_rate'] +
                 2 * result['missed_close_events'] / result['close_events'])
        entry = dict(checkpoint=str(path.resolve()), score=score,
                     all_step_translation_mm=float(np.linalg.norm(values[:, :3] - labels[:, :3], axis=1).mean()*1000),
                     seconds=round(time.monotonic()-start), **result)
        tested.append(entry)
        print(entry, flush=True)
        output.write_text(json.dumps({'seed': seed, 'denoise_steps': denoise_steps,
                                     'best': min(tested, key=lambda x: x['score']), 'results': tested},
                                     indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--seed', type=int, default=2047)
    parser.add_argument('--denoise-steps', type=int)
    main(**vars(parser.parse_args()))

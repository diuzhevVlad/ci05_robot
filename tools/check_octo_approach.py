"""Evaluate the deployed Octo first step on natural and counterfactual approach windows."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import label


def cube_pixels(image):
    r, g, b = image.astype(float).transpose(2, 0, 1)
    labels, count = label((r > 60) & (r > 1.65*g) & (r > 1.65*b))
    if not count:
        return None
    largest = 1 + np.argmax(np.bincount(labels.ravel())[1:])
    return np.where(labels == largest)


def shifted_cubes(image):
    pixels = cube_pixels(image)
    if pixels is None:
        return None
    y, x = pixels
    offset = 18
    if (len(y) < 12 or np.ptp(y) > 30 or np.ptp(x) >= offset-1
            or x.min() < offset+1 or x.max() >= image.shape[1]-1-offset):
        return None
    r, g, b = image.astype(float).transpose(2, 0, 1)
    mat = (g > 1.15*r) & (g > 1.04*b)
    if min(mat[y, x+dx].mean() for dx in (-offset, offset)) < .90:
        return None
    background = image.copy()
    background[y, x] = image[y, x-offset]
    pair = []
    for dx in (-offset, offset):
        moved = background.copy()
        moved[y, x+dx] = image[y, x]
        pair.append(moved)
    return pair


def evaluate(predict, cache, run, right):
    split = json.loads((run / 'split.json').read_text())
    phases = json.loads((run / 'phase_rows.json').read_text())
    lateral, early_right, moved, episode_names = [], [], [], set()
    for name in split['holdout']:
        with np.load(cache / (name + '.npz')) as data:
            images = data['rgb'][data['lookup']]
            actions, valid = data['actions'], data['valid']
        rows = np.flatnonzero(valid[1:] & valid[:-1]) + 1
        rows = rows[(rows < phases[name]['close']) & (np.linalg.norm(actions[rows, :3], axis=1) > .001)]
        if not len(rows):
            continue
        # Spread edits across the approach so long trajectories have limited weight.
        probes = set(rows[np.linspace(0, len(rows)-1, 12, dtype=int)])
        for j, i in enumerate(rows):
            window = images[i-1:i+1]
            predicted = predict(window)[0, :3]
            expert_side = float(actions[i, :3] @ right)
            predicted_side = float(predicted @ right)
            if abs(expert_side) > .001:
                lateral.append(expert_side * predicted_side > 0)
            pixels = cube_pixels(window[-1])
            if j < 5 and pixels is not None and pixels[1].mean() > 80:
                early_right.append((expert_side, predicted_side))
                episode_names.add(name)
            if i in probes:
                edits = [shifted_cubes(im) for im in window]
                if all(pair is not None for pair in edits):
                    left, rightward = (predict(np.stack(frames))[0, :3] for frames in zip(*edits))
                    moved.append((float(left @ right), float(rightward @ right), float(np.linalg.norm(predicted))))
    report = {'lateral_agreement': int(sum(lateral)), 'lateral_windows': len(lateral)}
    if early_right:
        expert, model = np.asarray(early_right).T
        report.update(early_right_episodes=sorted(episode_names), early_right_windows=len(expert),
                      expert_steps_right=int(sum(expert > 0)), model_steps_right=int(sum(model > 0)),
                      median_expert_right_mm=float(np.median(expert)*1000),
                      median_model_right_mm=float(np.median(model)*1000))
    if moved:
        left, rightward, length = np.asarray(moved).T
        report.update(edited_windows=len(left), sign_preserved=int(sum(left*rightward > 0)),
                      both_left=int(sum((left < 0) & (rightward < 0))),
                      median_rightward_response_mm=float(np.median(rightward-left)*1000),
                      median_original_step_mm=float(np.median(length)*1000))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=Path('../octo_ci05_head'))
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--cache', type=Path, default=Path('/tmp/ci05-octo/train51'))
    parser.add_argument('--camera-right-in-tcp', type=float, nargs=3, default=[0., -1., 0.])
    args = parser.parse_args()
    run = args.run_dir or args.model_dir / 'transitions'
    right = np.asarray(args.camera_right_in_tcp)
    if not np.isfinite(right).all() or np.linalg.norm(right) < 1e-8:
        parser.error('camera-right-in-tcp must be a finite nonzero vector')
    sys.path.insert(0, str(args.model_dir.resolve()))
    from predict import load_predictor
    scale = json.loads((run / 'translation_scale.json').read_text())['translation_scale']
    report = evaluate(load_predictor(run / 'checkpoint', scale), args.cache, run, right / np.linalg.norm(right))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

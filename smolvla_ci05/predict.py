"""Predict a single action from a recorded observation, without starting ROS."""
import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image

from worker import HEIGHT, WIDTH, predict_function


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--image', type=Path, default=Path(__file__).with_name('example.png'))
    parser.add_argument('--state', nargs=8, type=float, help='q1 ... q6 jaw_opening jaw_fresh')
    args = parser.parse_args()
    if args.state is None:
        args.state = np.loadtxt(args.image.with_suffix('.txt'))
    state = np.asarray(args.state, dtype=np.float32)
    if state.shape != (8,) or not np.isfinite(state).all() or state[-1] not in (0, 1):
        parser.error('Expected six joint angles, jaw opening and binary freshness')
    with Image.open(args.image) as image:
        if image.size != (WIDTH, HEIGHT):
            parser.error(f'Expected a {WIDTH} x {HEIGHT} wrist frame')
        rgb = np.array(image.convert('RGB'))
    os.environ.setdefault('CI05_SMOLVLA_DENOISE_STEPS', '1')
    os.environ.setdefault('CI05_SMOLVLA_FAST_ATTENTION', '1')
    predict = predict_function(args.checkpoint.resolve())
    print('TCP delta (m, rad) and jaw closure', predict(rgb, state))


if __name__ == '__main__':
    main()

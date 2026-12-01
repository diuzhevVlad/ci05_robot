"""Run the CI-05 Octo predictor in its own Python/JAX environment."""
import json
import sys
from pathlib import Path

import numpy as np


def main():
    model_dir, run_dir = map(Path, sys.argv[1:])
    sys.path.insert(0, str(model_dir.resolve()))
    from predict import load_predictor

    scale = json.loads((run_dir / 'translation_scale.json').read_text())['translation_scale']
    predict = load_predictor(run_dir / 'checkpoint', translation_scale=scale)
    shape = (2, 128, 128, 3)
    predict(np.zeros(shape, dtype=np.uint8))
    print('ready', flush=True)
    # Each request contains exactly two RGB images. Only the first decoded step is executed.
    size = int(np.prod(shape))
    while raw := sys.stdin.buffer.read(size):
        window = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
        print(json.dumps(predict(window)[0].tolist(), allow_nan=False), flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass

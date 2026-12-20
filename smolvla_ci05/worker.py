"""SmolVLA inference worker for the CI-05 ROS provider."""
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from export_dataset import HEIGHT, WIDTH, RGB_KEY, TASK

IMAGE_BYTES = HEIGHT * WIDTH * 3
STATE_BYTES = 8 * 4


def fast_attention(mask, batch, head_dim, queries, keys, values):
    q, k = (tensor.transpose(1, 2).to(values.dtype) for tensor in (queries, keys))
    v = values.transpose(1, 2)
    groups = q.shape[1] // k.shape[1]
    if groups > 1:
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    attended = scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None])
    # LeRobot's eager path gives all-masked query rows uniform weights.
    attended = torch.where(mask.any(dim=-1)[:, None, :, None], attended, v.mean(dim=2, keepdim=True))
    return attended.transpose(1, 2).reshape(batch, -1, q.shape[1] * head_dim)


def predict_function(checkpoint, exec_steps=1):
    policy = SmolVLAPolicy.from_pretrained(checkpoint).eval().cuda()
    if policy.config.n_action_steps != 1:
        raise ValueError('The CI-05 worker requires one action per fresh observation')
    half_chunk = exec_steps == 'half'
    if half_chunk:
        exec_steps = max(1, policy.config.chunk_size // 2)
    steps = 10 if half_chunk else int(os.environ.get('CI05_SMOLVLA_DENOISE_STEPS', policy.config.num_steps))
    if not 1 <= steps <= policy.config.num_steps:
        raise ValueError(f'Expected between 1 and {policy.config.num_steps} denoising steps')
    policy.config.num_steps = steps
    if os.environ.get('CI05_SMOLVLA_FAST_ATTENTION') == '1':
        policy.model.vlm_with_expert.eager_attention_forward = fast_attention
    pre, post = make_pre_post_processors(policy.config, pretrained_path=checkpoint)

    @torch.inference_mode()
    def predict(rgb, state):
        obs = {
            RGB_KEY: torch.from_numpy(rgb).to(device='cuda').permute(2, 0, 1).float().div_(255),
            'observation.state': torch.from_numpy(state),
            'task': TASK,
        }
        with torch.autocast('cuda', dtype=torch.bfloat16):
            action = policy.predict_action_chunk(pre(obs))[0, :exec_steps]
        physical = post(action.float()).cpu().numpy()
        if physical.shape != (exec_steps, 7) or not np.isfinite(physical).all():
            raise ValueError('SmolVLA returned an invalid CI-05 action')
        physical[:, 6] = physical[:, 6] >= .5
        return (physical[0] if exec_steps == 1 and not half_chunk else physical).tolist()

    return predict


def main():
    torch.set_num_threads(2)
    with redirect_stdout(sys.stderr):
        request = sys.argv[3] if len(sys.argv) > 3 else '1'
        predict = predict_function(Path(sys.argv[2]).resolve(), request if request == 'half' else int(request))
        for _ in range(3):
            predict(np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8), np.zeros(8, dtype=np.float32))
    print('ready', flush=True)
    while payload := sys.stdin.buffer.read(IMAGE_BYTES + STATE_BYTES):
        if len(payload) != IMAGE_BYTES + STATE_BYTES:
            raise ValueError('Incomplete wrist observation')
        rgb = np.frombuffer(payload, dtype=np.uint8, count=IMAGE_BYTES).reshape(HEIGHT, WIDTH, 3).copy()
        state = np.frombuffer(payload, dtype='<f4', offset=IMAGE_BYTES).copy()
        print(json.dumps(predict(rgb, state), allow_nan=False), flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass

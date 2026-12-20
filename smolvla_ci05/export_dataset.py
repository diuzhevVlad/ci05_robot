"""Export synchronized CI-05 demonstrations to LeRobotDataset v3."""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess

import numpy as np

TASK = 'Pick up the red cube and place it on the white square.'
RGB_KEY = 'observation.images.camera1'
HEIGHT, WIDTH = 360, 640
STATE = [f'joint{i}_rad' for i in range(1, 7)] + ['jaw_opening', 'jaw_fresh']
ACTION = ['tcp_dx_m', 'tcp_dy_m', 'tcp_dz_m', 'tcp_rx_rad', 'tcp_ry_rad', 'tcp_rz_rad', 'jaw_close']


def extract(args):
    """Stage selected export_episode directories without rereading the MCAP files."""
    import cv2

    cv2.setNumThreads(1)
    target = args.staging / args.split / args.source
    target.mkdir(parents=True, exist_ok=True)
    for folder in args.episodes:
        metadata = json.loads((folder / 'episode.json').read_text())
        if metadata['fps'] != 10:
            raise ValueError(f'{folder}: expected a 10 Hz export')
        if ('intervention' in metadata) != (args.source == 'dagger'):
            raise ValueError(f'{folder}: incorrect source for this export')
        with np.load(folder / 'steps.npz') as data:
            keep = data['valid'] & data['joint_valid']
            if 'action_valid' in data:
                keep &= data['action_valid']
            elif args.source != 'planned':
                raise ValueError(f'{folder}: missing expert action mask')
            rows = np.flatnonzero(keep)
            if not len(rows):
                raise ValueError(f'{folder}: no synchronized expert labels')
            actions = data['action'][rows].astype(np.float32)
            fresh = data['gripper_valid'][rows]
            opening = np.where(fresh, data['gripper_position'][rows, 0], 0.)
            state = np.column_stack((data['joint_position'][rows], opening, fresh)).astype(np.float32)
            if state.shape != (len(rows), len(STATE)) or actions.shape != (len(rows), len(ACTION)):
                raise ValueError(f'{folder}: invalid dimensions')
            if not (np.isfinite(state).all() and np.isfinite(actions).all() and np.isin(actions[:, 6], [0, 1]).all()):
                raise ValueError(f'{folder}: invalid state or action')
            cuts = (np.diff(rows) != 1) | (np.diff(data['time_ns'][rows]) != 100_000_000)
            if 'segment_id' in data:
                cuts |= np.diff(data['segment_id'][rows]) != 0
            elif args.source == 'dagger':
                raise ValueError(f'{folder}: missing expert segment IDs')
            bounds = np.flatnonzero(cuts) + 1
            stamps, lookup = np.unique(data['receipt_ns'][rows], return_inverse=True)
        images = []
        for stamp in stamps:
            encoded = np.fromfile(folder / f'{stamp}.png', dtype=np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'{folder}: invalid frame {stamp}')
            if image.shape[:2] != (HEIGHT, WIDTH):
                h, w = image.shape[:2]
                scale = min(WIDTH / w, HEIGHT / h)
                image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
                h, w = image.shape[:2]
                y, x = (HEIGHT - h) // 2, (WIDTH - w) // 2
                image = cv2.copyMakeBorder(image, y, HEIGHT-h-y, x, WIDTH-w-x, cv2.BORDER_CONSTANT)
                ok, encoded = cv2.imencode('.png', image)
                if not ok:
                    raise ValueError(f'{folder}: could not encode frame {stamp}')
            images.append(encoded.ravel())
        other = 'heldout' if args.split == 'train' else 'train'
        name = folder.name + '.npz'
        if (args.staging / other / args.source / name).exists():
            raise ValueError(f'{folder}: recording already staged in {other}')
        with (target / name).open('xb') as output:
            np.savez(output, state=state, actions=actions, bounds=bounds, png=np.concatenate(images),
                     offsets=np.cumsum([0, *map(len, images)]), lookup=lookup, rows=rows)
        print(args.split, args.source, folder.name, len(rows), flush=True)


def pack_file(job):
    source, output = job
    with np.load(source) as data:
        png = data['png']
        fields = {key: data[key] for key in ('state', 'actions', 'bounds', 'lookup', 'rows', 'task') if key in data}
    subprocess.run([
        'ffmpeg', '-v', 'error', '-framerate', '10', '-f', 'image2pipe', '-c:v', 'png',
        '-i', 'pipe:0', '-c:v', 'libx264rgb', '-threads', '2', '-preset', 'veryfast',
        '-crf', '15', str(output.with_suffix('.mp4')),
    ], input=png.tobytes(), check=True)
    np.savez(output, **fields)
    return output


def pack(args):
    from concurrent.futures import ProcessPoolExecutor

    jobs = []
    for source in sorted(args.staging.glob('*/*/*.npz')):
        target = args.output / source.relative_to(args.staging)
        target.parent.mkdir(parents=True, exist_ok=True)
        jobs.append((source, target))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for path in pool.map(pack_file, jobs):
            print(path, flush=True)


def decode_video(file, count):
    import av

    with av.open(str(file)) as video:
        frames = [frame.to_ndarray(format='rgb24') for frame in video.decode(video=0)]
    if len(frames) != count or any(frame.shape != (HEIGHT, WIDTH, 3) for frame in frames):
        raise ValueError(f'{file}: expected {count} RGB frames, got {len(frames)}')
    return frames


def write(args):
    os.environ.setdefault('HF_DATASETS_CACHE', str(args.output.parent / '.datasets_cache'))
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from PIL import Image

    def save_png(image, fpath, compress_level=1):
        if 'ci05_png' in image.info:
            fpath.write_bytes(image.info['ci05_png'])
        else:
            image.save(fpath, compress_level=1)

    for partition in ('train', 'heldout'):
        folder = args.staging / partition
        files = sorted(folder.glob('*/*.npz'))
        if not files:
            continue
        root = args.output / partition
        dataset = LeRobotDataset.create(
            repo_id=f'ci05/{args.repo_prefix}_{partition}', root=root, fps=10, robot_type='ci05',
            features={
                RGB_KEY: {'dtype': 'image', 'shape': (HEIGHT, WIDTH, 3), 'names': ['height', 'width', 'channels']},
                'observation.state': {'dtype': 'float32', 'shape': (len(STATE),), 'names': STATE},
                'action': {'dtype': 'float32', 'shape': (len(ACTION),), 'names': ACTION},
            },
            # Flush metadata once per split. Arrow infers different schemas
            # across some batches of short clips in LeRobot 0.7.
            use_videos=False, metadata_buffer_size=10_000,
        )
        # LeRobot 0.7 moved frame writing into DatasetWriter. Reuse an existing
        # PNG when possible, while the official writer handles episode metadata.
        if hasattr(dataset, '_require_writer'):
            dataset.writer._save_image = save_png
        else:
            dataset._save_image = save_png
        manifest = []
        for file in files:
            with np.load(file) as data:
                state, actions, lookup, rows = (data[key] for key in ('state', 'actions', 'lookup', 'rows'))
                task = str(data['task'].item()) if 'task' in data else TASK
                if 'png' in data:
                    png, offsets = data['png'], data['offsets']
                    rgb = None
                else:
                    rgb = decode_video(file.with_suffix('.mp4'), int(lookup.max()) + 1)
                for clip in np.split(np.arange(len(state)), data['bounds']):
                    for i in clip:
                        if rgb is None:
                            start, end = offsets[lookup[i]:lookup[i]+2]
                            encoded = png[start:end].tobytes()
                            image = Image.open(BytesIO(encoded))
                            image.info['ci05_png'] = encoded
                        else:
                            image = Image.fromarray(rgb[lookup[i]])
                        with image:
                            dataset.add_frame({RGB_KEY: image, 'observation.state': state[i],
                                               'action': actions[i], 'task': task})
                    dataset.save_episode()
                    manifest.append(dict(source=file.parent.name, bag=file.stem, first_row=int(rows[clip[0]]),
                                         last_row=int(rows[clip[-1]]), episode=len(manifest), task=task))
            print(partition, file.name, len(manifest), flush=True)
        dataset.finalize()
        (root / 'source_episodes.json').write_text(json.dumps(manifest, indent=2) + '\n')
        check = LeRobotDataset(dataset.repo_id, root=root, video_backend='pyav', delta_timestamps={
                                  'action': [i / 10 for i in range(12)]})
        for i in (0, len(check) - 1):
            item = check[i]
            assert tuple(item[RGB_KEY].shape) == (3, HEIGHT, WIDTH)
            assert tuple(item['action'].shape) == (12, len(ACTION)) and 'action_is_pad' in item
        print(partition, len(check), 'frames across', check.num_episodes, 'clips', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    extractor = sub.add_parser('extract')
    extractor.add_argument('staging', type=Path)
    extractor.add_argument('source', choices=('servol', 'dagger', 'planned'))
    extractor.add_argument('episodes', nargs='+', type=Path)
    extractor.add_argument('--split', choices=('train', 'heldout'), default='train')
    writer = sub.add_parser('write')
    for arg in ('staging', 'output'):
        writer.add_argument(arg, type=Path)
    writer.add_argument('--repo-prefix', default='pick_place')
    packer = sub.add_parser('pack')
    for arg in ('staging', 'output'):
        packer.add_argument(arg, type=Path)
    args = parser.parse_args()
    {'extract': extract, 'write': write, 'pack': pack}[args.mode](args)

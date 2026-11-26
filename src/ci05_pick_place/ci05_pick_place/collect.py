"""Collect pick-and-place episodes until interrupted."""
import argparse
from pathlib import Path
import re
import subprocess

from ament_index_python.packages import get_package_prefix
from .node import MissingSurveyDetection


def collect(directory, run):
    directory.mkdir(parents=True, exist_ok=True)
    numbers = (int(match[1]) for path in directory.iterdir()
               if (match := re.fullmatch(r'episode_(\d+)(?:\.partial)?', path.name)))
    episode = max(numbers, default=0) + 1
    while True:
        output = directory / f'episode_{episode:03d}'
        print(output, flush=True)
        reset = run('reset_cube', '-y')
        if reset.returncode == MissingSurveyDetection.exit_code:
            run('random_start', '-y').check_returncode()
            reset = run('reset_cube', '-y')
        reset.check_returncode()
        while True:
            run('random_start', '-y').check_returncode()
            result = run('pick_place', '-y', '--record', str(output))
            if result.returncode != MissingSurveyDetection.exit_code:
                result.check_returncode()
                break
        episode += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, default=Path('recordings'))
    args = parser.parse_args()
    binaries = Path(get_package_prefix('ci05_pick_place')) / 'lib/ci05_pick_place'

    def run(name, *arguments):
        return subprocess.run([binaries / name, *arguments])

    try:
        collect(args.directory, run)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode if error.returncode > 0 else 128 - error.returncode) from None

"""Collect pick-and-place episodes until interrupted."""
import argparse
from pathlib import Path
import re
import subprocess

from ament_index_python.packages import get_package_prefix
from .node import MissingSurveyDetection, PickupPlanRejected, ServoApproachInterrupted, StartPlanRejected, UnobservableCarry


START_VIEW_TRIALS = 5


def run_from_start(run, attempt, *, retry_after_approach=False):
    retry_codes = {MissingSurveyDetection.exit_code}
    if retry_after_approach:
        retry_codes.add(ServoApproachInterrupted.exit_code)
    for trial in range(1, START_VIEW_TRIALS + 1):
        print(f'Starting view {trial}/{START_VIEW_TRIALS}', flush=True)
        result = run('random_start', '-y')
        if result.returncode == StartPlanRejected.exit_code:
            continue
        result.check_returncode()
        result = attempt()
        if result.returncode not in retry_codes:
            return result
    return result


def collect(directory, run, *, servol=False):
    directory.mkdir(parents=True, exist_ok=True)
    numbers = (int(match[1]) for path in directory.iterdir()
               if (match := re.fullmatch(r'episode_(\d+)(?:\.(?:partial|failure|unknown))?', path.name)))
    episode = max(numbers, default=0) + 1
    reset_args = ('-y',) if servol else ('-y', '--next-start')
    while True:
        output = directory / f'episode_{episode:03d}'
        print(output, flush=True)
        reset = run('reset_cube', *reset_args)
        if reset.returncode == MissingSurveyDetection.exit_code:
            if servol:
                reset = run_from_start(run, lambda: run('reset_cube', *reset_args))
            else:
                run('random_start', '-y').check_returncode()
                reset = run('reset_cube', *reset_args)
        reset.check_returncode()
        if servol:
            def record():
                nonlocal episode, output
                if output.with_suffix('.partial').exists():
                    episode += 1
                    output = directory / f'episode_{episode:03d}'
                    print(output, flush=True)
                return run('servol_expert', '-y', '--record', str(output))

            run_from_start(run, record, retry_after_approach=True).check_returncode()
            episode += 1
            continue
        retried_pickup = False
        while True:
            result = run('pick_place', '-y', '--record', str(output))
            if result.returncode == UnobservableCarry.exit_code:
                break  # Reset the layout and reuse its unused episode number.
            if not retried_pickup and result.returncode in (MissingSurveyDetection.exit_code, PickupPlanRejected.exit_code):
                retried_pickup = result.returncode == PickupPlanRejected.exit_code
                if retried_pickup:
                    print('Pickup plan rejected. Retrying once from a new starting view.', flush=True)
                run('random_start', '-y').check_returncode()
                continue
            result.check_returncode()
            episode += 1
            break


def main(*, servol=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, default=Path('recordings_servol' if servol else 'recordings'))
    args = parser.parse_args()
    binaries = Path(get_package_prefix('ci05_pick_place')) / 'lib/ci05_pick_place'

    def run(name, *arguments):
        return subprocess.run([binaries / name, *arguments])

    try:
        collect(args.directory, run, servol=servol)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode if error.returncode > 0 else 128 - error.returncode) from None

from pathlib import Path
from subprocess import CalledProcessError, CompletedProcess
from tempfile import TemporaryDirectory
import unittest

from ci05_pick_place.collect import collect
from ci05_pick_place.node import MissingSurveyDetection, PickupPlanRejected, UnobservableCarry


class CollectionTest(unittest.TestCase):
    def test_servol_uses_reset_and_skips_reserved_numbers(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'episode_006.unknown').mkdir()
            calls = []
            def run(name, *args):
                calls.append((name, args))
                return CompletedProcess(name, int(len(calls) == 6))
            with self.assertRaises(CalledProcessError):
                collect(root, run, servol=True)
            self.assertEqual(calls, [
                ('reset_cube', ('-y',)),
                ('random_start', ('-y',)),
                ('servol_expert', ('-y', '--record', str(root/'episode_007'))),
                ('reset_cube', ('-y',)),
                ('random_start', ('-y',)),
                ('servol_expert', ('-y', '--record', str(root/'episode_008')))])

    def test_servol_retries_missing_detection_once_and_preserves_partial(self):
        for partial in (False, True):
            with self.subTest(partial=partial), TemporaryDirectory() as tmp:
                root = Path(tmp)
                calls = []

                def run(name, *args):
                    calls.append((name, args))
                    if name != 'servol_expert':
                        return CompletedProcess(name, 0)
                    if partial and len(calls) == 3:
                        Path(args[-1]).with_suffix('.partial').mkdir()
                    return CompletedProcess(name, MissingSurveyDetection.exit_code)

                with self.assertRaises(CalledProcessError):
                    collect(root, run, servol=True)
                self.assertEqual([name for name, _ in calls],
                                 ['reset_cube', 'random_start', 'servol_expert', 'random_start', 'servol_expert'])
                episode = 'episode_002' if partial else 'episode_001'
                self.assertEqual(calls[4][1][-1], str(root / episode))
                self.assertEqual((root / 'episode_001.partial').exists(), partial)

    def test_pickup_retry_keeps_layout_and_episode_and_stops_after_one_new_start(self):
        rejected = PickupPlanRejected.exit_code
        for last_code in (rejected, MissingSurveyDetection.exit_code, 1):
            with self.subTest(last_code=last_code), TemporaryDirectory() as tmp:
                calls = []
                codes = iter([rejected, 0, rejected, last_code])

                def run(name, *args):
                    calls.append((name, args))
                    return CompletedProcess(name, next(codes) if name == 'pick_place' else 0)

                with self.assertRaises(CalledProcessError) as error:
                    collect(Path(tmp), run)
                self.assertEqual(error.exception.returncode, last_code)
                self.assertEqual([name for name, _ in calls], ['reset_cube', 'pick_place', 'random_start', 'pick_place'] * 2)
                self.assertEqual([Path(args[-1]).name for name, args in calls if name == 'pick_place'],
                                 ['episode_001', 'episode_001', 'episode_002', 'episode_002'])

    def test_retry_pick_survey_and_continue_numbering(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'episode_004.partial').mkdir()
            calls = []
            reset_codes = iter([0, 0, MissingSurveyDetection.exit_code, 0])
            pick_codes = iter([MissingSurveyDetection.exit_code, UnobservableCarry.exit_code, 0, 1])

            def run(name, *args):
                calls.append((name, args))
                return CompletedProcess(name, next(pick_codes) if name == 'pick_place' else
                                        next(reset_codes) if name == 'reset_cube' else 0)

            with self.assertRaises(CalledProcessError):
                collect(root, run)
            self.assertEqual([name for name, _ in calls],
                             ['reset_cube', 'pick_place', 'random_start', 'pick_place', 'reset_cube', 'pick_place',
                              'reset_cube', 'random_start', 'reset_cube', 'pick_place'])
            self.assertTrue(all('--next-start' in args for name, args in calls if name == 'reset_cube'))
            self.assertEqual([Path(args[-1]).name for name, args in calls if name == 'pick_place'],
                             ['episode_005', 'episode_005', 'episode_005', 'episode_006'])

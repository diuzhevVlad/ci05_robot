from pathlib import Path
from subprocess import CalledProcessError, CompletedProcess
from tempfile import TemporaryDirectory
import unittest

from ci05_pick_place.collect import collect
from ci05_pick_place.node import MissingSurveyDetection


class CollectionTest(unittest.TestCase):
    def test_retry_pick_survey_and_continue_numbering(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'episode_004.partial').mkdir()
            calls = []
            reset_codes = iter([0, MissingSurveyDetection.exit_code, 0])
            pick_codes = iter([MissingSurveyDetection.exit_code, 0, 1])

            def run(name, *args):
                calls.append((name, args))
                return CompletedProcess(name, next(pick_codes) if name == 'pick_place' else
                                        next(reset_codes) if name == 'reset_cube' else 0)

            with self.assertRaises(CalledProcessError):
                collect(root, run)
            self.assertEqual([name for name, _ in calls],
                             ['reset_cube', 'random_start', 'pick_place',
                              'random_start', 'pick_place', 'reset_cube', 'random_start', 'reset_cube',
                              'random_start', 'pick_place'])
            self.assertEqual([Path(args[-1]).name for name, args in calls if name == 'pick_place'],
                             ['episode_005', 'episode_005', 'episode_006'])

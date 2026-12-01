#!/usr/bin/env bash
set -euo pipefail
if [[ ! -f install/local_setup.bash ]]; then
    echo 'Run colcon build --symlink-install inside pixi shell first.' >&2
    exit 1
fi
set +u  # Generated colcon setup scripts read optional, unset variables.
source install/local_setup.bash
set -u
colcon test --event-handlers console_direct+
colcon test-result --verbose
python -m unittest discover -s tests
python tests/ros_smoke.py
python tests/ros_gripper_smoke.py
python tests/ros_manipulator_smoke.py
python tests/ros_servol_smoke.py
python tests/ros_servol_tracking.py
python tests/ros_servol_expert.py --record

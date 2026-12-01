# CI-05 tabletop data collection

Run Git operations in `ci05_robot/`. Its parent is a workspace containing separate, machine-local model, reconstruction and calibration experiments. Use the README for bringup, calibration, Foxglove and recording commands. Run commands from this repository in its Pixi environment. Keep repository text and CLI prompts in English. The operator runs hardware commands; give them the command unless they explicitly ask you to execute it.

## Where to work

- `ci05_moveit_config/launch/bringup.launch.py` under `src/` starts the drivers, configured wrist camera, detector, Pilz and Foxglove. Task executables run separately.
- In `src/ci05_pick_place/ci05_pick_place/`, `episode.py` sequences the survey, pick and release. `collect.py` runs the repeated episode loop. `recording.py` defines the MCAP topics and recording boundaries.
- `detection.py` estimates the red cube and printed target from aligned RGB-D. `detect.py` handles timestamped TF, temporal filtering and publication.
- `pilz.py` requests and checks plans. `planning.py` implements forward kinematics and timing checks. `node.py` sends arm and gripper commands. Driver limits live in `src/iimt_ros2_driver/config/driver.yaml`; the URDF also supplies joint position limits to MoveIt.
- The current wrist camera is a ZED 2i. `ci05_manipulator/ci05_manipulator/zed_depth.py` under `src/` publishes RGB, depth, intrinsics and points. The active hand-eye transform is in `src/ci05_manipulator/config/mount.yaml`. The table footprint and measured three-corner plane are in the operator’s `~/.config/ci05_pick_place/workspace.json` (or `XDG_CONFIG_HOME`).
- `servol_expert.py` drives the feedback-controlled expert. `collect_servol` runs reset, random start and recording. The same calibrated table is used for Pilz, ServoL and Foxglove. Use one hardware bringup with `enable_servol:=true enable_motion:=true` for this workflow.
- `vla_provider.py` serves Octo and TurboVLA. Model runtimes and weights are external. The local TurboVLA runs are under `../turbo_ci05/runs/`. Checkpoint preprocessing and dataset fields are documented in `docs/README-sim-trajectories.md`.
- Build with `pixi run colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release`. Run `pixi run bash tools/test.sh` for the driver, Python and mock ROS tests. Each hardware smoke-test script sets an isolated ROS domain and uses mock hardware.

## Hardware observations to retain

- A random-start PTP selected a base rotation from +140.9° to −267.9° (409° of travel). The calibrated TCP footprint check now rejects a regression path using those endpoints. A task-space boundary does not guarantee the shortest joint-space route. Tabletop Pilz paths now reject more than 180 degrees of accumulated travel on any joint and excessive TCP path length before execution.
- During the same stop the driver reported an out-of-range joint3 feedback sample and `Stop=false Clear=true`. The cause of that feedback sample is unresolved. Clear alone does not confirm a physical stop.
- The red cube mask was checked on D405 imagery. The paper-target contour fix recovered the pose on 20 captured RGB-D frames that the previous detector rejected. These replay checks do not establish physical placement accuracy.
- Table measurements and episode bags are machine-local. Preserve `recordings/`, `recordings_servol/`, partial episodes and the user's table calibration when cleaning the checkout. The camera factory calibration and wrist mount ship with the robot description and camera package.

# CI-05 hardware collection runbook

## Bring up the collection stack

Run from the root of `ci05_robot`. Build after checkout or changes to the arm driver. The symlink install lets Python source edits take effect the next time a task process starts.

```bash
pixi install --locked
pixi run colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
pixi run ros2 launch ci05_moveit_config bringup.launch.py mode:=hardware enable_motion:=true enable_servol:=true
```

This launch includes the arm and gripper drivers, state merger, wrist camera, detector, MoveIt and Foxglove. Camera and planning default to enabled. Use one hardware bringup and close any teleop or policy process publishing on `/vla/tcp_delta` before using the expert. Bringup reads the workspace calibration at startup. Follow the [table teaching procedure](../README.md#reset-the-cube-between-episodes) if the workspace file is missing or the table or base has moved.

In Foxglove, use `base_link` as the **3D** display frame. Use `/robot_description` for the robot, `/ci05_workspace/markers` for the table and TCP boundary, and `/zed/left/image_rect_color` in an **Image** panel. A wrist or camera display frame makes the robot and table move relative to the viewer. If the robot pose freezes in `base_link`, check joint feedback using the commands below.

## Record one episode

Start with open, empty jaws, and both the stationary red cube and printed target visible from the wrist camera. The expert saves the initial target pose, approaches and grasps the cube, then retreats toward the starting view. A coarse cube center guides the camera closer. The same PID switches to the grasp as soon as a fresh full cube pose arrives, including while the camera is moving. A fresh partial target cue near the saved position starts placement. The rotation PID points TCP +Z at the cube during pickup and at the saved target center during placement. It blends to the grasp or wrist-neutral release orientation near contact. For a first check on the current layout, run the expert directly from the observation pose. It asks for confirmation before moving. A recorded episode ends with one fixed-orientation MoveL to a nearby inspection view.

```bash
pixi run ros2 run ci05_pick_place servol_expert --record recordings_servol/pilot/episode_001
pixi run ros2 bag info recordings_servol/pilot/episode_001
pixi run ros2 run ci05_pick_place export_episode recordings_servol/pilot/episode_001 exports_servol/pilot/episode_001
```

Choose an unused path. Run the last two commands with the actual saved name. A bare episode name means the post-release inspection found the full cube footprint inside the target and the cube center within 10 mm of the expected height. `.failure` means the inspection found a miss. `.unknown` means fresh detections could not confirm the outcome. Both completed outcomes can be exported for inspection. Select verified and reviewed successes for imitation training. `.partial` preserves a bag that failed or was interrupted after opening. A partial bag may lack required export events. Keep the bags for review and use a new name for a rerun.

The expert opens the bag after acquiring the target pose and a cube detection. The training grid starts with the PID approach and ends at confirmed opening. Reset and random positioning run outside the episode. The ServoL recorder primes the training interval with the last sample from each observation stream and retains the post-release outcome event. Its continuous RGB recording ends before the inspection, so watch the inspection live if you need to verify the detector's result visually. The exporter uses causal image and feedback samples, with independent freshness masks. It computes ServoL action deltas from dispatched driver joint setpoints, and it labels jaw closure from the issued commands. The 10 Hz grid remains intact when data is stale or a perception wait masks actions. See the [schema and validation snippet](README-sim-trajectories.md#6-check-the-first-episode-before-recording-a-batch).

## Run a batch

Check space on the recording volume before starting. The collector runs until interrupted or it encounters an execution error. An output directory is optional and defaults to `recordings_servol`.

```bash
df -h .
pixi run ros2 run ci05_pick_place collect_servol
```

Each iteration runs `reset_cube -y`, `random_start -y`, then `servol_expert -y --record <episode>`. The collector samples up to five starting views per episode. A start plan rejected before motion or a missing starting or close-view detection uses an attempt. A missing reset cube pose gets a separate budget of five views to retry reset. A completed `.failure` or `.unknown` still advances the batch. A motion error stops it. The loop prints the proposed path before reset, so a failed reset or start can print an episode number without creating a bag. On restart, numbering starts one above the highest existing episode with any recognized suffix.

The separate `collect` command runs the planned `pick_place` expert, writes to `recordings` by default, and uses timed ServoJ for the recorded task. Keep planned, ServoL and simulator exports under distinct roots. Check the RGB, arm, gripper and action masks separately before choosing training data. TurboVLA can represent stale gripper feedback with its freshness input. Octo uses RGB and both trainers honor the ServoL action mask. Compare camera setups on a held-out physical run before treating D405 and ZED data as interchangeable.

## Code and training handoff

The ROS package handles motion, recording and policy execution. [Collection sequencing](../src/ci05_pick_place/ci05_pick_place/collect.py), [the expert](../src/ci05_pick_place/ci05_pick_place/servol_expert.py), [MCAP recording](../src/ci05_pick_place/ci05_pick_place/recording.py), [export](../src/ci05_pick_place/ci05_pick_place/export.py) and [policy deployment](../src/ci05_pick_place/ci05_pick_place/vla_provider.py) are under `src/ci05_pick_place`. Train from exported episode directories using the trainer in the corresponding model workspace. On the lab machine these are `../turbo_ci05` and `../octo_ci05_head`, relative to the ROS repository. Each has its own README, runtime and checkpoints. Use the [TurboVLA and Octo provider commands](../README.md#turbovla-policy-provider) to preview a checkpoint before deploying it.

Legacy reconstruction and experiment outputs on the lab machine are under `/media/vladislav/KINGSTON/VLA_proj`. The archive contains `reconstruction`, `reconstruction_2026-11-23`, and separate simulation and model experiment directories. Bringup and collection have no dependency on that drive. Keep historical assets and dataset provenance with the corresponding experiment.

## Camera and timing

- The ZED SDK configuration captures HD720 at 15 Hz and publishes rectified 640 × 360 images and matching intrinsics. The output preserves the 16:9 aspect ratio at half the capture dimensions. 640 × 360 is this pipeline's configured output size. Legacy D405 episodes use 640 × 480 at 30 Hz.
- The SDK path uses NEURAL depth. The only other ROS `depth_backend` is `sgbm`, which uses OpenCV. Comparing additional ZED SDK depth modes requires a separate capture experiment or node change. Keep the same scene, capture settings and motion when comparing depth or RGB.
- The camera node applies manual exposure and gain, manual white balance and a correction for magenta in muted colors. The node exposes no autofocus control. For blur, compare frames from the same view at rest and in motion. Blur that appears during motion can be investigated by varying exposure in a controlled capture. Record the camera profile with each batch if it changes.
- The expert commands at up to 10 Hz with the same profile when recording and when running standalone. The step limits are 6 mm and 0.035 rad per 100 ms. The RGB capture rate and 10 Hz training grid are separate. Check capture age in exported data, since an image can arrive too late for its decision even when the camera is configured for 15 Hz. The default freshness threshold is 150 ms from capture or measurement.

## Motion and feedback troubleshooting

Start by identifying the failing process in the log. During collection, `reset_cube` uses fixed-orientation native MoveL for translation and checked short MoveJ segments to align the jaws and rotate the held cube at clearance. It offsets the camera first if it starts low without a full cube pose. `random_start` translates with native MoveL and sets its independently sampled wrist roll with MoveJ at the viewing height. A blocked move stops the task at that step. `servol_expert` uses the project's feedback-controlled Cartesian stream. It sends TCP increments through the workspace guard, and the host driver resolves them to joint setpoints sent over ServoJ. Neither `reset_cube` nor `random_start` falls back to timed ServoJ after a native rejection. [Task dispatch](../src/ci05_pick_place/ci05_pick_place/node.py) · [Native driver and path monitor](../src/iimt_ros2_driver/src/iimt_ros2_driver.cpp)

Native MoveL gives the controller one Cartesian endpoint, with a default ceiling of 200 mm/s and 1000 mm/s². SDK path preflight can reduce the profile to meet joint limits along the line. Short distance and acceleration also limit the peak a move can reach. Native MoveJ gives the controller one joint endpoint, with `v=16`, `a=60`, and `j=100` passed directly to the SDK. Checked MoveJ commands allow up to 0.19 rad per axis for multi-joint moves and up to 0.80 rad when only joint6 changes. Use MoveL for translation and expect a stop at each boundary between native moves. Arbitrary planned trajectories require streaming to preserve their waypoints and timing. [Driver parameters](../src/iimt_ros2_driver/config/driver.yaml)

| Symptom | What to check |
|---|---|
| `Controller did not reach standby within 3 s after handoff` | The driver waited for the controller to finish switching modes before issuing a native command. Status 17 is STOP in the SDK. Check whether standby returns at the pendant before restarting. |
| `Native motion start did not settle` | Joint velocity feedback stayed above the standstill threshold or kept interrupting the quiet window. The driver waited up to one second before rejecting the move. Check the velocity and limit in the error. |
| `Native motion start position changed` | The measured joints moved outside the checked start tolerance. Plan again from stationary feedback. |
| `MoveL path check declined before dispatch` | The SDK prediction disagreed with the checked route or the start changed during preflight. Read the rest of the reason. Replan from measured joints. |
| `Native motion left the checked joint path` | The driver measured joint positions more than 0.02 rad from its projected reference along the checked native path. Compare actual motion with that path. The error snapshot's endpoint difference is a separate quantity. A combined translating and rotating MoveL can deviate if the controller schedules translation and rotation separately. |
| `API_Movej failed (returned false); partial transmission possible` | The SDK call failed after dispatch. The observed high-view case returned after about 31.5 s with fresh arm feedback. Check the status at the pendant and confirm the arm is idle. Plan any follow-up from the measured pose. The last reported goal is an intended endpoint. |
| `Missing fresh /joint_states` | The state merger requires fresh `/arm/joint_states` and `/gripper/joint_states`. A gripper Modbus timeout can remove the combined topic even with healthy arm feedback. Check both raw topics and the driver's diagnostics. |
| `Modbus response timeout` | The gripper worker latches the fault and closes the serial port. Check the adapter, cable and gripper power. If the adapter reconnects, restart the host gripper driver or the full bringup once the connection is stable, then verify fresh combined feedback. Stop any independently started gripper node before the full launch. |
| `Starting view: missing fresh` | The error identifies the missing detection. Check the starting view and aligned RGB-D. |
| `Close view: missing fresh cube pose near the coarse center` | The coarse detection guided the arm to the close view. Check the cube top and its depth there. |
| `required view was not confirmed` during retreat | The expert reached its starting view and timed out waiting for a target cue near the saved center. The jaws stay closed. Inspect the scene before choosing a recovery step. |

```bash
pixi run ros2 topic hz /arm/joint_states
pixi run ros2 topic hz /gripper/joint_states
pixi run ros2 topic hz /joint_states
pixi run ros2 topic echo --once /ctag2f90_driver/diagnostics
pixi run ros2 topic echo --once /iimt_ros2_driver/diagnostics
pixi run ros2 topic hz /zed/left/image_rect_color
```

Run the rate checks individually and stop each with Ctrl+C. A topic can have a listed publisher without delivering fresh samples. The arm and gripper should both be idle before running another task. An idle arm status alone does not establish that the gripper is healthy. [State merger](../src/ci05_manipulator/ci05_manipulator/joint_states.py) · [Gripper driver](../src/ctag2f90_driver/ctag2f90_driver/node.py)

For a smoothness comparison, match the start pose, travel direction, distance and speed as closely as possible. Compare measured `/arm/joint_states` and joint velocities through the start, steady motion and stop. For a streamed run, compare `/iimt_ros2_driver/setpoint` against the measured joints and review `feedback_age_s`, read timeouts and missed timer slots. For ServoL, also compare the accepted targets on `/iimt_ros2_driver/servol_accepted` with measured TCP on `/iimt_ros2_driver/servol_tcp`. Native moves dispatch one endpoint, so a streamed setpoint trace is unavailable for those moves. Arm feedback stamps describe host receipt. Joint feedback and transport diagnostics can distinguish stale feedback from a measured path departure, but they do not capture all controller-internal timing. Record any tablet IMU measurements on a known clock before comparing them with ROS traces.

## Hardware observations from 2026-12-03

- Native MoveL looked smooth on the tested path. Some streamed ServoJ and ServoL trials still showed visible jolts. The comparison applies to the tested motions. It does not isolate a universal controller or network cause.
- After a successful reset, a coupled MoveL in `random_start` tripped the path monitor with fresh arm feedback. Splitting translation and rotation got through the retreat and the next MoveL on hardware. The separate MoveJ at the high observation pose then timed out. The fixed-orientation planner used for that comparison accepted a 35% table footprint when it could confirm the cube's visibility. Six routes passed host planning with live SDK kinematics, from the current pose and a low reset-like pose. This check sent no motion commands. Physical execution of those routes was unverified at the time of the check.
- A separate gripper loss coincided with USB serial errors while arm feedback remained live. One host driver restart timed out again. After successful read-only Modbus checks and a second restart, combined feedback returned and remained present during a 12-second check.
- An initial successful ServoL pilot produced a 39-second, 193 MiB bag and 217 training steps. The 150 ms checks accepted 181 RGB steps, all 217 arm steps and 67 gripper steps. All 217 actions were valid. Those counts describe that run. Use the actual masks when assessing later batches. The gripper driver timestamps the beginning of its serial read, which contributes to the age at decision time.

# CI-05 + CTAG2F90-C · ROS 2 Lyrical

```bash
pixi install --locked
pixi run colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
```

Run these commands from the repository root. For commands starting with `ros2`, enter `pixi shell` first or prefix them with `pixi run`. Pixi loads the built ROS packages.

For a first recording, batch collection, and troubleshooting, see the [hardware collection runbook](ci05-collection.md). For export fields and training timestamps, see the [trajectory contract](README-sim-trajectories.md). For the report, see the [SmolVLA experiment record](smolvla-experiment.md) for checkpoint provenance, dataset counts, and verified results.

## Bringup and Foxglove

Start the arm, gripper, configured wrist camera, MoveIt and Foxglove Bridge together:

```bash
pixi run ros2 launch ci05_moveit_config bringup.launch.py enable_motion:=true
```

For observation only, omit `enable_motion:=true`. For mock drivers without a USB camera, use `mode:=mock camera:=false`. For ServoL collection, teleop or policy execution, start the following **instead** once the table has been taught:

```bash
pixi run ros2 launch ci05_moveit_config bringup.launch.py enable_motion:=true enable_servol:=true
```

Use one bringup per robot. Stop the observation launch and any standalone camera, bridge or driver before switching modes. Duplicate drivers publish conflicting motion diagnostics and can hold the gripper serial port.

The installed mount uses the ZED 2i. Its 2026-12-01 ChArUco calibration is in [mount.yaml](../src/ci05_manipulator/config/mount.yaml). The left rectified image is `/zed/left/image_rect_color`, and the matching TF frame is `zed_left_rectified_optical_frame`. The table calibration, detector, experts, dataset recorders and VLA use the ZED streams. The episode exporter also reads synchronized D405 recordings that meet the export metadata requirements.

On the Ubuntu 24.04 CUDA 12 laptop, install the native Stereolabs SDK with `bash tools/install-zed-sdk.sh`. Pixi installs its matching PyZED wheel and activates the native libraries. The desktop user needs read/write access to the ZED camera and its USB/HID controller. The first NEURAL run may take longer while TensorRT prepares the model.

Bringup starts `/zed_stereo_depth` from the `ci05_manipulator` package. For a camera-only session, run `pixi run ros2 run ci05_manipulator zed_depth_ros` with the device free. The default SDK backend publishes synchronized rectified RGB, camera intrinsics and NEURAL optical depth at 640 × 360 from HD720 at 15 Hz. Use Foxglove Image panels on `/zed/left/image_rect_color` and `/zed/depth/color`. For processing use `/zed/depth/image` (32FC1, meters, NaN for missing depth) and `/zed/left/camera_info`. The OpenCV backend remains selectable with `--ros-args -p depth_backend:=sgbm`.

The SDK backend applies and reads back the lab capture profile on opening the camera. Exposure is 48 and gain is 27 in ZED SDK units, white balance is 4700 K, gamma is 1 and sharpness is 0. Auto exposure/gain, auto white balance, image enhancement, self-calibration on open, depth stabilization and hole filling are off. Both confidence thresholds are 100 and saturated-pixel removal is off. Depth comes from the NEURAL stereo model running in FP16 on the GPU. Its internal processing and stereo rectification are part of the depth pipeline.

Before publishing color, the SDK backend reduces the magenta cast in muted colors such as the gray floor. The RGB topic and point-cloud colors use the same corrected image.

In Foxglove, open a **Foxglove WebSocket** connection to `ws://localhost:8765`, or use the bringup computer's LAN address from another machine. In the **3D** panel choose `base_link` as the display frame, add a URDF layer sourced from `/robot_description`, and enable:

- `/ci05_workspace/markers` for the physical tabletop outline (cyan), permitted TCP projection (orange), and measured TCP projection. The point is green inside the orange rectangle and red outside.
- `/zed/points` for the ZED wrist point cloud. Select the `rgb` field for camera colors. The D405 publishes its cloud on `/camera/d405/depth/color/points`.
- `/ci05_vision/cube` and `/ci05_vision/target` for the detected poses.
- `/planned_tcp_path` for the latest planned TCP route.

The bridge also exposes TF, joint states, diagnostics and native MoveIt topics.

## Offline Pilz preview

With the live launch stopped, run the preview stack and connect Foxglove at the same address:

```bash
pixi run ros2 launch ci05_moveit_config preview.launch.py
```

Request a plan in another terminal:

```bash
pixi run ros2 run ci05_moveit_config preview LIN
pixi run ros2 run ci05_moveit_config preview PTP
```

Both plans use the saved joint pose in ROS domain 87. LIN lowers the TCP by 60 mm. PTP moves it 150 mm along base +Y. The offline launch uses simulated joint states.

## Live motion tests

With the combined bringup running, the table calibrated, and empty jaws, run `pixi run ros2 run ci05_moveit_config test_lift` for a 10 mm lift or `pixi run ros2 run ci05_moveit_config test_ptp` for a 20 mm move toward the table center along base Y. Inspect the planned TCP path in Foxglove before confirming. Both tests report measured displacement.

## Cube and target detection

Place the 40 mm red cube and the [printed target](cube-target-a4.pdf) (90 mm inner side) on the calibrated tabletop. Aim the camera at the top face of the cube and the black target border. Detection uses color, aligned depth and TF at image time. For the initial approach, `/ci05_vision/approach_center` gives the median 3D point of the largest red region whose 3D center is compatible with the taught tabletop, shifted down by half the cube height. The close-range cube pose and the target pose require consistent measurements in at least 6 of the last 10 frames. The stamped poses in `base_link` give the cube center (`/ci05_vision/cube`) and paper center (`/ci05_vision/target`). Square yaw is defined modulo 90°. Publication stops when detection is lost. Use the message timestamp for freshness.

The permitted TCP projection extends 50 mm beyond each calibrated table edge along the table axes. Task motions and live motion tests check the interpolated path against this rectangle. Object placement and detection use the physical tabletop.

The ROS arm model and trajectory driver limit wrist roll (`joint6`) to ±95° from its joint zero. ServoL budgets braking distance to ±94.5° to allow for wrist tracking error. Verify camera and gripper cable slack for the expanded range before hardware use.

## Pick and place

Start with the calibrated table in place (see `reset_cube --teach` below). With the combined bringup running, start the task in a second terminal:

```bash
ros2 run ci05_pick_place pick_place
```

Start with empty jaws and both the red cube and the paper target visible. Keep the scene fixed throughout the survey and demonstration. The node saves the target position from the starting pose, visits the cube for a close-range observation, and returns directly to the original joint pose. It plans and previews pickup, lift and placement in Foxglove before starting the demonstration.

After grasp the TCP rises 40 mm (at least 50 mm above the transit plane) and joint6 unwinds to zero. To uncover the target the TCP then moves back toward the table edge nearest the base while continuing to rise. Each additional 20 mm of height adds up to 20 mm of retreat, clipped to leave 50 mm of edge clearance. The planner tries increasing heights up to 300 mm above the transit plane. Lift, retreat, approach to the target and descent form one blended trajectory with joint6 held at zero after the initial lift. At entry to the blend toward the target, the wrist camera must already have seen a target corner and parts of both adjoining edges for 250 ms, clear of the jaws and held cube. This test uses the final commanded trajectory and covers one 10 Hz decision interval plus a 150 ms frame age. If the target cannot be revealed on a feasible path, the task skips that layout before recording. Pickup TCP height is 7 mm above the refined cube center. The collision box and clearance checks follow the three-corner plane throughout the path. Reset samples the destination height on that plane at its new XY. For MoveIt the attached cube’s bottom face is inset by 0.2 mm so resting contact permits lift-off. A separate path check uses the full 40 mm cube. Both tasks aim to release with the cube bottom 15 mm above the destination. The demonstration inspects the destination. Reset picks from the refined view and transfers directly to its sampled release pose. Confirmations affect pauses only. Contact, collision, surface and measured jaw-width checks apply during transfer.

To save an episode from the project directory:

```bash
pixi run ros2 run ci05_pick_place pick_place -y --record recordings/episode_001
pixi run ros2 bag info recordings/episode_001
```

Recording starts after the survey, before pickup. MCAP stores wrist RGB, color intrinsics, separate arm and gripper states, gripper diagnostics and commands, the robot description, goal UUIDs, accepted trajectories, driver timing and ServoJ setpoints. Depth remains available to the expert. Bag receipt times use the recorder callback clock. Image headers carry camera timestamps. The training interval ends at confirmed release. Inspection and the estimated outcome (success, failure or unknown) follow in the same bag. For new lift demonstrations, episode.json names the causal RGB image at the turn toward the target under `turn_observation`, along with its row and validity. Inspect the turn image for a recognizable target corner. The bag retains post-release RGB for reviewing the recorded outcome. Interrupted writes retain the `.partial` suffix.

Export a new-format recording to an unused directory:

```bash
pixi run ros2 run ci05_pick_place export_episode recordings/episode_003 training/episode_003
```

Each row in `steps.npz` contains decision time, RGB timestamps and validity, measured arm and gripper positions, and seven actions. Arm and gripper samples are selected independently by receipt time at the same decision grid, with measurement timestamps and freshness masks for each stream. The full field list and validation example are in the [simulator recording contract](README-sim-trajectories.md). Load the RGB PNG named by `receipt_ns`. At time t the exporter selects the last frame received by t. At the default 10 Hz it evaluates nominal joint trajectories at t and t + 100 ms using each driver's UUID-matched nominal start, then computes the relative transform in the starting TCP frame. Action columns are translation (m), rotation vector (rad) and desired gripper closure at the end of the interval (0 open, 1 close). Endpoints are held between trajectories. New recordings use zero trajectory advance. Each bag supplies its own nominal start for export, including recordings collected with 330 ms of advance. Rows with negative frame age or age above `--max-age-ms` (default 150) have `valid=False`. Train on reviewed successful episodes and chunks containing only valid rows. `episode.json` contains phase times, task text and the detector's result. Planned bags that lack the nominal trajectory origin cannot be exported.

Pilz starts at 100% velocity and acceleration scaling. Streamed paths are retimed against the driver's joint velocity, acceleration and step limits, with a TCP ceiling of 720 mm/s and a joint jerk ceiling of 7680 degrees/s³. During recorded pickup and carry the TCP ceiling is 60 mm/s, the joint speed ceiling is 0.35 rad/s per joint, and joint acceleration and jerk are capped at 25% and 12.5% of the normal limits. The target visibility window and recorded turn timestamp use the final carry timing. Gripper speed is 100% with a 20% torque setting.

Unrecorded `pick_place` can select native commands for compatible stopped segments. Curved paths, blends and movements inside planned episode bags use timed ServoJ. Native MoveL defaults to up to 200 mm/s and 1000 mm/s². The driver can reduce both for paths that demand higher joint rates. Before dispatch it checks the line and rotation in the controller's TCP frame and compares SDK IK samples with the checked joint path.

Native MoveJ allows up to 0.19 rad per axis for multi-joint moves and up to 0.80 rad when only joint6 changes. The raw settings are `v=16`, `a=60`, and `j=100`. These values are passed to the SDK. Actual TCP speed depends on the move and configuration. The driver monitors feedback for measured arrival and handles stops during native execution.

The driver checks for standby before the first native move in a session. After streamed motion has settled, it sends Stop and clears the controller queue if the controller is still in automatic mode, then verifies standby before dispatching a native move.

`random_start` and `reset_cube` use native controller commands exclusively. They solve and collision-check the controller's tool-frame lines before dispatch. Reset uses fixed-orientation MoveL for translation and checked short MoveJ segments for wrist turns. It monitors grip contact throughout lift, rotation and carry. If only a coarse cube center is available, reset uses one MoveL to get a closer view. The [motion troubleshooting guide](ci05-collection.md#motion-and-feedback-troubleshooting) describes how to interpret path and execution errors.

### Continuous collection

With bringup running and the table calibrated, start with empty jaws and run:

```bash
pixi run ros2 run ci05_pick_place collect
```

Each cycle resets the cube and moves to a random starting view with `reset_cube -y --next-start`, then records `pick_place`. A missing reset cube pose triggers one retry from a random view. Pick survey misses trigger another starting view. A rejected pickup approach gets one further attempt from a new view. A survey miss or pickup rejection on that attempt ends collection. If the lift cannot reveal the target before the turn, the collector resets the cube and retries the same episode number. Other reset, planning, motion or recording failures end the loop. Ctrl+C stops collection. The optional directory defaults to `recordings/`. Numbering starts after the highest existing episode number, including recognized outcome suffixes.

## Reset the cube between episodes

Stand facing a long edge. Place the target cut along the dashed 106 mm square at the far-left corner, with the two paper edges flush with the table edges. With `detect` running, point the wrist camera at the entire target and the surrounding table edges. Hold it still and confirm:

```bash
ros2 run ci05_pick_place reset_cube --teach-footprint
```

The detected square and surrounding depth establish the XY footprint. Teaching the footprint again clears the previous plane. Depth around its four sides identifies the two inward directions. The tabletop measures 1.22 × 0.62 m. Reset samples cube centers with a 100 mm inset from the edge nearest the robot base and from both lateral edges. The opposite edge has a 50 mm inset. Each commanded MoveL retains its native path checks. Calibration is saved in `~/.config/ci05_pick_place/workspace.json` (or under `XDG_CONFIG_HOME`). Repeat if the work surface or robot base moves.

With the XY footprint taught, run `ros2 run ci05_pick_place reset_cube --teach` to fit a tabletop plane. Print the [A4 ChArUco board](charuco-a4.pdf) at 100% scale and check that one square measures 35 mm. Lay the whole sheet flat near each of three distinct corners. The board center supplies the sample point, so its edges can sit back from the corner. Aim the wrist camera manually, keep a similar orientation at each corner and answer `y` when stationary. The script measures 12 fresh RGB poses per corner using image-time TF. A failed measurement can be retried in place. The measured plane is saved in `table_plane` and shown as the cyan outline in Foxglove after the marker node loads this version. Use `ros2 run ci05_pick_place reset_cube --check-plane` at the unused fourth corner for an independent signed height residual. The RGB target projection, MoveIt collision box, link and cube clearance checks, ServoL driver and safety layer use this plane across the XY footprint. Restart bringup after calibration to reload the ServoL workspace.

Keep the combined bringup running for reset and random start. After recording a successful pick-and-place episode, aim the camera at the cube and run:

```bash
ros2 run ci05_pick_place reset_cube
```

Start with open jaws. When the detector has a coarse cube center, reset uses one fixed-orientation MoveL to get closer if it still needs a full pose. If the wrist starts low without a detection, the same move can look over the last placement area. Reset waits for a new full pose before grasping. Reset samples one destination uniformly from the part of the inset table that lies 150–300 mm from the measured cube center in XY. It moves to grasp height, closes the jaws, lifts straight up, moves straight to the sampled release pose and opens the jaws. Before approach, reset aligns the open jaws using short MoveJ segments, lifting first if it starts close to the table. After lifting the cube, it applies the sampled yaw between −45° and +45° with a joint6 MoveJ at clearance. Near a wrist limit, it chooses an equivalent square-cube orientation to leave room for the placement line. The final placement MoveL keeps that orientation. Pass `--next-start` to append the same starting-view sequence as `random_start`. Use `-y` to skip step confirmations. Keep resets outside the recorded task episode.

## Random starting view

After resetting the cube and before starting the next recording, run:

```bash
ros2 run ci05_pick_place random_start
```

The command uses a checked MoveL at a fixed orientation to approach the overview position. Checked MoveJ segments at clearance finish the lift and set the camera angle. It samples a small range of positions near the base-facing side, with the camera 800–820 mm above the aim point. The planned endpoint must show at least 70% of the tabletop and keep joint6 within ±12° of zero. A freshly detected paper target must fit in the frame and clear the jaws. Pass `-y` to skip confirmations.

## Wrist model

The connector seats 5.78 mm over the flange. The metal spacer is 12.6 mm thick with an assumed diameter of 75 mm. The gripper base is 57.51 mm from the flange face and rotated through 90°. See [mount.yaml](../src/ci05_manipulator/config/mount.yaml).

The ZED left optical frame is mounted to the flange using the hand-eye calibration in `mount.yaml`. The rectified image and depth share the `zed_left_rectified_optical_frame` transform.

Verify the seating and TCP for motion planning. Gripper kinematics and camera pose are approximate. Isaac physics has yet to be validated.

## VLA Cartesian servo

Start the combined bringup with `enable_servol:=true` and a taught table. To exercise the complete arm path with a simulated arm, use the isolated smoke test below. It supplies its own table calibration and positions the mock in a nonsingular starting pose.

```bash
pixi run python tests/ros_servol_smoke.py
```

For a first hardware probe, use a stationary arm well inside the calibrated footprint, with a clear path upward and the operator at the pendant. Verify that any running pendant program permits external arm commands. Start one hardware bringup with `enable_servol:=true enable_motion:=true`. The following commands are separate operator steps.

```bash
pixi run python tools/servol_probe.py          # read TCP, table clearance and driver status
pixi run python tools/servol_probe.py --move   # one +2 mm base-Z target, then observe for 2.2 s
```

The probe prints the controller acknowledgment, ServoJ setpoint count, measured final XYZ delta and peak upward travel. The single command expires under the normal 200 ms watchdog. Hardware tracking delay can reduce the measured travel. If Stop/Clear faults, check the robot at the pendant before another attempt.

The topic chain for the real and mock controllers is the same.

| Topic | Message | Contract |
|---|---|---|
| `/vla/tcp_delta` | `geometry_msgs/msg/PoseStamped` | One relative motion over 100 ms. Stamp with the decision time in ROS time. Frame is `gripper_tcp`. Position is local XYZ in metres. Orientation is the unit quaternion corresponding to the policy's local rotation vector in radians (identity for pure translation). |
| `/iimt_ros2_driver/servol_tcp` | `geometry_msgs/msg/PoseStamped` | Measured TCP in `base_link`, computed from actual joint feedback and the assembled URDF. |
| `/iimt_ros2_driver/servol_target` | `geometry_msgs/msg/PoseStamped` | Safety-layer output in `base_link`, with the original decision timestamp. The controller consumes this absolute target. |

The policy publishes the first action from each fresh RGB window to `/vla/tcp_delta` at 10 Hz. Create a depth-1 publisher on the policy node and send the first decoded action after each inference. Carry the original decision timestamp through inference.

```python
from geometry_msgs.msg import PoseStamped
from scipy.spatial.transform import Rotation

publisher = node.create_publisher(PoseStamped, '/vla/tcp_delta', 1)

def publish_arm_step(action, decision_stamp):
    msg = PoseStamped()
    msg.header.frame_id = 'gripper_tcp'
    msg.header.stamp = decision_stamp
    msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, action[:3])
    q = msg.pose.orientation
    q.x, q.y, q.z, q.w = Rotation.from_rotvec(action[3:6]).as_quat().tolist()
    publisher.publish(msg)
```

The seventh action value is the separate gripper command. SmolVLA inference and jaw commands are handled by the policy provider.

The safety node starts the stream from measured TCP at or before the decision. Consecutive deltas accumulate from the last controller-acknowledged target (`/iimt_ros2_driver/servol_accepted`), which preserves nominal trajectory increments while the joints catch up. A gap over 150 ms or a missing acknowledgment starts the next delta from feedback. Target lead over measured TCP is limited to 72 mm and 0.1 rad before clipping XY in the calibrated table axes and clamping Z above the taught surface. The driver enforces the 50 mm XY extension. The safety node clips target commands 5 mm inside that limit by default (45 mm beyond the physical edge) and lifts any lower target until the TCP and the modelled gripper clear the taught surface by 5 mm. Hardware bringup gives the safety node and driver the same gripper envelope, sampled over the full jaw opening range. A new table teaching takes effect after relaunch. Commands and their reference poses each have a 150 ms freshness limit. Duplicate commands do not refresh the target.

The driver interpolates each new Cartesian target over 100 ms. It blends the requested Cartesian velocity through two first-order stages before resolving it with the damped URDF Jacobian at the ServoJ rate (125 Hz by default). Each stage uses `servol.velocity_smoothing_s` (16 ms by default, zero for an unfiltered comparison). Repeating an identical target keeps the stream alive while the controller settles at that position. The driver limits joint velocity, acceleration, position and step, checks the measured TCP and gripper and the swept commanded joint step against the calibrated table, and checks for singularities. When a requested ServoL joint step approaches the table boundary, the driver shortens the step while respecting joint acceleration limits. If no such step fits, it stops the stream without latching a table-boundary fault and waits for a new target. Measured penetration and failed hardware stops still latch faults. Running trajectories and ServoL have exclusive use of the arm. At the 200 ms watchdog deadline, the driver stops pursuing the expired target. With fresh feedback it brakes within the same joint and swept clearance limits. Once feedback shows at least 100 ms at rest and outstanding ServoJ positions match within 0.0005 rad or the tighter configured goal tolerance, the driver goes idle. A fresh target can restart the stream. After 500 ms of braking, the driver continues a fixed hold only while fresh, quiet feedback matches the endpoint. This gives the one-second command history time to drain. The driver invokes SDK Stop/Clear if a checked braking step fails, feedback becomes stale, the arm fails to meet the hold condition after 500 ms, or the stop is still unconfirmed after 1.6 s. A failed Stop or Clear latches a driver fault.

ServoL uses the latest measured joints. The differential IK slows the command stream as its lead approaches 0.08 rad (`servol.max_joint_lead_rad`) and resumes advancing as feedback catches up. A joint tracking difference during streaming does not trigger Stop/Clear. For the idle watchdog it checks the latest command and any recent setpoints that measured feedback has yet to confirm in order. Planned joint trajectories also run without a default in-motion tracking abort (`path_tolerance: 0.0`). ROS action clients may request a positive path tolerance per joint. The driver confirms a stationary endpoint within the goal tolerance before reporting success. The separate `trajectory_advance_ms` setting defaults to zero on this arm.

On a mock replay of hardware episode 001, all 233 recorded expert arm commands passed the filter. With the original Cartesian deltas at 10 Hz and scale 1, sampled TCP position error relative to the nominal demonstration was 0.34 mm median and 1.94 mm maximum. This replay exercised arm motion with no object physics.

The hardware guard covers the TCP and modelled gripper meshes. Collision checks for the carried cube and other arm links and measurement of physical stopping distance require separate validation.

### ServoL pick-and-place expert

Start from the demonstration view with open, empty jaws and both the stationary cube and printed target in view. Use the hardware bringup with `enable_servol:=true enable_motion:=true` and the taught table. Keep the VLA provider and teleop closed. Start one expert episode from a second terminal.

```bash
pixi run ros2 run ci05_pick_place servol_expert
```

Confirm once, or pass `-y` to start immediately. The expert saves the starting wrist pose and a fresh RGB-D target pose. One PID approach points TCP +Z from the measured wrist position toward the cube, then blends to the grasp orientation as the jaws approach. If only a coarse cube center is available at startup, the same PID brings the camera closer and switches to the grasp as soon as a fresh full cube pose arrives. If the camera reaches the close view first, the expert waits there for up to three seconds for that pose. The measured tabletop plane sets the clearance for jaw closure. The expert confirms the grasp pose in three consecutive TCP measurements before closing.

After confirmed contact, the expert lifts and retreats toward the starting pose. Once the held cube clears the tabletop, a fresh partial or full target detection near the saved target center triggers placement. The position and orientation PID points the tool toward the saved target center as it approaches. Near the target it blends to the wrist-neutral release pose, then opens the jaws after confirming arrival. Look-at tilt is limited to 15 degrees from the final orientation. If the cue is still missing at the starting pose, the expert holds for up to three seconds and exits with the jaws closed.

The expert publishes local TCP increments on `/vla/tcp_delta` at up to 10 Hz. Each step advances from the last acknowledged reference, with limits of 6 mm and 0.035 rad per 100 ms. The same profile applies from the initial grasp approach in recorded and standalone runs, with velocity ramps of 0.15 m/s² and 0.75 rad/s². Measured TCP feedback controls approach height and confirms arrival. The driver and table guard also limit motion. Position gains default to `--kp 2.5 --ki 0 --kd 0.05`. The rotation gains inherit these values and can be overridden with `--rot-kp`, `--rot-ki` and `--rot-kd`. During jaw motion and while waiting for a detection, the expert periodically sends an acknowledged zero increment to hold position.

```bash
pixi run python tests/ros_servol_expert.py
```

### Collect ServoL demonstrations

Run the combined hardware bringup with `enable_servol:=true enable_motion:=true`, camera and planning enabled. From a second terminal start the collection loop.

```bash
pixi run ros2 run ci05_pick_place collect_servol
```

Each iteration runs `reset_cube -y`, then `random_start -y`, then the ServoL expert. The collector tries up to five sampled starting views per episode. It samples another view if the start plan is rejected before motion or the expert cannot get the required cube or target detection. If a ServoL command times out during the approach, the collector can try another view after the driver confirms idle and the gripper reports open jaws. If reset cannot get the cube pose, reset recovery has its own five-view budget. Pass a directory as the positional argument to override `recordings_servol`. Ctrl+C interrupts collection. Driver faults, unconfirmed stops and command timeouts after the grasp command end the loop. A bag already opened for recording retains its `.partial` suffix. Completed episodes use `episode_NNN` for verified placement, `.failure` for a known miss, and `.unknown` for an inconclusive inspection. All four names reserve the episode number. The printed path alone does not indicate that a recording has started.

```bash
pixi run ros2 run ci05_pick_place export_episode recordings_servol/episode_001 exports_servol/episode_001
```

The training interval starts with the PID approach after the starting observations and ends at confirmed opening. The expert then uses one fixed-orientation MoveL to a nearby inspection view. The recorder retains a priming sample per observation stream for the first decision. It records wrist RGB, arm and gripper feedback, gripper commands, requested TCP deltas, accepted TCP targets, measured TCP and driver joint setpoints. The exporter samples the last dispatched setpoint at each grid boundary on its SDK command timestamp and computes local TCP deltas by forward kinematics. The gripper label uses the issued command. RGB and joint observations use causal receipt times on the same 10 Hz grid as planned demonstrations.

ServoL exports add a boolean `action_valid` mask. It excludes intervals overlapping a stationary wait for a target detection or missing command coverage. The time grid and real jaw motion are preserved. Use this mask to exclude invalid training targets, including future actions in a chunk. Use separate output roots for planned and ServoL batches that share episode numbers.

### Supervised SmolVLA evaluation

First follow the [model setup](../README.md#run-one-prediction) and cache the backbone by running inference offline from ROS. The default evaluator checkpoint is `weights/all_real` for compatibility with the earlier experiments. Pass `--run-dir weights/combined_6k` for the final model. Run every command from the repository root.

Recalibrate after moving the table. Use one observation bringup with motion disabled and depth enabled. Run `pixi run ros2 run ci05_pick_place reset_cube --teach-footprint` if XY or yaw changed. This clears the old plane. Measure three corners with `--teach` and check the unused corner with `--check-plane`. Review the residual and restart bringup to load the new plane. The evaluator checks the calibration against both running ServoL nodes. It cannot detect a physical table shift.

Stop other command sources including the standalone provider, teleop and collectors. Keep the work area clear and the operator at the pendant. Start one motion bringup in a terminal.

```bash
pixi run ros2 launch ci05_moveit_config bringup.launch.py \
  enable_motion:=true enable_servol:=true \
  zed_depth:=true zed_fps:=30 zed_exposure:=75 zed_gain:=45
```

In another terminal, with open empty jaws and the cube and target visible, run one attended trial. `--execute` authorizes automatic setup, policy motion and recovery. By default the series runs without further prompts. Use the pendant for emergency stops.

```bash
pixi run ros2 run ci05_pick_place eval_smolvla --run-dir weights/combined_6k --execute --trials 1 --timeout 60
```

#### Choose the paper position for each trial

Use the same ROS domain in both terminals. With the bringup above running and the workspace clear, run the following command from `ci05_robot` in an interactive terminal.

```bash
pixi run --locked ros2 run ci05_pick_place eval_smolvla \
  --run-dir weights/combined_6k \
  --output evaluations_smolvla/manual_target_006000 \
  --trials 15 --timeout 60 --manual-target --timed-turns --execute
```

1. **The robot moves before the first prompt.** The evaluator resets the cube automatically, moves to the raised overview and checks for idle feedback and open jaws.
2. Wait for the target placement prompt. The terminal pause provides no physical interlock. Follow the cell's safeguarding procedure before accessing the work area. Keep the arm and cube in place and choose a paper position on the calibrated table visible to the wrist camera.
3. Once everyone is clear and the cell is ready, type the displayed command, such as `start 1`. Type `q` to end the series. The evaluator checks the arm pose, workspace and fresh feedback again. The operator wait is logged as `target_wait_s` and excluded from the policy budget.
4. Stay clear through the policy, recovery, return and **next automatic reset**. Wait for the next prompt before changing the target.

`--manual-target` enables `--optional-target`, `--full-duration` and `--local-only`. Automatic reset still needs a measured cube. The policy uses live wrist RGB and measured state. Neither paper detection nor cube-to-paper distance gates the policy. Start detections are optional metadata. Placement is scored from the return view without a separate motion toward the paper. If a release cannot be verified visually, the result is unknown. A hidden or unreachable target can still lead to a failed trial. The calibrated table, gripper, feedback and motion protections remain active.

#### Evaluation options

The worker loads the selected checkpoint once with fast attention, one denoising step and one action per fresh observation. The evaluator resets the cube, samples an overview and saves the measured start joints. Use `--skip-reset` for a manually arranged first trial from a raised overview with a neutral wrist. Only trial 1 skips reset. Depth computation pauses during inference. The policy clock excludes reset, inspection and return. A release command, confirmed empty closure or deadline ends policy commands. The evaluator waits for the ServoL watchdog and fresh idle feedback before recovery.

Automatic reset samples the calibrated tabletop. To narrow the sampling region, supply `--reset-near X Y` in metres in base coordinates. Each anchor restricts random sampling to ±20 mm along the two table axes. The preferred anchor rotates by trial. If no sample fits, the evaluator tries the remaining supplied anchors in cyclic order before grasping. It stops if none satisfy the 150–300 mm travel range, table margins and target clearance. The trial JSON records `preferred_reset_near` and the selected `reset_near`. The paper may be temporarily occluded while resetting. By default both objects must be detected before the model runs.

With `--full-duration`, the policy can retry after a missed grasp or release. **Expect further arm motion after the jaws reopen.** The policy waits for each gripper command to settle while the trial clock continues. The normal end reason is `timeout`. Hardware, feedback and motion checks can interrupt the run earlier. If the last policy command opened the jaws and they are confirmed open at timeout, placement is inspected after the deadline. A confirmed success requires a measured lift on the grasp immediately preceding that release. A cube still held at the deadline goes through normal recovery and counts as a failure.

With `--optional-target`, setup can proceed if the paper is missing or close to the cube. Reset sampling still respects the table and reset travel limits. The starting view still needs a measured cube or coarse cube center. If no target is observed, the evaluator checks placement from the return view after release. Missing placement evidence still counts as unknown. Record the setup option when comparing results, as some trials can begin with the cube already on the paper.

The optional `--timed-turns` flag selects the streamed joint trajectory action for short checked turns in evaluation setup and return. It keeps the joint span and path checks, applies reduced-speed timing and keeps the interruptible action for contact monitoring. Linear setup and recovery motions continue to use checked MoveL. The flag does not affect the policy's ServoL actions. No failed native command is automatically retried.

For repeated trials, `--fast-reset` implies `--timed-turns` and streams each straight joint turn as one continuous ServoJ trajectory. Each turn starts and ends at rest, spans at most 90° per joint and respects the configured span between waypoints. The planner checks the interpolated path and applies the same reduced speed and acceleration limits. The evaluator monitors grip contact and can interrupt a turn during carry.

Between trials, fast reset skips the trip back to the saved overview when inspection measured both objects, the cube is still visible and the idle arm has open jaws with the TCP 100–300 mm above the table. The next reset measures the cube again. The evaluator still lifts clear after release and samples a new overview before each policy run. It uses the usual return after the last trial, a timeout, a missed grasp or an incomplete inspection. In `summary.csv`, `return_skipped=next_reset_from_inspection` marks an intentional skip. Compare `setup_s` and `total_s` across runs. The policy budget still applies to `duration_s` alone.

The `--local-only` option stops on model steps above 20 mm or 0.1 rad or a request to release a confirmed grasp above 90 mm. The previous 120 mm radius around each object has been removed. Low transfers and timeout recovery can occur between distant objects. The calibrated workspace and table checks still apply. Reset anchors are optional. During jaw closure the local probe pauses arm commands until contact or an empty grasp is confirmed. These limits apply to sampled policy steps and do not check for collisions between the fingers and the cube. Native moves use their own planner checks. Log this option when reporting results.

Timeouts and empty grasps count as failures. On timeout with confirmed contact, recovery attempts to lower vertically over the current XY, open near the table and lift clear. The held-cube check assumes a 40 mm half-extent around the TCP. It cannot measure the true grasp offset. Recovery refuses an edge distance below 90 mm, excessive tilt, ambiguous feedback or a rejected path. A fault or interruption stops the series without forcing a return. Inspect the robot and any held object before restarting.

For success the policy must achieve confirmed contact, at least 35 mm of measured TCP rise after contact, and release. A fresh vision check must show the entire 40 mm cube inside the 90 mm target within 10 mm of the expected center height. Missing placement evidence is marked `unknown`. Contact and TCP rise are proxies for pickup. Review the video for slips. By default the arm returns to the saved overview after a normal trial. Review the first result before increasing `--trials`.

Each `evaluations_smolvla/<session>/` contains checkpoint SHA-256 and workspace in `session.json`, trial rows in `summary.csv` and counts in `summary.json`. The confirmed success rate includes unknown and interrupted policy trials in the denominator. Setup errors are separate. Trial directories contain `result.json` with timings, actions and measured TCP samples, wrist stills and a 10 fps `policy.mp4` excluding automatic recovery. Use `--no-video` to skip encoding. The optional isolated mock check is `CI05_TEST_EVAL=1 pixi run python tests/ros_servol_smoke.py`.

Published predictions include a ROS dispatch timestamp, whether the evaluator observed a matching driver acknowledgment, and `table_raise_mm` from `/servol_safety/table_correction`. This is the upward correction applied by the Python table guard after lead and XY limits. It excludes any subsequent driver braking. A missing sample is null. For an offline CSV run `pixi run python tools/analyze_smolvla_clearance.py evaluations_smolvla/<session>/trial_* > clearance.csv`. The analysis assumes the installed gripper geometry and the hardware margin of 5 mm. It matches published steps to the nearest recorded TCP sample within 100 ms. The estimated correction starts at that measurement and may differ from the live projection from the last accepted target.

### SmolVLA policy provider

From this repository, start calibrated ServoL bringup for live inference. Run this in its own terminal if bringup is down.

```bash
pixi run ros2 launch ci05_moveit_config bringup.launch.py \
  enable_motion:=true enable_servol:=true \
  zed_depth:=false zed_fps:=30 zed_exposure:=75 zed_gain:=45
```

Open the jaws and start with the cube and target visible. Run the provider from a second terminal.

```bash
HF_HUB_OFFLINE=1 CI05_SMOLVLA_FAST_ATTENTION=1 CI05_SMOLVLA_DENOISE_STEPS=1 \
pixi run ros2 run ci05_pick_place vla_provider --ros-args \
  -p run_dir:=weights/combined_6k \
  -p execute:=true
```

The provider defaults to fast attention and one denoising step. It applies the first action from each prediction on the 10 Hz decision grid using fresh 640 × 360 wrist RGB and measured arm joints. The [policy directory](../smolvla_ci05) contains the worker and its Python launcher. Use `model_dir` and `smolvla_python` to point to a different runtime.

Set `execute:=false` for preview on `/vla_provider/tcp_delta` and `/vla_provider/gripper_target`. In live mode each fresh, eligible prediction sends the arm step and the current jaw target in the same cycle. A single prediction can open or close the jaws. The provider skips targets already reached and does not retarget a moving gripper. The ServoL table guard checks the arm step separately, so a jaw command can execute even if the driver rejects the arm step. Arm acknowledgments still control holds and the evaluation watchdog.

Existing DAgger bags can still be exported with `export_episode`. The exporter keeps completed expert corrections as training labels.

### Keyboard teleoperation

With the ServoL bringup running and motion enabled, open the keyboard window from a second terminal.

```bash
pixi run ros2 run ci05_pick_place servol_teleop
```

All six keys use the gripper TCP frame. W/S advance toward the fingertips or retract along tool +Z/−Z. With the fingers pointing down, W approaches the table. A/D translate along tool +Y/−Y. Q/E roll about tool +Z/−Z through the TCP. The safety layer projects each target into the calibrated tabletop workspace. Translation is 2 mm and rotation is 1° per 100 ms command. Diagonal translation has the same speed as a single axis. The focused window accepts English and Russian keyboard layouts. Releasing all keys sends zero increments for up to 1.5 s so the arm can settle at the last accepted target. Pressing another jog key resumes movement immediately at the next command tick. Switching windows or exiting with Esc ends publication immediately. The controller's 200 ms watchdog handles the end of publication. The window uses the same `/vla/tcp_delta` safety input and supports one active publisher on that topic.

## Gripper slider

Run separately from manipulator bringup, one command per terminal. The slider commands immediate motion. Keep the jaws clear.

```bash
ros2 launch ctag2f90_driver gripper.launch.py enable_motion:=true allow_retarget:=true
ros2 run rqt_gui rqt_gui --standalone ctag2f90_rqt.plugin.GripperPlugin
```

0 is open and 9000 is closed. The slider sends goals at up to 5 Hz. Full opening has previously triggered `alarm=32`, which blocks the driver. Restarting the driver does not clear a device alarm.

## Configuration and interfaces

- Arm IP and limits — [driver.yaml](../src/iimt_ros2_driver/config/driver.yaml).
- Gripper serial port, speed and torque — [driver.yaml](../src/ctag2f90_driver/config/driver.yaml).
- Joint feedback — `/joint_states`, containing `joint1` through `joint6` and `gripper_joint`.
- Arm action — `/iimt_group_controller/follow_joint_trajectory`.
- Gripper command — `/ctag2f90_driver/command`, a `std_msgs/msg/UInt16` in the range 0–9000.

Export the assembled URDF and meshes to an empty directory with `ros2 run ci05_manipulator export_urdf /tmp/ci05_with_gripper`.
Run the hardware-free test suite with `pixi run bash tools/test.sh`.

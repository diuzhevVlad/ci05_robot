# CI-05 + CTAG2F90-C · ROS 2 Lyrical

```bash
pixi install --locked
pixi run colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
```

Run these commands from the repository root. For commands starting with `ros2`, enter `pixi shell` first or prefix them with `pixi run`. Pixi loads the built ROS packages.

## Bringup and Foxglove

Start the arm, gripper, D405, cube and target detection, MoveIt and Foxglove Bridge together:

```bash
pixi run ros2 launch ci05_moveit_config bringup.launch.py enable_motion:=true
```

Omit `enable_motion:=true` for observation only. For mock drivers without a USB camera, use `mode:=mock camera:=false`. Start one bringup per robot.

In Foxglove, open a **Foxglove WebSocket** connection to `ws://localhost:8765`, or use the bringup computer's LAN address from another machine. In the **3D** panel choose `base_link` as the display frame, add a URDF layer sourced from `/robot_description`, and enable:

- `/ci05_workspace/markers` for the calibrated table outline and live TCP projection. In a 3D panel select `base_link` as the display frame. Green is inside, red is outside.
- `/camera/d405/depth/color/points` for the wrist point cloud.
- `/ci05_vision/cube` and `/ci05_vision/target` for the detected poses.
- `/planned_tcp_path` for the latest planned TCP route.

Use **Image** panels for `/camera/d405/color/image_raw` and `/camera/d405/aligned_depth_to_color/image_raw`. The bridge also exposes TF, joint states, diagnostics and native MoveIt topics. The D405 streams at 640 × 480 and 30 Hz. The wrist mount transform is nominal.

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

Place the 40 mm red cube and the [printed target](docs/cube-target-a4.pdf) (90 mm inner side) on a level table. Aim the camera at the top face of the cube and the black target border. Detection uses color, aligned depth and TF at image time. For the initial approach, `/ci05_vision/approach_center` gives the median 3D point of the largest red region whose 3D center is compatible with the taught tabletop, shifted down by half the cube height. The close-range cube pose and the target pose require consistent measurements in at least 6 of the last 10 frames. The stamped poses in `base_link` give the cube center (`/ci05_vision/cube`) and paper center (`/ci05_vision/target`). Square yaw is defined modulo 90°. Publication stops when detection is lost. Use the message timestamp for freshness.

Task motions and live motion tests keep the planned gripper TCP inside the calibrated tabletop footprint in XY, including the interpolated path between waypoints. Start with the TCP over the table.

The ROS arm model and trajectory driver limit wrist roll (`joint6`) to ±90° from its joint zero.

## Pick and place

Start with the calibrated table in place (see `reset_cube --teach` below). With the combined bringup running, start the task in a second terminal:

```bash
ros2 run ci05_pick_place pick_place
```

Start with empty jaws and both the red cube and the paper target visible. Keep the scene fixed throughout the survey and demonstration. The node saves the target position from the starting pose, visits the cube for a close-range observation, and returns directly to the original joint pose. It plans and previews pickup, lift and placement in Foxglove before starting the demonstration.

After grasp the TCP rises 40 mm (at least 50 mm above the transit plane) and joint6 unwinds to zero. To uncover the target the TCP then moves back toward the table edge nearest the base while continuing to rise. Each additional 20 mm of height adds up to 20 mm of retreat, clipped to leave 50 mm of edge clearance. The planner tries increasing heights up to 300 mm above the transit plane. Lift, retreat, approach to the target and descent form one blended trajectory with joint6 held at zero after the initial lift. At entry to the blend toward the target, the wrist camera must already have seen a target corner and parts of both adjoining edges for 250 ms, clear of the jaws and held cube. This test uses the final commanded trajectory and covers one 10 Hz decision interval plus a 150 ms frame age. If the target cannot be revealed on a feasible path, the task skips that layout before recording. Pickup TCP height is 7 mm above the refined cube center. Near the cube and paper the planner checks their locally measured surfaces, and uses the higher transit surface between them. A random reset destination has no local height measurement, so it uses the higher of the taught tabletop and the source surface. Collision checks after grasp use the same table as pickup planning. Both tasks release 15 mm above the surface. The demonstration inspects the destination. Reset picks from the refined view, transfers directly to its sampled destination and retracts vertically. Confirmations affect pauses only. Contact, collision, surface and measured jaw-width checks apply during transfer.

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

Each row in `steps.npz` contains decision time, RGB timestamps and validity, measured arm and gripper positions, and seven actions. Arm and gripper samples are selected independently by receipt time at the same decision grid, with measurement timestamps and freshness masks for each stream. The full field list and validation example are in the [simulator recording contract](docs/README-sim-trajectories.md). Load the RGB PNG named by `receipt_ns`. At time t the exporter selects the last frame received by t. At the default 10 Hz it evaluates nominal joint trajectories at t and t + 100 ms using each driver's UUID-matched nominal start, then computes the relative transform in the starting TCP frame. Action columns are translation (m), rotation vector (rad) and desired gripper closure at the end of the interval (0 open, 1 close). Endpoints are held between trajectories. ServoJ lookahead is applied by the driver. Rows with negative frame age or age above `--max-age-ms` (default 150) have `valid=False`. Train on reviewed successful episodes and chunks containing only valid rows. `episode.json` contains phase times, task text and the detector's result. Older bags lack the nominal trajectory origin and are rejected by this exporter.

The base timing profile limits joint speed to 18 degrees/s, acceleration to 25 degrees/s², jerk to 120 degrees/s³, and TCP speed to 180 mm/s. During pick_place, the arm uses 2× playback from the initial approach to the cube through placement on the target, with or without recording. Pick and carry use half the nominal Pilz duration for base retiming. Their resulting bounds are 36 degrees/s, 100 degrees/s², 960 degrees/s³, and 360 mm/s at the TCP. Survey, return to start, post-release inspection, random start, all reset motions and the live motion tests use up to 4× playback. Joint acceleration and jerk are bounded at 100 degrees/s² and 960 degrees/s³ for both profiles. The gripper opens and closes at 100% speed with a 20% torque setting. MoveIt checks the retimed path against the scene. The operator checks unmodeled objects in the workspace.

### Continuous collection

With bringup running and the table calibrated, start with empty jaws and run:

```bash
pixi run ros2 run ci05_pick_place collect
```

Each cycle resets the cube from the current view, executes the random start already checked for that placement and records pick and place with automatic confirmation. A reset survey miss triggers one retry from a random view. If the pick survey times out finding the cube or target, the collector tries another starting view for the same episode. If the pickup approach plan is rejected, the collector tries one new starting view with the cube in place. A failed survey or pickup approach on that retry stops collection. If the lift cannot reveal the target before the turn, the collector resets the cube and retries the same episode number. Other reset, planning, motion or recording failures end the loop. Ctrl+C stops collection. The optional directory defaults to `recordings/`. Numbering continues after the highest completed or partial episode.

## Reset the cube between episodes

Stand facing a long edge. Place the target cut along the dashed 106 mm square at the far-left corner, with the two paper edges flush with the table edges. With `detect` running, point the wrist camera at the entire target and the surrounding table edges. Hold it still and confirm:

```bash
ros2 run ci05_pick_place reset_cube --teach
```

The detected square gives the corner orientation and height. Depth around its four sides identifies the two inward directions. The tabletop measures 1.22 × 0.62 m. The 50 mm center-to-edge margin leaves 1.12 × 0.52 m for sampling cube centers. The placement planner checks reachability for each candidate. Calibration is saved in `~/.config/ci05_pick_place/workspace.json` (or under `XDG_CONFIG_HOME`). Repeat if the work surface or robot base moves.

Keep the combined bringup running for reset and random start. After recording a successful pick-and-place episode, aim the camera at the cube and run:

```bash
ros2 run ci05_pick_place reset_cube
```

The reset samples a reachable destination 150–300 mm from the measured cube center, with a relative yaw between −45° and +45°. Before pickup, each candidate must admit a retract, an overview that sees the placed cube, and a close survey reachable from that overview. Failed candidates are resampled. It may place the cube on the paper. Like `pick_place`, it approaches the rough center, waits for a fresh RGB-D cube pose after arrival, and plans the descent using the refined center and yaw. Pilz checks the transfer before closing the jaws and models the attached cube during lift, transfer and descent. Use `-y` to skip step confirmations. Keep resets outside the recorded task episode. Use the next episode’s observed cube pose as its initial state.

## Random starting view

After resetting the cube and before starting the next recording, run:

```bash
ros2 run ci05_pick_place random_start
```

Confirm `Start?` to move once, or pass `-y`. If the TCP starts below 130 mm above the tabletop, it rises to that height and moves toward the calibrated edge nearest the robot base in a single linear segment. The nominal sideways displacement is 80 mm, with 140 mm and 40 mm alternatives. Travel toward the edge is limited to leave 50 mm of clearance. The retreat ends with the tool axis at its initial inclination and wrist roll (joint6) at zero within 0.003 rad. The subsequent camera-view move may use wrist roll again.

The command uses the saved table calibration, the D405 color intrinsics and the wrist mount TF. It samples camera poses 0.50–0.70 m above the tabletop and accepts reachable paths with at least half the calibrated surface projected into the usable image area. The lower quarter of the image is reserved for the jaws. Known cube positions and currently available target positions must also project into the usable image clear of the fingers. The cube pose used to plan this view is confirmed by the detector in the subsequent survey. The command moves only the arm.

## Wrist model

The connector seats 5.78 mm over the flange. The metal spacer is 12.6 mm thick with an assumed diameter of 75 mm. The gripper base is 57.51 mm from the flange face and rotated through 90°. See [mount.yaml](src/ci05_manipulator/config/mount.yaml).

The D405 faces the fingers. Its screw line is 27.6 mm above the top reinforcement plane. Seen from the screw heads, the midpoint is 0.69 mm left of center. [Camera pose](src/ci05_manipulator/config/d405_preview.urdf) · [Assembly preview](docs/d405-preview.png)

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

The seventh action value is the separate gripper command. Octo inference and jaw commands are owned by the policy client.

The safety node starts the stream from measured TCP at or before the decision. Consecutive deltas accumulate from the last controller-acknowledged target (`/iimt_ros2_driver/servol_accepted`), which preserves nominal trajectory increments while the joints catch up. A gap over 150 ms or a missing acknowledgment starts the next delta from feedback. Target lead over measured TCP is limited to 36 mm and 0.1 rad before clipping XY in the calibrated table axes and clamping Z above the taught surface. Its default inset is 5 mm at the edges and above the surface. Both nodes load the same calibration at launch. A new table teaching takes effect after relaunch. Commands and their reference poses each have a 150 ms freshness limit. Duplicate commands do not refresh the target.

The driver interpolates each accepted Cartesian reference over 100 ms and resolves velocity with a damped URDF Jacobian for `gripper_tcp` at the ServoJ command rate (125 Hz by default). It limits joint velocity, acceleration, position and step, checks measured TCP and the swept commanded joint step against the calibrated table, and monitors tracking error and singularity. Running trajectories and ServoL have exclusive use of the arm. Expiring the 200 ms command watchdog invokes the driver's Stop/Clear path.

For each joint feedback sample, the driver compares the measured angle with the last ServoJ command sent at or before the sample receive time minus `servol.feedback_delay_ms`. At stream start the reference is the measured starting angle. The delay defaults to the measured ServoJ lag from `trajectory_advance_ms` on hardware (330 ms on this arm). The immediate mock defaults to zero. VLA commands are dispatched as they arrive. A delayed tracking error over 0.05 rad or a proposed command more than `servol.max_joint_lead_rad` (0.08 rad) from the measured joint position stops the stream. The driver diagnostics report the selected delay and lead limit.

On a mock replay of hardware episode 001, all 233 recorded expert arm commands passed the filter. With the original Cartesian deltas at 10 Hz and scale 1, sampled TCP position error relative to the nominal demonstration was 0.34 mm median and 1.94 mm maximum. This replay exercised arm motion with no object physics.

This workspace guard covers the TCP point. Finger, cube and arm-link collision geometry and physical stopping distance lie outside its scope. Hardware tracking delay and stopping distance require measurement on the installed arm.

### Keyboard teleoperation

With the ServoL bringup running and motion enabled, open the keyboard window from a second terminal.

```bash
pixi run ros2 run ci05_pick_place servol_teleop
```

All six keys use the gripper TCP frame. W/S advance toward the fingertips or retract along tool +Z/−Z. With the fingers pointing down, W approaches the table. A/D translate along tool +Y/−Y. Q/E roll about tool +Z/−Z through the TCP. The safety layer projects each target into the calibrated tabletop workspace. Translation is 2 mm and rotation is 1° per 100 ms command. Diagonal translation has the same speed as a single axis. The focused window accepts English and Russian keyboard layouts. Releasing all keys, switching windows or exiting with Esc ends publication. The controller's 200 ms watchdog handles the last command. The window uses the same `/vla/tcp_delta` safety input and supports one active publisher on that topic.

## Gripper slider

Run separately from manipulator bringup, one command per terminal. The slider commands immediate motion. Keep the jaws clear.

```bash
ros2 launch ctag2f90_driver gripper.launch.py enable_motion:=true allow_retarget:=true
ros2 run rqt_gui rqt_gui --standalone ctag2f90_rqt.plugin.GripperPlugin
```

0 is open and 9000 is closed. The slider sends goals at up to 5 Hz. Full opening has previously triggered `alarm=32`, which blocks the driver. Restarting the driver does not clear a device alarm.

## Configuration and interfaces

- Arm IP and limits — [driver.yaml](src/iimt_ros2_driver/config/driver.yaml).
- Gripper serial port, speed and torque — [driver.yaml](src/ctag2f90_driver/config/driver.yaml).
- Joint feedback — `/joint_states`, containing `joint1` through `joint6` and `gripper_joint`.
- Arm action — `/iimt_group_controller/follow_joint_trajectory`.
- Gripper command — `/ctag2f90_driver/command`, a `std_msgs/msg/UInt16` in the range 0–9000.

Export the assembled URDF and meshes to an empty directory with `ros2 run ci05_manipulator export_urdf /tmp/ci05_with_gripper`.
Run the hardware-free test suite with `pixi run bash tools/test.sh`.

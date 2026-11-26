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

Both tasks use the same grasp and placement primitives. After grasp confirmation the demonstration runs a single blended trajectory: vertical lift, retreat toward the calibrated table center, approach and descent to the surveyed target. The grasp orientation is held at the overview. Candidate TCP heights are 180, 240 and 300 mm above the transit plane, with up to 100 mm offset along the cube-to-center line if necessary. The plan checks the projected paper against the camera bounds, jaws and held cube at the overview. The `carry_start` event marks dispatch; there is no perception wait at the intermediate waypoint. Both tasks release 15 mm above the surface. The demonstration inspects the destination. Reset picks from the refined view, transfers directly to its sampled destination and retracts vertically. Confirmations affect pauses only. Contact, collision, surface and measured jaw-width checks apply during transfer.

To save an episode from the project directory:

```bash
pixi run ros2 run ci05_pick_place pick_place -y --record recordings/episode_001
pixi run ros2 bag info recordings/episode_001
```

Recording starts after the survey, before pickup. MCAP stores wrist RGB, color intrinsics, separate arm and gripper states, gripper diagnostics and commands, the robot description, goal UUIDs, accepted trajectories, driver timing and ServoJ setpoints. Depth remains available to the expert. Bag receipt times use the recorder callback clock. Image headers carry camera timestamps. The training interval ends at confirmed release. Inspection and the estimated outcome (success, failure or unknown) follow in the same bag. Inspect the final RGB for physical placement. Interrupted writes retain the `.partial` suffix.

Export a new-format recording to an unused directory:

```bash
pixi run ros2 run ci05_pick_place export_episode recordings/episode_003 training/episode_003
```

Each row in `steps.npz` contains decision time, RGB callback receipt and capture times (ns), a validity mask and seven actions. Load the RGB PNG named by `receipt_ns`. At time t the exporter selects the last frame received by t. At the default 10 Hz it evaluates nominal joint trajectories at t and t + 100 ms using each driver's UUID-matched nominal start, then computes the relative transform in the starting TCP frame. Action columns are translation (m), rotation vector (rad) and desired gripper closure at the end of the interval (0 open, 1 close). Endpoints are held between trajectories. ServoJ lookahead is applied by the driver. Rows with negative frame age or age above `--max-age-ms` (default 150) have `valid=False`. Train on reviewed successful episodes and chunks containing only valid rows. `episode.json` contains phase times, task text and the detector's result. `inspection.png` is outside the training interval. Older bags lack the nominal trajectory origin and are rejected by this exporter.

The base timing profile limits joint speed to 18 degrees/s, acceleration to 25 degrees/s², jerk to 120 degrees/s³, and TCP speed to 180 mm/s. Pick and carry use half the nominal Pilz duration for base retiming, then play the validated path at 2×. Their resulting bounds are 36 degrees/s, 100 degrees/s², 960 degrees/s³, and 360 mm/s at the TCP. Survey and inspection motions, random start and the live motion tests use up to 3× playback of their base trajectories with joint acceleration bounded at 100 degrees/s² and jerk at 960 degrees/s³. MoveIt checks the retimed path against the scene. The operator checks unmodeled objects in the workspace.

### Continuous collection

With bringup running and the table calibrated, start with empty jaws and run:

```bash
pixi run ros2 run ci05_pick_place collect
```

Each cycle resets the cube from the current view, moves to a random start and records pick and place with automatic confirmation. A reset survey miss triggers one retry from a random view. If the pick survey times out finding the cube or target, the collector tries another starting view for the same episode. A reset, planning, motion or recording failure ends the loop. Ctrl+C stops collection. The optional directory defaults to `recordings/`. Numbering continues after the highest completed or partial episode.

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

The reset samples a reachable destination 150–450 mm from the measured cube center, with a relative yaw between −45° and +45°. It may place the cube on the paper. Like `pick_place`, it approaches the rough center, waits for a fresh RGB-D cube pose after arrival, and plans the descent using the refined center and yaw. Pilz checks the transfer before closing the jaws and models the attached cube during lift, transfer and descent. Use `-y` to skip step confirmations. Keep resets outside the recorded task episode. Use the next episode’s observed cube pose as its initial state.

## Random starting view

After resetting the cube and before starting the next recording, run:

```bash
ros2 run ci05_pick_place random_start
```

Confirm `Start?` to move once, or pass `-y`. The command uses the saved table calibration, the D405 color intrinsics and the wrist mount TF. It samples camera poses 0.50–0.70 m above the tabletop and accepts reachable paths with at least half the calibrated surface projected into the usable image area. The lower quarter of the image is reserved for the jaws. This is a geometric estimate of table coverage; a specific cube or target may be outside the image. The command moves only the arm.

## Wrist model

The connector seats 5.78 mm over the flange. The metal spacer is 12.6 mm thick with an assumed diameter of 75 mm. The gripper base is 57.51 mm from the flange face and rotated through 90°. See [mount.yaml](src/ci05_manipulator/config/mount.yaml).

The D405 faces the fingers. Its screw line is 27.6 mm above the top reinforcement plane. Seen from the screw heads, the midpoint is 0.69 mm left of center. [Camera pose](src/ci05_manipulator/config/d405_preview.urdf) · [Assembly preview](docs/d405-preview.png)

Verify the seating and TCP for motion planning. Gripper kinematics and camera pose are approximate. Isaac physics has yet to be validated.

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

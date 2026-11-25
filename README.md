# CI-05 + CTAG2F90-C · ROS 2 Lyrical

```bash
cd ci05_robot
pixi shell
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/local_setup.bash
```

In each new terminal, run `pixi shell` from the project directory. Pixi loads the built ROS packages.

## Offline Pilz preview

From the project directory, start MoveIt and RViz with the CI-05, gripper and D405 model:

```bash
pixi run colcon build --symlink-install --packages-select ci05_moveit_config
pixi run ros2 launch ci05_moveit_config preview.launch.py
```

Once RViz shows the start pose, request either plan in a second terminal:

```bash
pixi run ros2 run ci05_moveit_config preview LIN
pixi run ros2 run ci05_moveit_config preview PTP
```

Both plans start from the same saved joint pose. `LIN` lowers the TCP by 60 mm with fixed orientation. `PTP` moves it 150 mm along base-frame +Y. RViz loops the most recent plan above a 1.22 × 0.62 m preview table. The preview runs in ROS domain 87 with simulated joint states and trajectory execution disabled.

### Single live lift

With hardware bringup running and the calibrated table in place, start the planning scene in the hardware ROS domain:

```bash
pixi run ros2 launch ci05_moveit_config preview.launch.py live:=true
```

With empty jaws and clearance above the tool, run the test in another terminal:

```bash
pixi run ros2 run ci05_moveit_config test_lift
```

The test plans +10 mm along base Z from fresh measured joints, with fixed TCP orientation. It uses the saved table calibration and retimes the Pilz LIN waypoints with the shared task motion limits. Inspect the motion in RViz and confirm `Lift 10 mm?` to send it to the driver. The test prints the measured TCP displacement after settling.

With the same live planning scene and empty jaws, `pixi run ros2 run ci05_moveit_config test_ptp` plans a 20 mm horizontal move along base Y toward the calibrated table center. The prompt shows the signed direction. Both tests use the same speed limits and report measured displacement.

## Bringup

```bash
# Model with D405 in RViz
ros2 launch ci05_manipulator manipulator.launch.py
# Mock hardware
ros2 launch ci05_manipulator manipulator.launch.py mode:=mock enable_motion:=true
# Read-only hardware
ros2 launch ci05_manipulator manipulator.launch.py mode:=hardware
```

Setting `enable_motion:=true` enables commands to both the arm and the gripper.

## Arm and live D405 in RViz

```bash
pixi run ros2 launch ci05_manipulator manipulator.launch.py mode:=hardware camera:=true
```

**D405 RGB-D** displays the point cloud from `/camera/d405/depth/color/points` in `base_link` alongside the measured arm pose. Enable **D405 RGB** and **D405 Depth** under **Displays** for the images. The camera publishes 640 × 480 color and depth at 30 Hz. The wrist camera mount transform is nominal. Omit `mode:=hardware` to use joint sliders. Press Ctrl+C to exit.

## Cube and target detection

Build with `pixi run colcon build --symlink-install --packages-select ci05_pick_place`. Start the arm and camera as above, then run in another terminal:

```bash
pixi run ros2 run ci05_pick_place detect
```

Place the 40 mm green cube and the [printed target](docs/cube-target-a4.pdf) (90 mm inner side) on a level table. Aim the camera at the top face of the cube and the black target border. Detection uses color, aligned depth and TF at image time. For the initial approach, `/ci05_vision/approach_center` gives the median 3D point of the largest bright green region, shifted down by half the cube height. The close-range cube pose and the target pose require consistent measurements in at least 6 of the last 10 frames. The stamped poses in `base_link` give the cube center (`/ci05_vision/cube`) and paper center (`/ci05_vision/target`). Square yaw is defined modulo 90°. Publication stops when detection is lost. RViz retains the last axes for **Cube pose** and **Target pose**. Use the message timestamp for freshness.

## Pick and place

Start with the calibrated table in place (see `reset_cube --teach` below). Confirm `Open` to open the jaws before approach. Support any held object first. Run these in separate Pixi terminals:

```bash
ros2 launch ci05_manipulator manipulator.launch.py mode:=hardware camera:=true enable_motion:=true
ros2 run ci05_pick_place detect
ros2 launch ci05_moveit_config preview.launch.py live:=true
ros2 run ci05_pick_place pick_place
```

Start with empty jaws and both the green cube and the paper target visible. Keep the scene fixed throughout the survey and demonstration. The node visits the cube, then the target, waits for close-range observations at each, and returns to the original joint pose. It plans and previews the complete arm route in RViz before starting the demonstration.

The arm approaches and descends to grasp, lifts and carries the cube through the surveyed target view, lowers it for release 15 mm above the table, then retracts and returns to the starting joints. Pilz blends the interior waypoints; the two gripper commands run with the arm at rest. The carry plan includes the 40 mm cube. Contact is checked before lifting and while carrying. If the measured jaw width differs from the preplanning estimate, the node checks the planned motion at the measured width. Execution uses the surveyed poses throughout.

To save an episode from the project directory:

```bash
pixi run ros2 run ci05_pick_place pick_place -y --record recordings/episode_001
pixi run ros2 bag info recordings/episode_001
```

`--record DIR` writes a ROS 2 MCAP bag from the first demonstration motion through the return to start. It contains D405 RGB, aligned depth, color camera calibration, joint feedback, gripper diagnostics and commands, and the three accepted joint trajectories on `/pick_place/trajectory`. Bag times use the node clock; image and joint-state headers retain their acquisition stamps. Choose a new directory for each episode. Interrupted recordings retain the `.partial` suffix. Omit `--record` for a rehearsal and omit `-y` for CLI confirmations.

The base timing profile limits joint speed to 18 degrees/s, acceleration to 25 degrees/s², jerk to 120 degrees/s³, and TCP speed to 180 mm/s. Pick, carry, and return use half the nominal Pilz duration for base retiming, then play the validated path at 2×. Their resulting bounds are 36 degrees/s, 100 degrees/s², 960 degrees/s³, and 360 mm/s at the TCP. Survey motions, cube reset, random start and the live motion tests use 1.5× playback of their base trajectories. MoveIt checks the retimed path against the scene. The operator checks unmodeled objects in the workspace.

## Reset the cube between episodes

Stand facing a long edge. Place the target cut along the dashed 106 mm square at the far-left corner, with the two paper edges flush with the table edges. With `detect` running, point the wrist camera at the entire target and the surrounding table edges. Hold it still and confirm:

```bash
ros2 run ci05_pick_place reset_cube --teach
```

The detected square gives the corner orientation and height. Depth around its four sides identifies the two inward directions. The tabletop measures 1.22 × 0.62 m. The 50 mm center-to-edge margin leaves 1.12 × 0.52 m for sampling cube centers. The placement planner checks reachability for each candidate. Calibration is saved in `~/.config/ci05_pick_place/workspace.json` (or under `XDG_CONFIG_HOME`). Repeat if the work surface or robot base moves.

Keep the live MoveIt launch running for both reset and random start. After recording a successful pick-and-place episode, aim the camera at the cube and run:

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

## Gripper slider and RViz

Run separately from manipulator bringup, one command per terminal. The slider commands immediate motion. Keep the jaws clear.

```bash
ros2 launch ctag2f90_driver gripper.launch.py enable_motion:=true allow_retarget:=true
ros2 run rqt_gui rqt_gui --standalone ctag2f90_rqt.plugin.GripperPlugin
ros2 launch ctag2f90_description display.launch.py gui:=false
```

0 is open and 9000 is closed. The slider sends goals at up to 5 Hz. RViz displays measured position. Full opening has previously triggered `alarm=32`, which blocks the driver. Restarting the driver does not clear a device alarm.

## Configuration and interfaces

- Arm IP and limits — [driver.yaml](src/iimt_ros2_driver/config/driver.yaml).
- Gripper serial port, speed and torque — [driver.yaml](src/ctag2f90_driver/config/driver.yaml).
- Joint feedback — `/joint_states`, containing `joint1` through `joint6` and `gripper_joint`.
- Arm action — `/iimt_group_controller/follow_joint_trajectory`.
- Gripper command — `/ctag2f90_driver/command`, a `std_msgs/msg/UInt16` in the range 0–9000.

Export the assembled URDF and meshes to an empty directory with `ros2 run ci05_manipulator export_urdf /tmp/ci05_with_gripper`.
Run hardware-free tests with `bash tools/test.sh`.

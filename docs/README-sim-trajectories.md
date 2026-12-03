# CI-05 pick-and-place trajectory contract

**Deliver one directory per simulated episode, in the same format as a real CI-05 episode after export.** Record wrist RGB, measured arm and gripper joint positions, timestamps, expert actions and episode metadata. The simulator can write these files directly. ROS, MCAP and Octo are optional on the recording machine.

## 1. What to record

The task is to pick up a **40 mm red cube** and place it on a **90 mm white square**. Begin with empty, open jaws and the cube in the starting camera view. Both experts need the target in view during the initial survey. The ServoL expert saves the target position before moving. Record the final approach, grasp, continuous lift and retreat, transfer, descent and release. The planned expert turns when a target corner and both adjoining edges are visible. The ServoL expert retreats until a partial or full target detection near the saved position triggers placement. End the training interval on confirmed release. Keep pauses that occur within the demonstration, including the wait for the jaws. Expert survey, scene reset, return to start and post-release inspection motion stay outside this interval.

Use the wrist color camera at **640 × 360, 15 Hz** for the current ZED 2i setup (legacy D405 episodes use 640 × 480 at 30 Hz). Save RGB as 8-bit, three-channel, lossless PNG at native resolution. Keep the image upright, with the red cube red when decoded as RGB. Physics and rendering may run at different rates. The policy decision grid is always **10 Hz in simulation time**.

## 2. One episode on disk

```text
sim/episode_001/
  episode.json
  steps.npz
  <receipt_ns>.png       # one per distinct selected wrist frame
```

Keep simulated and real batches under separate roots so episode IDs remain unique when combining them. Use one simulation clock for all timestamps. The origin can be zero for each episode. Write timestamps as integer nanoseconds.

| Array in `steps.npz` | NumPy dtype and shape | Meaning for row i |
|---|---|---|
| `time_ns` | `int64 [N]` | Decision time tᵢ, starting at the `start` event and spaced by exactly 100,000,000 ns. |
| `receipt_ns` | `int64 [N]` | Time the selected RGB frame became available. Its filename is the decimal integer followed by `.png`. Repeated values refer to the same file. |
| `capture_ns` | `int64 [N]` | Exposure or render timestamp of that same frame. With synchronous rendering, capture and receipt may be equal. |
| `valid` | `bool [N]` | True when `0 <= time_ns - capture_ns <= 150_000_000`. |
| `joint_position` | `float32 [N, 6]` | Measured arm angles in radians, ordered `joint1`, `joint2`, `joint3`, `joint4`, `joint5`, `joint6` in the CI-05 URDF convention. |
| `gripper_position` | `float32 [N, 1]` | Measured `gripper_joint` in radians. In the CI-05 model 1 is fully open and 0 is fully closed. Preserve intermediate values, including during contact. |
| `joint_stamp_ns`, `gripper_stamp_ns` | each `int64 [N]` | Measurement timestamp for the selected arm or gripper sample. Use the simulation time of the physics state. |
| `joint_receipt_ns`, `gripper_receipt_ns` | each `int64 [N]` | Time the measurement became available to the policy. For synchronous physics this equals its measurement timestamp. |
| `joint_valid`, `gripper_valid` | each `bool [N]` | Independent freshness masks, true when the measurement age at decision time is between 0 and 150 ms inclusive. |
| `action` | `float32 [N, 7]` | Expert command from tᵢ to tᵢ + 100 ms. See §3. |

At each tᵢ select the **latest frame with receipt time ≤ tᵢ**. For example, at 1.000 s, a frame captured at 0.995 s but delivered at 1.005 s is available only for a later decision. Render a frame before or at the first decision. If the selected frame is stale, keep its row and set `valid=False`. Deleting the row would change the time separation between observations. N actions require N+1 reference poses. Stop at the last complete interval.

At each decision time independently select the most recently received arm and gripper samples with receipt time ≤ tᵢ. Sample both streams before or at the first decision. In Isaac read the actual articulation positions before applying the next action. Map DOFs by joint name, and map gripper feedback into the CI-05 master joint convention if the simulated mechanism uses a different coordinate. The hardware gripper driver approximates this angle as `1 - raw_position / 9000`. Carry the last available measurement through a gap and set its freshness mask according to its age. Octo uses valid RGB observations. TurboVLA requires `valid & joint_valid`; a stale or missing gripper sample contributes zero opening and a false freshness flag.

On hardware the gripper driver timestamps the beginning of its serial read. Keep its receipt timestamp as well. The example planned episode below had 233 fresh arm observations and 53 fresh gripper observations at the 150 ms threshold. The masks reflect each episode's timing. Use the gripper freshness flag when the model consumes jaw feedback.

ServoL recordings additionally export `action_valid` as a boolean array of length N. A false value excludes this action interval from the training loss, including from future action chunks. This marks stationary perception waits and missing command coverage. Keep the time grid intact. Older episodes omit this mask and their actions are treated as valid.

## 3. Seven action values, in order

```text
[dx_m, dy_m, dz_m, rx_rad, ry_rad, rz_rad, gripper_closed]
```

Use the **expert's commanded pose of `gripper_tcp`** at both ends of the interval. For planned hardware recordings, the exporter samples the joint trajectory on the driver-reported nominal execution clock and applies forward kinematics. For ServoL, it samples the driver joint setpoints at their SDK dispatch timestamps and applies forward kinematics. For a simulator that generates TCP commands directly, sample the commanded TCP path. Hold the last command through pauses. The measured joint arrays capture the actual response, including tracking lag.

Let `T_i` map coordinates from `gripper_tcp` to the robot base at tᵢ. The following SciPy example builds the action array.

```python
import numpy as np
from scipy.spatial.transform import Rotation

# T is [N+1, 4, 4]. Positions are already in metres.
D = np.linalg.inv(T[:-1]) @ T[1:]
xyz = D[:, :3, 3]
rotvec = Rotation.from_matrix(D[:, :3, :3]).as_rotvec()
end_ns = time_ns + 100_000_000
closed = (end_ns >= close_command_ns) & (end_ns < open_command_ns)
action = np.column_stack((xyz, rotvec, closed)).astype(np.float32)
```

Both deltas are expressed in the **starting TCP axes**. Rotation is an axis-angle vector whose norm is the angle in radians. The last value is the desired jaw state **at the end of the interval** (`0=open`, `1=close/keep closed`). Use the command issue timestamps for the label. Physical contact and jaw width describe the response. For example, closing at 1.050 s gives the row starting at 1.000 s a label of 1. Leave actions in physical units, at expert scale. The Octo gripper inversion, action normalization and experimental inference gain are downstream operations.

**Geometry sanity check.** In this assembly, `gripper_tcp` is fixed at `(0, 0, 0.190)` m in `gripper_base`, with identical axes. The flange-to-`gripper_base` mount is `(0, 0, 0.057510)` m and +90° yaw. Test a pose whose TCP has +90° yaw in base. A +10 mm base-X translation must produce `[0, -0.010, 0]` in the action. A pure rotation about a stationary TCP must have zero translation. Reconstruct each next pose as `T_i @ D_i` and compare it to the simulator's commanded pose. These checks catch swapped axes, flange offsets and unit errors.

## 4. Episode metadata

This example shows metadata from a planned export. Substitute the simulator's times, counts, outcome and image filename.

```json
{
  "task": "Place the cube on the target",
  "result": "success",
  "fps": 10,
  "max_age_ms": 150,
  "events_ns": {
    "start": 1795708703931454534,
    "grasp": 1795708716078162475,
    "carry_start": 1795708716359812867,
    "release": 1795708727283518455,
    "task_end": 1795708727283591859,
    "inspection": 1795708733791180469
  },
  "rows": 233,
  "stale_rows": 8,
  "turn_observation": {"row": 145, "image": "1795708718385073967.png", "valid": true}
}
```

`grasp` and `release` mark **confirmed completion**. `carry_start` marks the start of transfer execution. `inspection` timestamps the later outcome check. For planned continuous demonstrations, record `turn_observation` at the transition from lifting/retreating to moving toward the target. Its zero-based row is the last decision at or before the turn. `image` and `valid` come from that row. ServoL exports instead set `expert` to `servol` and record `target_visible` in `events_ns` at the transition to placement.

Use `success` when the released cube has settled with its footprint fully inside the target square and its center at half the cube height above the target plane (hardware tolerance ±10 mm). Use `failure` for a known miss and `unknown` when the outcome cannot be verified. Keep each episode’s observed result when combining datasets. Select outcomes explicitly for each training run. The training prompt is fixed downstream to `Pick up the red cube and place it on the white square.`

## 5. Wrist camera reference for Isaac

For the current ZED SDK stream use the rectified left pinhole camera at 640 × 360. On the installed camera, `fx=fy=477.1990, cx=314.1231, cy=177.3839` with zero distortion. The authoritative intrinsics are recorded on `/zed/left/camera_info`. Each bag also carries the calibrated TCP-to-optical transform in `/pick_place/calibration` as `tcp_to_optical`. The current matrix is

```text
-0.0161722   0.9998230   0.0096163  -0.0739916
-0.9998594  -0.0161288  -0.0045768   0.0556614
-0.0044209  -0.0096890   0.9999433  -0.2429805
 0           0           0           1
```

The following legacy values were recorded with the physical D405 in episode 001. The color intrinsics, in pixels at 640 × 480, are `fx=392.2871, fy=391.7925, cx=315.3366, cy=237.2599`. The recorded ROS `plumb_bob` coefficients in order `k1,k2,p1,p2,k3` are `[-0.0508292, 0.0570335, -0.00111084, 0.00049508, -0.0189317]`. If rendering with a pinhole approximation, identify it in the handoff.

The legacy D405 camera mount below is the **pose of the color optical frame in the TCP frame**. For a column point, `p_tcp = T_tcp_optical @ p_optical`. Optical axes are +X right, +Y down, +Z forward. If the renderer uses a graphics camera with +Y up and −Z forward, convert the camera axes once when setting its pose. Check a render for matching jaw position and orientation in the image.

```text
T_tcp_optical (translation in metres)
 0.0002631   0.9999998   0.0005531  -0.0751349
-0.9999877   0.0002604   0.0049612   0.0096832
 0.0049610  -0.0005544   0.9999875  -0.2162052
 0           0           0           1
```

## 6. Check the first episode before recording a batch

Run this from inside a successful exported episode with NumPy and OpenCV installed.

```python
import json
from pathlib import Path
import cv2
import numpy as np

meta = json.loads(Path("episode.json").read_text())
with np.load("steps.npz", allow_pickle=False) as s:
    t, r, c, valid, a = (s[k] for k in ("time_ns", "receipt_ns", "capture_ns", "valid", "action"))
    if meta.get("expert") == "servol":
        assert s["action_valid"].dtype == np.bool_ and s["action_valid"].shape == t.shape
    for prefix, width in (("joint", 6), ("gripper", 1)):
        pos = s[f"{prefix}_position"]
        stamp, receipt, fresh = (s[f"{prefix}_{k}"] for k in ("stamp_ns", "receipt_ns", "valid"))
        assert pos.shape == (len(t), width) and pos.dtype == np.float32 and np.isfinite(pos).all()
        assert all(x.shape == t.shape and x.dtype == np.int64 for x in (stamp, receipt))
        assert (receipt <= t).all() and (np.diff(receipt) >= 0).all()
        assert fresh.dtype == np.bool_ and np.array_equal(fresh, (0 <= t-stamp) & (t-stamp <= 150_000_000))
n = len(t)
events = meta["events_ns"]
assert meta["fps"] == 10 and meta["max_age_ms"] == 150 and meta["result"] == "success"
assert all(x.shape == (n,) and x.dtype == np.int64 for x in (t, r, c))
assert valid.shape == (n,) and valid.dtype == np.bool_
assert a.shape == (n, 7) and a.dtype == np.float32 and np.isfinite(a).all()
assert n == meta["rows"] == (events["task_end"] - events["start"]) // 100_000_000
assert t[0] == events["start"] and (np.diff(t) == 100_000_000).all()
assert (r <= t).all() and (np.diff(r) >= 0).all()
assert np.array_equal(valid, (0 <= t - c) & (t - c <= 150_000_000))
assert meta["stale_rows"] == int((~valid).sum())
g = a[:, 6]
assert np.isin(g, [0, 1]).all() and g[0] == g[-1] == 0
assert np.array_equal(np.diff(g)[np.diff(g) != 0], [1, -1])
for filename in (f"{x}.png" for x in np.unique(r)):
    image = cv2.imread(filename, cv2.IMREAD_UNCHANGED)
    assert image is not None and image.shape in ((360, 640, 3), (480, 640, 3)) and image.dtype == np.uint8, filename
if "turn_observation" in meta:
    turn = meta["turn_observation"]
    i = turn["row"]
    assert 0 <= i < n and turn["image"] == f"{r[i]}.png" and turn["valid"] == bool(valid[i])
```

Also watch one episode through grasp, turn and release. Compare the action pose round-trip with the commanded path and inspect the RGB at the turn to verify the target is visible. Octo uses two valid RGB observations resized to 128 × 128 and predicts four actions. TurboVLA uses one 224 × 224 image, six arm angles, gripper position and freshness, and predicts twelve actions. Both resize the full wrist image with area interpolation. Deliver native images and individual 100 ms actions so the same preprocessing can be used for both sources. The existing hardware preparation CLI expects MCAP input. A simulator export starts at its PNG/NPZ stage.

# CI-05 · SmolVLA pick and place

**Pick up the red cube and place it on the white square.** A wrist-mounted ZED 2i observes the task on a CI-05 arm with a CTAG2F90-C gripper. At 10 Hz, SmolVLA predicts 12 actions from RGB, robot state and the instruction. The controller applies the first action and asks for a new prediction.

[Slides](https://docs.google.com/presentation/d/1Z0BlnTJ6XTCZPvsErSr-z82IY4M_THlD-osA9ma0FmY/view) · [Checkpoints](https://github.com/diuzhevVlad/ci05_robot/tree/weights) · [Experiment notes](docs/smolvla-experiment.md) · [Robot manual](docs/operations.md)

## Watch the experiments

[Expert demonstrations](https://drive.google.com/file/d/1gbD8o9LvpM5E-UYdcYMEhTYBsu19Ejqp/view) · [Isaac Sim](https://drive.google.com/file/d/1ihx9jly7dpRwD8fIHG_DI9jfSmVVUvdM/view) · [Before refitting](https://drive.google.com/file/d/1JFNTtpHhQuoU80alCggVrUxw0iiUcRRg/view) · [Final 20 examples](https://drive.google.com/file/d/1RWYiBiYI4_j0aen5UEdc7PyLkcI1Gn0F/view) · [Download MP4s](https://github.com/diuzhevVlad/ci05_robot/tree/demos)

The final reel shows 12 placements in 20 selected clips, including borderline and recovery cases. The [full robot log](docs/results/robot_20261218.csv) records 7 automatically confirmed successes in 46 starts for the final policy, including interrupted trials. Protocols varied across sessions.

## Run one prediction

Use Linux, Python 3.12, Git LFS and an NVIDIA GPU with a compatible CUDA build of PyTorch. From the repository root, run the following commands. The first run downloads the vision-language backbone from Hugging Face.

```bash
git lfs install --local
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --depth 1 --branch weights \
  https://github.com/diuzhevVlad/ci05_robot.git weights
git -C weights lfs pull --include="combined_6k/model.safetensors"
(cd weights/combined_6k && sha256sum -c SHA256SUMS)

python3.12 -m venv smolvla_ci05/.venv
smolvla_ci05/.venv/bin/python -m pip install 'lerobot[smolvla,training]==0.7.0'
smolvla_ci05/policy-python smolvla_ci05/predict.py weights/combined_6k
```

This reads a [recorded wrist frame](smolvla_ci05/example.png) and [state](smolvla_ci05/example.txt) and prints seven values without starting ROS. The first three give TCP translation in metres, the next three give a rotation vector in radians, and the last commands the jaws (0 open, 1 close).

## Build and test ROS 2

Install [Pixi](https://pixi.sh/) on Linux x86-64. The mock tests run without the policy environment or a physical robot.

```bash
pixi install --locked
pixi run --locked colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
CI05_TEST_EVAL=1 pixi run --locked bash tools/test.sh
```

## Reproduce the workflow

1. [Calibrate and collect demonstrations](docs/ci05-collection.md) with the [ServoL expert](src/ci05_pick_place/ci05_pick_place/servol_expert.py).
2. [Export, train and evaluate offline](smolvla_ci05/README.md) using full demonstrations and expert corrections.
3. [Preview predictions](docs/operations.md#smolvla-policy-provider) or run a [supervised evaluation](docs/operations.md#supervised-smolvla-evaluation) on calibrated hardware. The reset moves the arm before the first prompt.

Raw recordings, local calibration and the team's Isaac Sim scene are separate from this release. The [trajectory contract](docs/README-sim-trajectories.md) describes the camera and action conventions.

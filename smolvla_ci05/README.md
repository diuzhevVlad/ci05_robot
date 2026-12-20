# SmolVLA training and inference

Run commands from the repository root. Start with the [checkpoint and inference setup](../README.md#run-one-prediction). Keep LeRobot in a Python 3.12 environment separate from Pixi. The tested GPU environment used LeRobot 0.7.0, PyTorch 2.11.0+cu128 and Transformers 5.22.2. The ROS worker uses `smolvla_ci05/.venv/bin/python` by default. Override it with `SMOLVLA_PYTHON` if needed.

## Check the policy without a robot

The included [image](example.png) and [state](example.txt) come from the same observation in episode 221, excluded from the final training set. Set `--image path/to/frame.png` to supply a 640 × 360 RGB frame with an adjacent `frame.txt`, or pass eight numbers via `--state`. The output is stochastic.

* State contains six joint angles in radians, normalized jaw opening and a freshness bit. A gripper sample older than 150 ms sets both jaw fields to zero.
* Each action contains a local TCP displacement in metres, a rotation vector in radians and a binary jaw command. One means close.
* The deployment uses fast attention and a single denoising step. Set `CI05_SMOLVLA_DENOISE_STEPS=10` to use the saved ten-step schedule.

To compare the earlier model, download its tensors into the same weights checkout.

```bash
git -C weights lfs pull --include="all_real/model.safetensors"
(cd weights/all_real && sha256sum -c SHA256SUMS)
smolvla_ci05/policy-python smolvla_ci05/predict.py weights/all_real
```

## From recordings to LeRobot v3

The raw bags stay on the acquisition machine. The following example assumes two reviewed ServoL recordings and one partial DAgger recording. Substitute your own episode directories. Reserve complete source recordings for validation before staging. Use a new staging directory for a different split.

```bash
pixi run --locked ros2 run ci05_pick_place export_episode recordings_servol/episode_001 training/servo/episode_001
pixi run --locked ros2 run ci05_pick_place export_episode recordings_servol/episode_002 training/servo/episode_002
pixi run --locked ros2 run ci05_pick_place export_episode recordings_dagger/episode_201 training/dagger/episode_201

source smolvla_ci05/.venv/bin/activate
python smolvla_ci05/export_dataset.py extract training/stage servol training/servo/episode_001
python smolvla_ci05/export_dataset.py extract training/stage servol training/servo/episode_002 --split heldout
python smolvla_ci05/export_dataset.py extract training/stage dagger training/dagger/episode_201
python smolvla_ci05/export_dataset.py write training/stage training/dataset
```

The ROS exporter aligns observations and expert actions on a 10 Hz grid. The staging script keeps valid expert rows and separates gaps and intervention boundaries. Each resulting clip maps to original row indices in `source_episodes.json`. The optional `pack` subcommand produces a compressed H.264 transfer bundle for a remote training host. Use the PNG staging directory directly to preserve the original pixels.

The [partial DAgger collector](../tools/collect_partial_dagger.py) is a supervised hardware tool. Read the [hardware procedure](../docs/operations.md#supervised-smolvla-evaluation) first. Use `pixi run --locked python tools/collect_partial_dagger.py --help` to inspect its arguments. The target and reset anchors are base-frame XY coordinates in metres. Only the expert controls the gripper during collection. Both approach segments have bounded motion and time. Collection and policy evaluation are separate workflows.

## Train and replay

With the LeRobot environment active, start from the pinned SmolVLA base. Use a new output directory for each run. Selection requires held-out recordings with observable close events.

```bash
bash smolvla_ci05/train_h100.sh training/dataset/train training/runs/selection
python smolvla_ci05/evaluate_pickup.py training/dataset/heldout training/validation.json \
  training/runs/selection/checkpoints/[0-9]*/pretrained_model
```

The all-real refit used 4,000 updates with a peak learning rate of 0.00002 and 250 warmup steps. The command below reproduces the final training schedule starting from the published all-real policy. It assumes a combined LeRobot dataset with the original recordings and the 50 additional transfers staged once each. The public CSV files contain metadata only.

```bash
BASE_POLICY="$PWD/weights/all_real" DATASET_REPO_ID=ci05/ci05_combined_dec18 \
STEPS=6000 BATCH_SIZE=16 WARMUP_STEPS=300 SAVE_FREQ=1000 LEARNING_RATE=0.000012 \
bash smolvla_ci05/train_h100.sh training/combined training/runs/combined_6k
```

See the [experiment record](../docs/smolvla-experiment.md) for training counts, checkpoint selection and rollout results.

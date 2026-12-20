# CI-05 SmolVLA experiment record

The deployed task uses the instruction “Pick up the red cube and place it on the white square.” The CI-05 arm has a CTAG2F90-C gripper and a wrist-mounted ZED 2i. SmolVLA observes one rectified 640 × 360 wrist RGB frame, the six measured arm joint angles, jaw opening, and a jaw-feedback freshness flag. Each action contains a translation in metres and a rotation vector in radians in the starting TCP frame, plus a binary jaw target. Demonstrations and policy decisions use a 10 Hz grid. See [collection and troubleshooting](ci05-collection.md), [calibration](operations.md#reset-the-cube-between-episodes), and the [trajectory contract](README-sim-trajectories.md).

## Real demonstrations and validation split

ServoL demonstrations use the feedback-controlled expert. It memorizes the target pose at the starting view, approaches and grasps the cube, retreats until the paper comes into view, and places using the saved target. Existing DAgger bags contribute completed expert corrections. Policy-controlled portions of those bags are excluded from the training labels. The exporter selects rows with valid RGB, arm feedback and action labels, then splits contiguous valid runs into individual LeRobot clips. One original recording can produce many clips. The split holds out entire source recordings.

| Selection dataset | ServoL recordings | DAgger recordings | Clips | Valid steps |
|---|---:|---:|---:|---:|
| Train | 91 | 31 | 2,982 | 23,073 |
| Held out | 8 | 3 | 350 | 2,018 |

Counts come from `dataset/{train,heldout}/source_episodes.json` and `meta/info.json` under the SmolVLA artifact directory. The two manifests have zero overlapping source recordings. These counts describe the checkpoint selection dataset. The all-real refit combined this selection data with legacy recordings.

## Training and checkpoint selection

Training used the official LeRobot 0.7.0 SmolVLA pipeline on the H100. The base was `lerobot/smolvla_base` at revision `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6`. All runs used bf16, batch size 16, and seed 1000. All stages trained the action expert with a frozen vision encoder and used 12-action training chunks. The saved inference configuration has ten denoising steps and one action per prediction.

| Stage | Starting weights | Updates | Peak learning rate | Warmup updates |
|---|---|---:|---:|---:|
| Checkpoint selection | Official SmolVLA base | 10,000 | 0.0001 | 1,000 |
| All-real refit | Selected 10,000-update checkpoint | 4,000 | 0.00002 | 250 |
| Combined refit | All-real checkpoint | 6,000 | 0.000012 | 300 |

The replay evaluator compared checkpoints at 2,500, 5,000, 7,500 and 10,000 updates on recorded observations. It scores the first predicted action, with penalties for premature closing and missed expert close events. The 10,000-update checkpoint had the best average score and ranked first in each of two noise seeds.

| Held-out replay on the selected checkpoint | Result |
|---|---:|
| TCP translation error, all held-out steps | 1.28 mm |
| TCP translation error, late approach | 1.08 mm |
| Rotation-vector error, late approach | 0.19° |
| Premature close predictions, late approach | 10.8% |
| Expert close events missed | 4.5 of 8 on average |

Values are means over the two replay seeds in the [checkpoint comparison](results/validation.json). Replay measures agreement with expert actions on recorded observations. Report these metrics for `validated_010000` only. The all-real refit reused this holdout for training.

## Additional demonstrations and partial DAgger

The all-real dataset contains 34,321 steps in 4,724 clips. We added 30 complete expert demonstrations (7,473 steps) and 20 transfers with two expert interventions each (3,524 steps). The [transfer manifest](results/transfer.csv) counts 10,997 additional steps in 76 clips. The combined dataset has **45,318 steps in 4,800 clips**. The [training log](results/loss.csv) records the loss every 50 updates.

During partial DAgger collection, the policy approached the cube and later the target. Near each final approach, a scripted expert took over. The expert handled grasp and lift, then placement and release. A jaw change, a motion limit or a time budget could trigger an earlier handoff. The [handoff log](results/corrections.csv) records each reason and the distance at intervention. The exporter keeps only completed expert windows and starts a new clip at each discontinuity. See [collection code](../tools/collect_partial_dagger.py) and [training instructions](../smolvla_ci05/README.md).

Both checkpoints contain earlier corrections. The combined run also changes the amount of data and number of updates. This comparison cannot isolate the effect of DAgger.

## Physical evaluation

[Robot trial log](results/robot_20261218.csv) · [Evaluation procedure](operations.md#supervised-smolvla-evaluation) · [Implementation](../src/ci05_pick_place/ci05_pick_place/eval_smolvla.py)

The deployed policy used fast attention, one denoising step and one action per fresh prediction. The table guard and driver checks remained active. Count each row with `policy_started=1` once. Setup errors occurred before policy control. The confirmed fraction counts only automatic successes in the numerator and all starts in the denominator.

| Checkpoint | Starts | Success | Failure | Aborted | Guard rejected | Unknown | Setup errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| all_real | 19 | 0 | 12 | 4 | 3 | 0 | 6 |
| combined_6k | 46 | 7 | 15 | 14 | 7 | 3 | 7 |

The sessions used different reset layouts, 45 or 60 second policy budgets and different stopping rules. These pooled counts describe the archived runs. No controlled sim-to-real comparison was performed.

The [edited reel](results/reel.csv) contains seven automatically confirmed placements, four accepted by visual inspection and one on-target release during recovery after timeout. The remaining eight clips show failures. Thus 12/20 describes the selected footage. The dots show ten offline predictions using reconstructed state. Cyan means open and amber means closed. Larger dots indicate later steps. The overlay is separate from the logged commands.

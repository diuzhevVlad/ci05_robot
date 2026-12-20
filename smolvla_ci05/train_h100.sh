#!/usr/bin/env bash
set -euo pipefail

dataset_root="${1:?Usage: train_h100.sh DATASET_ROOT OUTPUT_DIR}"
output_dir="${2:?Usage: train_h100.sh DATASET_ROOT OUTPUT_DIR}"
steps=${STEPS:-10000}
batch=${BATCH_SIZE:-16}
warmup=${WARMUP_STEPS:-$((steps / 10))}
save_freq=${SAVE_FREQ:-$((steps < 2500 ? steps : 2500))}
base=${BASE_POLICY:-lerobot/smolvla_base}
test -f "$dataset_root/meta/info.json"

tuning_flags=()
if [[ "$base" == lerobot/smolvla_base ]]; then
    tuning_flags+=(--policy.pretrained_revision=5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6)
fi
if [[ ${TUNE_VISION:-0} == 1 ]]; then
    tuning_flags+=(--policy.freeze_vision_encoder=false --policy.train_expert_only=false)
fi
if [[ -n ${LEARNING_RATE:-} ]]; then
    tuning_flags+=(--policy.optimizer_lr="$LEARNING_RATE")
fi

exec lerobot-train \
    --policy.path="$base" \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --policy.input_features=null \
    --policy.chunk_size=12 \
    --policy.n_action_steps=1 \
    --policy.scheduler_warmup_steps="$warmup" \
    --policy.scheduler_decay_steps="$steps" \
    --dataset.repo_id="${DATASET_REPO_ID:-ci05/pick_place_train}" \
    --dataset.root="$dataset_root" \
    --accelerator.mixed_precision=bf16 \
    --batch_size="$batch" \
    --steps="$steps" \
    --log_freq=50 \
    --save_freq="$save_freq" \
    --env_eval_freq=0 \
    --output_dir="$output_dir" \
    "${tuning_flags[@]}"

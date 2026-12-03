#!/bin/bash
# run from train/: bash train.sh   (STEPS, DATA, OUT can be overridden)
set -e
cd "$(dirname "$0")"
DATA=${DATA:-$PWD/data/so101_cube_regions_v1}
STEPS=${STEPS:-20000}; SAVE=${SAVE:-5000}
OUT=${OUT:-$PWD/outputs/$(date +%m%d_%H%M)}
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
uv run lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=local/so101_cube_regions_v1 \
  --dataset.root=$DATA \
  --dataset.video_backend=pyav \
  --rename_map="{\"observation.images.top\": \"observation.images.camera1\", \"observation.images.wrist\": \"observation.images.camera2\"}" \
  --batch_size=64 --num_workers=6 --steps=$STEPS --save_freq=$SAVE --log_freq=25 \
  --output_dir=$OUT --job_name=smolvla_cube \
  --policy.device=cuda --policy.push_to_hub=false --wandb.enable=false

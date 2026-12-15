#!/bin/bash
source ~/.bashrc
conda activate M2F2_det
current_path=$(pwd)
export PYTHONPATH="$current_path:$PYTHONPATH"
export WANDB_MODE=disabled

export CUDA_NUM=${CUDA_NUM:-0,1}
DET=./checkpoints/stage_1_ddvqa_aug/last.pth
mkdir -p ./checkpoints/stage_3 ./checkpoints/logs

bash scripts/finetune_stage_3.sh 2>&1 | tee ./checkpoints/logs/stage3.log

CUDA_VISIBLE_DEVICES="" python scripts/merge_lora_weights_deepfake.py \
    --model-base ./checkpoints/stage_2/llava-v1.5-7b-M2F2-Det-stage-2 \
    --model-path ./checkpoints/stage_3/llava-v1.5-7b-M2F2-Det-stage-3-lora \
    --save-model-path ./checkpoints/stage_3/llava-v1.5-7b-M2F2-Det \
    --deepfake-model-path $DET \
    --deepfake-model-name efficientnet_b4

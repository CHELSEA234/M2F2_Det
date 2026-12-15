#!/bin/bash
source ~/.bashrc
conda activate M2F2_det
current_path=$(pwd)
export PYTHONPATH="$current_path:$PYTHONPATH"
export WANDB_MODE=disabled

export CUDA_NUM=${CUDA_NUM:-0,1}
FIRST_GPU=${CUDA_NUM%%,*}
BASE=./checkpoints/llava-v1.5-7b-M2F2-Det-stage-1
IMG=./utils/DDVQA_images/c23
DET=./checkpoints/stage_1_ddvqa_aug/last.pth
TH=0.6
SPLIT=./utils/DDVQA_split/ddvqa
TAGS=./utils/DDVQA_tags
OUT=./checkpoints/stage_2
mkdir -p $OUT ./checkpoints/logs

CUDA_VISIBLE_DEVICES=$FIRST_GPU python scripts/gen_tags.py --weights $DET --threshold $TH \
    --image-dir $IMG/train --out $TAGS/ddvqa_train_pred.json --exclude-prefixes
CUDA_VISIBLE_DEVICES=$FIRST_GPU python scripts/gen_tags.py --weights $DET --threshold $TH \
    --image-dir $IMG/test --out $TAGS/ddvqa_test_pred.json
python scripts/inject_tags.py --split-dir $SPLIT --inputs train_judge_only.json train_full.json \
    --tag-source $TAGS/ddvqa_train_pred.json --tag-file $TAGS/ddvqa_train_tags.json

[[ -f $OUT/llava-v1.5-7b-M2F2-Det-rand-proj/config.json ]] || \
CUDA_VISIBLE_DEVICES="" python scripts/merge_lora_weights_deepfake_random.py \
    --model-path $BASE \
    --save-model-path $OUT/llava-v1.5-7b-M2F2-Det-rand-proj \
    --deepfake-model-path $DET \
    --deepfake-model-name efficientnet_b4

bash scripts/finetune_stage_2.sh 2>&1 | tee ./checkpoints/logs/stage2.log

CUDA_VISIBLE_DEVICES="" python scripts/merge_lora_weights_deepfake.py \
    --model-base $OUT/llava-v1.5-7b-M2F2-Det-rand-proj \
    --model-path $OUT/llava-v1.5-7b-M2F2-Det-stage-2-delta \
    --save-model-path $OUT/llava-v1.5-7b-M2F2-Det-stage-2 \
    --deepfake-model-path $DET \
    --deepfake-model-name efficientnet_b4

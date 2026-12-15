#!/bin/bash
source ~/.bashrc
conda activate M2F2_det
current_path=$(pwd)
export PYTHONPATH="$current_path:$PYTHONPATH"

CUDA_NUM=${CUDA_NUM:-0}
VERSION=${VERSION:-c40}
if [[ $VERSION == c40 ]]; then
    MODEL=./checkpoints/llava-v1.5-7b-M2F2-Det
    IMG=./utils/DDVQA_images/c40
    QUESTIONS=./utils/DDVQA_eval/c40/test.jsonl
    OUT=DDVQA_exp_c40.jsonl
    EXTRA=(--deepfake-model-name densenet121 --tag-file "")
else
    MODEL=./checkpoints/stage_3/llava-v1.5-7b-M2F2-Det
    IMG=./utils/DDVQA_images/c23
    QUESTIONS=./utils/DDVQA_eval/ddvqa/test.jsonl
    OUT=DDVQA_exp.jsonl
    EXTRA=(--deepfake-model-name efficientnet_b4 --deepfake-model-path ./checkpoints/stage_1_ddvqa_aug/last.pth
           --tag-file ./utils/DDVQA_tags/ddvqa_test_pred.json)
fi
rm -f ./outputs/DDVQA/$OUT
CUDA_VISIBLE_DEVICES=$CUDA_NUM python -m llava.serve.cli_DDVQA_exp \
    --model-path $MODEL \
    --image-dir $IMG/test \
    --question-file $QUESTIONS \
    --out-name $OUT \
    "${EXTRA[@]}"

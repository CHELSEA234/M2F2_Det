# DDVQA preprocessing

This page shows how the LLaVA-format DDVQA files in `utils/` are built from the original DDVQA annotations.
All output files already ship with the repo. **These steps are optional.** Run them only to reproduce the files.

## Flow

```
DQ_FF++/total.json + utils/DDVQA_images/c23/{train,test}
  -> step 1  scripts/convert_ddvqa.py   LLaVA-format train jsons + test.jsonl
  -> step 2  scripts/gen_tags.py        detector real/fake predictions (train and test)
  -> step 3  scripts/inject_tags.py     train jsons with the detector sentence
  -> used by stage_2_train.sh, stage_3_train.sh, and the stage-3 inference scripts
```

## Inputs

| Input | Source |
|---|---|
| `DQ_FF++/total.json` | DDVQA annotations, from https://github.com/Reality-Defender/Research-DD-VQA |
| `utils/DDVQA_images/c23.zip` | Provided. Unzip with `unzip utils/DDVQA_images/c23.zip -d utils/DDVQA_images` to get `c23/train/` and `c23/test/`. |
| `checkpoints/stage_1_ddvqa_aug/last.pth` | Provided stage-1 detector checkpoint for DDVQA. |

- Image name: `{class}_{video ids}.jpg`. Class `5` = real; all other classes = fake.
- Class `2` = FaceShifter. It is kept in train and dropped from test.
- Split: 2,726 train / 242 test images. Test without FaceShifter: 219 images, 1,116 QA.

## Step 1: convert annotations

Converts `total.json` into LLaVA format. Train/test membership comes from the image folders.

```bash
python scripts/convert_ddvqa.py --ann /path/to/DQ_FF++/total.json --image-root utils/DDVQA_images/c23
```

## Step 2: detector predictions

Runs the provided stage-1 detector on each image. Probability of fake >= 0.6 -> `fake`, else `real`.
Needs one GPU. Run from the repo root with the repo on `PYTHONPATH`.

```bash
export PYTHONPATH=$(pwd):$PYTHONPATH
DET=./checkpoints/stage_1_ddvqa_aug/last.pth
# train images, FaceShifter kept (--exclude-prefixes with no values)
CUDA_VISIBLE_DEVICES=0 python scripts/gen_tags.py --weights $DET --threshold 0.6 \
    --image-dir utils/DDVQA_images/c23/train --out utils/DDVQA_tags/ddvqa_train_pred.json --exclude-prefixes
# test images, FaceShifter dropped (default --exclude-prefixes 2)
CUDA_VISIBLE_DEVICES=0 python scripts/gen_tags.py --weights $DET --threshold 0.6 \
    --image-dir utils/DDVQA_images/c23/test --out utils/DDVQA_tags/ddvqa_test_pred.json
```

## Step 3: add the detector sentence to training samples

Inserts `The detector predicts this face is {real/fake}.` after `<image>\n<deepfake>\n` in the first human turn of each sample.
GPT answers are not changed. Only the training jsons are changed; `test.jsonl` is not.

```bash
python scripts/inject_tags.py --split-dir utils/DDVQA_split/ddvqa \
    --inputs train_judge_only.json train_full.json \
    --tag-source utils/DDVQA_tags/ddvqa_train_pred.json --tag-file utils/DDVQA_tags/ddvqa_train_tags.json
```

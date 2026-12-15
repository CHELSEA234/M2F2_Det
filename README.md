# Rethinking Vision-Language Model in Face Forensics: Multi-Modal Interpretable Forged Face Detector

[![arXiv](https://img.shields.io/badge/Arxiv-2503.20188-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2503.20188) 
[![License](https://img.shields.io/badge/License-MIT%20-yellow)](./LICENSE) 
[![hf_space](https://img.shields.io/badge/🤗-Huggingface%20Checkpoint-blue.svg)](https://huggingface.co/CHELSEA234/llava-v1.5-7b-M2F2-Det)
<br>

![Visitors](https://visitor-badge.laobi.icu/badge?page_id=CHELSEA234.M2F2_Det)
[![Home Page](https://img.shields.io/badge/project_page-m2f2_det-cyan)](https://m2f2-net.github.io/M2F2-Page/)

This repository contains the implementation and datasets for the paper: Rethinking Vision-Language Model in Face Forensics: Multi-Modal Interpretable Forged Face Detector. 

The paper ([ArXiv](https://arxiv.org/pdf/2503.20188)) is presented in CVPR 2025 (Oral), and our [project page](https://m2f2-net.github.io/M2F2-Page/) is available. 

<details>
<summary>Abstract</summary>
  
> Deepfake detection is a long-established research topic vital for mitigating the spread of malicious misinformation.
Unlike prior methods that provide either binary classification results or textual explanations separately, we introduce a novel method capable of generating both simultaneously. Our method harnesses the multi-modal learning
capability of the pre-trained CLIP and the unprecedented
interpretability of large language models (LLMs) to enhance both the generalization and explainability of deepfake detection. Specifically, we introduce a multi-modal
face forgery detector (M2F2-Det) that employs tailored
face forgery prompt learning, incorporating the pre-trained
CLIP to improve generalization to unseen forgeries. Also,
M2F2-Det incorporates an LLM to provide detailed textual explanations of its detection decisions, enhancing interpretability by bridging the gap between natural language
and subtle cues of facial forgeries. Empirically, we evaluate M2F2-Det on both detection and explanation generation tasks, where it achieves state-of-the-art performance,
demonstrating its effectiveness in identifying and explaining diverse forgeries.

</details>

![Overview](asset/teaser.png)

## 0. Updates

* **[2026.12]** Code refactoring with the updated training scripts with DDVQA c23 version. 
* **[2025.07.10]** 🎉🎉🎉 Our [project page](https://m2f2-net.github.io/M2F2-Page/) is available.~
* **[2025.06.13]** 🎉🎉🎉 The first version of the code is released. See you at CVPR25.~

## 1. Setup

### 1.1 Dataset

**FF++**: We offer a preprocessed FF++dataset in the HDF5 file format [Google Drive](https://drive.google.com/drive/folders/1ovuurFCkBfmcMq7HKO5ph36U1QyL75UA?usp=sharing). The dataset consists of approximately $300$ GB of data for compression levels c23 and c40, following the naming convention ```FF++_{manipulation_type}_{compression rate}.h5```. Each file is structured as follows:

```
FF++_Deepfakes_c23.h5:
FF++_Deepfakes_c40.h5
FF++_Face2Face_c23.h5
FF++_Face2Face_c40.h5
```

**FF++ (test only)**: To quickly evaluate the detection performance, one can obtain the FF++_test_only version (around $6.7$ G) from [[Google Drive]](https://drive.google.com/file/d/1tQ0ZwsXXX-K9aWYhn_ELLgViP-T4MC70/view?usp=drive_link).

**DDVQA**: we provide the DDVQA face images in `utils/DDVQA_images/` (unzip them there), or one can download them from the DDVQA [[Project Page]](https://github.com/Reality-Defender/Research-DD-VQA).

<details>
<summary>More details</summary>
  
- File name = `{class}_{video ids}.jpg`; class `5` is real, all other classes are fake.
- The training and evaluation files (LLaVA format, with real/fake tags) are provided in `utils/DDVQA_split/ddvqa/`, `utils/DDVQA_eval/ddvqa/` and `utils/DDVQA_tags/`. To rebuild them, see [DDVQA preprocessing](docs/DDVQA_preprocessing.md).

</details>

### 1.2 Environment

We build on the environment based on LLaVA-v1.5, such as `pytorch==2.0.1+cu117 torchvision==0.16.2`. It can be created by

```bash
conda env create -f environment.yml
```

## 2. Usage and Inference

First, please download the pre-trained CLIP image encoder of LLaVA and put it in `utils/weights`: [[Google Drive]](https://drive.google.com/file/d/19oEpKB96xJVSrwkLV0ewje-W2dfBAR58/view?usp=drive_link).

#### 2.1 Detection performance:

Download **FF++ (test only)** and modify this [line](./stage_1_detection_inference.py#L145). Then put M2F2-Det's detector-only weights [[Google Drive]](https://drive.google.com/file/d/1X1ZUZkCwqg9mrsqoOS0EoO3v5WABNBAw/view?usp=drive_link) in `checkpoints/stage_1` and run:

```bash
bash stage_1_inference.sh
```

#### 2.2 Usage of the stage-1 detector on a single input:

Put the detector-only weights in `checkpoints/stage_1` (see above). Sample FF++ c40 test frames are in `asset/npy` (`[224, 224, 3]` uint8 RGB).

```python
from M2F2_Det_API import M2F2Det_API
from PIL import Image
import numpy as np

npy_path = 'asset/npy/fake_Deepfakes_000_003_f0.npy'
Image.fromarray(np.load(npy_path)).save('input.png')    ## save the input as an RGB image

det = M2F2Det_API()                                     ## initialize
res, prob = det.detect(npy_path, verbose=True)          ## res: 1 fake / 0 real, prob: probability of fake

## raw image (full frame, not a cropped face): crop the face with dlib first. Samples are in asset/raw.
raw_path = 'asset/raw/fake_Deepfakes_000_003_f0.png'
det.crop_face(raw_path).save('face.png')                ## save the cropped face
res, prob = det.detect(raw_path, crop_face=True, verbose=True)
```

#### 2.3 Explanation performance:

Run the eval code as follows to get the numerical scores on our pre-cached results:

```bash
python eval/eval_judgement.py
python eval/eval_explanation.py
```

First please unzip `utils/DDVQA_images/c40.zip` and put M2F2-Det weights [[Hugging Face]](https://huggingface.co/CHELSEA234/llava-v1.5-7b-M2F2-Det) under `checkpoints`:

```bash
cd checkpoints
git lfs clone https://huggingface.co/CHELSEA234/llava-v1.5-7b-M2F2-Det
cd ..
bash stage_3_inference_det.sh  ## results into outputs/DDVQA/DDVQA_det_c40.jsonl
bash stage_3_inference_exp.sh  ## results into outputs/DDVQA/DDVQA_exp_c40.jsonl
```

## 3. Gradio Demo:

We set up our demo based on the awesome LLaVA repos at [link](https://github.com/haotian-liu/LLaVA?tab=readme-ov-file#demo). The demo uses the M2F2-Det weights (`checkpoints/llava-v1.5-7b-M2F2-Det`). To launch a Gradio demo locally, please run the following commands one by one.

1. Launch a controller

`python -m llava.serve.controller --host 0.0.0.0 --port 10000` 

2. Launch a gradio web server

`python -m llava.serve.gradio_web_server --controller http://localhost:10000 --model-list-mode reload` 

3. Launch a model worker

`python -m llava.serve.model_worker --host 0.0.0.0 --controller http://localhost:10000 --port 40000 --worker http://localhost:40000 --model-path ./checkpoints/llava-v1.5-7b-M2F2-Det` 

4. For a better user experience, please first check out cropped images from `utils/DDVQA_images/` with the prompt "**Determine the authenticity of this image**".

## 4. Train

#### 4.1 Stage-1: A Binary Detector Training

After setting up the dataset and environment, please run the following command, which produces **Stage-1-weights** (pre-trained binary detector weights in `*.pth`).

```bash
bash stage_1_train.sh
```

<details>
<summary>Note</summary>

1. The pre-trained CLIP image encoder is the `vision_tower.pth`, which must match the LLaVA version used, and LLaVA's CLIP encoder differs from the one imported `CLIP transformers`. If using a new CLIP-based model, load weights from LLaVA's pretrained models from scratch~
2. In `sequence/models/M2F2_Det/models/model.py`, preprocessing is defined in the `forward()` function without additional pipeline preprocessing. This originates from LLaVA's preprocessing flow. New models must use identical preprocessing here to ensure input consistency when integrated into LLaVA.
</details>


#### 4.2 Stage-2: Multi-Modal Alignment

```bash
bash stage_2_train.sh
```

Stages 2 and 3 use the stage-1 detector fine-tuned on DDVQA train images (CLIP frozen). Please download the provided checkpoint [[Google Drive]](https://drive.google.com/file/d/1kUPkAHd2PH8NEDDNLFRiQ85bk-gdR5nX/view?usp=drive_link) and put it at `checkpoints/stage_1_ddvqa_aug/last.pth`.

<details>
<summary>Initialization</summary>

We merge **LLaVA-1.5-7b** and **Stage-1-weights** to initialize **LLaVADeepfakeCasualLM**, which needs to modify `config.json` of the base model (_i.e._, LLaVA-1.5-7b) as follows:

```json
{
  "_name_or_path": "LLaVA-1.5-7b",
  ...
  "architectures": ["LlavaLlamaForCausalLMDeepfake"],
  "mm_vision_select_feature": "cls_patch",  // Changed from 'patch' to 'cls_patch'
  ...
}
```
  
We offer an available template and required pre-trained weights in [Google Drive](https://drive.google.com/drive/folders/1H0KcBQDu9-L0DMz0d66z1rabIy3FpGIH?usp=sharing). Set `BASE` in `stage_2_train.sh` to this model. The following randomly initializes the deepfake projector, which produces **Stage-2-init-weights**:

```bash
python scripts/merge_lora_weights_deepfake_random.py \
  --model-path LLaVA-1.5-7b-with-updated-config \
  --save-model-path ./checkpoints/stage_2/llava-v1.5-7b-M2F2-Det-rand-proj \
  --deepfake-model-path ./checkpoints/stage_1_ddvqa_aug/last.pth
```

`stage_2_train.sh` reuses this initialization if it already exists.
</details>

<details>
<summary>Train MLP layers</summary>

Using **Stage-2-init-weights**, the following trains the deepfake projector (LLM frozen) on the tagged judgement data and results in **Stage-2-weights-Delta**.

```bash
bash scripts/finetune_stage_2.sh
```

Key parameters to modify in the script:

```bash
--model_name_or_path    # Stage-2-init-weights
--data_path             # Training data JSON (utils/DDVQA_split/ddvqa/train_judge_only_tag.json)
--image_folder          # Base path prefix for "image" keys in data
--vision_tower          # CLIP path (we use openai/clip-vit-large-patch14-336.)
--deepfake_ckpt_path    # Detector weights (checkpoints/stage_1_ddvqa_aug/last.pth)
--output_dir            # Output directory for Stage-2-weights-Delta.
```
</details>

<details>
<summary>Merging</summary>

After fine-tuning, the following code merges **Stage-2-weights-Delta** with **Stage-2-init-weights** into **Stage-2-weights** as:

```bash
python scripts/merge_lora_weights_deepfake.py \
  --model-path ./checkpoints/stage_2/llava-v1.5-7b-M2F2-Det-stage-2-delta \
  --model-base ./checkpoints/stage_2/llava-v1.5-7b-M2F2-Det-rand-proj \
  --save-model-path ./checkpoints/stage_2/llava-v1.5-7b-M2F2-Det-stage-2 \
  --deepfake-model-path ./checkpoints/stage_1_ddvqa_aug/last.pth
```
</details>


#### 4.3 Stage-3: LoRA Finetuning

```bash
bash stage_3_train.sh
```

<details>
<summary>LoRA</summary>

Using the **Stage-2-weights**, the following command conducts the LoRA fine-tuning (r 128, alpha 256) on the full tagged question-answer data to generate **Stage-3-weights-Delta**.

```bash
bash scripts/finetune_stage_3.sh
```

Key parameters to modify in the script:

```bash
--model_name_or_path    # Stage-2-weights
--data_path             # utils/DDVQA_split/ddvqa/train_full_tag.json
--output_dir            # Output directory for Stage-3-weights-Delta (the name must contain "lora").
```
</details>

<details>
<summary>Merging</summary>

After training, we merge **Stage-3-weights-Delta** into **M2F2-Det** for the inference, as:

```bash
python scripts/merge_lora_weights_deepfake.py \
  --model-path ./checkpoints/stage_3/llava-v1.5-7b-M2F2-Det-stage-3-lora \
  --model-base ./checkpoints/stage_2/llava-v1.5-7b-M2F2-Det-stage-2 \
  --save-model-path ./checkpoints/stage_3/llava-v1.5-7b-M2F2-Det \
  --deepfake-model-path ./checkpoints/stage_1_ddvqa_aug/last.pth
```
</details>

#### 4.4 Evaluation

Unzip `utils/DDVQA_images/c23.zip`, then run inference with the trained model and the eval code:

```bash
VERSION=c23 bash stage_3_inference_det.sh  ## results into outputs/DDVQA/DDVQA_det.jsonl
VERSION=c23 bash stage_3_inference_exp.sh  ## results into outputs/DDVQA/DDVQA_exp.jsonl
python eval/eval_judgement.py --predict_path outputs/DDVQA/DDVQA_det.jsonl
python eval/eval_explanation.py --predict_path outputs/DDVQA/DDVQA_exp.jsonl --gt_path utils/DDVQA_eval/ddvqa/test.jsonl
```

<details>
<summary> DDVQA test results (FaceShifter excluded from test): </summary>

- Judgement: accuracy **94.06%**, F1 **95.27%**.
- Explanation: mean BLEU-1–4 **0.5853**, ROUGE-L **0.7663**, CIDEr **4.4201**. 
</details>
  
## 5. Quick Start of Source Code

A quick view of the code structure:

```bash
./M2F2-Det
    ├── stage_1_detection.py (train the stage-1 detector on FF++)
    ├── stage_1_detection_inference.py (evaluate a detector checkpoint on FF++ test: AUC / accuracy)
    ├── stage_{1,2,3}_train.sh (training: stage-1 detector; stage 2 tags + projector; stage 3 LoRA)
    ├── stage_1_inference.sh, stage_3_inference_{det,exp}.sh (inference: FF++ detection; DDVQA judgement and explanation)
    ├── M2F2_Det_API.py (detector API: one image → real/fake and probability; optional dlib face crop)
    ├── M2F2_Det_LLM_API.py (full-model API: one image → detector tag + LLM answer)
    ├── sequence (stage-1 detector)
    │      ├── models
    │      │      ├── M2F2_Det/models/model.py (M2F2Det)
    │      │      ├── M2F2_Det/models/text_encoder.py (CLIP text encoder wrapper)
    │      │      ├── M2F2_Det/models/vision_encoder.py (CLIP image encoder wrapper, LLaVA's vision_tower.pth)
    │      │      ├── LaPlacianMs.py (laplacian filter on the feature map)
    │      │      └── GaussianSmoothing.py (self-made smoothing functions)
    │      ├── runjobs_utils.py (logging, checkpoint save and load)
    │      └── torch_utils.py (metrics: ROC, accuracy; learning-rate helpers)
    ├── dataset 
    │      ├── vdataset.py (FF++ h5 datasets for training and inference)
    │      ├── process.py (augmentations: blur, noise, JPEG)
    │      └── utils.py (default transforms and dataloaders)
    ├── llava (LLaVA-1.5 with the deepfake branch)
    │      ├── model/language_model/llava_llama.py
    │      ├── model/builder.py (load a merged model: load_deepfake_model)
    │      ├── model/deepfake 
    │      ├── train/train_deepfake.py (stage-2 and stage-3 training)
    │      ├── serve/cli_DDVQA_det.py (DDVQA test inference: real/fake judgement)
    │      ├── serve/cli_DDVQA_exp.py (DDVQA test inference: explanations)
    │      └── serve/... (Gradio demo: controller, web server, model worker)
    ├── scripts
    │      ├── finetune_stage_2.sh, finetune_stage_3.sh (DeepSpeed training of stage 2 and stage 3)
    │      ├── gen_tags.py (detector predictions → real/fake tag file)
    │      ├── inject_tags.py (add the tag to the training jsons)
    │      ├── merge_lora_weights_deepfake_random.py 
    │      ├── merge_lora_weights_deepfake.py (merge projector / LoRA weights → full model)
    │      └── zero2.json, zero3.json, ... (DeepSpeed configs)
    ├── eval
    │      ├── eval_judgement.py (accuracy, F1, precision, recall of real/fake answers)
    │      └── eval_explanation.py (BLEU-1–4, ROUGE-L, CIDEr; SPICE needs Java)
    ├── utils (data: DDVQA images, splits, eval ground truth, tags; FF++ splits; put CLIP weights in weights/)
    ├── checkpoints (put the detector and LLM weights in.)
    ├── asset (teaser figure and sample inputs: npy/ face crops, raw/ full frames)
    └── outputs (model predictions on DDVQA test)
```

### Reference

If you would like to use our work, please cite:

```Bibtex
@inproceedings{ M2F2_Det_xiao,
  author = { Xiao Guo and Xiufeng Song and Yue Zhang and Xiaohong Liu and Xiaoming Liu },
  title = { Rethinking Vision-Language Model in Face Forensics: Multi-Modal Interpretable Forged Face Detector },
  booktitle = {Computer Vision and Pattern Recognition },
  year = { 2025 },
}

@inproceedings{ DDVQA,
  title={Common sense reasoning for deepfake detection},
  author={Zhang, Yue and Colman, Ben and Guo, Xiao and Shahriyari, Ali and Bharaj, Gaurav},
  booktitle={European Conference on Computer Vision},
  year={2024}
}
```

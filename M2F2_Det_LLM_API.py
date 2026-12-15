# coding: utf-8
# author: Xiao Guo and Xiufeng Song
"""API for the full M2F2-Det model (detector + LLM) on a user input."""
import numpy as np
import torch
import torch.nn.functional as F

from M2F2_Det_API import M2F2Det_API
from llava.constants import IMAGE_TOKEN_INDEX, DEEPFAKE_TOKEN_INDEX
from llava.mm_utils import tokenizer_hybrid_token, get_model_name_from_path
from llava.model.builder import load_deepfake_model

SYSTEM = ("Assistant: A chat between a curious human and an artificial intelligence assistant. "
          "The assistant gives helpful, detailed, and polite answers to the human's questions.")
TAG_TEMPLATE = "The detector predicts this face is {}."
JUDGE_QUESTION = "Determine the authenticity. Is the image real or fake?"


class M2F2Det_LLM_API:
    load_input = M2F2Det_API.load_input
    crop_face = M2F2Det_API.crop_face

    def __init__(self, model_path='./checkpoints/llava-v1.5-7b-M2F2-Det', detector_weights=None,
                 threshold=0.6, use_tag=True, device='cuda', deepfake_model_name='densenet121'):
        self.device = torch.device(device)
        self.threshold = threshold
        self.use_tag = use_tag and deepfake_model_name == 'efficientnet_b4'
        self.face_detector = None
        self.tokenizer, self.model, _, _ = load_deepfake_model(model_path, None, get_model_name_from_path(model_path),
                                                               deepfake_model_name=deepfake_model_name)
        self.model.eval()
        self.model = self.model.to(self.device)
        if detector_weights is None and deepfake_model_name == 'efficientnet_b4':
            detector_weights = './checkpoints/stage_1_ddvqa_aug/last.pth'
        self.model.load_deepfake_encoder(detector_weights or self.model.config.deepfake_model_path, verbose=False)

    @torch.no_grad()
    def detector_prob(self, img):
        """Stage-1 detector's probability of fake for a PIL face crop."""
        x = self.model.prepare_deepfake_inputs([img])
        return F.softmax(self.model.detect_deepfake(x), dim=-1)[0, 1].item()

    @torch.no_grad()
    def _generate(self, img, prompt, max_new_tokens):
        input_ids = tokenizer_hybrid_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, DEEPFAKE_TOKEN_INDEX,
                                           return_tensors='pt').unsqueeze(0).to(self.model.device)
        out = self.model.generate(input_ids, images=[img], image_sizes=[img.size], deepfake_inputs=[img],
                                  do_sample=False, num_beams=1, max_new_tokens=max_new_tokens, use_cache=True,
                                  return_dict_in_generate=True)
        return self.tokenizer.decode(out['sequences'][0], skip_special_tokens=True).strip()

    def _prepare(self, path, crop_face):
        img = self.crop_face(path) if crop_face else self.load_input(path)
        if not self.model.use_stage1_detector:    # densenet121: no detector probability, no tag
            return img, None, None
        prob = self.detector_prob(img)
        tag = 'fake' if prob >= self.threshold else 'real'
        return img, prob, tag

    def detect(self, path, crop_face=False, verbose=False, max_new_tokens=512):
        """Real/fake judgement with explanation. Returns {'answer', 'tag', 'prob'}."""
        img, prob, tag = self._prepare(path, crop_face)
        tag_line = TAG_TEMPLATE.format(tag) + "\n " if self.use_tag else ""
        prompt = f"{SYSTEM}###Human: <image>\n <deepfake>\n {tag_line}{JUDGE_QUESTION} ###Assistant:"
        answer = self._generate(img, prompt, max_new_tokens)
        if verbose:
            print(f'{path}: detector {tag} (prob of fake {prob if prob is None else round(prob, 4)})\n  LLM: {answer}')
        return {'answer': answer, 'tag': tag, 'prob': prob}

    def ask(self, path, question, crop_face=False, verbose=False, max_new_tokens=512):
        """Any question about the face, e.g. "Does the person's skin look real/fake?".
        Returns {'answer', 'tag', 'prob'}."""
        img, prob, tag = self._prepare(path, crop_face)
        tag_line = TAG_TEMPLATE.format(tag) + "\n" if self.use_tag else ""
        prompt = f"{SYSTEM}###Human: <image>\n<deepfake>\n{tag_line}{question.strip()} ###Assistant:"
        answer = self._generate(img, prompt, max_new_tokens)
        if verbose:
            print(f'{path}: detector {tag} (prob of fake {prob if prob is None else round(prob, 4)})\n  Q: {question}\n  A: {answer}')
        return {'answer': answer, 'tag': tag, 'prob': prob}


if __name__ == '__main__':
    import glob
    llm = M2F2Det_LLM_API()
    for npy_path in sorted(glob.glob('asset/npy/*.npy')):
        llm.detect(npy_path, verbose=True)

# coding: utf-8
# author: Xiao Guo and Xiufeng Song
"""API for the stage-1 M2F2-Det detector on a user input."""
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from dataset.process import get_image_transformation_from_cfg
from sequence.models.M2F2_Det.models.model import M2F2Det

FACE_SIZE = 224


def get_val_transformation_cfg():
    cfg = {
        'post': {
            'blur': {'prob': 0.0, 'sig': [0.0, 3.0]},
            'jpeg': {'prob': 0.0, 'method': ['cv2', 'pil'], 'qual': [30, 100]},
            'noise': {'prob': 0.0, 'var': [0.01]},
        },
        'flip': False,
    }
    return cfg


def get_boundingbox(face, width, height, scale=1.3, minsize=None):
    """Square box around a dlib face, enlarged by `scale`."""
    x1, y1, x2, y2 = face.left(), face.top(), face.right(), face.bottom()
    size_bb = int(max(x2 - x1, y2 - y1) * scale)
    if minsize and size_bb < minsize:
        size_bb = minsize
    center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
    x1 = max(int(center_x - size_bb // 2), 0)
    y1 = max(int(center_y - size_bb // 2), 0)
    size_bb = min(width - x1, size_bb)
    size_bb = min(height - y1, size_bb)
    return x1, y1, size_bb


class M2F2Det_API:
    def __init__(self, weights='./checkpoints/stage_1/current_model_180.pth', device='cuda'):
        self.device = torch.device(device)
        self.transform = get_image_transformation_from_cfg(get_val_transformation_cfg())
        self.face_detector = None

        self.model = M2F2Det(
            clip_text_encoder_name="openai/clip-vit-large-patch14-336",
            clip_vision_encoder_name="openai/clip-vit-large-patch14-336",
            deepfake_encoder_name='efficientnet_b4',
            hidden_size=1792,
        )
        ckpt = torch.load(weights, map_location='cpu')
        state_dict = {k[len('module.'):] if k.startswith('module.') else k: v
                      for k, v in ckpt['model_state_dict'].items()}
        self.model.load_state_dict(state_dict, strict=True)
        del ckpt
        self.model = self.model.to(self.device).eval()

    def load_input(self, path):
        """.npy frame or image file -> RGB PIL image."""
        if isinstance(path, Image.Image):
            return path.convert('RGB')
        if os.path.splitext(path)[1].lower() == '.npy':
            frame = np.load(path)
            if frame.ndim != 3 or frame.shape[-1] != 3:
                raise ValueError(f'Expected an [H, W, 3] frame, got shape {frame.shape} from {path}')
            return Image.fromarray(frame.astype(np.uint8))
        return Image.open(path).convert('RGB')

    def crop_face(self, path):
        """Raw image -> 224 x 224 face crop."""
        import dlib
        if self.face_detector is None:
            self.face_detector = dlib.get_frontal_face_detector()
        image = np.array(self.load_input(path))
        height, width = image.shape[:2]
        gray = np.array(Image.fromarray(image).convert('L'))
        faces = self.face_detector(gray, 1)
        if len(faces) == 0:
            raise ValueError(f'No face detected in {path}')
        face = max(faces, key=lambda f: f.width() * f.height())    # biggest face
        x, y, size = get_boundingbox(face, width, height)
        crop = Image.fromarray(image[y:y + size, x:x + size])
        return crop.resize((FACE_SIZE, FACE_SIZE), Image.BILINEAR)

    @torch.no_grad()
    def detect(self, path, crop_face=False, verbose=False):
        """Return (res, prob): res 1 = fake, 0 = real; prob = probability of fake.
        Set crop_face=True for a raw image that is not already a cropped face."""
        img = self.crop_face(path) if crop_face else self.load_input(path)
        img_t = self.transform(img).unsqueeze(0).to(self.device)
        pred = self.model(img_t, return_dict=True)['pred']
        prob = F.softmax(pred.float(), dim=-1)[0, 1].item()
        res = int(prob >= 0.5)
        if verbose:
            print(f'{path}: {"Fake" if res else "Real"} (prob of fake {prob:.4f})')
        return res, prob


if __name__ == '__main__':
    import glob
    det = M2F2Det_API()
    for npy_path in sorted(glob.glob('asset/npy/*.npy')):
        det.detect(npy_path, verbose=True)

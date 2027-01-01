"""Grad-CAM explanations on the exact input the classifier sees (lung crop)."""

from __future__ import annotations

import numpy as np
from PIL import Image

from .classifier import cam_target_layer


class GradCamExplainer:
    def __init__(self, model):
        from pytorch_grad_cam import GradCAM

        self.cam = GradCAM(model=model, target_layers=[cam_target_layer(model)])

    def overlay(self, x_tensor, pil_gray: Image.Image, target: int = 1) -> np.ndarray:
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        heat = self.cam(input_tensor=x_tensor, targets=[ClassifierOutputTarget(target)])[0]
        h, w = heat.shape
        rgb = np.asarray(pil_gray.convert("RGB").resize((w, h)), dtype=np.float32) / 255.0
        return show_cam_on_image(rgb, heat, use_rgb=True)

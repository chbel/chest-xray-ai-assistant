"""Grad-CAM on the exact input the classifier sees, and a measure of where it looks."""

from __future__ import annotations

import numpy as np
from PIL import Image

from .classifier import cam_target_layer
from .data import split_la, to_model_tensor
from .metrics import energy_inside


class GradCamExplainer:
    def __init__(self, model, img_size: int = 224, device: str = "cuda"):
        from pytorch_grad_cam import GradCAM

        self.cam = GradCAM(model=model, target_layers=[cam_target_layer(model)])
        self.img_size = img_size
        self.device = device

    def heatmap(self, roi: Image.Image, target: int) -> np.ndarray:
        """Grad-CAM for class `target` (0 = normal, 1 = pneumonia).

        Use the predicted class: maps are rescaled to [0, 1], so the map of a rejected class
        mostly shows amplified noise.
        """
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        x = to_model_tensor(roi, self.img_size).unsqueeze(0).to(self.device)
        return self.cam(input_tensor=x, targets=[ClassifierOutputTarget(target)])[0]

    def overlay(self, roi: Image.Image, target: int) -> np.ndarray:
        from pytorch_grad_cam.utils.image import show_cam_on_image

        gray = split_la(roi, self.img_size)[0].numpy() / 255.0
        return show_cam_on_image(np.repeat(gray[..., None], 3, axis=2), self.heatmap(roi, target), use_rgb=True)

    def lung_energy(self, roi: Image.Image, target: int) -> float:
        return energy_inside(self.heatmap(roi, target), split_la(roi, self.img_size)[1].numpy())

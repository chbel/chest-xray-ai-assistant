"""Inference pipeline: the same preprocessing as training, calibrated probabilities, Grad-CAM, YOLO."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .classifier import tta_views
from .data import to_model_tensor
from .explain import GradCamExplainer
from .segmentation import prepare_input


class CXRPipeline:
    def __init__(self, cfg, segmenter, classifier, temperature=1.0, threshold=0.5, detector=None, device="cuda"):
        self.cfg = cfg
        self.segmenter = segmenter
        self.classifier = classifier.eval()
        self.temperature = temperature
        self.threshold = threshold
        self.detector = detector
        self.device = device
        self.explainer = GradCamExplainer(classifier)

    def prepare(self, pil_img):
        return prepare_input(pil_img, self.segmenter, self.cfg.crop_margin, self.cfg.use_clahe)

    def classify(self, pil_img):
        crop, seg_ok = self.prepare(pil_img)
        x = to_model_tensor(crop, self.cfg.img_size).unsqueeze(0).to(self.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            logits = torch.stack([self.classifier(v).float() for v in tta_views(x, self.cfg.tta)]).mean(0)
        p = float(F.softmax(logits.float().cpu() / self.temperature, dim=1)[0, 1])
        return {"Normal": 1 - p, "Pneumonia": p}, seg_ok, crop

    def gradcam(self, crop):
        x = to_model_tensor(crop, self.cfg.img_size).unsqueeze(0).to(self.device)
        return self.explainer.overlay(x, crop)

    def detect(self, pil_img):
        rgb = pil_img.convert("RGB")
        if self.detector is None:
            return [], np.asarray(rgb)
        r = self.detector.predict(rgb, conf=self.cfg.yolo_conf, verbose=False)[0]
        boxes = [
            {"finding": r.names[int(c)], "confidence": round(float(cf), 2), "box_xyxy": [round(float(v)) for v in xy]}
            for xy, cf, c in zip(r.boxes.xyxy, r.boxes.conf, r.boxes.cls, strict=True)
        ]
        return boxes, r.plot()[..., ::-1]  # BGR -> RGB

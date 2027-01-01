"""Inference pipeline: training-time preprocessing, calibrated probability, Grad-CAM, detection."""

from __future__ import annotations

import numpy as np
import torch
from PIL import ImageDraw

from .classifier import probs_from_logits, tta_views
from .cropping import mask_box
from .data import to_model_tensor
from .explain import GradCamExplainer
from .segmentation import prepare_input


class CXRPipeline:
    def __init__(self, cfg, segmenter, classifier, calibration=(1.0, 0.0), threshold=0.5, detector=None,
                 detector_classes=None, device="cuda"):
        self.cfg = cfg
        self.segmenter = segmenter
        self.classifier = classifier.eval()
        self.calibration = tuple(calibration)
        self.threshold = threshold
        self.detector = detector
        self.detector_classes = list(detector_classes or [])
        self.device = device
        self.explainer = GradCamExplainer(classifier, cfg.img_size, device)

    def prepare(self, pil_img):
        return prepare_input(pil_img, self.segmenter, self.cfg.crop_margin, self.cfg.use_clahe)

    def classify(self, pil_img):
        roi, seg_ok = self.prepare(pil_img)
        x = to_model_tensor(roi, self.cfg.img_size).unsqueeze(0).to(self.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            logits = torch.stack([self.classifier(v).float() for v in tta_views(x, self.cfg.tta)]).mean(0)
        p = float(probs_from_logits(logits.cpu(), self.calibration)[0])
        return {"Normal": 1 - p, "Pneumonia": p}, seg_ok, roi

    def gradcam(self, roi, p_pneumonia: float):
        """Grad-CAM of the predicted class."""
        return self.explainer.overlay(roi, int(p_pneumonia >= self.threshold))

    def detect(self, pil_img):
        """Detect on the thoracic crop; boxes are returned in full-image coordinates."""
        gray = pil_img.convert("L")
        canvas = pil_img.convert("RGB")
        if self.detector is None or not self.detector_classes:
            return [], np.asarray(canvas)
        arr = np.asarray(gray)
        y0, y1, x0, x1 = mask_box(self.segmenter.mask(arr), self.cfg.det_crop_margin) or (0, arr.shape[0], 0, arr.shape[1])
        r = self.detector.predict(
            gray.crop((x0, y0, x1, y1)).convert("RGB"), imgsz=self.cfg.yolo_imgsz, conf=self.cfg.yolo_conf, verbose=False
        )[0]
        boxes = []
        draw = ImageDraw.Draw(canvas)
        for xy, cf, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist(), strict=True):
            name = r.names[int(c)]
            if name not in self.detector_classes:
                continue
            full = [round(xy[0] + x0), round(xy[1] + y0), round(xy[2] + x0), round(xy[3] + y0)]
            boxes.append({"finding": name, "confidence": round(cf, 2), "box_xyxy": full})
            draw.rectangle(full, outline=(255, 140, 0), width=max(2, canvas.width // 250))
            draw.text((full[0] + 4, full[1] + 4), f"{name} {cf:.2f}", fill=(255, 140, 0))
        return boxes, np.asarray(canvas)

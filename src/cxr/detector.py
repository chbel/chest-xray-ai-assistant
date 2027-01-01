"""YOLO11 detector trained on the thoracic region, with patient-level splits."""

from __future__ import annotations

import glob
import os
import shutil
from collections import Counter

import numpy as np
import yaml
from PIL import Image

from .boxes import crop_labels, read_labels
from .cropping import mask_box
from .splits import IMG_EXT, group_split
from .utils import quiet


def build_roi_dataset(src: str, dst: str, segmenter, cfg) -> tuple[str, dict]:
    """Crop every image to the thorax, remap the boxes and re-split by patient.

    The crop is a plain bounding box (no masking), because effusions, pneumothoraces and
    cardiomegaly are defined by what happens at the border of the lungs.
    """
    items = []
    for img in sorted(p for p in glob.glob(os.path.join(src, "*", "images", "*")) if p.lower().endswith(IMG_EXT)):
        stem = os.path.splitext(os.path.basename(img))[0]
        labels = read_labels(os.path.join(os.path.dirname(os.path.dirname(img)), "labels", stem + ".txt"))
        if len(labels):
            items.append((img, int(Counter(labels[:, 0]).most_common(1)[0][0]), labels))
    if not items:
        raise FileNotFoundError(f"No labelled images found in {src}")
    label_of = {p: lab for p, _, lab in items}
    splits = group_split([(p, c) for p, c, _ in items], cfg.val_frac, cfg.test_frac, cfg.seed)

    shutil.rmtree(dst, ignore_errors=True)
    stats = {"boxes": 0, "boxes_dropped": 0, "uncropped": 0}
    for split, split_items in zip(("train", "val", "test"), splits, strict=True):
        for kind in ("images", "labels"):
            os.makedirs(os.path.join(dst, split, kind), exist_ok=True)
        for path, _ in split_items:
            img = Image.open(path).convert("L")
            gray = np.asarray(img)
            box = mask_box(segmenter.mask(gray), cfg.det_crop_margin)
            if box is None:
                box = (0, gray.shape[0], 0, gray.shape[1])
                stats["uncropped"] += 1
            y0, y1, x0, x1 = box
            new = crop_labels(label_of[path], gray.shape, box)
            stats["boxes"] += len(label_of[path])
            stats["boxes_dropped"] += len(label_of[path]) - len(new)
            stem = os.path.splitext(os.path.basename(path))[0]
            img.crop((x0, y0, x1, y1)).save(os.path.join(dst, split, "images", stem + ".png"))
            with open(os.path.join(dst, split, "labels", stem + ".txt"), "w") as f:
                f.writelines(f"{int(r[0])} " + " ".join(f"{v:.6f}" for v in r[1:]) + "\n" for r in new)
        stats[split] = len(split_items)

    with open(os.path.join(src, "data.yaml")) as f:
        names = yaml.safe_load(f)["names"]
    out = os.path.join(dst, "data.yaml")
    with open(out, "w") as f:
        yaml.safe_dump({"path": os.path.abspath(dst), "train": "train/images", "val": "val/images",
                        "test": "test/images", "names": names}, f)
    return out, stats


def train_yolo(cfg, data_yaml: str, project: str, name: str = "nih", log=print) -> str:
    from ultralytics import YOLO

    with quiet():
        model = YOLO(cfg.yolo_model)

    def report(trainer):
        ep = trainer.epoch + 1
        if ep % 10 == 0:
            log(f"epoch {ep:3d}/{trainer.epochs}  val mAP50 {trainer.metrics.get('metrics/mAP50(B)', 0):.3f}")

    model.add_callback("on_fit_epoch_end", report)
    model.train(
        data=data_yaml,
        epochs=cfg.yolo_epochs,
        imgsz=cfg.yolo_imgsz,
        batch=cfg.yolo_batch,
        patience=cfg.yolo_patience,
        # Radiographs: no flip (the heart is on the left), no colour, mild geometry.
        fliplr=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.2,
        degrees=5.0,
        scale=0.2,
        mosaic=0.3,
        cos_lr=True,
        project=project,
        name=name,
        exist_ok=True,
        plots=False,
        verbose=False,
        seed=cfg.seed,
    )
    return os.path.join(project, name, "weights", "best.pt")


def evaluate_yolo(model, data_yaml: str, split: str) -> dict:
    res = model.val(data=data_yaml, split=split, verbose=False, plots=False)
    per_class = {model.names[int(c)]: float(ap) for c, ap in zip(res.box.ap_class_index, res.box.ap50, strict=False)}
    return {
        "mAP50": float(res.box.map50),
        "mAP50-95": float(res.box.map),
        "precision": float(res.box.mp),
        "recall": float(res.box.mr),
        "AP50_per_class": per_class,
    }


def reliable_classes(val_metrics: dict, min_ap50: float) -> list[str]:
    """Classes good enough on validation to be shown to a user."""
    return sorted(k for k, v in val_metrics["AP50_per_class"].items() if v >= min_ap50)

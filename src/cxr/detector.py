"""YOLO11 detector: dataset config, training, evaluation with per-class AP."""

from __future__ import annotations

import os

import yaml


def prepare_yolo_yaml(det_dir: str) -> str:
    """Rewrite Roboflow's data.yaml with absolute paths (relative paths often break)."""
    with open(os.path.join(det_dir, "data.yaml")) as f:
        data = yaml.safe_load(f)
    paths = {k: os.path.join(det_dir, v, "images") for k, v in [("train", "train"), ("val", "valid"), ("test", "test")]}
    data["train"] = paths["train"]
    data["val"] = paths["val"] if os.path.isdir(paths["val"]) else paths["train"]
    if os.path.isdir(paths["test"]):
        data["test"] = paths["test"]
    else:
        data.pop("test", None)
    data.pop("path", None)
    out = os.path.join(det_dir, "data_fixed.yaml")
    with open(out, "w") as f:
        yaml.safe_dump(data, f)
    return out


def train_yolo(cfg, data_yaml: str, project: str, name: str = "nih") -> str:
    from ultralytics import YOLO

    YOLO(cfg.yolo_model).train(
        data=data_yaml,
        epochs=cfg.yolo_epochs,
        imgsz=cfg.yolo_imgsz,
        batch=cfg.yolo_batch,
        patience=15,
        fliplr=0.0,  # no horizontal flip for chest X-rays
        cos_lr=True,
        project=project,
        name=name,
        exist_ok=True,
        plots=True,
        seed=cfg.seed,
    )
    return os.path.join(project, name, "weights", "best.pt")


def evaluate_yolo(weights: str, data_yaml: str):
    from ultralytics import YOLO

    model = YOLO(weights)
    res = model.val(data=data_yaml, split="val", verbose=False, plots=True)
    per_class = {model.names[int(c)]: float(ap) for c, ap in zip(res.box.ap_class_index, res.box.ap50, strict=False)}
    metrics = {
        "mAP50": float(res.box.map50),
        "mAP50-95": float(res.box.map),
        "precision": float(res.box.mp),
        "recall": float(res.box.mr),
        "AP50_per_class": per_class,
    }
    return model, metrics

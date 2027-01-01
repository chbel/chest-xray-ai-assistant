"""Single source of truth for every setting of the project."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import yaml


@dataclass
class Config:
    # Reproducibility
    seed: int = 42

    # Outputs of a run go to <save_dir>/<run_name>; change the name to start a new experiment
    run_name: str = "roi_v2"

    # Paths (Google Colab defaults)
    save_dir: str = "/content/drive/MyDrive/cxr_project"
    data_dir: str = "/content/data"

    # Datasets (Roboflow Universe)
    cls_workspace: str = "mohamed-traore-2ekkp"
    cls_project: str = "chest-x-rays-qjmia"
    cls_version: int | None = 2
    det_workspace: str = "roboflow100vl-full"
    det_project: str = "nih-xray-sbyy"
    det_version: int | None = None  # None = latest version

    # Patient-level split
    val_frac: float = 0.15
    test_frac: float = 0.15

    # Preprocessing (anti-shortcut)
    crop_margin: float = 0.05
    keep_heart: bool = True
    use_clahe: bool = True

    # Classifier
    arch: str = "densenet121-res224-all"
    img_size: int = 224
    batch_size: int = 32
    num_workers: int = 2
    head_epochs: int = 3
    ft_epochs: int = 20
    patience: int = 5
    lr_head: float = 1e-3
    lr_ft: float = 3e-5
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    tta: bool = True

    # Detector
    yolo_model: str = "yolo11s.pt"
    yolo_epochs: int = 100
    yolo_patience: int = 25
    yolo_imgsz: int = 640
    yolo_batch: int = 16
    yolo_conf: float = 0.25
    det_crop_margin: float = 0.08
    det_min_ap50: float = 0.30  # classes below this validation AP50 are not shown to the user

    # Report model
    medgemma_ids: list[str] = field(
        default_factory=lambda: ["google/medgemma-1.5-4b-it", "google/medgemma-4b-it"]
    )
    report_max_tokens: int = 700

    @classmethod
    def from_yaml(cls, path: str) -> Config:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        unknown = sorted(set(data) - set(known))
        if unknown:
            print(f"[config] ignoring unknown keys: {unknown}")
        return cls(**known)

    @property
    def run_dir(self) -> str:
        return f"{self.save_dir}/{self.run_name}"

    def to_dict(self) -> dict:
        return asdict(self)

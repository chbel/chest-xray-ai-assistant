"""Dataset download, listing, crop caching and PyTorch datasets."""

from __future__ import annotations

import glob
import os

import numpy as np
import torch
from PIL import Image

IMG_EXT = (".jpg", ".jpeg", ".png")


def download_roboflow(api_key, workspace, project, version, fmt, location) -> str:
    """Download a Roboflow Universe dataset straight into the runtime and return its folder."""
    from roboflow import Roboflow

    proj = Roboflow(api_key=api_key).workspace(workspace).project(project)
    if version is None:
        version = max(int(str(v.version).split("/")[-1]) for v in proj.versions())
    print(f"Downloading {workspace}/{project} v{version} ({fmt}) -> {location}")
    return proj.version(version).download(fmt, location=location).location


def list_classification_images(root: str) -> list[tuple[str, int]]:
    """All (path, label) pairs from every split folder. Label 1 = pneumonia, 0 = normal.

    Splits are merged on purpose: we re-split by patient to avoid leakage.
    """
    items = []
    for split_dir in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.isdir(split_dir):
            continue
        for cls_dir in sorted(glob.glob(os.path.join(split_dir, "*"))):
            if not os.path.isdir(cls_dir):
                continue
            label = 1 if "pneu" in os.path.basename(cls_dir).lower() else 0
            items += [
                (p, label)
                for p in sorted(glob.glob(os.path.join(cls_dir, "*")))
                if p.lower().endswith(IMG_EXT)
            ]
    return items


def cache_crops(items, split_name, prepare_fn, out_dir) -> tuple[list[tuple[str, int]], int]:
    """Run the lung-crop preprocessing once and save results as PNG files."""
    os.makedirs(os.path.join(out_dir, split_name), exist_ok=True)
    cached, failed = [], 0
    for i, (path, label) in enumerate(items):
        stem = os.path.splitext(os.path.basename(path))[0][:60]
        dst = os.path.join(out_dir, split_name, f"{i:05d}_{label}_{stem}.png")
        if not os.path.exists(dst):
            crop, ok = prepare_fn(Image.open(path))
            failed += not ok
            crop.save(dst)
        cached.append((dst, label))
    return cached, failed


def train_augment():
    """Mild, anatomy-preserving augmentation (no horizontal flip: the heart is on the left)."""
    import torchvision.transforms as T

    return T.Compose(
        [
            T.RandomAffine(degrees=7, translate=(0.05, 0.05), scale=(0.93, 1.07)),
            T.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    )


def to_model_tensor(pil_gray: Image.Image, img_size: int, augment=None) -> torch.Tensor:
    """Grayscale PIL -> tensor [1, H, W] in TorchXRayVision range [-1024, 1024]."""
    import torchxrayvision as xrv

    img = pil_gray.convert("L").resize((img_size, img_size), Image.BILINEAR)
    if augment is not None:
        img = augment(img)
    x = xrv.datasets.normalize(np.asarray(img, dtype=np.float32), 255)
    return torch.from_numpy(x)[None]


class CXRDataset(torch.utils.data.Dataset):
    def __init__(self, items, img_size: int, train: bool = False):
        self.items = items
        self.img_size = img_size
        self.augment = train_augment() if train else None

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return to_model_tensor(Image.open(path), self.img_size, self.augment), label


def make_loaders(train_items, val_items, test_items, img_size, batch_size, num_workers):
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    train_dl = torch.utils.data.DataLoader(CXRDataset(train_items, img_size, True), shuffle=True, drop_last=True, **kw)
    val_dl = torch.utils.data.DataLoader(CXRDataset(val_items, img_size), shuffle=False, **kw)
    test_dl = torch.utils.data.DataLoader(CXRDataset(test_items, img_size), shuffle=False, **kw)
    return train_dl, val_dl, test_dl


def class_weights(items) -> torch.Tensor:
    n_pos = sum(y for _, y in items)
    n_neg = len(items) - n_pos
    n = len(items)
    return torch.tensor([n / (2 * n_neg), n / (2 * n_pos)], dtype=torch.float32)

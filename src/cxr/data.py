"""Dataset download, listing, crop caching and PyTorch datasets."""

from __future__ import annotations

import glob
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .cropping import BACKGROUND
from .splits import IMG_EXT
from .utils import quiet


def download_roboflow(api_key, workspace, project, version, fmt, location) -> str:
    """Download a Roboflow Universe dataset straight into the runtime and return its folder."""
    from roboflow import Roboflow

    with quiet():
        proj = Roboflow(api_key=api_key).workspace(workspace).project(project)
        if version is None:
            version = max(int(str(v.version).split("/")[-1]) for v in proj.versions())
        folder = proj.version(version).download(fmt, location=location).location
    print(f"{workspace}/{project} v{version} ready")
    return folder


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
            crop.save(dst)
        else:
            ok = np.asarray(Image.open(dst).getchannel("A")).min() == 0
        failed += not ok
        cached.append((dst, label))
    return cached, failed


def split_la(img: Image.Image, img_size: int) -> torch.Tensor:
    """"LA" image -> float tensor [2, H, W]: grey level in [0, 255] and mask in {0, 1}."""
    la = img.convert("LA").resize((img_size, img_size), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(la, dtype=np.float32).copy()).permute(2, 0, 1)
    x[1] = (x[1] > 127).float()
    return x


def composite(gray: torch.Tensor, mask: torch.Tensor, background) -> torch.Tensor:
    """Lungs on a given background -> [1, H, W] in the TorchXRayVision range [-1024, 1024]."""
    x = gray * mask + background * (1 - mask)
    return ((x / 255.0) * 2 - 1).mul(1024.0)[None]


def to_model_tensor(img: Image.Image, img_size: int) -> torch.Tensor:
    """Deterministic conversion used for validation, test and inference."""
    gray, mask = split_la(img, img_size)
    return composite(gray, mask, float(BACKGROUND))


class TrainAugment:
    """Anatomy-preserving augmentation plus background and contour randomisation.

    There is no horizontal flip because the heart is on the left. Randomising the background
    value and the mask contour makes both useless as predictors, so the network has to rely on
    lung texture.
    """

    def __init__(self, p_background: float = 0.5, max_contour_px: int = 4):
        import torchvision.transforms as T

        self.affine = T.RandomAffine(
            degrees=7, translate=(0.05, 0.05), scale=(0.9, 1.1), interpolation=T.InterpolationMode.BILINEAR
        )
        self.p_background = p_background
        self.max_contour_px = max_contour_px

    def _jitter_contour(self, mask: torch.Tensor) -> torch.Tensor:
        r = int(torch.randint(0, self.max_contour_px + 1, (1,)))
        if r == 0:
            return mask
        # The image holds no tissue outside the mask, so the contour is only ever eroded.
        return 1 - F.max_pool2d((1 - mask)[None, None], 2 * r + 1, stride=1, padding=r)[0, 0]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        gray, mask = self.affine(x)
        mask = self._jitter_contour((mask > 0.5).float())
        gain, bias = 1 + 0.3 * (torch.rand(1) - 0.5), 40 * (torch.rand(1) - 0.5)
        gray = (gray * gain + bias).clamp(0, 255)
        background = float(BACKGROUND)
        if torch.rand(1) < self.p_background:
            background = 255 * torch.rand(1)
            if torch.rand(1) < 0.5:
                background = (background + 40 * torch.randn_like(gray)).clamp(0, 255)
        return composite(gray, mask, background)


class CXRDataset(torch.utils.data.Dataset):
    def __init__(self, items, img_size: int, train: bool = False):
        self.items = items
        self.img_size = img_size
        self.augment = TrainAugment() if train else None

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path)
        if self.augment is None:
            return to_model_tensor(img, self.img_size), label
        return self.augment(split_la(img, self.img_size)), label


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

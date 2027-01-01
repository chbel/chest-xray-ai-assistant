"""Shortcut-learning probes: does the classifier read the lungs, or something around them?

- `silhouette`: lung texture is replaced by a flat grey, so only the contour remains.
  A model that reads the lungs drops to AUC ~0.5.
- `black_background` / `noise_background`: the area outside the lungs changes.
  A model that reads the lungs keeps its AUC.
"""

from __future__ import annotations

import torch
from PIL import Image

from .classifier import predict_logits, probs_from_logits
from .data import composite, split_la


def _silhouette(gray, mask):
    return composite(torch.full_like(gray, 160.0), mask, 128.0)


def _black(gray, mask):
    return composite(gray, mask, 0.0)


def _noise(gray, mask):
    g = torch.Generator().manual_seed(0)
    return composite(gray, mask, 255 * torch.rand(gray.shape, generator=g))


PROBES = {"silhouette": _silhouette, "black_background": _black, "noise_background": _noise}


class ProbeDataset(torch.utils.data.Dataset):
    def __init__(self, items, img_size: int, probe: str):
        self.items, self.img_size, self.fn = items, img_size, PROBES[probe]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return self.fn(*split_la(Image.open(path), self.img_size)), label


def run_probes(model, items, img_size: int, batch_size: int, device: str = "cuda", num_workers: int = 2) -> dict:
    """Test AUC under each probe."""
    from sklearn.metrics import roc_auc_score

    out = {}
    for name in PROBES:
        dl = torch.utils.data.DataLoader(
            ProbeDataset(items, img_size, name), batch_size=batch_size, num_workers=num_workers
        )
        logits, y = predict_logits(model, dl, device)
        out[name] = float(roc_auc_score(y, probs_from_logits(logits)))
    return out

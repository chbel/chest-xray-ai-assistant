"""Patient-level data splitting.

Several images often come from the same patient. If one patient appears in both train and
test, the test score is inflated (the model recognises the patient, not the disease).
We therefore split by patient ID, never by image.
"""

from __future__ import annotations

import os
import random
import re
from collections import Counter, defaultdict

# Kermany chest X-ray naming: "person123_bacteria_456.jpeg", "IM-0115-0001.jpeg",
# "NORMAL2-IM-0007-0001.jpeg". Roboflow keeps this prefix ("..._jpeg.rf.<hash>.jpg").
_PATTERNS = [
    re.compile(r"(person\d+)", re.IGNORECASE),
    re.compile(r"((?:NORMAL2-)?IM-\d+)", re.IGNORECASE),
    re.compile(r"^(\d{8})_\d{3}"),  # NIH ChestX-ray14: "00013118_008.png"
]

IMG_EXT = (".jpg", ".jpeg", ".png")
Item = tuple[str, int]


def patient_id(path: str) -> str:
    """Return the patient identifier encoded in a file name (fallback: the file stem)."""
    name = os.path.basename(path)
    for pattern in _PATTERNS:
        match = pattern.search(name)
        if match:
            return match.group(1).lower()
    return name.split(".")[0].lower()


def group_split(
    items: list[Item], val_frac: float, test_frac: float, seed: int = 42
) -> tuple[list[Item], list[Item], list[Item]]:
    """Split (path, label) items into train/val/test with no patient in two splits.

    Patients are stratified by their majority label so every split keeps the class balance.
    """
    if not 0 <= val_frac < 1 or not 0 <= test_frac < 1 or val_frac + test_frac >= 1:
        raise ValueError("val_frac and test_frac must be in [0, 1) and sum to less than 1")

    groups: dict[str, list[Item]] = defaultdict(list)
    for path, label in items:
        groups[patient_id(path)].append((path, label))

    by_label: dict[int, list[str]] = defaultdict(list)
    for gid, group_items in groups.items():
        counts = Counter(y for _, y in group_items)
        majority = min(counts, key=lambda y: (-counts[y], y))
        by_label[majority].append(gid)

    rng = random.Random(seed)
    train: list[Item] = []
    val: list[Item] = []
    test: list[Item] = []
    for label in sorted(by_label):
        gids = sorted(by_label[label])
        rng.shuffle(gids)
        n_test = int(round(len(gids) * test_frac))
        n_val = int(round(len(gids) * val_frac))
        for gid in gids[:n_test]:
            test += groups[gid]
        for gid in gids[n_test : n_test + n_val]:
            val += groups[gid]
        for gid in gids[n_test + n_val :]:
            train += groups[gid]
    return train, val, test


def check_no_patient_leak(*splits: list[Item]) -> bool:
    """True if no patient ID appears in more than one split."""
    seen: set[str] = set()
    for split in splits:
        ids = {patient_id(p) for p, _ in split}
        if seen & ids:
            return False
        seen |= ids
    return True


def describe(name: str, items: list[Item]) -> str:
    n_pos = sum(y for _, y in items)
    n_pat = len({patient_id(p) for p, _ in items})
    return (
        f"{name:5s}: {len(items):5d} images | {n_pat:4d} patients | "
        f"pneumonia={n_pos} normal={len(items) - n_pos}"
    )

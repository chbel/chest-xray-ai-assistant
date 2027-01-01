"""Turn the metrics of a run into Markdown and publish them in the README."""

from __future__ import annotations

import os
import shutil

from .metrics import format_with_ci

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def render(c: dict, d: dict, figures: list[str]) -> str:
    """Markdown for classifier metrics `c` and detector metrics `d`."""
    p = c["probes"]
    lines = [
        f"### Pneumonia classifier (held-out test set: {c['n_test_images']} images, split by patient)", "",
        format_with_ci(c["test"], c["ci95"]), "",
        "| Calibration | ECE |", "|---|---|",
        f"| Before | {c['ece_raw']:.3f} |", f"| After Platt scaling | {c['ece_calibrated']:.3f} |", "",
        "### Shortcut-learning probes", "",
        "| Test input | AUC | Expected if the model reads the lungs |", "|---|---|---|",
        f"| Unmodified | {c['test']['auc']:.3f} | high |",
        f"| Lung texture removed, outline kept | {p['silhouette']:.3f} | close to 0.5 |",
        f"| Black background | {p['black_background']:.3f} | unchanged |",
        f"| Noise background | {p['noise_background']:.3f} | unchanged |", "",
        f"Median Grad-CAM energy inside the lung + heart mask: {100 * c['cam_lung_energy_median']:.0f}% "
        f"(the mask covers {100 * c['mask_area_mean']:.0f}% of the input on average).", "",
        "### Detector (held-out test set, split by patient)", "",
        "| Metric | Value |", "|---|---|",
        *[f"| {k} | {v:.3f} |" for k, v in d["test"].items() if k != "AP50_per_class"], "",
        "| Finding | Test AP50 | Shown in the demo |", "|---|---|---|",
        *[f"| {k} | {v:.3f} | {'yes' if k in d['reliable'] else 'no'} |" for k, v in d["test"]["AP50_per_class"].items()],
    ]
    for f in figures:
        lines += ["", f"![{os.path.splitext(f)[0].replace('_', ' ')}](docs/images/{f})"]
    return "\n".join(lines)


def replace_block(readme: str, block: str) -> str:
    """Replace the text between the RESULTS markers."""
    if START not in readme or END not in readme:
        raise ValueError("RESULTS markers not found in the README")
    return readme[: readme.index(START) + len(START)] + "\n" + block + "\n" + readme[readme.index(END) :]


def export(run_dir: str, readme_path: str, block: str, figures: list[str]) -> str:
    """Write <run_dir>/github/ with the updated README and figures, laid out like the repository."""
    out = os.path.join(run_dir, "github")
    images = os.path.join(out, "docs", "images")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(images)
    for f in figures:
        shutil.copy(os.path.join(run_dir, f), images)
    with open(readme_path, encoding="utf-8") as f:
        updated = replace_block(f.read(), block)
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as f:
        f.write(updated)
    return out

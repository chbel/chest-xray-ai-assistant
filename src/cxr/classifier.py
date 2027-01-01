"""Classifier: build, train (2-phase fine-tuning), predict with TTA, calibrate."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF

TTA_ANGLES = (0, 5, -5)


def build_classifier(arch: str, num_classes: int = 2, device: str = "cuda") -> nn.Module:
    """Start from TorchXRayVision weights (already trained on chest X-rays) and add a new head."""
    import torchxrayvision as xrv

    if arch.startswith("densenet"):
        model = xrv.models.DenseNet(weights=arch)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif arch.startswith("resnet"):
        model = xrv.models.ResNet(weights=arch)
        model.model.fc = nn.Linear(model.model.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unsupported arch: {arch}")
    model.op_threshs = None  # raw logits, no TorchXRayVision calibration layer
    model.pathologies = ["Normal", "Pneumonia"]
    return model.to(device)


def head_module(model: nn.Module) -> nn.Module:
    if isinstance(getattr(model, "classifier", None), nn.Linear):
        return model.classifier
    return model.model.fc


def backbone_parameters(model: nn.Module):
    head_ids = {id(p) for p in head_module(model).parameters()}
    return [p for p in model.parameters() if id(p) not in head_ids]


def cam_target_layer(model: nn.Module) -> nn.Module:
    if hasattr(model, "features"):
        return getattr(model.features, "denseblock4", model.features[-1])
    return model.model.layer4


def tta_views(x: torch.Tensor, tta: bool) -> list[torch.Tensor]:
    """Test-Time Augmentation: original + small rotations (background value = -1024)."""
    if not tta:
        return [x]
    return [x if a == 0 else TF.rotate(x, a, fill=-1024.0) for a in TTA_ANGLES]


@torch.no_grad()
def predict_logits(model, loader, device: str = "cuda", tta: bool = False):
    model.eval()
    outs, ys = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = torch.stack([model(v).float() for v in tta_views(x, tta)]).mean(0)
        outs.append(logits.float().cpu())
        ys.append(torch.as_tensor(y))
    return torch.cat(outs), torch.cat(ys).numpy()


def probs_from_logits(logits: torch.Tensor, temperature: float = 1.0):
    return F.softmax(logits / temperature, dim=1)[:, 1].numpy()


def fit_temperature(logits: torch.Tensor, labels, max_iter: int = 100) -> float:
    """Temperature scaling: one scalar T so that predicted probabilities match real frequencies."""
    logits = logits.float()
    y = torch.as_tensor(labels, dtype=torch.long)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def train_classifier(model, train_dl, val_dl, cfg, ckpt_path, weights, device="cuda", log=print):
    """Phase 1: frozen backbone, train the head. Phase 2: fine-tune everything.

    Mixed precision, OneCycle LR, gradient clipping, label smoothing, early stopping on val AUC.
    The best checkpoint (by val AUC) is saved to `ckpt_path` and re-loaded at the end.
    """
    from sklearn.metrics import roc_auc_score

    criterion = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=cfg.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    history: list[dict] = []
    best_auc = -1.0

    def run_phase(name, epochs, lr, params, patience):
        nonlocal best_auc
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr, total_steps=max(1, epochs * len(train_dl)), pct_start=0.1
        )
        bad = 0
        for ep in range(1, epochs + 1):
            model.train()
            total = 0.0
            for x, y in train_dl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                    loss = criterion(model(x), y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                total += loss.item() * x.size(0)
            logits, yv = predict_logits(model, val_dl, device)
            auc = float(roc_auc_score(yv, probs_from_logits(logits)))
            rec = {"phase": name, "epoch": ep, "train_loss": total / (len(train_dl) * train_dl.batch_size), "val_auc": auc}
            history.append(rec)
            log(f"[{name}] epoch {ep}/{epochs} loss={rec['train_loss']:.4f} val_AUC={auc:.4f}")
            if auc > best_auc:
                best_auc, bad = auc, 0
                torch.save(model.state_dict(), ckpt_path)
                log("   new best -> checkpoint saved")
            else:
                bad += 1
                if patience and bad >= patience:
                    log("   early stopping")
                    break

    for p in backbone_parameters(model):
        p.requires_grad = False
    run_phase("head", cfg.head_epochs, cfg.lr_head, list(head_module(model).parameters()), None)

    for p in model.parameters():
        p.requires_grad = True
    run_phase("finetune", cfg.ft_epochs, cfg.lr_ft, list(model.parameters()), cfg.patience)

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return history

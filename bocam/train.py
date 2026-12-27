"""Training loop with early stopping on VALIDATION (the test set is never used)."""
import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader


@dataclass
class TrainCfg:
    epochs: int = 100
    lr: float = 1e-4            # Table 3
    batch_size: int = 32        # Table 3
    weight_decay: float = 0.0
    patience: int = 10          # 0 = no early stopping
    label_smoothing: float = 0.0
    select_metric: str = "f1"   # 'f1' (macro) or 'acc' on validation
    workers: int = 4
    amp: bool = True


def make_loader(ds, bs, shuffle, workers, device):
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers,
                      pin_memory=device.type == "cuda", persistent_workers=workers > 0)


@torch.no_grad()
def predict(model, ds, device, bs=64, workers=4, amp=True, log=None):
    """Predict class probabilities. If fp16 (AMP) overflows, that batch is recomputed in fp32.

    If fp32 still gives NaN/inf (corrupted weights), a uniform distribution is used and a warning is
    logged instead of stopping the whole run.
    """
    model.eval().to(device)
    probs, ys = [], []
    n_fp32, n_bad = 0, 0
    for x, y in make_loader(ds, bs, False, workers, device):
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logits = model(x)
        logits = logits.float()
        if not torch.isfinite(logits).all():
            n_fp32 += 1
            logits = model(x).float()  # outside autocast -> fp32
        p = logits.softmax(1)
        bad = ~torch.isfinite(p).all(1)
        if bad.any():
            n_bad += int(bad.sum())
            p[bad] = 1.0 / p.shape[1]
        probs.append(p.cpu())
        ys.append(y)
    if (n_fp32 or n_bad) and log is not None:
        log(f"WARNING: {n_fp32} batch(es) overflowed in fp16 and were recomputed in fp32"
            + (f"; {n_bad} image(s) still NaN (the model may be corrupted)" if n_bad else ""))
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def model_is_finite(model_or_state):
    sd = model_or_state.state_dict() if hasattr(model_or_state, "state_dict") else model_or_state
    return all(torch.isfinite(v).all() for v in sd.values() if torch.is_floating_point(v))


def val_score(probs, y, metric="f1"):
    pred = probs.argmax(1)
    acc = accuracy_score(y, pred)
    f1 = f1_score(y, pred, average="macro", zero_division=0)
    return (f1 if metric == "f1" else acc), acc, f1


def train_model(model, train_ds, val_ds, cfg: TrainCfg, device, log=print, desc=""):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loader = make_loader(train_ds, cfg.batch_size, True, cfg.workers, device)
    best, best_state, bad, hist = -1.0, None, 0, []
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for ep in range(cfg.epochs):
        model.train()
        tot, n, correct = 0.0, 0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True).long()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                out = model(x)
                loss = crit(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(y)
            n += len(y)
            correct += int((out.detach().argmax(1) == y).sum())
        if not model_is_finite(model):
            # Usually BatchNorm receiving inf in an fp16 forward pass; GradScaler does not protect this part
            log(f"{desc} WARNING: weights/BatchNorm became NaN at epoch {ep + 1} -> restoring best checkpoint and stopping")
            hist.append(dict(epoch=ep + 1, train_loss=float("nan"), train_acc=float("nan"), val_loss=float("nan"),
                             val_acc=float("nan"), val_f1=float("nan")))
            break
        probs, yv = predict(model, val_ds, device, workers=cfg.workers, amp=cfg.amp, log=log)
        score, acc, f1 = val_score(probs, yv, cfg.select_metric)
        val_loss = float(-np.log(np.clip(probs[np.arange(len(yv)), yv.astype(int)], 1e-12, 1)).mean())
        # train_acc is measured on training batches (with augmentation and dropout), so it is usually below the true training accuracy
        hist.append(dict(epoch=ep + 1, train_loss=tot / max(n, 1), train_acc=correct / max(n, 1), val_loss=val_loss,
                         val_acc=acc, val_f1=f1))
        if score > best + 1e-6:
            best, bad = score, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
        if (ep + 1) % 5 == 0 or ep == 0:
            log(f"{desc} ep {ep + 1}/{cfg.epochs} loss={tot / max(n, 1):.4f} val_acc={acc:.4f} val_f1={f1:.4f}")
        if cfg.patience and bad >= cfg.patience:
            log(f"{desc} early stopping at epoch {ep + 1}")
            break
    if best_state is None:  # failed in the very first epoch
        raise FloatingPointError(f"{desc} model became NaN in the first epoch; try again with --no-amp")
    model.load_state_dict(best_state)
    info = dict(history=hist, best_val_score=best, epochs_run=len(hist), train_time_s=time.perf_counter() - t0)
    if device.type == "cuda":
        info["peak_gpu_mem_mb"] = torch.cuda.max_memory_allocated(device) / 2**20
    return info


@torch.no_grad()
def extract_features(model, ds, device, bs=64, workers=4):
    model.eval().to(device)
    feats, ys = [], []
    for x, y in make_loader(ds, bs, False, workers, device):
        feats.append(model.embed(x.to(device)).cpu())
        ys.append(y)
    return torch.cat(feats).numpy(), torch.cat(ys).numpy()

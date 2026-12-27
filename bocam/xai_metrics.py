"""Quantitative evaluation of CAM faithfulness.

- Deletion / Insertion AUC (Petsiuk et al., 2018): no lesion annotations needed.
- Average Drop / Increase in Confidence (Chattopadhay et al., 2018).
- Pointing game & IoU: REQUIRES lesion masks (ground truth); optional.
"""
import numpy as np
import torch
import torchvision.transforms.functional as TF


@torch.no_grad()
def _target_prob(model, x, t):
    return model(x).float().softmax(1).gather(1, t.view(-1, 1)).squeeze(1)


@torch.no_grad()
def deletion_insertion(model, x, cams, targets, device, steps=20, return_curves=False):
    """x: (N, 3, H, W) in [0, 1]; cams: (N, H, W). Returns per-image AUCs.

    Deletion: progressively remove the most important pixels (replaced by a blurred copy); lower is better.
    Insertion: progressively insert the most important pixels into the blurred image; higher is better.
    """
    model.eval()
    x = x.to(device)
    t = torch.as_tensor(targets, device=device)
    base = TF.gaussian_blur(x, kernel_size=31, sigma=10.0)
    N, _, H, W = x.shape
    order = torch.from_numpy(np.asarray(cams, np.float32)).to(device).flatten(1).argsort(1, descending=True)
    fr = np.linspace(0, 1, steps + 1)
    del_curve, ins_curve = [], []
    for f in fr:
        k = int(round(f * H * W))
        m = torch.zeros(N, H * W, device=device)
        if k > 0:
            m.scatter_(1, order[:, :k], 1.0)
        m = m.view(N, 1, H, W)
        del_curve.append(_target_prob(model, x * (1 - m) + base * m, t).cpu().numpy())
        ins_curve.append(_target_prob(model, base * (1 - m) + x * m, t).cpu().numpy())
    _trap = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2.0 only has trapz
    del_curve, ins_curve = np.stack(del_curve), np.stack(ins_curve)  # (steps+1, N)
    del_auc = _trap(del_curve, fr, axis=0)
    ins_auc = _trap(ins_curve, fr, axis=0)
    if return_curves:
        return del_auc, ins_auc, fr, del_curve, ins_curve
    return del_auc, ins_auc


@torch.no_grad()
def avg_drop_increase(model, x, cams, targets, device):
    x = x.to(device)
    t = torch.as_tensor(targets, device=device)
    c = torch.from_numpy(np.asarray(cams, np.float32)).to(device).unsqueeze(1)
    y = _target_prob(model, x, t)
    o = _target_prob(model, x * c, t)
    drop = (torch.clamp(y - o, min=0) / y.clamp(min=1e-8)).cpu().numpy()
    incr = (o > y).float().cpu().numpy()
    return drop, incr


def pointing_and_iou(cams, gt_masks, thr=0.5):
    """gt_masks: (N, H, W) binary. Pointing: the CAM maximum lies inside the lesion."""
    hits, ious = [], []
    for c, g in zip(cams, gt_masks):
        c = np.asarray(c, np.float32)
        g = np.asarray(g) > 0
        if not g.any():
            continue
        i, j = np.unravel_index(c.argmax(), c.shape)
        hits.append(float(g[i, j]))
        p = c >= thr
        ious.append((p & g).sum() / max((p | g).sum(), 1))
    return np.asarray(hits), np.asarray(ious)


def evaluate_xai(model, images_u8, idx, labels, cams, device, batch=16, steps=20, gt_masks=None, iou_thr=0.5):
    """cams: precomputed for idx (same order). Target: the class predicted by the model."""
    model.eval().to(device)
    idx = np.asarray(idx)
    dels, ins, drops, incs = [], [], [], []
    for s in range(0, len(idx), batch):
        b = idx[s:s + batch]
        x = images_u8[b].float().div(255)
        with torch.no_grad():
            t = model(x.to(device)).argmax(1).cpu().numpy()
        d, i = deletion_insertion(model, x, cams[s:s + batch], t, device, steps)
        dr, ic = avg_drop_increase(model, x, cams[s:s + batch], t, device)
        dels.append(d), ins.append(i), drops.append(dr), incs.append(ic)
    out = dict(
        n=int(len(idx)),
        deletion_auc=float(np.concatenate(dels).mean()),
        insertion_auc=float(np.concatenate(ins).mean()),
        average_drop_pct=float(100 * np.concatenate(drops).mean()),
        increase_in_conf_pct=float(100 * np.concatenate(incs).mean()),
    )
    if gt_masks is not None:
        h, iou = pointing_and_iou(cams, gt_masks, iou_thr)
        out.update(pointing_game=float(h.mean()) if len(h) else float("nan"),
                   mean_iou=float(iou.mean()) if len(iou) else float("nan"), n_gt=int(len(h)))
    return out

"""Plot from saved results (no retraining, except for the `retrain` command).

  history  : training/validation curves from history_*.csv of every fold x seed
  delins   : Deletion/Insertion curves of the baseline and BO-CAM for one fold x seed
             (loads baseline.pt + best_<cam>.pt and recomputes CAMs on the same 200 test images as the XAI step)
  retrain  : retrain BO-CAM at α* for one fold x seed to obtain pre-training + fine-tuning curves
             (for results produced BEFORE the code saved history_<cam>.csv)

Examples:
  python plot_curves.py history --runs runs/main
  python plot_curves.py delins  --runs runs/main --fold 0 --seed 0 --cam gradcampp
  python plot_curves.py delins  --runs runs/main --fold 0 --seed 0 --cam all   # every CAM with a best_<cam>.pt
  python plot_curves.py retrain --runs runs/main --fold 0 --seed 0 --cam gradcampp
  python plot_curves.py retrain --runs runs/main --pick best --cam all --with-baseline  # all CAMs + baseline, same fold x seed
  python plot_curves.py delins  --runs runs/main --pick best --cam all
Output goes to <runs>/report/curves/ (PNG + PDF + CSV data).
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from bocam.naming import cam_name, model_name

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
                     "savefig.dpi": 400, "legend.frameon": False})
COL = {"baseline": "#6B6B6B", "bocam": "#1f5fa8"}


def _save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print("Saved", out / f"{name}.png", "and .pdf")


def _run_dirs(runs):
    pat = re.compile(r"fold(\d+)_seed(\d+)$")
    return sorted((int(m.group(1)), int(m.group(2)), d) for d in Path(runs).iterdir()
                  if d.is_dir() and (m := pat.search(d.name)))


def _band(ax, df, col, color, label):
    g = df.groupby("epoch")[col]
    m, s, n = g.mean(), g.std().fillna(0), g.size()
    ax.plot(m.index, m.values, color=color, lw=1.4, label=label)
    ax.fill_between(m.index, m - s, m + s, color=color, alpha=0.18, lw=0)
    return n


# ----------------------------------------------------------------- history
def cmd_history(a):
    out = Path(a.runs) / "report" / "curves"
    dirs = _run_dirs(a.runs)
    names = sorted({p.stem[len("history_"):] for _, _, d in dirs for p in d.glob("history_*.csv")})
    if not names:
        sys.exit("No history_*.csv found in " + a.runs)
    for nm in names:
        frames = []
        for f, s, d in dirs:
            p = d / f"history_{nm}.csv"
            if p.exists():
                h = pd.read_csv(p)
                if "step" in h:  # BO-CAM: masked pre-training then fine-tuning -> continuous x axis
                    h["epoch"] = h["step"]
                frames.append(h.assign(fold=f, seed=s))
        df = pd.concat(frames, ignore_index=True)
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / f"history_{nm}_all.csv", index=False)
        has_tr = "train_acc" in df and df["train_acc"].notna().any()
        has_vl = "val_loss" in df and df["val_loss"].notna().any()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.6))
        if has_tr:
            _band(ax1, df, "train_acc", COL["baseline"], "Training (augmented batches)")
        n = _band(ax1, df, "val_acc", COL["bocam"], "Validation")
        ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy")
        _band(ax2, df, "train_loss", COL["baseline"], "Training")
        if has_vl:
            _band(ax2, df, "val_loss", COL["bocam"], "Validation")
        ax2.set_xlabel("Epoch"); ax2.set_ylabel("Cross-entropy loss")
        if "phase" in df:  # pre-training / fine-tuning boundary (median over runs)
            b = df[df.phase == "finetune"].groupby(["fold", "seed"])["epoch"].min().median()
            for ax in (ax1, ax2):
                ax.axvline(b - 0.5, color="#9a9a9a", lw=0.8, ls="--")
                ax.text(b, 0.02, " fine-tune \u2192", transform=ax.get_xaxis_transform(), va="bottom",
                        fontsize=7, color="#6B6B6B")
        for ax in (ax1, ax2):
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=2)
        t = model_name(nm) if not nm.startswith(("gradcam", "eigencam", "eigengradcam", "ablationcam")) \
            else f"BO-CAM ({cam_name(nm)})"
        print(f"  [{nm}] {t}: mean ± SD over {df.groupby(['fold', 'seed']).ngroups} runs "
              f"(put this in the caption; curves shorten as runs stop early)")
        if not has_tr:
            print(f"  [{nm}] no train_acc/val_loss: file written by older code -> plotting val_acc and train_loss only")
        _save(fig, out, f"history_{nm}")


# ----------------------------------------------------------------- shared setup
def _setup(a):
    import run_experiment as RE
    from bocam.data import load_images
    from bocam.utils import get_device, load_json
    args = load_json(Path(a.runs) / "args.json")
    argv = []
    for k, v in args.items():
        flag = "--" + k.replace("_", "-")
        if v is None or v is False or v == [] or k in ("no_resume",):
            continue
        if v is True:
            argv.append(flag)
        elif isinstance(v, list):
            argv += [flag, ",".join(map(str, v))]
        else:
            argv += [flag, str(v)]
    if a.device:
        argv += ["--device", a.device]
    ra = RE.parse_args(argv)
    sp = load_json(Path(a.runs) / "splits.json")
    images = load_images(sp["paths"], ra.img_size, workers=max(ra.workers, 1), cache_file=ra.cache_file)
    ctx = dict(log=print, device=get_device(ra.device), splits=sp["splits"], images=images,
               labels=np.asarray(sp["labels"], dtype=np.int64), groups=np.asarray(sp["groups"]),
               classes=sp["classes"], paths=sp["paths"])
    run = RE.Run(ra, ctx, a.fold, a.seed)
    return RE, ra, run


def _load(run, path):
    import torch
    m = run.new_model()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.to(run.device).eval()


# ----------------------------------------------------------------- delins
def _del_ins_curves(model, x, cams, targets, device, steps=20):
    """Same as deletion_insertion in bocam/xai_metrics.py, but also returns the curves.
    Kept here so the script works with any version of bocam/."""
    import torch
    import torchvision.transforms.functional as TF
    with torch.no_grad():
        model.eval()
        x = x.to(device)
        t = torch.as_tensor(targets, device=device)
        base = TF.gaussian_blur(x, kernel_size=31, sigma=10.0)
        N, _, H, W = x.shape
        order = torch.from_numpy(np.asarray(cams, np.float32)).to(device).flatten(1).argsort(1, descending=True)
        fr = np.linspace(0, 1, steps + 1)
        prob = lambda z: model(z).float().softmax(1).gather(1, t.view(-1, 1)).squeeze(1).cpu().numpy()
        dc, ic = [], []
        for f in fr:
            k = int(round(f * H * W))
            m = torch.zeros(N, H * W, device=device)
            if k > 0:
                m.scatter_(1, order[:, :k], 1.0)
            m = m.view(N, 1, H, W)
            dc.append(prob(x * (1 - m) + base * m))
            ic.append(prob(base * (1 - m) + x * m))
    return fr, np.stack(dc), np.stack(ic)


CAM_ORDER = ["gradcam", "gradcampp", "eigencam", "eigengradcam", "ablationcam"]
LAB_BASE = "EfficientNetV2-S (baseline)"


def _curves_for(run, ra, model, cam, sub):
    import torch
    from bocam.cam_mask import compute_cams
    cams = compute_cams(model, run.images, sub, cam, run.device, ra.cam_batch, "pred",
                        ablation_ratio=ra.ablation_ratio)
    D, I = [], []
    for s in range(0, len(sub), 16):
        b = sub[s:s + 16]
        x = run.images[b].float().div(255)
        with torch.no_grad():
            t = model(x.to(run.device)).argmax(1).cpu().numpy()
        fr, dc, ic = _del_ins_curves(model, x, cams[s:s + 16], t, run.device, ra.xai_steps)
        D.append(dc), I.append(ic)
    return fr, np.concatenate(D, 1), np.concatenate(I, 1)  # (steps+1, N)


def _draw_pair(axes, curves, cam, legend=True):
    _trap = getattr(np, "trapezoid", None) or np.trapz
    lab = {"baseline": LAB_BASE, "bocam": f"BO-CAM ({cam_name(cam)})"}
    for ax, key in ((axes[0], 1), (axes[1], 2)):
        for nm, (fr, D, I) in curves.items():
            C = D if key == 1 else I
            m, ci = C.mean(1), 1.96 * C.std(1, ddof=1) / np.sqrt(C.shape[1])
            auc = _trap(C, fr, axis=0).mean()
            ax.plot(fr * 100, m, color=COL[nm], lw=1.4, marker="o", ms=2.5, ls="-" if nm == "bocam" else "--",
                    label=f"{lab[nm]}, AUC = {auc:.3f}")
            ax.fill_between(fr * 100, m - ci, m + ci, color=COL[nm], alpha=0.18, lw=0)
        ax.set_ylim(0, 1.02)
        ax.margins(x=0.02)
        if legend:
            ax.legend(loc="upper right" if key == 1 else "lower right", fontsize=7)


def cmd_delins(a):
    _trap = getattr(np, "trapezoid", None) or np.trapz
    RE, ra, run = _setup(a)
    d = run.dir
    cams = _resolve_cams(d, a.cam)
    missing = [c for c in cams if not (d / f"best_{c}.pt").exists()]
    if missing:
        sys.exit(f"BO-CAM model(s) missing in {d}: " + ", ".join(f"best_{c}.pt" for c in missing))
    base = _load(run, d / "baseline.pt")
    rng = np.random.default_rng(run.seed)  # same subset as the XAI step in run_experiment
    sub = np.sort(rng.choice(run.te, size=min(ra.xai_n, len(run.te)), replace=False))
    out = Path(a.runs) / "report" / "curves"
    out.mkdir(parents=True, exist_ok=True)
    allc, rows, summ = {}, [], []
    for cam in cams:
        bo = _load(run, d / f"best_{cam}.pt")
        curves = {"baseline": _curves_for(run, ra, base, cam, sub), "bocam": _curves_for(run, ra, bo, cam, sub)}
        del bo
        allc[cam] = curves
        for nm, (fr, D, I) in curves.items():
            for k, f in enumerate(fr):
                rows.append(dict(cam=cam, model=nm, fraction=f, deletion_mean=D[k].mean(),
                                 deletion_sd=D[k].std(ddof=1), insertion_mean=I[k].mean(),
                                 insertion_sd=I[k].std(ddof=1), n=D.shape[1]))
            summ.append(dict(cam=cam_name(cam), model=LAB_BASE if nm == "baseline" else "BO-CAM",
                             deletion_auc=float(_trap(D, fr, axis=0).mean()),
                             insertion_auc=float(_trap(I, fr, axis=0).mean())))
        # one figure per CAM
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
        _draw_pair(axes, curves, cam)
        axes[0].set_title("Deletion (lower AUC = better)", loc="left")
        axes[1].set_title("Insertion (higher AUC = better)", loc="left")
        axes[0].set_xlabel("Pixels removed (%)"); axes[1].set_xlabel("Pixels inserted (%)")
        axes[0].set_ylabel("Probability of predicted class")
        _save(fig, out, f"delins_{cam}_fold{a.fold}_seed{a.seed}")
        print(f"  {cam_name(cam)}: xong")
    tag = f"fold{a.fold}_seed{a.seed}"
    pd.DataFrame(rows).to_csv(out / f"delins_curves_{tag}.csv", index=False)
    sm = pd.DataFrame(summ)
    sm.to_csv(out / f"delins_auc_{tag}.csv", index=False)
    print(sm.round(4).to_string(index=False))
    if len(cams) > 1:  # combined figure: one row per CAM, Deletion on the left, Insertion on the right
        H = 1.75 * len(cams) + 0.9
        fig, axes = plt.subplots(len(cams), 2, figsize=(7.2, H), sharex=True, sharey=True, squeeze=False)
        for r, cam in enumerate(cams):
            _draw_pair(axes[r], allc[cam], cam, legend=False)
            _, D0, I0 = allc[cam]["baseline"]; fr, D1, I1 = allc[cam]["bocam"]
            for ax, A0, A1 in ((axes[r, 0], D0, D1), (axes[r, 1], I0, I1)):
                ax.text(0.98 if ax is axes[r, 0] else 0.98, 0.95 if ax is axes[r, 0] else 0.06,
                        f"AUC {_trap(A0, fr, axis=0).mean():.3f} \u2192 {_trap(A1, fr, axis=0).mean():.3f}",
                        transform=ax.transAxes, ha="right", va="top" if ax is axes[r, 0] else "bottom", fontsize=7)
            axes[r, 0].set_ylabel(f"{cam_name(cam)}\nprobability", fontsize=8)
        axes[0, 0].set_title("Deletion (lower AUC = better)", loc="left")
        axes[0, 1].set_title("Insertion (higher AUC = better)", loc="left")
        axes[-1, 0].set_xlabel("Pixels removed (%)"); axes[-1, 1].set_xlabel("Pixels inserted (%)")
        h = [plt.Line2D([], [], color=COL["baseline"], ls="--", marker="o", ms=2.5, lw=1.4),
             plt.Line2D([], [], color=COL["bocam"], ls="-", marker="o", ms=2.5, lw=1.4)]
        fig.legend(h, [LAB_BASE + " (AUC on the left of \u2192)", "BO-CAM model (AUC on the right)"],
                   loc="lower center", ncols=2, bbox_to_anchor=(0.5, 0.0))
        fig.subplots_adjust(hspace=0.15, wspace=0.08, bottom=0.85 / H, top=1 - 0.3 / H)
        _save(fig, out, f"delins_all_cams_{tag}")
    print(f"Suggested caption: fold {a.fold}, seed {a.seed}; mean ± 95% CI over {len(sub)} test images; "
          f"pixels replaced by a Gaussian-blurred copy (k = 31, \u03c3 = 10); each BO-CAM model is explained "
          f"with the CAM method it was trained with.")


# ----------------------------------------------------------------- retrain
def _best_params(d, cam):
    """α* and ft_lr of BO-CAM: best_<cam>.json (newer code) or the best-scoring row of bo_<cam>.csv (older code)."""
    from bocam.utils import load_json
    pj, pc = d / f"best_{cam}.json", d / f"bo_{cam}.csv"
    if pj.exists():
        b = load_json(pj)
    elif pc.exists():
        b = pd.read_csv(pc).sort_values("score", ascending=False).iloc[0].to_dict()
    else:
        sys.exit(f"Neither best_{cam}.json nor bo_{cam}.csv found in {d}")
    lr = b.get("ft_lr")
    return float(b["alpha"]), (float(lr) if lr is not None and not pd.isna(lr) else None), float(b["score"])


PAL = {"gradcam": "#E69F00", "gradcampp": "#1f5fa8", "eigencam": "#009E73", "eigengradcam": "#CC79A7",
       "ablationcam": "#D55E00"}


def cmd_retrain(a):
    import torch
    from dataclasses import replace
    from bocam.cam_mask import compute_cams, make_masks
    from bocam.train import predict, train_model
    from bocam.utils import set_seed
    RE, ra, run = _setup(a)
    d = run.dir
    cams = _resolve_cams(d, a.cam)
    base_state = torch.load(d / "baseline.pt", map_location="cpu")
    test_old = load_summary_test(d)
    hists = {}
    if a.with_baseline:
        set_seed(run.seed, ra.deterministic)
        m = run.new_model()
        info = train_model(m, run.ds_tr, run.ds_va, run.tcfg, run.device, print, desc="[baseline curves]")
        h = pd.DataFrame(info["history"]); h["step"] = h["epoch"]
        h.to_csv(d / "history_baseline_retrain.csv", index=False)
        hists["baseline"] = h
        _report(run, ra, m, "baseline", test_old)
    else:
        p = d / "history_baseline.csv"
        if p.exists():
            h = pd.read_csv(p); h["step"] = h["epoch"]; hists["baseline"] = h
    for cam in cams:
        alpha, ft_lr, score = _best_params(d, cam)
        cp = d / f"cams_{cam}_{ra.cam_source}.npy"
        if cp.exists():
            C = np.load(cp)
        else:
            print(f"  {cp.name} missing -> recomputing {cam_name(cam)} CAMs from the baseline")
            bm = run.new_model(); bm.load_state_dict(base_state)
            C = compute_cams(bm.to(run.device), run.images, run.tr, cam, run.device, ra.cam_batch, ra.cam_target,
                             run.labels, ablation_ratio=ra.ablation_ratio)
        set_seed(run.seed, ra.deterministic)
        masks = make_masks(C, alpha, grid=ra.cam_grid, mode="cam", seed=run.seed)
        m = run.new_model()
        if ra.stage2_init == "baseline":
            m.load_state_dict(base_state)
        tag = f"[{cam} curves α={alpha:.3f}]"
        pre = train_model(m, run.ds(run.tr, masks=masks, augment=ra.augment), run.ds_va,
                          replace(run.tcfg, epochs=ra.pre_epochs), run.device, print, desc=tag + " pre")
        ft = train_model(m, run.ds_tr, run.ds_va, replace(run.tcfg, epochs=ra.ft_epochs, lr=ft_lr or ra.ft_lr),
                         run.device, print, desc=tag + " ft")
        h = pd.concat([pd.DataFrame(pre["history"]).assign(phase="masked_pretrain"),
                       pd.DataFrame(ft["history"]).assign(phase="finetune")], ignore_index=True)
        h["step"] = np.arange(1, len(h) + 1)
        h.to_csv(d / f"history_{cam}_retrain.csv", index=False)
        hists[cam] = h
        print(f"  {cam_name(cam)}: α* = {alpha:.4f}; BO validation score {score:.4f}")
        _report(run, ra, m, f"bocam_{cam}", test_old)
        del m
        if run.device.type == "cuda":
            torch.cuda.empty_cache()
    _plot_compare(hists, Path(a.runs) / "report" / "curves", f"fold{run.fold}_seed{run.seed}")


def load_summary_test(d):
    from bocam.utils import load_json
    p = d / "summary.json"
    return load_json(p).get("test", {}) if p.exists() else {}


def _report(run, ra, model, name, test_old):
    from bocam.train import predict
    probs, y = predict(model, run.ds_te, run.device, workers=ra.workers, amp=not ra.no_amp)
    acc = float((probs.argmax(1) == y).mean())
    old = test_old.get(name, {}).get("accuracy")
    print(f"  TEST {name}: retrained {acc:.4f}" + (f" | original run {old:.4f}" if old is not None else "")
          + "  (for reference only; saved results are not overwritten)")


def _plot_compare(hists, out, tag):
    if not hists:
        return
    out.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    bounds = []
    for nm, h in hists.items():
        isb = nm == "baseline"
        c = COL["baseline"] if isb else PAL.get(nm, "#333333")
        lab = LAB_BASE if isb else f"BO-CAM ({cam_name(nm)})"
        ax1.plot(h["step"], h["val_acc"], color=c, lw=1.3, ls="--" if isb else "-", label=lab)
        ax2.plot(h["step"], h["train_loss"], color=c, lw=1.3, ls="--" if isb else "-", label=lab)
        if "phase" in h:
            ft = h[h.phase == "finetune"]
            if len(ft):
                bounds.append(ft["step"].min())
    for ax in (ax1, ax2):
        for b in sorted(set(bounds)):
            ax.axvline(b - 0.5, color="#c8c8c8", lw=0.7, ls=":", zorder=0)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("Epoch (BO-CAM: masked pre-training, then fine-tuning)")
    ax1.set_ylabel("Validation accuracy"); ax2.set_ylabel("Training loss")
    h_, l_ = ax1.get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.3, wspace=0.28)
    _save(fig, out, f"compare_training_{tag}")
    print("Suggested caption: dotted lines mark where fine-tuning on unmasked images starts for each BO-CAM model; "
          "one representative fold and seed.")


def _resolve_cams(d, cam):
    if cam == "all":
        cams = [c for c in CAM_ORDER if (d / f"best_{c}.pt").exists()]
        cams += sorted(p.stem[5:] for p in d.glob("best_*.pt") if p.stem[5:] not in cams)
    else:
        cams = [c.strip() for c in cam.split(",")]
    if not cams:
        sys.exit(f"No best_*.pt found in {d}")
    print("CAMs:", ", ".join(cam_name(c) for c in cams))
    return cams


def _pick_run(a):
    """Pick a fold x seed from the BO-CAM test results (CAM chosen with --pick-cam)."""
    from bocam.utils import load_json
    rows = []
    for f, s, d in _run_dirs(a.runs):
        p = d / "summary.json"
        if not p.exists():
            continue
        t = load_json(p).get("test", {})
        k = f"bocam_{a.pick_cam}"
        if k in t and "baseline" in t:
            rows.append(dict(fold=f, seed=s, bocam=t[k]["accuracy"], baseline=t["baseline"]["accuracy"]))
    if not rows:
        sys.exit(f"No run has results for both bocam_{a.pick_cam} and baseline")
    df = pd.DataFrame(rows)
    df["delta"] = df.bocam - df.baseline
    df = df.sort_values("bocam", ascending=False).reset_index(drop=True)
    if a.pick == "best":
        r = df.iloc[0]
    else:  # median: the run whose gain over the baseline is closest to the median -> representative, not cherry-picked
        r = df.iloc[(df.delta - df.delta.median()).abs().argsort().iloc[0]]
    print((df.assign(bocam=df.bocam * 100, baseline=df.baseline * 100, delta=df.delta * 100)
           .round(2).to_string(index=False)))
    print(f"-> picked fold {int(r.fold)}, seed {int(r.seed)} ({a.pick}): BO-CAM {r.bocam*100:.2f}%, "
          f"baseline {r.baseline*100:.2f}%")
    a.fold, a.seed = int(r.fold), int(r.seed)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for nm in ("history", "delins", "retrain"):
        q = sub.add_parser(nm)
        q.add_argument("--runs", default="runs/main")
        if nm != "history":
            q.add_argument("--fold", type=int, default=0)
            q.add_argument("--seed", type=int, default=0)
            q.add_argument("--cam", default="gradcampp",
                           help="one CAM, a comma-separated list, or 'all'")
            q.add_argument("--device", default=None)
            q.add_argument("--pick", choices=["best", "median"], default=None,
                           help="pick the fold x seed automatically: best = highest BO-CAM accuracy; median = median gain over the baseline")
            q.add_argument("--pick-cam", default="gradcampp", help="CAM used to pick the fold x seed")
        if nm == "retrain":
            q.add_argument("--with-baseline", action="store_true",
                           help="also retrain the baseline so all curves have train_acc/val_loss")
    a = p.parse_args()
    if getattr(a, "pick", None):
        _pick_run(a)
    {"history": cmd_history, "delins": cmd_delins, "retrain": cmd_retrain}[a.cmd](a)


if __name__ == "__main__":
    main()

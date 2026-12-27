"""Classification metrics and statistical tests."""
import numpy as np
from scipy import stats
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support, roc_auc_score)


def ece_score(y, probs, n_bins=15):
    """Expected Calibration Error (top-1)."""
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            ece += sel.mean() * abs(acc[sel].mean() - conf[sel].mean())
    return float(ece)


def classification_metrics(y, probs, class_names):
    y = np.asarray(y)
    probs = np.asarray(probs, dtype=np.float64)
    bad = ~np.isfinite(probs).all(1)
    if bad.any():  # last line of defence: never let NaN stop the run
        probs = probs.copy()
        probs[bad] = 1.0 / probs.shape[1]
    probs = np.clip(probs, 1e-12, None)
    probs = probs / probs.sum(1, keepdims=True)
    pred = probs.argmax(1)
    labels = list(range(len(class_names)))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    out = dict(
        n=int(len(y)),
        n_nonfinite_rows=int(bad.sum()),
        accuracy=float(accuracy_score(y, pred)),
        precision_macro=float(p.mean()),
        recall_macro=float(r.mean()),
        f1_macro=float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        f1_weighted=float(f1_score(y, pred, average="weighted", labels=labels, zero_division=0)),
        per_class={c: dict(precision=float(p[i]), recall=float(r[i]), f1=float(f[i]), support=int(s[i]))
                   for i, c in enumerate(class_names)},
        confusion_matrix=confusion_matrix(y, pred, labels=labels).tolist(),
        ece=ece_score(y, probs),
        nll=float(log_loss(y, probs, labels=labels)),
        brier=float(np.mean([brier_score_loss((y == k).astype(int), probs[:, k]) for k in labels])),
    )
    try:
        out["roc_auc_macro_ovr"] = float(roc_auc_score(y, probs, multi_class="ovr", average="macro", labels=labels))
    except ValueError:
        out["roc_auc_macro_ovr"] = float("nan")
    lo, hi = bootstrap_ci(y, pred, lambda a, b: accuracy_score(a, b))
    out["accuracy_ci95"] = [lo, hi]
    lo, hi = bootstrap_ci(y, pred, lambda a, b: f1_score(a, b, average="macro", labels=labels, zero_division=0))
    out["f1_macro_ci95"] = [lo, hi]
    return out


def bootstrap_ci(y, pred, fn, n=1000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        vals.append(fn(y[i], pred[i]))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def mcnemar_test(y, pred_a, pred_b):
    """Exact (binomial) McNemar test between two models on the SAME test set."""
    y, a, b = map(np.asarray, (y, pred_a, pred_b))
    ca, cb = a == y, b == y
    n01 = int(np.sum(ca & ~cb))  # A correct, B wrong
    n10 = int(np.sum(~ca & cb))  # A wrong, B correct
    n = n01 + n10
    p = 1.0 if n == 0 else float(stats.binomtest(min(n01, n10), n, 0.5).pvalue)
    return dict(a_right_b_wrong=n01, a_wrong_b_right=n10, p_value=p)


def mean_std_ci(values, conf=0.95):
    v = np.asarray(values, dtype=float)
    m = float(v.mean())
    s = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    if len(v) > 1:
        h = float(stats.t.ppf((1 + conf) / 2, len(v) - 1) * s / np.sqrt(len(v)))
    else:
        h = float("nan")
    return dict(mean=m, std=s, ci_low=m - h, ci_high=m + h, n=int(len(v)))


def plot_confusion(cm, class_names, path, title="", normalize=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.asarray(cm, dtype=float)
    disp = cm / cm.sum(1, keepdims=True).clip(min=1) if normalize else cm
    fig, ax = plt.subplots(figsize=(5.5, 4.8), dpi=300)
    im = ax.imshow(disp, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(class_names)), class_names, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(class_names)), class_names, fontsize=8)
    for i in range(len(cm)):
        for j in range(len(cm)):
            txt = f"{disp[i, j]:.2f}\n({int(cm[i, j])})" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                    color="white" if disp[i, j] > 0.6 * disp.max() else "black")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(str(path).rsplit(".", 1)[0] + ".pdf")
    plt.close(fig)

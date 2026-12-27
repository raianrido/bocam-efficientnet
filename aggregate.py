"""Aggregate results over folds and seeds into manuscript-ready tables and figures (English).

    python aggregate.py --runs runs/exp
    python aggregate.py --runs runs/exp --class-names "Anthracnose,Bacterial wilt,Downy mildew,Gummy stem blight,Healthy"

Outputs (in <runs>/report/):
  results_runs.csv                 one row per (fold, seed, method), raw values
  results_summary.csv / .md / .tex main table for the paper: accuracy, macro-F1, AUC, ECE, Δ vs baseline,
                                   wins/ties/losses (mean ± SD)
  results_summary_full.*           all metrics, 95% CI and selected α
  stats_tests.csv / .md / .tex     pooled McNemar (Holm-adjusted) and fold-level Wilcoxon vs the baseline
  per_class.csv / .md / .tex       per-class precision, recall and F1 (mean ± SD)
  ablation.csv / .md / .tex        ablation table with pooled McNemar vs BO-CAM (if ablations were run)
  xai.csv / .md / .tex             explanation-quality metrics (if --xai was used)
  bo_summary.csv / .md / .tex      selected threshold, retained area and BO cost per CAM method
  bo_all.csv                       every BO evaluation
  bo_scatter.png / .pdf            threshold α vs validation score, one panel per CAM method
  bo_time.png / .pdf               BO time per run for each CAM method
  cm_<method>.png / .pdf           confusion matrix summed over all runs
"""
import argparse
import glob
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from bocam.metrics import mcnemar_test, mean_std_ci, plot_confusion
from bocam.naming import ABLATION_NAMES, METRIC_NAMES, XAI_NAMES, cam_name, method_name, model_name
from bocam.utils import load_json

KEYS = ["accuracy", "f1_macro", "precision_macro", "recall_macro", "roc_auc_macro_ovr", "ece"]


def pm(values, scale=100.0, digits=2):
    """'mean ± SD' of a sequence; SD omitted when there is a single value."""
    v = np.asarray(values, dtype=float) * scale
    if len(v) > 1:
        return f"{v.mean():.{digits}f} ± {v.std(ddof=1):.{digits}f}"
    return f"{v.mean():.{digits}f}"


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def fmt_p(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "–"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


TEX_SYMBOLS = {"±": r"$\pm$", "Δ": r"$\Delta$", "α": r"$\alpha$", "×": r"$\times$", "−": "--", "–": "--",
               "↑": r"$\uparrow$", "↓": r"$\downarrow$"}


def to_tex(text):
    for k, v in TEX_SYMBOLS.items():
        text = text.replace(k, v)
    return text


def write_table(df, rep, name, caption, label, note=None):
    """Write the same table as CSV, Markdown and LaTeX (booktabs; needs \\usepackage{booktabs, graphicx})."""
    df.to_csv(rep / f"{name}.csv", index=False)
    md = df.to_markdown(index=False, disable_numparse=True)
    if note:
        md += f"\n\n{note}"
    (rep / f"{name}.md").write_text(md + "\n", encoding="utf-8")
    tex = df.to_latex(index=False, escape=True, caption=caption, label=label,
                      column_format="l" + "c" * (df.shape[1] - 1))
    if df.shape[1] > 6:  # wide table: scale to the text width
        tex = tex.replace("\\begin{tabular}", "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}")
        tex = tex.replace("\\end{tabular}", "\\end{tabular}}")
    tex = tex.replace("\\begin{table}", "\\begin{table}[htbp]\n\\centering", 1)
    if note:
        tex = tex.replace("\\end{table}", f"\\par\\vspace{{2pt}}\\footnotesize {note}\n\\end{{table}}")
    (rep / f"{name}.tex").write_text(to_tex(tex), encoding="utf-8")


def paired_vs(df, method, ref, key="accuracy"):
    """Paired differences (method − ref) over the (fold, seed) runs both have."""
    a = df[df.method == method].set_index(["fold", "seed"])[key]
    b = df[df.method == ref].set_index(["fold", "seed"])[key]
    idx = a.index.intersection(b.index)
    return (a.loc[idx] - b.loc[idx]).values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--baseline", default="baseline")
    ap.add_argument("--class-names", default=None,
                    help="Comma-separated class names for figures, in the order of splits.json")
    a = ap.parse_args()
    root = Path(a.runs)
    rep = root / "report"
    rep.mkdir(exist_ok=True)
    classes = load_json(root / "splits.json")["classes"]
    if a.class_names:
        names = [c.strip() for c in a.class_names.split(",")]
        if len(names) != len(classes):
            raise SystemExit(f"--class-names needs {len(classes)} names, got {len(names)}")
        classes = names
    args = load_json(root / "args.json") if (root / "args.json").exists() else {}
    sel_metric = "macro-F1" if args.get("select_metric", "f1") == "f1" else "accuracy"

    rows, xai_rows, abl_rows, bo_frames, bo_info = [], [], [], [], []
    for sf in sorted(glob.glob(str(root / "fold*_seed*/summary.json"))):
        s = load_json(sf)
        d = Path(sf).parent
        for m, met in s["test"].items():
            rows.append(dict(fold=s["fold"], seed=s["seed"], method=m, **{k: met[k] for k in KEYS},
                             alpha_star=s["stage2"].get(m.replace("bocam_", ""), {}).get("alpha_star")))
        for k, v in s.get("xai", {}).items():
            model, cam = k.split("__")
            xai_rows.append(dict(fold=s["fold"], seed=s["seed"], model=model, cam=cam, **v))
        for k, v in s.get("ablations", {}).items():
            mc = v.get("mcnemar_vs_bocam", {})
            abl_rows.append(dict(fold=s["fold"], seed=s["seed"], ablation=k,
                                 abl_right=mc.get("a_right_b_wrong"), abl_wrong=mc.get("a_wrong_b_right")))
        for cam, v in s.get("stage2", {}).items():
            bo_info.append(dict(fold=s["fold"], seed=s["seed"], cam=cam, alpha=v["alpha_star"],
                                kept=v.get("kept_fraction", np.nan), n_evals=v.get("n_evals", np.nan),
                                bo_time_s=v["bo_total_time_s"],
                                cam_time_s=s.get("cam_time_s", {}).get(cam, np.nan)))
            f = d / f"bo_{cam}.csv"
            if f.exists():
                b = pd.read_csv(f)
                b["cam"], b["fold"], b["seed"] = cam, s["fold"], s["seed"]
                bo_frames.append(b)
    if not rows:
        raise SystemExit("No summary.json found under " + str(root))
    df = pd.DataFrame(rows)
    df.to_csv(rep / "results_runs.csv", index=False)
    n_runs = df.groupby(["fold", "seed"]).ngroups
    n_folds, n_seeds = df.fold.nunique(), df.seed.nunique()
    design = f"{n_folds} fold(s) × {n_seeds} seed(s)"

    # ---- Main table ----
    has_base = a.baseline in set(df.method)
    summ = []
    for m, g in df.groupby("method", sort=False):
        r = {"Method": method_name(m), "Runs": len(g)}
        for k in KEYS:
            r[METRIC_NAMES[k]] = pm(g[k], scale=1.0, digits=3) if k == "ece" else pm(g[k])
        ci = mean_std_ci(100 * g["accuracy"].values)
        r["Accuracy 95% CI"] = f"[{ci['ci_low']:.2f}, {ci['ci_high']:.2f}]" if len(g) > 1 else "–"
        if has_base:
            if m == a.baseline:
                r["Δ accuracy vs baseline (pp)"], r["Wins/ties/losses"] = "–", "–"
            else:
                d = paired_vs(df, m, a.baseline)
                r["Δ accuracy vs baseline (pp)"] = f"{100 * d.mean():+.2f}"
                r["Wins/ties/losses"] = f"{(d > 0).sum()}/{(d == 0).sum()}/{(d < 0).sum()}"
        r["Selected α (BO-CAM)"] = pm(g["alpha_star"].dropna(), 1.0, 3) if g["alpha_star"].notna().any() else "–"
        r["_sort"] = g["accuracy"].mean()
        summ.append(r)
    sdf = pd.DataFrame(summ).sort_values("_sort", ascending=False).drop(columns="_sort")
    wtl_note = ("Wins/ties/losses: runs in which the method's accuracy was higher than, equal to or lower "
                "than the baseline's on the same fold and seed. pp: percentage points.")
    write_table(sdf, rep, "results_summary_full",
                caption=f"Test performance, all metrics (mean ± SD over {n_runs} runs: {design}).",
                label="tab:main_results_full", note=wtl_note)
    compact = [c for c in ["Method", "Accuracy (%)", "Macro-F1 (%)", "Macro ROC-AUC (%)", "ECE",
                           "Δ accuracy vs baseline (pp)", "Wins/ties/losses"] if c in sdf.columns]
    write_table(sdf[compact], rep, "results_summary",
                caption=f"Test performance (mean ± SD over {n_runs} runs: {design}).",
                label="tab:main_results", note=wtl_note)

    # ---- Statistical tests vs the baseline ----
    run_dirs = sorted(glob.glob(str(root / "fold*_seed*")))
    tests = []
    if has_base:
        for m in df.method.unique():
            if m == a.baseline:
                continue
            for seed in sorted(df.seed.unique()):
                ys, pa, pb = [], [], []
                for d in run_dirs:
                    if not d.endswith(f"_seed{seed}"):
                        continue
                    fa, fb = Path(d) / f"preds_{m}.npz", Path(d) / f"preds_{a.baseline}.npz"
                    if fa.exists() and fb.exists():
                        A, B = np.load(fa), np.load(fb)
                        ys.append(A["y"]), pa.append(A["probs"].argmax(1)), pb.append(B["probs"].argmax(1))
                if not ys:
                    continue
                mc = mcnemar_test(np.concatenate(ys), np.concatenate(pa), np.concatenate(pb))
                g1 = df[(df.method == m) & (df.seed == seed)].set_index("fold")
                g0 = df[(df.method == a.baseline) & (df.seed == seed)].set_index("fold")
                common = sorted(set(g1.index) & set(g0.index))
                diff = (g1.loc[common, "f1_macro"] - g0.loc[common, "f1_macro"]).values
                w_p = float(stats.wilcoxon(diff).pvalue) if len(diff) >= 2 and np.any(diff != 0) else np.nan
                tests.append({"Method": method_name(m), "Seed": seed,
                              "Pooled test images": int(sum(len(y) for y in ys)),
                              "Method correct, baseline wrong": mc["a_right_b_wrong"],
                              "Method wrong, baseline correct": mc["a_wrong_b_right"],
                              "_p": mc["p_value"],
                              "Mean Δ macro-F1 (pp)": f"{100 * diff.mean():+.2f}" if len(diff) else "–",
                              "Wilcoxon p (folds)": fmt_p(w_p), "Folds": len(diff)})
    if tests:
        tdf = pd.DataFrame(tests)
        tdf["McNemar p"] = tdf["_p"].map(fmt_p)
        tdf["Holm-adjusted p"] = [fmt_p(x) for x in holm(tdf["_p"].values)]
        tdf = tdf.drop(columns="_p")[["Method", "Seed", "Pooled test images", "Method correct, baseline wrong",
                                      "Method wrong, baseline correct", "McNemar p", "Holm-adjusted p",
                                      "Mean Δ macro-F1 (pp)", "Wilcoxon p (folds)", "Folds"]]
        write_table(tdf, rep, "stats_tests",
                    caption="Paired comparisons with the baseline.", label="tab:stats",
                    note=("Exact McNemar tests on the test predictions pooled over the folds of each seed "
                          "(disjoint test sets), Holm-adjusted over all comparisons; Wilcoxon signed-rank tests "
                          "on fold-level macro-F1."))

    # ---- Per-class results and summed confusion matrices ----
    pc = defaultdict(list)
    cms = defaultdict(lambda: 0)
    raw_classes = load_json(root / "splits.json")["classes"]
    cls_map = dict(zip(raw_classes, classes))
    for d in run_dirs:
        for f in glob.glob(str(Path(d) / "metrics_*.json")):
            m = Path(f).stem.replace("metrics_", "")
            met = load_json(f)
            cms[m] = cms[m] + np.asarray(met["confusion_matrix"])
            for c, v in met["per_class"].items():
                pc[(m, c)].append(v)
    pcr = []
    for (m, c), vs in pc.items():
        pcr.append({"Method": method_name(m), "Class": cls_map.get(c, c),
                    "Precision (%)": pm([v["precision"] for v in vs]),
                    "Recall (%)": pm([v["recall"] for v in vs]),
                    "F1 (%)": pm([v["f1"] for v in vs])})
    if pcr:
        write_table(pd.DataFrame(pcr), rep, "per_class",
                    caption=f"Per-class test results (mean ± SD over {n_runs} runs).", label="tab:per_class")
    for m, cm in cms.items():
        plot_confusion(cm, classes, rep / f"cm_{m}.png",
                       title=f"{method_name(m)}, summed over {n_runs} runs")

    # ---- Ablation table ----
    if abl_rows:
        adf = pd.DataFrame(abl_rows)
        ref = next((m for m in df.method.unique() if m.startswith("bocam_")), None)
        out = []
        for key in [ref, a.baseline] + [f"abl_{k}" for k in ABLATION_NAMES]:
            if key is None or key not in set(df.method):
                continue
            g = df[df.method == key]
            r = {"Configuration": method_name(key).replace("Ablation: ", ""), "Runs": len(g),
                 "Accuracy (%)": pm(g["accuracy"]), "Macro-F1 (%)": pm(g["f1_macro"])}
            if ref and key != ref:
                d = paired_vs(df, key, ref)
                r["Δ accuracy vs BO-CAM (pp)"] = f"{100 * d.mean():+.2f}"
            else:
                r["Δ accuracy vs BO-CAM (pp)"] = "–"
            if key.startswith("abl_"):
                sub = adf[adf.ablation == key[4:]]
                b, c = int(sub.abl_right.sum()), int(sub.abl_wrong.sum())
                p = stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
                r["McNemar vs BO-CAM (pooled)"] = f"{b}/{c}, p = {fmt_p(p)}"
            else:
                r["McNemar vs BO-CAM (pooled)"] = "–"
            out.append(r)
        write_table(pd.DataFrame(out), rep, "ablation",
                    caption=f"Ablation study ({design}; CAM: {cam_name(ref[6:]) if ref else '–'}).",
                    label="tab:ablation",
                    note=("McNemar counts: test images the configuration classified correctly and BO-CAM did not, "
                          "then the reverse, pooled over all runs."))

    # ---- Explanation quality ----
    if xai_rows:
        x = pd.DataFrame(xai_rows)
        metrics = [c for c in XAI_NAMES if c in x.columns]
        out = []
        for (cam, model), g in x.groupby(["cam", "model"]):
            r = {"CAM method": cam_name(cam), "Model": model_name(model)}
            for mtr in metrics:
                scale, dig = (1.0, 3) if mtr.endswith("auc") or mtr in ("pointing_game", "mean_iou") else (1.0, 1)
                r[XAI_NAMES[mtr]] = pm(g[mtr], scale, dig)
            out.append(r)
        write_table(pd.DataFrame(out), rep, "xai",
                    caption=f"Explanation quality on test images (mean ± SD over {n_runs} runs).", label="tab:xai",
                    note="↓ lower is better; ↑ higher is better.")

    # ---- Selected threshold and BO cost ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if bo_info:
        bi = pd.DataFrame(bo_info)
        out = []
        for cam, g in bi.groupby("cam"):
            out.append({"CAM method": cam_name(cam), "Runs": len(g),
                        "Selected α": pm(g.alpha, 1.0, 3),
                        "Range of α": f"{g.alpha.min():.3f}–{g.alpha.max():.3f}",
                        "Retained area (%)": pm(g.kept, 100.0, 1),
                        "BO evaluations per run": int(g.n_evals.median()) if g.n_evals.notna().any() else "–",
                        "BO time per run (h)": pm(g.bo_time_s, 1 / 3600, 2),
                        "CAM computation (s)": pm(g.cam_time_s, 1.0, 1)})
        write_table(pd.DataFrame(out), rep, "bo_summary",
                    caption="Threshold selected by Bayesian optimization and its computational cost.",
                    label="tab:bo")
        order = bi.groupby("cam").bo_time_s.mean().sort_values().index
        mean_h = bi.groupby("cam").bo_time_s.mean().loc[order] / 3600
        sd_h = bi.groupby("cam").bo_time_s.std().loc[order].fillna(0) / 3600
        fig, ax = plt.subplots(figsize=(5, 3), dpi=300)
        ax.bar([cam_name(c) for c in order], mean_h, yerr=sd_h, capsize=3, color="#4C72B0")
        ax.set_ylabel("BO time per run (h)")
        ax.set_xlabel("CAM method")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(rep / "bo_time.png")
        fig.savefig(rep / "bo_time.pdf")
        plt.close(fig)
    if bo_frames:
        bo = pd.concat(bo_frames)
        bo.to_csv(rep / "bo_all.csv", index=False)
        cams = list(bo.cam.unique())
        fig, axes = plt.subplots(1, len(cams), figsize=(3.2 * len(cams), 3), dpi=300, sharey=True, squeeze=False)
        for ax, cam in zip(axes[0], cams):
            g = bo[bo.cam == cam]
            ax.scatter(g.alpha, 100 * g.score, s=10, alpha=0.7, color="#4C72B0")
            ax.set_title(cam_name(cam), fontsize=9)
            ax.set_xlabel("Threshold α")
            ax.set_xlim(-0.02, 1.02)
            ax.grid(alpha=0.3)
        axes[0][0].set_ylabel(f"Validation {sel_metric} (%)")
        fig.tight_layout()
        fig.savefig(rep / "bo_scatter.png")
        fig.savefig(rep / "bo_scatter.pdf")
        plt.close(fig)

    print((rep / "results_summary.md").read_text(encoding="utf-8"))
    print(f"\nReport written to {rep}")


if __name__ == "__main__":
    main()

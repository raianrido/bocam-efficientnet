"""Compare results across datasets (e.g. cucumber, rice, maize).

    python compare_crops.py cucumber=runs/main rice=runs/rice maize=runs/maize

Output in --out (default runs/crops_report): crops_comparison.md / .csv / .tex
Each cell: mean ± SD (n runs); with n = 1, the 95% bootstrap CI over the test set is shown instead.
Also checks that all datasets were run with the same locked parameters (compares args.json).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from run_crops import LOCKED_KEYS  # noqa: E402
from aggregate import to_tex  # noqa: E402
from bocam.naming import method_name  # noqa: E402

METRICS = [("accuracy", "Accuracy (%)"), ("f1_macro", "Macro-F1 (%)")]


def load_runs(path):
    path = Path(path)
    csv = path / "report" / "results_runs.csv"
    if not csv.exists():
        subprocess.run([sys.executable, str(ROOT / "aggregate.py"), "--runs", str(path)], cwd=ROOT, check=True)
    df = pd.read_csv(csv)
    ci = {}  # bootstrap CI for single-run datasets
    for f in path.glob("fold*_seed*/metrics_*.json"):
        m = json.loads(f.read_text(encoding="utf-8"))
        ci[(f.parent.name, f.stem.replace("metrics_", ""))] = m
    return df, ci


def cell(g, key, ci):
    v = 100 * g[key]
    if len(v) > 1:
        return f"{v.mean():.2f} ± {v.std(ddof=1):.2f} (n={len(v)})"
    r = g.iloc[0]
    m = ci.get((f"fold{int(r.fold)}_seed{int(r.seed)}", r.method))
    if m and f"{key}_ci95" in m:
        lo, hi = m[f"{key}_ci95"]
        return f"{v.iloc[0]:.2f} [{100 * lo:.2f}, {100 * hi:.2f}]"
    return f"{v.iloc[0]:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="ten=duong_dan_thu_muc_runs")
    ap.add_argument("--methods", default=None, help="Keep only these methods (comma-separated)")
    ap.add_argument("--out", default="runs/crops_report")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1) Check locked parameters across datasets
    args = {}
    for spec in a.runs:
        name, p = spec.split("=", 1)
        f = Path(p) / "args.json"
        if f.exists():
            args[name] = json.loads(f.read_text(encoding="utf-8"))
    ref_name = next(iter(args), None)
    mismatch = []
    for name, d in args.items():
        for k in LOCKED_KEYS:
            if d.get(k) != args[ref_name].get(k):
                mismatch.append((name, k, d.get(k), args[ref_name].get(k)))
    if mismatch:
        print(f"WARNING: locked parameters differ from '{ref_name}':")
        for name, k, v, r in mismatch:
            print(f"   [{name}] {k} = {v}  (≠ {r})")
    else:
        print(f"All {len(args)} datasets share the same {len(LOCKED_KEYS)} locked parameters.")

    # 2) Comparison table
    rows = {}
    info = []
    for spec in a.runs:
        name, p = spec.split("=", 1)
        df, ci = load_runs(p)
        sj = json.loads((Path(p) / "splits.json").read_text(encoding="utf-8"))
        info.append({"Dataset": name, "Images": len(sj["paths"]), "Classes": len(sj["classes"]),
                     "Runs": df.groupby(["fold", "seed"]).ngroups})
        for meth, g in df.groupby("method", sort=False):
            for key, label in METRICS:
                rows.setdefault((method_name(meth), label), {})[name] = cell(g, key, ci)
            if g["alpha_star"].notna().any():
                al = g["alpha_star"].dropna()
                rows.setdefault((method_name(meth), "Selected α"), {})[name] = (f"{al.mean():.3f}" + (f" ± {al.std(ddof=1):.3f}"
                                                                                 if len(al) > 1 else ""))
    tab = pd.DataFrame.from_dict(rows, orient="index")
    tab.index = pd.MultiIndex.from_tuples(tab.index, names=["Method", "Metric"])
    if a.methods:
        keep = [m.strip() for m in a.methods.split(",")]
        keep = keep + [method_name(k) for k in keep]
        tab = tab[tab.index.get_level_values(0).isin(keep)]
    tab = tab.fillna("–")
    tab.to_csv(out / "crops_comparison.csv")
    md = (pd.DataFrame(info).to_markdown(index=False, disable_numparse=True) + "\n\n"
          + tab.reset_index().to_markdown(index=False, disable_numparse=True)
          + "\n\nCells: mean ± SD (n runs), or a single value [bootstrap 95% CI] when n = 1.\n")
    (out / "crops_comparison.md").write_text(md, encoding="utf-8")
    tex = tab.reset_index().to_latex(index=False, escape=True, column_format="ll" + "c" * tab.shape[1],
                                     caption="Results across crops with identical hyperparameters.",
                                     label="tab:crops")
    (out / "crops_comparison.tex").write_text(to_tex(tex), encoding="utf-8")
    if mismatch:
        (out / "PARAM_MISMATCH.txt").write_text("\n".join(map(str, mismatch)), encoding="utf-8")
    print(md)
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()

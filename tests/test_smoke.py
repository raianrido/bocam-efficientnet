"""End-to-end smoke test on a tiny synthetic dataset (CPU, no pretrained weights, a few minutes).

    pytest -q tests/test_smoke.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args, cwd=ROOT):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, f"{args}\n--- stdout ---\n{r.stdout[-3000:]}\n--- stderr ---\n{r.stderr[-3000:]}"
    return r.stdout


def test_pipeline(tmp_path):
    data, out = tmp_path / "toy", tmp_path / "runs"
    run("tools/make_toy_dataset.py", "--out", data, "--classes", "3", "--per-class", "10", "--aug", "1")
    common = ["run_experiment.py", "--data-root", data, "--group-regex", r"^(.*?)(?:_aug\d+)?$",
              "--img-size", "64", "--no-pretrained", "--device", "cpu", "--workers", "0",
              "--epochs", "2", "--patience", "1", "--batch-size", "8", "--pre-epochs", "1", "--ft-epochs", "1",
              "--init-points", "1", "--n-iter", "1", "--folds", "3", "--run-folds", "0", "--seeds", "0",
              "--cache-file", tmp_path / "cache.pt"]
    run(*common, "--out", out, "--cams", "gradcampp", "--baselines", "resnet50",
        "--ablations", "extra_finetune,fixed_alpha,random_mask", "--ablation-cam", "gradcampp",
        "--xai", "--xai-n", "6", "--xai-steps", "4")
    s = json.loads((out / "fold0_seed0" / "summary.json").read_text())
    assert s["done"]
    assert {"baseline", "resnet50", "bocam_gradcampp"} <= set(s["test"])
    # no group of augmented copies may span two subsets
    sp = json.loads((out / "splits.json").read_text())
    groups = sp["groups"]
    for f in sp["splits"]:
        sets = [{groups[i] for i in f[k]} for k in ("train", "val", "test")]
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    # resume: a second call must skip finished work and still succeed
    assert "skipping" in run(*common, "--out", out, "--cams", "gradcampp", "--baselines", "resnet50")
    run("aggregate.py", "--runs", out)
    rep = out / "report"
    for f in ("results_summary.csv", "stats_tests.csv", "ablation.csv", "xai.csv", "bo_summary.csv"):
        assert (rep / f).exists(), f
    run("plot_curves.py", "history", "--runs", out)
    run("plot_curves.py", "delins", "--runs", out, "--cam", "all", "--device", "cpu")
    assert (rep / "curves" / "delins_gradcampp_fold0_seed0.png").exists()

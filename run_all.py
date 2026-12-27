"""Run the full experiment suite; equivalent to scripts/run_all.sh but needs no bash.

Works from an IDE (e.g. the PyCharm Run button) or a terminal on Windows/Linux/macOS.
Every sub-command runs with THE SAME Python interpreter as this file (sys.executable),
so it always uses the interpreter/virtual environment you selected.

Usage:
  1) Edit the CONFIGURATION block below (DATA, CLASSES, GROUP_REGEX) and run; or
  2) Pass arguments:  python run_all.py --data data/cucumber --steps main,aggregate
  Preview the commands without running them:  python run_all.py --dry-run
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

# ========================= CONFIGURATION =========================
DATA = "data/cucumber"              # dataset folder (one sub-folder per class)
CLASSES = ""                        # comma-separated class folders; "" = all sub-folders
GROUP_REGEX = r"^(.*?)(?:_aug\d+)?$"  # CHECK against your file names! "" = every image is its own group
OUT = "runs/main"
CACHE = "cache/images224.pt"
# ==================================================================

STEPS = ["main", "ablation", "oof", "sensitivity", "bo2d", "leaky", "aggregate", "figures"]
ROOT = Path(__file__).resolve().parent


def build_commands(a):
    py = sys.executable
    common = ["--data-root", a.data, "--cache-file", a.cache]
    if a.classes:
        common += ["--classes", a.classes]
    if a.group_regex:
        common += ["--group-regex", a.group_regex]
    splits = ["--splits-file", f"{a.out}/splits.json"]
    exp = [py, "run_experiment.py", *common]
    cmds = {
        # 1) Main experiment: 5 folds x 3 seeds, BO on validation, 5 CAMs, comparison models, XAI, profiling
        "main": [[*exp, "--out", a.out, "--folds", "5", "--seeds", "0,1,2",
                  "--cams", "eigencam,gradcam,gradcampp,eigengradcam,ablationcam", "--ablation-ratio", "0.25",
                  "--baselines", "efficientnet_b0,mobilenet_v2,densenet201,densenet201_svm,resnet50,convnext_tiny",
                  "--xai", "--profile"]],
        # 2) Ablation of the CAM-guided masking and of BO (same budget controls, random/inverted masks)
        "ablation": [[*exp, "--out", f"{a.out}_ablation", "--folds", "5", "--seeds", "0,1,2", "--cams", "gradcampp",
                      "--ablations", "extra_finetune,fixed_alpha,no_finetune,random_mask,inverted_mask",
                      "--ablation-cam", "gradcampp", "--deterministic", *splits]],
        # 3) Out-of-fold CAMs (reduces circularity)
        "oof": [[*exp, "--out", f"{a.out}_oof", "--folds", "5", "--seeds", "0", "--cams", "eigencam,gradcam",
                 "--cam-source", "oof", "--oof-k", "5", *splits]],
        # 4) Hyperparameter sensitivity
        "sensitivity": [[*exp, "--out", f"runs/sens_lr{lr}_bs{bs}", "--seeds", "0", "--lr", lr,
                         "--batch-size", bs, "--cams", "eigencam", *splits]
                        for lr in ("1e-3", "1e-4", "1e-5") for bs in ("16", "32")],
        # 5) 2-D BO (α, learning rate)
        "bo2d": [[*exp, "--out", f"{a.out}_bo2d", "--seeds", "0", "--cams", "eigencam", "--bo-lr", *splits]],
        # 6) Original protocol with test leakage: for comparison ONLY, never report as a main result
        "leaky": [[*exp, "--out", f"{a.out}_leaky", "--seeds", "0", "--cams", "eigencam", "--bo-split", "test",
                   *splits]],
        "aggregate": [[py, "aggregate.py", "--runs", str(d)] for d in _run_dirs(a)],
        "figures": [[py, "visualize_masks.py", "--run", f"{a.out}/fold0_seed0"]],
    }
    return cmds


def _run_dirs(a):
    """Result folders that already contain summary.json (evaluated when the aggregate step starts)."""
    cands = [a.out, f"{a.out}_ablation", f"{a.out}_oof", f"{a.out}_bo2d", f"{a.out}_leaky"]
    cands += sorted(str(p) for p in (ROOT / "runs").glob("sens_*"))
    return [c for c in cands if list((ROOT / c).glob("fold*_seed*/summary.json"))] or [a.out]


def check_env():
    missing = []
    for mod in ("numpy", "torch", "torchvision", "pytorch_grad_cam", "bayes_opt", "sklearn", "pandas", "matplotlib"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    print(f"Python: {sys.executable} ({sys.version.split()[0]})")
    if missing:
        print(f"\nERROR: this interpreter is missing: {', '.join(missing)}")
        print(f'Install with:  "{sys.executable}" -m pip install -r requirements.txt')
        print("In an IDE, check that the project interpreter is the virtual environment you installed into.")
        sys.exit(1)
    import torch
    print(f"torch {torch.__version__} | CUDA: {torch.cuda.is_available()}"
          + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else " - running on CPU (very slow)"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--classes", default=CLASSES)
    ap.add_argument("--group-regex", default=GROUP_REGEX)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--cache", default=CACHE)
    ap.add_argument("--steps", default=",".join(STEPS), help=f"Steps to run, from {STEPS}")
    ap.add_argument("--dry-run", action="store_true", help="Only print the commands")
    ap.add_argument("--keep-going", action="store_true", help="Continue with the next step after a failure")
    a = ap.parse_args()

    steps = [s.strip() for s in a.steps.split(",") if s.strip()]
    bad = [s for s in steps if s not in STEPS]
    if bad:
        ap.error(f"Invalid step(s): {bad}. Choose from {STEPS}")
    if not a.dry_run:
        check_env()
        if not Path(a.data).is_dir():
            sys.exit(f"ERROR: data folder not found: {a.data}  (edit DATA at the top of this file or use --data)")

    failed = []
    for step in steps:
        for cmd in build_commands(a)[step]:  # rebuilt so that aggregate sees new folders
            print(f"\n=== [{step}] " + subprocess.list2cmdline(cmd), flush=True)
            if a.dry_run:
                continue
            t0 = time.time()
            rc = subprocess.run(cmd, cwd=ROOT).returncode
            print(f"=== [{step}] finished after {(time.time() - t0) / 60:.1f} min, exit code {rc}", flush=True)
            if rc != 0:
                failed.append(step)
                if not a.keep_going:
                    sys.exit(f"Stopped because step '{step}' failed. Fix the error and rerun with --steps {step},...")
    print("\nDone." + (f" Failed steps: {failed}" if failed else ""))


if __name__ == "__main__":
    main()

"""Run BO-CAM-EfficientNet on additional datasets (e.g. other crops) with the SAME
architecture and LOCKED parameters as a reference run.

  configs/locked_params.json - model/training/BO parameters (locked, shared by every dataset)
  configs/datasets.json      - data paths, classes, folds/seeds, CAMs, comparison models (per dataset)

Examples:
  python run_crops.py --lock-from runs/main/args.json   # lock parameters to a finished reference run
  python run_crops.py --dry-run                         # show the commands that would run
  python run_crops.py                                   # run every dataset in datasets.json
  python run_crops.py --datasets rice                   # run one dataset only
  python run_crops.py --check                           # check existing runs against the locked parameters
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCKED_FILE = ROOT / "configs" / "locked_params.json"
DATASETS_FILE = ROOT / "configs" / "datasets.json"

# Parameters that determine the RESULTS -> must be identical across datasets
LOCKED_KEYS = [
    "img_size", "folds", "split_seed",
    "arch", "head", "norm", "no_pretrained",
    "epochs", "lr", "batch_size", "weight_decay", "patience", "label_smoothing", "select_metric", "augment",
    "no_amp", "deterministic",
    "cam_target", "cam_grid", "cam_source", "oof_k", "ablation_ratio", "stage2_init",
    "pre_epochs", "ft_epochs", "ft_lr", "init_points", "n_iter", "alpha_min", "alpha_max", "bo_lr", "bo_split",
    "fixed_alpha", "xai_n", "xai_steps",
]
# Allowed to differ between datasets
DATASET_KEYS = ["data_root", "classes", "group_regex", "gt_mask_dir", "run_folds", "seeds", "cams", "baselines",
                "ablations", "ablation_cam", "xai", "profile", "workers", "device", "cam_batch", "splits_file"]


def read_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def write_json(obj, p):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_locked():
    d = read_json(LOCKED_FILE)
    missing = [k for k in LOCKED_KEYS if k not in d]
    if missing:
        sys.exit(f"ERROR: {LOCKED_FILE.name} is missing locked parameters: {missing}")
    return {k: d[k] for k in LOCKED_KEYS}


def lock_from(args_json):
    """Create locked_params.json from the args.json of the reference run."""
    src = read_json(args_json)
    missing = [k for k in LOCKED_KEYS if k not in src]
    if missing:
        sys.exit(f"ERROR: {args_json} is missing {missing} (is it an args.json written by run_experiment.py?)")
    out = {"_note": "LOCKED parameters, generated from the reference run; do not edit by hand.",
           "_source": str(Path(args_json).resolve())}
    out.update({k: src[k] for k in LOCKED_KEYS})
    write_json(out, LOCKED_FILE)
    print(f"Locked {len(LOCKED_KEYS)} parameters from {args_json} -> {LOCKED_FILE}")


def to_cli(key, val):
    flag = "--" + key.replace("_", "-")
    if isinstance(val, bool):
        return [flag] if val else []
    if val is None:
        return []
    if isinstance(val, (list, tuple)):
        return [flag, ",".join(str(v) for v in val)] if val else []
    return [flag, str(val)]


def build_cmd(name, ds, locked, out_root):
    bad = [k for k in ds if not k.startswith("_") and k not in DATASET_KEYS]
    if bad:
        sys.exit(f"ERROR: datasets.json['{name}'] contains parameters that may not change per dataset: {bad}. "
                 f"These belong in locked_params.json.")
    if not ds.get("data_root"):
        sys.exit(f"ERROR: datasets.json['{name}'] has no data_root")
    out = Path(out_root) / name
    cmd = [sys.executable, "run_experiment.py"]
    for k, v in locked.items():
        cmd += to_cli(k, v)
    for k in DATASET_KEYS:
        if k in ds:
            cmd += to_cli(k, ds[k])
    cmd += ["--cache-file", str(Path("cache") / f"{name}_{locked['img_size']}.pt"), "--out", str(out)]
    return cmd, out


def compare_with_locked(args_json, locked):
    """Return the list of (parameter, value used, locked value) that differ."""
    got = read_json(args_json)
    diff = []
    for k, v in locked.items():
        g = got.get(k)
        if isinstance(v, float) or isinstance(g, float):
            same = g is not None and abs(float(g) - float(v)) < 1e-12
        else:
            same = g == v
        if not same:
            diff.append((k, g, v))
    return diff


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default=None, help="Dataset names in datasets.json, comma-separated")
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--lock-from", default=None, help="args.json of the reference run to lock parameters from")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true", help="Only check existing runs against the locked parameters")
    ap.add_argument("--no-aggregate", action="store_true")
    a = ap.parse_args()

    if a.lock_from:
        lock_from(a.lock_from)
        return
    locked = load_locked()
    if not DATASETS_FILE.exists():
        sys.exit(f"ERROR: {DATASETS_FILE} not found. Copy configs/datasets.example.json to configs/datasets.json "
                 f"and edit the data paths.")
    all_ds = {k: v for k, v in read_json(DATASETS_FILE).items() if not k.startswith("_")}
    names = [s.strip() for s in a.datasets.split(",")] if a.datasets else list(all_ds)
    unknown = [n for n in names if n not in all_ds]
    if unknown:
        sys.exit(f"ERROR: not in datasets.json: {unknown}. Available: {list(all_ds)}")

    src = read_json(LOCKED_FILE).get("_source", "?")
    print(f"Python: {sys.executable}")
    print(f"Locked parameters ({len(locked)}) taken from: {src}")
    print(f"  arch={locked['arch']} head={locked['head']} img={locked['img_size']} lr={locked['lr']} "
          f"bs={locked['batch_size']} epochs={locked['epochs']} pre/ft={locked['pre_epochs']}/{locked['ft_epochs']} "
          f"BO={locked['init_points']}+{locked['n_iter']} α∈[{locked['alpha_min']},{locked['alpha_max']}] "
          f"augment={locked['augment']}")

    failed = []
    for name in names:
        cmd, out = build_cmd(name, all_ds[name], locked, a.out_root)
        prev = out / "args.json"
        if a.check:
            if not prev.exists():
                print(f"[{name}] not run yet")
                continue
            diff = compare_with_locked(prev, locked)
            print(f"[{name}] " + ("MATCHES the locked parameters" if not diff else f"DIFFERS: {diff}"))
            continue
        if prev.exists() and not a.dry_run:
            diff = compare_with_locked(prev, locked)
            if diff:
                print(f"[{name}] ERROR: folder {out} was run with parameters that differ from the locked ones:")
                for k, g, v in diff:
                    print(f"     {k}: used = {g}, locked = {v}")
                print("     -> change --out-root or delete that folder to avoid mixing results.")
                failed.append(name)
                continue
        print(f"\n=== [{name}] " + subprocess.list2cmdline(cmd), flush=True)
        if a.dry_run:
            continue
        if not Path(all_ds[name]["data_root"]).is_dir():
            print(f"[{name}] ERROR: data folder not found: {all_ds[name]['data_root']}")
            failed.append(name)
            continue
        rc = subprocess.run(cmd, cwd=ROOT).returncode
        if rc != 0:
            print(f"[{name}] ERROR: run_experiment.py exited with code {rc}")
            failed.append(name)
            continue
        diff = compare_with_locked(prev, locked)  # check again after the run
        if diff:
            print(f"[{name}] WARNING: parameters actually used differ from the locked ones: {diff}")
            failed.append(name)
        else:
            print(f"[{name}] CONFIRMED: all {len(locked)} locked parameters match.")
        write_json({"locked_from": src, "locked": locked, "dataset": all_ds[name]}, out / "locked_params_used.json")
        if not a.no_aggregate:
            subprocess.run([sys.executable, "aggregate.py", "--runs", str(out)], cwd=ROOT)
    if failed:
        sys.exit(f"\nDatasets with errors: {failed}")
    if not a.dry_run and not a.check:
        print("\nDone. Compare datasets with:\n  python compare_crops.py "
              + " ".join(f"{n}={a.out_root}/{n}" for n in names) + " reference=runs/main")


if __name__ == "__main__":
    main()

"""Utilities: seeding, JSON saving, timing, device selection."""
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    else:
        torch.backends.cudnn.benchmark = True


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _to_builtin(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    raise TypeError(f"Cannot serialise type {type(o)}")


class atomic_path:
    """Write to a temporary file, then os.replace: the target is always either the old file intact or the complete new one.

    A power loss while writing only leaves a *.tmp file (ignored) and never corrupts saved results.
        with atomic_path("a.pt") as tmp: torch.save(obj, tmp)
    """

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.path.with_name(self.path.name + ".tmp")

    def __enter__(self):
        return self.tmp

    def __exit__(self, exc_type, *exc):
        if exc_type is None:
            with open(self.tmp, "rb+") as f:
                f.flush()
                os.fsync(f.fileno())
            os.replace(self.tmp, self.path)
        elif self.tmp.exists():
            self.tmp.unlink()


def save_json(obj, path) -> None:
    with atomic_path(path) as tmp:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False, default=_to_builtin)


def torch_save(obj, path) -> None:
    with atomic_path(path) as tmp:
        torch.save(obj, tmp)


def np_save(path, arr) -> None:
    with atomic_path(path) as tmp:
        with open(tmp, "wb") as f:
            np.save(f, arr)


def np_savez(path, **arrays) -> None:
    with atomic_path(path) as tmp:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)


def df_save(df, path) -> None:
    with atomic_path(path) as tmp:
        df.to_csv(tmp, index=False)


def try_load(fn, path, log=print):
    """Load a file; if it is corrupted (e.g. a partial write from an older version), delete it and return None so it is recomputed."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        return fn(path)
    except Exception as e:  # noqa: BLE001
        log(f"Corrupted file, will recompute: {path} ({e})")
        path.unlink(missing_ok=True)
        return None


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class Timer:
    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.elapsed = time.perf_counter() - self.t0


class Logger:
    """Log to the screen and to a file."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, *msg):
        line = time.strftime("[%Y-%m-%d %H:%M:%S] ") + " ".join(str(m) for m in msg)
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

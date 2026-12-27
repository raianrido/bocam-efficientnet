"""Dataset loading, fold splits grouped by ORIGINAL IMAGE (prevents augmentation leakage), tensor dataset.

Expected folder layout:
    data_root/
        Anthracnose/*.jpg
        Bacterial Wilt/*.jpg
        ...
"""
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset
from torchvision.transforms import v2

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def scan_dataset(root, classes=None, group_regex=None):
    """Return (paths, labels, groups, class_names).

    group_regex: regular expression applied to the FILE NAME (without extension); capture group 1 is
    the id of the original image. For example 'leaf12_aug3.jpg' and 'leaf12.jpg' fall in the same group
    with group_regex=r'^(.*?)(?:_aug\\d+)?$'. If None, every file is its own group.
    """
    root = Path(root)
    if classes is None:
        classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    pat = re.compile(group_regex) if group_regex else None
    paths, labels, groups = [], [], []
    for ci, c in enumerate(classes):
        cdir = root / c
        if not cdir.is_dir():
            raise FileNotFoundError(f"Class folder not found: {cdir}")
        files = sorted(p for p in cdir.rglob("*") if p.suffix.lower() in IMG_EXT)
        if not files:
            raise RuntimeError(f"Class '{c}' has no images")
        for p in files:
            gid = p.stem
            if pat is not None:
                m = pat.match(p.stem)
                if m:
                    gid = m.group(1)
            paths.append(str(p))
            labels.append(ci)
            groups.append(f"{c}/{gid}")
    return paths, np.asarray(labels, dtype=np.int64), np.asarray(groups), list(classes)


def make_splits(labels, groups, n_folds=5, seed=0):
    """Stratified group K-fold. With K = 5 each fold is train/val/test ≈ 60/20/20.

    Fold k: test = part k; from the remaining parts, 1/(K-1) is held out for validation.
    No group (original image) ever appears in two subsets.
    """
    idx = np.arange(len(labels))
    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = []
    for k, (trval, test) in enumerate(outer.split(idx, labels, groups)):
        inner = StratifiedGroupKFold(n_splits=n_folds - 1, shuffle=True, random_state=seed + 1000 + k)
        tr_i, va_i = next(inner.split(trval, labels[trval], groups[trval]))
        sp = dict(train=trval[tr_i].tolist(), val=trval[va_i].tolist(), test=test.tolist())
        check_no_group_leak(sp, groups)
        splits.append(sp)
    return splits


def make_inner_folds(train_idx, labels, groups, k=5, seed=0):
    """Split the training set into k group-wise parts (used for out-of-fold CAMs)."""
    train_idx = np.asarray(train_idx)
    skf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return [(train_idx[a], train_idx[b]) for a, b in skf.split(train_idx, labels[train_idx], groups[train_idx])]


def check_no_group_leak(split, groups):
    g = {k: set(groups[v]) for k, v in split.items()}
    for a in g:
        for b in g:
            if a < b and g[a] & g[b]:
                raise RuntimeError(f"Group leakage between {a} and {b}: {list(g[a] & g[b])[:5]}")


def _load_one(path, size):
    with Image.open(path) as im:
        im = im.convert("RGB").resize((size, size), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def load_images(paths, size=224, workers=8, cache_file=None):
    """Load all images into RAM as uint8 (N, 3, S, S). Optionally cached to a .pt file."""
    if cache_file and Path(cache_file).exists():
        try:
            obj = torch.load(cache_file)
            if obj["paths"] == list(paths) and obj["size"] == size:
                return obj["images"]
        except Exception:  # noqa: BLE001  corrupted cache (e.g. power loss while writing) -> reload images
            Path(cache_file).unlink(missing_ok=True)
    with ThreadPoolExecutor(workers) as ex:
        arrs = list(ex.map(lambda p: _load_one(p, size), paths))
    images = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).contiguous()
    if cache_file:
        from .utils import torch_save
        torch_save(dict(paths=list(paths), size=size, images=images), cache_file)
    return images


def build_augment():
    """Augmentation, applied to the TRAINING set only (--augment)."""
    return v2.Compose([
        v2.RandomHorizontalFlip(),
        v2.RandomVerticalFlip(),
        v2.RandomRotation(20),
        v2.ColorJitter(0.2, 0.2, 0.2),
    ])


class ImageTensorDataset(Dataset):
    """Dataset over pre-loaded image tensors.

    masks: uint8 tensor (len(idx), 1, H, W) with values {0, 1}, aligned with idx
           -> I_new = mask ⊙ I (Algorithm 1 in the paper).
    """

    def __init__(self, images, labels, idx, masks=None, augment=False):
        self.images = images
        self.labels = torch.as_tensor(np.asarray(labels), dtype=torch.long)  # CrossEntropy needs int64 (numpy defaults to int32 on Windows)
        self.idx = np.asarray(idx)
        self.masks = masks
        self.aug = build_augment() if augment else None

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        x = self.images[j]
        if self.masks is not None:
            x = x * self.masks[i]
        if self.aug is not None:
            x = self.aug(x)
        return x.float().div_(255.0), self.labels[j]

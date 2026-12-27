"""Create a tiny synthetic image-folder dataset for smoke tests and for trying the pipeline.

    python tools/make_toy_dataset.py --out data/toy --classes 3 --per-class 15

Each class is a set of noisy images tinted towards one colour channel, plus augmented
copies named <id>_aug<k>.png so that --group-regex '^(.*?)(?:_aug\\d+)?$' can be tested.
The data carry no biological meaning.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/toy")
    ap.add_argument("--classes", type=int, default=3)
    ap.add_argument("--per-class", type=int, default=15, help="original images per class")
    ap.add_argument("--aug", type=int, default=1, help="augmented copies per original image")
    ap.add_argument("--size", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    for c in range(a.classes):
        d = Path(a.out) / f"class_{c}"
        d.mkdir(parents=True, exist_ok=True)
        for i in range(a.per_class):
            img = (rng.random((a.size, a.size, 3)) * 90).astype(np.uint8)
            img[..., c % 3] += 120
            Image.fromarray(img).save(d / f"img{i:03d}.png")
            for k in range(a.aug):
                Image.fromarray(np.ascontiguousarray(np.flip(img, axis=k % 2))).save(d / f"img{i:03d}_aug{k}.png")
    n = a.classes * a.per_class * (1 + a.aug)
    print(f"Wrote {n} images in {a.classes} classes to {a.out}")


if __name__ == "__main__":
    main()

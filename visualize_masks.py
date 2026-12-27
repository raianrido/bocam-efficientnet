"""Redraw the paper's CAM figures: original image, saliency maps, and masked images for several thresholds α
(300 dpi PNG + vector PDF, English labels).

    python visualize_masks.py --run runs/exp/fold0_seed0 --data-root DATA --cams eigencam,gradcam --alphas 0.1,0.2,0.4,0.6
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from bocam.cam_mask import compute_cams, make_masks
from bocam.data import load_images
from bocam.model import build_model
from bocam.naming import cam_name
from bocam.utils import get_device, load_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="fold*_seed* folder that holds baseline.pt")
    ap.add_argument("--cams", default="ablationcam,eigencam,eigengradcam,gradcam,gradcampp")
    ap.add_argument("--alphas", default="0.1,0.2,0.4,0.6,0.8")
    ap.add_argument("--n-per-class", type=int, default=1)
    ap.add_argument("--grid", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--class-names", default=None,
                    help="Comma-separated class names for the figures, in the order of splits.json")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = Path(a.run)
    root = run.parent
    args = load_json(root / "args.json")
    sp = load_json(root / "splits.json")
    fold = int(run.name.split("_")[0].replace("fold", ""))
    classes, paths, labels = sp["classes"], sp["paths"], np.asarray(sp["labels"])
    if a.class_names:
        classes = [c.strip() for c in a.class_names.split(",")]
    te = np.asarray(sp["splits"][fold]["test"])
    rng = np.random.default_rng(a.seed)
    pick = np.concatenate([rng.choice(te[labels[te] == c], a.n_per_class, replace=False) for c in range(len(classes))])
    images = load_images([paths[i] for i in pick], args["img_size"])
    device = get_device()
    model = build_model(args["arch"], len(classes), pretrained=False, head=args["head"], norm=args["norm"])
    model.load_state_dict(torch.load(run / "baseline.pt", map_location="cpu"))
    cams_list = a.cams.split(",")
    alphas = [float(x) for x in a.alphas.split(",")]
    idx = np.arange(len(pick))
    out = root / "report"
    out.mkdir(exist_ok=True)

    # Saliency maps of each CAM method on the baseline model
    fig, ax = plt.subplots(len(pick), len(cams_list) + 1, figsize=(2 * (len(cams_list) + 1), 2 * len(pick)), dpi=300,
                           squeeze=False)
    all_cams = {m: compute_cams(model, images, idx, m, device, target="pred") for m in cams_list}
    for r in range(len(pick)):
        img = images[r].permute(1, 2, 0).numpy()
        ax[r, 0].imshow(img)
        ax[r, 0].set_ylabel(classes[labels[pick[r]]], fontsize=7)
        for c, m in enumerate(cams_list):
            ax[r, c + 1].imshow(img)
            ax[r, c + 1].imshow(all_cams[m][r].astype(np.float32), cmap="jet", alpha=0.45)
            if r == 0:
                ax[r, c + 1].set_title(cam_name(m), fontsize=8)
    ax[0, 0].set_title("Original", fontsize=8)
    for x in ax.ravel():
        x.set_xticks([]), x.set_yticks([])
    fig.tight_layout()
    fig.savefig(out / "fig_cams.png"), fig.savefig(out / "fig_cams.pdf")
    plt.close(fig)

    # Masked images I_new for several thresholds α, one figure per CAM method
    for m in cams_list:
        fig, ax = plt.subplots(len(pick), len(alphas) + 1, figsize=(2 * (len(alphas) + 1), 2 * len(pick)), dpi=300,
                               squeeze=False)
        for c, al in enumerate(alphas):
            masks = make_masks(all_cams[m], al, grid=a.grid)
            for r in range(len(pick)):
                img = images[r]
                if c == 0:
                    ax[r, 0].imshow(img.permute(1, 2, 0).numpy())
                    ax[r, 0].set_ylabel(classes[labels[pick[r]]], fontsize=7)
                ax[r, c + 1].imshow((img * masks[r]).permute(1, 2, 0).numpy())
                if r == 0:
                    ax[r, c + 1].set_title(f"α = {al:.2f}", fontsize=8)
        ax[0, 0].set_title("Original", fontsize=8)
        for x in ax.ravel():
            x.set_xticks([]), x.set_yticks([])
        fig.suptitle(cam_name(m), fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"fig_alpha_{m}.png"), fig.savefig(out / f"fig_alpha_{m}.pdf")
        plt.close(fig)
    print("Figures written to", out)


if __name__ == "__main__":
    main()

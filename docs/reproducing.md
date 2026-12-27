# Reproducing the experiments of the article

The article's experiments are the steps of `run_all.py`. All runs share the splits of the main experiment (`--splits-file runs/main/splits.json`), so every comparison uses identical test images.

1. **Data.** Put the cucumber leaf images in `data/cucumber/<class>/` (five classes). The dataset is not distributed with this repository; contact the authors or the original data source for access. If the folder contains augmented copies, set `GROUP_REGEX` to match their names.
2. **Main experiment** (5 folds × 3 seeds, five CAM methods, six comparison models, XAI, profiling):
   `python run_all.py --data data/cucumber --steps main`
3. **Ablation** (Grad-CAM++, five ablations, 5 folds × 3 seeds, deterministic):
   `python run_all.py --data data/cucumber --steps ablation`
4. **Out-of-fold CAMs, sensitivity, 2-D BO and the leaky protocol:**
   `python run_all.py --data data/cucumber --steps oof,sensitivity,bo2d,leaky`
5. **Tables and figures:**
   `python run_all.py --data data/cucumber --steps aggregate,figures`, then `plot_curves.py` as in the README.
6. **Other crops:** lock the parameters to the main run and follow "Additional datasets with locked parameters" in the README.

GPU training is not bit-for-bit deterministic unless `--deterministic` is used, so repeated runs differ slightly. Report results from one run of the pipeline, and compare methods only within the same run.

# Output reference

## Experiment folder (`--out`, e.g. `runs/main/`)

| File | Content |
|---|---|
| `args.json` | every command-line argument of the run (used by `run_crops.py --lock-from`) |
| `env.json` | Python, PyTorch, CUDA and GPU versions |
| `splits.json` | class names, image paths, labels, groups and the train/val/test indices of every fold |
| `log.txt` | full log, appended across resumed sessions |
| `profile.json` | parameters, FLOPs, latency and memory (with `--profile`) |
| `fold<k>_seed<s>/` | one folder per fold × seed, described below |
| `report/` | aggregated tables and figures (after `aggregate.py`) |

## Run folder (`fold<k>_seed<s>/`)

| File | Content |
|---|---|
| `summary.json` | test metrics of every method, BO results, ablations, XAI metrics, timings; `done: true` when finished |
| `baseline.pt` | Stage 1 model weights |
| `history_baseline.csv`, `history_<model>.csv` | per-epoch train_loss, train_acc, val_loss, val_acc, val_f1 |
| `cams_<cam>_<source>.npy` | CAMs of the training images (float16), reused by BO and on resume |
| `bo_<cam>.csv` | one row per BO evaluation: α, retained area, validation score, epochs, time |
| `best_<cam>.pt`, `best_<cam>.json` | best BO-CAM model and its α\*, learning rate and score |
| `history_<cam>.csv` | masked pre-training + fine-tuning curves of the best α (column `phase`) |
| `metrics_<method>.json` | all test metrics, per-class report, confusion matrix, 95% CI |
| `preds_<method>.npz` | test indices, labels and predicted probabilities |
| `cm_<method>.png/.pdf` | confusion matrix of this run |
| `oof_model_<j>.pt` | inner models for out-of-fold CAMs (`--cam-source oof`) |

Method names: `baseline`, `bocam_<cam>`, a comparison model (`resnet50`, `convnext_tiny`, ...), `ens_efficientnet_b0_mobilenet_v2`, or `abl_<ablation>`.

## Report folder (`report/`, written by `aggregate.py`)

| File | Content |
|---|---|
| `results_runs.csv` | one row per fold, seed and method |
| `results_summary.*` | main table: accuracy, macro-F1, macro ROC-AUC, ECE, Δ accuracy vs baseline, wins/ties/losses |
| `results_summary_full.*` | every metric with 95% CI and the selected α |
| `stats_tests.*` | exact McNemar per seed (Holm-adjusted over all comparisons) and fold-level Wilcoxon vs the baseline |
| `per_class.*` | per-class precision, recall and F1 |
| `ablation.*` | ablations vs BO-CAM with pooled McNemar counts |
| `xai.*` | Deletion/Insertion AUC, Average Drop, Increase in Confidence |
| `bo_summary.*`, `bo_all.csv` | selected α, retained area and BO cost per CAM; every BO evaluation |
| `bo_scatter.*`, `bo_time.*` | validation score vs α; BO time per run |
| `cm_<method>.*` | confusion matrices summed over all runs |
| `curves/` | figures and data from `plot_curves.py` |

Tables come as `.csv`, `.md` and `.tex` (booktabs, symbols converted to LaTeX). Figures come as `.png` and `.pdf`.

# BO-CAM-EfficientNet

A PyTorch pipeline for **CAM-guided masking with Bayesian threshold optimisation** in image classification, together with a controlled evaluation protocol for testing whether the masking actually helps.

The pipeline was written for plant leaf-disease classification (EfficientNetV2-S on cucumber leaves), but it works with any image-folder dataset. It accompanies the manuscript *BO-CAM-EfficientNet: A Visualization-Driven Optimization Approach for Enhanced Plant Disease Detection* (Quach, Nguyen and Thai-Nghe), which is currently under revision; see [Citation](#citation).

## What it does

For each outer fold and random seed:

```mermaid
flowchart LR
    A\[Image folders] --> B\[Grouped stratified<br/>K-fold split]
    B --> C\[Stage 1: train baseline<br/>EfficientNetV2-S]
    C --> D\[Compute CAMs on the<br/>training set once]
    D --> E\[Stage 2: threshold CAM at α<br/>mask images, pre-train,<br/>fine-tune on originals]
    E --> F{Bayesian optimisation<br/>of α on VALIDATION}
    F -->|next α| E
    F -->|α\*| G\[Evaluate on TEST once]
    C --> G
    G --> H\[Statistics, ablations,<br/>XAI metrics, tables]
```

1. **Stage 1** trains the baseline classifier with early stopping on the validation set.
2. **CAMs** (Grad-CAM, Grad-CAM++, Eigen-CAM, EigenGrad-CAM, Ablation-CAM) are computed once per method on the training images. They do not depend on α, so each BO step only re-applies the threshold.
3. **Stage 2** builds binary masks by thresholding the CAMs at α (on a 7 × 7 grid by default), pre-trains a fresh model on the masked images, then fine-tunes it on the original images.
4. **Bayesian optimisation** (Gaussian process, Matérn ν = 2.5, UCB) searches α ∈ \[0, 1] to maximise macro-F1 on the **validation** set. The test set is used exactly once, for the selected α\*.
5. **Evaluation** compares every method with the baseline on identical test images, and writes publication-ready tables.

## Features

* **Leakage-safe splits.** `StratifiedGroupKFold` keeps every augmented copy of an image in the same subset (`--group-regex`). The split is saved to `splits.json` and checked for group leakage.
* **No test-set tuning.** Early stopping, BO and model selection use validation data only. `--bo-split test` exists only to show the bias of tuning on test data.
* **Fair comparisons.** Comparison models (EfficientNet-B0, MobileNetV2, DenseNet-201, DenseNet-201 + SVM, ResNet-50, ConvNeXt-T, and an EfficientNet-B0 + MobileNetV2 ensemble) are retrained on the same splits with the same preprocessing.
* **Ablations with same-budget controls:**

  * additional fine-tuning without masks (same number of extra epochs);
  * a fixed α instead of BO;
  * random search with the same budget;
  * masked pre-training without fine-tuning;
  * random masks of equal area;
  * inverted masks.
* **Statistics:**

  * exact McNemar tests with Holm correction;
  * fold-level Wilcoxon signed-rank tests;
  * bootstrap confidence intervals;
  * wins/ties/losses across runs.
* **Metrics:**

  * accuracy, macro precision/recall/F1;
  * macro ROC-AUC and expected calibration error;
  * per-class results and confusion matrices.
* **Explanation quality:**

  * Deletion/Insertion AUC and Average Drop / Increase in Confidence;
  * optional pointing game and IoU when lesion masks are available.
* **Circularity check:** out-of-fold CAMs (`--cam-source oof`), where each training image's CAM comes from a model that never saw it.
* **Robust long runs:**

  * every result is written atomically, and an interrupted run resumes where it stopped, down to the individual BO evaluation;
  * AMP with automatic fp32 fallback and NaN checks.
* **Locked-parameter runs on new datasets** (`run\_crops.py`): the same 35 model/training/BO parameters are enforced across datasets and verified before and after each run.
* **Outputs ready for a paper:** CSV, Markdown and LaTeX tables, plus vector figures.

## Installation

Requires Python ≥ 3.9. A CUDA GPU is strongly recommended; CPU works for the toy example.

```bash
git clone https://github.com/<your-account>/bocam-efficientnet.git
cd bocam-efficientnet
python -m venv .venv
# Linux/macOS: source .venv/bin/activate      Windows: .venv\\Scripts\\activate
```

Install the PyTorch build that matches your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/) first, then the remaining packages:

```bash
pip install -r requirements.txt
```

If the pipeline later reports a missing package, install it with the same interpreter that runs the scripts: `python -m pip install -r requirements.txt`.

## Quick start (toy data, about 2 minutes on CPU)

```bash
python tools/make\_toy\_dataset.py --out data/toy
python run\_experiment.py --data-root data/toy --group-regex '^(.\*?)(?:\_aug\\d+)?$' \\
    --img-size 64 --no-pretrained --device cpu --workers 0 \\
    --epochs 3 --pre-epochs 2 --ft-epochs 2 --init-points 2 --n-iter 1 \\
    --folds 3 --run-folds 0 --seeds 0 --cams gradcampp --xai --xai-n 10 --out runs/toy
python aggregate.py --runs runs/toy
```

The tables appear in `runs/toy/report/`. The toy images are random noise, so the accuracy numbers mean nothing; the run only checks that everything works.

## Preparing your data

Put one sub-folder per class under a root folder (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`):

```
data/cucumber/
    Anthracnose/        leaf001.jpg  leaf001\_aug1.jpg ...
    Bacterial Wilt/     ...
    Downy Mildew/       ...
```

**Check whether your dataset already contains augmented copies.** If file names such as `leaf001\_aug1.jpg` and `leaf001\_aug2.jpg` come from the same original leaf, pass a regular expression whose first group extracts the original id:

```bash
--group-regex '^(.\*?)(?:\_aug\\d+)?$'
```

Without it, every file is treated as an independent image and augmented copies can end up in both training and test sets, which inflates accuracy. The log reports the number of groups found, and warns when no regex is given.

Use `--classes "A,B,C"` to select or order class folders; by default all sub-folders are used, in alphabetical order.

## Running the experiments

### One configuration

```bash
python run\_experiment.py --data-root data/cucumber --group-regex '^(.\*?)(?:\_aug\\d+)?$' \\
    --augment --folds 5 --seeds 0,1,2 --cams gradcampp,eigencam \\
    --baselines resnet50,convnext\_tiny --xai --profile \\
    --cache-file cache/cucumber\_224.pt --out runs/main
```

Run `python run\_experiment.py -h` for every option. The most important ones:

|Option|Default|Meaning|
|-|-|-|
|`--folds`, `--run-folds`, `--seeds`|5, all, 0|outer folds, a subset of them, and training seeds|
|`--cams`|all five|CAM methods for Stage 2|
|`--cam-grid`|7|grid on which CAMs are thresholded (0 = per pixel)|
|`--init-points`, `--n-iter`|7, 8|random and guided BO evaluations|
|`--pre-epochs`, `--ft-epochs`|30, 30|masked pre-training and fine-tuning epochs|
|`--baselines`|none|comparison models to retrain|
|`--ablations`, `--ablation-cam`|none, eigencam|ablation configurations (`all` for every one) and the CAM they use|
|`--fixed-alpha`|0.2|threshold of the fixed-α ablation|
|`--cam-source`|baseline|`oof` for out-of-fold CAMs|
|`--xai`, `--xai-n`|off, 200|explanation-quality metrics on n test images|
|`--profile`|off|parameters, FLOPs, latency and memory|
|`--deterministic`|off|deterministic cuDNN (slower, more repeatable)|
|`--no-amp`|off|disable mixed precision|
|`--no-resume`|off|ignore saved results and start again|

### The full suite

`run\_all.py` (any OS, works from an IDE) and `scripts/run\_all.sh` (bash) run every experiment in sequence. Edit the configuration block at the top of `run\_all.py`, or pass arguments:

```bash
python run\_all.py --data data/cucumber --dry-run          # print the commands
python run\_all.py --data data/cucumber --steps main,ablation,aggregate
```

|Step|What it runs|
|-|-|
|`main`|5 folds × 3 seeds, five CAMs, six comparison models, XAI, profiling|
|`ablation`|Grad-CAM++ with the five main ablations, 5 folds × 3 seeds, deterministic|
|`oof`|out-of-fold CAMs|
|`sensitivity`|learning rate × batch size grid|
|`bo2d`|2-D BO over α and the fine-tuning learning rate|
|`leaky`|BO on the test set, only to illustrate the bias of that protocol|
|`aggregate`, `figures`|tables and mask figures for every finished experiment|

### Interrupted runs

Re-run the same command. Finished folds, models, CAMs and individual BO evaluations are reloaded, and only missing work is done. Every file is written to a temporary file first and then renamed, so a power cut never leaves a half-written result.

### How long it takes

Most of the time is spent in BO: every evaluation trains a model twice (masked pre-training, then fine-tuning). As a rough guide on an RTX 4060 Ti (16 GB), one fold × seed with 15 BO evaluations took about 3 hours per CAM method on 800 images. Time grows roughly linearly with the number of training images. Start with `--run-folds 0 --seeds 0` and read the epoch times in `log.txt` before planning a full run.

## Results, tables and figures

```bash
python aggregate.py --runs runs/main --class-names "Anthracnose,Bacterial wilt,Downy mildew,Gummy stem blight,Healthy"
python visualize\_masks.py --run runs/main/fold0\_seed0          # CAMs and masks at several α
python plot\_curves.py history --runs runs/main                 # training/validation curves
python plot\_curves.py delins  --runs runs/main --pick median --cam all   # Deletion/Insertion curves
```

`plot\_curves.py retrain` retrains one fold × seed at α\* to recover training curves for runs made with older versions of the code. `--pick median` chooses the run whose gain over the baseline is closest to the median, so the figure is representative rather than the best case.

See [docs/outputs.md](docs/outputs.md) for every file the pipeline writes.

## Additional datasets with locked parameters

To test generalisation on other crops (or any other dataset) with exactly the same model, training and BO settings:

```bash
python run\_crops.py --lock-from runs/main/args.json      # lock the 35 parameters of the reference run
cp configs/datasets.example.json configs/datasets.json  # then edit the data paths
python run\_crops.py --dry-run
python run\_crops.py --datasets rice
python compare\_crops.py reference=runs/main rice=runs/rice
```

`configs/datasets.json` may only hold data-related settings (paths, classes, grouping regex, folds, seeds, CAMs, comparison models, ablations). If it contains model or training parameters, `run\_crops.py` refuses to run, and it checks `args.json` again after every run.

## Interpreting results

CAM-guided masking adds a second training stage, so a model trained this way has a larger training budget than the baseline. Compare BO-CAM with the `extra\_finetune` ablation, which trains the baseline for the same extra epochs without masks, before attributing any gain to the masks. Likewise, compare BO with `fixed\_alpha` and `random\_search`, and CAM masks with `random\_mask` and `inverted\_mask`. The aggregate step reports all of these against BO-CAM with pooled McNemar tests.

With five folds, an exact two-sided Wilcoxon test cannot reach p < 0.0625. Use more folds or seeds when differences of about one percentage point matter.

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q tests/test\_smoke.py
```

The smoke test runs the whole pipeline on synthetic data on the CPU in about a minute. It covers training, BO, a comparison model, three ablations, the XAI metrics, resuming, aggregation and plotting, and checks that the splits do not leak groups. GitHub Actions runs it on every push (`.github/workflows/ci.yml`).

## Repository layout

```
bocam/                  library code
  data.py               dataset scanning, grouped splits, image cache, augmentation
  model.py              EfficientNetV2-S with the paper's head, comparison backbones
  cam\_mask.py           CAM computation and threshold masks (cam / random / inverted)
  train.py              training loop, early stopping, AMP with fp32 fallback
  metrics.py            classification metrics, McNemar, bootstrap CIs, confusion matrices
  xai\_metrics.py        Deletion/Insertion AUC, Average Drop, Increase in Confidence, IoU
  profiling.py          parameters, FLOPs, latency, hardware information
  naming.py             display names used in tables and figures
  utils.py              seeding, atomic file writes, logging
run\_experiment.py       one experiment (folds × seeds), resumable
run\_all.py              the full experiment suite (scripts/run\_all.sh: bash version)
aggregate.py            tables and figures over folds and seeds
visualize\_masks.py      CAM and mask figures
plot\_curves.py          training curves and Deletion/Insertion curves
run\_crops.py            locked-parameter runs on additional datasets
compare\_crops.py        comparison table across datasets
configs/                locked parameters and an example dataset configuration
tools/                  toy dataset generator
tests/                  end-to-end smoke test
docs/                   output reference and reproduction guide
```

## Citation

If you use this code, please cite the accompanying article (bibliographic details will be added after publication):

```bibtex
@article{quach\_bocam,
  title   = {{BO-CAM-EfficientNet}: A Visualization-Driven Optimization Approach for Enhanced Plant Disease Detection},
  author  = {Luyl-Da Quach, Chi-Ngon Nguyen and Nguyen Thai-Nghe},
  journal = {Journal of Information and Telecommunication},
  note    = {Under revision}
}
```

`CITATION.cff` provides the same information for GitHub's "Cite this repository" button.

## License

Released under the [MIT License](LICENSE).

## Acknowledgements

This project builds on [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam), [bayesian-optimization](https://github.com/bayesian-optimization/BayesianOptimization), [PyTorch and torchvision](https://pytorch.org) and [scikit-learn](https://scikit-learn.org).


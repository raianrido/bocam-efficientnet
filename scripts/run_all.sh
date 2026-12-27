#!/usr/bin/env bash
# Run the full experiment suite. Set DATA (and GROUP_REGEX if needed) for your dataset, e.g.
#   DATA=data/cucumber GROUP_REGEX='^(.*?)(?:_aug\d+)?$' bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# Python interpreter, in order of preference:
#   1) PY set by the user
#   2) active venv ($VIRTUAL_ENV): bin/python on Linux/macOS, Scripts/python.exe on Windows
#   3) active conda env ($CONDA_PREFIX)
#   4) .venv in the project folder (even if not activated)
#   5) python3, then python on PATH
if [ -z "${PY:-}" ]; then
  for cand in \
    "${VIRTUAL_ENV:-}/bin/python" "${VIRTUAL_ENV:-}/Scripts/python.exe" \
    "${CONDA_PREFIX:-}/bin/python" "${CONDA_PREFIX:-}/python.exe" \
    ".venv/bin/python" ".venv/Scripts/python.exe"; do
    case "$cand" in /bin/*|/Scripts/*|/python.exe) continue ;; esac  # empty environment variable
    if [ -x "$cand" ]; then PY="$cand"; break; fi
  done
fi
PY=${PY:-$(command -v python3 || command -v python || true)}
if [ -z "$PY" ]; then
  echo "Python not found. Install Python or activate an environment (conda/venv)." >&2
  exit 1
fi
echo "Using Python: $PY ($("$PY" --version 2>&1))"

# Check dependencies before starting long experiments
if ! "$PY" -c "import numpy, torch, torchvision, pytorch_grad_cam, bayes_opt, sklearn, pandas" 2>/dev/null; then
  echo "ERROR: '$PY' is missing packages. Install them with:" >&2
  echo "    \"$PY\" -m pip install -r requirements.txt" >&2
  echo "or choose another interpreter:  PY=/path/to/python bash scripts/run_all.sh" >&2
  exit 1
fi

DATA=${DATA:-data/cucumber}
GROUP_REGEX=${GROUP_REGEX:-'^(.*?)(?:_aug\d+)?$'}   # CHECK against your file names!
OUT=${OUT:-runs/main}
COMMON=(--data-root "$DATA" --group-regex "$GROUP_REGEX" --cache-file cache/images224.pt)
if [ -n "${CLASSES:-}" ]; then COMMON+=(--classes "$CLASSES"); fi

# 1) Main experiment: 5 folds x 3 seeds, BO on validation, 5 CAMs, comparison models, XAI, profiling
"$PY" run_experiment.py "${COMMON[@]}" --out "$OUT" --folds 5 --seeds 0,1,2 \
  --cams eigencam,gradcam,gradcampp,eigengradcam,ablationcam --ablation-ratio 0.25 \
  --baselines efficientnet_b0,mobilenet_v2,densenet201,densenet201_svm,resnet50,convnext_tiny \
  --xai --profile

# 2) Ablation of CAM-guided masking and BO
"$PY" run_experiment.py "${COMMON[@]}" --out "${OUT}_ablation" --folds 5 --seeds 0,1,2 \
  --cams gradcampp --ablations extra_finetune,fixed_alpha,no_finetune,random_mask,inverted_mask \
  --ablation-cam gradcampp --deterministic --splits-file "$OUT/splits.json"

# 3) Out-of-fold CAMs (reduces circularity)
"$PY" run_experiment.py "${COMMON[@]}" --out "${OUT}_oof" --folds 5 --seeds 0 \
  --cams eigencam,gradcam --cam-source oof --oof-k 5 --splits-file "$OUT/splits.json"

# 4) Hyperparameter sensitivity (lr, batch size) and 2-D BO (α, lr)
for LR in 1e-3 1e-4 1e-5; do for BS in 16 32; do
  "$PY" run_experiment.py "${COMMON[@]}" --out "runs/sens_lr${LR}_bs${BS}" --seeds 0 \
    --lr "$LR" --batch-size "$BS" --cams eigencam --splits-file "$OUT/splits.json"
done; done
"$PY" run_experiment.py "${COMMON[@]}" --out "${OUT}_bo2d" --seeds 0 --cams eigencam --bo-lr \
  --splits-file "$OUT/splits.json"

# 5) (Optional) Bias of the original protocol: BO on TEST. Never report as a main result.
"$PY" run_experiment.py "${COMMON[@]}" --out "${OUT}_leaky" --seeds 0 --cams eigencam --bo-split test \
  --splits-file "$OUT/splits.json"

# 6) Aggregate
for d in "$OUT" "${OUT}_ablation" "${OUT}_oof" "${OUT}_bo2d" "${OUT}_leaky" runs/sens_*; do
  if ls "$d"/fold*_seed*/summary.json >/dev/null 2>&1; then "$PY" aggregate.py --runs "$d"; fi
done
"$PY" visualize_masks.py --run "$OUT/fold0_seed0"

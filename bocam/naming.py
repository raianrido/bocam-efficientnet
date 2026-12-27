"""Display names used in tables and figures for the English manuscript."""

CAM_NAMES = {
    "gradcam": "Grad-CAM",
    "gradcampp": "Grad-CAM++",
    "eigencam": "Eigen-CAM",
    "eigengradcam": "EigenGrad-CAM",
    "ablationcam": "Ablation-CAM",
}

BASELINE_NAMES = {
    "baseline": "EfficientNetV2-S (baseline)",
    "efficientnet_v2_s": "EfficientNetV2-S",
    "efficientnet_b0": "EfficientNet-B0",
    "mobilenet_v2": "MobileNetV2",
    "densenet201": "DenseNet-201",
    "densenet201_svm": "DenseNet-201 + SVM",
    "resnet50": "ResNet-50",
    "convnext_tiny": "ConvNeXt-T",
    "ens_efficientnet_b0_mobilenet_v2": "EfficientNet-B0 + MobileNetV2 (ensemble)",
}

ABLATION_NAMES = {
    "extra_finetune": "Additional fine-tuning, no masks",
    "fixed_alpha": "Fixed threshold (no BO)",
    "random_search": "Random search over threshold",
    "no_finetune": "Masked pre-training, no fine-tuning",
    "random_mask": "Random masks of equal area",
    "inverted_mask": "Inverted masks",
}

METRIC_NAMES = {
    "accuracy": "Accuracy (%)",
    "f1_macro": "Macro-F1 (%)",
    "precision_macro": "Macro-precision (%)",
    "recall_macro": "Macro-recall (%)",
    "roc_auc_macro_ovr": "Macro ROC-AUC (%)",
    "ece": "ECE",
}

XAI_NAMES = {
    "deletion_auc": "Deletion AUC ↓",
    "insertion_auc": "Insertion AUC ↑",
    "average_drop_pct": "Average drop (%) ↓",
    "increase_in_conf_pct": "Increase in confidence (%) ↑",
    "pointing_game": "Pointing game ↑",
    "mean_iou": "Mean IoU ↑",
}


def method_name(key: str) -> str:
    """Map an internal method key (as used in summary.json) to its display name."""
    if key.startswith("bocam_"):
        cam = key[len("bocam_"):]
        return f"BO-CAM ({CAM_NAMES.get(cam, cam)})"
    if key.startswith("abl_"):
        abl = key[len("abl_"):]
        return f"Ablation: {ABLATION_NAMES.get(abl, abl)}"
    return BASELINE_NAMES.get(key, key)


def cam_name(key: str) -> str:
    return CAM_NAMES.get(key, key)


def model_name(key: str) -> str:
    """Model key used in XAI results ('baseline' or 'bocam_<cam>')."""
    return "Baseline" if key == "baseline" else "BO-CAM"

"""CAM computation and threshold-based masking (Algorithm 1, FSSMCAM).

Important: CAMs do not depend on α, so they are computed once per CAM method and only the
threshold is re-applied for each α. This greatly reduces cost compared with the original pipeline.
"""
import numpy as np
import torch
import torch.nn.functional as F
from pytorch_grad_cam import AblationCAM, EigenCAM, EigenGradCAM, GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

CAM_METHODS = {
    "ablationcam": AblationCAM,
    "eigencam": EigenCAM,
    "gradcam": GradCAM,
    "gradcampp": GradCAMPlusPlus,
    "eigengradcam": EigenGradCAM,
}


def compute_cams(model, images_u8, idx, method, device, batch_size=32, target="pred", labels=None,
                 ablation_batch=64, ablation_ratio=1.0):
    """Return a float16 array (len(idx), H, W); each map is min-max normalised to [0, 1].

    target='pred'  -> explain the model's predicted class (as in the paper).
    target='label' -> explain the ground-truth class.
    """
    model.eval().to(device)
    idx = np.asarray(idx)
    H, W = images_u8.shape[-2:]
    out = np.zeros((len(idx), H, W), dtype=np.float16)
    kwargs = dict(model=model, target_layers=[model.target_layer()])
    if method == "ablationcam":
        kwargs["batch_size"] = ablation_batch
        kwargs["ratio_channels_to_ablate"] = ablation_ratio
    with CAM_METHODS[method](**kwargs) as cam:
        for s in range(0, len(idx), batch_size):
            b = idx[s:s + batch_size]
            x = images_u8[b].float().div(255).to(device)
            if target == "pred":
                with torch.no_grad():
                    t = model(x).argmax(1).cpu().numpy()
            else:
                t = np.asarray(labels)[b]
            g = cam(input_tensor=x, targets=[ClassifierOutputTarget(int(c)) for c in t])
            out[s:s + len(b)] = np.nan_to_num(g).astype(np.float16)
    return out


def make_masks(cams, alpha, grid=7, mode="cam", seed=0):
    """Build binary uint8 masks (N, 1, H, W).

    grid=7: threshold at 7x7 resolution as in the paper (L^n_m, m = n = 7), then upsample with
            nearest neighbour. grid=0: threshold directly at image resolution.
    mode: 'cam'      - keep regions with CAM >= α (Algorithm 1)
          'inverted' - keep regions with CAM < α (ablation: background only)
          'random'   - random mask with the same area as the CAM mask (ablation)
    """
    c = torch.from_numpy(np.asarray(cams, dtype=np.float32)).unsqueeze(1)
    H, W = c.shape[-2:]
    if grid:
        c = F.adaptive_avg_pool2d(c, grid)
        mn = c.amin(dim=(2, 3), keepdim=True)
        mx = c.amax(dim=(2, 3), keepdim=True)
        c = (c - mn) / (mx - mn + 1e-7)
    m = (c >= alpha).float()  # paper: L < α -> 0, otherwise -> 1
    if mode == "inverted":
        m = 1.0 - m
    elif mode == "random":
        g = torch.Generator().manual_seed(seed)
        flat = m.flatten(1)
        for i in range(flat.shape[0]):
            flat[i] = flat[i][torch.randperm(flat.shape[1], generator=g)]
        m = flat.view_as(m)
    elif mode != "cam":
        raise ValueError(mode)
    if grid:
        m = F.interpolate(m, size=(H, W), mode="nearest")
    return m.to(torch.uint8)


def kept_fraction(masks):
    return float(masks.float().mean())

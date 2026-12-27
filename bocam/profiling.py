"""Hardware information, parameter count, FLOPs and inference latency."""
import os
import platform
import time

import torch


def env_info():
    info = dict(
        python=platform.python_version(), platform=platform.platform(), cpu_count=os.cpu_count(),
        torch=torch.__version__, cuda_available=torch.cuda.is_available(),
    )
    try:
        import torchvision
        info["torchvision"] = torchvision.__version__
        import importlib.metadata as md
        for pkg in ("grad-cam", "bayesian-optimization", "scikit-learn", "numpy", "scipy"):
            try:
                info[pkg] = md.version(pkg)
            except md.PackageNotFoundError:
                pass
    except ImportError:
        pass
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 2**30, 2), gpu_count=torch.cuda.device_count(),
                    cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        pass
    return info


def count_params(model):
    return dict(total=sum(p.numel() for p in model.parameters()),
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))


@torch.no_grad()
def flops(model, device, size=224):
    from torch.utils.flop_counter import FlopCounterMode
    model.eval().to(device)
    x = torch.rand(1, 3, size, size, device=device)
    with FlopCounterMode(display=False) as fc:
        model(x)
    return dict(gflops=fc.get_total_flops() / 1e9)


@torch.no_grad()
def latency(model, device, size=224, batch_sizes=(1, 32), n=50, warmup=10):
    model.eval().to(device)
    out = {}
    for bs in batch_sizes:
        x = torch.rand(bs, 3, size, size, device=device)
        for _ in range(warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / n
        out[f"bs{bs}"] = dict(ms_per_batch=1000 * dt, ms_per_image=1000 * dt / bs, images_per_s=bs / dt)
    return out


def profile_model(model, device, size=224):
    res = dict(params=count_params(model), latency=latency(model, device, size))
    try:
        res.update(flops(model, device, size))
    except Exception as e:  # noqa: BLE001
        res["flops_error"] = str(e)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            model(torch.rand(32, 3, size, size, device=device))
        res["peak_infer_mem_mb_bs32"] = torch.cuda.max_memory_allocated(device) / 2**20
    return res

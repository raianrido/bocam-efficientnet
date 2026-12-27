"""Models: EfficientNetV2-S (as in the paper) and backbones for a fair comparison."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

_SPECS = {
    # name: (constructor, weights enum, feature dim, needs ReLU after features)
    "efficientnet_v2_s": (tvm.efficientnet_v2_s, tvm.EfficientNet_V2_S_Weights.IMAGENET1K_V1, 1280, False),
    "efficientnet_b0": (tvm.efficientnet_b0, tvm.EfficientNet_B0_Weights.IMAGENET1K_V1, 1280, False),
    "mobilenet_v2": (tvm.mobilenet_v2, tvm.MobileNet_V2_Weights.IMAGENET1K_V1, 1280, False),
    "densenet201": (tvm.densenet201, tvm.DenseNet201_Weights.IMAGENET1K_V1, 1920, True),
    "resnet50": (tvm.resnet50, tvm.ResNet50_Weights.IMAGENET1K_V2, 2048, False),
    "convnext_tiny": (tvm.convnext_tiny, tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1, 768, False),
}
ARCHS = list(_SPECS)


class Normalize(nn.Module):
    """Normalisation inside the model, so datasets and CAMs only handle images in [0, 1].

    mode='imagenet' (recommended with torchvision weights) or 'minus1to1' (as in the original Keras code).
    """

    def __init__(self, mode="imagenet"):
        super().__init__()
        if mode == "imagenet":
            mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        elif mode == "minus1to1":
            mean, std = [0.5] * 3, [0.5] * 3
        else:
            raise ValueError(mode)
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def _features(arch, m):
    if arch == "resnet50":
        return nn.Sequential(*list(m.children())[:-2])
    return m.features


class Net(nn.Module):
    def __init__(self, arch, num_classes, pretrained=True, head="paper", norm="imagenet", dropout=0.5):
        super().__init__()
        ctor, weights, dim, relu = _SPECS[arch]
        base = ctor(weights=weights if pretrained else None)
        self.arch = arch
        self.norm = Normalize(norm)
        self.features = _features(arch, base)
        self.post_relu = relu
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dim = dim
        if head == "paper":
            # Table 2: Dense(4096)-Dropout(0.5)-Dense(2048)-Dropout(0.5)-Dense(5).
            # Note: the original Table 2 lists "Flatten", but flattening 1280x7x7 into 4096 units gives >250M parameters,
            # which contradicts the reported 22,170,469; Global Average Pooling is used here.
            self.head = nn.Sequential(
                nn.Linear(dim, 4096), nn.ReLU(inplace=True), nn.Dropout(dropout),
                nn.Linear(4096, 2048), nn.ReLU(inplace=True), nn.Dropout(dropout),
                nn.Linear(2048, num_classes),
            )
        elif head == "simple":
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, num_classes))
        else:
            raise ValueError(head)

    def embed(self, x):
        f = self.features(self.norm(x))
        if self.post_relu:
            f = F.relu(f)
        return self.pool(f).flatten(1)

    def forward(self, x):
        return self.head(self.embed(x))

    def target_layer(self):
        """Last convolutional layer used for CAMs (7x7 output for 224-pixel images)."""
        return self.features[-1]


def build_model(arch="efficientnet_v2_s", num_classes=5, pretrained=True, head="paper", norm="imagenet"):
    if arch not in _SPECS:
        raise ValueError(f"arch must be one of {ARCHS}")
    return Net(arch, num_classes, pretrained=pretrained, head=head, norm=norm)

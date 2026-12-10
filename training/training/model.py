"""Backbone + classification head for the FER project.

Backbones supported:
  resnet18        — torchvision ResNet18, ImageNet pretrained (11.2M params)
                    https://pytorch.org/vision/stable/models/resnet.html
                    Paper: He et al., 2016, https://arxiv.org/abs/1512.03385
  vgg16           — torchvision VGG16, ImageNet pretrained (138M params)
                    https://pytorch.org/vision/stable/models/vgg.html
                    Paper: Simonyan & Zisserman, 2015, https://arxiv.org/abs/1409.1556
  efficientnet_b0 — torchvision EfficientNet-B0, ImageNet pretrained (5.3M params)
                    https://pytorch.org/vision/stable/models/efficientnet.html
                    Paper: Tan & Le, 2019, https://arxiv.org/abs/1905.11946

ImageNet-pretrained weights are downloaded by torchvision on first use
and cached in ~/.cache/torch/hub/. Use `pretrained=False` to skip
(e.g. when loading a fine-tuned checkpoint and re-init is wasteful).
"""
from __future__ import annotations

import torch.nn as nn
import torchvision.models as tvm


def build_model(num_classes: int = 8,
                pretrained: bool = True,
                backbone: str = "resnet18") -> nn.Module:
    if backbone == "resnet18":
        weights = tvm.ResNet18_Weights.DEFAULT if pretrained else None
        model = tvm.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if backbone == "vgg16":
        weights = tvm.VGG16_Weights.DEFAULT if pretrained else None
        model = tvm.vgg16(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    if backbone == "efficientnet_b0":
        weights = tvm.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = tvm.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    raise ValueError(
        f"unknown backbone: {backbone!r} "
        f"(expected 'resnet18', 'vgg16' or 'efficientnet_b0')"
    )

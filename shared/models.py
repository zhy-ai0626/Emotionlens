"""Shared classifier builder and backbone-agnostic parameter utilities."""
from __future__ import annotations

import torch.nn as nn
import torchvision.models as tvm

SUPPORTED_BACKBONES = (
    "resnet18",
    "vgg16",
    "efficientnet_b0",
    "effnet_tv",
    "efficientnet_b2",
    "convnext_tiny",
)


def build_classifier(
    backbone: str = "resnet18",
    num_classes: int = 7,
    pretrained: bool = False,
    drop_rate: float = 0.2,
    img_size: int | None = None,
    drop_path_rate: float = 0.0,
) -> nn.Module:
    """Build a 7-class emotion classifier.

    Preserves exact layer attribute paths for resnet18 (`fc`) and
    efficientnet_b0/effnet_tv (`classifier[1]`) so existing v1/v2 checkpoints
    load cleanly with no state_dict key mismatches.
    """
    _ = (img_size, drop_path_rate)  # used by timm backbones below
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

    if backbone in ("efficientnet_b0", "effnet_tv"):
        weights = tvm.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = tvm.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model

    if backbone == "efficientnet_b2":
        weights = tvm.EfficientNet_B2_Weights.DEFAULT if pretrained else None
        model = tvm.efficientnet_b2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model

    if backbone == "convnext_tiny":
        weights = tvm.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = tvm.convnext_tiny(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, num_classes)
        return model

    if backbone.startswith("timm:"):
        timm_name = backbone.split(":", 1)[1]
        try:
            import timm
        except ImportError as e:
            raise ImportError(
                f"Backbone {backbone!r} requires `timm`. Install with: pip install timm"
            ) from e
        kw = {
            "pretrained": pretrained,
            "num_classes": num_classes,
            "drop_rate": drop_rate,
        }
        if drop_path_rate > 0:
            kw["drop_path_rate"] = drop_path_rate
        if img_size is not None:
            try:
                return timm.create_model(timm_name, img_size=img_size, **kw)
            except TypeError:
                pass
        return timm.create_model(timm_name, **kw)

    raise ValueError(
        f"unknown backbone: {backbone!r} "
        f"(expected one of {SUPPORTED_BACKBONES} or 'timm:<model_name>')"
    )


def _get_head_module(model: nn.Module, backbone: str) -> nn.Module:
    if backbone == "resnet18":
        return model.fc
    if backbone in ("efficientnet_b0", "effnet_tv", "efficientnet_b2", "convnext_tiny", "vgg16"):
        return model.classifier
    if hasattr(model, "get_classifier"):
        head = model.get_classifier()
        if isinstance(head, nn.Module):
            return head
    for attr in ("head", "fc", "classifier"):
        if hasattr(model, attr) and isinstance(getattr(model, attr), nn.Module):
            return getattr(model, attr)
    raise ValueError(f"Could not locate classifier head for backbone {backbone!r}")


def get_head_parameters(
    model: nn.Module, backbone: str
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Return (head_params, backbone_params) for differential LR / warmup."""
    head_mod = _get_head_module(model, backbone)
    head_ids = {id(p) for p in head_mod.parameters()}
    head_params = [p for p in model.parameters() if id(p) in head_ids]
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    return head_params, backbone_params


def freeze_backbone_keep_top(
    model: nn.Module, backbone: str, unfreeze_last_stage: bool = True
) -> tuple[int, int]:
    """Freeze lower backbone layers for few-shot personalization.

    Always leaves the classifier head trainable, and optionally unfreezes the
    top feature stage (backbone-agnostic). Asserts 0 < trainable < total.
    """
    for p in model.parameters():
        p.requires_grad_(False)

    head_mod = _get_head_module(model, backbone)
    for p in head_mod.parameters():
        p.requires_grad_(True)

    if unfreeze_last_stage:
        if backbone == "resnet18":
            for p in model.layer4.parameters():
                p.requires_grad_(True)
        elif backbone in ("efficientnet_b0", "effnet_tv", "efficientnet_b2", "convnext_tiny"):
            for m in model.features[-2:]:
                for p in m.parameters():
                    p.requires_grad_(True)
        elif backbone == "vgg16":
            for m in model.features[-7:]:
                for p in m.parameters():
                    p.requires_grad_(True)
        else:
            # Generic timm support: look for common top-stage attributes
            unfrozen = False
            for attr in ("stages", "blocks", "layers", "features"):
                seq = getattr(model, attr, None)
                if isinstance(seq, (nn.Sequential, nn.ModuleList)) and len(seq) >= 2:
                    for p in seq[-1].parameters():
                        p.requires_grad_(True)
                    unfrozen = True
                    break
            if not unfrozen and hasattr(model, "layer4"):
                for p in model.layer4.parameters():
                    p.requires_grad_(True)
            for norm_attr in ("norm", "norm_pre", "conv_head", "bn2"):
                mod = getattr(model, norm_attr, None)
                if isinstance(mod, nn.Module):
                    for p in mod.parameters():
                        p.requires_grad_(True)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 0 < trainable < total, (
        f"Invalid freeze result for {backbone!r}: trainable={trainable}, total={total}"
    )
    return trainable, total


def set_frozen_bn_eval(model: nn.Module) -> None:
    """Keep BatchNorm layers with all-frozen parameters in eval() mode."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            params = list(m.parameters())
            if params and all(not p.requires_grad for p in params):
                m.eval()

"""Backbone + classification head for the FER project (delegates to shared.models)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch.nn as nn

_HERE = Path(__file__).resolve()
for _cand in (_HERE.parents[2], _HERE.parents[1]):
    if (_cand / "shared").is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from shared.models import build_classifier  # noqa: E402


def build_model(
    num_classes: int = 7,
    pretrained: bool = True,
    backbone: str = "resnet18",
    drop_rate: float = 0.2,
    img_size: int | None = None,
    drop_path_rate: float = 0.0,
) -> nn.Module:
    return build_classifier(
        backbone=backbone,
        num_classes=num_classes,
        pretrained=pretrained,
        drop_rate=drop_rate,
        img_size=img_size,
        drop_path_rate=drop_path_rate,
    )

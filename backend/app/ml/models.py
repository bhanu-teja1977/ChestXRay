"""Neural network architectures for Chest X-ray multi-label classification."""

from __future__ import annotations

from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    DenseNet121_Weights,
    Swin_T_Weights,
    densenet121,
    swin_t,
)

from app.ml.constants import CXR_LABELS


class DenseNet121CXR(nn.Module):
    """Primary DenseNet-121 architecture adapted for 14-class multi-label CXR classification."""

    architecture_name: str = "densenet121"
    target_layer_name: str = "features.norm5_post_relu"

    def __init__(self, num_classes: int = len(CXR_LABELS), use_imagenet_init: bool = False) -> None:
        super().__init__()
        weights = DenseNet121_Weights.DEFAULT if use_imagenet_init else None
        self.backbone = densenet121(weights=weights)
        in_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Linear(in_features, num_classes)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(logits, post_relu_feature_maps)` without inplace ReLU for safe Grad-CAM."""
        features = self.backbone.features(x)
        # Non-inplace ReLU prevents autograd version mismatch on Grad-CAM backward hooks.
        activated = F.relu(features, inplace=False)
        pooled = F.adaptive_avg_pool2d(activated, (1, 1))
        flattened = torch.flatten(pooled, 1)
        logits = self.backbone.classifier(flattened)
        return logits, activated

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits


class SwinTransformerCXR(nn.Module):
    """Comparison Swin-T Transformer architecture for 14-class multi-label CXR classification."""

    architecture_name: str = "swin_t"
    target_layer_name: str = "backbone.features_norm_permuted"

    def __init__(self, num_classes: int = len(CXR_LABELS), use_imagenet_init: bool = False) -> None:
        super().__init__()
        weights = Swin_T_Weights.DEFAULT if use_imagenet_init else None
        self.backbone = swin_t(weights=weights)
        in_features = self.backbone.head.in_features
        self.backbone.head = nn.Linear(in_features, num_classes)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(logits, spatial_feature_maps)` `[B, 768, 7, 7]` preserving exact checkpoint keys."""
        features = self.backbone.features(x)
        normed = self.backbone.norm(features)
        spatial = self.backbone.permute(normed)
        pooled = self.backbone.avgpool(spatial)
        flattened = self.backbone.flatten(pooled)
        logits = self.backbone.head(flattened)
        return cast(torch.Tensor, logits), spatial

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.backbone(x))

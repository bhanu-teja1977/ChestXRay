"""Uncertainty-aware loss functions and class-weighting utilities for CheXpert training."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import torch
import torch.nn as nn

UncertaintyPolicy = Literal["U-Ignore", "U-Zeros"]
PosWeightMode = Literal["none", "balanced", "sqrt_balanced"]


def apply_uncertainty_policy(
    targets: torch.Tensor,
    policy: UncertaintyPolicy,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(safe_targets, known_mask)` according to the configured CheXpert policy.

    - `U-Ignore`: keeps `1` and `0` with `known_mask = (targets != -1)`, mapping `-1` to `0`
      in `safe_targets` while masking its loss contribution to zero.
    - `U-Zeros`: maps `-1` to `0` and treats all entries as known (`known_mask = ones`).
    """
    if policy == "U-Ignore":
        known_mask = (targets != -1).float()
        safe_targets = targets.clamp(min=0.0)
        return safe_targets, known_mask
    if policy == "U-Zeros":
        safe_targets = torch.where(targets == -1, torch.zeros_like(targets), targets).clamp(min=0.0)
        known_mask = torch.ones_like(safe_targets, dtype=torch.float32)
        return safe_targets, known_mask
    raise ValueError(f"Unsupported uncertainty policy: {policy!r}")


def compute_masked_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    policy: UncertaintyPolicy = "U-Ignore",
    pos_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Compute masked BCEWithLogitsLoss returning `(loss_tensor, known_label_count)`."""
    if logits.shape != targets.shape:
        raise ValueError(f"Logits shape {tuple(logits.shape)} != targets shape {tuple(targets.shape)}")

    safe_targets, known_mask = apply_uncertainty_policy(targets, policy)
    criterion = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
    loss_matrix = criterion(logits, safe_targets)
    known_sum = known_mask.sum()
    known_count = int(known_sum.item())

    if known_count == 0:
        # Keep gradient graph attached cleanly with zero contribution when all targets are uncertain
        zero_loss = (logits * 0.0).sum()
        return zero_loss, 0

    loss = (loss_matrix * known_mask).sum() / known_sum.clamp_min(1.0)
    if not torch.isfinite(loss):
        raise RuntimeError("Encountered non-finite (NaN/Inf) masked BCE loss.")
    return loss, known_count


def compute_bounded_pos_weights(
    targets_array: np.ndarray,
    *,
    policy: UncertaintyPolicy = "U-Ignore",
    mode: Literal["balanced", "sqrt_balanced"] = "sqrt_balanced",
    max_weight: float = 5.0,
) -> list[float]:
    """Compute per-class positive weights over known samples, clamped to `[1.0, max_weight]`.

    - `balanced`: `neg / pos`
    - `sqrt_balanced`: `sqrt(neg / pos)` (milder weighting preserving calibration better)
    """
    if targets_array.ndim != 2:
        raise ValueError("targets_array must be 2D [N, C].")
    if max_weight < 1.0:
        raise ValueError("max_weight must be >= 1.0.")

    weights: list[float] = []
    for col in range(targets_array.shape[1]):
        col_vals = targets_array[:, col]
        if policy == "U-Zeros":
            col_vals = np.where(col_vals == -1, 0.0, col_vals)
            known = col_vals
        else:
            known = col_vals[col_vals != -1]
        pos = float((known == 1).sum())
        neg = float((known == 0).sum())
        if pos <= 0 or neg <= 0:
            weights.append(1.0)
        else:
            ratio = neg / pos
            raw_w = math.sqrt(ratio) if mode == "sqrt_balanced" else ratio
            weights.append(float(min(max_weight, max(1.0, raw_w))))
    return weights

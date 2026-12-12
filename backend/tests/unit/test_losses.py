"""Unit tests for CheXpert uncertainty policies and masked BCE loss."""

from __future__ import annotations

import numpy as np
import torch
from app.ml.losses import (
    apply_uncertainty_policy,
    compute_bounded_pos_weights,
    compute_masked_bce_loss,
)


def test_u_ignore_uncertain_labels_contribute_zero_loss_and_gradient() -> None:
    logits_a = torch.tensor([[0.8, -1.2, 2.0], [-0.5, 0.4, -0.9]], requires_grad=True)
    logits_b = logits_a.detach().clone().requires_grad_(True)

    # Identical known entries, different values at uncertain (-1) positions? Wait:
    # verify that changing logits at -1 positions does NOT change loss or receive gradients!
    targets = torch.tensor([[1.0, -1.0, 0.0], [-1.0, 1.0, -1.0]])

    loss_a, known_cnt = compute_masked_bce_loss(logits_a, targets, policy="U-Ignore")
    assert known_cnt == 3
    loss_a.backward()

    assert logits_a.grad is not None
    # Uncertain indices (0,1), (1,0), (1,2) MUST have exact zero gradient
    assert float(logits_a.grad[0, 1].item()) == 0.0
    assert float(logits_a.grad[1, 0].item()) == 0.0
    assert float(logits_a.grad[1, 2].item()) == 0.0
    # Known indices MUST have non-zero gradient
    assert abs(float(logits_a.grad[0, 0].item())) > 0.0
    assert abs(float(logits_a.grad[0, 2].item())) > 0.0
    assert abs(float(logits_a.grad[1, 1].item())) > 0.0

    # Mutate logits at uncertain positions and verify loss is identical
    with torch.no_grad():
        logits_b[0, 1] = 50.0
        logits_b[1, 0] = -50.0
        logits_b[1, 2] = 25.0
    loss_b, known_cnt_b = compute_masked_bce_loss(logits_b, targets, policy="U-Ignore")
    assert known_cnt_b == 3
    assert torch.isclose(loss_a.detach(), loss_b.detach(), atol=1e-7)


def test_u_ignore_all_uncertain_batch_returns_finite_zero_loss() -> None:
    logits = torch.tensor([[0.5, -0.5]], requires_grad=True)
    targets = torch.tensor([[-1.0, -1.0]])
    loss, known_cnt = compute_masked_bce_loss(logits, targets, policy="U-Ignore")
    assert known_cnt == 0
    assert torch.isfinite(loss)
    assert float(loss.item()) == 0.0


def test_u_zeros_converts_uncertain_to_negative_and_includes_in_loss() -> None:
    logits = torch.tensor([[0.0, 0.0]], requires_grad=True)
    targets = torch.tensor([[1.0, -1.0]])
    safe_targets, mask = apply_uncertainty_policy(targets, "U-Zeros")
    assert torch.equal(safe_targets, torch.tensor([[1.0, 0.0]]))
    assert torch.equal(mask, torch.tensor([[1.0, 1.0]]))

    loss, known_cnt = compute_masked_bce_loss(logits, targets, policy="U-Zeros")
    assert known_cnt == 2
    loss.backward()
    assert logits.grad is not None
    assert abs(float(logits.grad[0, 1].item())) > 0.0


def test_bounded_pos_weights_excludes_uncertain_under_u_ignore() -> None:
    # Col 0: 1 pos, 3 neg, 2 unc -> neg/pos = 3.0
    # Col 1: 1 pos, 20 neg, 0 unc -> raw=20.0 clamped to max_weight=5.0
    arr = np.array(
        [
            [1, 1],
            [0, 0],
            [0, 0],
            [0, 0],
            [-1, 0],
            [-1, 0],
        ],
        dtype=np.float32,
    )
    # Add 16 more negative rows for col 1 (col 0 uncertain)
    extra = np.column_stack([np.full(16, -1.0), np.zeros(16)])
    full = np.vstack([arr, extra])
    w_bal = compute_bounded_pos_weights(full, policy="U-Ignore", mode="balanced", max_weight=5.0)
    assert abs(w_bal[0] - 3.0) < 1e-6
    assert abs(w_bal[1] - 5.0) < 1e-6

    w_sqrt = compute_bounded_pos_weights(full, policy="U-Ignore", mode="sqrt_balanced", max_weight=5.0)
    assert abs(w_sqrt[0] - (3.0 ** 0.5)) < 1e-6
    assert abs(w_sqrt[1] - (21.0 ** 0.5)) < 1e-6

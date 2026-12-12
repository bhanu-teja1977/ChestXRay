"""Unit tests for safe, non-destructive 8-epoch CheXpert extension pre-flight checks."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest
import torch
from app.ml.constants import CHEXPERT_LABELS
from app.ml.models import DenseNet121CXR

_PREP_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "prepare_8ep_extension.py"
_SPEC = importlib.util.spec_from_file_location("prepare_8ep_extension", _PREP_SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
prepare_and_verify_extension = _MOD.prepare_and_verify_extension


def _write_fake_checkpoint_pair(
    directory: Path,
    pt_name: str,
    resume_name: str,
    *,
    epoch: int,
    dev_loss: float,
) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    model = DenseNet121CXR()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min")
    pt_path = directory / pt_name
    res_path = directory / resume_name

    torch.save(
        {
            "architecture": "densenet121",
            "model_version": "densenet121-cxr-v2.1.0-full-unweighted",
            "trained_for_cxr": True,
            "pretrained_imagenet_only": False,
            "training_dataset": "CheXpert-v1.0-small",
            "labels": CHEXPERT_LABELS,
            "best_epoch": epoch,
            "best_dev_loss": dev_loss,
            "state_dict": model.state_dict(),
        },
        pt_path,
    )
    torch.save(
        {
            "architecture": "densenet121",
            "uncertainty_policy": "U-Ignore",
            "pos_weight_mode": "none",
            "epoch": epoch,
            "best_epoch": epoch,
            "best_dev_loss": dev_loss,
            "epochs_without_improvement": 0,
            "early_stopped": False,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_state": model.state_dict(),
        },
        res_path,
    )
    return pt_path, res_path


def test_prepare_extension_preserves_exp_a_and_never_clobbers_resumed_epochs(tmp_path: Path) -> None:
    src_dir = tmp_path / "exp_a_full"
    tgt_dir = tmp_path / "exp_a_8ep"

    src_pt, src_res = _write_fake_checkpoint_pair(
        src_dir,
        "densenet121_full_unweighted.pt",
        "densenet121_full_unweighted.resume.pt",
        epoch=4,
        dev_loss=0.274511,
    )
    src_pt_sha = hashlib.sha256(src_pt.read_bytes()).hexdigest()
    src_res_sha = hashlib.sha256(src_res.read_bytes()).hexdigest()

    tgt_pt = tgt_dir / "densenet121_full_8ep.pt"
    tgt_res = tgt_dir / "densenet121_full_8ep.resume.pt"

    first_summary = prepare_and_verify_extension(
        source_pt=src_pt,
        source_resume=src_res,
        target_pt=tgt_pt,
        target_resume=tgt_res,
        target_epochs=8,
        min_epoch=4,
    )
    assert first_summary["action"] == "initialized_from_epoch_4"
    assert first_summary["completed_epoch"] == 4
    assert first_summary["next_epoch"] == 5
    assert first_summary["will_run_epochs"] == [5, 6, 7, 8]
    assert hashlib.sha256(src_pt.read_bytes()).hexdigest() == src_pt_sha
    assert hashlib.sha256(src_res.read_bytes()).hexdigest() == src_res_sha

    # Simulate target extension progressing to Epoch 6
    _write_fake_checkpoint_pair(
        tgt_dir,
        "densenet121_full_8ep.pt",
        "densenet121_full_8ep.resume.pt",
        epoch=6,
        dev_loss=0.269000,
    )
    tgt_res_epoch6_sha = hashlib.sha256(tgt_res.read_bytes()).hexdigest()

    second_summary = prepare_and_verify_extension(
        source_pt=src_pt,
        source_resume=src_res,
        target_pt=tgt_pt,
        target_resume=tgt_res,
        target_epochs=8,
        min_epoch=4,
    )
    assert second_summary["action"] == "resuming_existing_extension_checkpoints"
    assert second_summary["completed_epoch"] == 6
    assert second_summary["next_epoch"] == 7
    assert second_summary["will_run_epochs"] == [7, 8]
    assert hashlib.sha256(tgt_res.read_bytes()).hexdigest() == tgt_res_epoch6_sha


def test_prepare_extension_blocks_partial_target_and_low_epoch(tmp_path: Path) -> None:
    src_dir = tmp_path / "exp_a_full"
    tgt_dir = tmp_path / "exp_a_8ep"

    src_pt, src_res = _write_fake_checkpoint_pair(
        src_dir,
        "densenet121_full_unweighted.pt",
        "densenet121_full_unweighted.resume.pt",
        epoch=4,
        dev_loss=0.274511,
    )
    tgt_dir.mkdir(parents=True, exist_ok=True)
    partial_pt = tgt_dir / "densenet121_full_8ep.pt"
    partial_pt.write_bytes(src_pt.read_bytes())

    with pytest.raises(FileExistsError, match="Inconsistent extension checkpoint state"):
        prepare_and_verify_extension(
            source_pt=src_pt,
            source_resume=src_res,
            target_pt=partial_pt,
            target_resume=tgt_dir / "densenet121_full_8ep.resume.pt",
        )

    low_dir = tmp_path / "low_epoch"
    _write_fake_checkpoint_pair(
        low_dir,
        "densenet121_full_8ep.pt",
        "densenet121_full_8ep.resume.pt",
        epoch=2,
        dev_loss=0.2811,
    )
    with pytest.raises(ValueError, match="epoch=2, expected >= 4"):
        prepare_and_verify_extension(
            source_pt=src_pt,
            source_resume=src_res,
            target_pt=low_dir / "densenet121_full_8ep.pt",
            target_resume=low_dir / "densenet121_full_8ep.resume.pt",
        )

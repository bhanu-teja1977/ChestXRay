"""End-to-end smoke tests for the upgraded CheXpert training pipeline."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import torch
from app.ml.constants import CHEXPERT_LABELS, IMAGENET_MEAN, IMAGENET_STD, INPUT_IMAGE_SIZE
from ml.train import build_arg_parser, run_training
from tests.fixtures.synthetic_images import make_synthetic_png_bytes


def _write_manifest(csv_path: Path, image_paths: list[Path], rows_vals: list[list[int]]) -> None:
    fieldnames = ["image_path", *CHEXPERT_LABELS]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for img_path, vals in zip(image_paths, rows_vals, strict=True):
            row = {"image_path": str(img_path)}
            for lbl, val in zip(CHEXPERT_LABELS, vals, strict=True):
                row[lbl] = str(val)
            writer.writerow(row)


def test_training_smoke_run_u_ignore_saves_verified_checkpoint_and_artifacts(tmp_path: Path) -> None:
    imgs_dir = tmp_path / "imgs"
    imgs_dir.mkdir(parents=True, exist_ok=True)
    train_imgs = []
    dev_imgs = []
    for i in range(4):
        p = imgs_dir / f"train_{i}.png"
        p.write_bytes(make_synthetic_png_bytes(160, 120))
        train_imgs.append(p)
    for i in range(2):
        p = imgs_dir / f"dev_{i}.png"
        p.write_bytes(make_synthetic_png_bytes(120, 160))
        dev_imgs.append(p)

    # Mix 1, 0, and -1 uncertain labels
    train_vals = [
        [1, 0, -1, 1, 0, 0, -1, 0, 1, 0, 1, 0, 0, 1],
        [0, 1, 1, 0, 0, 1, 0, -1, 0, 1, 0, 0, 0, 0],
        [-1, 0, 0, 1, 1, 0, 1, 0, -1, 0, 1, 0, 1, 0],
        [0, -1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1],
    ]
    dev_vals = [
        [1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1],
        [0, 1, 0, 1, 0, 0, 1, -1, 0, 1, 0, 0, 0, 0],
    ]

    train_csv = tmp_path / "train.csv"
    dev_csv = tmp_path / "dev.csv"
    _write_manifest(train_csv, train_imgs, train_vals)
    _write_manifest(dev_csv, dev_imgs, dev_vals)

    out_ckpt = tmp_path / "artifacts" / "models" / "densenet121_chexpert_best.pt"
    artifacts_dir = tmp_path / "artifacts"

    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--model",
            "densenet121",
            "--train-csv",
            str(train_csv),
            "--val-csv",
            str(dev_csv),
            "--output",
            str(out_ckpt),
            "--artifacts-dir",
            str(artifacts_dir),
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--device",
            "cpu",
            "--uncertainty-policy",
            "U-Ignore",
            "--seed",
            "42",
        ]
    )
    summary = run_training(args)
    assert out_ckpt.is_file()
    assert summary["epochs_completed"] == 1
    assert (artifacts_dir / "reports" / "training_history.csv").is_file()
    assert (artifacts_dir / "plots" / "training_validation_loss.png").is_file()
    assert (artifacts_dir / "plots" / "learning_rate_curve.png").is_file()

    payload = torch.load(out_ckpt, map_location="cpu", weights_only=False)
    assert payload["architecture"] == "densenet121"
    assert payload["trained_for_cxr"] is True
    assert payload["labels"] == CHEXPERT_LABELS
    assert payload["uncertainty_policy"] == "U-Ignore"
    assert payload["input_size"] == list(INPUT_IMAGE_SIZE)
    assert payload["normalization_mean"] == list(IMAGENET_MEAN)
    assert payload["normalization_std"] == list(IMAGENET_STD)
    assert set(payload["thresholds"].keys()) == set(CHEXPERT_LABELS)

    # Overwrite protection without --overwrite must raise FileExistsError
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_training(args)

    # Disconnected-session resume: extend to 2 epochs with --resume and verify epoch 2 continues cleanly
    resume_ckpt = tmp_path / "artifacts" / "models" / "densenet121_chexpert_best.pt.resume.pt"
    assert resume_ckpt.is_file()
    resumed_args = parser.parse_args(
        [
            "--model",
            "densenet121",
            "--train-csv",
            str(train_csv),
            "--val-csv",
            str(dev_csv),
            "--output",
            str(out_ckpt),
            "--resume-checkpoint",
            str(resume_ckpt),
            "--artifacts-dir",
            str(artifacts_dir),
            "--epochs",
            "2",
            "--batch-size",
            "2",
            "--device",
            "cpu",
            "--uncertainty-policy",
            "U-Ignore",
            "--seed",
            "42",
            "--resume",
        ]
    )
    resumed_summary = run_training(resumed_args)
    assert resumed_summary["epochs_completed"] == 2
    with (artifacts_dir / "reports" / "training_history.csv").open("r", encoding="utf-8") as handle:
        history_rows = list(csv.DictReader(handle))
    assert [int(r["epoch"]) for r in history_rows] == [1, 2]

    # Verify resume payload persists RNG/optimizer/scheduler state and rejects mismatched weighting mode
    resume_payload = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
    assert "rng_state" in resume_payload
    assert "optimizer_state_dict" in resume_payload
    assert "scheduler_state_dict" in resume_payload
    mismatch_args = parser.parse_args(
        [
            "--model",
            "densenet121",
            "--train-csv",
            str(train_csv),
            "--val-csv",
            str(dev_csv),
            "--output",
            str(out_ckpt),
            "--resume-checkpoint",
            str(resume_ckpt),
            "--pos-weight-mode",
            "sqrt_balanced",
            "--epochs",
            "3",
            "--device",
            "cpu",
            "--resume",
        ]
    )
    with pytest.raises(ValueError, match="pos_weight_mode mismatch"):
        run_training(mismatch_args)

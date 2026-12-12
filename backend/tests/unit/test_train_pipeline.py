"""End-to-end smoke tests for the upgraded CheXpert training pipeline."""

from __future__ import annotations

import csv
import os
import pickle
import zipfile
from pathlib import Path

import pytest
import torch
from app.ml.constants import CHEXPERT_LABELS, IMAGENET_MEAN, IMAGENET_STD, INPUT_IMAGE_SIZE
from app.ml.preprocessing import build_inference_transform
from ml.train import CXRManifestDataset, build_arg_parser, run_training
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


def test_swin_training_smoke_resume_telemetry_and_mismatch_rejection(tmp_path: Path) -> None:
    imgs_dir = tmp_path / "swin_imgs"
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

    train_vals = [
        [1, 0, -1, 1, 0, 0, -1, 0, 1, 0, 1, 0, 0, 1],
        [0, 1, 1, 0, 0, 1, 0, -1, 0, 1, 0, 0, 0, 0],
        [-1, 0, 0, 1, 1, 0, 1, 0, -1, 0, 1, 0, 1, 0],
        [1, -1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1],
    ]
    dev_vals = [
        [1, 0, 1, 0, -1, 1, 0, 0, 1, 0, 1, 0, 0, 1],
        [0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0],
    ]
    train_csv = tmp_path / "train.csv"
    dev_csv = tmp_path / "dev.csv"
    _write_manifest(train_csv, train_imgs, train_vals)
    _write_manifest(dev_csv, dev_imgs, dev_vals)

    out_ckpt = tmp_path / "exp_swin" / "swin_t_test.pt"
    resume_ckpt = tmp_path / "exp_swin" / "swin_t_test.resume.pt"
    artifacts_dir = tmp_path / "exp_swin" / "artifacts"

    parser = build_arg_parser()
    epoch1_args = parser.parse_args(
        [
            "--model",
            "swin_t",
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
            "--version",
            "1.0.0-swin-smoke",
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--lr",
            "5e-5",
            "--weight-decay",
            "1e-4",
            "--grad-clip",
            "1.0",
            "--device",
            "cpu",
            "--uncertainty-policy",
            "U-Ignore",
            "--pos-weight-mode",
            "none",
            "--seed",
            "42",
        ]
    )
    summary1 = run_training(epoch1_args)
    assert out_ckpt.is_file()
    assert resume_ckpt.is_file()
    assert summary1["architecture"] == "swin_t"
    assert summary1["model_version"] == "swin_t-cxr-v1.0.0-swin-smoke"
    assert summary1["total_parameters"] > 20_000_000
    assert summary1["trainable_parameters"] == summary1["total_parameters"]
    assert summary1["peak_cuda_memory_mb"] is None
    assert summary1["best_epoch"] == 1
    assert summary1["epochs_completed"] == 1

    payload = torch.load(out_ckpt, map_location="cpu", weights_only=False)
    assert payload["architecture"] == "swin_t"
    assert payload["labels"] == CHEXPERT_LABELS
    assert payload["total_parameters"] == summary1["total_parameters"]
    assert payload["trainable_parameters"] == summary1["trainable_parameters"]

    # Simulate legacy resume file lacking peak_cuda_memory_mb & history column to ensure backward compatibility
    raw_resume = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
    raw_resume.pop("peak_cuda_memory_mb", None)
    if raw_resume.get("history"):
        raw_resume["history"][0].pop("peak_cuda_memory_mb", None)
    torch.save(raw_resume, resume_ckpt)

    epoch2_args = parser.parse_args(
        [
            "--model",
            "swin_t",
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
            "--version",
            "1.0.0-swin-smoke",
            "--epochs",
            "2",
            "--batch-size",
            "2",
            "--lr",
            "5e-5",
            "--weight-decay",
            "1e-4",
            "--grad-clip",
            "1.0",
            "--device",
            "cpu",
            "--uncertainty-policy",
            "U-Ignore",
            "--pos-weight-mode",
            "none",
            "--seed",
            "42",
            "--resume",
        ]
    )
    summary2 = run_training(epoch2_args)
    assert summary2["epochs_completed"] == 2

    with (artifacts_dir / "reports" / "training_history.csv").open("r", encoding="utf-8") as handle:
        history_rows = list(csv.DictReader(handle))
    assert [int(r["epoch"]) for r in history_rows] == [1, 2]
    assert "peak_cuda_memory_mb" in history_rows[0]

    resumed_payload = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
    assert resumed_payload["architecture"] == "swin_t"
    assert "rng_state" in resumed_payload
    assert "optimizer_state_dict" in resumed_payload
    assert "scheduler_state_dict" in resumed_payload
    assert resumed_payload["epoch"] == 2

    # Architecture mismatch when resuming must be rejected loudly
    wrong_arch_args = parser.parse_args(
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
            "--epochs",
            "3",
            "--device",
            "cpu",
            "--resume",
        ]
    )
    with pytest.raises(ValueError, match="Resume architecture mismatch"):
        run_training(wrong_arch_args)


def test_zip_backed_dataset_worker_safe_handles_and_training_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    zip_path = tmp_path / "chexpert_test.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for i in range(2):
            zf.writestr(
                f"CheXpert-v1.0-small/train/p{i}/study1/view1_frontal.png",
                make_synthetic_png_bytes(160, 140),
            )
            # AppleDouble macOS metadata file must be ignored cleanly
            zf.writestr(
                f"CheXpert-v1.0-small/train/p{i}/study1/._view1_frontal.png",
                b"appledouble-junk",
            )
            zf.writestr(
                f"CheXpert-v1.0-small/valid/p{i}/study1/view1_frontal.png",
                make_synthetic_png_bytes(150, 150),
            )

    train_csv = tmp_path / "train.csv"
    dev_csv = tmp_path / "dev.csv"
    train_rows = [
        [1, 0, -1, 1, 0, 0, -1, 0, 1, 0, 1, 0, 0, 1],
        [0, 1, 1, 0, 0, 1, 0, -1, 0, 1, 0, 0, 0, 0],
    ]
    dev_rows = [
        [1, 0, 1, 0, -1, 1, 0, 0, 1, 0, 1, 0, 0, 1],
        [0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0],
    ]
    _write_manifest(
        train_csv,
        [Path(f"train/p{i}/study1/view1_frontal.png") for i in range(2)],
        train_rows,
    )
    _write_manifest(
        dev_csv,
        [Path(f"valid/p{i}/study1/view1_frontal.png") for i in range(2)],
        dev_rows,
    )

    ds = CXRManifestDataset(
        train_csv,
        build_inference_transform(input_size=INPUT_IMAGE_SIZE),
        labels=CHEXPERT_LABELS,
        dataset_zip=zip_path,
    )
    try:
        tensor0, target0 = ds[0]
        assert tensor0.shape == (3, 224, 224)
        assert target0.shape == (len(CHEXPERT_LABELS),)

        # Pickling (as done by spawn DataLoader workers) must strip open ZipFile handles
        pickled = pickle.loads(pickle.dumps(ds))
        assert pickled._zip_handle is None
        assert pickled._zip_pid is None
        pickled.close()

        # Process PID change (forked DataLoader workers) must open a fresh process-local handle
        first_handle = ds._get_zip_handle()
        monkeypatch.setattr(os, "getpid", lambda: 999999)
        worker_handle = ds._get_zip_handle()
        assert worker_handle is not first_handle
        assert ds._zip_pid == 999999
        monkeypatch.undo()
    finally:
        ds.close()

    # End-to-end training via --dataset-zip CLI flag
    out_ckpt = tmp_path / "zip_swin.pt"
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--model",
            "swin_t",
            "--train-csv",
            str(train_csv),
            "--val-csv",
            str(dev_csv),
            "--dataset-zip",
            str(zip_path),
            "--output",
            str(out_ckpt),
            "--version",
            "1.0.0-zip-smoke",
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--device",
            "cpu",
            "--seed",
            "42",
        ]
    )
    summary = run_training(args)
    assert out_ckpt.is_file()
    assert summary["architecture"] == "swin_t"
    assert summary["epochs_completed"] == 1

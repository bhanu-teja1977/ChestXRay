"""Unit tests for the generalized checkpoint evaluation CLI (`scripts/evaluate_checkpoint.py`)."""

from __future__ import annotations

import csv
import importlib.util
import zipfile
from pathlib import Path
from types import ModuleType

import pytest
import torch
from app.core.config import PROJECT_ROOT
from app.ml.constants import CHEXPERT_LABELS
from app.ml.models import DenseNet121CXR, SwinTransformerCXR
from tests.fixtures.synthetic_images import make_synthetic_png_bytes


def _load_eval_module() -> ModuleType:
    script_path = PROJECT_ROOT / "scripts" / "evaluate_checkpoint.py"
    spec = importlib.util.spec_from_file_location("evaluate_checkpoint", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def _save_synthetic_checkpoint(path: Path, architecture: str) -> None:
    if architecture == "densenet121":
        model = DenseNet121CXR(num_classes=len(CHEXPERT_LABELS), use_imagenet_init=False)
    else:
        model = SwinTransformerCXR(num_classes=len(CHEXPERT_LABELS), use_imagenet_init=False)

    torch.save(
        {
            "architecture": architecture,
            "model_version": f"{architecture}-cxr-eval-test",
            "trained_for_cxr": True,
            "training_dataset": "CheXpert-v1.0-small",
            "labels": CHEXPERT_LABELS,
            "thresholds": {lbl: 0.5 for lbl in CHEXPERT_LABELS},
            "uncertainty_policy": "U-Ignore",
            "pos_weight_mode": "none",
            "best_epoch": 1,
            "best_dev_loss": 0.5,
            "state_dict": model.state_dict(),
        },
        path,
    )


@pytest.mark.parametrize("architecture", ["densenet121", "swin_t"])
def test_evaluate_checkpoint_supports_densenet_and_swin_cpu_fp32(
    tmp_path: Path,
    architecture: str,
) -> None:
    eval_mod = _load_eval_module()

    imgs_dir = tmp_path / "imgs"
    imgs_dir.mkdir(parents=True, exist_ok=True)
    dev_imgs = []
    official_imgs = []
    for i in range(4):
        p = imgs_dir / f"dev_{i}.png"
        p.write_bytes(make_synthetic_png_bytes(160, 140))
        dev_imgs.append(p)
        q = imgs_dir / f"off_{i}.png"
        q.write_bytes(make_synthetic_png_bytes(150, 150))
        official_imgs.append(q)

    rows = [
        [1, 0, -1, 1, 0, 0, -1, 0, 1, 0, 1, 0, 0, 1],
        [0, 1, 1, 0, 0, 1, 0, -1, 0, 1, 0, 0, 0, 0],
        [1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0],
        [0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1],
    ]
    dev_csv = tmp_path / "dev.csv"
    official_csv = tmp_path / "official.csv"
    _write_manifest(dev_csv, dev_imgs, rows)
    _write_manifest(official_csv, official_imgs, rows)

    ckpt_path = tmp_path / f"{architecture}.pt"
    _save_synthetic_checkpoint(ckpt_path, architecture)

    out_dir = tmp_path / f"out_{architecture}"
    parser = eval_mod.build_arg_parser()
    args = parser.parse_args(
        [
            "--model",
            architecture,
            "--checkpoint",
            str(ckpt_path),
            "--dev-csv",
            str(dev_csv),
            "--official-valid-csv",
            str(official_csv),
            "--device",
            "cpu",
            "--batch-size",
            "2",
            "--output-dir",
            str(out_dir),
        ]
    )
    report = eval_mod.run_evaluation(args)

    assert report["architecture"] == architecture
    assert report["precision"] == "fp32"
    assert report["thresholds_source"] == "checkpoint"
    assert report["total_parameters"] > 6_000_000
    assert "dev" in report["splits"]
    assert "official_valid" in report["splits"]
    for split_key in ("dev", "official_valid"):
        split = report["splits"][split_key]
        overall = split["overall"]
        assert overall["macro_roc_auc"] is not None
        assert overall["micro_roc_auc"] is not None
        assert overall["weighted_roc_auc"] is not None
        assert overall["macro_f1"] is not None
        assert overall["micro_f1"] is not None
        assert overall["weighted_f1"] is not None
        assert overall["hamming_loss_known"] >= 0.0
        assert overall["exact_match_ratio_known_labels"] >= 0.0
        assert split["single_sample_latency_ms"] > 0.0
        assert len(split["per_class"]) == len(CHEXPERT_LABELS)

    assert (out_dir / f"{architecture}_overall_metrics.json").is_file()
    assert (out_dir / f"{architecture}_dev_per_class_metrics.csv").is_file()
    assert (out_dir / f"{architecture}_official_valid_per_class_metrics.csv").is_file()


def test_evaluate_checkpoint_rejects_mismatch_and_official_valid_tuning(tmp_path: Path) -> None:
    eval_mod = _load_eval_module()

    img = tmp_path / "sample.png"
    img.write_bytes(make_synthetic_png_bytes(128, 128))
    manifest = tmp_path / "valid.csv"
    _write_manifest(manifest, [img], [[1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]])

    dense_ckpt = tmp_path / "dense.pt"
    _save_synthetic_checkpoint(dense_ckpt, "densenet121")

    parser = eval_mod.build_arg_parser()
    mismatch_args = parser.parse_args(
        [
            "--model",
            "swin_t",
            "--checkpoint",
            str(dense_ckpt),
            "--official-valid-csv",
            str(manifest),
            "--device",
            "cpu",
        ]
    )
    with pytest.raises(ValueError, match="Checkpoint architecture mismatch"):
        eval_mod.run_evaluation(mismatch_args)

    # Guard must refuse threshold tuning on non-dev split
    model, _, thresholds, labels = eval_mod.load_and_validate_checkpoint(
        dense_ckpt, expected_architecture="densenet121", device=torch.device("cpu")
    )
    with pytest.raises(ValueError, match="Threshold tuning is restricted"):
        eval_mod._evaluate_split(
            split_name="official_valid",
            manifest_path=manifest,
            model=model,
            labels=labels,
            thresholds=thresholds,
            dataset_root=None,
            device=torch.device("cpu"),
            batch_size=1,
            num_workers=0,
            max_samples=None,
            tune_thresholds=True,
        )


def test_evaluate_checkpoint_supports_dataset_zip(tmp_path: Path) -> None:
    eval_mod = _load_eval_module()

    zip_path = tmp_path / "eval_bundle.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for i in range(2):
            zf.writestr(
                f"CheXpert-v1.0-small/valid/p{i}/view1.png",
                make_synthetic_png_bytes(140, 140),
            )

    manifest = tmp_path / "official.csv"
    _write_manifest(
        manifest,
        [Path(f"valid/p{i}/view1.png") for i in range(2)],
        [
            [1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1],
            [0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 0],
        ],
    )
    swin_ckpt = tmp_path / "swin_zip.pt"
    _save_synthetic_checkpoint(swin_ckpt, "swin_t")
    out_dir = tmp_path / "zip_eval_out"

    parser = eval_mod.build_arg_parser()
    args = parser.parse_args(
        [
            "--model",
            "swin_t",
            "--checkpoint",
            str(swin_ckpt),
            "--official-valid-csv",
            str(manifest),
            "--dataset-zip",
            str(zip_path),
            "--device",
            "cpu",
            "--batch-size",
            "2",
            "--output-dir",
            str(out_dir),
        ]
    )
    report = eval_mod.run_evaluation(args)
    assert report["splits"]["official_valid"]["num_samples"] == 2
    assert (out_dir / "swin_t_overall_metrics.json").is_file()

"""Generalized CPU/GPU evaluation CLI for CheXpert DenseNet-121 and Swin-T checkpoints.

Supports reproducible FP32 CPU evaluation (default `--device cpu`) across both
development (`chexpert_dev_clean.csv`) and untouched official validation
(`chexpert_official_valid_clean.csv`) manifests. Uses checkpoint-stored dev-tuned
thresholds by default and never tunes thresholds on official validation data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, hamming_loss
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ml.constants import CHEXPERT_LABELS, INPUT_IMAGE_SIZE  # noqa: E402
from app.ml.evaluation import (  # noqa: E402
    evaluate_multilabel_predictions,
    measure_inference_latency_ms,
    tune_thresholds_on_validation,
)
from app.ml.models import DenseNet121CXR, SwinTransformerCXR  # noqa: E402
from app.ml.preprocessing import build_inference_transform  # noqa: E402
from ml.evaluate import _predict_dataset  # noqa: E402
from ml.train import CXRManifestDataset, resolve_device  # noqa: E402

SUPPORTED_ARCHITECTURES = ("densenet121", "swin_t")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def build_model_for_eval(architecture: str, num_classes: int) -> torch.nn.Module:
    """Instantiate an uninitialized backbone matching `architecture` for strict checkpoint load."""
    if architecture == "densenet121":
        return DenseNet121CXR(num_classes=num_classes, use_imagenet_init=False)
    if architecture == "swin_t":
        return SwinTransformerCXR(num_classes=num_classes, use_imagenet_init=False)
    raise ValueError(f"Unsupported architecture: {architecture!r}. Expected one of {SUPPORTED_ARCHITECTURES}.")


def load_and_validate_checkpoint(
    checkpoint_path: Path,
    expected_architecture: str,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any], dict[str, float], list[str]]:
    """Load a checkpoint strictly, validating architecture, canonical labels, and thresholds."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint payload must be a mapping, got {type(payload).__name__}.")

    ckpt_arch = payload.get("architecture")
    if ckpt_arch != expected_architecture:
        raise ValueError(
            f"Checkpoint architecture mismatch: expected {expected_architecture!r}, found {ckpt_arch!r}."
        )

    raw_labels = payload.get("labels")
    if not isinstance(raw_labels, list) or list(raw_labels) != CHEXPERT_LABELS:
        raise ValueError("Checkpoint labels do not match canonical CHEXPERT_LABELS ordering.")
    labels = list(raw_labels)

    raw_thresholds = payload.get("thresholds")
    if not isinstance(raw_thresholds, dict):
        raise ValueError("Checkpoint payload missing valid 'thresholds' mapping.")

    thresholds: dict[str, float] = {}
    for label in labels:
        if label not in raw_thresholds:
            raise ValueError(f"Checkpoint thresholds missing label {label!r}.")
        val = float(raw_thresholds[label])
        if not np.isfinite(val):
            raise ValueError(f"Checkpoint threshold for {label!r} is non-finite: {val!r}.")
        thresholds[label] = val

    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint payload missing valid 'state_dict'.")

    model = build_model_for_eval(expected_architecture, num_classes=len(labels))
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model, payload, thresholds, labels


def compute_extended_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: dict[str, float],
    labels: list[str],
    latencies_ms: list[float] | None = None,
) -> dict[str, Any]:
    """Reuse `evaluate_multilabel_predictions` and add weighted/subset multi-label summaries."""
    base = evaluate_multilabel_predictions(
        y_true=y_true,
        y_prob=y_prob,
        thresholds=thresholds,
        labels=labels,
        inference_times_ms=latencies_ms,
    )

    per_class = base["per_class"]
    total_tp = sum(int(row["confusion_matrix"]["tp"]) for row in per_class)
    total_fp = sum(int(row["confusion_matrix"]["fp"]) for row in per_class)
    total_tn = sum(int(row["confusion_matrix"]["tn"]) for row in per_class)
    total_fn = sum(int(row["confusion_matrix"]["fn"]) for row in per_class)
    total_known_labels = total_tp + total_fp + total_tn + total_fn
    total_uncertain_labels = int((y_true == -1).sum())

    pos_supports: list[int] = []
    for row in per_class:
        cm = row["confusion_matrix"]
        known_n = int(row["support_positive"]) + int(row["support_negative"])
        row["accuracy"] = float((cm["tp"] + cm["tn"]) / known_n) if known_n > 0 else 0.0
        row["prevalence_known"] = float(row["support_positive"] / known_n) if known_n > 0 else 0.0
        pos_supports.append(int(row["support_positive"]))

    valid_roc_pairs = [
        (float(row["auroc"]), float(row["support_positive"]), float(row["support_positive"] + row["support_negative"]))
        for row in per_class
        if row["auroc"] is not None
    ]
    pos_weight_sum_roc = sum(pos for _, pos, _ in valid_roc_pairs)
    weighted_roc_auc = (
        float(sum(auc * pos for auc, pos, _ in valid_roc_pairs) / pos_weight_sum_roc)
        if pos_weight_sum_roc > 0
        else None
    )
    known_weight_sum_roc = sum(known for _, _, known in valid_roc_pairs)
    weighted_roc_auc_by_known = (
        float(sum(auc * known for auc, _, known in valid_roc_pairs) / known_weight_sum_roc)
        if known_weight_sum_roc > 0
        else None
    )

    pos_weight_sum_all = sum(pos_supports)
    weighted_f1 = (
        float(sum(float(row["f1_score"]) * int(row["support_positive"]) for row in per_class) / pos_weight_sum_all)
        if pos_weight_sum_all > 0
        else 0.0
    )

    label_wise_accuracy = (
        float((total_tp + total_tn) / total_known_labels) if total_known_labels > 0 else 0.0
    )
    hamming_loss_known = (
        float((total_fp + total_fn) / total_known_labels) if total_known_labels > 0 else 0.0
    )

    thr_vec = np.asarray([float(thresholds[lbl]) for lbl in labels], dtype=np.float32)
    y_pred = (y_prob >= thr_vec[None, :]).astype(int)
    known_mask = y_true != -1
    exact_match_known = float(((y_pred == y_true) | (~known_mask)).all(axis=1).mean())

    complete_rows_mask = known_mask.all(axis=1)
    complete_rows_count = int(complete_rows_mask.sum())
    exact_match_strict: float | None = None
    hamming_loss_strict_complete_rows: float | None = None
    if complete_rows_count > 0:
        yt_complete = y_true[complete_rows_mask].astype(int)
        yp_complete = y_pred[complete_rows_mask].astype(int)
        exact_match_strict = float(accuracy_score(yt_complete, yp_complete))
        hamming_loss_strict_complete_rows = float(hamming_loss(yt_complete, yp_complete))

    unavailable_roc_classes = [row["disease_label"] for row in per_class if row["auroc"] is None]
    macro_ap_values = [
        float(row["average_precision"]) for row in per_class if row["average_precision"] is not None
    ]

    return {
        "num_samples": base["num_samples"],
        "num_classes": base["num_classes"],
        "total_known_labels": int(total_known_labels),
        "total_uncertain_labels": int(total_uncertain_labels),
        "complete_known_rows": complete_rows_count,
        "unavailable_roc_classes": unavailable_roc_classes,
        "overall": {
            "macro_roc_auc": base["macro_averages"]["auroc"],
            "micro_roc_auc": base["micro_averages"]["auroc"],
            "weighted_roc_auc": weighted_roc_auc,
            "weighted_roc_auc_by_known_support": weighted_roc_auc_by_known,
            "macro_average_precision": float(np.mean(macro_ap_values)) if macro_ap_values else None,
            "macro_f1": base["macro_averages"]["f1_score"],
            "micro_f1": base["micro_averages"]["f1_score"],
            "weighted_f1": weighted_f1,
            "macro_precision": base["macro_averages"]["precision"],
            "micro_precision": base["micro_averages"]["precision"],
            "macro_sensitivity": base["macro_averages"]["recall_sensitivity"],
            "micro_sensitivity": base["micro_averages"]["recall_sensitivity"],
            "macro_specificity": base["macro_averages"]["specificity"],
            "label_wise_binary_accuracy": label_wise_accuracy,
            "hamming_loss_known": hamming_loss_known,
            "hamming_loss_strict_complete_rows": hamming_loss_strict_complete_rows,
            "exact_match_ratio_known_labels": exact_match_known,
            "exact_match_ratio_strict_complete_rows": exact_match_strict,
        },
        "inference_latency_ms": base["inference_latency"],
        "per_class": per_class,
    }


def _strip_curves(metrics_dict: dict[str, Any]) -> dict[str, Any]:
    out = dict(metrics_dict)
    out["per_class"] = [
        {k: v for k, v in row.items() if k not in {"roc_curve", "pr_curve"}}
        for row in metrics_dict["per_class"]
    ]
    return out


def _write_per_class_csv(per_class: list[dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "disease_label",
        "auroc",
        "average_precision",
        "threshold",
        "precision",
        "recall_sensitivity",
        "specificity",
        "f1_score",
        "accuracy",
        "support_positive",
        "support_negative",
        "support_uncertain",
        "prevalence_known",
        "tp",
        "fp",
        "tn",
        "fn",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_class:
            cm = row["confusion_matrix"]
            writer.writerow(
                {
                    "disease_label": row["disease_label"],
                    "auroc": f"{row['auroc']:.6f}" if row["auroc"] is not None else "N/A",
                    "average_precision": (
                        f"{row['average_precision']:.6f}"
                        if row["average_precision"] is not None
                        else "N/A"
                    ),
                    "threshold": f"{row['threshold']:.4f}",
                    "precision": f"{row['precision']:.6f}",
                    "recall_sensitivity": f"{row['recall_sensitivity']:.6f}",
                    "specificity": f"{row['specificity']:.6f}",
                    "f1_score": f"{row['f1_score']:.6f}",
                    "accuracy": f"{row['accuracy']:.6f}",
                    "support_positive": row["support_positive"],
                    "support_negative": row["support_negative"],
                    "support_uncertain": row["support_uncertain"],
                    "prevalence_known": f"{row['prevalence_known']:.6f}",
                    "tp": cm["tp"],
                    "fp": cm["fp"],
                    "tn": cm["tn"],
                    "fn": cm["fn"],
                }
            )


def _evaluate_split(
    *,
    split_name: str,
    manifest_path: Path,
    model: torch.nn.Module,
    labels: list[str],
    thresholds: dict[str, float],
    dataset_root: Path | None,
    dataset_zip: Path | None = None,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_samples: int | None,
    tune_thresholds: bool = False,
) -> tuple[dict[str, Any], dict[str, float]]:
    if tune_thresholds and split_name != "dev":
        raise ValueError(
            f"Threshold tuning is restricted to the 'dev' split; refused on split={split_name!r}."
        )

    dataset = CXRManifestDataset(
        manifest_path,
        build_inference_transform(input_size=INPUT_IMAGE_SIZE),
        labels=labels,
        dataset_root=dataset_root,
        dataset_zip=dataset_zip,
        max_samples=max_samples,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    try:
        y_true, y_prob, latencies_ms = _predict_dataset(model, loader, device)

        active_thresholds = dict(thresholds)
        if tune_thresholds:
            active_thresholds = tune_thresholds_on_validation(y_true, y_prob, labels=labels)

        single_sample_latency_ms: float | None = None
        if len(dataset) > 0:
            sample_tensor, _ = dataset[0]
            batch_one = sample_tensor.unsqueeze(0).to(device)
            with torch.no_grad():
                _ = model(batch_one)
            _, single_sample_latency_ms = measure_inference_latency_ms(model, batch_one)
    finally:
        dataset.close()

    metrics = compute_extended_metrics(
        y_true=y_true,
        y_prob=y_prob,
        thresholds=active_thresholds,
        labels=labels,
        latencies_ms=latencies_ms,
    )
    compact = _strip_curves(metrics)
    compact["manifest_path"] = str(manifest_path)
    compact["thresholds_used"] = {lbl: round(float(active_thresholds[lbl]), 4) for lbl in labels}
    compact["single_sample_latency_ms"] = (
        round(single_sample_latency_ms, 3) if single_sample_latency_ms is not None else None
    )
    return compact, active_thresholds


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    if args.dev_csv is None and args.official_valid_csv is None and args.manifest is None:
        raise ValueError("Provide at least one manifest via --dev-csv, --official-valid-csv, or --manifest.")

    device = resolve_device(args.device)
    model, payload, ckpt_thresholds, labels = load_and_validate_checkpoint(
        args.checkpoint, expected_architecture=args.model, device=device
    )

    total_parameters = int(sum(p.numel() for p in model.parameters()))
    trainable_parameters = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    splits: dict[str, Any] = {}
    active_thresholds = dict(ckpt_thresholds)

    if args.dev_csv is not None:
        dev_summary, tuned = _evaluate_split(
            split_name="dev",
            manifest_path=args.dev_csv,
            model=model,
            labels=labels,
            thresholds=ckpt_thresholds,
            dataset_root=args.dataset_root,
            dataset_zip=args.dataset_zip,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_samples=args.max_samples,
            tune_thresholds=args.tune_thresholds_on_dev,
        )
        splits["dev"] = dev_summary
        if args.tune_thresholds_on_dev:
            active_thresholds = tuned

    if args.official_valid_csv is not None:
        official_summary, _ = _evaluate_split(
            split_name="official_valid",
            manifest_path=args.official_valid_csv,
            model=model,
            labels=labels,
            thresholds=active_thresholds,
            dataset_root=args.dataset_root,
            dataset_zip=args.dataset_zip,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_samples=args.max_samples,
            tune_thresholds=False,
        )
        splits["official_valid"] = official_summary

    if args.manifest is not None:
        custom_summary, _ = _evaluate_split(
            split_name=args.split_name,
            manifest_path=args.manifest,
            model=model,
            labels=labels,
            thresholds=active_thresholds,
            dataset_root=args.dataset_root,
            dataset_zip=args.dataset_zip,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_samples=args.max_samples,
            tune_thresholds=False,
        )
        splits[args.split_name] = custom_summary

    report: dict[str, Any] = {
        "architecture": args.model,
        "model_version": str(payload.get("model_version", f"{args.model}-unknown")),
        "checkpoint_path": str(args.checkpoint),
        "checkpoint_sha256": _sha256_file(args.checkpoint),
        "training_dataset": str(payload.get("training_dataset", "unknown")),
        "uncertainty_policy": str(payload.get("uncertainty_policy", "U-Ignore")),
        "pos_weight_mode": str(payload.get("pos_weight_mode", "none")),
        "best_epoch": payload.get("best_epoch"),
        "best_dev_loss": payload.get("best_dev_loss"),
        "training_duration_s": payload.get("training_duration_s"),
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "device": str(device),
        "precision": "fp32" if device.type == "cpu" else "amp_or_fp32",
        "thresholds_source": "retuned_on_dev" if args.tune_thresholds_on_dev and args.dev_csv else "checkpoint",
        "splits": splits,
    }

    output_dir: Path | None = args.output_dir
    if output_dir is None and args.output_json is None:
        output_dir = PROJECT_ROOT / "reports" / f"{args.model}_eval"

    json_path = args.output_json or (output_dir / f"{args.model}_overall_metrics.json" if output_dir else None)
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for split_key, split_data in splits.items():
        if args.output_csv is not None and len(splits) == 1:
            csv_path = args.output_csv
        elif args.output_csv is not None:
            csv_path = args.output_csv.with_name(f"{args.output_csv.stem}_{split_key}{args.output_csv.suffix}")
        elif output_dir is not None:
            csv_path = output_dir / f"{args.model}_{split_key}_per_class_metrics.csv"
        elif json_path is not None:
            csv_path = json_path.with_name(f"{json_path.stem}_{split_key}_per_class.csv")
        else:
            csv_path = None

        if csv_path is not None:
            _write_per_class_csv(split_data["per_class"], csv_path)

    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a DenseNet-121 or Swin-T CheXpert checkpoint cleanly on dev and/or official validation."
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=list(SUPPORTED_ARCHITECTURES),
        help="Checkpoint architecture ('densenet121' or 'swin_t'). Must match checkpoint metadata.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to trained .pt checkpoint.")
    parser.add_argument("--dev-csv", type=Path, default=None, help="Optional development manifest CSV.")
    parser.add_argument(
        "--official-valid-csv",
        type=Path,
        default=None,
        help="Optional held-out official validation manifest CSV (thresholds are NEVER tuned on this split).",
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Optional single manifest CSV.")
    parser.add_argument(
        "--split-name",
        type=str,
        default="eval",
        help="Split label used when passing --manifest (default: eval; never triggers threshold tuning).",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "CheXpert-v1.0-small",
        help="Dataset root folder containing CheXpert image directories.",
    )
    parser.add_argument(
        "--dataset-zip",
        type=Path,
        default=None,
        help="Optional .zip dataset archive to read images directly without extraction.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Execution device ('cpu' recommended for fair FP32 benchmark comparison, 'cuda', or 'auto').",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional sample cap per split for smoke testing.",
    )
    parser.add_argument(
        "--tune-thresholds-on-dev",
        action="store_true",
        help="Re-tune F1 thresholds strictly on --dev-csv instead of reusing checkpoint-stored thresholds.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for JSON and per-class CSV outputs.")
    parser.add_argument("--output-json", type=Path, default=None, help="Explicit output JSON metrics path.")
    parser.add_argument("--output-csv", type=Path, default=None, help="Explicit output per-class CSV path.")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    summary = run_evaluation(args)
    compact_stdout = {
        "architecture": summary["architecture"],
        "model_version": summary["model_version"],
        "device": summary["device"],
        "total_parameters": summary["total_parameters"],
        "splits": {
            name: {
                "num_samples": s["num_samples"],
                "overall": s["overall"],
                "single_sample_latency_ms": s["single_sample_latency_ms"],
                "inference_latency_ms": s["inference_latency_ms"],
            }
            for name, s in summary["splits"].items()
        },
    }
    print(json.dumps(compact_stdout, indent=2))


if __name__ == "__main__":
    main()

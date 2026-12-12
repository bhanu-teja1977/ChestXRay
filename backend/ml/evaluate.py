"""Evaluation CLI for trained DenseNet-121 and Swin-T Chest X-ray checkpoints.

Thresholds are tuned strictly on `--val-csv` (dev split) when supplied (or loaded from
checkpoint), and evaluated once on held-out `--test-csv` (official validation split).
Exports `evaluation_metrics.json`, `per_label_metrics.csv`, and ROC/PR/per-label plots.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ml.constants import CHEXPERT_LABELS  # noqa: E402
from app.ml.evaluation import evaluate_multilabel_predictions, tune_thresholds_on_validation  # noqa: E402
from app.ml.models import DenseNet121CXR, SwinTransformerCXR  # noqa: E402
from app.ml.preprocessing import build_inference_transform  # noqa: E402

from ml.train import CXRManifestDataset, resolve_device  # noqa: E402


def _predict_dataset(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    probs_all, targets_all, latencies = [], [], []
    use_amp = device.type == "cuda"
    model.eval()
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=use_amp)
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
            probs = torch.sigmoid(logits).float().cpu().numpy()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = elapsed_ms / max(1, images.size(0))
            latencies.extend([per_item_ms] * images.size(0))
            probs_all.append(probs)
            targets_all.append(targets.numpy())
    return np.vstack(targets_all), np.vstack(probs_all), latencies


def _save_per_label_csv(metrics: dict, csv_path: Path) -> None:
    fieldnames = [
        "disease_label",
        "threshold",
        "auroc",
        "average_precision",
        "precision",
        "recall_sensitivity",
        "specificity",
        "f1_score",
        "tp",
        "fp",
        "tn",
        "fn",
        "support_positive",
        "support_negative",
        "support_uncertain",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in metrics["per_class"]:
            cm = row["confusion_matrix"]
            writer.writerow(
                {
                    "disease_label": row["disease_label"],
                    "threshold": row["threshold"],
                    "auroc": "" if row["auroc"] is None else round(row["auroc"], 6),
                    "average_precision": (
                        "" if row["average_precision"] is None else round(row["average_precision"], 6)
                    ),
                    "precision": round(row["precision"], 6),
                    "recall_sensitivity": round(row["recall_sensitivity"], 6),
                    "specificity": round(row["specificity"], 6),
                    "f1_score": round(row["f1_score"], 6),
                    "tp": cm["tp"],
                    "fp": cm["fp"],
                    "tn": cm["tn"],
                    "fn": cm["fn"],
                    "support_positive": row["support_positive"],
                    "support_negative": row["support_negative"],
                    "support_uncertain": row.get("support_uncertain", 0),
                }
            )


def _save_curves_and_bars(metrics: dict, plots_dir: Path) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
    fig_pr, ax_pr = plt.subplots(figsize=(8, 6))
    for row in metrics["per_class"]:
        if row["roc_curve"]:
            ax_roc.plot(
                row["roc_curve"]["fpr"],
                row["roc_curve"]["tpr"],
                label=f"{row['disease_label']} (AUC={row['auroc']:.3f})",
            )
        if row["pr_curve"]:
            ax_pr.plot(
                row["pr_curve"]["recall"],
                row["pr_curve"]["precision"],
                label=f"{row['disease_label']} (AP={row['average_precision']:.3f})",
            )
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
    ax_roc.set_title("Multi-label ROC Curves")
    ax_roc.legend(fontsize=7, loc="lower right")
    fig_roc.tight_layout()
    fig_roc.savefig(plots_dir / "roc_curves.png", dpi=150)
    plt.close(fig_roc)

    ax_pr.set_xlabel("Recall (Sensitivity)")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Multi-label Precision-Recall Curves")
    ax_pr.legend(fontsize=7, loc="lower left")
    fig_pr.tight_layout()
    fig_pr.savefig(plots_dir / "pr_curves.png", dpi=150)
    plt.close(fig_pr)

    labels = [row["disease_label"] for row in metrics["per_class"]]
    aurocs = [row["auroc"] if row["auroc"] is not None else 0.0 for row in metrics["per_class"]]
    auroc_missing = [row["auroc"] is None for row in metrics["per_class"]]
    f1s = [row["f1_score"] for row in metrics["per_class"]]

    fig_auc, ax_auc = plt.subplots(figsize=(10, 5))
    colors = ["lightgray" if missing else "steelblue" for missing in auroc_missing]
    ax_auc.barh(labels, aurocs, color=colors)
    ax_auc.set_xlim(0.0, 1.0)
    ax_auc.set_xlabel("AUROC (gray = unavailable / single-class)")
    ax_auc.set_title("Per-Label AUROC")
    ax_auc.invert_yaxis()
    fig_auc.tight_layout()
    fig_auc.savefig(plots_dir / "per_label_auroc.png", dpi=150)
    plt.close(fig_auc)

    fig_f1, ax_f1 = plt.subplots(figsize=(10, 5))
    ax_f1.barh(labels, f1s, color="teal")
    ax_f1.set_xlim(0.0, 1.0)
    ax_f1.set_xlabel("F1-score")
    ax_f1.set_title("Per-Label F1-score")
    ax_f1.invert_yaxis()
    fig_f1.tight_layout()
    fig_f1.savefig(plots_dir / "per_label_f1.png", dpi=150)
    plt.close(fig_f1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained CXR model on held-out split.")
    parser.add_argument("--model", choices=["densenet121", "swin_t"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--val-csv", type=Path, default=None, help="Development split CSV for threshold tuning.")
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--dataset-zip", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plots-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--use-default-threshold", action="store_true")
    args = parser.parse_args()

    device = resolve_device(args.device)
    pin_mem = device.type == "cuda"
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if payload.get("trained_for_cxr") is not True:
        raise ValueError("Checkpoint must have trained_for_cxr=True before evaluation.")

    labels = list(payload.get("labels") or CHEXPERT_LABELS)
    model = (
        DenseNet121CXR(num_classes=len(labels))
        if args.model == "densenet121"
        else SwinTransformerCXR(num_classes=len(labels))
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device)

    if args.use_default_threshold:
        thresholds = {label: 0.5 for label in labels}
    elif args.val_csv is not None:
        val_ds = CXRManifestDataset(
            args.val_csv,
            build_inference_transform(),
            labels=labels,
            dataset_root=args.dataset_root,
            dataset_zip=args.dataset_zip,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_mem,
        )
        val_true, val_prob, _ = _predict_dataset(model, val_loader, device)
        thresholds = tune_thresholds_on_validation(val_true, val_prob, labels=labels)
    else:
        thresholds = payload.get("thresholds") or {label: 0.5 for label in labels}

    test_ds = CXRManifestDataset(
        args.test_csv,
        build_inference_transform(),
        labels=labels,
        dataset_root=args.dataset_root,
        dataset_zip=args.dataset_zip,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )
    y_true, y_prob, latencies = _predict_dataset(model, test_loader, device)

    results = evaluate_multilabel_predictions(
        y_true, y_prob, thresholds=thresholds, labels=labels, inference_times_ms=latencies
    )
    results["model_version"] = payload.get("model_version")
    results["architecture"] = args.model
    results["uncertainty_policy"] = payload.get("uncertainty_policy")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "evaluation_metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    _save_per_label_csv(results, args.output_dir / "per_label_metrics.csv")
    _save_curves_and_bars(results, args.plots_dir or args.output_dir)
    print(
        json.dumps(
            {
                "macro_averages": results["macro_averages"],
                "micro_averages": results["micro_averages"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

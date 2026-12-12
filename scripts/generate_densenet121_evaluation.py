"""Reproducible performance evaluation for backend/ml/checkpoints/densenet121_full_unweighted.pt.

Computes complete multi-label metrics on:
1. Development split (`data/manifests/chexpert_dev_clean.csv`, 38,132 images): uses the
   checkpoint's verified `best_dev_probs` / `best_dev_targets` saved alongside `best_state` at
   `best_epoch=4` in `densenet121_full_unweighted.resume.pt` (provenance-checked against live `.pt`
   forward inference), or regenerates them with `--recompute-dev`.
2. Official validation split (`data/manifests/chexpert_official_valid_clean.csv`, 202 images):
   runs live forward inference using `densenet121_full_unweighted.pt` and the checkpoint's
   dev-tuned thresholds without ever tuning thresholds on official validation.

Exports:
- reports/densenet121_overall_metrics.json
- reports/densenet121_per_class_metrics.csv
- plots/densenet121_roc_curves.png
- plots/densenet121_pr_curves.png
- plots/densenet121_confusion_matrices.png
- plots/densenet121_confusion_matrices_official.png
- plots/densenet121_training_history.png
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, hamming_loss
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ml.constants import CHEXPERT_LABELS  # noqa: E402
from app.ml.evaluation import evaluate_multilabel_predictions  # noqa: E402
from app.ml.models import DenseNet121CXR  # noqa: E402
from app.ml.preprocessing import build_inference_transform  # noqa: E402
from ml.evaluate import _predict_dataset  # noqa: E402
from ml.train import CXRManifestDataset, resolve_device  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def compute_extended_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: dict[str, float],
    labels: list[str],
    latencies_ms: list[float] | None = None,
) -> dict[str, Any]:
    """Compute base evaluation metrics plus weighted, accuracy, Hamming loss, and exact match."""
    base = evaluate_multilabel_predictions(
        y_true=y_true,
        y_prob=y_prob,
        thresholds=thresholds,
        labels=labels,
        inference_times_ms=latencies_ms,
    )

    per_class = base["per_class"]
    total_tp = sum(row["confusion_matrix"]["tp"] for row in per_class)
    total_fp = sum(row["confusion_matrix"]["fp"] for row in per_class)
    total_tn = sum(row["confusion_matrix"]["tn"] for row in per_class)
    total_fn = sum(row["confusion_matrix"]["fn"] for row in per_class)
    total_known_labels = total_tp + total_fp + total_tn + total_fn
    total_uncertain_labels = int((y_true == -1).sum())

    # Enrich each class with binary accuracy and prevalence among known labels
    pos_supports: list[int] = []
    known_supports: list[int] = []
    for row in per_class:
        cm = row["confusion_matrix"]
        known_n = row["support_positive"] + row["support_negative"]
        row["accuracy"] = float((cm["tp"] + cm["tn"]) / known_n) if known_n > 0 else 0.0
        row["prevalence_known"] = float(row["support_positive"] / known_n) if known_n > 0 else 0.0
        pos_supports.append(row["support_positive"])
        known_supports.append(known_n)

    # Support-weighted ROC-AUC (over positive support for classes with defined ROC-AUC)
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
        float(sum(row["f1_score"] * row["support_positive"] for row in per_class) / pos_weight_sum_all)
        if pos_weight_sum_all > 0
        else 0.0
    )

    # Label-wise binary accuracy and Hamming loss respecting U-Ignore (-1 excluded)
    label_wise_accuracy = (
        float((total_tp + total_tn) / total_known_labels) if total_known_labels > 0 else 0.0
    )
    hamming_loss_known = (
        float((total_fp + total_fn) / total_known_labels) if total_known_labels > 0 else 0.0
    )

    # Predictions binary matrix
    thr_vec = np.asarray([float(thresholds[lbl]) for lbl in labels], dtype=np.float32)
    y_pred = (y_prob >= thr_vec[None, :]).astype(int)
    known_mask = y_true != -1

    # Exact Match Ratio (Known-Label Subset Accuracy: every known label on sample i matches)
    known_matches_per_sample = ((y_pred == y_true) | (~known_mask)).all(axis=1)
    exact_match_known = float(known_matches_per_sample.mean())

    # Strict Exact Match Ratio on samples where all 14 labels are known (no -1 values)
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
            "macro_average_precision": (
                float(np.mean(macro_ap_values)) if macro_ap_values else None
            ),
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
    """Return compact JSON-friendly copy without huge ROC/PR point arrays."""
    out = dict(metrics_dict)
    cleaned_rows = []
    for row in metrics_dict["per_class"]:
        r = {k: v for k, v in row.items() if k not in {"roc_curve", "pr_curve"}}
        cleaned_rows.append(r)
    out["per_class"] = cleaned_rows
    return out


def _plot_roc_curves(
    dev_metrics: dict[str, Any],
    official_metrics: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    panels = [
        (axes[0], dev_metrics, f"Development Split (N={dev_metrics['num_samples']:,})"),
        (
            axes[1],
            official_metrics,
            f"Official Validation Split (N={official_metrics['num_samples']:,})",
        ),
    ]
    cmap = plt.get_cmap("tab20")
    for ax, metrics, subtitle in panels:
        for idx, row in enumerate(metrics["per_class"]):
            color = cmap(idx % 20)
            if row["roc_curve"] is not None:
                ax.plot(
                    row["roc_curve"]["fpr"],
                    row["roc_curve"]["tpr"],
                    color=color,
                    linewidth=1.5,
                    label=f"{row['disease_label']} ({row['auroc']:.3f})",
                )
            else:
                ax.plot(
                    [],
                    [],
                    color=color,
                    linestyle="--",
                    label=f"{row['disease_label']} (N/A: pos={row['support_positive']})",
                )
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1.0)
        macro = metrics["overall"]["macro_roc_auc"]
        micro = metrics["overall"]["micro_roc_auc"]
        ax.set_title(f"{subtitle}\nMacro AUC={macro:.4f} | Micro AUC={micro:.4f}")
        ax.set_xlabel("False Positive Rate (1 - Specificity)")
        ax.set_ylabel("True Positive Rate (Sensitivity)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.2, loc="lower right", frameon=True)

    fig.suptitle(
        "DenseNet-121 Multi-Label ROC Curves — CheXpert Intermediate Checkpoint (Best Epoch 4)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_pr_curves(
    dev_metrics: dict[str, Any],
    official_metrics: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    panels = [
        (axes[0], dev_metrics, f"Development Split (N={dev_metrics['num_samples']:,})"),
        (
            axes[1],
            official_metrics,
            f"Official Validation Split (N={official_metrics['num_samples']:,})",
        ),
    ]
    cmap = plt.get_cmap("tab20")
    for ax, metrics, subtitle in panels:
        for idx, row in enumerate(metrics["per_class"]):
            color = cmap(idx % 20)
            if row["pr_curve"] is not None:
                ax.plot(
                    row["pr_curve"]["recall"],
                    row["pr_curve"]["precision"],
                    color=color,
                    linewidth=1.5,
                    label=f"{row['disease_label']} (AP={row['average_precision']:.3f})",
                )
            else:
                ax.plot(
                    [],
                    [],
                    color=color,
                    linestyle="--",
                    label=f"{row['disease_label']} (N/A: pos={row['support_positive']})",
                )
        map_val = metrics["overall"]["macro_average_precision"]
        ax.set_title(f"{subtitle}\nMacro AP={map_val:.4f}")
        ax.set_xlabel("Recall (Sensitivity)")
        ax.set_ylabel("Precision")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.2, loc="upper right", frameon=True)

    fig.suptitle(
        "DenseNet-121 Precision-Recall Curves — CheXpert Intermediate Checkpoint (Best Epoch 4)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_confusion_matrices(metrics: dict[str, Any], split_title: str, out_path: Path) -> None:
    fig, axes = plt.subplots(4, 4, figsize=(15, 13))
    axes_flat = axes.ravel()

    for idx, row in enumerate(metrics["per_class"]):
        ax = axes_flat[idx]
        cm = row["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=float)
        row_sums = mat.sum(axis=1, keepdims=True)
        norm = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums > 0)
        ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"], fontsize=8)
        ax.set_yticklabels(["True 0", "True 1"], fontsize=8)

        cell_tags = [["TN", "FP"], ["FN", "TP"]]
        for r in range(2):
            for c in range(2):
                val = int(mat[r, c])
                pct = norm[r, c] * 100.0
                txt_color = "white" if norm[r, c] > 0.55 else "black"
                ax.text(
                    c,
                    r,
                    f"{cell_tags[r][c]}\n{val:,}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=7.5,
                    fontweight="bold",
                )
        ax.set_title(
            f"{row['disease_label']}\nthr={row['threshold']:.2f} | F1={row['f1_score']:.3f}",
            fontsize=8.8,
        )

    for extra_idx in range(len(metrics["per_class"]), len(axes_flat)):
        axes_flat[extra_idx].axis("off")

    fig.suptitle(
        f"Per-Class Confusion Matrices ({split_title}, U-Ignore Known Labels)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_training_history(history: list[dict[str, Any]], tuned_macro_f1: float, out_path: Path) -> None:
    epochs = [int(item["epoch"]) for item in history]
    train_loss = [float(item["train_loss"]) for item in history]
    dev_loss = [float(item["dev_loss"]) for item in history]
    dev_auroc = [float(item["dev_macro_auroc"]) for item in history]
    dev_f1 = [float(item["dev_macro_f1"]) for item in history]
    lrs = [float(item["lr"]) for item in history]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    axes[0].plot(epochs, train_loss, marker="o", linewidth=2, label="Train Loss")
    axes[0].plot(epochs, dev_loss, marker="s", linewidth=2, label="Dev Loss")
    axes[0].set_title("Training & Development Masked BCE Loss")
    axes[0].set_xlabel("Epoch (of 15 planned)")
    axes[0].set_ylabel("Loss")
    axes[0].set_xticks(epochs)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, dev_auroc, marker="o", color="tab:green", linewidth=2, label="Dev Macro AUROC")
    for ep, val in zip(epochs, dev_auroc, strict=True):
        axes[1].annotate(f"{val:.4f}", (ep, val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    axes[1].set_title("Development Macro ROC-AUC Across Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro ROC-AUC")
    axes[1].set_xticks(epochs)
    axes[1].set_ylim(min(dev_auroc) - 0.01, max(dev_auroc) + 0.015)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower right")

    axes[2].plot(
        epochs,
        dev_f1,
        marker="^",
        color="tab:purple",
        linewidth=2,
        label="Dev Macro F1 (@ 0.50 thr)",
    )
    axes[2].axhline(
        tuned_macro_f1,
        color="tab:orange",
        linestyle="--",
        linewidth=1.5,
        label=f"Best Epoch Tuned F1 ({tuned_macro_f1:.4f})",
    )
    axes[2].set_title(f"Development Macro F1 (LR={lrs[-1]:.0e})")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro F1-score")
    axes[2].set_xticks(epochs)
    axes[2].set_ylim(0.20, max(tuned_macro_f1, max(dev_f1)) + 0.06)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="lower right", fontsize=8)

    fig.suptitle(
        "DenseNet-121 Full CheXpert Training History (Intermediate Epochs 1–4, Colab T4 GPU)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _write_per_class_csv(
    dev_metrics: dict[str, Any],
    official_metrics: dict[str, Any],
    out_path: Path,
) -> None:
    fieldnames = [
        "split",
        "disease_label",
        "threshold",
        "roc_auc",
        "average_precision",
        "precision",
        "sensitivity_recall",
        "specificity",
        "f1_score",
        "accuracy",
        "tp",
        "fp",
        "tn",
        "fn",
        "support_positive",
        "support_negative",
        "support_uncertain",
        "prevalence_known",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for split_name, metrics in (
            ("development", dev_metrics),
            ("official_validation", official_metrics),
        ):
            for row in metrics["per_class"]:
                cm = row["confusion_matrix"]
                writer.writerow(
                    {
                        "split": split_name,
                        "disease_label": row["disease_label"],
                        "threshold": round(float(row["threshold"]), 4),
                        "roc_auc": "" if row["auroc"] is None else round(float(row["auroc"]), 6),
                        "average_precision": (
                            ""
                            if row["average_precision"] is None
                            else round(float(row["average_precision"]), 6)
                        ),
                        "precision": round(float(row["precision"]), 6),
                        "sensitivity_recall": round(float(row["recall_sensitivity"]), 6),
                        "specificity": round(float(row["specificity"]), 6),
                        "f1_score": round(float(row["f1_score"]), 6),
                        "accuracy": round(float(row["accuracy"]), 6),
                        "tp": cm["tp"],
                        "fp": cm["fp"],
                        "tn": cm["tn"],
                        "fn": cm["fn"],
                        "support_positive": row["support_positive"],
                        "support_negative": row["support_negative"],
                        "support_uncertain": row["support_uncertain"],
                        "prevalence_known": round(float(row["prevalence_known"]), 6),
                    }
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate complete DenseNet-121 evaluation report artifacts.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "backend/ml/checkpoints/densenet121_full_unweighted.pt",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "backend/ml/checkpoints/densenet121_full_unweighted.resume.pt",
    )
    parser.add_argument(
        "--dev-csv",
        type=Path,
        default=PROJECT_ROOT / "data/manifests/chexpert_dev_clean.csv",
    )
    parser.add_argument(
        "--official-valid-csv",
        type=Path,
        default=PROJECT_ROOT / "data/manifests/chexpert_official_valid_clean.csv",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "datasets/CheXpert-v1.0-small",
    )
    parser.add_argument("--recompute-dev", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    reports_dir = PROJECT_ROOT / "reports"
    plots_dir = PROJECT_ROOT / "plots"
    reports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    pt_payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    resume_payload = torch.load(args.resume_checkpoint, map_location="cpu", weights_only=False)

    labels = list(pt_payload.get("labels") or CHEXPERT_LABELS)
    thresholds = {k: float(v) for k, v in dict(pt_payload["thresholds"]).items()}

    model = DenseNet121CXR(num_classes=len(labels), use_imagenet_init=False)
    model.load_state_dict(pt_payload["state_dict"], strict=True)
    model.to(device)
    model.eval()

    # 1. Development predictions (retrieve verified stored arrays + provenance check, or recompute)
    dev_ds = CXRManifestDataset(
        args.dev_csv,
        build_inference_transform(),
        labels=labels,
        dataset_root=args.dataset_root,
    )
    if args.recompute_dev or "best_dev_probs" not in resume_payload or "best_dev_targets" not in resume_payload:
        dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False)
        y_true_dev, y_prob_dev, dev_latencies = _predict_dataset(model, dev_loader, device)
        dev_source = "newly_calculated_live_forward_pass"
        max_prov_diff = 0.0
    else:
        y_prob_dev = np.asarray(resume_payload["best_dev_probs"], dtype=np.float32)
        y_true_dev = np.asarray(resume_payload["best_dev_targets"], dtype=np.float32)
        dev_latencies = None
        # Provenance spot-check on first 8 samples
        spot_loader = DataLoader(torch.utils.data.Subset(dev_ds, range(8)), batch_size=8, shuffle=False)
        yt_spot, yp_spot, _ = _predict_dataset(model, spot_loader, device)
        if not np.array_equal(yt_spot, y_true_dev[:8]):
            raise RuntimeError("Development manifest targets do not match stored best_dev_targets.")
        max_prov_diff = float(np.max(np.abs(yp_spot - y_prob_dev[:8])))
        dev_source = "retrieved_probabilities_from_resume_checkpoint_plus_newly_calculated_metrics"

    dev_metrics = compute_extended_metrics(
        y_true=y_true_dev,
        y_prob=y_prob_dev,
        thresholds=thresholds,
        labels=labels,
        latencies_ms=dev_latencies,
    )
    default_thr_map = {lbl: 0.5 for lbl in labels}
    dev_default_thr_metrics = compute_extended_metrics(
        y_true=y_true_dev,
        y_prob=y_prob_dev,
        thresholds=default_thr_map,
        labels=labels,
    )

    # 2. Untouched held-out official validation split (live forward inference)
    official_ds = CXRManifestDataset(
        args.official_valid_csv,
        build_inference_transform(),
        labels=labels,
        dataset_root=args.dataset_root,
    )
    official_loader = DataLoader(official_ds, batch_size=args.batch_size, shuffle=False)
    y_true_off, y_prob_off, off_latencies = _predict_dataset(model, official_loader, device)
    official_metrics = compute_extended_metrics(
        y_true=y_true_off,
        y_prob=y_prob_off,
        thresholds=thresholds,
        labels=labels,
        latencies_ms=off_latencies,
    )
    official_default_thr_metrics = compute_extended_metrics(
        y_true=y_true_off,
        y_prob=y_prob_off,
        thresholds=default_thr_map,
        labels=labels,
    )

    # Generate plots
    _plot_roc_curves(dev_metrics, official_metrics, plots_dir / "densenet121_roc_curves.png")
    _plot_pr_curves(dev_metrics, official_metrics, plots_dir / "densenet121_pr_curves.png")
    _plot_confusion_matrices(
        dev_metrics,
        f"Development Split N={dev_metrics['num_samples']:,}",
        plots_dir / "densenet121_confusion_matrices.png",
    )
    _plot_confusion_matrices(
        official_metrics,
        f"Official Validation Split N={official_metrics['num_samples']:,}",
        plots_dir / "densenet121_confusion_matrices_official.png",
    )
    _plot_training_history(
        resume_payload["history"],
        float(dev_metrics["overall"]["macro_f1"]),
        plots_dir / "densenet121_training_history.png",
    )

    # Export CSV & JSON
    _write_per_class_csv(dev_metrics, official_metrics, reports_dir / "densenet121_per_class_metrics.csv")

    summary_payload = {
        "checkpoint": {
            "path": str(args.checkpoint.relative_to(PROJECT_ROOT).as_posix()),
            "sha256": _sha256_file(args.checkpoint),
            "resume_path": str(args.resume_checkpoint.relative_to(PROJECT_ROOT).as_posix()),
            "resume_sha256": _sha256_file(args.resume_checkpoint),
            "architecture": pt_payload.get("architecture"),
            "model_version": pt_payload.get("model_version"),
            "training_dataset": pt_payload.get("training_dataset"),
            "uncertainty_policy": pt_payload.get("uncertainty_policy"),
            "pos_weight_mode": pt_payload.get("pos_weight_mode"),
            "input_size": pt_payload.get("input_size"),
            "epochs_completed_in_resume": len(resume_payload.get("history", [])),
            "planned_max_epochs": 15,
            "best_epoch": pt_payload.get("best_epoch"),
            "best_dev_loss": pt_payload.get("best_dev_loss"),
            "training_duration_s": pt_payload.get("training_duration_s"),
            "saved_validation_metrics": pt_payload.get("validation_metrics"),
            "thresholds": thresholds,
            "dev_prediction_provenance_max_abs_diff": max_prov_diff,
        },
        "training_history": resume_payload.get("history", []),
        "splits": {
            "development": {
                "manifest_path": str(args.dev_csv.relative_to(PROJECT_ROOT).as_posix()),
                "source": dev_source,
                "metrics_at_dev_tuned_thresholds": _strip_curves(dev_metrics),
                "metrics_at_default_0_5_threshold": _strip_curves(dev_default_thr_metrics),
            },
            "official_validation": {
                "manifest_path": str(args.official_valid_csv.relative_to(PROJECT_ROOT).as_posix()),
                "source": "newly_calculated_live_forward_pass",
                "metrics_at_dev_tuned_thresholds": _strip_curves(official_metrics),
                "metrics_at_default_0_5_threshold": _strip_curves(official_default_thr_metrics),
            },
        },
    }
    (reports_dir / "densenet121_overall_metrics.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary_payload["splits"], indent=2))


if __name__ == "__main__":
    main()

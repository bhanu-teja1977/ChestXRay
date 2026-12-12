"""Training script for DenseNet-121 (primary) and Swin-T (comparison) Chest X-ray models.

Requires prepared train and development CSV manifests with columns:
`image_path` plus the 14 explicit observation columns in `CHEXPERT_LABELS` (or configured schema).
Supports CheXpert uncertainty policies (`U-Ignore` default and `U-Zeros`), bounded class
weighting, ReduceLROnPlateau scheduling, early stopping, gradient clipping, optional CUDA AMP,
and full training history/plot artifact export.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ml.constants import (  # noqa: E402
    CHEXPERT_LABELS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_IMAGE_SIZE,
)
from app.ml.evaluation import evaluate_multilabel_predictions, tune_thresholds_on_validation  # noqa: E402
from app.ml.losses import (  # noqa: E402
    compute_bounded_pos_weights,
    compute_masked_bce_loss,
)
from app.ml.models import DenseNet121CXR, SwinTransformerCXR  # noqa: E402
from app.ml.preprocessing import (  # noqa: E402
    build_inference_transform,
    build_training_transform,
    decode_xray_to_rgb,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False.")
    return torch.device(requested)


def resolve_manifest_image_path(raw_path: str, dataset_root: Path | None) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute() or dataset_root is None:
        return candidate
    direct = dataset_root / candidate
    if direct.is_file():
        return direct
    if len(candidate.parts) > 1:
        stripped = dataset_root / Path(*candidate.parts[1:])
        if stripped.is_file():
            return stripped
    return direct


class CXRManifestDataset(Dataset):
    """Dataset reading `image_path` and explicit 14-label targets from a prepared CSV manifest."""

    def __init__(
        self,
        csv_path: Path,
        transform,
        *,
        labels: list[str] = CHEXPERT_LABELS,
        dataset_root: Path | None = None,
        max_samples: int | None = None,
    ) -> None:
        self.labels = list(labels)
        self.transform = transform
        self.samples: list[tuple[Path, np.ndarray]] = []
        self.targets_list: list[np.ndarray] = []

        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError(f"Empty CSV header in {csv_path}")
            missing = [col for col in ("image_path", *self.labels) if col not in reader.fieldnames]
            if missing:
                raise ValueError(f"{csv_path} missing required columns: {missing}")

            for row in reader:
                img_path = resolve_manifest_image_path(row["image_path"], dataset_root)
                vals = [float(row[label]) for label in self.labels]
                if any(v not in (-1.0, 0.0, 1.0) for v in vals):
                    raise ValueError(f"Unexpected target value in {csv_path}: {vals}")
                target = np.array(vals, dtype=np.float32)
                self.samples.append((img_path, target))
                self.targets_list.append(target)
                if max_samples is not None and len(self.samples) >= max_samples:
                    break

        if not self.samples:
            raise ValueError(f"No samples found in {csv_path}")
        self.targets_matrix = np.vstack(self.targets_list)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path, target = self.samples[idx]
        suffix = img_path.suffix.lower()
        fmt = "DICOM" if suffix in (".dcm", ".dicom") else ("PNG" if suffix == ".png" else "JPEG")
        rgb, _ = decode_xray_to_rgb(img_path.read_bytes(), fmt)
        return self.transform(rgb), torch.from_numpy(target)


def build_model(arch: str, imagenet_init: bool, num_classes: int = len(CHEXPERT_LABELS)) -> nn.Module:
    if arch == "densenet121":
        return DenseNet121CXR(num_classes=num_classes, use_imagenet_init=imagenet_init)
    if arch == "swin_t":
        return SwinTransformerCXR(num_classes=num_classes, use_imagenet_init=imagenet_init)
    raise ValueError(f"Unsupported architecture: {arch}")


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    torch.save(payload, tmp_path)
    tmp_path.replace(target_path)


def _save_training_history_and_plots(
    history: list[dict[str, Any]],
    reports_dir: Path,
    plots_dir: Path,
) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    history_csv = reports_dir / "training_history.csv"
    fieldnames = [
        "epoch",
        "train_loss",
        "dev_loss",
        "dev_macro_auroc",
        "dev_macro_f1",
        "lr",
        "train_known_labels",
        "dev_known_labels",
        "epoch_duration_s",
    ]
    tmp_csv = history_csv.with_name(f"{history_csv.name}.tmp")
    with tmp_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)
    tmp_csv.replace(history_csv)

    epochs = [row["epoch"] for row in history]
    train_losses = [row["train_loss"] for row in history]
    dev_losses = [row["dev_loss"] for row in history]
    lrs = [row["lr"] for row in history]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, marker="o", label="Train Loss")
    ax.plot(epochs, dev_losses, marker="s", label="Dev Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Masked BCE Loss")
    ax.set_title("Training & Development Loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "training_validation_loss.png", dpi=150)
    plt.close(fig)

    fig_lr, ax_lr = plt.subplots(figsize=(8, 4))
    ax_lr.plot(epochs, lrs, marker="o", color="tab:green")
    ax_lr.set_xlabel("Epoch")
    ax_lr.set_ylabel("Learning Rate")
    ax_lr.set_title("Learning Rate Schedule")
    ax_lr.grid(alpha=0.3)
    fig_lr.tight_layout()
    fig_lr.savefig(plots_dir / "learning_rate_curve.png", dpi=150)
    plt.close(fig_lr)


def _print_label_counts(name: str, targets: np.ndarray, labels: list[str]) -> None:
    print(f"--- {name} Label Distribution ({targets.shape[0]} samples) ---")
    for idx, label in enumerate(labels):
        col = targets[:, idx]
        pos = int((col == 1).sum())
        neg = int((col == 0).sum())
        unc = int((col == -1).sum())
        print(f"  {label:28s} | pos={pos:6d} | neg={neg:6d} | unc={unc:6d}")


def _build_best_checkpoint_payload(
    *,
    args: argparse.Namespace,
    labels: list[str],
    tuned_thresholds: dict[str, float],
    pos_weights_list: list[float] | None,
    dev_summary: dict[str, Any],
    best_dev_loss: float,
    total_duration_s: float,
    best_state: dict[str, torch.Tensor],
    best_epoch: int,
) -> dict[str, Any]:
    return {
        "architecture": args.model,
        "model_version": f"{args.model}-cxr-v{args.version}",
        "trained_for_cxr": True,
        "pretrained_imagenet_only": False,
        "training_dataset": args.dataset_name,
        "labels": labels,
        "thresholds": tuned_thresholds,
        "uncertainty_policy": args.uncertainty_policy,
        "pos_weight_mode": args.pos_weight_mode,
        "pos_weights": pos_weights_list,
        "input_size": list(INPUT_IMAGE_SIZE),
        "normalization_mean": list(IMAGENET_MEAN),
        "normalization_std": list(IMAGENET_STD),
        "validation_metrics": dev_summary["macro_averages"],
        "best_dev_loss": round(best_dev_loss, 6),
        "best_epoch": best_epoch,
        "training_duration_s": round(total_duration_s, 2),
        "state_dict": best_state,
    }


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists() and not args.overwrite and not args.resume:
        raise FileExistsError(
            f"Refusing to overwrite existing checkpoint {args.output}. Pass --overwrite or --resume."
        )

    resume_ckpt_path = args.resume_checkpoint or args.output.with_name(f"{args.output.name}.resume.pt")
    set_seed(args.seed)
    device = resolve_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")

    train_ds = CXRManifestDataset(
        args.train_csv,
        build_training_transform(
            input_size=INPUT_IMAGE_SIZE,
            allow_horizontal_flip=args.allow_horizontal_flip,
            rotation_degrees=args.rotation_degrees,
        ),
        labels=CHEXPERT_LABELS,
        dataset_root=args.dataset_root,
        max_samples=args.max_train_samples,
    )
    dev_ds = CXRManifestDataset(
        args.val_csv,
        build_inference_transform(input_size=INPUT_IMAGE_SIZE),
        labels=CHEXPERT_LABELS,
        dataset_root=args.dataset_root,
        max_samples=args.max_dev_samples,
    )
    labels = list(train_ds.labels)

    _print_label_counts("Train Split", train_ds.targets_matrix, labels)
    _print_label_counts("Dev Split", dev_ds.targets_matrix, labels)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    pos_weight_tensor: torch.Tensor | None = None
    pos_weights_list: list[float] | None = None
    if args.pos_weight_mode in ("balanced", "sqrt_balanced"):
        pos_weights_list = compute_bounded_pos_weights(
            train_ds.targets_matrix,
            policy=args.uncertainty_policy,
            mode=args.pos_weight_mode,
            max_weight=args.pos_weight_max,
        )
        pos_weight_tensor = torch.tensor(pos_weights_list, dtype=torch.float32, device=device)
        print(
            f"Using {args.pos_weight_mode} (max={args.pos_weight_max}) positive class weights:",
            {lbl: round(w, 3) for lbl, w in zip(labels, pos_weights_list, strict=True)},
        )

    model = build_model(args.model, args.imagenet_init, num_classes=len(labels)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(1, args.lr_patience)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_epoch = 0
    best_dev_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_dev_probs: np.ndarray | None = None
    best_dev_targets: np.ndarray | None = None
    epochs_without_improvement = 0
    prior_duration_s = 0.0
    history: list[dict[str, Any]] = []
    already_stopped = False

    if args.resume:
        if resume_ckpt_path.is_file():
            resume_payload = torch.load(resume_ckpt_path, map_location=device, weights_only=False)
            saved_arch = resume_payload.get("architecture")
            saved_policy = resume_payload.get("uncertainty_policy")
            saved_pw = resume_payload.get("pos_weight_mode")
            if saved_arch and saved_arch != args.model:
                raise ValueError(f"Resume architecture mismatch: {saved_arch!r} vs {args.model!r}")
            if saved_policy and saved_policy != args.uncertainty_policy:
                raise ValueError(
                    f"Resume uncertainty_policy mismatch: {saved_policy!r} vs {args.uncertainty_policy!r}"
                )
            if saved_pw and saved_pw != args.pos_weight_mode:
                raise ValueError(
                    f"Resume pos_weight_mode mismatch: {saved_pw!r} vs {args.pos_weight_mode!r}"
                )
            model.load_state_dict(resume_payload["model_state_dict"], strict=True)
            optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
            scheduler.load_state_dict(resume_payload["scheduler_state_dict"])
            if use_amp and resume_payload.get("scaler_state_dict") is not None:
                scaler.load_state_dict(resume_payload["scaler_state_dict"])
            rng_state = resume_payload.get("rng_state")
            if isinstance(rng_state, dict):
                if rng_state.get("python") is not None:
                    random.setstate(rng_state["python"])
                if rng_state.get("numpy") is not None:
                    np.random.set_state(rng_state["numpy"])
                if rng_state.get("torch_cpu") is not None:
                    torch.set_rng_state(rng_state["torch_cpu"].cpu())
                if torch.cuda.is_available() and rng_state.get("torch_cuda") is not None:
                    torch.cuda.set_rng_state_all([t.cpu() for t in rng_state["torch_cuda"]])
            start_epoch = int(resume_payload["epoch"]) + 1
            best_epoch = int(resume_payload.get("best_epoch", 0))
            best_dev_loss = float(resume_payload["best_dev_loss"])
            raw_best_state = resume_payload.get("best_state")
            best_state = (
                {k: v.detach().cpu().clone() for k, v in raw_best_state.items()}
                if isinstance(raw_best_state, dict)
                else None
            )
            best_dev_probs = resume_payload.get("best_dev_probs")
            best_dev_targets = resume_payload.get("best_dev_targets")
            epochs_without_improvement = int(resume_payload.get("epochs_without_improvement", 0))
            prior_duration_s = float(resume_payload.get("elapsed_training_s", 0.0))
            history = list(resume_payload.get("history", []))
            already_stopped = bool(resume_payload.get("early_stopped", False))
            print(
                f"Resumed full training state from {resume_ckpt_path} "
                f"(completed_epoch={start_epoch - 1}, best_dev_loss={best_dev_loss:.4f}, "
                f"best_epoch={best_epoch}, next_epoch={start_epoch})"
            )
        elif args.output.is_file():
            best_payload = torch.load(args.output, map_location=device, weights_only=False)
            model.load_state_dict(best_payload["state_dict"], strict=True)
            best_dev_loss = float(best_payload.get("best_dev_loss", float("inf")))
            best_epoch = int(best_payload.get("best_epoch", 0))
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"Resumed model weights from {args.output} (no resume state file found; starting fresh epoch 1)")

    train_start = time.perf_counter()

    if not already_stopped and start_epoch <= args.epochs:
        for epoch in range(start_epoch, args.epochs + 1):
            epoch_t0 = time.perf_counter()
            model.train()
            train_loss_num = 0.0
            train_known_total = 0

            for images, targets in train_loader:
                images, targets = images.to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(images)
                    loss, known_cnt = compute_masked_bce_loss(
                        logits,
                        targets,
                        policy=args.uncertainty_policy,
                        pos_weight=pos_weight_tensor,
                    )
                if known_cnt > 0:
                    scaler.scale(loss).backward()
                    if args.grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    train_loss_num += float(loss.item()) * known_cnt
                    train_known_total += known_cnt

            if train_known_total == 0:
                raise RuntimeError("Training epoch encountered zero known labels.")
            train_loss = train_loss_num / train_known_total

            model.eval()
            dev_loss_num = 0.0
            dev_known_total = 0
            probs_list: list[np.ndarray] = []
            targets_list: list[np.ndarray] = []

            with torch.no_grad():
                for images, targets in dev_loader:
                    images, targets = images.to(device), targets.to(device)
                    logits = model(images)
                    loss, known_cnt = compute_masked_bce_loss(
                        logits,
                        targets,
                        policy=args.uncertainty_policy,
                        pos_weight=pos_weight_tensor,
                    )
                    if known_cnt > 0:
                        dev_loss_num += float(loss.item()) * known_cnt
                        dev_known_total += known_cnt
                    probs_list.append(torch.sigmoid(logits).cpu().numpy())
                    targets_list.append(targets.cpu().numpy())

            if dev_known_total == 0:
                raise RuntimeError("Development epoch encountered zero known labels.")
            dev_loss = dev_loss_num / dev_known_total

            dev_probs = np.vstack(probs_list)
            dev_targets = np.vstack(targets_list)
            dev_default_metrics = evaluate_multilabel_predictions(
                dev_targets, dev_probs, thresholds={lbl: 0.5 for lbl in labels}, labels=labels
            )
            dev_macro_auroc = dev_default_metrics["macro_averages"]["auroc"]
            dev_macro_f1 = dev_default_metrics["macro_averages"]["f1_score"]

            current_lr = float(optimizer.param_groups[0]["lr"])
            scheduler.step(dev_loss)
            epoch_dur = round(time.perf_counter() - epoch_t0, 2)
            elapsed_total_s = prior_duration_s + (time.perf_counter() - train_start)

            auroc_str = f"{dev_macro_auroc:.4f}" if dev_macro_auroc is not None else "N/A"
            print(
                f"Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} | dev_loss={dev_loss:.4f} | "
                f"dev_auroc={auroc_str} | dev_f1={dev_macro_f1:.4f} | lr={current_lr:.2e} | "
                f"known_train={train_known_total} | known_dev={dev_known_total} | {epoch_dur:.1f}s"
            )

            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 6),
                    "dev_loss": round(dev_loss, 6),
                    "dev_macro_auroc": round(dev_macro_auroc, 6) if dev_macro_auroc is not None else "",
                    "dev_macro_f1": round(dev_macro_f1, 6),
                    "lr": current_lr,
                    "train_known_labels": train_known_total,
                    "dev_known_labels": dev_known_total,
                    "epoch_duration_s": epoch_dur,
                }
            )

            if dev_loss < best_dev_loss:
                best_dev_loss = dev_loss
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_dev_probs = dev_probs.copy()
                best_dev_targets = dev_targets.copy()
                epochs_without_improvement = 0

                tuned_thresholds = tune_thresholds_on_validation(
                    best_dev_targets, best_dev_probs, labels=labels
                )
                dev_summary = evaluate_multilabel_predictions(
                    best_dev_targets, best_dev_probs, thresholds=tuned_thresholds, labels=labels
                )
                best_payload = _build_best_checkpoint_payload(
                    args=args,
                    labels=labels,
                    tuned_thresholds=tuned_thresholds,
                    pos_weights_list=pos_weights_list,
                    dev_summary=dev_summary,
                    best_dev_loss=best_dev_loss,
                    total_duration_s=elapsed_total_s,
                    best_state=best_state,
                    best_epoch=best_epoch,
                )
                _atomic_torch_save(best_payload, args.output)
                print(f"  -> New best checkpoint saved to {args.output} (epoch={best_epoch}, dev_loss={best_dev_loss:.4f})")
            else:
                epochs_without_improvement += 1

            early_stopped_now = bool(args.patience > 0 and epochs_without_improvement >= args.patience)
            resume_state = {
                "architecture": args.model,
                "uncertainty_policy": args.uncertainty_policy,
                "pos_weight_mode": args.pos_weight_mode,
                "epoch": epoch,
                "best_epoch": best_epoch,
                "best_dev_loss": best_dev_loss,
                "epochs_without_improvement": epochs_without_improvement,
                "early_stopped": early_stopped_now,
                "elapsed_training_s": round(elapsed_total_s, 2),
                "history": history,
                "rng_state": {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch_cpu": torch.get_rng_state(),
                    "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                },
                "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if use_amp else None,
                "best_state": best_state,
                "best_dev_probs": best_dev_probs,
                "best_dev_targets": best_dev_targets,
            }
            _atomic_torch_save(resume_state, resume_ckpt_path)

            if args.artifacts_dir is not None:
                _save_training_history_and_plots(
                    history,
                    args.artifacts_dir / "reports",
                    args.artifacts_dir / "plots",
                )

            if early_stopped_now:
                print(f"Early stopping triggered after {epoch} epochs (patience={args.patience}).")
                break

    if best_state is None:
        raise RuntimeError("Training completed without producing a valid checkpoint.")

    total_duration_s = round(prior_duration_s + (time.perf_counter() - train_start), 2)
    if best_dev_probs is not None and best_dev_targets is not None:
        tuned_thresholds = tune_thresholds_on_validation(best_dev_targets, best_dev_probs, labels=labels)
        dev_summary = evaluate_multilabel_predictions(
            best_dev_targets, best_dev_probs, thresholds=tuned_thresholds, labels=labels
        )
    elif args.output.is_file():
        existing_best = torch.load(args.output, map_location="cpu", weights_only=False)
        dev_summary = {"macro_averages": existing_best.get("validation_metrics", {})}
    else:
        raise RuntimeError("Missing development predictions for final threshold tuning.")

    if args.artifacts_dir is not None and history:
        _save_training_history_and_plots(
            history,
            args.artifacts_dir / "reports",
            args.artifacts_dir / "plots",
        )

    print(
        f"Training finished | best_epoch={best_epoch} | best_dev_loss={best_dev_loss:.4f} | "
        f"total_duration={total_duration_s:.1f}s | checkpoint={args.output}"
    )
    return {
        "checkpoint": str(args.output),
        "resume_checkpoint": str(resume_ckpt_path),
        "device": str(device),
        "best_epoch": best_epoch,
        "best_dev_loss": round(best_dev_loss, 6),
        "training_duration_s": total_duration_s,
        "dev_macro_averages": dev_summary["macro_averages"],
        "epochs_completed": len(history),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train DenseNet-121 or Swin-T on CheXpert manifests.")
    parser.add_argument("--model", choices=["densenet121", "swin_t"], default="densenet121")
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--val-csv", type=Path, required=True, help="Development split CSV for selection & tuning.")
    parser.add_argument("--dataset-root", type=Path, default=None, help="Base root to resolve relative image_path.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, default=None, help="Directory for history CSV and plots.")
    parser.add_argument("--dataset-name", type=str, default="CheXpert-v1.0-small")
    parser.add_argument("--version", type=str, default="2.0.0")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lr-patience", type=int, default=2)
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (0 disables).")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--uncertainty-policy", choices=["U-Ignore", "U-Zeros"], default="U-Ignore")
    parser.add_argument("--pos-weight-mode", choices=["none", "balanced", "sqrt_balanced"], default="none")
    parser.add_argument("--pos-weight-max", type=float, default=5.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rotation-degrees", type=float, default=5.0)
    parser.add_argument("--allow-horizontal-flip", action="store_true")
    parser.add_argument("--imagenet-init", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=None,
        help="Path for full epoch/optimizer/scheduler resume state (default: <output>.resume.pt).",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-dev-samples", type=int, default=None)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    summary = run_training(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Pre-flight verification and non-destructive setup for the optional 8-epoch extension.

Guarantees:
1. Original Experiment A (`--source-dir`) checkpoints are never modified or overwritten.
2. Target 8-epoch extension directory (`--target-dir`) gets atomic copies ONLY when
   neither extension checkpoint file exists yet.
3. If extension checkpoints already exist, they are never overwritten from Experiment A.
4. Verifies both `.pt` and `.resume.pt` exist, checks `epoch >= 4` (or latest completed
   epoch after restart), and validates required optimizer/scheduler/best_state payloads
   so training never restarts from Epoch 1.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path
from typing import Any

import torch


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f"{dst.name}.tmp")
    if tmp_dst.exists():
        tmp_dst.unlink()
    shutil.copy2(src, tmp_dst)
    tmp_dst.replace(dst)


def _inspect_resume_checkpoint(
    resume_path: Path,
    *,
    expected_arch: str = "densenet121",
    expected_policy: str = "U-Ignore",
    expected_pos_weight_mode: str = "none",
    min_epoch: int = 4,
) -> dict[str, Any]:
    payload = torch.load(resume_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Resume checkpoint {resume_path} is not a valid dictionary payload.")

    required_keys = (
        "architecture",
        "uncertainty_policy",
        "pos_weight_mode",
        "epoch",
        "best_epoch",
        "best_dev_loss",
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "best_state",
    )
    missing = [k for k in required_keys if payload.get(k) is None]
    if missing:
        raise ValueError(f"Resume checkpoint {resume_path} missing required keys: {missing}")

    if payload["architecture"] != expected_arch:
        raise ValueError(
            f"Resume architecture mismatch in {resume_path}: "
            f"{payload['architecture']!r} != {expected_arch!r}"
        )
    if payload["uncertainty_policy"] != expected_policy:
        raise ValueError(
            f"Resume uncertainty_policy mismatch in {resume_path}: "
            f"{payload['uncertainty_policy']!r} != {expected_policy!r}"
        )
    if payload["pos_weight_mode"] != expected_pos_weight_mode:
        raise ValueError(
            f"Resume pos_weight_mode mismatch in {resume_path}: "
            f"{payload['pos_weight_mode']!r} != {expected_pos_weight_mode!r}"
        )

    epoch = int(payload["epoch"])
    if epoch < min_epoch:
        raise ValueError(
            f"Resume checkpoint {resume_path} reports epoch={epoch}, expected >= {min_epoch}. "
            "Refusing to risk restarting from an earlier epoch."
        )
    return payload


def prepare_and_verify_extension(
    *,
    source_pt: Path,
    source_resume: Path,
    target_pt: Path,
    target_resume: Path,
    target_epochs: int = 8,
    min_epoch: int = 4,
) -> dict[str, Any]:
    """Ensure isolated extension checkpoints exist, never clobber existing state, and verify epoch."""
    target_pt_exists = target_pt.is_file()
    target_resume_exists = target_resume.is_file()

    if target_pt_exists != target_resume_exists:
        raise FileExistsError(
            "Inconsistent extension checkpoint state: expected both or neither of "
            f"{target_pt} and {target_resume} to exist. Inspect before continuing."
        )

    if not target_pt_exists and not target_resume_exists:
        if not source_pt.is_file() or not source_resume.is_file():
            raise FileNotFoundError(
                "Source Experiment A checkpoints not found. Verified expected paths:\n"
                f"  source_pt={source_pt} (exists={source_pt.is_file()})\n"
                f"  source_resume={source_resume} (exists={source_resume.is_file()})"
            )
        src_resume_payload = _inspect_resume_checkpoint(source_resume, min_epoch=min_epoch)
        src_pt_payload = torch.load(source_pt, map_location="cpu", weights_only=False)
        if not isinstance(src_pt_payload, dict) or src_pt_payload.get("trained_for_cxr") is not True:
            raise ValueError(f"Source checkpoint {source_pt} failed trained_for_cxr=True check.")

        src_pt_hash = _sha256_file(source_pt)
        src_res_hash = _sha256_file(source_resume)

        _atomic_copy(source_pt, target_pt)
        _atomic_copy(source_resume, target_resume)

        # Verify Experiment A source files remained unmodified and copies match byte-for-byte
        if _sha256_file(target_pt) != src_pt_hash or _sha256_file(target_resume) != src_res_hash:
            raise RuntimeError("Copied extension checkpoint SHA-256 verification failed.")
        action = f"initialized_from_epoch_{int(src_resume_payload['epoch'])}"
    else:
        action = "resuming_existing_extension_checkpoints"

    # Re-verify both target extension files unconditionally before allowing training
    if not target_pt.is_file() or not target_resume.is_file():
        raise FileNotFoundError("Extension checkpoints missing after verification step.")

    tgt_pt_payload = torch.load(target_pt, map_location="cpu", weights_only=False)
    if not isinstance(tgt_pt_payload, dict) or tgt_pt_payload.get("trained_for_cxr") is not True:
        raise ValueError(f"Extension checkpoint {target_pt} is invalid or missing trained_for_cxr=True.")
    tgt_resume_payload = _inspect_resume_checkpoint(target_resume, min_epoch=min_epoch)

    completed_epoch = int(tgt_resume_payload["epoch"])
    next_epoch = completed_epoch + 1
    early_stopped = bool(tgt_resume_payload.get("early_stopped", False))

    summary = {
        "action": action,
        "target_pt": str(target_pt),
        "target_resume": str(target_resume),
        "completed_epoch": completed_epoch,
        "next_epoch": next_epoch,
        "target_epochs": target_epochs,
        "best_epoch": int(tgt_resume_payload.get("best_epoch", 0)),
        "best_dev_loss": float(tgt_resume_payload["best_dev_loss"]),
        "early_stopped": early_stopped,
        "will_run_epochs": []
        if (early_stopped or next_epoch > target_epochs)
        else list(range(next_epoch, target_epochs + 1)),
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify/prepare isolated 8-epoch CheXpert extension without modifying Experiment A."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("/content/gdrive/MyDrive/cxr_chexpert_runs/exp_a_full"),
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=Path("/content/gdrive/MyDrive/cxr_chexpert_runs/exp_a_8ep"),
    )
    parser.add_argument("--source-pt-name", type=str, default="densenet121_full_unweighted.pt")
    parser.add_argument(
        "--source-resume-name", type=str, default="densenet121_full_unweighted.resume.pt"
    )
    parser.add_argument("--target-pt-name", type=str, default="densenet121_full_8ep.pt")
    parser.add_argument(
        "--target-resume-name", type=str, default="densenet121_full_8ep.resume.pt"
    )
    parser.add_argument("--target-epochs", type=int, default=8)
    parser.add_argument("--min-epoch", type=int, default=4)
    args = parser.parse_args()

    result = prepare_and_verify_extension(
        source_pt=args.source_dir / args.source_pt_name,
        source_resume=args.source_dir / args.source_resume_name,
        target_pt=args.target_dir / args.target_pt_name,
        target_resume=args.target_dir / args.target_resume_name,
        target_epochs=args.target_epochs,
        min_epoch=args.min_epoch,
    )
    print("8-Epoch Extension Pre-Flight Verification OK:")
    for k, v in result.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

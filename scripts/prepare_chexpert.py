"""Reliable CheXpert-v1.0-small manifest preparation with patient-level 80/20 split.

Reads original CheXpert `train.csv` and `valid.csv`, validates schema and paths,
filters to frontal views (reporting lateral counts), excludes demographic/view metadata,
preserves raw 1 / 0 / -1 labels (mapping unmentioned blank cells to 0), enforces a
leakage-free 80/20 patient-level train/dev split, keeps official `valid.csv` separate,
and writes clean manifests plus `dataset_statistics.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ml.constants import CHEXPERT_LABELS  # noqa: E402

PATIENT_ID_RE = re.compile(r"(patient\d+)", re.IGNORECASE)
METADATA_COLUMNS = ("Sex", "Age", "Frontal/Lateral", "AP/PA")


@dataclass
class ParsedSplitStats:
    total_rows: int = 0
    frontal_rows: int = 0
    lateral_rows: int = 0
    unknown_view_rows: int = 0
    missing_patient_ids: int = 0
    missing_image_paths: int = 0
    duplicate_image_paths: int = 0
    accepted_rows: int = 0


def extract_patient_id(image_path: str) -> str | None:
    """Extract canonical patient identifier (e.g. `patient00001`) from a CheXpert path."""
    match = PATIENT_ID_RE.search(image_path.replace("\\", "/"))
    return match.group(1).lower() if match else None


def parse_raw_chexpert_label(raw_value: str | None) -> int:
    """Convert raw CheXpert CSV cell (`1.0`, `0.0`, `-1.0`, or blank) into `1`, `0`, or `-1`.

    Unmentioned/blank observations follow CheXpert convention (`0`). Uncertain (`-1.0`) is
    preserved explicitly as `-1` so training and evaluation policies can apply U-Ignore or U-Zeros.
    """
    if raw_value is None:
        return 0
    stripped = raw_value.strip()
    if stripped == "":
        return 0
    val = float(stripped)
    if val == 1.0:
        return 1
    if val == 0.0:
        return 0
    if val == -1.0:
        return -1
    raise ValueError(f"Unexpected CheXpert observation value: {raw_value!r}")


def resolve_chexpert_image_path(raw_path: str, dataset_root: Path) -> tuple[Path, str]:
    """Resolve raw CSV `Path` against `dataset_root`, returning `(abs_path, rel_posix_path)`."""
    rel = Path(raw_path.strip().replace("\\", "/"))
    candidates = [dataset_root / rel]
    if len(rel.parts) > 1:
        candidates.append(dataset_root / Path(*rel.parts[1:]))

    for candidate in candidates:
        if candidate.is_file():
            resolved = candidate.resolve()
            try:
                rel_to_root = resolved.relative_to(dataset_root.resolve()).as_posix()
            except ValueError:
                rel_to_root = resolved.as_posix()
            return resolved, rel_to_root

    fallback = candidates[0]
    try:
        rel_str = fallback.relative_to(dataset_root).as_posix()
    except ValueError:
        rel_str = rel.as_posix()
    return fallback, rel_str


def _validate_csv_header(fieldnames: list[str] | None, csv_path: Path) -> None:
    if not fieldnames:
        raise ValueError(f"Empty or unreadable CSV header in {csv_path}")
    missing_cols = [col for col in ("Path", *CHEXPERT_LABELS) if col not in fieldnames]
    if missing_cols:
        raise ValueError(f"{csv_path} is missing required columns: {missing_cols}")


def _ingest_csv(
    *,
    csv_path: Path,
    dataset_root: Path,
    frontal_only: bool,
    verify_files_exist: bool,
) -> tuple[list[tuple[str, dict[str, str | int]]], ParsedSplitStats]:
    stats = ParsedSplitStats()
    seen_paths: set[str] = set()
    records: list[tuple[str, dict[str, str | int]]] = []

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        _validate_csv_header(reader.fieldnames, csv_path)

        for row in reader:
            stats.total_rows += 1
            raw_path = (row.get("Path") or "").strip()
            view_raw = (row.get("Frontal/Lateral") or "").strip()
            view_norm = view_raw.lower()
            if view_norm == "frontal":
                stats.frontal_rows += 1
            elif view_norm == "lateral":
                stats.lateral_rows += 1
            else:
                stats.unknown_view_rows += 1

            if frontal_only and view_norm != "frontal":
                continue

            patient_id = extract_patient_id(raw_path)
            if not patient_id:
                stats.missing_patient_ids += 1
                continue

            abs_path, rel_path = resolve_chexpert_image_path(raw_path, dataset_root)
            if verify_files_exist and not abs_path.is_file():
                stats.missing_image_paths += 1
                continue

            norm_key = abs_path.as_posix().lower() if verify_files_exist else rel_path.lower()
            if norm_key in seen_paths:
                stats.duplicate_image_paths += 1
                continue
            seen_paths.add(norm_key)

            manifest_row: dict[str, str | int] = {"image_path": rel_path}
            for label in CHEXPERT_LABELS:
                manifest_row[label] = parse_raw_chexpert_label(row.get(label))

            records.append((patient_id, manifest_row))
            stats.accepted_rows += 1

    return records, stats


def compute_label_distribution(rows: list[dict[str, str | int]]) -> dict[str, dict[str, Any]]:
    """Compute positive, negative, uncertain counts and positive prevalence per CheXpert label."""
    dist: dict[str, dict[str, Any]] = {}
    for label in CHEXPERT_LABELS:
        counts = Counter(int(row[label]) for row in rows)
        pos = int(counts.get(1, 0))
        neg = int(counts.get(0, 0))
        unc = int(counts.get(-1, 0))
        known = pos + neg
        dist[label] = {
            "positive": pos,
            "negative": neg,
            "uncertain": unc,
            "known_total": known,
            "total": len(rows),
            "positive_prevalence_over_known": round(pos / known, 6) if known > 0 else 0.0,
            "positive_prevalence_over_all": round(pos / len(rows), 6) if rows else 0.0,
        }
    return dist


def _write_manifest(output_csv: Path, rows: list[dict[str, str | int]]) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["image_path", *CHEXPERT_LABELS]
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def prepare_chexpert_manifests(
    *,
    dataset_root: Path,
    train_csv: Path | None = None,
    valid_csv: Path | None = None,
    output_dir: Path,
    stats_output: Path | None = None,
    dev_fraction: float = 0.2,
    seed: int = 42,
    frontal_only: bool = True,
    verify_files_exist: bool = True,
) -> dict[str, Any]:
    """Prepare patient-disjoint train/dev manifests and separate official validation manifest."""
    if not 0.0 < dev_fraction < 1.0:
        raise ValueError("dev_fraction must be strictly between 0 and 1.")

    resolved_root = dataset_root.resolve()
    train_csv_path = (train_csv or (resolved_root / "train.csv")).resolve()
    valid_csv_path = (valid_csv or (resolved_root / "valid.csv")).resolve()

    if not train_csv_path.is_file():
        raise FileNotFoundError(f"Training CSV not found: {train_csv_path}")
    if not valid_csv_path.is_file():
        raise FileNotFoundError(f"Official validation CSV not found: {valid_csv_path}")

    train_records, train_stats = _ingest_csv(
        csv_path=train_csv_path,
        dataset_root=resolved_root,
        frontal_only=frontal_only,
        verify_files_exist=verify_files_exist,
    )
    valid_records, valid_stats = _ingest_csv(
        csv_path=valid_csv_path,
        dataset_root=resolved_root,
        frontal_only=frontal_only,
        verify_files_exist=verify_files_exist,
    )

    patient_to_rows: dict[str, list[dict[str, str | int]]] = {}
    for pid, row in train_records:
        patient_to_rows.setdefault(pid, []).append(row)

    unique_train_patients = sorted(patient_to_rows.keys())
    if len(unique_train_patients) < 2:
        raise ValueError("At least 2 unique patients are required to create a train/dev split.")

    rng = random.Random(seed)
    shuffled_patients = list(unique_train_patients)
    rng.shuffle(shuffled_patients)

    dev_patient_count = max(1, round(len(shuffled_patients) * dev_fraction))
    if dev_patient_count >= len(shuffled_patients):
        dev_patient_count = len(shuffled_patients) - 1

    dev_patients = set(shuffled_patients[:dev_patient_count])
    train_patients = set(shuffled_patients[dev_patient_count:])
    if train_patients & dev_patients:
        raise RuntimeError("Patient leakage detected between train and dev splits.")

    train_rows: list[dict[str, str | int]] = []
    dev_rows: list[dict[str, str | int]] = []
    for pid in unique_train_patients:
        if pid in dev_patients:
            dev_rows.extend(patient_to_rows[pid])
        else:
            train_rows.extend(patient_to_rows[pid])

    official_valid_rows = [row for _, row in valid_records]
    valid_patients = {pid for pid, _ in valid_records}

    train_out = output_dir / "chexpert_train_clean.csv"
    dev_out = output_dir / "chexpert_dev_clean.csv"
    valid_out = output_dir / "chexpert_official_valid_clean.csv"

    _write_manifest(train_out, train_rows)
    _write_manifest(dev_out, dev_rows)
    _write_manifest(valid_out, official_valid_rows)

    summary: dict[str, Any] = {
        "dataset_root": str(resolved_root),
        "train_csv": str(train_csv_path),
        "valid_csv": str(valid_csv_path),
        "labels": list(CHEXPERT_LABELS),
        "excluded_metadata_columns": list(METADATA_COLUMNS),
        "frontal_only": frontal_only,
        "seed": seed,
        "dev_fraction": dev_fraction,
        "counts": {
            "total_train_csv_records": train_stats.total_rows,
            "total_valid_csv_records": valid_stats.total_rows,
            "total_records": train_stats.total_rows + valid_stats.total_rows,
            "frontal_records": train_stats.frontal_rows + valid_stats.frontal_rows,
            "lateral_records": train_stats.lateral_rows + valid_stats.lateral_rows,
            "train_frontal_records": train_stats.frontal_rows,
            "train_lateral_records": train_stats.lateral_rows,
            "valid_frontal_records": valid_stats.frontal_rows,
            "valid_lateral_records": valid_stats.lateral_rows,
            "training_records": len(train_rows),
            "development_records": len(dev_rows),
            "official_validation_records": len(official_valid_rows),
            "unique_patients_train_split": len(train_patients),
            "unique_patients_dev_split": len(dev_patients),
            "unique_patients_official_valid": len(valid_patients),
            "unique_patients_total": len(train_patients | dev_patients | valid_patients),
            "patient_overlap_train_dev": len(train_patients & dev_patients),
            "missing_patient_ids": train_stats.missing_patient_ids + valid_stats.missing_patient_ids,
            "missing_image_paths": train_stats.missing_image_paths + valid_stats.missing_image_paths,
            "duplicate_paths": train_stats.duplicate_image_paths + valid_stats.duplicate_image_paths,
        },
        "manifests": {
            "train": str(train_out),
            "dev": str(dev_out),
            "official_valid": str(valid_out),
        },
        "label_distribution": {
            "train": compute_label_distribution(train_rows),
            "dev": compute_label_distribution(dev_rows),
            "official_valid": compute_label_distribution(official_valid_rows),
        },
    }

    if stats_output is not None:
        stats_output.parent.mkdir(parents=True, exist_ok=True)
        stats_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def print_summary(summary: dict[str, Any]) -> None:
    c = summary["counts"]
    print("=== CheXpert Manifest Preparation Summary ===")
    print(f"Dataset root:               {summary['dataset_root']}")
    print(f"Total CSV records:          {c['total_records']} (train={c['total_train_csv_records']}, valid={c['total_valid_csv_records']})")
    print(f"Frontal records:            {c['frontal_records']} (train={c['train_frontal_records']}, valid={c['valid_frontal_records']})")
    print(f"Lateral records:            {c['lateral_records']} (train={c['train_lateral_records']}, valid={c['valid_lateral_records']})")
    print(f"Training records (80%):     {c['training_records']} ({c['unique_patients_train_split']} patients)")
    print(f"Development records (20%):  {c['development_records']} ({c['unique_patients_dev_split']} patients)")
    print(f"Official valid records:     {c['official_validation_records']} ({c['unique_patients_official_valid']} patients)")
    print(f"Unique patients total:      {c['unique_patients_total']} (train/dev overlap={c['patient_overlap_train_dev']})")
    print(f"Missing patient IDs:        {c['missing_patient_ids']}")
    print(f"Missing image paths:        {c['missing_image_paths']}")
    print(f"Duplicate paths:            {c['duplicate_paths']}")
    print("\n--- Per-Label Counts in Training Split (80%) ---")
    for label in CHEXPERT_LABELS:
        d = summary["label_distribution"]["train"][label]
        print(
            f"  {label:28s} | pos={d['positive']:6d} | neg={d['negative']:6d} | "
            f"unc={d['uncertain']:6d} | prev={d['positive_prevalence_over_known']:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare patient-disjoint CheXpert manifests.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "CheXpert-v1.0-small",
        help="Directory containing CheXpert train.csv, valid.csv, and image subdirectories.",
    )
    parser.add_argument("--train-csv", type=Path, default=None)
    parser.add_argument("--valid-csv", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "manifests",
    )
    parser.add_argument(
        "--stats-output",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "reports" / "dataset_statistics.json",
    )
    parser.add_argument("--dev-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-lateral", action="store_true")
    parser.add_argument("--skip-file-check", action="store_true")
    args = parser.parse_args()

    summary = prepare_chexpert_manifests(
        dataset_root=args.dataset_root,
        train_csv=args.train_csv,
        valid_csv=args.valid_csv,
        output_dir=args.output_dir,
        stats_output=args.stats_output,
        dev_fraction=args.dev_fraction,
        seed=args.seed,
        frontal_only=not args.include_lateral,
        verify_files_exist=not args.skip_file_check,
    )
    print_summary(summary)


if __name__ == "__main__":
    main()

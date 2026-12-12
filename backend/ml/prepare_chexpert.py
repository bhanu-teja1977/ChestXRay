"""Convert Stanford CheXpert CSV annotations into platform training/evaluation manifests.

This script DOES NOT download or redistribute CheXpert images and DOES NOT train any model.
Download CheXpert directly after accepting the Stanford AIMI Research Use Agreement:
  https://stanfordmlgroup.github.io/competitions/chexpert/
  https://stanford.redivis.com/datasets/5yyj-1a9f6ap0x
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ml.constants import CHEXPERT_LABELS, NIH14_LABELS

# Classic CheXpert mixed uncertainty mapping (Irvin et al., 2019)
U_ONES_MIXED_CLASSES = {
    "Atelectasis",
    "Edema",
    "Consolidation",
    "Cardiomegaly",
    "Pleural Effusion",
}

# Mapping from explicit NIH14_LABELS schema to closest CheXpert source columns (optional legacy mode)
NIH14_TO_CHEXPERT_SOURCE: dict[str, list[str]] = {
    "Atelectasis": ["Atelectasis"],
    "Cardiomegaly": ["Cardiomegaly"],
    "Effusion": ["Pleural Effusion"],
    "Infiltration": ["Lung Opacity"],
    "Mass": ["Lung Lesion"],
    "Nodule": ["Lung Lesion"],
    "Pneumonia": ["Pneumonia"],
    "Pneumothorax": ["Pneumothorax"],
    "Consolidation": ["Consolidation"],
    "Edema": ["Edema"],
    "Emphysema": [],
    "Fibrosis": [],
    "Pleural_Thickening": ["Pleural Other"],
    "Hernia": [],
}


def _resolve_binary_label(
    raw_val: str | None,
    *,
    col_name: str,
    uncertainty_policy: str,
) -> int:
    if raw_val is None or raw_val.strip() == "":
        return 0
    val = float(raw_val.strip())
    if val == 1.0:
        return 1
    if val == 0.0:
        return 0
    if val == -1.0:
        if uncertainty_policy == "u-ones":
            return 1
        if uncertainty_policy == "u-zeros":
            return 0
        if uncertainty_policy == "u-mixed":
            return 1 if col_name in U_ONES_MIXED_CLASSES else 0
        raise ValueError(f"Unsupported uncertainty policy: {uncertainty_policy}")
    return 0


def _resolve_image_path(raw_path: str, dataset_root: Path) -> Path:
    rel = Path(raw_path.strip())
    candidate = dataset_root / rel
    if candidate.exists():
        return candidate.resolve()
    # Handle CheXpert CSV paths that already begin with "CheXpert-v1.0-small/" when root IS that folder
    if len(rel.parts) > 1:
        stripped = dataset_root / Path(*rel.parts[1:])
        if stripped.exists():
            return stripped.resolve()
    return candidate


def convert_chexpert_csv(
    *,
    input_csv: Path,
    output_csv: Path,
    dataset_root: Path,
    label_schema: str = "chexpert14",
    uncertainty_policy: str = "u-mixed",
    frontal_only: bool = True,
    verify_files_exist: bool = True,
) -> int:
    """Convert CheXpert CSV rows into a clean manifest CSV and return written row count."""
    target_labels = CHEXPERT_LABELS if label_schema == "chexpert14" else NIH14_LABELS
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with (
        input_csv.open("r", encoding="utf-8", newline="") as in_handle,
        output_csv.open("w", encoding="utf-8", newline="") as out_handle,
    ):
        reader = csv.DictReader(in_handle)
        if not reader.fieldnames:
            raise ValueError(f"Empty or invalid CSV header in {input_csv}")

        path_col = "Path" if "Path" in reader.fieldnames else "Study"
        if path_col not in reader.fieldnames:
            raise ValueError(f"Expected 'Path' or 'Study' column in {input_csv}")

        writer = csv.DictWriter(out_handle, fieldnames=["image_path", *target_labels])
        writer.writeheader()

        for row in reader:
            if frontal_only and row.get("Frontal/Lateral", "Frontal").strip() != "Frontal":
                continue

            resolved = _resolve_image_path(row[path_col], dataset_root)
            if verify_files_exist and not resolved.is_file():
                continue

            out_row: dict[str, str | int] = {"image_path": str(resolved)}
            if label_schema == "chexpert14":
                for lbl in CHEXPERT_LABELS:
                    out_row[lbl] = _resolve_binary_label(
                        row.get(lbl), col_name=lbl, uncertainty_policy=uncertainty_policy
                    )
            else:
                for lbl in NIH14_LABELS:
                    sources = NIH14_TO_CHEXPERT_SOURCE[lbl]
                    out_row[lbl] = max(
                        (
                            _resolve_binary_label(
                                row.get(src), col_name=src, uncertainty_policy=uncertainty_policy
                            )
                            for src in sources
                        ),
                        default=0,
                    )
            writer.writerow(out_row)
            written += 1

    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare CheXpert CSV manifest for Chest X-ray Intelligence Platform."
    )
    parser.add_argument("--input-csv", type=Path, required=True, help="CheXpert train.csv or valid.csv")
    parser.add_argument("--output-csv", type=Path, required=True, help="Output manifest CSV path")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Root directory where CheXpert archive was extracted locally",
    )
    parser.add_argument(
        "--label-schema",
        choices=["chexpert14", "nih14_compat"],
        default="chexpert14",
    )
    parser.add_argument(
        "--uncertainty-policy",
        choices=["u-mixed", "u-ones", "u-zeros"],
        default="u-mixed",
    )
    parser.add_argument("--include-lateral", action="store_true")
    parser.add_argument("--skip-file-check", action="store_true")
    args = parser.parse_args()

    count = convert_chexpert_csv(
        input_csv=args.input_csv,
        output_csv=args.output_csv,
        dataset_root=args.dataset_root,
        label_schema=args.label_schema,
        uncertainty_policy=args.uncertainty_policy,
        frontal_only=not args.include_lateral,
        verify_files_exist=not args.skip_file_check,
    )
    print(f"Wrote {count} rows to {args.output_csv} (schema={args.label_schema})")


if __name__ == "__main__":
    main()

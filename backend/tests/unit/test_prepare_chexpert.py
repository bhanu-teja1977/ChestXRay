"""Unit tests for Stanford CheXpert CSV manifest preparation."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

from app.ml.constants import CHEXPERT_LABELS
from ml.prepare_chexpert import convert_chexpert_csv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prepare_chexpert import prepare_chexpert_manifests  # noqa: E402


def test_prepare_chexpert_manifests_patient_split_and_checks(tmp_path: Path) -> None:
    ds_root = tmp_path / "CheXpert-v1.0-small"
    fieldnames = ["Path", "Sex", "Age", "Frontal/Lateral", "AP/PA", *CHEXPERT_LABELS]

    def _touch(rel_path: str) -> Path:
        p = ds_root / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"img")
        return p

    # 5 patients with multiple studies; include duplicate, lateral, missing file, and missing patient id
    p1_s1 = "CheXpert-v1.0-small/train/patient00001/study1/view1_frontal.jpg"
    p1_s2 = "CheXpert-v1.0-small/train/patient00001/study2/view1_frontal.jpg"
    p1_lat = "CheXpert-v1.0-small/train/patient00001/study1/view2_lateral.jpg"
    p2_s1 = "CheXpert-v1.0-small/train/patient00002/study1/view1_frontal.jpg"
    p3_s1 = "CheXpert-v1.0-small/train/patient00003/study1/view1_frontal.jpg"
    p4_s1 = "CheXpert-v1.0-small/train/patient00004/study1/view1_frontal.jpg"
    p5_s1 = "CheXpert-v1.0-small/train/patient00005/study1/view1_frontal.jpg"
    missing_p6 = "CheXpert-v1.0-small/train/patient00006/study1/view1_frontal.jpg"
    bad_pid = "CheXpert-v1.0-small/train/unknown_folder/study1/view1_frontal.jpg"

    for rel in [p1_s1, p1_s2, p1_lat, p2_s1, p3_s1, p4_s1, p5_s1, bad_pid]:
        _touch(rel.replace("CheXpert-v1.0-small/", ""))

    val_rel = "CheXpert-v1.0-small/valid/patient64541/study1/view1_frontal.jpg"
    _touch(val_rel.replace("CheXpert-v1.0-small/", ""))

    train_csv = ds_root / "train.csv"
    with train_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({"Path": p1_s1, "Sex": "Female", "Age": "60", "Frontal/Lateral": "Frontal", "AP/PA": "AP", "Cardiomegaly": "-1.0", "Pleural Effusion": "1.0"})
        writer.writerow({"Path": p1_s2, "Sex": "Female", "Age": "60", "Frontal/Lateral": "Frontal", "AP/PA": "AP", "Cardiomegaly": "0.0", "No Finding": "1.0"})
        writer.writerow({"Path": p1_s1, "Sex": "Female", "Age": "60", "Frontal/Lateral": "Frontal", "AP/PA": "AP", "Cardiomegaly": "-1.0"})  # duplicate
        writer.writerow({"Path": p1_lat, "Sex": "Female", "Age": "60", "Frontal/Lateral": "Lateral", "AP/PA": ""})
        writer.writerow({"Path": p2_s1, "Sex": "Male", "Age": "55", "Frontal/Lateral": "Frontal", "AP/PA": "PA", "Edema": "1.0"})
        writer.writerow({"Path": p3_s1, "Sex": "Male", "Age": "45", "Frontal/Lateral": "Frontal", "AP/PA": "AP", "Atelectasis": "-1.0"})
        writer.writerow({"Path": p4_s1, "Sex": "Female", "Age": "70", "Frontal/Lateral": "Frontal", "AP/PA": "AP", "Lung Opacity": "1.0"})
        writer.writerow({"Path": p5_s1, "Sex": "Male", "Age": "50", "Frontal/Lateral": "Frontal", "AP/PA": "PA", "Support Devices": "1.0"})
        writer.writerow({"Path": missing_p6, "Sex": "Male", "Age": "40", "Frontal/Lateral": "Frontal", "AP/PA": "AP", "Fracture": "1.0"})
        writer.writerow({"Path": bad_pid, "Sex": "Male", "Age": "40", "Frontal/Lateral": "Frontal", "AP/PA": "AP"})

    valid_csv = ds_root / "valid.csv"
    with valid_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({"Path": val_rel, "Sex": "Male", "Age": "73", "Frontal/Lateral": "Frontal", "AP/PA": "AP", "Cardiomegaly": "1.0"})

    out_dir = tmp_path / "data" / "manifests"
    stats_path = tmp_path / "artifacts" / "reports" / "dataset_statistics.json"
    summary = prepare_chexpert_manifests(
        dataset_root=ds_root,
        output_dir=out_dir,
        stats_output=stats_path,
        dev_fraction=0.2,
        seed=42,
    )

    counts = summary["counts"]
    assert counts["patient_overlap_train_dev"] == 0
    assert counts["lateral_records"] == 1
    assert counts["missing_image_paths"] == 1
    assert counts["missing_patient_ids"] == 1
    assert counts["duplicate_paths"] == 1
    assert counts["training_records"] + counts["development_records"] == 6
    assert counts["official_validation_records"] == 1
    assert stats_path.is_file()

    # Verify exact header, metadata exclusion, and raw -1 preservation
    with (out_dir / "chexpert_train_clean.csv").open("r", encoding="utf-8") as f:
        train_reader = csv.DictReader(f)
        assert train_reader.fieldnames == ["image_path", *CHEXPERT_LABELS]
        train_rows = list(train_reader)
    with (out_dir / "chexpert_dev_clean.csv").open("r", encoding="utf-8") as f:
        dev_rows = list(csv.DictReader(f))

    train_pids = {r["image_path"].split("/")[1] for r in train_rows}
    dev_pids = {r["image_path"].split("/")[1] for r in dev_rows}
    assert not (train_pids & dev_pids)
    all_rows = train_rows + dev_rows
    p1_rows = [r for r in all_rows if "patient00001/study1" in r["image_path"]]
    assert len(p1_rows) == 1
    assert p1_rows[0]["Cardiomegaly"] == "-1"
    assert p1_rows[0]["Pleural Effusion"] == "1"


def test_convert_chexpert_csv_handles_uncertainty_and_frontal_filter(tmp_path: Path) -> None:
    ds_root = tmp_path / "chexpert"
    img_frontal = ds_root / "CheXpert-v1.0-small" / "train" / "patient00001" / "study1" / "view1_frontal.jpg"
    img_lateral = ds_root / "CheXpert-v1.0-small" / "train" / "patient00001" / "study1" / "view2_lateral.jpg"
    img_frontal.parent.mkdir(parents=True, exist_ok=True)
    img_frontal.write_bytes(b"stub")
    img_lateral.write_bytes(b"stub")

    in_csv = tmp_path / "train.csv"
    fieldnames = ["Path", "Sex", "Age", "Frontal/Lateral", "AP/PA", *CHEXPERT_LABELS]
    with in_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "Path": "CheXpert-v1.0-small/train/patient00001/study1/view1_frontal.jpg",
                "Sex": "Female",
                "Age": "62",
                "Frontal/Lateral": "Frontal",
                "AP/PA": "AP",
                "Cardiomegaly": "-1.0",
                "Pneumonia": "-1.0",
                "Pleural Effusion": "1.0",
                "Atelectasis": "0.0",
            }
        )
        writer.writerow(
            {
                "Path": "CheXpert-v1.0-small/train/patient00001/study1/view2_lateral.jpg",
                "Sex": "Female",
                "Age": "62",
                "Frontal/Lateral": "Lateral",
                "AP/PA": "",
                "Cardiomegaly": "1.0",
            }
        )

    out_csv = tmp_path / "manifest_chexpert14.csv"
    count = convert_chexpert_csv(
        input_csv=in_csv,
        output_csv=out_csv,
        dataset_root=ds_root,
        label_schema="chexpert14",
        uncertainty_policy="u-mixed",
        frontal_only=True,
    )
    assert count == 1

    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["image_path"] == str(img_frontal.resolve())
    # u-mixed maps Cardiomegaly (-1) -> 1, Pneumonia (-1) -> 0, Pleural Effusion (1) -> 1
    assert rows[0]["Cardiomegaly"] == "1"
    assert rows[0]["Pneumonia"] == "0"
    assert rows[0]["Pleural Effusion"] == "1"

    out_nih = tmp_path / "manifest_nih.csv"
    count_nih = convert_chexpert_csv(
        input_csv=in_csv,
        output_csv=out_nih,
        dataset_root=ds_root,
        label_schema="nih14_compat",
        uncertainty_policy="u-ones",
        frontal_only=False,
    )
    assert count_nih == 2
    with out_nih.open("r", encoding="utf-8", newline="") as handle:
        nih_rows = list(csv.DictReader(handle))
    assert nih_rows[0]["Effusion"] == "1"
    assert nih_rows[0]["Pneumonia"] == "1"

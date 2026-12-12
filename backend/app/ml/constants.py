"""Shared constants, pathology labels, and clinical disclaimers."""

from __future__ import annotations

# Canonical CheXpert 14-observation label list (strict order across training, checkpoints, inference, and UI)
CHEXPERT_LABELS: list[str] = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]

# Legacy NIH ChestX-ray14 schema preserved only as an explicit separate dataset configuration
NIH14_LABELS: list[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]

# Default canonical platform label list aligned with CheXpert-v1.0-small
CXR_LABELS: list[str] = list(CHEXPERT_LABELS)

INPUT_IMAGE_SIZE: tuple[int, int] = (224, 224)
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

AI_CLINICAL_DISCLAIMER: str = (
    "AI-assisted clinical decision support output only. This result is NOT an autonomous "
    "medical diagnosis and must be interpreted and verified by a qualified healthcare professional."
)

INTEGRATION_TEST_WARNING: str = (
    "INTEGRATION TEST MODE (CONTROLLED TEST DOUBLE): Generated with deterministic un-trained "
    "weights solely for software verification. Do NOT interpret as real clinical probabilities."
)

GRADCAM_DISCLAIMER: str = (
    "Grad-CAM visualizes regions contributing to model class activation for explainability. "
    "It is an approximate spatial attribution aid and NOT precise anatomical lesion segmentation."
)


def default_thresholds(
    value: float = 0.5,
    labels: list[str] | None = None,
) -> dict[str, float]:
    """Return a per-class probability threshold map initialized to `value`."""
    target_labels = labels or CXR_LABELS
    return {label: value for label in target_labels}

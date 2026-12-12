"""Strict checkpoint loading and honest model availability tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from app.core.config import Settings
from app.ml.constants import (
    CHEXPERT_LABELS,
    CXR_LABELS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_IMAGE_SIZE,
    NIH14_LABELS,
    default_thresholds,
)
from app.ml.models import DenseNet121CXR, SwinTransformerCXR


@dataclass
class ModelRuntimeStatus:
    model_name: str
    architecture: str
    model_version: str
    runtime_mode: str
    inference_available: bool
    is_trained: bool
    is_mock_or_test_mode: bool
    pretrained_backbone_only: bool
    checkpoint_exists: bool
    training_dataset: str | None
    status_code: str
    message: str
    instructions: str
    labels: list[str] = field(default_factory=lambda: list(CXR_LABELS))
    thresholds: dict[str, float] = field(default_factory=default_thresholds)


@dataclass
class LoadedPrimaryModel:
    model: DenseNet121CXR | None
    status: ModelRuntimeStatus


def _parse_thresholds(
    raw_thresholds: Any,
    default_value: float,
    labels: list[str] | None = None,
) -> dict[str, float]:
    target_labels = labels or CXR_LABELS
    thresholds = {label: default_value for label in target_labels}
    if isinstance(raw_thresholds, dict):
        for label in target_labels:
            val = raw_thresholds.get(label)
            if isinstance(val, int | float) and 0.0 < float(val) < 1.0:
                thresholds[label] = float(val)
    return thresholds


def _validate_checkpoint_labels(raw_labels: Any, training_dataset: Any) -> list[str]:
    if not isinstance(raw_labels, list) or not raw_labels or not all(isinstance(x, str) for x in raw_labels):
        raise ValueError("Checkpoint must define a non-empty list of string pathology 'labels'.")

    labels = list(raw_labels)
    dataset_str = str(training_dataset or "").lower()
    if "chexpert" in dataset_str:
        if labels != CHEXPERT_LABELS:
            raise ValueError(
                "CheXpert checkpoint labels do not match canonical CHEXPERT_LABELS ordering."
            )
        return labels

    if labels not in (CHEXPERT_LABELS, NIH14_LABELS):
        raise ValueError(
            "Checkpoint labels must match canonical CHEXPERT_LABELS or explicit NIH14_LABELS schema."
        )
    return labels


def _validate_preprocessing_metadata(payload: dict[str, Any]) -> None:
    if "input_size" in payload and list(payload["input_size"]) != list(INPUT_IMAGE_SIZE):
        raise ValueError(
            f"Checkpoint input_size {payload['input_size']} does not match {list(INPUT_IMAGE_SIZE)}."
        )
    if "normalization_mean" in payload:
        mean = [round(float(x), 4) for x in payload["normalization_mean"]]
        if mean != [round(x, 4) for x in IMAGENET_MEAN]:
            raise ValueError(f"Checkpoint normalization_mean {mean} does not match ImageNet mean.")
    if "normalization_std" in payload:
        std = [round(float(x), 4) for x in payload["normalization_std"]]
        if std != [round(x, 4) for x in IMAGENET_STD]:
            raise ValueError(f"Checkpoint normalization_std {std} does not match ImageNet std.")


def resolve_torch_device(device_spec: str) -> torch.device:
    """Resolve configured inference device ('auto', 'cpu', 'cuda', or 'cuda:<idx>')."""
    normalized = (device_spec or "auto").strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(
            f"MODEL_DEVICE={device_spec!r} requested, but CUDA is unavailable on this host. "
            "Set MODEL_DEVICE=cpu or auto."
        )
    return torch.device(normalized)


def _load_verified_checkpoint(
    checkpoint_path: Path,
    expected_arch: str,
    device: torch.device,
    default_threshold: float,
) -> tuple[dict[str, Any], dict[str, float]]:
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError("Checkpoint file does not match required dictionary format with state_dict.")
    if payload.get("trained_for_cxr") is not True:
        raise ValueError(
            "Checkpoint is missing trained_for_cxr=True flag; refusing to treat unverified weights as trained."
        )
    if payload.get("pretrained_imagenet_only") is True:
        raise ValueError(
            "Checkpoint is marked pretrained_imagenet_only=True and is not fine-tuned for CXR classification."
        )
    arch = payload.get("architecture")
    if arch != expected_arch:
        raise ValueError(f"Checkpoint architecture {arch!r} does not match expected {expected_arch!r}.")
    labels = _validate_checkpoint_labels(payload.get("labels"), payload.get("training_dataset"))
    _validate_preprocessing_metadata(payload)
    thresholds = _parse_thresholds(payload.get("thresholds"), default_threshold, labels=labels)
    return payload, thresholds


def load_primary_model(settings: Settings) -> LoadedPrimaryModel:
    """Load the primary DenseNet-121 model respecting strict vs integration_test mode."""
    with torch.inference_mode(mode=False):
        return _load_primary_model_impl(settings)


def _load_primary_model_impl(settings: Settings) -> LoadedPrimaryModel:
    ckpt_path = settings.resolved_densenet_checkpoint
    instructions = (
        "Provide a fine-tuned DenseNet-121 CXR checkpoint at the configured MODEL_CHECKPOINT_PATH "
        "with trained_for_cxr=True metadata (see docs/MODEL_WEIGHTS_GUIDE.md). "
        "For software integration testing only, set MODEL_RUNTIME_MODE=integration_test."
    )

    if ckpt_path.exists():
        try:
            device = resolve_torch_device(settings.MODEL_DEVICE)
            payload, thresholds = _load_verified_checkpoint(
                ckpt_path,
                expected_arch="densenet121",
                device=device,
                default_threshold=settings.DEFAULT_CLASSIFICATION_THRESHOLD,
            )
            labels = list(payload.get("labels") or CXR_LABELS)
            model = DenseNet121CXR(num_classes=len(labels), use_imagenet_init=False)
            model.load_state_dict(payload["state_dict"], strict=True)
            model.to(device)
            model.eval()
            best_epoch = payload.get("best_epoch")
            if isinstance(best_epoch, int) and best_epoch > 0:
                status_message = (
                    f"Trained Chest X-ray DenseNet-121 checkpoint loaded (intermediate research "
                    f"checkpoint, best_epoch={best_epoch}; not clinically validated)."
                )
            else:
                status_message = "Trained Chest X-ray DenseNet-121 checkpoint loaded and ready."
            return LoadedPrimaryModel(
                model=model,
                status=ModelRuntimeStatus(
                    model_name="DenseNet-121",
                    architecture="densenet121",
                    model_version=str(payload.get("model_version", "densenet121-cxr-custom")),
                    runtime_mode=settings.MODEL_RUNTIME_MODE,
                    inference_available=True,
                    is_trained=True,
                    is_mock_or_test_mode=False,
                    pretrained_backbone_only=False,
                    checkpoint_exists=True,
                    training_dataset=payload.get("training_dataset"),
                    status_code="TRAINED_CHECKPOINT_READY",
                    message=status_message,
                    instructions=instructions,
                    labels=labels,
                    thresholds=thresholds,
                ),
            )
        except Exception as exc:
            return LoadedPrimaryModel(
                model=None,
                status=ModelRuntimeStatus(
                    model_name="DenseNet-121",
                    architecture="densenet121",
                    model_version="unavailable",
                    runtime_mode=settings.MODEL_RUNTIME_MODE,
                    inference_available=False,
                    is_trained=False,
                    is_mock_or_test_mode=False,
                    pretrained_backbone_only=False,
                    checkpoint_exists=True,
                    training_dataset=None,
                    status_code="INVALID_OR_UNVERIFIED_CHECKPOINT",
                    message=f"Checkpoint verification failed: {exc}",
                    instructions=instructions,
                    thresholds=default_thresholds(settings.DEFAULT_CLASSIFICATION_THRESHOLD),
                ),
            )

    if settings.MODEL_RUNTIME_MODE == "integration_test":
        device = resolve_torch_device(settings.MODEL_DEVICE)
        gen = torch.Generator(device="cpu").manual_seed(42)
        model = DenseNet121CXR(num_classes=len(CXR_LABELS), use_imagenet_init=False)
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, torch.nn.Conv2d | torch.nn.Linear):
                    torch.nn.init.kaiming_normal_(
                        module.weight, mode="fan_out", nonlinearity="relu", generator=gen
                    )
                    if module.bias is not None:
                        module.bias.zero_()
                elif isinstance(module, torch.nn.BatchNorm2d):
                    module.weight.fill_(1.0)
                    module.bias.zero_()
                    if module.running_mean is not None:
                        module.running_mean.zero_()
                    if module.running_var is not None:
                        module.running_var.fill_(1.0)
        model.to(device)
        model.eval()
        return LoadedPrimaryModel(
            model=model,
            status=ModelRuntimeStatus(
                model_name="DenseNet-121 (Integration Test Double)",
                architecture="densenet121",
                model_version="densenet121-test-double-v1",
                runtime_mode="integration_test",
                inference_available=True,
                is_trained=False,
                is_mock_or_test_mode=True,
                pretrained_backbone_only=False,
                checkpoint_exists=False,
                training_dataset=None,
                status_code="INTEGRATION_TEST_DOUBLE_ACTIVE",
                message=(
                    "Running in controlled integration_test mode with deterministic un-trained "
                    "DenseNet-121 weights. Outputs are non-clinical software test artifacts."
                ),
                instructions=instructions,
                thresholds=default_thresholds(settings.DEFAULT_CLASSIFICATION_THRESHOLD),
            ),
        )

    return LoadedPrimaryModel(
        model=None,
        status=ModelRuntimeStatus(
            model_name="DenseNet-121",
            architecture="densenet121",
            model_version="unavailable",
            runtime_mode="strict",
            inference_available=False,
            is_trained=False,
            is_mock_or_test_mode=False,
            pretrained_backbone_only=False,
            checkpoint_exists=False,
            training_dataset=None,
            status_code="UNAVAILABLE_NO_TRAINED_CHECKPOINT",
            message=(
                "Trained Chest X-ray DenseNet-121 checkpoint is unavailable. "
                "Inference is disabled in strict mode to prevent fabricated predictions."
            ),
            instructions=instructions,
            thresholds=default_thresholds(settings.DEFAULT_CLASSIFICATION_THRESHOLD),
        ),
    )


def inspect_comparison_swin_status(settings: Settings) -> ModelRuntimeStatus:
    """Inspect whether the Swin Transformer comparison checkpoint is available and trained."""
    ckpt_path = settings.resolved_swin_checkpoint
    instructions = (
        "Train the Swin-T comparison model via `ml/train.py --model swin_t` and place the "
        "verified checkpoint at SWIN_CHECKPOINT_PATH."
    )
    if not ckpt_path.exists():
        return ModelRuntimeStatus(
            model_name="Swin Transformer (swin_t)",
            architecture="swin_t",
            model_version="unavailable",
            runtime_mode=settings.MODEL_RUNTIME_MODE,
            inference_available=False,
            is_trained=False,
            is_mock_or_test_mode=False,
            pretrained_backbone_only=False,
            checkpoint_exists=False,
            training_dataset=None,
            status_code="UNAVAILABLE_NO_TRAINED_CHECKPOINT",
            message="Swin Transformer comparison model has not been trained or checkpoint is absent.",
            instructions=instructions,
            thresholds=default_thresholds(settings.DEFAULT_CLASSIFICATION_THRESHOLD),
        )

    try:
        device = resolve_torch_device(settings.MODEL_DEVICE)
        payload, thresholds = _load_verified_checkpoint(
            ckpt_path,
            expected_arch="swin_t",
            device=device,
            default_threshold=settings.DEFAULT_CLASSIFICATION_THRESHOLD,
        )
        # Validate architecture loads cleanly
        model = SwinTransformerCXR(num_classes=len(payload.get("labels") or CXR_LABELS))
        model.load_state_dict(payload["state_dict"], strict=True)
        return ModelRuntimeStatus(
            model_name="Swin Transformer (swin_t)",
            architecture="swin_t",
            model_version=str(payload.get("model_version", "swin-t-cxr-custom")),
            runtime_mode=settings.MODEL_RUNTIME_MODE,
            inference_available=True,
            is_trained=True,
            is_mock_or_test_mode=False,
            pretrained_backbone_only=False,
            checkpoint_exists=True,
            training_dataset=payload.get("training_dataset"),
            status_code="TRAINED_CHECKPOINT_READY",
            message="Trained Swin-T comparison checkpoint verified.",
            instructions=instructions,
            labels=list(payload.get("labels") or CXR_LABELS),
            thresholds=thresholds,
        )
    except Exception as exc:
        return ModelRuntimeStatus(
            model_name="Swin Transformer (swin_t)",
            architecture="swin_t",
            model_version="unavailable",
            runtime_mode=settings.MODEL_RUNTIME_MODE,
            inference_available=False,
            is_trained=False,
            is_mock_or_test_mode=False,
            pretrained_backbone_only=False,
            checkpoint_exists=True,
            training_dataset=None,
            status_code="INVALID_OR_UNVERIFIED_CHECKPOINT",
            message=f"Swin-T checkpoint verification failed: {exc}",
            instructions=instructions,
            thresholds=default_thresholds(settings.DEFAULT_CLASSIFICATION_THRESHOLD),
        )

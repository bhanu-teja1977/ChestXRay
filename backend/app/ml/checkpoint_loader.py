"""Strict checkpoint loading and honest model availability tracking."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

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

if TYPE_CHECKING:
    import torch

    from app.ml.models import DenseNet121CXR, SwinTransformerCXR

ModelArchitecture = Literal["densenet121", "swin_t"]


def is_ml_runtime_available() -> bool:
    """Return True when PyTorch and torchvision are importable in this runtime."""
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("torchvision") is not None
    )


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
    parameter_count: int | None = None
    best_epoch: int | None = None
    best_dev_loss: float | None = None
    validation_metrics: dict[str, float] | None = None


@dataclass
class LoadedModel:
    model: DenseNet121CXR | SwinTransformerCXR | None
    status: ModelRuntimeStatus


LoadedPrimaryModel = LoadedModel


def infer_architecture_from_metadata(model_name: str, model_version: str) -> ModelArchitecture:
    """Resolve canonical model architecture key stored in DB/metadata strings."""
    combined = f"{model_name} {model_version}".lower()
    if "swin" in combined:
        return "swin_t"
    return "densenet121"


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
    import torch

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
    import torch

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


def _extract_validation_metrics(raw_metrics: Any) -> dict[str, float] | None:
    if not isinstance(raw_metrics, dict):
        return None
    cleaned: dict[str, float] = {}
    for key, value in raw_metrics.items():
        if isinstance(value, int | float):
            cleaned[str(key)] = float(value)
    return cleaned or None


def _init_deterministic_test_double(
    architecture: ModelArchitecture,
    device: torch.device,
) -> DenseNet121CXR | SwinTransformerCXR:
    import torch

    from app.ml.models import DenseNet121CXR, SwinTransformerCXR

    gen = torch.Generator(device="cpu").manual_seed(42)
    model: DenseNet121CXR | SwinTransformerCXR = (
        DenseNet121CXR(num_classes=len(CXR_LABELS), use_imagenet_init=False)
        if architecture == "densenet121"
        else SwinTransformerCXR(num_classes=len(CXR_LABELS), use_imagenet_init=False)
    )
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.Conv2d | torch.nn.Linear):
                torch.nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu", generator=gen
                )
                if module.bias is not None:
                    module.bias.zero_()
            elif isinstance(module, torch.nn.BatchNorm2d | torch.nn.LayerNorm):
                if module.weight is not None:
                    module.weight.fill_(1.0)
                if module.bias is not None:
                    module.bias.zero_()
                if isinstance(module, torch.nn.BatchNorm2d):
                    if module.running_mean is not None:
                        module.running_mean.zero_()
                    if module.running_var is not None:
                        module.running_var.fill_(1.0)
    model.to(device)
    model.eval()
    return model


def load_model(settings: Settings, architecture: ModelArchitecture) -> LoadedModel:
    """Load DenseNet-121 or Swin-T respecting strict vs integration_test mode."""
    if not is_ml_runtime_available():
        display_name = "DenseNet-121" if architecture == "densenet121" else "Swin Transformer (swin_t)"
        ckpt_path = (
            settings.resolved_densenet_checkpoint
            if architecture == "densenet121"
            else settings.resolved_swin_checkpoint
        )
        return LoadedModel(
            model=None,
            status=ModelRuntimeStatus(
                model_name=display_name,
                architecture=architecture,
                model_version="unavailable",
                runtime_mode=settings.MODEL_RUNTIME_MODE,
                inference_available=False,
                is_trained=False,
                is_mock_or_test_mode=False,
                pretrained_backbone_only=False,
                checkpoint_exists=ckpt_path.exists(),
                training_dataset=None,
                status_code="UNAVAILABLE_ML_RUNTIME",
                message=(
                    f"{display_name} PyTorch runtime is unavailable in this zero-cost serverless "
                    "deployment (PyTorch + dual checkpoints exceed serverless bundle/RAM limits). "
                    "Attach a >= 2 GB Docker/ARM64 worker (see deploy/oci/) to enable AI scoring."
                ),
                instructions=(
                    "Run the backend container with PyTorch dependencies and verified checkpoints "
                    "(see Dockerfile and deploy/oci/docker-compose.oci.yml)."
                ),
                thresholds=default_thresholds(settings.DEFAULT_CLASSIFICATION_THRESHOLD),
            ),
        )

    import torch

    with torch.inference_mode(mode=False):
        return _load_model_impl(settings, architecture)


def _load_model_impl(settings: Settings, architecture: ModelArchitecture) -> LoadedModel:
    if architecture == "densenet121":
        ckpt_path = settings.resolved_densenet_checkpoint
        display_name = "DenseNet-121"
        test_double_name = "DenseNet-121 (Integration Test Double)"
        test_double_version = "densenet121-test-double-v1"
        instructions = (
            "Provide a fine-tuned DenseNet-121 CXR checkpoint at the configured MODEL_CHECKPOINT_PATH "
            "with trained_for_cxr=True metadata (see docs/MODEL_WEIGHTS_GUIDE.md). "
            "For software integration testing only, set MODEL_RUNTIME_MODE=integration_test."
        )
    elif architecture == "swin_t":
        ckpt_path = settings.resolved_swin_checkpoint
        display_name = "Swin Transformer (swin_t)"
        test_double_name = "Swin Transformer (swin_t Integration Test Double)"
        test_double_version = "swin_t-test-double-v1"
        instructions = (
            "Provide a fine-tuned Swin-T CXR checkpoint at the configured SWIN_CHECKPOINT_PATH "
            "with trained_for_cxr=True metadata. "
            "For software integration testing only, set MODEL_RUNTIME_MODE=integration_test."
        )
    else:
        raise ValueError(f"Unsupported model architecture: {architecture!r}")

    if ckpt_path.exists():
        try:
            device = resolve_torch_device(settings.MODEL_DEVICE)
            payload, thresholds = _load_verified_checkpoint(
                ckpt_path,
                expected_arch=architecture,
                device=device,
                default_threshold=settings.DEFAULT_CLASSIFICATION_THRESHOLD,
            )
            labels = list(payload.get("labels") or CXR_LABELS)
            from app.ml.models import DenseNet121CXR, SwinTransformerCXR

            model: DenseNet121CXR | SwinTransformerCXR = (
                DenseNet121CXR(num_classes=len(labels), use_imagenet_init=False)
                if architecture == "densenet121"
                else SwinTransformerCXR(num_classes=len(labels), use_imagenet_init=False)
            )
            model.load_state_dict(payload["state_dict"], strict=True)
            model.to(device)
            model.eval()
            param_count = int(
                payload.get("total_parameters") or sum(p.numel() for p in model.parameters())
            )
            best_epoch_raw = payload.get("best_epoch")
            best_epoch = int(best_epoch_raw) if isinstance(best_epoch_raw, int) else None
            best_dev_loss_raw = payload.get("best_dev_loss")
            best_dev_loss = (
                float(best_dev_loss_raw) if isinstance(best_dev_loss_raw, int | float) else None
            )
            val_metrics = _extract_validation_metrics(payload.get("validation_metrics"))

            if best_epoch is not None and best_epoch > 0:
                status_message = (
                    f"Trained Chest X-ray {display_name} checkpoint loaded (intermediate research "
                    f"checkpoint, best_epoch={best_epoch}; not clinically validated)."
                )
            else:
                status_message = (
                    f"Trained Chest X-ray {display_name} checkpoint loaded and ready "
                    "(research prototype; not clinically validated)."
                )

            return LoadedModel(
                model=model,
                status=ModelRuntimeStatus(
                    model_name=display_name,
                    architecture=architecture,
                    model_version=str(payload.get("model_version", f"{architecture}-cxr-custom")),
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
                    parameter_count=param_count,
                    best_epoch=best_epoch,
                    best_dev_loss=best_dev_loss,
                    validation_metrics=val_metrics,
                ),
            )
        except Exception as exc:
            return LoadedModel(
                model=None,
                status=ModelRuntimeStatus(
                    model_name=display_name,
                    architecture=architecture,
                    model_version="unavailable",
                    runtime_mode=settings.MODEL_RUNTIME_MODE,
                    inference_available=False,
                    is_trained=False,
                    is_mock_or_test_mode=False,
                    pretrained_backbone_only=False,
                    checkpoint_exists=True,
                    training_dataset=None,
                    status_code="INVALID_OR_UNVERIFIED_CHECKPOINT",
                    message=f"{display_name} checkpoint verification failed: {exc}",
                    instructions=instructions,
                    thresholds=default_thresholds(settings.DEFAULT_CLASSIFICATION_THRESHOLD),
                ),
            )

    if settings.MODEL_RUNTIME_MODE == "integration_test":
        device = resolve_torch_device(settings.MODEL_DEVICE)
        model = _init_deterministic_test_double(architecture, device)
        param_count = int(sum(p.numel() for p in model.parameters()))
        return LoadedModel(
            model=model,
            status=ModelRuntimeStatus(
                model_name=test_double_name,
                architecture=architecture,
                model_version=test_double_version,
                runtime_mode="integration_test",
                inference_available=True,
                is_trained=False,
                is_mock_or_test_mode=True,
                pretrained_backbone_only=False,
                checkpoint_exists=False,
                training_dataset=None,
                status_code="INTEGRATION_TEST_DOUBLE_ACTIVE",
                message=(
                    f"Running in controlled integration_test mode with deterministic un-trained "
                    f"{display_name} weights. Outputs are non-clinical software test artifacts."
                ),
                instructions=instructions,
                thresholds=default_thresholds(settings.DEFAULT_CLASSIFICATION_THRESHOLD),
                parameter_count=param_count,
            ),
        )

    return LoadedModel(
        model=None,
        status=ModelRuntimeStatus(
            model_name=display_name,
            architecture=architecture,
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
                f"Trained Chest X-ray {display_name} checkpoint is unavailable. "
                "Inference is disabled in strict mode to prevent fabricated predictions."
            ),
            instructions=instructions,
            thresholds=default_thresholds(settings.DEFAULT_CLASSIFICATION_THRESHOLD),
        ),
    )


def load_primary_model(settings: Settings) -> LoadedModel:
    """Load the primary DenseNet-121 model respecting strict vs integration_test mode."""
    return load_model(settings, "densenet121")


def load_comparison_swin_model(settings: Settings) -> LoadedModel:
    """Load the Swin-Tiny comparison model respecting strict vs integration_test mode."""
    return load_model(settings, "swin_t")


def inspect_comparison_swin_status(settings: Settings) -> ModelRuntimeStatus:
    """Inspect whether the Swin Transformer comparison checkpoint is available and trained."""
    return load_comparison_swin_model(settings).status

"""Inference engine coordinating preprocessing, DenseNet-121 scoring, and Grad-CAM."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import torch

from app.core.config import Settings
from app.core.exceptions import ModelUnavailableError, ValidationError
from app.ml.checkpoint_loader import (
    LoadedPrimaryModel,
    ModelRuntimeStatus,
    inspect_comparison_swin_status,
    load_primary_model,
    resolve_torch_device,
)
from app.ml.constants import (
    AI_CLINICAL_DISCLAIMER,
    GRADCAM_DISCLAIMER,
    INTEGRATION_TEST_WARNING,
)
from app.ml.gradcam import GradCAMGenerator, GradCAMOutput
from app.ml.preprocessing import preprocess_image_bytes


@dataclass
class DiseaseScore:
    disease_label: str
    probability: float
    threshold: float
    is_positive: bool
    rank: int


@dataclass
class InferenceOutput:
    model_name: str
    model_version: str
    runtime_mode: str
    is_mock_or_test_mode: bool
    is_trained_model: bool
    inference_time_ms: float
    scores: list[DiseaseScore]
    summary_text: str


class InferenceEngine:
    """Singleton-friendly thread-safe inference coordinator."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._cached_mode: str | None = None
        self._cached_ckpt: str | None = None
        self._cached_device: str | None = None
        self._loaded: LoadedPrimaryModel | None = None

    def get_primary_loaded(self, force_reload: bool = False) -> LoadedPrimaryModel:
        with self._lock:
            ckpt_str = str(self.settings.resolved_densenet_checkpoint)
            device_key = self.settings.MODEL_DEVICE.strip().lower()
            if (
                force_reload
                or self._loaded is None
                or self._cached_mode != self.settings.MODEL_RUNTIME_MODE
                or self._cached_ckpt != ckpt_str
                or self._cached_device != device_key
            ):
                self._loaded = load_primary_model(self.settings)
                self._cached_mode = self.settings.MODEL_RUNTIME_MODE
                self._cached_ckpt = ckpt_str
                self._cached_device = device_key
            return self._loaded

    def get_primary_status(self) -> ModelRuntimeStatus:
        return self.get_primary_loaded().status

    def get_comparison_status(self) -> ModelRuntimeStatus:
        return inspect_comparison_swin_status(self.settings)

    def run_prediction(self, raw_bytes: bytes, file_format: str) -> InferenceOutput:
        loaded = self.get_primary_loaded()
        status = loaded.status
        if not status.inference_available or loaded.model is None:
            raise ModelUnavailableError(status.message)

        tensor, _, _ = preprocess_image_bytes(raw_bytes, file_format)
        device = resolve_torch_device(self.settings.MODEL_DEVICE)
        tensor = tensor.to(device)

        start = time.perf_counter()
        loaded.model.eval()
        with torch.no_grad():
            logits = loaded.model(tensor)
            probs = torch.sigmoid(logits).squeeze(0).detach().cpu().tolist()
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        raw_scores = []
        for idx, label in enumerate(status.labels):
            prob = float(probs[idx])
            thr = float(status.thresholds.get(label, self.settings.DEFAULT_CLASSIFICATION_THRESHOLD))
            raw_scores.append((label, prob, thr, prob >= thr))

        raw_scores.sort(key=lambda item: item[1], reverse=True)
        scores = [
            DiseaseScore(
                disease_label=label,
                probability=round(prob, 6),
                threshold=round(thr, 4),
                is_positive=is_pos,
                rank=rank_idx + 1,
            )
            for rank_idx, (label, prob, thr, is_pos) in enumerate(raw_scores)
        ]

        positives = [s for s in scores if s.is_positive]
        if positives:
            top_list = ", ".join(f"{s.disease_label} ({s.probability:.1%})" for s in positives[:5])
            summary = f"Threshold-exceeding model activations observed for: {top_list}."
        else:
            top = scores[0]
            summary = (
                f"No pathology labels exceeded configured thresholds. "
                f"Highest score: {top.disease_label} ({top.probability:.1%})."
            )

        if status.is_mock_or_test_mode:
            summary = f"[{INTEGRATION_TEST_WARNING}] {summary}"
        else:
            summary = f"{summary} {AI_CLINICAL_DISCLAIMER}"

        return InferenceOutput(
            model_name=status.model_name,
            model_version=status.model_version,
            runtime_mode=status.runtime_mode,
            is_mock_or_test_mode=status.is_mock_or_test_mode,
            is_trained_model=status.is_trained,
            inference_time_ms=elapsed_ms,
            scores=scores,
            summary_text=summary,
        )

    def run_gradcam(
        self,
        *,
        raw_bytes: bytes,
        file_format: str,
        disease_label: str,
    ) -> tuple[GradCAMOutput, ModelRuntimeStatus, str]:
        loaded = self.get_primary_loaded()
        status = loaded.status
        if not status.inference_available or loaded.model is None:
            raise ModelUnavailableError(status.message)

        if disease_label not in status.labels:
            raise ValidationError(
                f"Unsupported disease label '{disease_label}'. Allowed labels: {', '.join(status.labels)}"
            )

        class_idx = status.labels.index(disease_label)
        tensor, original_rgb, _ = preprocess_image_bytes(raw_bytes, file_format)
        generator = GradCAMGenerator(loaded.model, resolve_torch_device(self.settings.MODEL_DEVICE))
        output = generator.generate(
            input_tensor=tensor,
            original_rgb=original_rgb,
            class_idx=class_idx,
            disease_label=disease_label,
        )
        disclaimer = (
            f"{INTEGRATION_TEST_WARNING} {GRADCAM_DISCLAIMER}"
            if status.is_mock_or_test_mode
            else GRADCAM_DISCLAIMER
        )
        return output, status, disclaimer

"""Unit tests for DenseNet-121, Swin-T, strict checkpoint loader, and Grad-CAM."""

from __future__ import annotations

import secrets
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch
from app.core.config import PROJECT_ROOT, Settings
from app.core.exceptions import ModelUnavailableError, ValidationError
from app.ml import inference_service
from app.ml.checkpoint_loader import (
    inspect_comparison_swin_status,
    load_primary_model,
    resolve_torch_device,
)
from app.ml.constants import CXR_LABELS
from app.ml.gradcam import GradCAMGenerator
from app.ml.inference_service import InferenceEngine
from app.ml.models import DenseNet121CXR, SwinTransformerCXR
from app.ml.preprocessing import preprocess_image_bytes
from PIL import Image
from tests.fixtures.synthetic_images import make_synthetic_png_bytes


def _base_settings(tmp_path: Path, runtime_mode: str = "strict") -> Settings:
    return Settings(
        DATABASE_URL="postgresql+psycopg2://u:p@localhost:5432/cxr_platform_test",
        JWT_SECRET_KEY=secrets.token_urlsafe(48),
        STORAGE_ROOT=str(tmp_path / "storage"),
        MODEL_RUNTIME_MODE=runtime_mode,  # type: ignore[arg-type]
        MODEL_CHECKPOINT_PATH=str(tmp_path / "densenet.pt"),
        SWIN_CHECKPOINT_PATH=str(tmp_path / "swin.pt"),
    )


def test_strict_mode_without_checkpoint_blocks_inference(tmp_path: Path) -> None:
    settings = _base_settings(tmp_path, runtime_mode="strict")
    loaded = load_primary_model(settings)
    assert loaded.model is None
    assert loaded.status.inference_available is False
    assert loaded.status.is_trained is False
    assert loaded.status.status_code == "UNAVAILABLE_NO_TRAINED_CHECKPOINT"

    engine = InferenceEngine(settings)
    with pytest.raises(ModelUnavailableError):
        engine.run_prediction(make_synthetic_png_bytes(), "PNG")


def test_strict_mode_rejects_unverified_or_imagenet_only_checkpoint(tmp_path: Path) -> None:
    settings = _base_settings(tmp_path, runtime_mode="strict")
    model = DenseNet121CXR()
    torch.save(
        {
            "architecture": "densenet121",
            "trained_for_cxr": False,
            "pretrained_imagenet_only": True,
            "state_dict": model.state_dict(),
        },
        settings.resolved_densenet_checkpoint,
    )
    loaded = load_primary_model(settings)
    assert loaded.model is None
    assert loaded.status.inference_available is False
    assert loaded.status.status_code == "INVALID_OR_UNVERIFIED_CHECKPOINT"


def test_verified_test_double_checkpoint_and_swin_loading(tmp_path: Path) -> None:
    settings = _base_settings(tmp_path, runtime_mode="strict")

    dense = DenseNet121CXR()
    custom_thresholds = {label: 0.45 for label in CXR_LABELS}
    torch.save(
        {
            "architecture": "densenet121",
            "model_version": "densenet121-cxr-unit-double",
            "trained_for_cxr": True,
            "pretrained_imagenet_only": False,
            "training_dataset": "Controlled-Unit-Test-Fixture",
            "labels": CXR_LABELS,
            "thresholds": custom_thresholds,
            "state_dict": dense.state_dict(),
        },
        settings.resolved_densenet_checkpoint,
    )

    swin = SwinTransformerCXR()
    torch.save(
        {
            "architecture": "swin_t",
            "model_version": "swin-t-cxr-unit-double",
            "trained_for_cxr": True,
            "pretrained_imagenet_only": False,
            "training_dataset": "Controlled-Unit-Test-Fixture",
            "labels": CXR_LABELS,
            "state_dict": swin.state_dict(),
        },
        settings.resolved_swin_checkpoint,
    )

    engine = InferenceEngine(settings)
    output = engine.run_prediction(make_synthetic_png_bytes(300, 260), "PNG")
    assert output.is_trained_model is True
    assert output.is_mock_or_test_mode is False
    assert output.model_version == "densenet121-cxr-unit-double"
    assert len(output.scores) == 14
    for score in output.scores:
        assert 0.0 <= score.probability <= 1.0
        assert score.threshold == 0.45
        assert score.is_positive == (score.probability >= score.threshold)

    swin_status = inspect_comparison_swin_status(settings)
    assert swin_status.inference_available is True
    assert swin_status.is_trained is True


def test_gradcam_works_even_under_inference_mode_and_validates_dimensions(tmp_path: Path) -> None:
    settings = _base_settings(tmp_path, runtime_mode="integration_test")
    engine = InferenceEngine(settings)
    raw = make_synthetic_png_bytes(320, 240)

    # Simulate caller entering inference_mode() prior to Grad-CAM
    with torch.inference_mode():
        cam_out, status, disclaimer = engine.run_gradcam(
            raw_bytes=raw,
            file_format="PNG",
            disease_label="Cardiomegaly",
        )

    assert status.is_mock_or_test_mode is True
    assert "NOT precise anatomical lesion segmentation" in disclaimer
    assert (cam_out.width, cam_out.height) == (320, 240)
    assert cam_out.heatmap_normalized.shape == (240, 320)
    assert np.isfinite(cam_out.heatmap_normalized).all()
    assert float(cam_out.heatmap_normalized.max()) > float(cam_out.heatmap_normalized.min())

    hm_img = Image.open(BytesIO(cam_out.heatmap_png_bytes))
    ov_img = Image.open(BytesIO(cam_out.overlay_png_bytes))
    assert hm_img.size == (320, 240)
    assert ov_img.size == (320, 240)


def test_gradcam_rejects_blank_zero_gradient_map() -> None:
    model = DenseNet121CXR()
    with torch.no_grad():
        model.backbone.classifier.weight.zero_()
        model.backbone.classifier.bias.zero_()
    gen = GradCAMGenerator(model, torch.device("cpu"))
    tensor, pil_rgb, _ = preprocess_image_bytes(make_synthetic_png_bytes(256, 256), "PNG")

    with pytest.raises(ValidationError, match="blank"):
        gen.generate(
            input_tensor=tensor,
            original_rgb=pil_rgb,
            class_idx=0,
            disease_label="Atelectasis",
        )


def test_densenet_target_layer_exists_and_checkpoint_validates_chexpert_labels(tmp_path: Path) -> None:
    model = DenseNet121CXR()
    assert hasattr(model.backbone.features, "norm5")
    x = torch.randn(2, 3, 224, 224)
    logits, feats = model.forward_with_features(x)
    assert logits.shape == (2, 14)
    assert feats.shape[0] == 2

    settings = _base_settings(tmp_path, runtime_mode="strict")
    # Wrong CheXpert label ordering must be rejected
    bad_labels = list(reversed(CXR_LABELS))
    torch.save(
        {
            "architecture": "densenet121",
            "model_version": "bad-order",
            "trained_for_cxr": True,
            "pretrained_imagenet_only": False,
            "training_dataset": "CheXpert-v1.0-small",
            "labels": bad_labels,
            "state_dict": model.state_dict(),
        },
        settings.resolved_densenet_checkpoint,
    )
    loaded_bad = load_primary_model(settings)
    assert loaded_bad.model is None
    assert loaded_bad.status.status_code == "INVALID_OR_UNVERIFIED_CHECKPOINT"

    # Valid CheXpert checkpoint with metadata & thresholds must load and infer exact label names
    custom_thr = {label: 0.35 for label in CXR_LABELS}
    torch.save(
        {
            "architecture": "densenet121",
            "model_version": "densenet121-chexpert-v2.0.0",
            "trained_for_cxr": True,
            "pretrained_imagenet_only": False,
            "training_dataset": "CheXpert-v1.0-small",
            "labels": CXR_LABELS,
            "thresholds": custom_thr,
            "input_size": [224, 224],
            "normalization_mean": [0.485, 0.456, 0.406],
            "normalization_std": [0.229, 0.224, 0.225],
            "state_dict": model.state_dict(),
        },
        settings.resolved_densenet_checkpoint,
    )
    engine = InferenceEngine(settings)
    out = engine.run_prediction(make_synthetic_png_bytes(256, 256), "PNG")
    assert {s.disease_label for s in out.scores} == set(CXR_LABELS)
    assert all(s.threshold == 0.35 for s in out.scores)
    cam_out, _, _ = engine.run_gradcam(
        raw_bytes=make_synthetic_png_bytes(260, 220),
        file_format="PNG",
        disease_label="Pleural Effusion",
    )
    assert cam_out.disease_label == "Pleural Effusion"
    assert (cam_out.width, cam_out.height) == (260, 220)


def test_resolve_torch_device_and_singleton_caching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert resolve_torch_device("auto").type == expected
    assert resolve_torch_device("cpu").type == "cpu"

    settings = _base_settings(tmp_path, runtime_mode="strict")
    model = DenseNet121CXR()
    torch.save(
        {
            "architecture": "densenet121",
            "model_version": "densenet121-cache-test",
            "trained_for_cxr": True,
            "pretrained_imagenet_only": False,
            "training_dataset": "CheXpert-v1.0-small",
            "labels": CXR_LABELS,
            "best_epoch": 2,
            "state_dict": model.state_dict(),
        },
        settings.resolved_densenet_checkpoint,
    )

    if not torch.cuda.is_available():
        cuda_settings = Settings(
            DATABASE_URL=settings.DATABASE_URL,
            JWT_SECRET_KEY=settings.JWT_SECRET_KEY,
            STORAGE_ROOT=settings.STORAGE_ROOT,
            MODEL_RUNTIME_MODE="strict",
            MODEL_CHECKPOINT_PATH=settings.MODEL_CHECKPOINT_PATH,
            SWIN_CHECKPOINT_PATH=settings.SWIN_CHECKPOINT_PATH,
            MODEL_DEVICE="cuda",
        )
        cuda_loaded = load_primary_model(cuda_settings)
        assert cuda_loaded.model is None
        assert cuda_loaded.status.status_code == "INVALID_OR_UNVERIFIED_CHECKPOINT"

    load_calls = 0
    real_loader = inference_service.load_primary_model

    def _counting_loader(cfg: Settings):
        nonlocal load_calls
        load_calls += 1
        return real_loader(cfg)

    monkeypatch.setattr(inference_service, "load_primary_model", _counting_loader)
    engine = InferenceEngine(settings)
    png_bytes = make_synthetic_png_bytes(256, 256)
    first = engine.run_prediction(png_bytes, "PNG")
    second = engine.run_prediction(png_bytes, "PNG")
    cam_out, status, _ = engine.run_gradcam(
        raw_bytes=png_bytes,
        file_format="PNG",
        disease_label="Cardiomegaly",
    )

    assert load_calls == 1
    assert len(first.scores) == 14
    assert len(second.scores) == 14
    assert "intermediate research checkpoint" in status.message
    assert (cam_out.width, cam_out.height) == (256, 256)


def test_integrated_colab_checkpoint_inference_and_gradcam() -> None:
    ckpt_path = PROJECT_ROOT / "backend" / "ml" / "checkpoints" / "densenet121_full_unweighted.pt"
    resume_path = (
        PROJECT_ROOT / "backend" / "ml" / "checkpoints" / "densenet121_full_unweighted.resume.pt"
    )
    if not ckpt_path.exists():
        pytest.skip(f"Integrated checkpoint not present locally: {ckpt_path}")

    assert resume_path.is_file()
    settings = Settings(
        DATABASE_URL="postgresql+psycopg2://u:p@localhost:5432/cxr_platform_test",
        JWT_SECRET_KEY=secrets.token_urlsafe(48),
        MODEL_RUNTIME_MODE="strict",
        MODEL_CHECKPOINT_PATH=str(ckpt_path),
        MODEL_DEVICE="auto",
    )
    engine = InferenceEngine(settings)
    status = engine.get_primary_status()
    assert status.inference_available is True
    assert status.is_trained is True
    assert status.status_code == "TRAINED_CHECKPOINT_READY"
    assert status.labels == CXR_LABELS
    assert "intermediate research checkpoint" in status.message

    png_bytes = make_synthetic_png_bytes(320, 256)
    output = engine.run_prediction(png_bytes, "PNG")
    assert output.is_trained_model is True
    assert output.is_mock_or_test_mode is False
    assert len(output.scores) == 14
    assert {item.disease_label for item in output.scores} == set(CXR_LABELS)
    for item in output.scores:
        assert 0.0 <= item.probability <= 1.0
        assert item.threshold == round(status.thresholds[item.disease_label], 4)

    cam_out, _, disclaimer = engine.run_gradcam(
        raw_bytes=png_bytes,
        file_format="PNG",
        disease_label="Lung Opacity",
    )
    assert cam_out.target_layer == "features.norm5_post_relu"
    assert (cam_out.width, cam_out.height) == (320, 256)
    assert np.isfinite(cam_out.heatmap_normalized).all()
    assert "NOT precise anatomical lesion segmentation" in disclaimer


def test_swin_tiny_initialization_forward_shape_and_strict_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.ml import models as ml_models
    from torchvision.models import Swin_T_Weights
    from torchvision.models import swin_t as tv_swin_t

    # Non-pretrained initialization & forward output shape (N, 14)
    swin_random = SwinTransformerCXR(num_classes=len(CXR_LABELS), use_imagenet_init=False)
    assert swin_random.architecture_name == "swin_t"
    assert swin_random.backbone.head.out_features == len(CXR_LABELS)
    total_params = sum(p.numel() for p in swin_random.parameters())
    trainable_params = sum(p.numel() for p in swin_random.parameters() if p.requires_grad)
    assert total_params > 20_000_000
    assert trainable_params == total_params

    logits = swin_random(torch.randn(2, 3, 224, 224))
    assert logits.shape == (2, len(CXR_LABELS))
    assert torch.isfinite(logits).all()

    # Verify ImageNet initialization requests Swin_T_Weights.DEFAULT cleanly without network download
    seen_weights: list[object] = []

    def _fake_tv_swin_t(*, weights=None):  # type: ignore[no-untyped-def]
        seen_weights.append(weights)
        return tv_swin_t(weights=None)

    monkeypatch.setattr(ml_models, "swin_t", _fake_tv_swin_t)
    swin_imagenet = SwinTransformerCXR(num_classes=len(CXR_LABELS), use_imagenet_init=True)
    assert seen_weights == [Swin_T_Weights.DEFAULT]
    assert swin_imagenet.backbone.head.out_features == len(CXR_LABELS)

    # Strict checkpoint loading & canonical label validation for Swin-T
    settings = _base_settings(tmp_path, runtime_mode="strict")
    torch.save(
        {
            "architecture": "swin_t",
            "model_version": "swin_t-cxr-v1.0.0-unit",
            "trained_for_cxr": True,
            "pretrained_imagenet_only": False,
            "training_dataset": "CheXpert-v1.0-small",
            "labels": CXR_LABELS,
            "thresholds": {lbl: 0.42 for lbl in CXR_LABELS},
            "state_dict": swin_random.state_dict(),
        },
        settings.resolved_swin_checkpoint,
    )
    swin_status = inspect_comparison_swin_status(settings)
    assert swin_status.inference_available is True
    assert swin_status.is_trained is True
    assert swin_status.architecture == "swin_t"
    assert swin_status.labels == CXR_LABELS
    assert swin_status.status_code == "TRAINED_CHECKPOINT_READY"

    # Architecture mismatch (DenseNet checkpoint placed at Swin path) must be rejected
    dense = DenseNet121CXR()
    torch.save(
        {
            "architecture": "densenet121",
            "model_version": "densenet121-mismatch",
            "trained_for_cxr": True,
            "pretrained_imagenet_only": False,
            "labels": CXR_LABELS,
            "state_dict": dense.state_dict(),
        },
        settings.resolved_swin_checkpoint,
    )
    mismatch_status = inspect_comparison_swin_status(settings)
    assert mismatch_status.inference_available is False
    assert mismatch_status.status_code == "INVALID_OR_UNVERIFIED_CHECKPOINT"

    # Canonical label ordering mismatch on swin_t must also be rejected
    torch.save(
        {
            "architecture": "swin_t",
            "model_version": "swin_t-bad-labels",
            "trained_for_cxr": True,
            "pretrained_imagenet_only": False,
            "labels": list(reversed(CXR_LABELS)),
            "state_dict": swin_random.state_dict(),
        },
        settings.resolved_swin_checkpoint,
    )
    bad_label_status = inspect_comparison_swin_status(settings)
    assert bad_label_status.inference_available is False
    assert bad_label_status.status_code == "INVALID_OR_UNVERIFIED_CHECKPOINT"


def test_swin_spatial_feature_extraction_and_gradcam() -> None:
    model = SwinTransformerCXR(num_classes=len(CXR_LABELS), use_imagenet_init=False)
    model.eval()
    assert len(model.state_dict()) == 185

    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits_ref = model(x)
        logits_feat, spatial = model.forward_with_features(x)
    assert logits_feat.shape == (2, 14)
    assert spatial.shape == (2, 768, 7, 7)
    assert torch.allclose(logits_ref, logits_feat, atol=1e-6)

    png_bytes = make_synthetic_png_bytes(280, 240)
    tensor, original_rgb, _ = preprocess_image_bytes(png_bytes, "PNG")
    generator = GradCAMGenerator(model, torch.device("cpu"))
    cam_out = generator.generate(
        input_tensor=tensor,
        original_rgb=original_rgb,
        class_idx=0,
        disease_label=CXR_LABELS[0],
    )
    assert cam_out.target_layer == "backbone.features_norm_permuted"
    assert (cam_out.width, cam_out.height) == (280, 240)
    assert np.isfinite(cam_out.heatmap_normalized).all()
    assert float(cam_out.heatmap_normalized.max()) > float(cam_out.heatmap_normalized.min())
    assert len(cam_out.heatmap_png_bytes) > 0
    assert len(cam_out.overlay_png_bytes) > 0


def test_dual_model_caching_thread_safety_and_strict_failure_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    settings = _base_settings(tmp_path, runtime_mode="strict")
    dense = DenseNet121CXR()
    torch.save(
        {
            "architecture": "densenet121",
            "model_version": "densenet121-dual-cache",
            "trained_for_cxr": True,
            "pretrained_imagenet_only": False,
            "training_dataset": "CheXpert-v1.0-small",
            "labels": CXR_LABELS,
            "best_epoch": 4,
            "state_dict": dense.state_dict(),
        },
        settings.resolved_densenet_checkpoint,
    )
    swin = SwinTransformerCXR()
    torch.save(
        {
            "architecture": "swin_t",
            "model_version": "swin_t-dual-cache",
            "trained_for_cxr": True,
            "pretrained_imagenet_only": False,
            "training_dataset": "CheXpert-v1.0-small",
            "labels": CXR_LABELS,
            "best_epoch": 8,
            "state_dict": swin.state_dict(),
        },
        settings.resolved_swin_checkpoint,
    )

    dense_calls = 0
    swin_calls = 0
    real_dense_loader = inference_service.load_primary_model
    real_swin_loader = inference_service.load_comparison_swin_model

    def _count_dense(cfg: Settings):
        nonlocal dense_calls
        dense_calls += 1
        return real_dense_loader(cfg)

    def _count_swin(cfg: Settings):
        nonlocal swin_calls
        swin_calls += 1
        return real_swin_loader(cfg)

    monkeypatch.setattr(inference_service, "load_primary_model", _count_dense)
    monkeypatch.setattr(inference_service, "load_comparison_swin_model", _count_swin)

    engine = InferenceEngine(settings)
    png_bytes = make_synthetic_png_bytes(256, 256)

    def _worker(arch: str) -> str:
        out = engine.run_prediction(png_bytes, "PNG", model_architecture=arch)  # type: ignore[arg-type]
        cam_out, _, _ = engine.run_gradcam(
            raw_bytes=png_bytes,
            file_format="PNG",
            disease_label="Cardiomegaly",
            model_architecture=arch,  # type: ignore[arg-type]
        )
        assert len(out.scores) == 14
        return f"{out.model_version}:{cam_out.target_layer}"

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_worker, ["densenet121", "swin_t", "densenet121", "swin_t"]))

    assert dense_calls == 1
    assert swin_calls == 1
    assert any(item == "densenet121-dual-cache:features.norm5_post_relu" for item in results)
    assert any(item == "swin_t-dual-cache:backbone.features_norm_permuted" for item in results)

    # Strict-mode isolation: removing Swin must fail Swin cleanly without substituting DenseNet
    settings.resolved_swin_checkpoint.unlink()
    engine.get_loaded_model("swin_t", force_reload=True)
    dense_ok = engine.run_prediction(png_bytes, "PNG", model_architecture="densenet121")
    assert dense_ok.model_version == "densenet121-dual-cache"
    with pytest.raises(ModelUnavailableError):
        engine.run_prediction(png_bytes, "PNG", model_architecture="swin_t")
    with pytest.raises(ModelUnavailableError):
        engine.run_gradcam(
            raw_bytes=png_bytes,
            file_format="PNG",
            disease_label="Cardiomegaly",
            model_architecture="swin_t",
        )


def test_restored_swin_epoch8_checkpoint_inference_and_gradcam() -> None:
    ckpt_path = PROJECT_ROOT / "backend" / "ml" / "checkpoints" / "swin_t_full_unweighted.pt"
    if not ckpt_path.exists():
        pytest.skip(f"Restored Swin checkpoint not present locally: {ckpt_path}")

    settings = Settings(
        DATABASE_URL="postgresql+psycopg2://u:p@localhost:5432/cxr_platform_test",
        JWT_SECRET_KEY=secrets.token_urlsafe(48),
        MODEL_RUNTIME_MODE="strict",
        SWIN_CHECKPOINT_PATH=str(ckpt_path),
        MODEL_DEVICE="auto",
    )
    engine = InferenceEngine(settings)
    status = engine.get_comparison_status()
    assert status.inference_available is True
    assert status.is_trained is True
    assert status.architecture == "swin_t"
    assert status.best_epoch == 8
    assert status.parameter_count == 27_530_120
    assert status.labels == CXR_LABELS
    assert status.status_code == "TRAINED_CHECKPOINT_READY"

    png_bytes = make_synthetic_png_bytes(320, 256)
    output = engine.run_prediction(png_bytes, "PNG", model_architecture="swin_t")
    assert output.is_trained_model is True
    assert output.is_mock_or_test_mode is False
    assert output.model_version == "swin_t-cxr-vswin-t-cxr-v1.0"
    assert len(output.scores) == 14
    assert {item.disease_label for item in output.scores} == set(CXR_LABELS)
    for item in output.scores:
        assert 0.0 <= item.probability <= 1.0
        assert item.threshold == round(status.thresholds[item.disease_label], 4)

    cam_out, _, disclaimer = engine.run_gradcam(
        raw_bytes=png_bytes,
        file_format="PNG",
        disease_label="Lung Opacity",
        model_architecture="swin_t",
    )
    assert cam_out.target_layer == "backbone.features_norm_permuted"
    assert (cam_out.width, cam_out.height) == (320, 256)
    assert np.isfinite(cam_out.heatmap_normalized).all()
    assert "NOT precise anatomical lesion segmentation" in disclaimer

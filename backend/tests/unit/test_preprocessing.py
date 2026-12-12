"""Unit tests for deterministic Chest X-ray preprocessing."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pytest
import torch
from app.core.exceptions import InvalidImageError
from app.ml.constants import IMAGENET_MEAN, IMAGENET_STD
from app.ml.preprocessing import (
    ResizeWithPad,
    build_training_transform,
    preprocess_image_bytes,
)
from PIL import Image
from tests.fixtures.synthetic_images import (
    make_synthetic_dicom_bytes,
    make_synthetic_jpeg_bytes,
    make_synthetic_png_bytes,
)


def test_resize_with_pad_preserves_aspect_ratio_and_pads_to_224() -> None:
    # Wide 400x100 image should scale to 224x56 and pad symmetrically top/bottom with 0
    wide_arr = np.full((100, 400, 3), 200, dtype=np.uint8)
    wide_pil = Image.fromarray(wide_arr, mode="RGB")
    out = ResizeWithPad((224, 224))(wide_pil)
    assert out.size == (224, 224)
    out_arr = np.asarray(out)
    # Top padding rows must be black (0), center row must be non-zero (~200)
    assert out_arr[0, 112].sum() == 0
    assert out_arr[-1, 112].sum() == 0
    assert out_arr[112, 112].mean() > 150


def test_training_transform_disables_horizontal_flip_by_default_and_uses_imagenet_norm() -> None:
    tf_train = build_training_transform()
    assert not any(
        type(op).__name__ == "RandomHorizontalFlip" for op in tf_train.transforms
    )
    norm_ops = [op for op in tf_train.transforms if type(op).__name__ == "Normalize"]
    assert len(norm_ops) == 1
    assert tuple(norm_ops[0].mean) == IMAGENET_MEAN
    assert tuple(norm_ops[0].std) == IMAGENET_STD


def test_preprocessing_rejects_uniform_blank_png() -> None:
    blank = Image.fromarray(np.zeros((128, 128), dtype=np.uint8), mode="L")
    buf = BytesIO()
    blank.save(buf, format="PNG")
    with pytest.raises(InvalidImageError, match="blank"):
        preprocess_image_bytes(buf.getvalue(), "PNG")


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
def test_preprocessing_handles_grayscale_rgb_rgba_deterministically(mode: str) -> None:
    raw = make_synthetic_png_bytes(320, 280, mode=mode)
    t1, img1, orig_mode = preprocess_image_bytes(raw, "PNG")
    t2, _, _ = preprocess_image_bytes(raw, "PNG")

    assert orig_mode == mode
    assert t1.shape == (1, 3, 224, 224)
    assert t1.dtype == torch.float32
    assert torch.isfinite(t1).all()
    assert img1.size == (320, 280)
    # Must be strictly deterministic (no random inference augmentation)
    assert torch.equal(t1, t2)


def test_preprocessing_jpeg_and_dicom() -> None:
    t_jpg, img_jpg, _ = preprocess_image_bytes(make_synthetic_jpeg_bytes(256, 256), "JPEG")
    assert t_jpg.shape == (1, 3, 224, 224)
    assert img_jpg.size == (256, 256)

    t_dcm, img_dcm, mode_dcm = preprocess_image_bytes(make_synthetic_dicom_bytes(256, 256), "DICOM")
    assert t_dcm.shape == (1, 3, 224, 224)
    assert img_dcm.size == (256, 256)
    assert mode_dcm == "DICOM_GRAYSCALE"


def test_preprocessing_rejects_too_small_and_corrupted_images() -> None:
    tiny_png = make_synthetic_png_bytes(width=16, height=16)
    with pytest.raises(InvalidImageError, match="below minimum"):
        preprocess_image_bytes(tiny_png, "PNG")

    with pytest.raises(InvalidImageError):
        preprocess_image_bytes(b"corrupted-data", "PNG")

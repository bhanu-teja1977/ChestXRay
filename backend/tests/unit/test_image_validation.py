"""Unit tests for binary X-ray upload validation and decoding."""

from __future__ import annotations

import pytest
from app.core.exceptions import InvalidImageError
from app.services.image_validation import validate_uploaded_xray
from tests.fixtures.synthetic_images import (
    make_synthetic_dicom_bytes,
    make_synthetic_jpeg_bytes,
    make_synthetic_png_bytes,
)


def test_valid_png_jpeg_and_dicom_accepted() -> None:
    png_res = validate_uploaded_xray(
        raw_bytes=make_synthetic_png_bytes(256, 220, mode="L"),
        filename="chest_pa.png",
        max_size_bytes=5_000_000,
        requested_view_position="PA",
    )
    assert png_res.file_format == "PNG"
    assert (png_res.width, png_res.height) == (256, 220)
    assert png_res.color_mode == "L"

    jpg_res = validate_uploaded_xray(
        raw_bytes=make_synthetic_jpeg_bytes(300, 280),
        filename="chest_ap.jpg",
        max_size_bytes=5_000_000,
    )
    assert jpg_res.file_format == "JPEG"
    assert (jpg_res.width, jpg_res.height) == (300, 280)

    dcm_res = validate_uploaded_xray(
        raw_bytes=make_synthetic_dicom_bytes(256, 256),
        filename="study.dcm",
        max_size_bytes=5_000_000,
    )
    assert dcm_res.file_format == "DICOM"
    assert dcm_res.modality == "DX"
    assert dcm_res.view_position == "PA"


def test_spoofed_corrupted_empty_and_oversized_files_rejected() -> None:
    with pytest.raises(InvalidImageError, match="empty"):
        validate_uploaded_xray(raw_bytes=b"", filename="empty.png", max_size_bytes=5_000_000)

    with pytest.raises(InvalidImageError, match="maximum"):
        validate_uploaded_xray(
            raw_bytes=make_synthetic_png_bytes(),
            filename="huge.png",
            max_size_bytes=100,
        )

    # Text pretending to be PNG
    with pytest.raises(InvalidImageError):
        validate_uploaded_xray(
            raw_bytes=b"<html><body>not an image</body></html>",
            filename="spoofed.png",
            max_size_bytes=5_000_000,
        )

    # Truncated PNG header + garbage body
    with pytest.raises(InvalidImageError):
        validate_uploaded_xray(
            raw_bytes=b"\x89PNG\r\n\x1a\ncorrupted-bytes",
            filename="corrupt.png",
            max_size_bytes=5_000_000,
        )

    # Unsupported extension even with valid bytes
    with pytest.raises(InvalidImageError, match="extension"):
        validate_uploaded_xray(
            raw_bytes=make_synthetic_png_bytes(),
            filename="script.exe",
            max_size_bytes=5_000_000,
        )

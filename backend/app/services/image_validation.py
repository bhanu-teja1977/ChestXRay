"""Magic-byte, file-size, and real image decoding validation for uploaded X-rays."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import pydicom
from PIL import Image, UnidentifiedImageError

from app.core.exceptions import InvalidImageError
from app.ml.preprocessing import decode_xray_to_rgb

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".dcm", ".dicom"}


@dataclass
class ValidatedImageResult:
    file_format: str
    content_type: str
    file_extension: str
    file_size_bytes: int
    sha256_checksum: str
    width: int
    height: int
    color_mode: str
    modality: str
    view_position: str | None


def _detect_format_from_bytes(raw_bytes: bytes, filename: str) -> tuple[str, str, str]:
    """Verify binary magic headers without trusting filename or client MIME alone."""
    ext = Path(filename or "").suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise InvalidImageError(
            f"Unsupported file extension '{ext}'. Allowed formats: PNG, JPEG, DICOM."
        )

    if raw_bytes.startswith(PNG_MAGIC):
        try:
            with Image.open(BytesIO(raw_bytes)) as img:
                img.verify()
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise InvalidImageError("File header claims PNG but image verification failed.") from exc
        return "PNG", "image/png", ".png"

    if raw_bytes.startswith(JPEG_MAGIC):
        try:
            with Image.open(BytesIO(raw_bytes)) as img:
                if img.format != "JPEG":
                    raise InvalidImageError("Invalid JPEG image structure.")
                img.verify()
        except InvalidImageError:
            raise
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise InvalidImageError("File header claims JPEG but image verification failed.") from exc
        return "JPEG", "image/jpeg", ".jpg"

    if len(raw_bytes) > 132 and raw_bytes[128:132] == b"DICM":
        return "DICOM", "application/dicom", ".dcm"

    if ext in (".dcm", ".dicom"):
        # Attempt strict DICOM read for preamble-less DICOM if extension explicitly claims DICOM
        try:
            ds = pydicom.dcmread(BytesIO(raw_bytes), force=False)
            _ = ds.pixel_array
            return "DICOM", "application/dicom", ".dcm"
        except Exception as exc:
            raise InvalidImageError("Invalid or unreadable DICOM file.") from exc

    raise InvalidImageError(
        "Unrecognized or invalid X-ray file content. Only valid PNG, JPEG, and DICOM images are accepted."
    )


def validate_uploaded_xray(
    *,
    raw_bytes: bytes,
    filename: str,
    max_size_bytes: int,
    requested_view_position: str | None = None,
) -> ValidatedImageResult:
    """Validate uploaded bytes completely before persisting to storage."""
    if not raw_bytes:
        raise InvalidImageError("Uploaded file is empty.")

    size_bytes = len(raw_bytes)
    if size_bytes > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        raise InvalidImageError(f"Uploaded file exceeds maximum allowed size of {max_mb:.1f} MB.")

    file_format, content_type, file_ext = _detect_format_from_bytes(raw_bytes, filename)
    rgb_img, original_mode = decode_xray_to_rgb(raw_bytes, file_format)
    width, height = rgb_img.size

    modality = "DX"
    view_position = requested_view_position.strip() if requested_view_position else None
    if file_format == "DICOM":
        ds = pydicom.dcmread(BytesIO(raw_bytes), stop_before_pixels=True, force=False)
        modality = str(getattr(ds, "Modality", "DX"))[:32]
        if not view_position and getattr(ds, "ViewPosition", None):
            view_position = str(ds.ViewPosition)[:32]

    checksum = hashlib.sha256(raw_bytes).hexdigest()
    return ValidatedImageResult(
        file_format=file_format,
        content_type=content_type,
        file_extension=file_ext,
        file_size_bytes=size_bytes,
        sha256_checksum=checksum,
        width=width,
        height=height,
        color_mode=original_mode,
        modality=modality,
        view_position=view_position,
    )

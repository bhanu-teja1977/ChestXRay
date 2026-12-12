"""Authorized synthetic thoracic phantom image generators for automated testing.

These generators produce deterministic, non-clinical synthetic PNG, JPEG, and DICOM
images in memory so no private medical images are ever committed or exposed.
"""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid


def make_synthetic_thorax_array(width: int = 256, height: int = 256) -> np.ndarray:
    """Create a deterministic grayscale thoracic-phantom array with high spatial contrast."""
    y, x = np.ogrid[:height, :width]
    cy, cx = height / 2.0, width / 2.0
    norm_y = (y - cy) / (height / 2.0)
    norm_x = (x - cx) / (width / 2.0)

    # Outer torso silhouette + bilateral lung field ovals + central mediastinum gradient
    torso = ((norm_x / 0.85) ** 2 + (norm_y / 0.9) ** 2) <= 1.0
    left_lung = (((norm_x + 0.32) / 0.25) ** 2 + (norm_y / 0.52) ** 2) <= 1.0
    right_lung = (((norm_x - 0.32) / 0.25) ** 2 + (norm_y / 0.52) ** 2) <= 1.0
    spine = np.abs(norm_x) < 0.1

    img = np.full((height, width), 25.0, dtype=np.float32)
    img[torso] = 145.0 + 35.0 * np.sin(norm_y * 8.0)[..., :1].repeat(width, axis=1)[torso]
    img[left_lung | right_lung] = 65.0
    img[spine & torso] = 210.0
    return np.clip(img, 0, 255).astype(np.uint8)


def make_synthetic_png_bytes(width: int = 256, height: int = 256, mode: str = "L") -> bytes:
    arr = make_synthetic_thorax_array(width=width, height=height)
    pil = Image.fromarray(arr, mode="L")
    if mode != "L":
        pil = pil.convert(mode)
    buf = BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()


def make_synthetic_jpeg_bytes(width: int = 256, height: int = 256) -> bytes:
    arr = make_synthetic_thorax_array(width=width, height=height)
    pil = Image.fromarray(arr, mode="L").convert("RGB")
    buf = BytesIO()
    pil.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def make_synthetic_dicom_bytes(width: int = 256, height: int = 256) -> bytes:
    arr = make_synthetic_thorax_array(width=width, height=height).astype(np.uint16) * 16
    file_meta = Dataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    ds = FileDataset("synthetic.dcm", {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.PatientName = "SYNTHETIC^PHANTOM"
    ds.PatientID = "SYNTH-000"
    ds.Modality = "DX"
    ds.ViewPosition = "PA"
    ds.Rows = height
    ds.Columns = width
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelRepresentation = 0
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelData = arr.tobytes()

    buf = BytesIO()
    ds.save_as(buf, write_like_original=False)
    return buf.getvalue()

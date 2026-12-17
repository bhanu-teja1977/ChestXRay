"""Deterministic Chest X-ray image decoding and tensor preprocessing."""

from __future__ import annotations

from io import BytesIO
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pydicom
from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.exceptions import InvalidImageError
from app.ml.constants import IMAGENET_MEAN, IMAGENET_STD, INPUT_IMAGE_SIZE

if TYPE_CHECKING:
    import torch
    from torchvision import transforms

MIN_DIMENSION = 32
MAX_DIMENSION = 16384


class ResizeWithPad:
    """Resize a PIL image preserving aspect ratio and zero-pad evenly to `target_size`."""

    def __init__(
        self,
        target_size: tuple[int, int] = INPUT_IMAGE_SIZE,
        interpolation: Any = None,
        fill: int = 0,
    ) -> None:
        self.target_height, self.target_width = target_size
        self.interpolation = interpolation
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms import functional as TF

        orig_w, orig_h = img.size
        if orig_w <= 0 or orig_h <= 0:
            raise InvalidImageError("Image dimensions must be positive.")

        scale = min(self.target_width / orig_w, self.target_height / orig_h)
        new_w = max(1, min(self.target_width, round(orig_w * scale)))
        new_h = max(1, min(self.target_height, round(orig_h * scale)))

        interp = self.interpolation if self.interpolation is not None else InterpolationMode.BILINEAR
        resized = TF.resize(img, [new_h, new_w], interpolation=interp)
        pad_left = (self.target_width - new_w) // 2
        pad_right = self.target_width - new_w - pad_left
        pad_top = (self.target_height - new_h) // 2
        pad_bottom = self.target_height - new_h - pad_top
        return cast(Image.Image, TF.pad(resized, [pad_left, pad_top, pad_right, pad_bottom], fill=self.fill))


def build_inference_transform(
    input_size: tuple[int, int] = INPUT_IMAGE_SIZE,
) -> transforms.Compose:
    """Return deterministic aspect-ratio-preserving inference preprocessing transform."""
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode

    return transforms.Compose(
        [
            ResizeWithPad(target_size=input_size, interpolation=InterpolationMode.BILINEAR, fill=0),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_training_transform(
    input_size: tuple[int, int] = INPUT_IMAGE_SIZE,
    *,
    allow_horizontal_flip: bool = False,
    rotation_degrees: float = 5.0,
) -> transforms.Compose:
    """Return training transform preserving laterality (no flip by default) and aspect ratio."""
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode

    ops: list[object] = [
        ResizeWithPad(target_size=input_size, interpolation=InterpolationMode.BILINEAR, fill=0),
    ]
    if allow_horizontal_flip:
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
    if rotation_degrees > 0:
        ops.append(transforms.RandomRotation(degrees=rotation_degrees, fill=0))
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)


def _decode_dicom_to_pil(raw_bytes: bytes) -> Image.Image:
    try:
        ds = pydicom.dcmread(BytesIO(raw_bytes), force=False)
        pixel_array = ds.pixel_array.astype(np.float32)
    except Exception as exc:
        raise InvalidImageError("Invalid or unreadable DICOM X-ray file.") from exc

    if pixel_array.ndim == 3:
        # Handle multi-frame or RGB DICOM cleanly
        if pixel_array.shape[-1] == 3:
            img_uint8 = np.clip(pixel_array, 0, 255).astype(np.uint8)
            return Image.fromarray(img_uint8, mode="RGB")
        pixel_array = pixel_array[0]
    if pixel_array.ndim != 2:
        raise InvalidImageError("Unsupported DICOM pixel dimensions.")

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    pixel_array = (pixel_array * slope + intercept).astype(np.float32)

    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        pixel_array = pixel_array.max() - pixel_array

    min_val = float(pixel_array.min())
    max_val = float(pixel_array.max())
    if max_val - min_val < 1e-6:
        raise InvalidImageError("DICOM pixel array contains uniform blank data.")

    scaled = ((pixel_array - min_val) / (max_val - min_val) * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(scaled, mode="L").convert("RGB")


def decode_xray_to_rgb(raw_bytes: bytes, file_format: str) -> tuple[Image.Image, str]:
    """Decode validated PNG, JPEG, or DICOM bytes into a canonical RGB PIL Image.

    Returns `(rgb_image, original_color_mode)`.
    """
    if not raw_bytes:
        raise InvalidImageError("Uploaded image file is empty.")

    fmt_upper = file_format.upper()
    if fmt_upper == "DICOM":
        rgb = _decode_dicom_to_pil(raw_bytes)
        original_mode = "DICOM_GRAYSCALE"
    else:
        try:
            with Image.open(BytesIO(raw_bytes)) as img:
                img.load()
                original_mode = img.mode
                transposed = ImageOps.exif_transpose(img)
                if transposed.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
                    arr = np.asarray(transposed, dtype=np.float32)
                    lo, hi = float(arr.min()), float(arr.max())
                    if hi - lo < 1e-6:
                        raise InvalidImageError("Image contains uniform blank pixel data.")
                    norm = ((arr - lo) / (hi - lo) * 255.0).clip(0, 255).astype(np.uint8)
                    rgb = Image.fromarray(norm, mode="L").convert("RGB")
                elif transposed.mode == "RGBA":
                    bg = Image.new("RGB", transposed.size, (0, 0, 0))
                    bg.paste(transposed, mask=transposed.split()[3])
                    rgb = bg
                else:
                    rgb = transposed.convert("RGB")
        except InvalidImageError:
            raise
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise InvalidImageError("Corrupted or invalid image file.") from exc

    width, height = rgb.size
    if width < MIN_DIMENSION or height < MIN_DIMENSION:
        raise InvalidImageError(
            f"Image dimensions ({width}x{height}) are below minimum {MIN_DIMENSION}x{MIN_DIMENSION}."
        )
    if width > MAX_DIMENSION or height > MAX_DIMENSION:
        raise InvalidImageError(
            f"Image dimensions ({width}x{height}) exceed maximum {MAX_DIMENSION}x{MAX_DIMENSION}."
        )
    arr_check = np.asarray(rgb, dtype=np.float32)
    if float(arr_check.max()) - float(arr_check.min()) < 1e-6:
        raise InvalidImageError("Image contains uniform blank pixel data.")
    return rgb, original_mode


def preprocess_image_bytes(
    raw_bytes: bytes,
    file_format: str,
    input_size: tuple[int, int] = INPUT_IMAGE_SIZE,
) -> tuple[torch.Tensor, Image.Image, str]:
    """Decode and transform image bytes into `[1, 3, H, W]` tensor plus original RGB PIL image."""
    import torch

    rgb_image, original_mode = decode_xray_to_rgb(raw_bytes, file_format)
    transform = build_inference_transform(input_size=input_size)
    tensor = transform(rgb_image).unsqueeze(0).contiguous()
    if not torch.isfinite(tensor).all():
        raise InvalidImageError("Preprocessed image tensor contains non-finite values.")
    return tensor, rgb_image, original_mode

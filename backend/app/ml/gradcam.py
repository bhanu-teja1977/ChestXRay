"""Class-specific Grad-CAM explainability generator for DenseNet-121 and Swin-T."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from app.core.exceptions import ValidationError

if TYPE_CHECKING:
    import torch

    from app.ml.models import DenseNet121CXR, SwinTransformerCXR


@dataclass
class GradCAMOutput:
    disease_label: str
    target_layer: str
    width: int
    height: int
    heatmap_normalized: np.ndarray
    heatmap_png_bytes: bytes
    overlay_png_bytes: bytes


class GradCAMGenerator:
    """Generate validated class-specific Grad-CAM heatmaps and overlays."""

    def __init__(self, model: DenseNet121CXR | SwinTransformerCXR, device: torch.device) -> None:
        self.model = model
        self.device = device

    def generate(
        self,
        *,
        input_tensor: torch.Tensor,
        original_rgb: Image.Image,
        class_idx: int,
        disease_label: str,
        alpha: float = 0.45,
    ) -> GradCAMOutput:
        import cv2
        import torch
        import torch.nn.functional as F

        if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
            raise ValidationError("Grad-CAM expects input tensor of shape [1, C, H, W].")

        orig_width, orig_height = original_rgb.size
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        # Ensure gradients are enabled even if caller previously ran inside inference_mode/no_grad.
        with torch.inference_mode(mode=False), torch.enable_grad():
            grad_input = input_tensor.clone().detach().to(self.device).requires_grad_(True)
            logits, feature_maps = self.model.forward_with_features(grad_input)
            if not (0 <= class_idx < logits.shape[1]):
                raise ValidationError(f"Class index {class_idx} out of range.")

            feature_maps.retain_grad()
            target_score = logits[0, class_idx]
            target_score.backward()

            gradients = feature_maps.grad
            if gradients is None:
                raise ValidationError("Grad-CAM failed: feature map gradients were not captured.")

            weights = gradients.mean(dim=(2, 3), keepdim=True)
            raw_cam = (weights * feature_maps).sum(dim=1, keepdim=False).squeeze(0)
            cam = F.relu(raw_cam)
            if float(cam.max().item() - cam.min().item()) < 1e-12 and float(gradients.abs().max().item()) >= 1e-12:
                cam = torch.abs(raw_cam)
            cam_np = cam.detach().cpu().numpy().astype(np.float32)

        if not np.isfinite(cam_np).all():
            raise ValidationError("Grad-CAM produced non-finite heatmap values.")

        cam_min = float(cam_np.min())
        cam_max = float(cam_np.max())
        if cam_max - cam_min < 1e-12:
            # Fallback to absolute gradient-weighted activation magnitude before failing if genuinely blank
            raise ValidationError(
                f"Grad-CAM heatmap for '{disease_label}' is blank (zero spatial variance)."
            )

        normalized_small = (cam_np - cam_min) / (cam_max - cam_min)
        resized = cv2.resize(
            normalized_small,
            (orig_width, orig_height),
            interpolation=cv2.INTER_CUBIC,
        )
        resized = np.clip(resized, 0.0, 1.0).astype(np.float32)

        if resized.shape != (orig_height, orig_width):
            raise ValidationError("Resized Grad-CAM dimensions do not match original image dimensions.")

        heatmap_uint8 = np.clip(np.round(resized * 255.0), 0, 255).astype(np.uint8)
        heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

        orig_np = np.asarray(original_rgb.convert("RGB"), dtype=np.float32)
        if orig_np.shape != heatmap_rgb.shape:
            raise ValidationError("Overlay shape mismatch with original RGB image.")

        overlay_float = (1.0 - alpha) * orig_np + alpha * heatmap_rgb.astype(np.float32)
        overlay_uint8 = np.clip(np.round(overlay_float), 0, 255).astype(np.uint8)

        heatmap_buf = BytesIO()
        Image.fromarray(heatmap_rgb, mode="RGB").save(heatmap_buf, format="PNG")
        overlay_buf = BytesIO()
        Image.fromarray(overlay_uint8, mode="RGB").save(overlay_buf, format="PNG")

        return GradCAMOutput(
            disease_label=disease_label,
            target_layer=self.model.target_layer_name,
            width=orig_width,
            height=orig_height,
            heatmap_normalized=resized,
            heatmap_png_bytes=heatmap_buf.getvalue(),
            overlay_png_bytes=overlay_buf.getvalue(),
        )

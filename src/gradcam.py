"""Grad-CAM engine designed to work cleanly with frozen MobileNetV2 backbones.

Two common failure modes break naive PyTorch Grad-CAM on transfer-learned
MobileNetV2 models:
1. ``register_full_backward_hook`` conflicts with in-place ``ReLU6`` views.
2. When backbone weights have ``requires_grad=False``, activations detached from
   the input stop tracking gradients during the backward pass.

This implementation fixes both by using only a forward hook plus a tensor-level
gradient hook (``output.register_hook``) on the target feature map, and cloning
the input tensor with ``requires_grad_(True)`` inside ``torch.enable_grad()``.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import TracebackType

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image


@dataclass
class GradCAMResult:
    """Computed Grad-CAM heatmap and rendered visualizations."""

    heatmap: np.ndarray
    colored_heatmap: Image.Image
    overlay: Image.Image
    target_class: int
    target_score: float


def get_default_target_layer(model: nn.Module) -> nn.Module:
    """Return the final convolutional feature block suitable for Grad-CAM."""
    features = getattr(model, "features", None)
    if isinstance(features, (nn.Sequential, nn.ModuleList)) and len(features) > 0:
        return features[-1]

    last_conv: nn.Conv2d | None = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is not None:
        return last_conv

    raise ValueError("Could not locate a default convolutional target layer for Grad-CAM.")


class GradCAM:
    """Grad-CAM generator compatible with partially or fully frozen backbones."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        self.target_layer = (
            target_layer if target_layer is not None else get_default_target_layer(model)
        )
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._forward_handle: torch.utils.hooks.RemovableHandle | None = (
            self.target_layer.register_forward_hook(self._forward_hook)
        )

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad.detach()

    def _forward_hook(
        self,
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        tensor_output = output[0] if isinstance(output, tuple) else output
        self._activations = tensor_output.detach()
        if tensor_output.requires_grad:
            tensor_output.register_hook(self._save_gradient)

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, int, float]:
        """Compute a normalized ``[0, 1]`` float32 Grad-CAM heatmap.

        Returns ``(heatmap, target_class_index, target_logit_score)``.
        """
        if self._forward_handle is None:
            raise RuntimeError("GradCAM hooks have been removed; create a new instance to reuse.")

        if input_tensor.ndim == 3:
            batched = input_tensor.unsqueeze(0)
        elif input_tensor.ndim == 4:
            batched = input_tensor
        else:
            raise ValueError(
                f"Expected a 3D or 4D input tensor, got shape {tuple(input_tensor.shape)}."
            )

        if batched.shape[0] != 1:
            raise ValueError(
                f"GradCAM expects a batch size of 1, got batch size {batched.shape[0]}."
            )

        first_param = next(self.model.parameters(), None)
        device = first_param.device if first_param is not None else batched.device

        self._activations = None
        self._gradients = None
        was_training = self.model.training
        self.model.eval()

        try:
            with torch.enable_grad():
                # Ensure autograd tracks activations through frozen backbone layers.
                x = batched.detach().clone().to(device=device, dtype=torch.float32)
                x.requires_grad_(True)

                self.model.zero_grad(set_to_none=True)
                logits = self.model(x)

                num_classes = int(logits.shape[1])
                if target_class is None:
                    class_idx = int(logits.argmax(dim=1).item())
                else:
                    class_idx = int(target_class)
                    if not 0 <= class_idx < num_classes:
                        raise ValueError(
                            f"target_class {class_idx} is out of range for model with "
                            f"{num_classes} classes."
                        )

                score = logits[0, class_idx]
                score.backward()

            if self._activations is None or self._gradients is None:
                raise RuntimeError(
                    "Failed to capture target-layer activations or gradients. "
                    "Verify that target_layer executes during the forward pass and "
                    "the input tensor participates in the computation graph."
                )

            weights = self._gradients[0].mean(dim=(1, 2), keepdim=True)
            cam = torch.relu((weights * self._activations[0]).sum(dim=0))
            cam_np = cam.cpu().numpy().astype(np.float32)

            cam_min = float(cam_np.min())
            cam_max = float(cam_np.max())
            # Use 1e-12 (not 1e-8) because untrained MobileNetV2 BatchNorm layers in eval()
            # mode attenuate activations to ~1e-9..1e-11 while keeping valid spatial structure.
            if cam_max - cam_min > 1e-12:
                cam_np = (cam_np - cam_min) / (cam_max - cam_min)
            else:
                cam_np = np.zeros_like(cam_np, dtype=np.float32)

            return cam_np, class_idx, float(score.detach().item())
        finally:
            self.model.zero_grad(set_to_none=True)
            self.model.train(was_training)

    def remove_hooks(self) -> None:
        """Detach registered forward hooks from the target layer."""
        if self._forward_handle is not None:
            self._forward_handle.remove()
            self._forward_handle = None
        self._activations = None
        self._gradients = None

    def __enter__(self) -> GradCAM:
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        self.remove_hooks()


def apply_colormap(
    heatmap: np.ndarray,
    size: tuple[int, int] | None = None,
    colormap: str = "jet",
) -> Image.Image:
    """Resize and colorize a normalized ``[0, 1]`` heatmap using Pillow and Matplotlib."""
    clipped = np.ascontiguousarray(np.clip(heatmap, 0.0, 1.0), dtype=np.float32)
    if size is not None:
        resized = Image.fromarray(clipped, mode="F").resize(size, resample=Image.Resampling.BILINEAR)
        clipped = np.clip(np.asarray(resized, dtype=np.float32), 0.0, 1.0)

    cmap = matplotlib.colormaps[colormap]
    rgb = (cmap(clipped)[..., :3] * 255.0).round().astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def overlay_heatmap(
    original_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: str = "jet",
) -> tuple[Image.Image, Image.Image]:
    """Return ``(colored_heatmap, blended_overlay)`` matching ``original_image.size``."""
    rgb_image = original_image.convert("RGB")
    colored_heatmap = apply_colormap(heatmap, size=rgb_image.size, colormap=colormap)
    blend_alpha = float(np.clip(alpha, 0.0, 1.0))
    overlay = Image.blend(rgb_image, colored_heatmap, alpha=blend_alpha)
    return colored_heatmap, overlay


def generate_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_image: Image.Image,
    target_class: int | None = None,
    target_layer: nn.Module | None = None,
    alpha: float = 0.45,
    colormap: str = "jet",
) -> GradCAMResult:
    """One-shot helper that computes Grad-CAM, builds overlays, and cleans up hooks."""
    with GradCAM(model, target_layer=target_layer) as cam_engine:
        heatmap, class_idx, score = cam_engine.generate(
            input_tensor=input_tensor,
            target_class=target_class,
        )
    colored_heatmap, overlay = overlay_heatmap(
        original_image=original_image,
        heatmap=heatmap,
        alpha=alpha,
        colormap=colormap,
    )
    return GradCAMResult(
        heatmap=heatmap,
        colored_heatmap=colored_heatmap,
        overlay=overlay,
        target_class=class_idx,
        target_score=score,
    )

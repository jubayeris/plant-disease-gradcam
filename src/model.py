"""MobileNetV2 model loading, preprocessing, and inference utilities.

Supports flexible checkpoint formats (full ``nn.Module``, checkpoint dict, or raw
``state_dict``) and resolves class names dynamically from explicit arguments,
checkpoint metadata, or ``experiments/test_metrics.json`` without relying on
hardcoded dataset labels.
"""

from __future__ import annotations

import json
import logging
import pickle
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms

logger = logging.getLogger(__name__)

DEFAULT_IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_MODEL_PATH = Path("models/mobilenetv2_plant_disease_best.pt")
DEFAULT_METRICS_PATH = Path("experiments/test_metrics.json")

_STATE_DICT_KEYS = ("model_state_dict", "state_dict", "model_state", "weights", "net")
_CLASS_LIST_KEYS = ("class_names", "classes", "labels", "label_names")
_IDX_TO_CLASS_KEYS = ("idx_to_class", "id2label")
_CLASS_TO_IDX_KEYS = ("class_to_idx", "label2id")
_PER_CLASS_DICT_KEYS = ("per_class", "per_class_metrics", "classification_report")
_REPORT_SUMMARY_KEYS = frozenset(
    {
        "accuracy",
        "macro avg",
        "weighted avg",
        "micro avg",
        "samples avg",
        "overall",
        "summary",
        "support",
    }
)


@dataclass
class LoadedModel:
    """Container for a loaded classification model and resolved metadata."""

    model: nn.Module
    class_names: list[str]
    device: torch.device
    image_size: int
    class_names_source: str
    checkpoint_metadata: dict[str, Any] = field(default_factory=dict)
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD


@dataclass
class PredictionResult:
    """Structured inference result for a single input image."""

    predicted_class: str
    predicted_index: int
    confidence: float
    top_k: list[tuple[str, float]]
    probabilities: list[float]


def get_device(preferred: str | None = None) -> torch.device:
    """Select the best available torch device unless one is explicitly preferred."""
    if preferred is not None:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_rgb_image(image_source: Image.Image | str | Path | BinaryIO) -> Image.Image:
    """Load an image, apply EXIF orientation correction, and convert it to RGB."""
    if isinstance(image_source, Image.Image):
        img = image_source.copy()
    else:
        with Image.open(image_source) as opened:
            img = opened.copy()
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def get_preprocess_transform(
    image_size: int = DEFAULT_IMAGE_SIZE,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> transforms.Compose:
    """Build standard ImageNet evaluation preprocessing transforms."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=tuple(float(x) for x in mean), std=tuple(float(x) for x in std)),
        ]
    )


def preprocess_image(
    image: Image.Image | str | Path | BinaryIO,
    image_size: int = DEFAULT_IMAGE_SIZE,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> torch.Tensor:
    """Preprocess an image into a ``(1, 3, image_size, image_size)`` float32 tensor."""
    rgb_image = load_rgb_image(image)
    tensor = get_preprocess_transform(image_size=image_size, mean=mean, std=std)(rgb_image)
    return tensor.unsqueeze(0).to(dtype=torch.float32)


def _title_word(word: str) -> str:
    """Title-case a token while preserving short all-caps acronyms (e.g., TYLCV)."""
    letters = [ch for ch in word if ch.isalpha()]
    if len(letters) >= 2 and all(ch.isupper() for ch in letters):
        return word
    return word.title()


def _format_segment(segment: str) -> str:
    cleaned = re.sub(r"\s+", " ", segment.replace("_", " ")).strip()
    if not cleaned:
        return ""
    return " ".join(_title_word(token) for token in cleaned.split(" "))


def format_class_label(raw_label: str) -> str:
    """Format raw dataset class names into human-readable display text.

    Converts PlantVillage-style names such as ``"Tomato___Late_blight"`` or
    ``"Pepper,_bell___Bacterial_spot"`` into ``"Tomato — Late Blight"`` and
    ``"Pepper, Bell — Bacterial Spot"`` while leaving simple labels unchanged.
    """
    label = raw_label.strip()
    if not label:
        return raw_label
    if "___" in label:
        parts = [_format_segment(part) for part in label.split("___")]
        parts = [part for part in parts if part]
        return " — ".join(parts) if parts else label
    if "_" in label:
        formatted = _format_segment(label)
        return formatted if formatted else label
    return re.sub(r"\s+", " ", label)


def build_mobilenetv2(
    num_classes: int,
    pretrained: bool = False,
    freeze_backbone: bool = False,
    dropout: float = 0.3,
) -> nn.Module:
    """Construct a MobileNetV2 classifier with a configurable output head."""
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}.")
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(model.last_channel, num_classes),
    )
    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False
    return model


def _extract_classes_from_dict(data: Mapping[str, Any]) -> list[str] | None:
    """Extract ordered class names from common checkpoint or metrics dict schemas."""
    # 1. Direct list/tuple keys
    for key in _CLASS_LIST_KEYS:
        value = data.get(key)
        if isinstance(value, (list, tuple)) and len(value) > 0:
            if all(isinstance(item, (str, int, float)) for item in value):
                return [str(item) for item in value]

    # 2. Index-to-class mappings (e.g., {"0": "Healthy", "1": "Blight"})
    for key in _IDX_TO_CLASS_KEYS:
        value = data.get(key)
        if isinstance(value, Mapping) and len(value) > 0:
            try:
                sorted_items = sorted(value.items(), key=lambda kv: int(kv[0]))
            except (TypeError, ValueError):
                continue
            return [str(label) for _, label in sorted_items]

    # 3. Class-to-index mappings (e.g., {"Healthy": 0, "Blight": 1})
    for key in _CLASS_TO_IDX_KEYS:
        value = data.get(key)
        if isinstance(value, Mapping) and len(value) > 0:
            try:
                sorted_items = sorted(value.items(), key=lambda kv: int(kv[1]))
            except (TypeError, ValueError):
                continue
            return [str(label) for label, _ in sorted_items]

    # 4. Nested per-class metrics or sklearn classification_report dicts
    for key in _PER_CLASS_DICT_KEYS:
        value = data.get(key)
        if isinstance(value, Mapping) and len(value) > 0:
            labels = [
                str(k)
                for k in value.keys()
                if str(k).strip().lower() not in _REPORT_SUMMARY_KEYS
            ]
            if labels:
                return labels

    return None


def load_class_names_from_metrics(metrics_path: str | Path) -> list[str] | None:
    """Load class names from a JSON metrics file if it exists and contains them."""
    path = Path(metrics_path)
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read metrics JSON at %s: %s", path, exc)
        return None
    if not isinstance(payload, Mapping):
        return None
    return _extract_classes_from_dict(payload)


def resolve_class_names(
    num_classes: int,
    explicit_class_names: Sequence[str] | None = None,
    checkpoint_dict: Mapping[str, Any] | None = None,
    metrics_path: str | Path | None = None,
) -> tuple[list[str], str]:
    """Resolve class labels dynamically with explicit > checkpoint > metrics > fallback priority."""
    candidates: list[tuple[str, list[str] | None]] = []

    if explicit_class_names is not None:
        candidates.append(("explicit", [str(name) for name in explicit_class_names]))

    if checkpoint_dict is not None:
        ckpt_classes = _extract_classes_from_dict(checkpoint_dict)
        if ckpt_classes is not None:
            candidates.append(("checkpoint", ckpt_classes))

    if metrics_path is not None:
        metrics_classes = load_class_names_from_metrics(metrics_path)
        if metrics_classes is not None:
            candidates.append(("metrics_json", metrics_classes))

    for source, names in candidates:
        if len(names) != num_classes:
            raise ValueError(
                f"Class count mismatch from '{source}': expected {num_classes} classes "
                f"to match the model output layer, but found {len(names)}."
            )
        return names, source

    return [f"Class {i}" for i in range(num_classes)], "fallback"


def _is_tensor_state_dict(obj: Any) -> bool:
    return (
        isinstance(obj, Mapping)
        and len(obj) > 0
        and all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in obj.items())
    )


def _strip_common_prefix(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip DataParallel ``module.`` or wrapper ``model.`` prefixes when dominant."""
    result = {str(k): v for k, v in state_dict.items()}
    for prefix in ("module.", "model."):
        keys = list(result.keys())
        matching = sum(1 for k in keys if k.startswith(prefix))
        if keys and matching / len(keys) > 0.5:
            result = {
                (k[len(prefix) :] if k.startswith(prefix) else k): v
                for k, v in result.items()
            }
    return result


def _reconstruct_classifier_from_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    default_dropout: float = 0.3,
) -> tuple[nn.Module, int]:
    """Reconstruct MobileNetV2's classifier head to match ``state_dict`` exactly."""
    # Case 1: Single bare Linear head ("classifier.weight" / "classifier.bias")
    if "classifier.weight" in state_dict:
        weight = state_dict["classifier.weight"]
        if weight.ndim != 2:
            raise ValueError(
                f"Expected 2D tensor for 'classifier.weight', got shape {tuple(weight.shape)}."
            )
        out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
        has_bias = "classifier.bias" in state_dict
        return nn.Linear(in_features, out_features, bias=has_bias), out_features

    # Case 2: Indexed Sequential head ("classifier.<idx>.<param>")
    indexed_params: dict[int, dict[str, torch.Tensor]] = {}
    for key, tensor in state_dict.items():
        match = re.match(r"^classifier\.(\d+)\.(.+)$", key)
        if match:
            idx = int(match.group(1))
            param_name = match.group(2)
            indexed_params.setdefault(idx, {})[param_name] = tensor

    if not indexed_params:
        raise ValueError("Could not find any 'classifier.*' parameters in checkpoint state_dict.")

    param_modules: dict[int, nn.Module] = {}
    linear_indices: list[int] = []
    for idx in sorted(indexed_params.keys()):
        params = indexed_params[idx]
        if "running_mean" in params:
            num_features = int(params["running_mean"].shape[0])
            affine = "weight" in params
            param_modules[idx] = nn.BatchNorm1d(num_features, affine=affine)
        elif "weight" in params and params["weight"].ndim == 2:
            out_features, in_features = (
                int(params["weight"].shape[0]),
                int(params["weight"].shape[1]),
            )
            has_bias = "bias" in params
            param_modules[idx] = nn.Linear(in_features, out_features, bias=has_bias)
            linear_indices.append(idx)
        elif "weight" in params and params["weight"].ndim == 1:
            param_modules[idx] = nn.LayerNorm(int(params["weight"].shape[0]))
        else:
            raise ValueError(
                f"Unsupported classifier layer at index {idx} with keys {sorted(params.keys())}."
            )

    if not linear_indices:
        raise ValueError("No Linear output layer found in classifier state_dict keys.")

    final_linear_idx = max(linear_indices)
    num_classes = int(param_modules[final_linear_idx].out_features)  # type: ignore[arg-type]

    # Standard single-Linear head at index 1 (e.g., Sequential(Dropout, Linear))
    if len(param_modules) == 1 and final_linear_idx == 1:
        return (
            nn.Sequential(nn.Dropout(p=default_dropout), param_modules[1]),
            num_classes,
        )

    # Reconstruct Sequential placing parameterized modules at exact indices and
    # filling parameterless gaps with ReLU (after hidden Linear/BN) or Dropout.
    max_idx = max(param_modules.keys())
    modules: list[nn.Module] = []
    for idx in range(max_idx + 1):
        if idx in param_modules:
            modules.append(param_modules[idx])
        else:
            prev_mod = modules[idx - 1] if idx > 0 else None
            next_mod = param_modules.get(idx + 1)
            is_after_hidden_param = (
                isinstance(prev_mod, (nn.Linear, nn.BatchNorm1d, nn.LayerNorm))
                and idx < final_linear_idx
                and not isinstance(next_mod, (nn.BatchNorm1d, nn.LayerNorm))
            )
            if is_after_hidden_param:
                modules.append(nn.ReLU(inplace=False))
            else:
                modules.append(nn.Dropout(p=default_dropout))

    return nn.Sequential(*modules), num_classes


def _infer_num_classes_from_module(model: nn.Module) -> int:
    last_linear: nn.Linear | None = None
    for module in model.modules():
        if isinstance(module, nn.Linear):
            last_linear = module
    if last_linear is None:
        raise ValueError("Could not infer number of classes: no nn.Linear layer found in model.")
    return int(last_linear.out_features)


def _extract_metadata(checkpoint_dict: Mapping[str, Any], state_key: str) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for key, value in checkpoint_dict.items():
        if key == state_key:
            continue
        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                metadata[key] = value.item()
            continue
        if isinstance(value, Mapping) and any(isinstance(v, torch.Tensor) for v in value.values()):
            continue
        metadata[key] = value
    return metadata


def _load_checkpoint_object(path: Path, map_location: torch.device) -> Any:
    """Load a PyTorch checkpoint safely, falling back only if legacy metadata requires it."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError) as exc:
        logger.warning(
            "Loading %s with weights_only=True failed (%s); retrying with weights_only=False. "
            "Only load checkpoints from trusted sources.",
            path,
            exc,
        )
        return torch.load(path, map_location=map_location, weights_only=False)


def _resolve_image_size(
    explicit_image_size: int | None,
    checkpoint_dict: Mapping[str, Any] | None,
) -> int:
    if explicit_image_size is not None:
        return int(explicit_image_size)
    if checkpoint_dict is not None:
        for key in ("image_size", "img_size"):
            value = checkpoint_dict.get(key)
            if isinstance(value, int) and value > 0:
                return value
            if isinstance(value, (list, tuple)) and len(value) >= 1 and isinstance(value[0], int):
                return int(value[0])
    return DEFAULT_IMAGE_SIZE


def _resolve_norm_stats(
    checkpoint_dict: Mapping[str, Any] | None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Read optional 3-channel normalization mean/std from checkpoint metadata."""
    mean = IMAGENET_MEAN
    std = IMAGENET_STD
    if checkpoint_dict is None:
        return mean, std

    def _as_triple(raw: Any) -> tuple[float, float, float] | None:
        if isinstance(raw, (list, tuple)) and len(raw) == 3:
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw):
                return (float(raw[0]), float(raw[1]), float(raw[2]))
        return None

    parsed_mean = _as_triple(checkpoint_dict.get("imagenet_mean"))
    parsed_std = _as_triple(checkpoint_dict.get("imagenet_std"))
    if parsed_mean is not None:
        mean = parsed_mean
    if parsed_std is not None:
        std = parsed_std
    return mean, std


def load_model(
    checkpoint_path: str | Path = DEFAULT_MODEL_PATH,
    metrics_path: str | Path | None = DEFAULT_METRICS_PATH,
    class_names: Sequence[str] | None = None,
    device: str | torch.device | None = None,
    image_size: int | None = None,
) -> LoadedModel:
    """Load a trained MobileNetV2 checkpoint and resolve class labels dynamically.

    Supports three checkpoint formats:
    1. A full pickled ``torch.nn.Module``.
    2. A checkpoint ``dict`` containing ``model_state_dict``, ``state_dict``,
       ``model_state``, ``weights``, or ``net``.
    3. A raw ``state_dict`` mapping parameter names to tensors.
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found at '{path}'. "
            "Download 'mobilenetv2_plant_disease_best.pt' from Google Drive and place it in models/."
        )

    resolved_device = torch.device(device) if device is not None else get_device()
    checkpoint = _load_checkpoint_object(path, map_location=resolved_device)

    checkpoint_dict: Mapping[str, Any] | None = None
    metadata: dict[str, Any] = {}

    if isinstance(checkpoint, nn.Module):
        model = checkpoint
        num_classes = _infer_num_classes_from_module(model)
    elif isinstance(checkpoint, Mapping):
        state_key = next((k for k in _STATE_DICT_KEYS if k in checkpoint), None)
        if state_key is not None:
            raw_state_dict = checkpoint[state_key]
            if not _is_tensor_state_dict(raw_state_dict):
                raise ValueError(
                    f"Checkpoint key '{state_key}' does not contain a valid tensor state_dict."
                )
            checkpoint_dict = checkpoint
            metadata = _extract_metadata(checkpoint, state_key=state_key)
        elif _is_tensor_state_dict(checkpoint):
            raw_state_dict = checkpoint
        else:
            raise ValueError(
                f"Unrecognized checkpoint dict format in '{path}'. Expected a raw state_dict "
                f"or one of the keys {_STATE_DICT_KEYS}."
            )

        normalized_state_dict = _strip_common_prefix(raw_state_dict)
        classifier_head, num_classes = _reconstruct_classifier_from_state_dict(normalized_state_dict)
        model = build_mobilenetv2(num_classes=num_classes, pretrained=False)
        model.classifier = classifier_head
        model.load_state_dict(normalized_state_dict, strict=True)
    else:
        raise ValueError(
            f"Unsupported checkpoint object type '{type(checkpoint).__name__}' in '{path}'."
        )

    resolved_classes, source = resolve_class_names(
        num_classes=num_classes,
        explicit_class_names=class_names,
        checkpoint_dict=checkpoint_dict,
        metrics_path=metrics_path,
    )
    resolved_image_size = _resolve_image_size(image_size, checkpoint_dict)
    resolved_mean, resolved_std = _resolve_norm_stats(checkpoint_dict)

    model.to(resolved_device)
    model.eval()

    return LoadedModel(
        model=model,
        class_names=resolved_classes,
        device=resolved_device,
        image_size=resolved_image_size,
        class_names_source=source,
        checkpoint_metadata=metadata,
        mean=resolved_mean,
        std=resolved_std,
    )


def predict(
    model: nn.Module,
    image: torch.Tensor | Image.Image | str | Path | BinaryIO,
    class_names: Sequence[str],
    device: str | torch.device | None = None,
    top_k: int = 5,
    image_size: int = DEFAULT_IMAGE_SIZE,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> PredictionResult:
    """Run forward inference on a single image or tensor and return probabilities."""
    if not class_names:
        raise ValueError("class_names must be a non-empty sequence.")
    if device is not None:
        resolved_device = torch.device(device)
    else:
        first_param = next(model.parameters(), None)
        resolved_device = first_param.device if first_param is not None else get_device()

    if isinstance(image, torch.Tensor):
        input_tensor = image.detach()
        if input_tensor.ndim == 3:
            input_tensor = input_tensor.unsqueeze(0)
        if input_tensor.ndim != 4:
            raise ValueError(
                f"Expected a 3D or 4D tensor for inference, got shape {tuple(input_tensor.shape)}."
            )
        input_tensor = input_tensor.to(device=resolved_device, dtype=torch.float32)
    else:
        input_tensor = preprocess_image(
            image,
            image_size=image_size,
            mean=mean,
            std=std,
        ).to(resolved_device)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            logits = model(input_tensor)
            if logits.shape[1] != len(class_names):
                raise ValueError(
                    f"Model outputs {logits.shape[1]} classes, but {len(class_names)} "
                    "class names were provided."
                )
            probs = torch.softmax(logits, dim=1)[0]
    finally:
        model.train(was_training)

    k = max(1, min(int(top_k), len(class_names)))
    top_values, top_indices = torch.topk(probs, k=k)

    prob_list = [float(p) for p in probs.cpu().tolist()]
    top_k_list = [
        (str(class_names[int(idx)]), float(val))
        for val, idx in zip(top_values.cpu().tolist(), top_indices.cpu().tolist())
    ]
    predicted_index = int(top_indices[0].item())
    predicted_class = str(class_names[predicted_index])
    confidence = float(top_values[0].item())

    return PredictionResult(
        predicted_class=predicted_class,
        predicted_index=predicted_index,
        confidence=confidence,
        top_k=top_k_list,
        probabilities=prob_list,
    )

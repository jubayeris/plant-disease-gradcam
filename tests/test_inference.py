"""Offline automated tests for preprocessing, checkpoint loading, inference, and Grad-CAM."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.gradcam import GradCAM, generate_gradcam, get_default_target_layer
from src.model import (
    build_mobilenetv2,
    format_class_label,
    load_model,
    predict,
    preprocess_image,
)


def _make_sample_image(size: tuple[int, int] = (320, 240), mode: str = "RGB") -> Image.Image:
    rng = np.random.default_rng(42)
    width, height = size
    if mode == "L":
        arr = rng.integers(0, 256, size=(height, width), dtype=np.uint8)
    elif mode == "RGBA":
        arr = rng.integers(0, 256, size=(height, width, 4), dtype=np.uint8)
    else:
        arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode=mode)


def test_preprocess_image_handles_rgb_rgba_and_grayscale() -> None:
    for mode in ("RGB", "RGBA", "L"):
        img = _make_sample_image(size=(300, 180), mode=mode)
        tensor = preprocess_image(img, image_size=224)
        assert tensor.shape == (1, 3, 224, 224)
        assert tensor.dtype == torch.float32
        assert torch.isfinite(tensor).all()


def test_predict_returns_valid_probabilities_and_topk() -> None:
    torch.manual_seed(0)
    classes = ["Apple___Apple_scab", "Apple___Black_rot", "Apple___Healthy", "Corn___Common_rust"]
    model = build_mobilenetv2(num_classes=len(classes), pretrained=False)
    img = _make_sample_image()

    result = predict(model=model, image=img, class_names=classes, device="cpu", top_k=3)

    assert len(result.probabilities) == len(classes)
    assert np.isclose(sum(result.probabilities), 1.0, atol=1e-5)
    assert all(0.0 <= p <= 1.0 for p in result.probabilities)
    assert len(result.top_k) == 3
    scores = [score for _, score in result.top_k]
    assert scores == sorted(scores, reverse=True)
    assert result.predicted_class == result.top_k[0][0]
    assert result.confidence == pytest.approx(result.top_k[0][1])


def test_load_model_from_dict_checkpoint_custom_classes(tmp_path: Path) -> None:
    torch.manual_seed(1)
    classes = ["CropA___Healthy", "CropA___Blight", "CropB___Rust"]
    model = build_mobilenetv2(num_classes=len(classes), pretrained=False)
    model.eval()

    ckpt_path = tmp_path / "model_dict.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": classes,
            "epoch": 12,
            "image_size": 224,
        },
        ckpt_path,
    )

    loaded = load_model(checkpoint_path=ckpt_path, metrics_path=None, device="cpu")
    assert loaded.class_names == classes
    assert loaded.class_names_source == "checkpoint"
    assert loaded.image_size == 224
    assert loaded.checkpoint_metadata["epoch"] == 12

    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        expected = model(x)
        actual = loaded.model(x)
    assert torch.allclose(actual, expected, atol=1e-6)


@pytest.mark.parametrize("schema", ["class_names", "classification_report"])
def test_load_model_from_raw_state_dict_uses_metrics_json_classes(
    tmp_path: Path, schema: str
) -> None:
    torch.manual_seed(2)
    classes = ["Leaf___Healthy", "Leaf___Spot", "Leaf___Mildew"]
    model = build_mobilenetv2(num_classes=len(classes), pretrained=False)

    ckpt_path = tmp_path / "raw_weights.pt"
    torch.save(model.state_dict(), ckpt_path)

    metrics_path = tmp_path / "test_metrics.json"
    if schema == "class_names":
        payload = {"accuracy": 0.91, "class_names": classes}
    else:
        payload = {
            "accuracy": 0.91,
            "classification_report": {
                **{name: {"precision": 0.9, "recall": 0.9, "f1-score": 0.9} for name in classes},
                "accuracy": 0.91,
                "macro avg": {"precision": 0.9, "recall": 0.9, "f1-score": 0.9},
                "weighted avg": {"precision": 0.9, "recall": 0.9, "f1-score": 0.9},
            },
        }
    metrics_path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_model(checkpoint_path=ckpt_path, metrics_path=metrics_path, device="cpu")
    assert loaded.class_names == classes
    assert loaded.class_names_source == "metrics_json"


def test_load_model_supports_dataparallel_prefix_and_custom_head(tmp_path: Path) -> None:
    torch.manual_seed(3)
    classes = ["Citrus___Healthy", "Citrus___Greening", "Citrus___Canker", "Citrus___Scab"]
    model = build_mobilenetv2(num_classes=len(classes), pretrained=False)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(model.last_channel, 64),
        nn.ReLU(inplace=False),
        nn.Dropout(p=0.2),
        nn.Linear(64, len(classes)),
    )
    model.eval()

    prefixed_state = {f"module.{k}": v for k, v in model.state_dict().items()}
    ckpt_path = tmp_path / "dp_custom_head.pt"
    torch.save({"state_dict": prefixed_state, "classes": classes}, ckpt_path)

    loaded = load_model(checkpoint_path=ckpt_path, metrics_path=None, device="cpu")
    assert loaded.class_names == classes
    assert loaded.class_names_source == "checkpoint"

    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(loaded.model(x), model(x), atol=1e-6)


def test_load_model_fallback_classes_when_no_metadata(tmp_path: Path) -> None:
    model = build_mobilenetv2(num_classes=5, pretrained=False)
    ckpt_path = tmp_path / "no_meta.pt"
    torch.save(model.state_dict(), ckpt_path)

    loaded = load_model(
        checkpoint_path=ckpt_path,
        metrics_path=tmp_path / "does_not_exist.json",
        device="cpu",
    )
    assert loaded.class_names == [f"Class {i}" for i in range(5)]
    assert loaded.class_names_source == "fallback"


@pytest.mark.parametrize("freeze_all", [False, True])
def test_gradcam_works_with_frozen_backbone_and_fully_frozen_model(freeze_all: bool) -> None:
    torch.manual_seed(7)
    model = build_mobilenetv2(num_classes=4, pretrained=False, freeze_backbone=True)
    if freeze_all:
        for param in model.parameters():
            param.requires_grad = False
    model.eval()

    target_layer = get_default_target_layer(model)
    original_image = _make_sample_image(size=(320, 240), mode="RGB")
    input_tensor = preprocess_image(original_image, image_size=224)

    result = generate_gradcam(
        model=model,
        input_tensor=input_tensor,
        original_image=original_image,
        target_layer=target_layer,
        alpha=0.45,
        colormap="jet",
    )

    assert result.heatmap.shape == (7, 7)
    assert result.heatmap.dtype == np.float32
    assert np.isfinite(result.heatmap).all()
    assert 0.0 <= float(result.heatmap.min()) <= float(result.heatmap.max()) <= 1.0
    assert float(result.heatmap.max()) > 0.0

    assert result.colored_heatmap.mode == "RGB"
    assert result.overlay.mode == "RGB"
    assert result.colored_heatmap.size == (320, 240)
    assert result.overlay.size == (320, 240)
    assert len(target_layer._forward_hooks) == 0
    assert not model.training


def test_gradcam_explicit_target_class_and_invalid_index() -> None:
    torch.manual_seed(11)
    model = build_mobilenetv2(num_classes=4, pretrained=False, freeze_backbone=True)
    img = _make_sample_image(size=(224, 224))
    tensor = preprocess_image(img, image_size=224)

    with GradCAM(model) as cam:
        heatmap, class_idx, score = cam.generate(tensor, target_class=2)
        assert class_idx == 2
        assert np.isfinite(score)
        assert heatmap.shape == (7, 7)

        with pytest.raises((ValueError, IndexError)):
            cam.generate(tensor, target_class=4)

        with pytest.raises((ValueError, IndexError)):
            cam.generate(tensor, target_class=-1)

    target_layer = get_default_target_layer(model)
    assert len(target_layer._forward_hooks) == 0


def test_missing_checkpoint_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model(checkpoint_path=tmp_path / "missing.pt", device="cpu")


def test_format_class_label() -> None:
    assert format_class_label("Tomato___Late_blight") == "Tomato — Late Blight"
    assert format_class_label("Pepper,_bell___Bacterial_spot") == "Pepper, Bell — Bacterial Spot"
    assert format_class_label("Class 0") == "Class 0"
    assert format_class_label("Healthy") == "Healthy"


def test_load_model_matches_colab_checkpoint_schema(tmp_path: Path) -> None:
    torch.manual_seed(21)
    classes = ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"]
    class_to_idx = {name: idx for idx, name in enumerate(classes)}
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    model = build_mobilenetv2(
        num_classes=len(classes),
        pretrained=False,
        freeze_backbone=True,
        dropout=0.3,
    )
    model.eval()

    ckpt_path = tmp_path / "mobilenetv2_plant_disease_best.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": classes,
            "class_to_idx": class_to_idx,
            "img_size": 224,
            "imagenet_mean": mean,
            "imagenet_std": std,
            "epoch": 9,
            "val_loss": 0.0434,
            "val_acc": 0.9969,
        },
        ckpt_path,
    )

    loaded = load_model(checkpoint_path=ckpt_path, metrics_path=None, device="cpu")
    assert loaded.class_names == classes
    assert loaded.class_names_source == "checkpoint"
    assert loaded.image_size == 224
    assert loaded.mean == tuple(mean)
    assert loaded.std == tuple(std)
    assert loaded.checkpoint_metadata["epoch"] == 9
    assert loaded.checkpoint_metadata["val_loss"] == pytest.approx(0.0434)
    assert loaded.checkpoint_metadata["val_acc"] == pytest.approx(0.9969)

    img = _make_sample_image(size=(256, 256), mode="RGB")
    input_tensor = preprocess_image(
        img,
        image_size=loaded.image_size,
        mean=loaded.mean,
        std=loaded.std,
    )
    pred = predict(
        model=loaded.model,
        image=img,
        class_names=loaded.class_names,
        device=loaded.device,
        top_k=3,
        image_size=loaded.image_size,
        mean=loaded.mean,
        std=loaded.std,
    )
    assert len(pred.top_k) == 3
    assert np.isclose(sum(pred.probabilities), 1.0, atol=1e-5)

    cam_result = generate_gradcam(
        model=loaded.model,
        input_tensor=input_tensor,
        original_image=img,
    )
    assert cam_result.heatmap.shape == (7, 7)
    assert np.isfinite(cam_result.heatmap).all()
    assert cam_result.overlay.size == (256, 256)


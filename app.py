"""Streamlit web application for plant disease classification with Grad-CAM."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image

from src.gradcam import generate_gradcam, get_default_target_layer
from src.model import (
    DEFAULT_IMAGE_SIZE,
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    LoadedModel,
    build_mobilenetv2,
    format_class_label,
    get_device,
    load_model,
    load_rgb_image,
    predict,
    preprocess_image,
)

st.set_page_config(
    page_title="Plant Disease Grad-CAM",
    page_icon="🌿",
    layout="wide",
)

DEMO_CLASSES = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
]
COLORMAP_OPTIONS = ["jet", "turbo", "inferno", "viridis", "magma"]
EVAL_PAIR_FIGURES = [
    ("Training Curves", Path("experiments/training_curves.png")),
    ("Confusion Matrix", Path("experiments/confusion_matrix.png")),
]
GRADCAM_GRID_FIGURE = ("Grad-CAM Test Samples", Path("experiments/gradcam_test_samples.png"))


@st.cache_resource(show_spinner="Loading MobileNetV2 checkpoint...")
def _load_cached_model(
    checkpoint_path: str,
    metrics_path: str,
    ckpt_mtime: float,
    metrics_mtime: float,
) -> LoadedModel:
    _ = (ckpt_mtime, metrics_mtime)  # Invalidate cache when artifacts change on disk.
    return load_model(
        checkpoint_path=checkpoint_path,
        metrics_path=metrics_path if metrics_path else None,
    )


@st.cache_resource(show_spinner="Initializing untrained demo MobileNetV2...")
def _load_demo_model() -> LoadedModel:
    device = get_device()
    model = build_mobilenetv2(
        num_classes=len(DEMO_CLASSES),
        pretrained=False,
        freeze_backbone=True,
    )
    model.to(device)
    model.eval()
    return LoadedModel(
        model=model,
        class_names=DEMO_CLASSES.copy(),
        device=device,
        image_size=DEFAULT_IMAGE_SIZE,
        class_names_source="demo_untrained",
        checkpoint_metadata={"mode": "pipeline_demo_untrained"},
    )


def _file_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.is_file() else 0.0


def _image_to_png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _format_metric_value(key: str, value: float | int) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    lower_key = key.lower()
    if lower_key in {"val_acc", "test_acc", "train_acc", "accuracy"} or lower_key.endswith("_acc"):
        return f"{value * 100:.2f}%" if 0.0 <= value <= 1.0 else f"{value:.2f}%"
    return f"{value:.4f}"


def _extract_numeric_summary_metrics(payload: dict[str, Any]) -> list[tuple[str, float | int]]:
    items: list[tuple[str, float | int]] = []
    for key, value in payload.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            items.append((key, value))
    return items


def _build_classification_report_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, stats in report.items():
        if not isinstance(stats, dict):
            continue
        rows.append(
            {
                "Class / Summary": format_class_label(str(label))
                if str(label) not in {"macro avg", "weighted avg"}
                else str(label).title(),
                "Precision": f"{float(stats.get('precision', 0.0)):.2f}",
                "Recall": f"{float(stats.get('recall', 0.0)):.2f}",
                "F1-Score": f"{float(stats.get('f1-score', 0.0)):.2f}",
                "Support": int(stats.get("support", 0)),
            }
        )
    return rows


def _render_sidebar() -> dict[str, Any]:
    with st.sidebar:
        st.header("Configuration")

        ckpt_path_str = st.text_input(
            "Model checkpoint path",
            value=str(DEFAULT_MODEL_PATH),
            help="Path to mobilenetv2_plant_disease_best.pt downloaded from Google Drive.",
        )
        metrics_path_str = st.text_input(
            "Metrics JSON path",
            value=str(DEFAULT_METRICS_PATH),
            help="Optional JSON file containing test metrics and/or custom class names.",
        )

        ckpt_path = Path(ckpt_path_str.strip()) if ckpt_path_str.strip() else DEFAULT_MODEL_PATH
        metrics_path = (
            Path(metrics_path_str.strip()) if metrics_path_str.strip() else DEFAULT_METRICS_PATH
        )

        st.subheader("Artifact Status")
        ckpt_exists = ckpt_path.is_file()
        metrics_exists = metrics_path.is_file()
        if ckpt_exists:
            st.success(f"Checkpoint found: `{ckpt_path}`")
        else:
            st.warning(f"Checkpoint missing: `{ckpt_path}`")

        if metrics_exists:
            st.success(f"Metrics JSON found: `{metrics_path}`")
        else:
            st.info(f"Metrics JSON missing: `{metrics_path}`")

        demo_mode = False
        if not ckpt_exists:
            st.divider()
            demo_mode = st.checkbox(
                "Pipeline Demo Mode (Untrained MobileNetV2)",
                value=False,
                help=(
                    "Instantiates an untrained MobileNetV2 solely to preview the "
                    "inference + Grad-CAM UI before placing your trained checkpoint."
                ),
            )
            if demo_mode:
                st.warning(
                    "Demo weights are randomly initialized and untrained. "
                    "Outputs are for UI smoke-testing only."
                )

        st.divider()
        st.subheader("Grad-CAM Controls")
        alpha = st.slider(
            "Heatmap overlay opacity",
            min_value=0.0,
            max_value=1.0,
            value=0.45,
            step=0.05,
        )
        colormap = st.selectbox("Colormap", options=COLORMAP_OPTIONS, index=0)
        top_k = st.slider("Top-K predictions", min_value=1, max_value=10, value=3, step=1)

    return {
        "ckpt_path": ckpt_path,
        "metrics_path": metrics_path,
        "ckpt_exists": ckpt_exists,
        "metrics_exists": metrics_exists,
        "demo_mode": demo_mode,
        "alpha": alpha,
        "colormap": colormap,
        "top_k": top_k,
    }


def _render_diagnose_tab(
    loaded: LoadedModel | None,
    is_demo: bool,
    ckpt_path: Path,
    alpha: float,
    colormap: str,
    top_k: int,
) -> None:
    st.subheader("Leaf Image Diagnosis & Grad-CAM Explanation")

    if loaded is None:
        st.warning("No trained model checkpoint was found.")
        st.markdown(
            f"""
            **Setup required**
            1. Download `mobilenetv2_plant_disease_best.pt` from Google Drive.
            2. Place it at `{ckpt_path}`.
            3. *(Optional)* Place `test_metrics.json` in `experiments/` so custom class labels
               load automatically if they are not stored inside the checkpoint.
            4. Refresh the app — or enable **Pipeline Demo Mode (Untrained MobileNetV2)**
               in the sidebar to smoke-test the interface without a checkpoint.
            """
        )
        return

    if is_demo:
        st.warning(
            "Running in **Pipeline Demo Mode** with an **untrained** MobileNetV2. "
            "Predictions and heatmaps are synthetic smoke-test output and have no diagnostic meaning."
        )

    target_options = ["Top Predicted Class"] + [
        f"{idx}: {format_class_label(name)} ({name})"
        for idx, name in enumerate(loaded.class_names)
    ]
    selected_target_label = st.selectbox(
        "Grad-CAM target class",
        options=target_options,
        index=0,
        help="Visualize the top predicted class or inspect attention for any specific class.",
    )
    target_class: int | None = None
    if selected_target_label != "Top Predicted Class":
        target_class = int(selected_target_label.split(":", 1)[0])

    uploaded = st.file_uploader(
        "Upload a plant leaf image",
        type=["jpg", "jpeg", "png", "webp"],
        help="Images are converted to RGB, EXIF-oriented, and resized to model input dimensions.",
    )
    if uploaded is None:
        st.info("Upload a leaf image (JPG, PNG, or WEBP) to run classification and Grad-CAM.")
        return

    original_image = load_rgb_image(uploaded)
    input_tensor = preprocess_image(
        original_image,
        image_size=loaded.image_size,
        mean=loaded.mean,
        std=loaded.std,
    )

    t0 = time.perf_counter()
    pred = predict(
        model=loaded.model,
        image=input_tensor,
        class_names=loaded.class_names,
        device=loaded.device,
        top_k=top_k,
        image_size=loaded.image_size,
        mean=loaded.mean,
        std=loaded.std,
    )
    infer_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    cam_result = generate_gradcam(
        model=loaded.model,
        input_tensor=input_tensor,
        original_image=original_image,
        target_class=target_class,
        alpha=alpha,
        colormap=colormap,
    )
    cam_ms = (time.perf_counter() - t1) * 1000.0

    formatted_pred = format_class_label(pred.predicted_class)
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Class", formatted_pred)
    m2.metric("Confidence", f"{pred.confidence * 100:.2f}%")
    m3.metric("Inference + Grad-CAM", f"{infer_ms + cam_ms:.1f} ms")
    st.caption(
        f"Raw label: `{pred.predicted_class}` · "
        f"Grad-CAM target: `{loaded.class_names[cam_result.target_class]}` "
        f"(logit `{cam_result.target_score:.3f}`) · "
        f"Forward: `{infer_ms:.1f} ms` · Grad-CAM: `{cam_ms:.1f} ms`"
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(original_image, caption="Original Image", use_container_width=True)
    with c2:
        st.image(cam_result.colored_heatmap, caption="Grad-CAM Heatmap", use_container_width=True)
    with c3:
        st.image(cam_result.overlay, caption="Grad-CAM Overlay", use_container_width=True)

    st.download_button(
        label="Download Grad-CAM Overlay (PNG)",
        data=_image_to_png_bytes(cam_result.overlay),
        file_name="gradcam_overlay.png",
        mime="image/png",
    )

    st.markdown("### Top-K Probability Breakdown")
    for label, prob in pred.top_k:
        col_label, col_bar, col_pct = st.columns([3, 5, 1])
        col_label.markdown(f"**{format_class_label(label)}**  \n`{label}`")
        col_bar.progress(float(min(max(prob, 0.0), 1.0)))
        col_pct.markdown(f"**{prob * 100:.2f}%**")


def _render_evaluation_tab(metrics_path: Path) -> None:
    st.subheader("Evaluation Artifacts")
    st.caption("Displays downloaded experiment outputs from `experiments/` when available.")

    if metrics_path.is_file():
        try:
            with metrics_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            st.error(f"Failed to parse `{metrics_path}`: {exc}")
            payload = None

        if isinstance(payload, dict):
            numeric_items = _extract_numeric_summary_metrics(payload)
            if numeric_items:
                cols = st.columns(min(4, len(numeric_items)))
                for idx, (key, value) in enumerate(numeric_items):
                    label = format_class_label(key)
                    cols[idx % len(cols)].metric(label, _format_metric_value(key, value))

            report = payload.get("classification_report")
            if isinstance(report, dict):
                rows = _build_classification_report_rows(report)
                if rows:
                    st.markdown("#### Per-Class Classification Report")
                    st.dataframe(rows, hide_index=True, use_container_width=True)

            with st.expander(f"Full JSON: {metrics_path}", expanded=not numeric_items):
                st.json(payload)
        elif payload is not None:
            with st.expander(f"Full JSON: {metrics_path}", expanded=True):
                st.json(payload)
    else:
        st.info(
            f"Full-precision `{metrics_path}` is still pending upload/download from Google Drive."
        )
        with st.container(border=True):
            st.markdown("#### Executed Colab Notebook Summary (`notebooks/plant_disease_gradcam.ipynb`)")
            n1, n2, n3, n4 = st.columns(4)
            n1.metric("Best Epoch", "9")
            n2.metric("Val Loss", "0.0434")
            n3.metric("Val Acc", "99.69%")
            n4.metric("Unseen Test Acc", "97.52%")
            st.caption(
                "Verified directly from the executed Colab notebook stdout (n = 323 unseen test "
                "images: 150 Early blight, 150 Late blight, 23 healthy). Place the exported "
                "`test_metrics.json` in `experiments/` to replace this summary with full-precision JSON."
            )

    st.divider()
    col_left, col_right = st.columns(2)
    for col, (title, fig_path) in zip((col_left, col_right), EVAL_PAIR_FIGURES):
        with col:
            st.markdown(f"#### {title}")
            if fig_path.is_file():
                st.image(str(fig_path), caption=str(fig_path), use_container_width=True)
            else:
                st.info(f"Waiting for `{fig_path}`")

    grid_title, grid_path = GRADCAM_GRID_FIGURE
    st.markdown(f"#### {grid_title}")
    if grid_path.is_file():
        st.image(str(grid_path), caption=str(grid_path), use_container_width=True)
    else:
        st.info(f"Waiting for `{grid_path}`")


def _render_details_tab(loaded: LoadedModel | None) -> None:
    st.subheader("Model & Grad-CAM Architecture Details")

    if loaded is not None:
        total_params = sum(p.numel() for p in loaded.model.parameters())
        trainable_params = sum(p.numel() for p in loaded.model.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params
        try:
            target_layer = get_default_target_layer(loaded.model)
            target_layer_desc = f"{target_layer.__class__.__name__}"
        except ValueError:
            target_layer_desc = "Not detected"

        d1, d2, d3 = st.columns(3)
        d1.metric("Active Device", str(loaded.device).upper())
        d2.metric("Input Resolution", f"{loaded.image_size} × {loaded.image_size}")
        d3.metric("Classes", len(loaded.class_names))

        p1, p2, p3 = st.columns(3)
        p1.metric("Total Parameters", f"{total_params:,}")
        p2.metric("Trainable Parameters", f"{trainable_params:,}")
        p3.metric("Frozen Parameters", f"{frozen_params:,}")

        st.markdown(
            f"""
            - **Class label source:** `{loaded.class_names_source}`
            - **Grad-CAM target layer:** `features[-1]` (`{target_layer_desc}`)
            """
        )

        if loaded.checkpoint_metadata:
            with st.expander("Checkpoint Metadata"):
                st.json(loaded.checkpoint_metadata)

        with st.expander(f"Loaded Class Labels ({len(loaded.class_names)})"):
            st.write(loaded.class_names)
    else:
        st.info(
            "Load a checkpoint (or enable Pipeline Demo Mode when no checkpoint is present) "
            "to inspect parameter counts and resolved metadata."
        )

    st.divider()
    st.markdown(
        """
        ### Why This Grad-CAM Engine Works on Frozen MobileNetV2 Backbones
        Naive PyTorch Grad-CAM implementations commonly fail on transfer-learned MobileNetV2 for
        two reasons:
        1. **In-place `ReLU6` conflicts:** Registering `register_full_backward_hook` on
           `features[-1]` can raise runtime errors due to in-place activation views during backprop.
        2. **Detached frozen graphs:** When backbone weights have `requires_grad=False`, an input
           tensor without `requires_grad=True` breaks gradient flow back to the target feature map.

        `src/gradcam.py` resolves both by attaching only a forward hook plus a tensor-level
        `output.register_hook(...)` on `features[-1]`, and cloning the input tensor with
        `requires_grad_(True)` inside `torch.enable_grad()`. Heatmaps are normalized safely to
        `[0, 1]` and blended with pure Pillow + Matplotlib (no OpenCV dependency).
        """
    )


def main() -> None:
    st.title("Plant Disease Detection with Grad-CAM")
    st.caption(
        "Transfer-learned MobileNetV2 inference with frozen-backbone-safe Grad-CAM explainability."
    )

    cfg = _render_sidebar()

    loaded: LoadedModel | None = None
    load_error: str | None = None
    is_demo = False

    if cfg["ckpt_exists"]:
        try:
            loaded = _load_cached_model(
                checkpoint_path=str(cfg["ckpt_path"]),
                metrics_path=str(cfg["metrics_path"]),
                ckpt_mtime=_file_mtime(cfg["ckpt_path"]),
                metrics_mtime=_file_mtime(cfg["metrics_path"]),
            )
        except Exception as exc:  # noqa: BLE001
            load_error = str(exc)
    elif cfg["demo_mode"]:
        loaded = _load_demo_model()
        is_demo = True

    if load_error is not None:
        st.error(f"Failed to load checkpoint `{cfg['ckpt_path']}`: {load_error}")

    tab_diagnose, tab_eval, tab_details = st.tabs(
        ["Diagnose & Explain", "Evaluation Artifacts", "Model & Grad-CAM Details"]
    )
    with tab_diagnose:
        _render_diagnose_tab(
            loaded=loaded,
            is_demo=is_demo,
            ckpt_path=cfg["ckpt_path"],
            alpha=cfg["alpha"],
            colormap=cfg["colormap"],
            top_k=cfg["top_k"],
        )
    with tab_eval:
        _render_evaluation_tab(metrics_path=cfg["metrics_path"])
    with tab_details:
        _render_details_tab(loaded=loaded)


if __name__ == "__main__":
    main()

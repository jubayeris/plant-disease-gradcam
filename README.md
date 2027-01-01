# Plant Disease Detection with Grad-CAM

[![CI](https://github.com/jubayeris/plant-disease-gradcam/actions/workflows/ci.yml/badge.svg)](https://github.com/jubayeris/plant-disease-gradcam/actions/workflows/ci.yml)

> **TL;DR Finding:** Training only **`3,843` head parameters (`0.17%` of `2.23M`)** on a frozen MobileNetV2 backbone (`86.1 s` on a T4 GPU) reaches **`97.52%` unseen test accuracy** (`n = 323`, **`0.96` macro F1**) vs. the **`46.4%` (`150/323`) majority-class baseline**—achieving **`0.96` recall / `0.94` F1** on the `6.6×` minority `Potato___healthy` class (`23` test leaves) via inverse-frequency class weighting (`4.736` vs. `0.717`).

Explainable plant leaf disease classification using transfer-learned **PyTorch MobileNetV2**, a **frozen-backbone-safe Grad-CAM engine**, and an interactive **Streamlit** web application.

Trained on the **PlantVillage Potato leaf subset** (`Potato___Early_blight`, `Potato___Late_blight`, `Potato___healthy`) with class-weighted cross-entropy and strict zero-overlap stratified splitting, while keeping the local inference and explainability codebase fully dynamic so custom multi-class checkpoints work without code edits.

> **Artifact Status:** The executed Colab notebook ([`notebooks/plant_disease_gradcam.ipynb`](notebooks/plant_disease_gradcam.ipynb)), three extracted evaluation plots (`experiments/*.png`), inference/Grad-CAM package, Streamlit UI, and automated offline test suite are all in place. Only the trained weights (`models/mobilenetv2_plant_disease_best.pt`, `8.74 MB`) and full-precision `experiments/test_metrics.json` remain pending upload/download from Google Drive.

---

## Key Features

- **Flexible MobileNetV2 Loader ([`src/model.py`](src/model.py)):** Loads full pickled `nn.Module` objects, Colab checkpoint dictionaries (`model_state_dict`, `state_dict`, `model_state`, `weights`, `net`), or raw `state_dict` files. Automatically strips `DataParallel` (`module.`) / wrapper (`model.`) prefixes, reads optional `img_size`/`image_size`, `imagenet_mean`, and `imagenet_std` metadata, and reconstructs single- or multi-layer sequential classifier heads (matching `Dropout(0.3) -> Linear(1280, num_classes)` by default).
- **Dynamic Custom Class Resolution:** Resolves class labels automatically with priority `explicit` → `checkpoint` → `experiments/test_metrics.json` → `fallback` (`Class 0`, `Class 1`, …) and validates output-layer cardinality.
- **Frozen-Backbone-Safe Grad-CAM ([`src/gradcam.py`](src/gradcam.py)):** Avoids PyTorch in-place `ReLU6` view conflicts and broken gradient flow on frozen MobileNetV2 feature extractors using a forward hook + tensor-level `output.register_hook(...)` and an input clone with `requires_grad_(True)` inside `torch.enable_grad()`.
- **OpenCV-Free Visualization:** Resizes, colormaps, and alpha-blends heatmaps purely with **Pillow** and **Matplotlib**.
- **Interactive Streamlit App ([`app.py`](app.py)):** Provides image upload (`JPG`, `JPEG`, `PNG`, `WEBP`), selectable Grad-CAM target class, opacity/colormap controls, PNG overlay download, a dynamic **Evaluation Artifacts** tab (with per-class report table when `test_metrics.json` is present, or a verified notebook summary card otherwise), and an optional **Pipeline Demo Mode (Untrained MobileNetV2)** shown only when no checkpoint file is found.
- **Offline Automated Tests ([`tests/test_inference.py`](tests/test_inference.py)):** Covers preprocessing, checkpoint loading schemas (including the exact 9-key Colab dict), dynamic class extraction, DataParallel/custom heads, frozen-backbone Grad-CAM, and error handling—with zero network downloads needed.

---

## Engineering Decisions

- **Frozen-backbone-safe Grad-CAM without in-place `ReLU6` failures:** Standard `register_full_backward_hook` on MobileNetV2's `model.features[-1]` triggers in-place `ReLU6` view errors, and frozen backbones (`requires_grad=False`) detach activations from autograd. [`src/gradcam.py`](src/gradcam.py) registers only a forward hook paired with a tensor-level `output.register_hook(...)`, clones inputs with `requires_grad_(True)` inside `torch.enable_grad()`, and lowers the CAM normalization floor from `1e-8` to `1e-12` so valid low-magnitude activations from `eval()`-mode BatchNorm layers are not zeroed out.
- **Zero-overlap stratified splitting & class-imbalance weighting:** Enforces a `70 / 15 / 15` stratified split (`random_state=42`) across `2,152` PlantVillage Potato images with explicit set-intersection assertions verifying `0` overlapping files across train/val/test, and applies inverse-frequency `CrossEntropyLoss` weights (`4.736` for `Potato___healthy` vs. `0.717` for blight classes) to prevent minority-class collapse.
- **Schema-agnostic checkpoint loader & `weights_only=True` safety:** [`src/model.py`](src/model.py) defaults to safe `torch.load(..., weights_only=True)` (falling back with a warning only for legacy pickled modules), strips dominant `module.`/`model.` `DataParallel` prefixes, dynamically reconstructs single- or multi-layer sequential classifier heads (`Linear`, `BatchNorm1d`, `LayerNorm`) from `state_dict` shapes, and resolves class labels via `explicit → checkpoint → metrics JSON → fallback` with output-cardinality validation.
- **OpenCV-free visualization & offline CI verification:** Replaces native `cv2` dependencies with pure Pillow (`Image.Resampling.BILINEAR` + `Image.blend`) and Matplotlib colormaps, applies EXIF orientation correction (`ImageOps.exif_transpose`) before RGB conversion, and validates all checkpoint schemas, head reconstructions, and frozen-backbone Grad-CAM hooks across `13` offline CPU pytest cases (`0` network/GPU requirements).

---

## Project Structure

```text
plant-disease-gradcam/
├── app.py                              # Streamlit web application
├── requirements.txt                    # Minimal pinned dependencies
├── .gitignore                          # Excludes venv, cache, raw data, large files
├── README.md                           # Portfolio documentation
├── models/
│   └── .gitkeep                        # Pending: mobilenetv2_plant_disease_best.pt (Drive)
├── experiments/
│   ├── .gitkeep
│   ├── training_curves.png             # Extracted from notebook Cell 10
│   ├── confusion_matrix.png            # Extracted from notebook Cell 12
│   └── gradcam_test_samples.png        # Extracted from notebook Cell 14
├── notebooks/
│   ├── .gitkeep
│   └── plant_disease_gradcam.ipynb     # Executed Colab training & evaluation notebook
├── src/
│   ├── __init__.py                     # Package public exports
│   ├── model.py                        # MobileNetV2 loader, preprocessing & dynamic classes
│   └── gradcam.py                      # Fixed Grad-CAM engine (works with frozen backbone)
└── tests/
    └── test_inference.py               # Offline automated unit & integration tests
```

---

## Dataset & Anti-Leakage Split

Data was cloned from [`spMohanty/PlantVillage-Dataset`](https://github.com/spMohanty/PlantVillage-Dataset) (`raw/color`), selecting the 3 Potato leaf classes (`2,152` images total). Splitting used stratified 70% / 15% / 15% partitions (`random_state=42`) with explicit set-intersection assertions verifying **0 overlapping files** across train, validation, and test splits.

| Class | Train (70%) | Val (15%) | Test (15%) | Total | Balanced Class Weight |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Potato___Early_blight` | 700 | 150 | 150 | 1,000 | `0.717` |
| `Potato___Late_blight` | 700 | 150 | 150 | 1,000 | `0.717` |
| `Potato___healthy` | 106 | 23 | 23 | 152 | `4.736` |
| **Total** | **1,506** | **323** | **323** | **2,152** | — |

---

## Model & Training Configuration

All training and evaluation metrics below come directly from the executed Colab notebook ([`notebooks/plant_disease_gradcam.ipynb`](notebooks/plant_disease_gradcam.ipynb)).

| Setting | Value |
| :--- | :--- |
| Architecture | `MobileNetV2` (`MobileNet_V2_Weights.IMAGENET1K_V1`) |
| Backbone Freezing | `model.features.*` frozen (`requires_grad=False`) |
| Classifier Head | `nn.Dropout(p=0.3)` → `nn.Linear(1280, 3)` |
| Parameters | `3,843` trainable / `2,227,715` total |
| Input Size & Normalization | `224 × 224` RGB; ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]` |
| Train Augmentations | Random horizontal flip (`0.5`), vertical flip (`0.2`), rotation (`±15°`), color jitter (`0.1`) |
| Loss | `CrossEntropyLoss` with inverse-frequency class weights |
| Optimizer | `AdamW` (`lr=1e-3`, `weight_decay=1e-4`) on classifier head |
| Scheduler | `ReduceLROnPlateau` (`mode='min'`, `factor=0.5`, `patience=2`) |
| Batch Size / Epochs | `32` / `10` epochs (best checkpoint saved at **Epoch 9**) |
| Colab Environment | Tesla T4 GPU (`15.64 GB`), Python `3.13.18`, PyTorch `2.14.1+cu130` (`86.1s` total training time) |

---

## Evaluation Results

> Metrics below are transcribed verbatim from executed stdout in [`notebooks/plant_disease_gradcam.ipynb`](notebooks/plant_disease_gradcam.ipynb) (Cell 11). Full-precision JSON (`experiments/test_metrics.json`) is still pending upload/download from Google Drive.

- **Best Checkpoint:** Epoch `9`
- **Best Validation Loss:** `0.0434`
- **Best Validation Accuracy:** `99.69%` (`0.9969`)
- **Unseen Test Accuracy (`n = 323`):** **`97.52%`** (`0.9752`)

### Per-Class Test Classification Report

| Class / Summary | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| `Potato___Early_blight` | 1.00 | 0.97 | 0.98 | 150 |
| `Potato___Late_blight` | 0.96 | 0.99 | 0.97 | 150 |
| `Potato___healthy` | 0.92 | 0.96 | 0.94 | 23 |
| **Accuracy** | — | — | **0.98** | **323** |
| **Macro Avg** | 0.96 | 0.97 | 0.96 | 323 |
| **Weighted Avg** | 0.98 | 0.98 | 0.98 | 323 |

### Experiment Visuals

*Figures below were extracted directly from the executed output cells of [`notebooks/plant_disease_gradcam.ipynb`](notebooks/plant_disease_gradcam.ipynb) and can be replaced anytime with the original 150-DPI PNG exports from Google Drive.*

#### Training & Validation Curves
![Training and validation loss and accuracy curves](experiments/training_curves.png)

#### Unseen Test Confusion Matrix
![Test set confusion matrix for MobileNetV2](experiments/confusion_matrix.png)

#### Grad-CAM Explanations on Unseen Test Samples
![Grad-CAM heatmaps and overlays for one unseen test image per Potato class](experiments/gradcam_test_samples.png)

---

## Artifact Status (Google Drive & Colab)

| Source | File Path | Status | Tracked by Git? |
| :--- | :--- | :--- | :--- |
| Colab Upload | `notebooks/plant_disease_gradcam.ipynb` | **Present** (`3.11 MB`) | Tracked |
| Notebook Cell 10 | `experiments/training_curves.png` | **Extracted** (`1189×390`, `57 KB`) — replaceable with Drive export | Tracked |
| Notebook Cell 12 | `experiments/confusion_matrix.png` | **Extracted** (`567×490`, `28 KB`) — replaceable with Drive export | Tracked |
| Notebook Cell 14 | `experiments/gradcam_test_samples.png` | **Extracted** (`1166×1190`, `1.51 MB`) — replaceable with Drive export | Tracked |
| Google Drive | `models/mobilenetv2_plant_disease_best.pt` | *Pending* (`8.74 MB` in Drive) | Ignored (`*.pt`) |
| Google Drive | `experiments/test_metrics.json` | *Pending* (full-precision export) | Tracked |

---

## Quickstart

### 1. Create a Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Optional: choose CPU-only or CUDA PyTorch wheel first
# pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
# pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
```

### 2. Run the Streamlit Web App

```bash
streamlit run app.py
```

Until `models/mobilenetv2_plant_disease_best.pt` is placed in `models/`, the sidebar shows **Artifact Status** warnings and provides an optional **Pipeline Demo Mode (Untrained MobileNetV2)** checkbox solely to preview the inference and Grad-CAM UI. The **Evaluation Artifacts** tab already displays the 3 extracted experiment figures and verified notebook summary.

### 3. Run Automated Tests

```bash
pytest -v
```

All tests run offline on CPU using synthetic images and temporary checkpoints inside `tmp_path`—no GPU, internet access, or downloaded weights required.

---

## Technical Details

### Frozen-Backbone Grad-CAM Fix

Standard PyTorch Grad-CAM implementations commonly fail on transfer-learned MobileNetV2 models due to:

1. **In-place `ReLU6` view errors:** Calling `register_full_backward_hook` on `model.features[-1]` can raise runtime errors during backpropagation.
2. **Broken gradients on frozen backbones:** When backbone weights have `requires_grad=False`, an input without `requires_grad=True` leaves target activations detached from the autograd graph.

[`src/gradcam.py`](src/gradcam.py) resolves both by:

- Registering **only** a forward hook on `model.features[-1]` (or the final `nn.Conv2d` on other architectures) and attaching a tensor-level `output.register_hook(...)` whenever `output.requires_grad` is `True`.
- Running the forward/backward pass inside `with torch.enable_grad():` on a cloned input tensor with `requires_grad_(True)`.
- Restoring the model's `training`/`eval` flag, clearing gradients, and removing hooks via context manager (`with GradCAM(model) as cam:`).
- Normalizing the ReLU-activated CAM safely to `[0.0, 1.0]` using a `1e-12` range threshold (so valid attenuated activations from untrained `eval()` MobileNetV2 models in tests/demo mode are preserved while flat/zero tensors yield zeros).

### Supported Checkpoint & `test_metrics.json` Schemas

- **PyTorch loading:** Tries `torch.load(..., weights_only=True)` first and falls back to `weights_only=False` with a warning only if legacy metadata or a pickled `nn.Module` requires it.
- **Colab checkpoint keys:** `model_state_dict`, `class_names`, `class_to_idx`, `img_size`, `imagenet_mean`, `imagenet_std`, `epoch`, `val_loss`, `val_acc`.
- **Other recognized state-dict keys:** `state_dict`, `model_state`, `weights`, `net`, or raw `state_dict`.
- **Dynamic class extraction (checkpoint dict or `experiments/test_metrics.json`):**
  1. Ordered lists/tuples: `class_names`, `classes`, `labels`, `label_names`
  2. Index-to-class mappings: `idx_to_class`, `id2label`
  3. Class-to-index mappings: `class_to_idx`, `label2id`
  4. Nested report dictionaries: `per_class`, `per_class_metrics`, `classification_report` (excluding summary keys such as `accuracy`, `macro avg`, `weighted avg`, `micro avg`, `samples avg`, `overall`, `summary`, and `support`)

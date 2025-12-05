---
title: RMP (Rare Medicinal Plant) Classification System
emoji: 🌿
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
short_description: Rare medicinal plant classification with self-supervised ViTs and XAI
---

# 🌿 RMP Classification System

Self-supervised ViT ensemble for rare medicinal plants with built-in explainability, PDF/CSV exports, and SQLite logging (including client public IP).

[![GitHub](https://img.shields.io/badge/GitHub-azizulabedinazmi-blue?logo=github)](https://github.com/azizulabedinazmi)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--5269--6900-green?logo=orcid)](https://orcid.org/0009-0003-5269-6900)

---

## 💡 Highlights
- 6 SSL/contrastive ViT heads: SimCLR v1/v2, BYOL, Barlow Twins, NNCLR, MoCo v2
- 6 XAI options: HiResCAM, GradCAM, GradCAM++, LayerCAM, EigenCAM, Integrated Gradients
- Visuals: GradCAM overlays, radar + bar confidence plots
- Exports: PDF (single), CSV (batch); logs to SQLite with IP
- 17 classes (override via `class_names.txt`)

---

## 🚀 Quick Start
1) Clone and enter the project
```cmd
git clone https://github.com/azizulabedinazmi/RMP-Classification-System.git
cd RMP-Classification-System
```

2) Create & activate a virtualenv
- Windows
```cmd
python -m venv .venv
.venv\Scripts\activate
```
- Linux/Mac
```bash
python3 -m venv .venv
source .venv/bin/activate
```

3) Install and run
```bash
pip install -r requirements.txt
python app.py
```

### Project Layout (visible)
```text
├── app.py
├── requirements.txt
├── class_names.txt          # optional 17-line class list
├── assets/                  # 📸 Screenshots folder (create this)
│   ├── ui-overview.png
│   ├── tab-diagnostic.png
│   ├── tab-xai.png
│   ├── tab-batch.png
│   └── tab-history.png
├── models/                  # Download separately
│   ├── simclr_v1_vit_base_classifier_final.pth (or nested as *_vit_base/...)
│   ├── simclr_v2_vit_base_classifier_final.pth
│   ├── byol_vit_base_classifier_final.pth
│   ├── barlow_twins_vit_base_classifier_final.pth
│   ├── nnclr_vit_base_classifier_final.pth
│   └── moco_v2_vit_base_classifier_final.pth
└── rmp_history.db           # auto-created SQLite with IP column
```
> If model files are inside subfolders (e.g., `models/simclr_v1_vit_base/`), the app will find them automatically.

---

## 🖼️ Screenshots

### 🎬 Screenshots (Once Added)
![UI Overview](assets/ui-overview.png)
![Diagnostic Lab](assets/tab-diagnostic.png)
![XAI Workbench](assets/tab-xai.png)
![Batch Processor](assets/tab-batch.png)
![Prediction History](assets/tab-history.png)

---

## 🎯 Feature Map
- **Diagnostic Lab:** single image, top-K, confidence threshold, GradCAM toggle, radar/bar plots, PDF export
- **XAI Workbench:** side-by-side CAM/IG for all six models with a shared XAI selector
- **Batch Processor:** multi-image, multi-model runs; CSV export
- **History & Analytics:** prediction log with IP, stats, comparisons
- **Model Comparison:** bar charts for average confidence and total predictions

---

## 🔒 Data & Privacy
- Browser fetches public IP via `https://api.ipify.org` and logs it into `rmp_history.db` per prediction/batch.
- Logged fields: `timestamp, model, prediction, confidence, image_name, ip`.
- Clear history anytime via the UI (History tab).

---

## 🧠 Models & XAI Notes
- Backbone: ViT-base-patch16-224 (DINO init, drop_rate=0.1, token pool)
- Classifier: linear head (768 → num_classes)
- CAM target: last block norm (`blocks[-1].norm1`)
- XAI: HiResCAM, Classic GradCAM, GradCAM++, LayerCAM, EigenCAM, Integrated Gradients

---

## 🖥️ UI Tabs
| Tab | Purpose | Highlights |
| --- | --- | --- |
| 🔬 Diagnostic Lab | Single image | GradCAM toggle, radar/bar plots, PDF export |
| 👁️ XAI Workbench | Compare models | 6 models × chosen XAI method |
| 📦 Batch Processor | Multi-image | Multi-model, confidence filter, CSV export |
| 📈 Prediction History | Logs | Shows IP, clearing supported |
| ⚖️ Model Comparison | Stats | Avg confidence & counts per model |

---

## 🛠️ Dependencies
`torch`, `torchvision`, `timm`, `gradio>=4.44.0`, `pandas`, `plotly`, `fpdf2`, `captum`, `tqdm`, `opencv-python`, `Pillow`, `numpy`, `scikit-learn`, `matplotlib`

Install via:
```bash
pip install -r requirements.txt
```

---

## 🏗️ Architecture (Mermaid)
```mermaid
flowchart TD
    A["📤 Upload Image/Batch"] --> B["🔄 Transform & Normalize"]
    B --> C["🤖 6 SSL ViT Models"]
    C --> D["📊 Softmax + Top-K"]
    D --> E["📈 Radar & Bar Charts"]
    C --> F["👁️ XAI Methods"]
    F --> G["🎨 CAM/IG Overlays"]
    D --> H["💾 SQLite DB with IP"]
    E --> K["📁 Export Results"]
    G --> K
    H --> L["📋 History Analytics"]
    
    style A fill:#e1f5ff,stroke:#01579b,stroke-width:3px,color:#000
    style B fill:#f3e5f5,stroke:#4a148c,stroke-width:3px,color:#000
    style C fill:#e8f5e9,stroke:#1b5e20,stroke-width:3px,color:#000
    style D fill:#fff3e0,stroke:#e65100,stroke-width:3px,color:#000
    style E fill:#fce4ec,stroke:#880e4f,stroke-width:3px,color:#000
    style F fill:#e0f2f1,stroke:#004d40,stroke-width:3px,color:#000
    style G fill:#f1f8e9,stroke:#33691e,stroke-width:3px,color:#000
    style H fill:#ede7f6,stroke:#311b92,stroke-width:3px,color:#000
    style K fill:#fff9c4,stroke:#f57f17,stroke-width:3px,color:#000
    style L fill:#ffebee,stroke:#b71c1c,stroke-width:3px,color:#000
```

---

## 🔄 UI Flow (Mermaid)
```mermaid
flowchart LR
    U["👤 User"] -->|Upload/Select| DL["🔬 Diagnostic Lab"]
    U --> XAI["👁️ XAI Workbench"]
    U --> BP["📦 Batch Processor"]
    U --> HIST["📈 History"]
    U --> COMP["⚖️ Comparison"]

    DL -->|Logs + IP| DB[("💾 Database")]
    BP -->|Logs + IP| DB
    DL -->|PDF| PDF["📄 Report"]
    BP -->|CSV| CSV["📊 CSV"]

    DB --> HIST
    DB --> COMP
    
    style U fill:#c8e6c9,stroke:#2e7d32,stroke-width:3px,color:#000
    style DL fill:#bbdefb,stroke:#1565c0,stroke-width:3px,color:#000
    style XAI fill:#ffe0b2,stroke:#e65100,stroke-width:3px,color:#000
    style BP fill:#f8bbd0,stroke:#c2185b,stroke-width:3px,color:#000
    style HIST fill:#d1c4e9,stroke:#512da8,stroke-width:3px,color:#000
    style COMP fill:#b2dfdb,stroke:#00695c,stroke-width:3px,color:#000
    style DB fill:#ffccbc,stroke:#bf360c,stroke-width:3px,color:#000
    style PDF fill:#c5cae9,stroke:#283593,stroke-width:3px,color:#000
    style CSV fill:#f0f4c3,stroke:#827717,stroke-width:3px,color:#000
```

---

## 📊 Data Flow per Prediction (Mermaid)
```mermaid
sequenceDiagram
    actor User
    participant Browser as 🌐 Browser
    participant Gradio as ⚡ Gradio
    participant Model as 🤖 Model
    participant XAI as 👁️ XAI
    participant DB as 💾 Database

    rect rgb(200, 230, 201)
    Browser->>Browser: 🔍 Fetch public IP (ipify)
    end
    
    rect rgb(187, 222, 251)
    User->>Gradio: 📤 Upload image + settings + IP
    end
    
    rect rgb(255, 224, 178)
    Gradio->>Model: 🚀 Forward pass (ViT)
    Model-->>Gradio: 📊 logits/top-K results
    end
    
    rect rgb(248, 187, 208)
    Gradio->>XAI: 🎨 Generate CAM/IG
    XAI-->>Gradio: 🖼️ Heatmap/overlay
    end
    
    rect rgb(237, 231, 246)
    Gradio->>DB: 💾 Insert log (timestamp, model, prediction, ip)
    end
    
    rect rgb(178, 223, 219)
    Gradio-->>User: ✅ Result + charts + visuals
    end
```

---

## 🧪 Usage Notes
- Provide `class_names.txt` with 17 lines to override placeholder names.
- Ensure model files follow naming in `app.py` (`*_vit_base_classifier_final.pth`), optionally inside `<key>_vit_base/>`.
- If CAM target layer changes in a custom model, update `_get_target_layer` in `RMPResearcherApp`.
- Integrated Gradients can be slower; CAM methods are faster.

---

## 🚀 Deploy on Hugging Face Spaces
- Space type: Gradio
- `app_file`: `app.py`
- Python version: 3.10+ recommended
- Add model weights to the repo or a private Space dataset; adjust paths if needed.

---

## 🧹 Housekeeping
- Clear history from the UI (History tab) or delete `rmp_history.db` to reset logs.
- Disable IP logging by removing the ipify script and IP column usage in `process_single` / `process_batch` if required.

---

## 📜 License
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-yellow.svg)](./LICENSE)

---

## 🙏 Credits
- timm (ViT), PyTorch, captum, plotly, gradio
- Botanical research and XAI communities
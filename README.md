---
title: RMP (Rare Medicinal Plant) Classification System
emoji: 🌿
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: CC BY 4.0
short_description: ViT-based rare medicinal plant classification with XAI
---



# 🌿 RMP Classification System

Self-supervised ViT ensemble for rare medicinal plants with built-in explainability, PDF/CSV exports, and SQLite logging (including client public IP).

---

## 💡 Highlights
- 6 SSL/contrastive ViT heads: SimCLR v1/v2, BYOL, Barlow Twins, NNCLR, MoCo v2
- 6 XAI options: HiResCAM, GradCAM, GradCAM++, LayerCAM, EigenCAM, Integrated Gradients
- Visuals: GradCAM overlays, radar + bar confidence plots
- Exports: PDF (single), CSV (batch)
- **Cloud-native**: MongoDB Atlas for distributed logging with client IP tracking
- **Auto-download models**: Fetches weights from HuggingFace Hub if not found locally
- 17 classes (override via `class_names.txt`)

---

## 🆕 What's New in This Version
- **☁️ Cloud Database**: Migrated from SQLite to MongoDB Atlas for distributed, scalable logging
- **🤗 Smart Model Loading**: Auto-downloads models from HuggingFace Hub if not cached locally
- **🎨 Enhanced XAI**: Added XGradCAM and Eigen-GradCAM (7 XAI methods total)
- **🔍 Better IP Tracking**: Dual fallback (ipify API + Gradio request headers)
- **📊 GPU Detection**: Shows GPU name in Settings tab
- **🛡️ Graceful Degradation**: App continues without logging if MongoDB unavailable
- **🔧 API Compatibility**: Patched Gradio 4.44.1 schema parsing for stability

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

### MongoDB Configuration (Optional)
By default, the app connects to a shared MongoDB Atlas cluster. To use your own:

1. **Create MongoDB Atlas cluster** (free tier available)
2. **Set environment variable**:
   ```bash
   # Windows CMD
   set MONGODB_URI=mongodb+srv://user:pass@cluster.mongodb.net/?appName=YourApp
   
   # Windows PowerShell
   $env:MONGODB_URI="mongodb+srv://user:pass@cluster.mongodb.net/?appName=YourApp"
   
   # Linux/Mac
   export MONGODB_URI="mongodb+srv://user:pass@cluster.mongodb.net/?appName=YourApp"
   ```
3. **Run app** - will auto-create database and collections

> **Note**: App works offline without MongoDB (predictions still run, just no logging)

---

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
└── models/                  # Optional local cache (auto-downloads from HF Hub if missing)
    ├── simclr_v1_vit_base_classifier_final.pth
    ├── simclr_v2_vit_base_classifier_final.pth
    ├── byol_vit_base_classifier_final.pth
    ├── barlow_twins_vit_base_classifier_final.pth
    ├── nnclr_vit_base_classifier_final.pth
    └── moco_v2_vit_base_classifier_final.pth
```
> **Models**: App auto-downloads from `azizulabedinazmi/RMP-Classification-Models` on HuggingFace Hub if not found locally.  
> **Database**: Uses MongoDB Atlas (cloud) - no local `rmp_history.db` file needed.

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
- **History & Analytics:** MongoDB cloud logging with IP, stats, comparisons
- **Model Comparison:** bar charts for average confidence and total predictions
- **Smart Model Loading:** Auto-downloads from HuggingFace Hub (`azizulabedinazmi/RMP-Classification-Models`) if not cached locally

---

## 🔒 Data & Privacy
- **IP Capture**: Browser fetches public IP via `https://api.ipify.org` (fallback to Gradio request header)
- **Database**: MongoDB Atlas cloud storage - connection string via `MONGODB_URI` env variable
- **Logged fields per prediction**: `timestamp` (datetime), `model` (string), `prediction` (string), `confidence` (float), `image_name` (string), `ip` (string)
- **Persistence**: All logs stored in MongoDB collection `RMP-DB.prediction_logs`
- **Privacy**: Clear history anytime via UI (History tab) - deletes from MongoDB
- **Fallback**: If MongoDB connection fails, app continues without logging (graceful degradation)

---

## 🧠 Models & XAI Notes
- **Backbone**: ViT-base-patch16-224 (DINO init, drop_rate=0.1, token pool)
- **Classifier**: linear head (768 → 17 classes)
- **CAM target**: last block norm (`blocks[-1].norm1`)
- **XAI Methods (7 total)**:
  - **Gradient-based CAM**: HiResCAM (default), Classic GradCAM, GradCAM++, LayerCAM, XGradCAM
  - **PCA-based**: EigenCAM, Eigen-GradCAM
  - **Attribution**: Integrated Gradients (Captum)
- **Model Source**: HuggingFace Hub repo `azizulabedinazmi/RMP-Classification-Models`
- **Auto-fallback**: Downloads from HF Hub if local cache (`models/`) is empty

---

## 🖥️ UI Tabs
| Tab | Purpose | Highlights |
| --- | --- | --- |
| 🔬 Diagnostic Lab | Single image | GradCAM toggle, radar/bar plots, PDF export, image filename tracking |
| 👁️ XAI Workbench | Compare models | 6 models × 7 XAI methods (HiResCAM, GradCAM, GradCAM++, LayerCAM, EigenCAM, XGradCAM, Eigen-GradCAM, IG) |
| 📦 Batch Processor | Multi-image | Multi-model, confidence filter, CSV export |
| 📈 Prediction History | Cloud logs | MongoDB Atlas storage, shows IP, clearing supported |
| ⚖️ Model Comparison | Stats | Avg confidence & counts per model (MongoDB aggregation) |
| ⚙️ Settings | System info | Device detection (GPU name), DB stats, cache management |

---

## 🛠️ Dependencies
Core libraries:
- **PyTorch ecosystem**: `torch>=2.1.0`, `torchvision>=0.16.0`, `timm>=0.9.12`
- **UI & visualization**: `gradio==4.44.1`, `plotly>=5.18.0`, `matplotlib>=3.8.0`
- **XAI**: `captum>=0.7.0` (Integrated Gradients)
- **Database**: `pymongo[srv]>=4.6.0`, `dnspython>=2.4.0` (MongoDB Atlas connectivity)
- **Model management**: `huggingface_hub==0.24.0` (auto-download from HF Hub)
- **Data & reports**: `pandas>=2.1.0`, `fpdf2>=2.7.9`, `opencv-python>=4.8.0`
- **Utils**: `scikit-learn>=1.3.0`, `tqdm>=4.66.0`, `pillow>=10.0.0`, `numpy>=1.24.0`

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
    D --> H["☁️ MongoDB Atlas"]
    E --> K["📁 Export Results"]
    G --> K
    H --> L["📋 Cloud Analytics"]
    M["🤗 HF Hub"] -.->|Auto-download| C
    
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
    style M fill:#ffd54f,stroke:#f57c00,stroke-width:3px,color:#000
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

    DL -->|Logs + IP| DB[("☁️ MongoDB Atlas")]
    BP -->|Logs + IP| DB
    DL -->|PDF| PDF["📄 Report"]
    BP -->|CSV| CSV["📊 CSV"]

    DB --> HIST
    DB --> COMP
    
    HF["🤗 HF Hub"] -.->|Auto-download| DL
    HF -.->|Auto-download| XAI
    HF -.->|Auto-download| BP
    
    style U fill:#c8e6c9,stroke:#2e7d32,stroke-width:3px,color:#000
    style DL fill:#bbdefb,stroke:#1565c0,stroke-width:3px,color:#000
    style XAI fill:#ffe0b2,stroke:#e65100,stroke-width:3px,color:#000
    style BP fill:#f8bbd0,stroke:#c2185b,stroke-width:3px,color:#000
    style HIST fill:#d1c4e9,stroke:#512da8,stroke-width:3px,color:#000
    style COMP fill:#b2dfdb,stroke:#00695c,stroke-width:3px,color:#000
    style DB fill:#ffccbc,stroke:#bf360c,stroke-width:3px,color:#000
    style PDF fill:#c5cae9,stroke:#283593,stroke-width:3px,color:#000
    style CSV fill:#f0f4c3,stroke:#827717,stroke-width:3px,color:#000
    style HF fill:#ffd54f,stroke:#f57c00,stroke-width:3px,color:#000
```

---

## 📊 Data Flow per Prediction (Mermaid)
```mermaid
sequenceDiagram
    actor User
    participant Browser as 🌐 Browser
    participant Gradio as ⚡ Gradio
    participant HF as 🤗 HF Hub
    participant Model as 🤖 Model
    participant XAI as 👁️ XAI
    participant DB as ☁️ MongoDB

    rect rgb(200, 230, 201)
    Browser->>Browser: 🔍 Fetch public IP (ipify/fallback)
    end

    rect rgb(255, 244, 179)
    Note over Gradio,HF: Model auto-loading
    Gradio->>HF: 📥 Download weights if not cached
    HF-->>Gradio: ✅ Model file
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
    Gradio->>DB: ☁️ Insert log (timestamp, model, prediction, ip)
    end

    rect rgb(178, 223, 219)
    Gradio-->>User: ✅ Result + charts + visuals
    end
```

---

## 🧪 Usage Notes
- **Class names**: Provide `class_names.txt` with 17 lines to override placeholder names (RMP_Class_0..16).
- **Model loading**: App first checks local `models/` directory, then auto-downloads from HuggingFace Hub (`azizulabedinazmi/RMP-Classification-Models`) if missing.
- **MongoDB setup**: Set `MONGODB_URI` environment variable (defaults to provided Atlas cluster). App gracefully handles connection failures.
- **CAM target layer**: If using custom ViT variants, update `_get_target_layer` in `RMPResearcherApp` class.
- **Performance**: Integrated Gradients is slower than CAM methods; HiResCAM is the fastest XAI option.
- **IP tracking**: Captured via browser JS (ipify API) with Gradio request header fallback.
- **GPU detection**: Automatically uses CUDA if available; displays GPU name in Settings tab.

---

## 🚀 Deploy on Hugging Face Spaces
1. **Space settings**:
   - Space type: Gradio
   - SDK version: 4.44.0
   - `app_file`: `app.py`
   - Python version: 3.10+ recommended

2. **Environment variables** (Secrets):
   - `MONGODB_URI`: Your MongoDB Atlas connection string
   - `SPACE_ID`: Auto-set by HF Spaces (triggers share=True)

3. **Model weights**: 
   - Already hosted at `azizulabedinazmi/RMP-Classification-Models` - no manual upload needed!
   - App auto-downloads on first prediction

4. **Files to include**:
   - `app.py`
   - `requirements.txt`
   - `class_names.txt` (optional)
   - `README.md`

5. **Launch behavior**:
   - On HF Spaces: `server_name=0.0.0.0`, `share=True`
   - Locally: `server_name=127.0.0.1`, `share=False`

---

## 🧹 Housekeeping
- **Clear history**: Use History tab UI to delete all MongoDB logs
- **Model cache**: Settings tab has cache-clearing tool (frees GPU/RAM)
- **Disable IP logging**: Remove ipify script and IP parameter from `process_single`/`process_batch` functions if privacy is critical
- **MongoDB fallback**: App continues without logging if MongoDB connection fails (check console for warnings)

---

## 📜 License
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-yellow.svg)](./LICENSE)

---

## 👥 Development Team

| Name | Role | Worked on | Profiles |
| --- | --- | --- | --- |
| **[Azizul Abedin Azmi](https://github.com/azizulabedinazmi)** | Lead Developer | Led development; dataset, testing, UI and report | [![GitHub](https://img.shields.io/badge/GitHub-Azizul%20Abedin%20Azmi-181717?logo=github&logoColor=white)](https://github.com/azizulabedinazmi) [![ORCID](https://img.shields.io/badge/ORCID-0009--0003--5269--6900-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0003-5269-6900) |
| **[Tanzila Afrin](https://github.com/Tanzila-Afrin)** | Developer | dataset, testing, UI and report | [![GitHub](https://img.shields.io/badge/GitHub-Tanzila%20Afrin-181717?logo=github&logoColor=white)](https://github.com/Tanzila-Afrin) [![ORCID](https://img.shields.io/badge/ORCID-0009--0007--9724--662X-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0007-9724-662X) |

---

## 🙏 Credits
- timm (ViT), PyTorch, captum, plotly, gradio
- Botanical research and XAI communities

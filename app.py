import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import timm
import gradio as gr
import numpy as np
import cv2
import json
import sqlite3
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError
import datetime
import io
import pandas as pd
import platform
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from fpdf import FPDF
from captum.attr import IntegratedGradients
from sklearn.decomposition import PCA
import warnings
from tqdm import tqdm
from huggingface_hub import hf_hub_download
import traceback

# --- Configuration & Setup ---
warnings.filterwarnings('ignore')
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEVICE_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
IMAGE_SIZE = 224
NUM_CLASSES = 17
# MongoDB Configuration
MONGO_URI = os.getenv("MONGODB_URI")
DB_NAME = "RMP-DB"
COLLECTION_NAME = "prediction_logs"
HF_REPO_ID = "azizulabedinazmi/RMP-Classification-Models"

# --- 1. Model Definitions (Matching Your Training Code) ---

class BaseSSLModel(nn.Module):
    """Base wrapper matching your training code structure"""
    def __init__(self, backbone_name='vit_base_patch16_224.dino', feature_dim=768):
        super().__init__()
        # Match your training code logic
        self.feature_dim = feature_dim
        
        # Create the backbone
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=False,
            num_classes=0,
            drop_rate=0.1,
            global_pool='token'  # ViT uses token pooling
        )
        
        # ViT-specific wrapper to match training structure
        self.backbone = nn.Sequential(
            self.backbone,
            nn.Linear(feature_dim, feature_dim),
            nn.LayerNorm(feature_dim)
        )

    def forward(self, x):
        return self.backbone(x)

class LinearClassifier(nn.Module):
    """Classifier matching your training code"""
    def __init__(self, ssl_backbone, num_classes=NUM_CLASSES):
        super().__init__()
        self.backbone = ssl_backbone
        self.classifier = nn.Linear(768, num_classes)  # ViT-Base dim is 768
        self.feature_dim = 768

    def forward(self, x):
        # During inference, match training behavior
        with torch.no_grad():
            features = self.backbone(x)
        return self.classifier(features)

# --- 2. Advanced GradCAM Implementation (From Your Training Code) ---

class ViTCAMBase:
    """Base class for ViT CAM methods (matches your training implementation)"""
    def __init__(self, model, target_module, image_size=224):
        self.model = model
        self._root = model.module if hasattr(model, 'module') else model
        self.target = target_module
        self.image_size = image_size
        
        self.activations = None
        self.gradients = None
        self.fwd, self.bwd = None, None
        self.hooks_active = False
        self.last_confidence = None
        self.last_token_imp = None

        # Check if model has backbone/classifier structure
        self._has_backbone_head = hasattr(self._root, 'backbone') and hasattr(self._root, 'classifier')

    def _forward_logits_with_grad(self, x):
        """Forward helper that ensures gradients flow properly"""
        if self._has_backbone_head:
            features = self._root.backbone(x)
            return self._root.classifier(features)
        return self.model(x)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        g = grad_out[0] if isinstance(grad_out, tuple) else grad_out
        self.gradients = g.detach() if g is not None else None

    def register_hooks(self):
        if self.hooks_active:
            return
        self.fwd = self.target.register_forward_hook(self._save_activation)
        try:
            self.bwd = self.target.register_full_backward_hook(self._save_gradient)
        except Exception:
            self.bwd = self.target.register_backward_hook(self._save_gradient)
        self.hooks_active = True

    def remove_hooks(self):
        if not self.hooks_active:
            return
        try:
            self.fwd.remove()
            self.bwd.remove()
        except Exception:
            pass
        self.hooks_active = False
        self.fwd, self.bwd = None, None
        self.activations, self.gradients = None, None

    def _get_cam_weights(self, act, grad):
        """Override this in subclasses"""
        return (act * grad).sum(dim=1)

    def _process_heatmap(self, token_imp, resize_to):
        token_imp = np.maximum(0, token_imp)
        if token_imp.max() <= 0:
            return np.zeros(resize_to, dtype=np.float32)
        
        token_imp = (token_imp - token_imp.min()) / (token_imp.max() - token_imp.min())
        n_patches = token_imp.shape[0]
        grid = int(np.sqrt(n_patches))
        
        if grid * grid != n_patches:
            cam_resized = cv2.resize(token_imp.reshape(1, -1), resize_to, interpolation=cv2.INTER_LINEAR).squeeze()
        else:
            cam_2d = token_imp.reshape(grid, grid)
            cam_resized = cv2.resize(cam_2d, resize_to, interpolation=cv2.INTER_LINEAR)

        cam_resized = cv2.GaussianBlur(cam_resized.astype(np.float32), (7, 7), 0)
        if cam_resized.max() > cam_resized.min():
            cam_resized = (cam_resized - cam_resized.min()) / (cam_resized.max() - cam_resized.min())
        return cam_resized.astype(np.float32)

    def __call__(self, input_tensor, class_idx=None, resize_to=None):
        if resize_to is None:
            resize_to = (self.image_size, self.image_size)
        
        self.register_hooks()
        self.model.eval()
        device = next(self.model.parameters()).device
        x = input_tensor.to(device)
        x.requires_grad_(True)
        
        logits = self._forward_logits_with_grad(x)
        
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1)[0])
        
        try:
            self.last_confidence = float(F.softmax(logits, dim=1)[0, class_idx].item())
        except Exception:
            self.last_confidence = None
        
        score = logits[0, class_idx]
        self.model.zero_grad()
        score.backward(retain_graph=False)
        
        if self.activations is None:
            self.remove_hooks()
            return np.zeros(resize_to, dtype=np.float32)

        if "EigenCAM" not in self.__class__.__name__ and self.gradients is None:
            self.remove_hooks()
            return np.zeros(resize_to, dtype=np.float32)

        act = self.activations[0]
        grad = self.gradients[0] if self.gradients is not None else None

        if len(act.shape) == 2:  # [N, C] - ViT
            n_tokens, _ = act.shape
            expected_patches = (self.image_size // 16) ** 2
            if n_tokens == expected_patches + 1:  # Has CLS token
                act = act[1:]
                if grad is not None:
                    grad = grad[1:]
            token_imp = self._get_cam_weights(act, grad).cpu().numpy()
            final_cam = self._process_heatmap(token_imp, resize_to)
            self.last_token_imp = token_imp
        else:
            self.remove_hooks()
            return np.zeros(resize_to, dtype=np.float32)

        return final_cam

# --- Specific GradCAM Implementations ---

class ViTHiResCAM(ViTCAMBase):
    """Element-wise multiplication (Your default method)"""
    def _get_cam_weights(self, act, grad):
        return (act * grad).sum(dim=1)

class ViTClassicGradCAM(ViTCAMBase):
    """Classic GradCAM with global average pooling"""
    def _get_cam_weights(self, act, grad):
        weights = torch.mean(grad, dim=0)
        return (act * weights).sum(dim=1)

class ViTGradCAMpp(ViTCAMBase):
    """GradCAM++ with refined weighting"""
    def _get_cam_weights(self, act, grad):
        grad_plus = torch.relu(grad)
        grad_2 = grad * grad
        grad_3 = grad_2 * grad
        alpha_num = grad_2
        alpha_den = (2.0 * grad_2) + (act * grad_3)
        alpha_den = torch.where(alpha_den != 0.0, alpha_den, torch.ones_like(alpha_den) * 1e-7)
        alpha = alpha_num / alpha_den
        weights = grad_plus * alpha
        return (act * weights).sum(dim=1)

class ViTLayerCAM(ViTCAMBase):
    """LayerCAM with positive gradient filtering"""
    def _get_cam_weights(self, act, grad):
        grad_plus = torch.relu(grad)
        return (act * grad_plus).sum(dim=1)

class ViTEigenCAM(ViTCAMBase):
    """Gradient-free PCA-based CAM"""
    def __init__(self, model, target_module, image_size=224):
        super().__init__(model, target_module, image_size)
        self.pca = PCA(n_components=1)

    def _get_cam_weights(self, act, grad):
        act_np = act.cpu().numpy()
        token_imp = self.pca.fit_transform(act_np)
        return torch.from_numpy(token_imp.squeeze())

class ViTXGradCAM(ViTCAMBase):
    """XGradCAM: Channel-wise weighting with normalization"""
    def _get_cam_weights(self, act, grad):
        num = (grad * act).sum(dim=0)  # [C]
        den = act.sum(dim=0)  # [C]
        den = torch.where(den != 0.0, den, torch.ones_like(den) * 1e-7)
        weights = num / den
        return (act * weights).sum(dim=1)

class ViTEigenGradCAM(ViTCAMBase):
    """Eigen-GradCAM: Uses PCA on gradient-weighted activations"""
    def __init__(self, model, target_module, image_size=224):
        super().__init__(model, target_module, image_size)
        self.pca = PCA(n_components=1)
    
    def _get_cam_weights(self, act, grad):
        weighted_act = act * grad  # [N, C]
        weighted_act_np = weighted_act.cpu().numpy()
        token_imp = self.pca.fit_transform(weighted_act_np)  # [N, 1]
        return torch.from_numpy(token_imp.squeeze())  # [N]

# --- 3. Main Application Logic ---

class RMPResearcherApp:
    def __init__(self):
        self.models = {}
        self.init_db()
        self.class_names = self.load_classes()
        
        # Match your training transforms (eval transform)
        self.transform = T.Compose([
            T.Resize(256),
            T.CenterCrop(IMAGE_SIZE),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.available_architectures = {
            "SimCLR v1": "simclr_v1",
            "SimCLR v2": "simclr_v2",
            "BYOL": "byol",
            "Barlow Twins": "barlow_twins",
            "NNCLR": "nnclr",
            "MoCo v2": "moco_v2"
        }
        
    def init_db(self):
        if not MONGO_URI:
            print("⚠️ MONGODB_URI is not set. App will continue without database logging")
            self.mongo_client = None
            self.db = None
            self.collection = None
            return

        try:
            # Connect to MongoDB with 5 second timeout
            self.mongo_client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
            # Test connection
            self.mongo_client.admin.command('ping')
            self.db = self.mongo_client[DB_NAME]
            self.collection = self.db[COLLECTION_NAME]
            
            # Create index on timestamp for faster queries
            self.collection.create_index([("timestamp", -1)])
            print("✅ MongoDB connected successfully")
        except (ConnectionFailure, ServerSelectionTimeoutError) as e:
            print(f"⚠️ MongoDB connection failed: {e}")
            print("⚠️ App will continue without database logging")
            self.mongo_client = None
            self.db = None
            self.collection = None

    def load_classes(self):
        default_classes = [f"RMP_Class_{i}" for i in range(NUM_CLASSES)]
        if os.path.exists("class_names.txt"):
            with open("class_names.txt", "r") as f:
                lines = [l.strip() for l in f.readlines()]
                if len(lines) == NUM_CLASSES:
                    return lines
        return default_classes

    def load_model(self, architecture_key, model_dir="models"):
        if architecture_key in self.models:
            return self.models[architecture_key]
        
        print(f"🔄 Loading {architecture_key}...")
        try:
            # Reconstruct model structure matching training code
            backbone = BaseSSLModel()
            model = LinearClassifier(backbone.backbone, num_classes=NUM_CLASSES)
            
            file_key = self.available_architectures.get(architecture_key, architecture_key)
            os.makedirs(model_dir, exist_ok=True)

            # Prefer local cache if present
            candidate_local = [
                os.path.join(model_dir, f"{file_key}_vit_base_classifier_final.pth"),
                os.path.join(model_dir, f"{file_key}_vit_base", f"{file_key}_vit_base_classifier_final.pth")
            ]

            weight_path = None
            for local_path in candidate_local:
                if os.path.exists(local_path):
                    weight_path = local_path
                    print(f"✅ Found local model: {local_path}")
                    break

            # 2️⃣ FALLBACK: Download from HuggingFace Hub if not found locally
            if weight_path is None:
                print(f"⚠️ Local model not found, downloading from HuggingFace...")
                download_targets = [
                    f"{file_key}_vit_base_classifier_final.pth",
                    f"{file_key}_vit_base/{file_key}_vit_base_classifier_final.pth"
                ]
                last_err = None
                for target in download_targets:
                    try:
                        print(f"📥 Attempting download: {target}")
                        weight_path = hf_hub_download(
                            repo_id=HF_REPO_ID,
                            filename=target,
                            repo_type="model",
                            local_dir=model_dir,
                            local_dir_use_symlinks=False
                        )
                        if os.path.exists(weight_path):
                            print(f"✅ Downloaded from HuggingFace: {target}")
                            break
                        else:
                            weight_path = None
                    except Exception as download_error:
                        print(f"⚠️ Download failed for {target}: {download_error}")
                        last_err = download_error
                        weight_path = None
                
                # 3️⃣ ERROR: Both local and HuggingFace failed
                if weight_path is None:
                    error_msg = f"❌ Model not found locally or on HuggingFace for {architecture_key}"
                    if last_err:
                        error_msg += f"\nLast error: {last_err}"
                    print(error_msg)
                    return error_msg

            # 4️⃣ SUCCESS: Load the model weights
            print(f"✅ Loading weights from: {weight_path}")
            state_dict = torch.load(weight_path, map_location=DEVICE, weights_only=True)
            model.load_state_dict(state_dict, strict=False)
            model.to(DEVICE)
            model.eval()
            self.models[architecture_key] = model
            print(f"✅ {architecture_key} loaded and ready!")
            return model
        except Exception as e:
            import traceback
            traceback.print_exc()
            return f"❌ Error loading model: {str(e)}"

    def _get_target_layer(self, model):
        """Auto-detect target layer matching your training code"""
        try:
            # Try Sequential wrapper structure first
            return model.backbone[0].blocks[-1].norm1
        except:
            try:
                # Fallback to direct blocks access
                if hasattr(model.backbone, 'blocks'):
                    return model.backbone.blocks[-1].norm1
            except:
                pass
        return None

    def predict_and_xai(self, image, model_name, xai_method="HiResCAM"):
        if image is None:
            return None, None, None, "No image"
        
        model = self.load_model(model_name)
        if isinstance(model, str):
            return None, None, None, model
        
        # Preprocess
        img_tensor = self.transform(image).unsqueeze(0).to(DEVICE)
        
        # Predict
        with torch.no_grad():
            logits = model(img_tensor)
            probs = F.softmax(logits, dim=1)
            conf, pred_idx = torch.topk(probs, 5)
        
        # Format Top-5
        top_preds = []
        for i in range(5):
            idx = pred_idx[0][i].item()
            score = conf[0][i].item()
            top_preds.append({"class": self.class_names[idx], "score": score})
        
        # XAI Generation
        heatmap_overlay = None
        target_layer = self._get_target_layer(model)
        
        if target_layer:
            try:
                # Enable gradients for XAI
                for param in model.parameters():
                    param.requires_grad_(True)
                
                if xai_method == "HiResCAM":
                    cam_gen = ViTHiResCAM(model, target_layer, IMAGE_SIZE)
                elif xai_method == "Classic GradCAM":
                    cam_gen = ViTClassicGradCAM(model, target_layer, IMAGE_SIZE)
                elif xai_method == "GradCAM++":
                    cam_gen = ViTGradCAMpp(model, target_layer, IMAGE_SIZE)
                elif xai_method == "LayerCAM":
                    cam_gen = ViTLayerCAM(model, target_layer, IMAGE_SIZE)
                elif xai_method == "EigenCAM":
                    cam_gen = ViTEigenCAM(model, target_layer, IMAGE_SIZE)
                elif xai_method == "Integrated Gradients":
                    # Captum IG
                    ig = IntegratedGradients(model)
                    attr, _ = ig.attribute(img_tensor, target=pred_idx[0][0].item(), return_convergence_delta=True)
                    heatmap = np.transpose(attr.squeeze().cpu().detach().numpy(), (1, 2, 0))
                    heatmap = np.sum(np.abs(heatmap), axis=2)
                    if heatmap.max() > heatmap.min():
                        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
                    heatmap_overlay = self.create_visual(image, heatmap)
                    cam_gen = None
                else:
                    cam_gen = ViTHiResCAM(model, target_layer, IMAGE_SIZE)
                
                if cam_gen:
                    heatmap = cam_gen(img_tensor, pred_idx[0][0].item())
                    heatmap_overlay = self.create_visual(image, heatmap)
                    cam_gen.remove_hooks()
                
            except Exception as e:
                print(f"XAI Error: {e}")
                import traceback
                traceback.print_exc()
                heatmap_overlay = image
        
        # Create radar chart
        radar_chart = self.create_radar_chart(top_preds)
        
        return top_preds, radar_chart, heatmap_overlay, "Success"

    def create_visual(self, original_pil, heatmap):
        img = np.array(original_pil.resize((224, 224)))
        if img.max() > 1:
            img = img / 255.0
        heatmap = cv2.resize(heatmap, (224, 224))
        heatmap = np.uint8(255 * heatmap)
        heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted((img * 255).astype(np.uint8), 0.6, heatmap_color, 0.4, 0)
        return Image.fromarray(overlay)

    def create_radar_chart(self, preds):
        categories = [p['class'] for p in preds]
        values = [p['score'] * 100 for p in preds]
        
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            name='Confidence',
            line_color="#08f500",
            fillcolor='rgba(0, 255, 157, 0.2)'
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100], gridcolor='#333'),
                bgcolor='rgba(0,0,0,0)'
            ),
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white'),
            showlegend=False,
            margin=dict(l=40, r=40, t=20, b=20),
            template='plotly_dark'
        )
        return fig

    def log_prediction(self, model, pred, conf, img_name="upload", ip="unknown"):
        if self.collection is None:
            return  # Skip if database not connected
        
        try:
            doc = {
                "timestamp": datetime.datetime.now(),
                "model": model,
                "prediction": pred,
                "confidence": float(conf),
                "image_name": img_name,
                "ip": ip
            }
            self.collection.insert_one(doc)
        except Exception as e:
            print(f"Database log error: {e}")
    
    def get_prediction_history(self, limit=100):
        if self.collection is None:
            return pd.DataFrame(columns=['timestamp', 'model', 'prediction', 'confidence', 'image_name', 'ip'])
        
        try:
            cursor = self.collection.find().sort("timestamp", -1).limit(limit)
            data = list(cursor)
            # Convert MongoDB documents to DataFrame
            df = pd.DataFrame(data)
            if not df.empty:
                df = df[['timestamp', 'model', 'prediction', 'confidence', 'image_name', 'ip']]
            return df
        except Exception as e:
            print(f"Database query error: {e}")
            return pd.DataFrame(columns=['timestamp', 'model', 'prediction', 'confidence', 'image_name', 'ip'])
    
    def get_model_statistics(self):
        if self.collection is None:
            return {}
        
        try:
            stats = {}
            for model_name in self.available_architectures.keys():
                # MongoDB aggregation pipeline
                pipeline = [
                    {"$match": {"model": model_name}},
                    {"$group": {
                        "_id": "$model",
                        "count": {"$sum": 1},
                        "avg_confidence": {"$avg": "$confidence"},
                        "max_confidence": {"$max": "$confidence"},
                        "min_confidence": {"$min": "$confidence"}
                    }}
                ]
                result = list(self.collection.aggregate(pipeline))
                
                if result:
                    stats[model_name] = {
                        'total_predictions': result[0]['count'],
                        'avg_confidence': result[0].get('avg_confidence', 0) or 0,
                        'max_confidence': result[0].get('max_confidence', 0) or 0,
                        'min_confidence': result[0].get('min_confidence', 0) or 0
                    }
                else:
                    stats[model_name] = {'total_predictions': 0, 'avg_confidence': 0.0, 'max_confidence': 0.0, 'min_confidence': 0.0}
            
            return stats
        except Exception as e:
            print(f"Database statistics error: {e}")
            return {}
    
    def create_confidence_distribution_plot(self, preds):
        categories = [p['class'][:20] for p in preds]
        values = [p['score'] * 100 for p in preds]
        colors = ['#00ff9d' if i == 0 else '#96c93d' for i in range(len(preds))]
        
        fig = go.Figure(data=[
            go.Bar(x=categories, y=values, marker_color=colors)
        ])
        
        fig.update_layout(
            title="Confidence Distribution",
            xaxis_title="Class",
            yaxis_title="Confidence (%)",
            yaxis_range=[0, 100],
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0.05)',
            font=dict(color='white'),
            margin=dict(l=40, r=40, t=40, b=80),
            template='plotly_dark'
        )
        
        return fig

    def generate_pdf_report(self, image, model_name, preds, xai_img):
        try:
            pdf = FPDF()
            pdf.add_page()
            pdf.set_fill_color(240, 255, 240)
            pdf.rect(0, 0, 210, 297, 'F')
            
            pdf.set_font("Arial", 'B', 20)
            pdf.set_text_color(0, 100, 50)
            pdf.cell(0, 15, "Rare Medicinal Plant Analysis Report", 0, 1, 'C')
            pdf.ln(10)
            
            pdf.set_font("Arial", '', 12)
            pdf.set_text_color(0, 0, 0)
            pdf.cell(0, 10, f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}", 0, 1)
            pdf.cell(0, 10, f"Model Architecture: {model_name}", 0, 1)
            pdf.ln(5)
            
            pdf.set_font("Arial", 'B', 14)
            pdf.cell(0, 10, "Top Identification Candidates:", 0, 1)
            pdf.set_font("Arial", '', 12)
            for i, p in enumerate(preds):
                pdf.cell(0, 8, f"{i+1}. {p['class']} ({p['score']*100:.2f}%)", 0, 1)
            
            if xai_img is not None:
                pdf.ln(10)
                pdf.set_font("Arial", 'B', 14)
                pdf.cell(0, 10, "Visual Attention Analysis:", 0, 1)
                temp_path = "temp_xai.jpg"
                xai_img.save(temp_path)
                pdf.image(temp_path, x=10, w=100)
            
            # Save to file and return the path
            output_path = f"RMP_Report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            pdf.output(output_path, 'F')
            return output_path
        except Exception as e:
            print(f"PDF generation error: {e}")
            import traceback
            traceback.print_exc()
            return None

# --- 4. Gradio Interface ---

app_logic = RMPResearcherApp()

# Monkeypatch to disable problematic API schema generation in Gradio 4.44.1
import gradio_client.utils as client_utils
original_json_schema_to_python_type = client_utils.json_schema_to_python_type

def patched_json_schema_to_python_type(schema):
    """Gracefully handle schema parsing errors"""
    try:
        return original_json_schema_to_python_type(schema)
    except (TypeError, AttributeError, KeyError) as e:
        # Return a safe default type on error
        return "Any"

client_utils.json_schema_to_python_type = patched_json_schema_to_python_type

def process_single(image, model_key, xai_mode, enable_gradcam, top_k=5, conf_threshold=0.0, ip_text="", img_filename="upload", request: gr.Request = None):
    preds, radar, visual, status = app_logic.predict_and_xai(image, model_key, xai_mode)
    if status != "Success":
        return status, None, None, None, None
    
    filtered_preds = [p for p in preds if p['score'] >= conf_threshold][:top_k]
    
    if not filtered_preds:
        return "No predictions above confidence threshold", None, None, None, None
    
    out_md = f"### 🌿 **{filtered_preds[0]['class']}**\n"
    out_md += f"**Confidence:** {filtered_preds[0]['score']*100:.2f}%\n\n"
    out_md += "**Alternative Candidates:**\n"
    for p in filtered_preds[1:]:
        out_md += f"- {p['class']}: {p['score']*100:.1f}%\n"
    
    # Log to database - Get real IP from request object
    client_ip = "unknown"
    if request:
        # Check for forwarded IP (if behind proxy/load balancer)
        client_ip = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        # Fallback to direct client IP
        if not client_ip and hasattr(request, "client") and request.client:
            client_ip = request.client.host
        # Last fallback to JS-provided IP
        if not client_ip:
            client_ip = ip_text or "unknown"
    else:
        client_ip = ip_text or "unknown"
    
    # Extract image filename from Gradio image input
    img_name = img_filename if img_filename and img_filename != "" else "upload"
    
    app_logic.log_prediction(model_key, filtered_preds[0]['class'], filtered_preds[0]['score'], img_name=img_name, ip=client_ip)
    
    conf_dist = app_logic.create_confidence_distribution_plot(filtered_preds)
    gradcam_original = image if enable_gradcam else None
    gradcam_heatmap = visual if enable_gradcam else None
    
    return out_md, conf_dist, radar, gradcam_original, gradcam_heatmap

def process_batch(files, model_keys, conf_threshold=0.0, ip_text="", request: gr.Request = None):
    if not files or not model_keys:
        return None, "Please upload images and select at least one model"
    
    # Get real IP from request object
    client_ip = "unknown"
    if request:
        # Check for forwarded IP (if behind proxy/load balancer)
        client_ip = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        # Fallback to direct client IP
        if not client_ip and hasattr(request, "client") and request.client:
            client_ip = request.client.host
        # Last fallback to JS-provided IP
        if not client_ip:
            client_ip = ip_text or "unknown"
    else:
        client_ip = ip_text or "unknown"

    results = []
    for f in files:
        try:
            img = Image.open(f.name)
            img_name = os.path.basename(f.name)
            
            for model_key in model_keys:
                preds, _, _, status = app_logic.predict_and_xai(img, model_key, "HiResCAM")
                if status == "Success" and preds:
                    top_pred = preds[0]
                    if top_pred['score'] >= conf_threshold:
                        results.append({
                            "Image": img_name,
                            "Model": model_key,
                            "Top Prediction": top_pred['class'],
                            "Confidence": f"{top_pred['score']*100:.2f}%",
                            "2nd Place": preds[1]['class'] if len(preds) > 1 else "N/A",
                            "2nd Confidence": f"{preds[1]['score']*100:.2f}%" if len(preds) > 1 else "N/A",
                            "Timestamp": datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        })
                        app_logic.log_prediction(model_key, top_pred['class'], top_pred['score'], img_name, ip=client_ip)
        except Exception as e:
            print(f"Error processing {f.name}: {e}")
    
    if not results:
        return None, "No predictions met the confidence threshold"
    
    df = pd.DataFrame(results)
    return df, f"Successfully processed {len(results)} predictions from {len(files)} images"

def export_batch_csv(df):
    try:
        if df is None or df.empty:
            return None
        
        csv_path = f"RMP_Batch_Results_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        df.to_csv(csv_path, index=False)
        return csv_path
    except Exception as e:
        print(f"CSV export error: {e}")
        return None

def load_history():
    df = app_logic.get_prediction_history(limit=100)
    return df

def create_model_comparison_chart():
    stats = app_logic.get_model_statistics()
    
    if not stats:
        return None
    
    models = list(stats.keys())
    avg_conf = [stats[m]['avg_confidence'] * 100 for m in models]
    total_preds = [stats[m]['total_predictions'] for m in models]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Avg Confidence',
        x=models,
        y=avg_conf,
        marker_color='#00ff9d',
        yaxis='y',
        offsetgroup=1
    ))
    
    fig.add_trace(go.Bar(
        name='Total Predictions',
        x=models,
        y=total_preds,
        marker_color='#96c93d',
        yaxis='y2',
        offsetgroup=2
    ))
    
    fig.update_layout(
        title="Model Performance Comparison",
        xaxis=dict(title="Model Architecture"),
        yaxis=dict(title="Average Confidence (%)", side='left', range=[0, 100]),
        yaxis2=dict(title="Total Predictions", side='right', overlaying='y'),
        barmode='group',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0.05)',
        font_color="white",
        legend=dict(x=0.01, y=0.99),
        margin=dict(l=40, r=40, t=60, b=40)
    )
    
    return fig

def generate_report_wrapper(image, model_key, xai_mode):
    try:
        preds, _, visual, status = app_logic.predict_and_xai(image, model_key, xai_mode)
        if status != "Success" or not preds:
            return None
        pdf_path = app_logic.generate_pdf_report(image, model_key, preds, visual)
        return pdf_path
    except Exception as e:
        print(f"Report generation error: {e}")
        import traceback
        traceback.print_exc()
        return None

with gr.Blocks(title="RMP Classification System") as demo:
    
    gr.Markdown("""
    # 🌿 RMP-Classification System
    ### Advanced Self-Supervised Learning & Explainable AI Research Interface
    #### 🔥 Features: Multi-Method GradCAM | Real-time Analytics | Batch Processing | History Tracking | Model Comparison
    """)

    # Hidden textbox to receive client public IP from the browser (set via JS below)
    client_ip_box = gr.Textbox(label="Client IP", visible=False)

    # Fetch public IP from the browser and populate the hidden textbox
    gr.HTML("""
    <script>
    async function setClientIP() {
        try {
            const res = await fetch('https://api.ipify.org?format=json');
            const data = await res.json();
            const ta = window.gradioApp().querySelector('textarea[aria-label="Client IP"]');
            if (ta) {
                ta.value = data.ip;
                ta.dispatchEvent(new Event('input', { bubbles: true }));
            }
        } catch (e) {
            console.warn('IP fetch failed', e);
        }
    }
    setClientIP();
    </script>
    
    <style>
    /* Dynamic theme detection - applies based on system/browser theme */
    :root {
        color-scheme: light dark;
    }
    
    /* Light theme (default) */
    @media (prefers-color-scheme: light) {
        body, html {
            --text-color: #000000;
            --axis-text-color: black;
        }
    }
    
    /* Dark theme */
    @media (prefers-color-scheme: dark) {
        body, html {
            --text-color: #ffffff;
            --axis-text-color: white;
        }
    }
    
    /* Plotly text color adjustments */
    .plotly-graph-div {
        --text-color: var(--axis-text-color, white);
    }
    
    .plotly text {
        fill: var(--text-color, white);
    }
    
    .plotly .xaxislayer text,
    .plotly .yaxislayer text,
    .plotly .ztitle text {
        fill: var(--text-color, white);
    }
    
    /* SVG text elements */
    .plotly svg text {
        fill: var(--text-color, white);
    }
    </style>
    
    <script>
    // Capture image filename when uploaded
    document.addEventListener('DOMContentLoaded', function() {
        const observer = new MutationObserver(function() {
            const imageInput = document.querySelector('#diagnostic_image input[type=\"file\"]');
            const filenameBox = document.querySelector('#diagnostic_img_filename textarea');
            
            if (imageInput && filenameBox) {
                imageInput.addEventListener('change', function(e) {
                    if (e.target.files && e.target.files[0]) {
                        filenameBox.value = e.target.files[0].name;
                        filenameBox.dispatchEvent(new Event('input', { bubbles: true }));
                    }
                });
                observer.disconnect();
            }
        });
        observer.observe(document.body, { childList: true, subtree: true });
    });
    </script>
    """)
    
    with gr.Tabs():
        # --- TAB 1: Diagnostic Lab ---
        with gr.TabItem("🔬 Diagnostic Lab"):
            gr.Markdown("""
            ### 📋 Instructions:
            1. **Upload Image**: Drag & drop or browse for a medicinal plant image
            2. **Select Model**: Choose from 6 SSL architectures (SimCLR v1/v2, BYOL, Barlow Twins, NNCLR, MoCo v2)
            3. **Choose XAI Method**: Select from 6 GradCAM variants + Integrated Gradients
            4. **Set Parameters**: Adjust top-K predictions and confidence threshold
            5. **Enable GradCAM**: Toggle visual explanations to see model attention
            6. **Classify**: Get instant results with confidence scores!
            """)
            
            with gr.Row():
                with gr.Column(scale=1):
                    in_img = gr.Image(type="pil", label="📷 Specimen Upload", height=300, elem_id="diagnostic_image")
                    img_filename = gr.Textbox(value="", visible=False, elem_id="diagnostic_img_filename")
                    
                    with gr.Row():
                        model_sel = gr.Dropdown(
                            list(app_logic.available_architectures.keys()), 
                            value="BYOL", 
                            label="🤖 SSL Architecture"
                        )
                        xai_sel = gr.Dropdown(
                            ["EigenCAM", "HiResCAM", "Classic GradCAM", "GradCAM++", "LayerCAM", "Integrated Gradients"],
                            value="EigenCAM", 
                            label="🎯 XAI Method"
                        )
                    
                    with gr.Row():
                        top_k_slider = gr.Slider(
                            minimum=1, 
                            maximum=10, 
                            value=5, 
                            step=1, 
                            label="📊 Top-K Predictions"
                        )
                        conf_thresh = gr.Slider(
                            minimum=0.0, 
                            maximum=1.0, 
                            value=0.0, 
                            step=0.05, 
                            label="⚖️ Confidence Threshold"
                        )
                    
                    enable_gradcam = gr.Checkbox(label="🔥 Enable GradCAM Visualization", value=True)
                    
                    analyze_btn = gr.Button("🧬 Analyze Specimen", variant="primary", size="lg")
                
                with gr.Column(scale=2):
                    conf_dist_plot = gr.Plot(label="📊 Confidence Distribution")
                    
                    out_info = gr.Markdown(label="📋 Identification Results")
            
            out_radar = gr.Plot(label="🎯 Probability Profile")
            
            gr.Markdown("### 🔥 GradCAM Visualization")
            with gr.Row():
                gradcam_orig = gr.Image(label="Original Image", height=250)
                gradcam_heat = gr.Image(label="Attention Overlay", height=250)
            
            with gr.Row():
                report_btn = gr.Button("📄 Export PDF Report")
                report_file = gr.File(label="Download Report")

            res_state = gr.State()
            
            analyze_btn.click(
                process_single, 
                inputs=[in_img, model_sel, xai_sel, enable_gradcam, top_k_slider, conf_thresh, client_ip_box, img_filename], 
                outputs=[out_info, conf_dist_plot, out_radar, gradcam_orig, gradcam_heat]
            )
            
            report_btn.click(
                generate_report_wrapper,
                inputs=[in_img, model_sel, xai_sel],
                outputs=[report_file]
            )

        # --- TAB 2: XAI Workbench ---
        with gr.TabItem("👁️ XAI Workbench"):
            gr.Markdown("Compare how different SSL Models 'see' the same plant.")
            with gr.Row():
                wb_img = gr.Image(type="pil", label="Test Specimen", height=250)
            with gr.Row():
                wb_xai = gr.Dropdown(
                    [
                        "HiResCAM",
                        "Classic GradCAM",
                        "GradCAM++",
                        "LayerCAM",
                        "EigenCAM",
                        "Integrated Gradients"
                    ],
                    value="EigenCAM",
                    label="🎯 XAI Method for All Models"
                )
                wb_btn = gr.Button("Compare Models", variant="primary")
            
            with gr.Row():
                with gr.Column():
                    wb_label1 = gr.Markdown("### SimCLR v1 (EigenCAM)")
                    vis1 = gr.Image(interactive=False)
                with gr.Column():
                    wb_label2 = gr.Markdown("### SimCLR v2 (EigenCAM)")
                    vis2 = gr.Image(interactive=False)
                with gr.Column():
                    wb_label3 = gr.Markdown("### BYOL (EigenCAM)")
                    vis3 = gr.Image(interactive=False)

            with gr.Row():
                with gr.Column():
                    wb_label4 = gr.Markdown("### Barlow Twins (EigenCAM)")
                    vis4 = gr.Image(interactive=False)
                with gr.Column():
                    wb_label5 = gr.Markdown("### NNCLR (EigenCAM)")
                    vis5 = gr.Image(interactive=False)
                with gr.Column():
                    wb_label6 = gr.Markdown("### MoCo v2 (EigenCAM)")
                    vis6 = gr.Image(interactive=False)

            def compare_xai(img, xai_mode):
                if img is None:
                    labels = [
                        "### SimCLR v1 (-)", "### SimCLR v2 (-)", "### BYOL (-)",
                        "### Barlow Twins (-)", "### NNCLR (-)", "### MoCo v2 (-)"
                    ]
                    visuals = [None] * 6
                    return labels + visuals

                visuals = []
                labels = []
                model_order = [
                    "SimCLR v1",
                    "SimCLR v2",
                    "BYOL",
                    "Barlow Twins",
                    "NNCLR",
                    "MoCo v2"
                ]

                for model_name in model_order:
                    _, _, visual, _ = app_logic.predict_and_xai(img, model_name, xai_mode)
                    visuals.append(visual)
                    labels.append(f"### {model_name} ({xai_mode})")

                return labels + visuals

            wb_btn.click(
                compare_xai,
                inputs=[wb_img, wb_xai],
                outputs=[
                    wb_label1, wb_label2, wb_label3, wb_label4, wb_label5, wb_label6,
                    vis1, vis2, vis3, vis4, vis5, vis6
                ]
            )

        # --- TAB 3: Batch Processor ---
        with gr.TabItem("📦 Batch Processor"):
            gr.Markdown("""
            ### 📦 Batch Processing Instructions:
            1. **Upload Multiple**: Select multiple crop images at once
            2. **Choose Models**: Pick one or more classification models
            3. **Set Threshold**: Filter results by confidence level
            4. **Process Batch**: Get results for all images simultaneously
            5. **Download CSV**: Export comprehensive results spreadsheet
            """)
            
            with gr.Row():
                with gr.Column(scale=1):
                    batch_files = gr.File(
                        file_count="multiple", 
                        label="📁 Upload Multiple Images",
                        file_types=["image"]
                    )
                    
                    batch_models = gr.CheckboxGroup(
                        choices=list(app_logic.available_architectures.keys()),
                        value=["BYOL"],
                        label="🤖 Select Models for Batch Processing"
                    )
                    
                    batch_conf_thresh = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=0.1,
                        step=0.05,
                        label="⚖️ Minimum Confidence Threshold"
                    )
                    
                    with gr.Row():
                        batch_run = gr.Button("🚀 Process Batch", variant="primary", size="lg")
                        export_csv_btn = gr.Button("💾 Export to CSV", size="lg")
                
                with gr.Column(scale=2):
                    batch_status = gr.Textbox(label="📊 Status", lines=2)
                    batch_out = gr.DataFrame(
                        headers=["Image", "Model", "Top Prediction", "Confidence", "2nd Place", "2nd Confidence", "Timestamp"],
                        label="📋 Batch Results"
                    )
                    csv_file = gr.File(label="📥 Download CSV")
            
            batch_run.click(
                process_batch,
                inputs=[batch_files, batch_models, batch_conf_thresh, client_ip_box],
                outputs=[batch_out, batch_status]
            )
            
            export_csv_btn.click(
                export_batch_csv,
                inputs=[batch_out],
                outputs=[csv_file]
            )
        
        # --- TAB 4: Prediction History ---
        with gr.TabItem("📈 Prediction History"):
            gr.Markdown("""
            ### 📈 Track All Classifications
            View historical predictions with timestamps, models used, and confidence scores.
            """)
            
            with gr.Row():
                refresh_history_btn = gr.Button("🔄 Refresh History", variant="primary")
                clear_history_btn = gr.Button("🗑️ Clear History", variant="stop")
            
            history_df = gr.DataFrame(
                headers=["Timestamp", "Model", "Prediction", "Confidence", "Image Name", "IP"],
                label="📊 Recent Predictions (Last 100)"
            )
            
            def clear_history():
                if app_logic.collection is None:
                    return pd.DataFrame(columns=['timestamp', 'model', 'prediction', 'confidence', 'image_name', 'ip'])
                
                try:
                    app_logic.collection.delete_many({})
                    return pd.DataFrame(columns=['timestamp', 'model', 'prediction', 'confidence', 'image_name', 'ip'])
                except Exception as e:
                    print(f"Clear history error: {e}")
                    return pd.DataFrame(columns=['timestamp', 'model', 'prediction', 'confidence', 'image_name', 'ip'])
            
            refresh_history_btn.click(
                load_history,
                outputs=[history_df]
            )
            
            clear_history_btn.click(
                clear_history,
                outputs=[history_df]
            )
        
        # --- TAB 5: Model Comparison ---
        with gr.TabItem("⚖️ Model Comparison"):
            gr.Markdown("""
            ### ⚖️ Side-by-Side Performance Analysis
            Compare different SSL architectures based on average confidence and prediction counts.
            """)
            
            comparison_refresh = gr.Button("🔄 Generate Comparison Report", variant="primary", size="lg")
            
            comparison_plot = gr.Plot(label="📊 Model Performance Metrics")
            
            with gr.Row():
                stats_md = gr.Markdown("### 📊 Detailed Statistics\n*Click 'Generate Comparison Report' to view stats*")
            
            def generate_stats_report():
                stats = app_logic.get_model_statistics()
                
                if not stats:
                    return None, "### ⚠️ No Data Available\nPerform some predictions first to see statistics."
                
                report = "### 📊 Detailed Model Statistics\n\n"
                for model_name, data in stats.items():
                    report += f"#### 🤖 {model_name}\n"
                    report += f"- **Total Predictions**: {data['total_predictions']}\n"
                    report += f"- **Average Confidence**: {data['avg_confidence']*100:.2f}%\n"
                    report += f"- **Max Confidence**: {data['max_confidence']*100:.2f}%\n"
                    report += f"- **Min Confidence**: {data['min_confidence']*100:.2f}%\n\n"
                
                return create_model_comparison_chart(), report
            
            comparison_refresh.click(
                generate_stats_report,
                outputs=[comparison_plot, stats_md]
            )
        
        # --- TAB 6: Settings ---
        with gr.TabItem("⚙️ Settings"):
            gr.Markdown("""
            ### ⚙️ System Settings & Configuration
            Manage application preferences and view system information.
            """)
            
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### 📋 System Information")
                    sys_info = gr.Textbox(
                        value=f"""Platform: {platform.system()} {platform.release()}
Python Version: {platform.python_version()}
Device: {DEVICE} ({DEVICE_NAME})
Database: MongoDB Atlas
Collection: {COLLECTION_NAME}
Image Size: {IMAGE_SIZE}x{IMAGE_SIZE}
Classes: {NUM_CLASSES}""",
                        lines=8,
                        max_lines=8,
                        interactive=False,
                        label="System Details"
                    )
                
                with gr.Column():
                    gr.Markdown("### 🗄️ Database Management")
                    
                    db_stats = gr.Textbox(
                        value="Click 'Refresh' to load database statistics",
                        lines=8,
                        max_lines=8,
                        interactive=False,
                        label="Database Stats"
                    )
                    
                    def get_db_stats():
                        if app_logic.collection is None:
                            return "❌ Database: Not Connected"
                        
                        try:
                            total_logs = app_logic.collection.count_documents({})
                            db_size_mb = app_logic.db.command("dbStats")['dataSize'] / (1024 * 1024)
                            
                            return f"""### 📊 Database Statistics
- **Database**: MongoDB Atlas
- **Collection**: {COLLECTION_NAME}
- **Total Logs**: {total_logs:,}
- **Database Size**: {db_size_mb:.2f} MB
- **Status**: ✅ Connected
                            """
                        except Exception as e:
                            return f"❌ Database Error: {str(e)}"
                    
                    refresh_stats_btn = gr.Button("🔄 Refresh Stats", variant="primary")
                    refresh_stats_btn.click(
                        get_db_stats,
                        outputs=[db_stats]
                    )
            
            with gr.Row():
                gr.Markdown("### 🧹 Maintenance Tools")
            
            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### Clear Database")
                    gr.Markdown("⚠️ **Warning**: This will permanently delete all prediction history.")
                    
                    def backup_and_clear():
                        if app_logic.collection is None:
                            return "❌ Database not connected"
                        
                        try:
                            # Export current data to CSV backup
                            backup_path = f"rmp_history_backup_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                            df = pd.DataFrame(list(app_logic.collection.find()))
                            df.to_csv(backup_path, index=False)
                            
                            app_logic.collection.delete_many({})
                            
                            return f"✅ Database cleared! Backup saved: {backup_path}"
                        except Exception as e:
                            return f"❌ Error: {str(e)}"
                    
                    clear_db_btn = gr.Button("🗑️ Clear & Backup Database", variant="stop")
                    clear_result = gr.Textbox(interactive=False, label="Result")
                    
                    clear_db_btn.click(
                        backup_and_clear,
                        outputs=[clear_result]
                    )
                
                with gr.Column():
                    gr.Markdown("#### Model Cache")
                    
                    def clear_cache():
                        try:
                            app_logic.models.clear()
                            return "✅ Model cache cleared successfully"
                        except Exception as e:
                            return f"❌ Error: {str(e)}"
                    
                    clear_cache_btn = gr.Button("💾 Clear Model Cache", variant="secondary")
                    cache_result = gr.Textbox(interactive=False, label="Result")
                    
                    clear_cache_btn.click(
                        clear_cache,
                        outputs=[cache_result]
                    )

    gr.HTML("""
    <div style="text-align: center; margin-top: 2rem; opacity: 0.7;">
        <p>🌱 <strong>RMP-Classification System</strong> | Powered by Vision Transformers & Self-Supervised Learning</p>
        <p>📚 6 SSL Methods | 6 GradCAM Variants | Production-Ready XAI</p>
    </div>
    """)

if __name__ == "__main__":
    import os
    
    # Detect if running on HF Spaces or locally
    is_spaces = os.getenv("SPACE_ID") is not None
    
    # Get environment variables or use defaults
    # HF Spaces needs 0.0.0.0, local can use localhost
    server_name = os.getenv("GRADIO_SERVER_NAME", "0.0.0.0" if is_spaces else "127.0.0.1")
    server_port = int(os.getenv("PORT", os.getenv("GRADIO_SERVER_PORT", "7860")))
    # HF Spaces requires share=True, local doesn't need it
    share_app = os.getenv("GRADIO_SHARE", "true" if is_spaces else "false").lower() != "false"
    
    print(f"🌿 RMP-Classification System App...")
    print(f"🌐 Server: {server_name}:{server_port}")
    print(f"🔗 Share: {share_app}")
    print(f"🖥️  Device: {DEVICE} ({DEVICE_NAME})")
    
    demo.launch(
        share=share_app,
        server_name=server_name,
        server_port=server_port,
        show_error=True,
        quiet=False,
        show_api=True,
    )
    
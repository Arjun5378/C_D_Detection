# predictor.py
"""
UnifiedPredictor: Unified interface for local EfficientNet model + optional Gemini API fallback.

The predictor loads a local PyTorch model and provides a predict() method that returns
predictions in a standardized format. If Gemini is enabled, it can fall back to Gemini API.

Usage:
    predictor = UnifiedPredictor(
        local_model_path="best_efficientnet_cbam_model.pth",
        class_names_path="class_names.json",
        device=torch.device("cuda")
    )
    result = predictor.predict("path/to/image.jpg", topk=3)
"""

import os
import json
import base64
from typing import Optional, List, Dict, Any, Tuple
import io

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import numpy as np

# Optional Gemini imports
try:
    import vertexai
    from vertexai.generative_models import GenerativeModel, Part
    _HAS_GEMINI = True
except Exception:
    _HAS_GEMINI = False


class LocalPredictor:
    """Wraps local PyTorch EfficientNet+CBAM model for inference."""
    
    def __init__(
        self,
        model_path: str,
        class_names: List[str],
        device: torch.device = None,
        img_size: int = 224
    ):
        self.model_path = model_path
        self.class_names = class_names
        self.device = device or torch.device("cpu")
        self.img_size = img_size
        self.model = None
        
        # Try to load the model
        if os.path.exists(model_path):
            try:
                self.model = self._load_model()
                self.model.to(self.device)
                self.model.eval()
            except Exception as e:
                print(f"Warning: Could not load local model from {model_path}: {e}")
                self.model = None
        else:
            print(f"Warning: Model file not found at {model_path}")
    
    def _load_model(self) -> nn.Module:
        """Load the EfficientNet+CBAM model from checkpoint."""
        from torchvision.models import efficientnet_b0
        
        # Simple CBAM block for reference
        class CBAMBlock(nn.Module):
            def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
                super().__init__()
                self.channel_attention = nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Conv2d(channels, channels // reduction, 1, bias=False),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(channels // reduction, channels, 1, bias=False),
                    nn.Sigmoid()
                )
                self.spatial_attention = nn.Sequential(
                    nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False),
                    nn.Sigmoid()
                )
            
            def forward(self, x):
                avg_pool = torch.mean(x, dim=(2, 3), keepdim=True)
                ch_att = self.channel_attention(avg_pool)
                x = x * ch_att
                avg_spatial = torch.mean(x, dim=1, keepdim=True)
                max_spatial, _ = torch.max(x, dim=1, keepdim=True)
                spatial_input = torch.cat([avg_spatial, max_spatial], dim=1)
                sp_att = self.spatial_attention(spatial_input)
                x = x * sp_att
                return x
        
        # Load base model
        model = efficientnet_b0(weights='DEFAULT')
        
        # Add CBAM to the model
        num_classes = len(self.class_names)
        in_features = model.classifier[1].in_features
        
        # Create modified classifier with CBAM
        model.cbam = CBAMBlock(1280)  # EfficientNet-B0 has 1280 output channels
        model.classifier[1] = nn.Linear(in_features, num_classes)
        
        # Load checkpoint
        checkpoint = torch.load(self.model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        return model
    
    def predict(self, image_path: str, topk: int = 3) -> List[Dict[str, Any]]:
        """
        Predict on a single image.
        Returns list of dicts: [{"class": name, "confidence": score}, ...]
        """
        if self.model is None:
            return []
        
        try:
            image = Image.open(image_path).convert('RGB')
            transform = transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
            
            img_tensor = transform(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                logits = self.model(img_tensor)
                probs = F.softmax(logits, dim=1)
                top_probs, top_indices = torch.topk(probs, min(topk, len(self.class_names)), dim=1)
            
            results = []
            for prob, idx in zip(top_probs[0], top_indices[0]):
                results.append({
                    "class": self.class_names[idx.item()],
                    "confidence": round(prob.item(), 4)
                })
            
            return results
        
        except Exception as e:
            print(f"Error in local prediction: {e}")
            return []


class UnifiedPredictor:
    """
    Unified predictor supporting both local PyTorch model and optional Gemini API.
    
    Falls back to local model if Gemini is disabled or unavailable.
    """
    
    def __init__(
        self,
        gemini_enabled: bool = False,
        project: Optional[str] = None,
        location: str = "us-central1",
        gemini_model: str = "models/gemini-preview-multimodal",
        gemini_top_k: int = 3,
        gemini_temperature: float = 0.0,
        local_model_path: str = "best_efficientnet_cbam_model.pth",
        class_names_path: Optional[str] = "class_names.json",
        device: Optional[torch.device] = None
    ):
        self.gemini_enabled = gemini_enabled and _HAS_GEMINI
        self.project = project
        self.location = location
        self.gemini_model_name = gemini_model
        self.gemini_top_k = gemini_top_k
        self.gemini_temperature = gemini_temperature
        self.device = device or torch.device("cpu")
        
        # Load class names
        self.class_names = self._load_class_names(class_names_path)
        
        # Initialize local predictor
        self.local_predictor = LocalPredictor(
            model_path=local_model_path,
            class_names=self.class_names,
            device=self.device
        )
        
        # Initialize Gemini if enabled
        if self.gemini_enabled and project:
            try:
                vertexai.init(project=project, location=location)
                self.gemini_model = GenerativeModel(gemini_model)
            except Exception as e:
                print(f"Warning: Gemini initialization failed: {e}")
                self.gemini_enabled = False
                self.gemini_model = None
        else:
            self.gemini_model = None
    
    def _load_class_names(self, path: Optional[str]) -> List[str]:
        """Load class names from JSON file or use defaults."""
        if path and os.path.exists(path):
            try:
                with open(path, 'r') as f:
                    names = json.load(f)
                    if isinstance(names, list):
                        return names
                    elif isinstance(names, dict):
                        return sorted(names.keys())
            except Exception as e:
                print(f"Warning: Could not load class names from {path}: {e}")
        
        # Default class names from your dataset
        return [
            "Pepper__bell___Bacterial_spot",
            "Pepper__bell___healthy",
            "Potato___Early_blight",
            "Potato___healthy",
            "Potato___Late_blight",
            "Tomato__Target_Spot",
            "Tomato__Tomato_mosaic_virus",
            "Tomato__Tomato_YellowLeaf__Curl_Virus",
            "Tomato_Bacterial_spot",
            "Tomato_Early_blight",
            "Tomato_healthy",
            "Tomato_Late_blight",
            "Tomato_Leaf_Mold",
            "Tomato_Septoria_leaf_spot",
            "Tomato_Spider_mites_Two_spotted_spider_mite"
        ]
    
    def predict(self, image_path: str, topk: int = 3) -> Dict[str, Any]:
        """
        Unified predict method. Returns structured response.
        
        Returns:
            {
                "source": "local" | "gemini",
                "predictions": [{"class": str, "confidence": float}, ...],
                "model_info": str
            }
        """
        # Try local model first
        if self.local_predictor.model is not None:
            predictions = self.local_predictor.predict(image_path, topk=topk)
            if predictions:
                return {
                    "source": "local",
                    "predictions": predictions,
                    "model_info": "EfficientNet-B0 + CBAM"
                }
        
        # Fall back to Gemini if available
        if self.gemini_enabled and self.gemini_model is not None:
            try:
                return self._predict_gemini(image_path, topk)
            except Exception as e:
                print(f"Gemini prediction failed: {e}")
        
        # Both failed
        return {
            "source": "error",
            "predictions": [],
            "error": "No predictor available (local model missing and Gemini disabled/unavailable)"
        }
    
    def _predict_gemini(self, image_path: str, topk: int) -> Dict[str, Any]:
        """Call Gemini API for prediction."""
        try:
            with open(image_path, 'rb') as f:
                image_data = f.read()
            
            base64_image = base64.standard_b64encode(image_data).decode("utf-8")
            
            prompt = f"""
Analyze this plant leaf image and identify the plant disease or health status.
Provide the top {topk} predictions from these classes:
{', '.join(self.class_names)}

Return response as JSON with structure:
{{
    "predictions": [
        {{"class": "class_name", "confidence": 0.95}},
        ...
    ]
}}

Be precise and confident in your predictions.
"""
            
            message = self.gemini_model.generate_content(
                [
                    Part.from_data(
                        mime_type="image/jpeg",
                        data=base64_image
                    ),
                    prompt
                ]
            )
            
            # Parse response
            response_text = message.text
            if "json" in response_text.lower():
                # Try to extract JSON
                start = response_text.find("{")
                end = response_text.rfind("}") + 1
                if start >= 0 and end > start:
                    json_str = response_text[start:end]
                    result = json.loads(json_str)
                    predictions = result.get("predictions", [])[:topk]
                    return {
                        "source": "gemini",
                        "predictions": predictions,
                        "model_info": self.gemini_model_name
                    }
            
            return {
                "source": "gemini",
                "predictions": [],
                "raw_response": response_text
            }
        
        except Exception as e:
            raise Exception(f"Gemini API call failed: {e}")
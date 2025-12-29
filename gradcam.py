# gradcam.py
import torch
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib import cm
import io
import base64
from typing import Dict, List, Tuple, Optional
import json


class GradCAM:
    def __init__(self, model, device, target_layer_name: Optional[str] = None):
        """
        Initialize GradCAM
        
        Args:
            model: PyTorch model
            device: torch.device
            target_layer_name: Name of target layer (optional)
        """
        self.model = model
        self.device = device
        self.model.eval()

        self.activations = None
        self.gradients = None
        self.feature_maps = {}
        self.class_confidence = 0.0

        self.target_layer = self._find_target_layer(target_layer_name)
        self._register_hooks()
        
    # --------------------------------------------------
    def _find_target_layer(self, target_layer_name: Optional[str] = None):
        """
        Find target layer for GradCAM
        
        Args:
            target_layer_name: Name of target layer (if None, auto-select)
        """
        if target_layer_name:
            # Find layer by name
            for name, module in self.model.named_modules():
                if name == target_layer_name and isinstance(module, torch.nn.Conv2d):
                    return module
            
            print(f"Warning: Layer {target_layer_name} not found, auto-selecting...")
        
        # Auto-select a deep Conv2D layer
        conv_layers = [
            (name, module) for name, module in self.model.named_modules()
            if isinstance(module, torch.nn.Conv2d)
        ]

        if len(conv_layers) < 1:
            raise RuntimeError("No Conv2d layers found for Grad-CAM")

        # Try to find a layer before attention/pooling layers
        for i in range(len(conv_layers)-1, -1, -1):
            name, layer = conv_layers[i]
            if any(x in name.lower() for x in ['conv', 'features', 'block']):
                return layer

        return conv_layers[-1][1]

    # --------------------------------------------------
    def _register_hooks(self):
        """Register forward and backward hooks"""
        def forward_hook(_, __, output):
            self.activations = output.detach()

        def backward_hook(_, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)

    # --------------------------------------------------
    def generate(
        self, 
        input_tensor: torch.Tensor, 
        class_idx: int,
        calculate_severity: bool = True
    ) -> Tuple[np.ndarray, Dict]:
        """
        Generate GradCAM and additional metrics
        
        Args:
            input_tensor: Input tensor (batch_size=1)
            class_idx: Class index for GradCAM
            calculate_severity: Whether to calculate disease severity
            
        Returns:
            cam: GradCAM heatmap
            metrics: Dictionary containing various metrics
        """
        input_tensor = input_tensor.to(self.device)
        input_tensor.requires_grad_(True)

        self.model.zero_grad()
        output = self.model(input_tensor)
        
        # Store class confidence
        self.class_confidence = torch.softmax(output, dim=1)[0, class_idx].item()
        
        # Get score for backward pass
        score = output[:, class_idx]
        score.backward(retain_graph=True)

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture data")

        # Global average pooling
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)

        # Generate CAM
        cam = torch.sum(weights * self.activations, dim=1)
        cam = torch.relu(cam)
        cam = cam[0].cpu().numpy()

        # Normalize CAM
        cam = self._normalize_cam(cam)
        
        # Calculate metrics
        metrics = self._calculate_metrics(cam, calculate_severity)
        
        return cam, metrics

    # --------------------------------------------------
    def _normalize_cam(self, cam: np.ndarray) -> np.ndarray:
        """Normalize CAM to [0, 1]"""
        cam -= cam.min()
        cam_max = cam.max()
        if cam_max > 0:
            cam /= cam_max + 1e-8
        return cam

    # --------------------------------------------------
    def _calculate_metrics(self, cam: np.ndarray, calculate_severity: bool) -> Dict:
        """
        Calculate various metrics from CAM
        
        Args:
            cam: Normalized CAM
            calculate_severity: Whether to calculate disease severity
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            "class_confidence": round(self.class_confidence * 100, 2),
            "cam_min": float(cam.min()),
            "cam_max": float(cam.max()),
            "cam_mean": float(cam.mean()),
            "cam_std": float(cam.std()),
        }
        
        if calculate_severity:
            # Calculate disease severity based on CAM
            # This is a simplified example - adjust thresholds based on your use case
            high_attention = (cam > 0.7).sum() / cam.size
            medium_attention = ((cam > 0.3) & (cam <= 0.7)).sum() / cam.size
            
            # Severity scoring (0-100)
            severity_score = high_attention * 70 + medium_attention * 30
            severity_score = min(100, severity_score * 100)
            
            # Severity level
            if severity_score < 20:
                severity_level = "Low"
                severity_color = "green"
            elif severity_score < 50:
                severity_level = "Medium"
                severity_color = "orange"
            else:
                severity_level = "High"
                severity_color = "red"
            
            metrics.update({
                "disease_severity_score": round(severity_score, 2),
                "disease_severity_level": severity_level,
                "severity_color": severity_color,
                "high_attention_area": round(high_attention * 100, 2),
                "medium_attention_area": round(medium_attention * 100, 2),
                "affected_pixels_percentage": round((cam > 0.1).sum() / cam.size * 100, 2)
            })
        
        return metrics

    # --------------------------------------------------
    def generate_multiple_layers(
        self,
        input_tensor: torch.Tensor,
        class_idx: int,
        layer_names: List[str]
    ) -> Dict[str, Tuple[np.ndarray, Dict]]:
        """
        Generate GradCAM for multiple layers
        
        Args:
            input_tensor: Input tensor
            class_idx: Class index
            layer_names: List of layer names
            
        Returns:
            Dictionary mapping layer names to (cam, metrics)
        """
        results = {}
        
        for layer_name in layer_names:
            try:
                # Update target layer
                self.target_layer = self._find_target_layer(layer_name)
                self._register_hooks()
                
                # Generate CAM for this layer
                cam, metrics = self.generate(input_tensor, class_idx, calculate_severity=False)
                results[layer_name] = (cam, metrics)
                
            except Exception as e:
                print(f"Error processing layer {layer_name}: {e}")
                continue
        
        return results


# --------------------------------------------------
def generate_gradcam_output(
    model,
    device,
    image: Image.Image,
    input_tensor: torch.Tensor,
    class_idx: int,
    class_name: str = "",
    alpha: float = 0.4,
    generate_plots: bool = True
) -> Dict:
    """
    Generate complete GradCAM output for web display
    
    Args:
        model: PyTorch model
        device: torch.device
        image: Original PIL Image
        input_tensor: Preprocessed input tensor
        class_idx: Class index
        class_name: Name of the predicted class
        alpha: Overlay transparency
        generate_plots: Whether to generate additional plots
        
    Returns:
        Dictionary containing all outputs for web display
    """
    # Initialize GradCAM
    gradcam = GradCAM(model, device)
    
    # Generate CAM and metrics
    cam, metrics = gradcam.generate(input_tensor, class_idx, calculate_severity=True)
    
    # Convert PIL Image to numpy array
    image_rgb = image.convert("RGB")
    img_np = np.array(image_rgb)
    
    # Resize CAM to match original image
    cam_resized = cv2.resize(cam, (img_np.shape[1], img_np.shape[0]))
    
    # Generate heatmap
    heatmap = generate_heatmap(cam_resized)
    
    # Generate overlay
    overlay = generate_overlay(img_np, heatmap, alpha)
    
    # Generate all visualizations
    visualizations = {
        "original_image": image_to_base64(image_rgb),
        "heatmap": image_to_base64(Image.fromarray(heatmap)),
        "overlay": image_to_base64(Image.fromarray(overlay)),
    }
    
    # Generate additional plots if requested
    if generate_plots:
        visualizations.update(generate_additional_plots(cam, metrics))
    
    # Prepare complete output
    output = {
        "visualizations": visualizations,
        "metrics": metrics,
        "class_info": {
            "class_idx": class_idx,
            "class_name": class_name,
            "confidence": metrics["class_confidence"]
        },
        "cam_stats": {
            "shape": cam.shape,
            "min": float(cam.min()),
            "max": float(cam.max()),
            "mean": float(cam.mean())
        }
    }
    
    return output


# --------------------------------------------------
def generate_heatmap(cam: np.ndarray, colormap: str = "jet") -> np.ndarray:
    """
    Generate heatmap from CAM
    
    Args:
        cam: CAM array
        colormap: Matplotlib colormap name
        
    Returns:
        Heatmap as RGB array
    """
    # Normalize to 0-255
    cam_normalized = np.uint8(255 * cam)
    
    # Apply colormap
    colormap_func = plt.get_cmap(colormap)
    heatmap = colormap_func(cam_normalized)[:, :, :3]
    heatmap = np.uint8(255 * heatmap)
    
    # Convert RGB to BGR for OpenCV if needed
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR)
    
    return heatmap


# --------------------------------------------------
def generate_overlay(
    original_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4
) -> np.ndarray:
    """
    Overlay heatmap on original image
    
    Args:
        original_image: Original image as numpy array
        heatmap: Heatmap as numpy array
        alpha: Transparency factor
        
    Returns:
        Overlay image
    """
    # Ensure both images have same size
    if original_image.shape[:2] != heatmap.shape[:2]:
        heatmap = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
    
    # Ensure heatmap is RGB
    if len(heatmap.shape) == 2:
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_GRAY2RGB)
    
    # Convert heatmap to match original image format
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Create overlay
    overlay = cv2.addWeighted(original_image, 1 - alpha, heatmap, alpha, 0)
    
    return overlay


# --------------------------------------------------
def generate_additional_plots(cam: np.ndarray, metrics: Dict) -> Dict:
    """
    Generate additional plots for web display
    
    Args:
        cam: CAM array
        metrics: CAM metrics
        
    Returns:
        Dictionary of base64 encoded plots
    """
    plots = {}
    
    # 1. CAM intensity histogram
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    ax1.hist(cam.flatten(), bins=50, alpha=0.7, color='blue')
    ax1.set_xlabel('CAM Intensity')
    ax1.set_ylabel('Frequency')
    ax1.set_title('CAM Intensity Distribution')
    ax1.grid(True, alpha=0.3)
    plots["cam_histogram"] = fig_to_base64(fig1)
    plt.close(fig1)
    
    # 2. Severity indicators (if available)
    if "disease_severity_score" in metrics:
        fig2, ax2 = plt.subplots(figsize=(4, 4))
        
        severity_score = metrics["disease_severity_score"]
        
        # Create gauge chart
        angles = np.linspace(0, 180, 100)
        ax2.fill_betweenx(angles, 0, 1, where=(angles <= 60), color='green', alpha=0.3)
        ax2.fill_betweenx(angles, 0, 1, where=(angles > 60) & (angles <= 120), color='orange', alpha=0.3)
        ax2.fill_betweenx(angles, 0, 1, where=(angles > 120), color='red', alpha=0.3)
        
        # Add needle
        needle_angle = severity_score * 1.8  # Convert to 0-180 scale
        ax2.plot([0, np.cos(np.radians(needle_angle))], 
                [0, np.sin(np.radians(needle_angle))], 
                color='black', linewidth=2)
        
        ax2.set_xlim(-1.2, 1.2)
        ax2.set_ylim(0, 1)
        ax2.set_aspect('equal')
        ax2.axis('off')
        ax2.set_title(f'Severity: {metrics["disease_severity_level"]}\n({severity_score}/100)')
        
        plots["severity_gauge"] = fig_to_base64(fig2)
        plt.close(fig2)
    
    # 3. Attention area pie chart
    if "high_attention_area" in metrics:
        fig3, ax3 = plt.subplots(figsize=(4, 4))
        
        labels = ['High Attention', 'Medium Attention', 'Low Attention']
        sizes = [
            metrics["high_attention_area"],
            metrics["medium_attention_area"],
            100 - metrics["high_attention_area"] - metrics["medium_attention_area"]
        ]
        colors = ['#ff4444', '#ffbb33', '#00C851']
        
        ax3.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax3.axis('equal')
        ax3.set_title('Attention Area Distribution')
        
        plots["attention_pie_chart"] = fig_to_base64(fig3)
        plt.close(fig3)
    
    return plots


# --------------------------------------------------
def image_to_base64(image: Image.Image) -> str:
    """
    Convert PIL Image to base64 string
    
    Args:
        image: PIL Image
        
    Returns:
        Base64 encoded string
    """
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"


# --------------------------------------------------
def fig_to_base64(fig) -> str:
    """
    Convert matplotlib figure to base64 string
    
    Args:
        fig: matplotlib figure
        
    Returns:
        Base64 encoded string
    """
    buf = io.BytesIO()
    fig.savefig(buf, format='PNG', bbox_inches='tight', dpi=100)
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode()
    return f"data:image/png;base64,{img_str}"


# --------------------------------------------------
def save_gradcam_output(
    output: Dict,
    base_path: str,
    save_json: bool = True
):
    """
    Save GradCAM output to files
    
    Args:
        output: Output dictionary from generate_gradcam_output
        base_path: Base path for saving files
        save_json: Whether to save JSON data
    """
    import os
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(base_path), exist_ok=True)
    
    # Save visualizations
    for name, img_data in output["visualizations"].items():
        if name.endswith("_image") or name in ["heatmap", "overlay"]:
            # Decode base64 and save as image
            img_data = img_data.split(",")[1]  # Remove data URL prefix
            img_bytes = base64.b64decode(img_data)
            
            img_path = f"{base_path}_{name}.png"
            with open(img_path, "wb") as f:
                f.write(img_bytes)
    
    # Save metrics as JSON
    if save_json:
        json_path = f"{base_path}_metrics.json"
        with open(json_path, "w") as f:
            # Convert numpy types to Python types
            def convert_types(obj):
                if isinstance(obj, (np.integer, np.floating)):
                    return float(obj)
                return obj
            
            json.dump(output, f, indent=2, default=convert_types)
    
    print(f"Output saved with base path: {base_path}")


# --------------------------------------------------
def generate_web_output_html(output: Dict) -> str:
    """
    Generate HTML for displaying GradCAM results on web page
    
    Args:
        output: Output dictionary from generate_gradcam_output
        
    Returns:
        HTML string
    """
    html = f"""
    <div class="gradcam-results">
        <h2>GradCAM Analysis Results</h2>
        
        <div class="row">
            <div class="col-md-4">
                <h4>Original Image</h4>
                <img src="{output['visualizations']['original_image']}" class="img-fluid">
            </div>
            <div class="col-md-4">
                <h4>Heatmap</h4>
                <img src="{output['visualizations']['heatmap']}" class="img-fluid">
            </div>
            <div class="col-md-4">
                <h4>Overlay</h4>
                <img src="{output['visualizations']['overlay']}" class="img-fluid">
            </div>
        </div>
        
        <div class="row mt-4">
            <div class="col-md-6">
                <div class="card">
                    <div class="card-header">
                        <h5>Prediction Information</h5>
                    </div>
                    <div class="card-body">
                        <p><strong>Class:</strong> {output['class_info']['class_name']} (Index: {output['class_info']['class_idx']})</p>
                        <p><strong>Confidence:</strong> {output['class_info']['confidence']}%</p>
                    </div>
                </div>
            </div>
            
            <div class="col-md-6">
                <div class="card">
                    <div class="card-header">
                        <h5>Disease Severity Analysis</h5>
                    </div>
                    <div class="card-body">
    """
    
    # Add severity information if available
    metrics = output['metrics']
    if 'disease_severity_score' in metrics:
        severity_color = metrics.get('severity_color', 'black')
        html += f"""
                        <p><strong>Severity Score:</strong> <span style="color:{severity_color}; font-weight:bold">
                            {metrics['disease_severity_score']}/100 ({metrics['disease_severity_level']})
                        </span></p>
                        <p><strong>High Attention Area:</strong> {metrics['high_attention_area']}%</p>
                        <p><strong>Affected Pixels:</strong> {metrics['affected_pixels_percentage']}%</p>
        """
    
    html += """
                    </div>
                </div>
            </div>
        </div>
        
        <div class="row mt-4">
            <div class="col-md-12">
                <div class="card">
                    <div class="card-header">
                        <h5>CAM Statistics</h5>
                    </div>
                    <div class="card-body">
                        <table class="table table-sm">
                            <tr><td>Minimum Intensity</td><td>{:.4f}</td></tr>
                            <tr><td>Maximum Intensity</td><td>{:.4f}</td></tr>
                            <tr><td>Mean Intensity</td><td>{:.4f}</td></tr>
                            <tr><td>Standard Deviation</td><td>{:.4f}</td></tr>
                        </table>
                    </div>
                </div>
            </div>
        </div>
    """.format(
        metrics['cam_min'],
        metrics['cam_max'],
        metrics['cam_mean'],
        metrics['cam_std']
    )
    
    # Add plots if available
    if 'cam_histogram' in output['visualizations']:
        html += """
        <div class="row mt-4">
            <div class="col-md-4">
                <h5>CAM Intensity Distribution</h5>
                <img src="{}" class="img-fluid">
            </div>
        """.format(output['visualizations']['cam_histogram'])
        
        if 'severity_gauge' in output['visualizations']:
            html += """
            <div class="col-md-4">
                <h5>Severity Gauge</h5>
                <img src="{}" class="img-fluid">
            </div>
            """.format(output['visualizations']['severity_gauge'])
        
        if 'attention_pie_chart' in output['visualizations']:
            html += """
            <div class="col-md-4">
                <h5>Attention Area Distribution</h5>
                <img src="{}" class="img-fluid">
            </div>
            """.format(output['visualizations']['attention_pie_chart'])
        
        html += "</div>"
    
    html += "</div>"
    
    # --------------------------------------------------
def overlay_cam_on_image(image: Image.Image, cam: np.ndarray, alpha: float = 0.4) -> Tuple[Image.Image, np.ndarray]:
    """
    Overlay CAM on image (compatibility function for validator.py)
    
    Args:
        image: PIL Image
        cam: CAM array
        alpha: Transparency factor
        
    Returns:
        overlay_image: PIL Image with overlay
        cam_map: The CAM array used
    """
    image_rgb = image.convert("RGB")
    img_np = np.array(image_rgb)
    
    # Resize CAM to match original image
    cam_resized = cv2.resize(cam, (img_np.shape[1], img_np.shape[0]))
    
    # Generate heatmap
    heatmap = generate_heatmap(cam_resized)
    
    # Generate overlay
    overlay = generate_overlay(img_np, heatmap, alpha)
    
    return Image.fromarray(overlay), cam_resized
    
    
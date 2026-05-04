"""
Grad-CAM (Gradient-weighted Class Activation Mapping) implementation
For model interpretability and visualization
"""

import torch
import torch.nn.functional as F
import cv2
import numpy as np
from PIL import Image

class GradCAM:
    """
    Generate Grad-CAM heatmaps for CNN models
    """
    
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        """Hook to save forward pass activations"""
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        """Hook to save backward pass gradients"""
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_image, target_class=None):
        """
        Generate Class Activation Map
        
        Args:
            input_image: preprocessed image tensor
            target_class: specific class to visualize (None = predicted class)
        
        Returns:
            cam: numpy array of heatmap
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_image)
        
        if target_class is None:
            target_class = output.argmax(dim=1)
        
        # Backward pass
        self.model.zero_grad()
        output[0, target_class].backward()
        
        # Get gradients and activations
        gradients = self.gradients[0].cpu().numpy()
        activations = self.activations[0].cpu().numpy()
        
        # Calculate weights (global average pooling of gradients)
        weights = np.mean(gradients, axis=(1, 2))
        
        # Weighted combination of activation maps
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # Apply ReLU
        cam = np.maximum(cam, 0)
        
        # Normalize
        if cam.max() > 0:
            cam = cam / cam.max()
        
        return cam
    
    def overlay_heatmap(self, original_image, cam, alpha=0.5, colormap=cv2.COLORMAP_JET):
        """
        Overlay heatmap on original image
        
        Args:
            original_image: PIL Image or numpy array
            cam: Class Activation Map
            alpha: transparency of heatmap
            colormap: OpenCV colormap
        
        Returns:
            overlay: PIL Image with heatmap overlay
        """
        # Convert PIL to numpy if needed
        if isinstance(original_image, Image.Image):
            original_image = np.array(original_image)
        
        # Resize CAM to match image size
        h, w = original_image.shape[:2]
        cam_resized = cv2.resize(cam, (w, h))
        
        # Apply colormap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), colormap)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Overlay
        overlay = cv2.addWeighted(original_image, 1 - alpha, heatmap, alpha, 0)
        
        return Image.fromarray(overlay)

def generate_gradcam_for_xray(model, image_path, output_path, target_layer_name='features'):
    """
    High-level function to generate and save Grad-CAM for X-ray image
    
    Args:
        model: trained PyTorch model
        image_path: path to input X-ray image
        output_path: path to save heatmap overlay
        target_layer_name: name of layer to visualize
    
    Returns:
        success: boolean
    """
    try:
        from torchvision import transforms
        
        # Load and preprocess image
        original_img = Image.open(image_path).convert('RGB')
        
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        input_tensor = transform(original_img).unsqueeze(0)
        
        # Get target layer
        target_layer = None
        for name, module in model.named_modules():
            if target_layer_name in name:
                target_layer = module
                break
        
        if target_layer is None:
            print(f"Warning: Layer '{target_layer_name}' not found")
            return False
        
        # Generate Grad-CAM
        gradcam = GradCAM(model, target_layer)
        cam = gradcam.generate_cam(input_tensor)
        
        # Create overlay
        overlay = gradcam.overlay_heatmap(original_img.resize((224, 224)), cam)
        
        # Save
        overlay.save(output_path)
        return True
    
    except Exception as e:
        print(f"Error generating Grad-CAM: {e}")
        return False

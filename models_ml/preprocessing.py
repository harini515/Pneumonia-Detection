"""
Image preprocessing utilities for chest X-ray analysis
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance
import torch
from torchvision import transforms

class XRayPreprocessor:
    """
    Preprocessing pipeline for chest X-ray images
    """
    
    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size
        
    def resize_image(self, image):
        """Resize image to target size"""
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        return image.resize(self.target_size, Image.LANCZOS)
    
    def normalize_image(self, image):
        """Normalize pixel values"""
        img_array = np.array(image).astype(np.float32)
        img_array = img_array / 255.0
        return img_array
    
    def enhance_contrast(self, image):
        """Apply contrast enhancement using CLAHE"""
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image.astype('uint8'))
        
        # Convert to numpy for OpenCV processing
        img_np = np.array(image)
        
        # Apply CLAHE on grayscale
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        # Convert back to RGB
        enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(enhanced_rgb)
    
    def remove_noise(self, image):
        """Apply noise reduction"""
        img_np = np.array(image)
        denoised = cv2.fastNlMeansDenoisingColored(img_np, None, 10, 10, 7, 21)
        return Image.fromarray(denoised)
    
    def preprocess(self, image_path, apply_enhancement=True):
        """
        Complete preprocessing pipeline
        """
        # Load image
        image = Image.open(image_path).convert('RGB')
        
        # Resize
        image = self.resize_image(image)
        
        # Optional enhancements
        if apply_enhancement:
            image = self.enhance_contrast(image)
        
        return image
    
    def get_torch_transform(self, augment=False):
        """
        Get PyTorch transform for training/inference
        """
        if augment:
            return transforms.Compose([
                transforms.Resize(self.target_size),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            return transforms.Compose([
                transforms.Resize(self.target_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

# Utility functions
def validate_xray_image(image_path):
    """
    Validate if image is suitable for analysis
    Returns: (is_valid, message)
    """
    try:
        img = Image.open(image_path)
        
        # Check format
        if img.format not in ['JPEG', 'PNG']:
            return False, "Image must be JPEG or PNG format"
        
        # Check size
        if img.size[0] < 224 or img.size[1] < 224:
            return False, "Image resolution too low (minimum 224x224)"
        
        # Check if grayscale or RGB
        if img.mode not in ['RGB', 'L']:
            return False, "Image must be RGB or grayscale"
        
        return True, "Image is valid"
    
    except Exception as e:
        return False, f"Error validating image: {str(e)}"

def extract_lung_region(image_path):
    """
    Attempt to extract lung region using basic segmentation
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    # Apply Otsu's thresholding
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Find largest contour (assumed to be lungs)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Crop to lung region
        lung_region = img[y:y+h, x:x+w]
        return lung_region
    
    return img

"""
Generate synthetic dataset for testing (if real dataset not available)
"""

import os
from PIL import Image, ImageDraw, ImageFilter
import numpy as np
import random

def generate_synthetic_xray(output_path, has_pneumonia=False):
    """
    Generate a synthetic X-ray image for testing
    """
    # Create base image (grayscale chest X-ray simulation)
    img = Image.new('L', (512, 512), color=30)
    draw = ImageDraw.Draw(img)
    
    # Draw lung shapes
    # Left lung
    draw.ellipse([100, 150, 250, 450], fill=80, outline=120)
    # Right lung
    draw.ellipse([280, 150, 430, 450], fill=80, outline=120)
    
    if has_pneumonia:
        # Add cloudy patterns for pneumonia
        for _ in range(random.randint(3, 7)):
            x = random.randint(120, 400)
            y = random.randint(200, 400)
            size = random.randint(30, 80)
            draw.ellipse([x, y, x+size, y+size], fill=150)
    
    # Add noise
    img_array = np.array(img)
    noise = np.random.normal(0, 10, img_array.shape)
    img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_array)
    
    # Apply blur
    img = img.filter(ImageFilter.GaussianBlur(radius=1))
    
    # Convert to RGB
    img = img.convert('RGB')
    
    # Save
    img.save(output_path)

def create_sample_dataset(base_dir='models_ml/datasets', num_samples=100):
    """
    Create a sample dataset structure
    """
    splits = ['train', 'val', 'test']
    categories = ['NORMAL', 'PNEUMONIA']
    
    for split in splits:
        for category in categories:
            dir_path = os.path.join(base_dir, split, category)
            os.makedirs(dir_path, exist_ok=True)
            
            # Determine number of samples for this split
            if split == 'train':
                n = int(num_samples * 0.7)
            elif split == 'val':
                n = int(num_samples * 0.15)
            else:
                n = int(num_samples * 0.15)
            
            # Generate images
            has_pneumonia = (category == 'PNEUMONIA')
            for i in range(n):
                filename = f'{category.lower()}_{i:04d}.png'
                filepath = os.path.join(dir_path, filename)
                generate_synthetic_xray(filepath, has_pneumonia)
    
    print(f"✓ Sample dataset created at {base_dir}")
    print(f"  - Train: {int(num_samples * 0.7)} samples per class")
    print(f"  - Val: {int(num_samples * 0.15)} samples per class")
    print(f"  - Test: {int(num_samples * 0.15)} samples per class")

if __name__ == '__main__':
    create_sample_dataset(num_samples=100)

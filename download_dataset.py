"""
Script to download Kaggle Chest X-ray dataset
Requirements: pip install kaggle
"""

import os
import zipfile

print("Downloading Chest X-ray Pneumonia Dataset...")
print("Make sure you have ~/.kaggle/kaggle.json configured")

# Download from Kaggle
os.system('kaggle datasets download -d paultimothymooney/chest-xray-pneumonia')

# Extract
print("Extracting dataset...")
with zipfile.ZipFile('chest-xray-pneumonia.zip', 'r') as zip_ref:
    zip_ref.extractall('models_ml/datasets/')

print("✓ Dataset downloaded and extracted to models_ml/datasets/")
print("\nDataset structure:")
print("models_ml/datasets/chest_xray/train/NORMAL/")
print("models_ml/datasets/chest_xray/train/PNEUMONIA/")
print("models_ml/datasets/chest_xray/test/NORMAL/")
print("models_ml/datasets/chest_xray/test/PNEUMONIA/")
print("models_ml/datasets/chest_xray/val/NORMAL/")
print("models_ml/datasets/chest_xray/val/PNEUMONIA/")

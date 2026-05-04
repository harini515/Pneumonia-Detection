"""
Enhanced Training Script for Pneumonia Detection
Includes class balancing, proper validation, and better hyperparameters
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler, Dataset
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import json
from datetime import datetime
from pathlib import Path

# Add models_ml to path
sys.path.insert(0, os.path.dirname(__file__))
from model_architecture import SimplePneumoniaModel


class ChestXrayDataset(Dataset):
    """Dataset for chest X-ray images with augmentation"""
    
    def __init__(self, data_dir, transform=None, task='binary'):
        self.data_dir = data_dir
        self.transform = transform
        self.task = task
        self.samples = []
        self.class_to_idx = {}
        
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Dataset directory not found: {os.path.abspath(data_dir)}")
        
        # Binary classification: NORMAL vs PNEUMONIA
        classes = ['NORMAL', 'PNEUMONIA']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
        
        for cls in classes:
            cls_dir = os.path.join(data_dir, cls)
            if os.path.exists(cls_dir):
                for img_name in os.listdir(cls_dir):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        self.samples.append((
                            os.path.join(cls_dir, img_name),
                            self.class_to_idx[cls]
                        ))
        
        if len(self.samples) == 0:
            raise ValueError(f"No images found in {data_dir}")
        
        print(f"✓ Loaded {len(self.samples)} images from {data_dir}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return a blank image if loading fails
            image = Image.new('RGB', (224, 224), color=(128, 128, 128))
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_class_weights(dataset):
    """Calculate class weights for imbalanced dataset"""
    class_counts = np.zeros(2)  # Binary classification
    
    for _, label in dataset.samples:
        class_counts[label] += 1
    
    # Weight inversely proportional to class frequency
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * 2  # Normalize
    
    return torch.FloatTensor(class_weights)


def get_sample_weights(dataset):
    """Calculate per-sample weights for WeightedRandomSampler"""
    class_counts = np.zeros(2)  # Binary classification
    
    for _, label in dataset.samples:
        class_counts[label] += 1
    
    # Weight inversely proportional to class frequency
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * 2  # Normalize
    
    # Create weights for each sample
    sample_weights = []
    for _, label in dataset.samples:
        sample_weights.append(class_weights[label])
    
    return torch.FloatTensor(sample_weights)


def setup_transforms():
    """Setup data augmentation and preprocessing"""
    
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    val_test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    return train_transform, val_test_transform


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    progress_bar = tqdm(train_loader, desc='Training')
    for images, labels in progress_bar:
        images, labels = images.to(device), labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Metrics
        total_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / len(train_loader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    
    return avg_loss, accuracy, f1


def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        progress_bar = tqdm(val_loader, desc='Validating')
        for images, labels in progress_bar:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / len(val_loader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    
    return avg_loss, accuracy, f1, all_labels, all_preds


def train_model(config=None):
    """Main training function"""
    
    # Default configuration
    if config is None:
        config = {
            'train_dir': 'datasets/train',
            'val_dir': 'datasets/val',
            'test_dir': 'datasets/test',
            'model_save_dir': 'models_ml/saved_models',
            'logs_dir': 'models_ml/logs',
            'batch_size': 32,
            'num_epochs': 100,
            'learning_rate': 1e-3,
            'weight_decay': 1e-5,
            'num_classes': 2,
        }
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"TRAINING CONFIGURATION")
    print(f"{'='*60}")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    # Create directories
    os.makedirs(config['model_save_dir'], exist_ok=True)
    os.makedirs(config['logs_dir'], exist_ok=True)
    
    # Setup transforms
    print("\nSetting up data augmentation...")
    train_transform, val_test_transform = setup_transforms()
    
    # Load datasets
    print("\nLoading datasets...")
    train_dataset = ChestXrayDataset(config['train_dir'], transform=train_transform)
    val_dataset = ChestXrayDataset(config['val_dir'], transform=val_test_transform)
    
    print(f"\nDataset sizes:")
    print(f"  Train: {len(train_dataset)} images")
    print(f"  Val: {len(val_dataset)} images")
    
    # Class balancing with WeightedRandomSampler
    print("\nApplying class balancing...")
    sample_weights = get_sample_weights(train_dataset)
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        sampler=sampler,
        num_workers=2,
        pin_memory=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=2,
        pin_memory=False
    )
    
    # Model
    print("\nInitializing model...")
    model = SimplePneumoniaModel(num_classes=config['num_classes']).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss function with class weights
    class_weights_tensor = get_class_weights(train_dataset).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    
    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5
    )
    
    # Training loop
    print(f"\n{'='*60}")
    print(f"STARTING TRAINING")
    print(f"{'='*60}\n")
    
    best_val_f1 = 0
    patience_counter = 0
    max_patience = 15
    
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': [],
        'train_f1': [], 'val_f1': []
    }
    
    for epoch in range(config['num_epochs']):
        print(f"\nEpoch {epoch+1}/{config['num_epochs']}")
        print("-" * 60)
        
        # Training
        train_loss, train_acc, train_f1 = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # Validation
        val_loss, val_acc, val_f1, val_labels, val_preds = validate(
            model, val_loader, criterion, device
        )
        
        # Update scheduler
        scheduler.step(val_loss)
        
        # Record metrics
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['train_f1'].append(train_f1)
        history['val_f1'].append(val_f1)
        
        # Print metrics
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Train F1: {train_f1:.4f}")
        print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f} | Val F1:   {val_f1:.4f}")
        
        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            
            model_path = os.path.join(config['model_save_dir'], 'best_model.pth')
            torch.save(model.state_dict(), model_path)
            print(f"✓ Best model saved (F1: {val_f1:.4f})")
            
            # Print confusion matrix for best model
            cm = confusion_matrix(val_labels, val_preds)
            print(f"\nConfusion Matrix:")
            print(f"  Normal:    TP={cm[0,0]}, FP={cm[1,0]}")
            print(f"  Pneumonia: FN={cm[0,1]}, TN={cm[1,1]}")
        else:
            patience_counter += 1
            if patience_counter >= max_patience:
                print(f"\n⚠ Early stopping (no improvement for {max_patience} epochs)")
                break
    
    # Save training history
    history_path = os.path.join(config['logs_dir'], 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=4)
    
    print(f"\n{'='*60}")
    print(f"TRAINING COMPLETED")
    print(f"{'='*60}")
    print(f"Best model saved to: {model_path}")
    print(f"Training history saved to: {history_path}")
    
    return model, history


if __name__ == '__main__':
    # Run training with default config
    model, history = train_model()
    print("\n✅ Training finished successfully!")

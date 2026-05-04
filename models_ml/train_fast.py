"""
Fast Training Script for Pneumonia Detection
Optimized for speed with reduced batch operations and simpler model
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
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import json
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from model_architecture import SimplePneumoniaModel


class ChestXrayDataset(Dataset):
    """Fast dataset with minimal augmentation"""
    
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.samples = []
        
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Dataset directory not found: {os.path.abspath(data_dir)}")
        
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
        except:
            image = Image.new('RGB', (224, 224), color=(128, 128, 128))
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_class_weights(dataset):
    """Calculate class weights"""
    class_counts = np.zeros(2)
    for _, label in dataset.samples:
        class_counts[label] += 1
    
    class_weights = 1.0 / (class_counts + 1e-6)
    class_weights = class_weights / class_weights.sum() * 2
    return torch.FloatTensor(class_weights)


def train_fast(config=None):
    """Fast training for CPU"""
    
    if config is None:
        config = {
            'train_dir': 'datasets/train',
            'val_dir': 'datasets/val',
            'model_save_dir': 'models_ml/saved_models',
            'logs_dir': 'models_ml/logs',
            'batch_size': 16,  # Smaller for speed
            'num_epochs': 50,  # Fewer epochs
            'learning_rate': 5e-3,  # Higher LR for faster convergence
            'num_classes': 2,
        }
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"FAST TRAINING (Optimized for {device})")
    print(f"{'='*60}")
    
    os.makedirs(config['model_save_dir'], exist_ok=True)
    os.makedirs(config['logs_dir'], exist_ok=True)
    
    # Minimal augmentation for speed
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    print("\nLoading datasets...")
    train_dataset = ChestXrayDataset(config['train_dir'], transform=train_transform)
    val_dataset = ChestXrayDataset(config['val_dir'], transform=val_transform)
    
    # Class balancing
    class_weights = get_class_weights(train_dataset)
    sample_weights = []
    for _, label in train_dataset.samples:
        sample_weights.append(class_weights[label].item())
    
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    # Data loaders - num_workers=0 for CPU speed
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        sampler=sampler,
        num_workers=0,  # Critical: 0 for CPU
        pin_memory=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=0,  # Critical: 0 for CPU
        pin_memory=False
    )
    
    print(f"\nInitializing model...")
    model = SimplePneumoniaModel(num_classes=config['num_classes']).to(device)
    print(f"✓ Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    print(f"\n{'='*60}")
    print(f"STARTING FAST TRAINING")
    print(f"{'='*60}\n")
    
    best_f1 = 0
    patience = 0
    max_patience = 10
    
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': [],
        'train_f1': [], 'val_f1': []
    }
    
    for epoch in range(config['num_epochs']):
        print(f"\nEpoch {epoch+1}/{config['num_epochs']}")
        print("-" * 60)
        
        # Train
        model.train()
        train_loss = 0
        all_preds = []
        all_labels = []
        
        for images, labels in tqdm(train_loader, desc='Training', leave=False):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        
        train_loss /= len(train_loader)
        train_acc = accuracy_score(all_labels, all_preds)
        train_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
        
        # Validate
        model.eval()
        val_loss = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc='Validating', leave=False):
                images, labels = images.to(device), labels.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        val_loss /= len(val_loader)
        val_acc = accuracy_score(all_labels, all_preds)
        val_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
        
        scheduler.step()
        
        # Record
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['train_f1'].append(train_f1)
        history['val_f1'].append(val_f1)
        
        print(f"Train: Loss={train_loss:.4f} Acc={train_acc:.4f} F1={train_f1:.4f}")
        print(f"Val:   Loss={val_loss:.4f} Acc={val_acc:.4f} F1={val_f1:.4f}")
        
        # Save best
        if val_f1 > best_f1:
            best_f1 = val_f1
            patience = 0
            
            model_path = os.path.join(config['model_save_dir'], 'best_model.pth')
            torch.save(model.state_dict(), model_path)
            print(f"✓ Best model saved (F1: {val_f1:.4f})")
            
            cm = confusion_matrix(all_labels, all_preds)
            print(f"Confusion Matrix: TP={cm[0,0]} FN={cm[0,1]} FP={cm[1,0]} TN={cm[1,1]}")
        else:
            patience += 1
            if patience >= max_patience:
                print(f"\n⚠ Early stopping (no improvement for {max_patience} epochs)")
                break
    
    # Save history
    history_path = os.path.join(config['logs_dir'], 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=4)
    
    print(f"\n{'='*60}")
    print(f"TRAINING COMPLETED")
    print(f"{'='*60}")
    print(f"✓ Best model: {model_path}")
    print(f"✓ History: {history_path}\n")
    
    return model, history


if __name__ == '__main__':
    model, history = train_fast()

"""
Ultra-Fast Training Script - Minimal Model for Quick Testing
Optimized for fastest training on CPU
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score
import json

sys.path.insert(0, os.path.dirname(__file__))


class TinyModel(nn.Module):
    """Ultra-small CNN for fast training"""
    def __init__(self, num_classes=2):
        super(TinyModel, self).__init__()
        
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


class FastDataset(Dataset):
    """Ultra-fast dataset - no augmentation cache"""
    
    def __init__(self, data_dir, target_size=128):
        self.target_size = target_size
        self.samples = []
        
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
        
        print(f"✓ Loaded {len(self.samples)} images from {data_dir}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            image = Image.open(img_path).convert('RGB')
            image = image.resize((self.target_size, self.target_size), Image.BILINEAR)
        except:
            image = Image.new('RGB', (self.target_size, self.target_size), color=(128, 128, 128))
        
        img_array = np.array(image, dtype=np.float32) / 255.0
        # Simple normalization
        img_array = (img_array - 0.5) / 0.5
        img_tensor = torch.from_numpy(img_array.transpose(2, 0, 1))
        
        return img_tensor, label


def ultra_fast_train(config=None):
    """Ultra-fast training"""
    
    if config is None:
        config = {
            'train_dir': 'datasets/train',
            'val_dir': 'datasets/val',
            'model_save_dir': 'models_ml/saved_models',
            'logs_dir': 'models_ml/logs',
            'batch_size': 32,
            'num_epochs': 20,
            'learning_rate': 0.01,
            'image_size': 128,
        }
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"ULTRA-FAST TRAINING (128x128, TinyModel)")
    print(f"Device: {device} | Batch: {config['batch_size']} | Epochs: {config['num_epochs']}")
    print(f"{'='*60}\n")
    
    os.makedirs(config['model_save_dir'], exist_ok=True)
    os.makedirs(config['logs_dir'], exist_ok=True)
    
    print("Loading datasets...")
    train_dataset = FastDataset(config['train_dir'], config['image_size'])
    val_dataset = FastDataset(config['val_dir'], config['image_size'])
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=0,
        drop_last=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=0,
        drop_last=False
    )
    
    print(f"\nInitializing TinyModel...")
    model = TinyModel(num_classes=2).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ Total parameters: {total_params:,}")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=config['learning_rate'], momentum=0.9)
    
    print(f"\n{'='*60}")
    print(f"TRAINING STARTED")
    print(f"{'='*60}\n")
    
    best_f1 = 0
    patience = 0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': [], 'train_f1': [], 'val_f1': []}
    
    for epoch in range(config['num_epochs']):
        # Train
        model.train()
        train_loss = 0
        all_preds, all_labels = [], []
        
        for images, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{config["num_epochs"]} [Train]', leave=False):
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
        all_preds, all_labels = [], []
        
        with torch.no_grad():
            for images, labels in val_loader:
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
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['train_f1'].append(train_f1)
        history['val_f1'].append(val_f1)
        
        print(f"Epoch {epoch+1:2d} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} F1: {train_f1:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f}")
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            patience = 0
            model_path = os.path.join(config['model_save_dir'], 'best_model.pth')
            torch.save(model.state_dict(), model_path)
            print(f"           ✓ Best model saved!")
        else:
            patience += 1
            if patience >= 5:
                print(f"\n⚠ Early stopping at epoch {epoch+1}")
                break
    
    history_path = os.path.join(config['logs_dir'], 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f)
    
    print(f"\n{'='*60}")
    print(f"✓ Training complete!")
    print(f"✓ Best model: {model_path}")
    print(f"✓ Best F1: {best_f1:.4f}")
    print(f"{'='*60}\n")
    
    return model


if __name__ == '__main__':
    model = ultra_fast_train()

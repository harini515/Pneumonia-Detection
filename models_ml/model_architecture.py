"""
Model architectures for pneumonia detection
"""

import torch
import torch.nn as nn
from torchvision import models


class SimplePneumoniaModel(nn.Module):
    """
    Simple CNN for pneumonia detection
    """
    def __init__(self, num_classes=3):
        super(SimplePneumoniaModel, self).__init__()
        
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 4
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


class ResNetPneumoniaModel(nn.Module):
    """
    ResNet-based model with pretrained weights
    """
    def __init__(self, num_classes=3, pretrained=True):
        super(ResNetPneumoniaModel, self).__init__()
        
        # Load pretrained ResNet18
        self.resnet = models.resnet18(pretrained=pretrained)
        
        # Replace final layer
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.resnet(x)


class HybridPneumoniaModel(SimplePneumoniaModel):
    """
    Alias for SimplePneumoniaModel for backward compatibility
    """
    pass


# Model factory
def get_model(model_name='simple', num_classes=3, pretrained=True):
    """
    Get model by name
    
    Args:
        model_name: 'simple', 'resnet', or 'hybrid'
        num_classes: Number of output classes
        pretrained: Use pretrained weights (for ResNet)
    
    Returns:
        Model instance
    """
    models_dict = {
        'simple': SimplePneumoniaModel,
        'resnet': ResNetPneumoniaModel,
        'hybrid': HybridPneumoniaModel
    }
    
    if model_name not in models_dict:
        raise ValueError(f"Model '{model_name}' not found. Available: {list(models_dict.keys())}")
    
    model_class = models_dict[model_name]
    
    if model_name == 'resnet':
        return model_class(num_classes=num_classes, pretrained=pretrained)
    else:
        return model_class(num_classes=num_classes)


if __name__ == '__main__':
    # Test models
    print("Testing SimplePneumoniaModel...")
    model1 = SimplePneumoniaModel(num_classes=3)
    x = torch.randn(1, 3, 224, 224)
    output1 = model1(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output1.shape}")
    print(f"Parameters: {sum(p.numel() for p in model1.parameters()):,}")
    
    print("\nTesting ResNetPneumoniaModel...")
    model2 = ResNetPneumoniaModel(num_classes=3, pretrained=False)
    output2 = model2(x)
    print(f"Output shape: {output2.shape}")
    print(f"Parameters: {sum(p.numel() for p in model2.parameters()):,}")
    
    print("\n✅ All models working!")

"""
Model evaluation and metrics calculation
"""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns

class ModelEvaluator:
    """
    Comprehensive model evaluation
    """
    
    def __init__(self, model, test_loader, device='cpu'):
        self.model = model
        self.test_loader = test_loader
        self.device = device
        self.predictions = []
        self.true_labels = []
        self.probabilities = []
    
    def evaluate(self):
        """
        Run evaluation on test set
        """
        self.model.eval()
        
        with torch.no_grad():
            for images, labels in self.test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)
                
                self.predictions.extend(preds.cpu().numpy())
                self.true_labels.extend(labels.cpu().numpy())
                self.probabilities.extend(probs.cpu().numpy())
        
        return self.calculate_metrics()
    
    def calculate_metrics(self):
        """
        Calculate all evaluation metrics
        """
        metrics = {
            'accuracy': accuracy_score(self.true_labels, self.predictions),
            'precision': precision_score(self.true_labels, self.predictions, average='weighted'),
            'recall': recall_score(self.true_labels, self.predictions, average='weighted'),
            'f1_score': f1_score(self.true_labels, self.predictions, average='weighted'),
        }
        
        # AUC-ROC for binary classification
        if len(np.unique(self.true_labels)) == 2:
            probs_positive = [p[1] for p in self.probabilities]
            metrics['auc_roc'] = roc_auc_score(self.true_labels, probs_positive)
        
        return metrics
    
    def plot_confusion_matrix(self, save_path='confusion_matrix.png'):
        """
        Plot and save confusion matrix
        """
        cm = confusion_matrix(self.true_labels, self.predictions)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Normal', 'Pneumonia'],
                   yticklabels=['Normal', 'Pneumonia'])
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.title('Confusion Matrix')
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
    
    def plot_roc_curve(self, save_path='roc_curve.png'):
        """
        Plot ROC curve for binary classification
        """
        if len(np.unique(self.true_labels)) == 2:
            probs_positive = [p[1] for p in self.probabilities]
            fpr, tpr, _ = roc_curve(self.true_labels, probs_positive)
            auc = roc_auc_score(self.true_labels, probs_positive)
            
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.3f})')
            plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curve')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(save_path)
            plt.close()
    
    def print_classification_report(self):
        """
        Print detailed classification report
        """
        print("\n" + "="*60)
        print("CLASSIFICATION REPORT")
        print("="*60)
        print(classification_report(
            self.true_labels, 
            self.predictions,
            target_names=['Normal', 'Pneumonia']
        ))
    
    def get_per_class_accuracy(self):
        """
        Calculate accuracy for each class
        """
        cm = confusion_matrix(self.true_labels, self.predictions)
        per_class_acc = cm.diagonal() / cm.sum(axis=1)
        
        return {
            'Normal': per_class_acc[0],
            'Pneumonia': per_class_acc[1]
        }

# Standalone evaluation function
def evaluate_model(model_path, test_loader, device='cpu'):
    """
    Load model and evaluate
    """
    from models_ml.model_architecture import SimplePneumoniaModel
    
    model = SimplePneumoniaModel(num_classes=2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    
    evaluator = ModelEvaluator(model, test_loader, device)
    metrics = evaluator.evaluate()
    
    print("\n" + "="*60)
    print("EVALUATION METRICS")
    print("="*60)
    for key, value in metrics.items():
        print(f"{key.upper()}: {value:.4f}")
    
    evaluator.plot_confusion_matrix()
    evaluator.plot_roc_curve()
    evaluator.print_classification_report()
    
    return metrics

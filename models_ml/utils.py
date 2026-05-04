    """
    Utility functions for ML operations
    """

    import torch
    import os
    from datetime import datetime

    def save_checkpoint(model, optimizer, epoch, loss, filepath):
        """
        Save training checkpoint
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        torch.save(checkpoint, filepath)
        print(f"✓ Checkpoint saved: {filepath}")

    def load_checkpoint(filepath, model, optimizer=None):
        """
        Load training checkpoint
        """
        if not os.path.exists(filepath):
            print(f"✗ Checkpoint not found: {filepath}")
            return None
        
        checkpoint = torch.load(filepath)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        print(f"✓ Checkpoint loaded from epoch {checkpoint['epoch']}")
        return checkpoint

    def count_parameters(model):
        """
        Count trainable parameters in model
        """
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"Total parameters: {total:,}")
        print(f"Trainable parameters: {trainable:,}")
        
        return total, trainable

    def set_seed(seed=42):
        """
        Set random seed for reproducibility
        """
        import random
        import numpy as np
        
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

from django.db import models
from django.contrib.auth.models import User

class Dataset(models.Model):
    """Dataset management for training"""
    name = models.CharField(max_length=200)
    description = models.TextField(blank=True)
    version = models.CharField(max_length=50)
    total_images = models.IntegerField(default=0)
    normal_count = models.IntegerField(default=0)
    pneumonia_count = models.IntegerField(default=0)
    uploaded_by = models.ForeignKey(User, on_delete=models.SET_NULL, null=True)
    file_path = models.CharField(max_length=500, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        ordering = ['-created_at']
    
    def __str__(self):
        return f"{self.name} v{self.version}"

class ModelConfiguration(models.Model):
    """Model training configuration"""
    ARCHITECTURE_CHOICES = [
        ('simple', 'Simple CNN'),
        ('resnet', 'ResNet-18'),
        ('hybrid', 'Hybrid CNN+ViT'),
    ]
    
    name = models.CharField(max_length=200)
    architecture = models.CharField(max_length=50, choices=ARCHITECTURE_CHOICES)
    learning_rate = models.FloatField(default=0.001)
    batch_size = models.IntegerField(default=32)
    epochs = models.IntegerField(default=20)
    use_augmentation = models.BooleanField(default=True)
    is_active = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return f"{self.name} ({self.architecture})"

class TrainingLog(models.Model):
    """Training execution logs"""
    STATUS_CHOICES = [
        ('pending', 'Pending'),
        ('running', 'Running'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
    ]
    
    model_config = models.ForeignKey(ModelConfiguration, on_delete=models.CASCADE)
    dataset = models.ForeignKey(Dataset, on_delete=models.SET_NULL, null=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pending')
    
    # Metrics
    final_accuracy = models.FloatField(null=True, blank=True)
    final_f1_score = models.FloatField(null=True, blank=True)
    final_loss = models.FloatField(null=True, blank=True)
    
    # Timing
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    
    # Logs
    log_content = models.TextField(blank=True)
    error_message = models.TextField(blank=True)
    
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        ordering = ['-created_at']
    
    def __str__(self):
        return f"Training {self.id} - {self.status}"

class SystemLog(models.Model):
    """System activity logs"""
    LEVEL_CHOICES = [
        ('info', 'Info'),
        ('warning', 'Warning'),
        ('error', 'Error'),
        ('critical', 'Critical'),
    ]
    
    level = models.CharField(max_length=20, choices=LEVEL_CHOICES)
    message = models.TextField()
    user = models.ForeignKey(User, on_delete=models.SET_NULL, null=True, blank=True)
    ip_address = models.GenericIPAddressField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        ordering = ['-created_at']
    
    def __str__(self):
        return f"{self.level.upper()}: {self.message[:50]}"

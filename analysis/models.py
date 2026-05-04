from django.db import models
from django.contrib.auth.models import User

class Prediction(models.Model):
    STATUS_CHOICES = [
        ('normal', 'Normal'),
        ('pneumonia', 'Pneumonia'),
    ]
    
    TYPE_CHOICES = [
        ('normal', 'Normal'),
        ('bacterial', 'Bacterial Pneumonia'),
        ('viral', 'Viral Pneumonia'),
    ]
    
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    image = models.ImageField(upload_to='xrays/')
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pneumonia')
    pneu_type = models.CharField(max_length=20, choices=TYPE_CHOICES, default='bacterial')
    confidence = models.FloatField(default=0.0)
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        ordering = ['-created_at']
    
    def __str__(self):
        return f"{self.user.username} - {self.status} - {self.created_at}"

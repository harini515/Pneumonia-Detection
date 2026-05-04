"""
Django signals for analysis app
"""

from django.db.models.signals import post_save
from django.dispatch import receiver
from .models import Prediction
from admin_panel.models import SystemLog

@receiver(post_save, sender=Prediction)
def log_prediction(sender, instance, created, **kwargs):
    """
    Log when a new prediction is created
    """
    if created:
        SystemLog.objects.create(
            level='info',
            message=f'New prediction created by {instance.user.username}: {instance.status}',
            user=instance.user
        )

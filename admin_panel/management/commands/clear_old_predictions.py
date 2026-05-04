"""
Custom management command to clear old predictions
Usage: python manage.py clear_old_predictions --days 30
"""

from django.core.management.base import BaseCommand
from django.utils import timezone
from datetime import timedelta
from analysis.models import Prediction

class Command(BaseCommand):
    help = 'Clear predictions older than specified days'
    
    def add_arguments(self, parser):
        parser.add_argument(
            '--days',
            type=int,
            default=90,
            help='Delete predictions older than this many days'
        )
    
    def handle(self, *args, **options):
        days = options['days']
        cutoff_date = timezone.now() - timedelta(days=days)
        
        old_predictions = Prediction.objects.filter(created_at__lt=cutoff_date)
        count = old_predictions.count()
        
        if count > 0:
            old_predictions.delete()
            self.stdout.write(
                self.style.SUCCESS(f'Successfully deleted {count} old predictions')
            )
        else:
            self.stdout.write(
                self.style.WARNING('No old predictions to delete')
            )

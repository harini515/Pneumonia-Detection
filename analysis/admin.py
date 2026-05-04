from django.contrib import admin
from .models import Prediction

@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ['user', 'status', 'pneu_type', 'confidence', 'created_at']
    list_filter = ['status', 'pneu_type', 'created_at']
    search_fields = ['user__username']
    readonly_fields = ['created_at']
    
    def has_add_permission(self, request):
        return False  # Predictions are created through upload, not admin

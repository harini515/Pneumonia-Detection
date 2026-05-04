from django.contrib import admin
from .models import Dataset, ModelConfiguration, TrainingLog, SystemLog

@admin.register(Dataset)
class DatasetAdmin(admin.ModelAdmin):
    list_display = ['name', 'version', 'total_images', 'uploaded_by', 'created_at']
    list_filter = ['created_at']
    search_fields = ['name', 'version']

@admin.register(ModelConfiguration)
class ModelConfigurationAdmin(admin.ModelAdmin):
    list_display = ['name', 'architecture', 'learning_rate', 'batch_size', 'epochs', 'is_active']
    list_filter = ['architecture', 'is_active']

@admin.register(TrainingLog)
class TrainingLogAdmin(admin.ModelAdmin):
    list_display = ['id', 'model_config', 'status', 'final_accuracy', 'completed_at']
    list_filter = ['status', 'completed_at']
    readonly_fields = ['started_at', 'completed_at']

@admin.register(SystemLog)
class SystemLogAdmin(admin.ModelAdmin):
    list_display = ['level', 'message', 'user', 'created_at']
    list_filter = ['level', 'created_at']
    readonly_fields = ['created_at']

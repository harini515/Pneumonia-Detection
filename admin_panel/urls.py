from django.urls import path
from . import views

urlpatterns = [
    path('', views.admin_dashboard, name='admin_dashboard'),
    path('users/', views.user_management, name='user_management'),
    path('datasets/', views.dataset_management, name='dataset_management'),
    path('config/', views.model_configuration, name='model_configuration'),
    path('training/', views.training_logs, name='training_logs'),
    path('logs/', views.system_logs, name='system_logs'),
    path('performance/', views.performance_metrics, name='performance_metrics'),
]

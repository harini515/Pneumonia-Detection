from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required, user_passes_test
from django.contrib.auth.models import User
from django.contrib import messages
from django.http import JsonResponse
from django.db.models import Count, Q
from django.utils import timezone

from .models import Dataset, ModelConfiguration, TrainingLog, SystemLog
from analysis.models import Prediction
from users.models import UserProfile

def is_admin(user):
    """Check if user is admin"""
    return user.is_staff or (hasattr(user, 'userprofile') and user.userprofile.role == 'admin')

@login_required
@user_passes_test(is_admin)
def admin_dashboard(request):
    """Admin dashboard with statistics"""
    
    # User statistics
    total_users = User.objects.count()
    users_by_role = UserProfile.objects.values('role').annotate(count=Count('id'))
    
    # Prediction statistics
    total_predictions = Prediction.objects.count()
    pneumonia_cases = Prediction.objects.filter(status='pneumonia').count()
    normal_cases = Prediction.objects.filter(status='normal').count()
    
    # Recent predictions
    recent_predictions = Prediction.objects.select_related('user').order_by('-created_at')[:10]
    
    # Training logs
    recent_trainings = TrainingLog.objects.select_related('model_config').order_by('-created_at')[:5]
    
    # System logs
    recent_logs = SystemLog.objects.order_by('-created_at')[:10]
    
    context = {
        'total_users': total_users,
        'users_by_role': users_by_role,
        'total_predictions': total_predictions,
        'pneumonia_cases': pneumonia_cases,
        'normal_cases': normal_cases,
        'recent_predictions': recent_predictions,
        'recent_trainings': recent_trainings,
        'recent_logs': recent_logs,
    }
    
    return render(request, 'admin_panel/dashboard.html', context)

@login_required
@user_passes_test(is_admin)
def user_management(request):
    """User management interface"""
    users = User.objects.select_related('userprofile').all()
    
    if request.method == 'POST':
        action = request.POST.get('action')
        user_id = request.POST.get('user_id')
        
        if action == 'deactivate':
            user = get_object_or_404(User, id=user_id)
            user.is_active = False
            user.save()
            messages.success(request, f'User {user.username} deactivated')
            
        elif action == 'activate':
            user = get_object_or_404(User, id=user_id)
            user.is_active = True
            user.save()
            messages.success(request, f'User {user.username} activated')
        
        return redirect('user_management')
    
    return render(request, 'admin_panel/user_management.html', {'users': users})

@login_required
@user_passes_test(is_admin)
def dataset_management(request):
    """Dataset management interface"""
    datasets = Dataset.objects.all()
    
    if request.method == 'POST':
        # Create new dataset record
        Dataset.objects.create(
            name=request.POST.get('name'),
            description=request.POST.get('description'),
            version=request.POST.get('version'),
            uploaded_by=request.user
        )
        messages.success(request, 'Dataset created successfully')
        return redirect('dataset_management')
    
    return render(request, 'admin_panel/datasets.html', {'datasets': datasets})

@login_required
@user_passes_test(is_admin)
def model_configuration(request):
    """Model configuration interface"""
    configs = ModelConfiguration.objects.all()
    
    if request.method == 'POST':
        ModelConfiguration.objects.create(
            name=request.POST.get('name'),
            architecture=request.POST.get('architecture'),
            learning_rate=float(request.POST.get('learning_rate', 0.001)),
            batch_size=int(request.POST.get('batch_size', 32)),
            epochs=int(request.POST.get('epochs', 20)),
        )
        messages.success(request, 'Configuration saved')
        return redirect('model_configuration')
    
    return render(request, 'admin_panel/model_config.html', {'configs': configs})

@login_required
@user_passes_test(is_admin)
def training_logs(request):
    """View training logs"""
    logs = TrainingLog.objects.select_related('model_config', 'dataset').all()
    return render(request, 'admin_panel/training_logs.html', {'logs': logs})

@login_required
@user_passes_test(is_admin)
def system_logs(request):
    """View system logs"""
    logs = SystemLog.objects.select_related('user').all()
    
    # Filter by level
    level = request.GET.get('level')
    if level:
        logs = logs.filter(level=level)
    
    return render(request, 'admin_panel/system_logs.html', {'logs': logs})

@login_required
@user_passes_test(is_admin)
def performance_metrics(request):
    """Model performance dashboard"""
    
    # Get latest completed training
    latest_training = TrainingLog.objects.filter(status='completed').order_by('-completed_at').first()
    
    # Calculate prediction accuracy over time
    predictions = Prediction.objects.all()
    
    context = {
        'latest_training': latest_training,
        'total_predictions': predictions.count(),
    }
    
    return render(request, 'admin_panel/performance.html', context)

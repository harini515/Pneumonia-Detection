"""
Views for users app
"""

from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth import login, logout, authenticate
from django.contrib.auth.decorators import login_required, user_passes_test
from django.contrib import messages
from django.contrib.auth.models import User
from django.db.models import Count, Q
from analysis.models import Prediction
from datetime import datetime, timedelta


def is_admin(user):
    """Check if user is admin"""
    return user.is_staff or user.is_superuser


@login_required
def dashboard(request):
    """User dashboard"""
    recent_predictions = Prediction.objects.filter(user=request.user).order_by('-created_at')[:5]
    total_predictions = Prediction.objects.filter(user=request.user).count()
    
    context = {
        'recent_predictions': recent_predictions,
        'total_predictions': total_predictions,
    }
    
    return render(request, 'users/dashboard.html', context)


def login_view(request):
    """User login"""
    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')
        
        user = authenticate(request, username=username, password=password)
        
        if user is not None:
            login(request, user)
            messages.success(request, f'Welcome back, {user.username}!')
            
            # Redirect to admin panel if user is admin
            if user.is_staff or user.is_superuser:
                return redirect('admin_panel')
            return redirect('dashboard')
        else:
            messages.error(request, 'Invalid username or password.')
    
    return render(request, 'users/login.html')


def logout_view(request):
    """User logout"""
    logout(request)
    messages.success(request, 'Logged out successfully.')
    return redirect('home')


def register_view(request):
    """User registration"""
    if request.method == 'POST':
        username = request.POST.get('username')
        email = request.POST.get('email')
        password = request.POST.get('password')
        password2 = request.POST.get('password2')
        
        if password != password2:
            messages.error(request, 'Passwords do not match.')
            return redirect('register')
        
        if User.objects.filter(username=username).exists():
            messages.error(request, 'Username already exists.')
            return redirect('register')
        
        if User.objects.filter(email=email).exists():
            messages.error(request, 'Email already registered.')
            return redirect('register')
        
        user = User.objects.create_user(
            username=username,
            email=email,
            password=password
        )
        
        login(request, user)
        messages.success(request, 'Registration successful!')
        return redirect('dashboard')
    
    return render(request, 'users/register.html')


@login_required
@user_passes_test(is_admin)
def admin_panel(request):
    """Admin dashboard with controls"""
    # Get statistics
    total_users = User.objects.count()
    total_predictions = Prediction.objects.count()
    pneumonia_cases = Prediction.objects.filter(status='pneumonia').count()
    normal_cases = Prediction.objects.filter(status='normal').count()
    
    # Recent activity
    recent_predictions = Prediction.objects.select_related('user').order_by('-created_at')[:10]
    recent_users = User.objects.order_by('-date_joined')[:10]
    
    # Today's statistics
    today = datetime.now().date()
    today_predictions = Prediction.objects.filter(created_at__date=today).count()
    today_users = User.objects.filter(date_joined__date=today).count()
    
    # Type breakdown
    bacterial_cases = Prediction.objects.filter(pneu_type='bacterial').count()
    viral_cases = Prediction.objects.filter(pneu_type='viral').count()
    
    context = {
        'total_users': total_users,
        'total_predictions': total_predictions,
        'pneumonia_cases': pneumonia_cases,
        'normal_cases': normal_cases,
        'bacterial_cases': bacterial_cases,
        'viral_cases': viral_cases,
        'recent_predictions': recent_predictions,
        'recent_users': recent_users,
        'today_predictions': today_predictions,
        'today_users': today_users,
    }
    
    return render(request, 'users/admin_panel.html', context)


@login_required
@user_passes_test(is_admin)
def manage_users(request):
    """Manage all users"""
    users = User.objects.annotate(
        prediction_count=Count('prediction')
    ).order_by('-date_joined')
    
    context = {
        'users': users,
    }
    
    return render(request, 'users/manage_users.html', context)


@login_required
@user_passes_test(is_admin)
def toggle_user_status(request, user_id):
    """Activate/Deactivate user"""
    if request.method == 'POST':
        user = get_object_or_404(User, id=user_id)
        
        # Prevent admin from deactivating themselves
        if user == request.user:
            messages.error(request, 'You cannot deactivate yourself.')
            return redirect('manage_users')
        
        user.is_active = not user.is_active
        user.save()
        
        status = 'activated' if user.is_active else 'deactivated'
        messages.success(request, f'User {user.username} has been {status}.')
    
    return redirect('manage_users')


@login_required
@user_passes_test(is_admin)
def make_admin(request, user_id):
    """Make user an admin"""
    if request.method == 'POST':
        user = get_object_or_404(User, id=user_id)
        user.is_staff = True
        user.save()
        messages.success(request, f'{user.username} is now an admin.')
    
    return redirect('manage_users')


@login_required
@user_passes_test(is_admin)
def remove_admin(request, user_id):
    """Remove admin privileges"""
    if request.method == 'POST':
        user = get_object_or_404(User, id=user_id)
        
        if user == request.user:
            messages.error(request, 'You cannot remove your own admin privileges.')
            return redirect('manage_users')
        
        user.is_staff = False
        user.save()
        messages.success(request, f'{user.username} is no longer an admin.')
    
    return redirect('manage_users')


@login_required
@user_passes_test(is_admin)
def delete_user(request, user_id):
    """Delete a user"""
    if request.method == 'POST':
        user = get_object_or_404(User, id=user_id)
        
        if user == request.user:
            messages.error(request, 'You cannot delete yourself.')
            return redirect('manage_users')
        
        username = user.username
        user.delete()
        messages.success(request, f'User {username} has been deleted.')
    
    return redirect('manage_users')


@login_required
@user_passes_test(is_admin)
def view_all_predictions(request):
    """View all predictions in the system"""
    predictions = Prediction.objects.select_related('user').order_by('-created_at')
    
    # Filter options
    status_filter = request.GET.get('status')
    type_filter = request.GET.get('type')
    user_filter = request.GET.get('user')
    
    if status_filter:
        predictions = predictions.filter(status=status_filter)
    if type_filter:
        predictions = predictions.filter(pneu_type=type_filter)
    if user_filter:
        predictions = predictions.filter(user__username__icontains=user_filter)
    
    context = {
        'predictions': predictions,
        'status_filter': status_filter,
        'type_filter': type_filter,
        'user_filter': user_filter,
    }
    
    return render(request, 'users/view_predictions.html', context)


@login_required
@user_passes_test(is_admin)
def delete_prediction_admin(request, prediction_id):
    """Delete any prediction (admin)"""
    if request.method == 'POST':
        prediction = get_object_or_404(Prediction, id=prediction_id)
        prediction.delete()
        messages.success(request, 'Prediction deleted successfully.')
    
    return redirect('view_all_predictions')
# Add this to your existing users/views.py

@login_required
def profile_view(request):
    """User profile page"""
    # Get user's prediction statistics
    total_predictions = Prediction.objects.filter(user=request.user).count()
    normal_count = Prediction.objects.filter(user=request.user, status='normal').count()
    pneumonia_count = Prediction.objects.filter(user=request.user, status='pneumonia').count()
    bacterial_count = Prediction.objects.filter(user=request.user, pneu_type='bacterial').count()
    viral_count = Prediction.objects.filter(user=request.user, pneu_type='viral').count()
    
    # Recent activity
    recent_predictions = Prediction.objects.filter(user=request.user).order_by('-created_at')[:5]
    
    context = {
        'total_predictions': total_predictions,
        'normal_count': normal_count,
        'pneumonia_count': pneumonia_count,
        'bacterial_count': bacterial_count,
        'viral_count': viral_count,
        'recent_predictions': recent_predictions,
    }
    
    return render(request, 'users/profile.html', context)


@login_required
def update_profile(request):
    """Update user profile"""
    if request.method == 'POST':
        user = request.user
        
        # Update user information
        email = request.POST.get('email')
        first_name = request.POST.get('first_name')
        last_name = request.POST.get('last_name')
        
        if email:
            # Check if email already exists for another user
            if User.objects.filter(email=email).exclude(id=user.id).exists():
                messages.error(request, 'Email already in use.')
                return redirect('profile')
            user.email = email
        
        if first_name:
            user.first_name = first_name
        if last_name:
            user.last_name = last_name
        
        user.save()
        messages.success(request, 'Profile updated successfully!')
        return redirect('profile')
    
    return redirect('profile')


@login_required
def change_password(request):
    """Change user password"""
    if request.method == 'POST':
        current_password = request.POST.get('current_password')
        new_password = request.POST.get('new_password')
        confirm_password = request.POST.get('confirm_password')
        
        user = request.user
        
        # Verify current password
        if not user.check_password(current_password):
            messages.error(request, 'Current password is incorrect.')
            return redirect('profile')
        
        # Check if new passwords match
        if new_password != confirm_password:
            messages.error(request, 'New passwords do not match.')
            return redirect('profile')
        
        # Update password
        user.set_password(new_password)
        user.save()
        
        # Re-authenticate user
        login(request, user)
        
        messages.success(request, 'Password changed successfully!')
        return redirect('profile')
    
    return redirect('profile')
from analysis.models import Prediction

# Then add the profile views shown above

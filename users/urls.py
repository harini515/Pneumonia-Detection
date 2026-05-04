from django.urls import path
from . import views

urlpatterns = [
    path('login/', views.login_view, name='login'),
    path('logout/', views.logout_view, name='logout'),
    path('register/', views.register_view, name='register'),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('profile/', views.profile_view, name='profile'),  # NEW
    path('profile/update/', views.update_profile, name='update_profile'),  # NEW
    path('profile/change-password/', views.change_password, name='change_password'),  # NEW
    
    # Admin URLs
    path('admin-panel/', views.admin_panel, name='admin_panel'),
    path('admin/users/', views.manage_users, name='manage_users'),
    path('admin/users/<int:user_id>/toggle/', views.toggle_user_status, name='toggle_user_status'),
    path('admin/users/<int:user_id>/make-admin/', views.make_admin, name='make_admin'),
    path('admin/users/<int:user_id>/remove-admin/', views.remove_admin, name='remove_admin'),
    path('admin/users/<int:user_id>/delete/', views.delete_user, name='delete_user'),
    path('admin/predictions/', views.view_all_predictions, name='view_all_predictions'),
    path('admin/predictions/<int:prediction_id>/delete/', views.delete_prediction_admin, name='delete_prediction_admin'),
]

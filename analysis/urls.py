from django.urls import path
from . import views

urlpatterns = [
    path('upload/', views.upload_xray, name='upload_xray'),
    path('result/<int:prediction_id>/', views.result, name='result'),
    path('history/', views.history, name='history'),
    path('download/<int:prediction_id>/', views.download_report, name='download_report'),
    path('delete/<int:prediction_id>/', views.delete_prediction, name='delete_prediction'),
]

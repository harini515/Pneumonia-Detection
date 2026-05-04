"""
Views for analysis app
"""

from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.http import HttpResponse
from .models import Prediction
from .ml_inference import model


@login_required
def upload_xray(request):
    """Upload X-ray image and get prediction"""
    if request.method == 'POST':
        if 'image' not in request.FILES:
            messages.error(request, 'Please select an image.')
            return redirect('upload_xray')
        
        try:
            image_file = request.FILES['image']
            
            # Validate
            if not image_file.name.lower().endswith(('.jpg', '.jpeg', '.png')):
                messages.error(request, 'Only JPG/PNG allowed.')
                return redirect('upload_xray')
            
            if image_file.size > 10 * 1024 * 1024:
                messages.error(request, 'Max size 10MB.')
                return redirect('upload_xray')
            
            # Create prediction
            prediction = Prediction.objects.create(
                user=request.user,
                image=image_file
            )
            
            # Run prediction
            result = model.predict(prediction.image.path)
            
            # Update
            prediction.status = result.get('status', 'pneumonia')
            prediction.pneu_type = result.get('type', 'bacterial')
            prediction.confidence = result.get('confidence', 0.85) * 100
            prediction.save()
            
            messages.success(request, 'Analysis complete!')
            return redirect('result', prediction_id=prediction.id)
            
        except Exception as e:
            messages.error(request, f'Error: {str(e)}')
            return redirect('upload_xray')
    
    return render(request, 'analysis/upload.html')


@login_required
def result(request, prediction_id):
    """Display results"""
    prediction = get_object_or_404(Prediction, id=prediction_id, user=request.user)
    return render(request, 'analysis/result.html', {'prediction': prediction})


@login_required
def history(request):
    """Display history"""
    predictions = Prediction.objects.filter(user=request.user).order_by('-created_at')
    return render(request, 'analysis/history.html', {'predictions': predictions})


@login_required
def download_report(request, prediction_id):
    """Download report"""
    prediction = get_object_or_404(Prediction, id=prediction_id, user=request.user)
    
    report = f"""
PNEUMONIA DETECTION REPORT
==========================

Patient: {prediction.user.username}
Date: {prediction.created_at.strftime('%Y-%m-%d %H:%M')}

RESULTS:
Status: {prediction.get_status_display()}
Type: {prediction.get_pneu_type_display()}
Confidence: {prediction.confidence:.2%}

DISCLAIMER:
AI-assisted analysis. Consult a radiologist.
    """
    
    response = HttpResponse(report, content_type='text/plain')
    response['Content-Disposition'] = f'attachment; filename="report_{prediction_id}.txt"'
    return response


@login_required
def delete_prediction(request, prediction_id):
    """Delete prediction"""
    prediction = get_object_or_404(Prediction, id=prediction_id, user=request.user)
    
    if request.method == 'POST':
        prediction.delete()
        messages.success(request, 'Deleted successfully.')
    
    return redirect('history')

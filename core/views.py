from django.shortcuts import render
from django.contrib.auth.decorators import login_required
from analysis.models import Prediction

def home(request):
    return render(request, 'core/home.html')

@login_required
def dashboard(request):
    preds = Prediction.objects.filter(user=request.user).order_by('-created_at')[:5]
    return render(request, 'core/dashboard.html', {'preds': preds})

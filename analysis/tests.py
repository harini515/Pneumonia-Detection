from django.test import TestCase, Client
from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.urls import reverse
from .models import Prediction
from PIL import Image
import io

class PredictionTestCase(TestCase):
    def setUp(self):
        self.client = Client()
        self.user = User.objects.create_user(
            username='testuser',
            password='testpass123'
        )
        self.client.login(username='testuser', password='testpass123')
    
    def create_test_image(self):
        """Create a test image file"""
        image = Image.new('RGB', (224, 224), color='white')
        image_io = io.BytesIO()
        image.save(image_io, format='JPEG')
        image_io.seek(0)
        return SimpleUploadedFile(
            "test_xray.jpg",
            image_io.read(),
            content_type="image/jpeg"
        )
    
    def test_image_upload(self):
        """Test X-ray image upload"""
        image = self.create_test_image()
        response = self.client.post(reverse('upload_xray'), {
            'image': image
        })
        self.assertEqual(Prediction.objects.count(), 1)
    
    def test_prediction_history(self):
        """Test prediction history view"""
        Prediction.objects.create(
            user=self.user,
            status='normal',
            confidence=0.95
        )
        response = self.client.get(reverse('history'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'normal')

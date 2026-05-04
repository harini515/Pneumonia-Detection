from django.test import TestCase, Client
from django.contrib.auth.models import User
from django.urls import reverse
from .models import UserProfile

class UserAuthTestCase(TestCase):
    def setUp(self):
        self.client = Client()
    
    def test_user_registration(self):
        """Test user can register"""
        response = self.client.post(reverse('register'), {
            'username': 'newuser',
            'email': 'new@example.com',
            'password': 'SecurePass123!',
            'role': 'doctor'
        })
        self.assertEqual(User.objects.count(), 1)
        self.assertTrue(UserProfile.objects.filter(role='doctor').exists())
    
    def test_user_login(self):
        """Test user can login"""
        user = User.objects.create_user(
            username='testuser',
            password='testpass123'
        )
        UserProfile.objects.create(user=user, role='doctor')
        
        response = self.client.post(reverse('login'), {
            'username': 'testuser',
            'password': 'testpass123'
        })
        self.assertEqual(response.status_code, 302)  # Redirect after login
    
    def test_user_profile_created(self):
        """Test UserProfile is created automatically"""
        user = User.objects.create_user(
            username='testuser',
            password='testpass123'
        )
        self.assertTrue(hasattr(user, 'userprofile'))

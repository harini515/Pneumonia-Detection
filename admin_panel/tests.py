from django.test import TestCase, Client
from django.contrib.auth.models import User
from django.urls import reverse
from users.models import UserProfile

class AdminPanelTestCase(TestCase):
    def setUp(self):
        self.client = Client()
        self.admin = User.objects.create_superuser(
            username='admin',
            password='admin123',
            email='admin@example.com'
        )
        self.client.login(username='admin', password='admin123')
    
    def test_admin_dashboard_access(self):
        """Test admin can access dashboard"""
        response = self.client.get(reverse('admin_dashboard'))
        self.assertEqual(response.status_code, 200)
    
    def test_non_admin_blocked(self):
        """Test non-admin users are blocked"""
        user = User.objects.create_user(
            username='regularuser',
            password='userpass123'
        )
        UserProfile.objects.create(user=user, role='doctor')
        
        self.client.logout()
        self.client.login(username='regularuser', password='userpass123')
        
        response = self.client.get(reverse('admin_dashboard'))
        self.assertEqual(response.status_code, 302)  # Redirected

"""
Custom validators
"""

from django.core.exceptions import ValidationError
from PIL import Image

def validate_image_size(image):
    """
    Validate image file size (max 10MB)
    """
    max_size = 10 * 1024 * 1024  # 10MB
    if image.size > max_size:
        raise ValidationError('Image file size cannot exceed 10MB')

def validate_image_dimensions(image):
    """
    Validate image dimensions (min 224x224)
    """
    img = Image.open(image)
    width, height = img.size
    
    if width < 224 or height < 224:
        raise ValidationError('Image dimensions must be at least 224x224 pixels')

def validate_xray_format(image):
    """
    Validate X-ray image format
    """
    valid_formats = ['JPEG', 'PNG']
    img = Image.open(image)
    
    if img.format not in valid_formats:
        raise ValidationError(f'Image must be in {", ".join(valid_formats)} format')

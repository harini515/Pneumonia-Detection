// Upload page specific JavaScript

document.addEventListener('DOMContentLoaded', function() {
    
    const imageInput = document.querySelector('input[type="file"][name="image"]');
    const uploadForm = document.querySelector('form[enctype="multipart/form-data"]');
    
    // Drag and drop functionality
    const uploadArea = document.querySelector('.upload-area') || document.querySelector('form');
    
    if (uploadArea) {
        // Prevent default drag behaviors
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            uploadArea.addEventListener(eventName, preventDefaults, false);
            document.body.addEventListener(eventName, preventDefaults, false);
        });
        
        // Highlight on drag over
        ['dragenter', 'dragover'].forEach(eventName => {
            uploadArea.addEventListener(eventName, highlight, false);
        });
        
        ['dragleave', 'drop'].forEach(eventName => {
            uploadArea.addEventListener(eventName, unhighlight, false);
        });
        
        // Handle dropped files
        uploadArea.addEventListener('drop', handleDrop, false);
    }
    
    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }
    
    function highlight(e) {
        uploadArea.classList.add('border-primary', 'bg-light');
    }
    
    function unhighlight(e) {
        uploadArea.classList.remove('border-primary', 'bg-light');
    }
    
    function handleDrop(e) {
        const dt = e.dataTransfer;
        const files = dt.files;
        
        if (imageInput && files.length > 0) {
            imageInput.files = files;
            handleFiles(files);
        }
    }
    
    // Image preview
    if (imageInput) {
        imageInput.addEventListener('change', function(e) {
            handleFiles(e.target.files);
        });
    }
    
    function handleFiles(files) {
        if (files.length === 0) return;
        
        const file = files[0];
        
        // Validate file type
        if (!file.type.match('image.*')) {
            alert('Please upload an image file (JPG, PNG)');
            return;
        }
        
        // Validate file size (10MB max)
        if (file.size > 10 * 1024 * 1024) {
            alert('File size must be less than 10MB');
            return;
        }
        
        // Preview image
        const reader = new FileReader();
        reader.onload = function(e) {
            let preview = document.getElementById('imagePreview');
            
            if (!preview) {
                preview = document.createElement('div');
                preview.id = 'imagePreview';
                preview.className = 'mt-3 text-center';
                imageInput.parentElement.appendChild(preview);
            }
            
            preview.innerHTML = `
                <img src="${e.target.result}" 
                     class="img-fluid rounded shadow" 
                     style="max-height: 400px;"
                     alt="Preview">
                <p class="mt-2 text-muted">
                    <small>
                        ${file.name} (${(file.size / 1024 / 1024).toFixed(2)} MB)
                    </small>
                </p>
            `;
        };
        reader.readAsDataURL(file);
    }
    
    // Form submission with loading indicator
    if (uploadForm) {
        uploadForm.addEventListener('submit', function(e) {
            const submitBtn = uploadForm.querySelector('button[type="submit"]');
            
            if (submitBtn) {
                submitBtn.disabled = true;
                submitBtn.innerHTML = `
                    <span class="spinner-border spinner-border-sm me-2"></span>
                    Analyzing X-ray...
                `;
            }
            
            // Show progress indicator
            const progressDiv = document.createElement('div');
            progressDiv.className = 'mt-3 text-center';
            progressDiv.innerHTML = `
                <div class="progress" style="height: 25px;">
                    <div class="progress-bar progress-bar-striped progress-bar-animated" 
                         role="progressbar" 
                         style="width: 100%">
                        Processing...
                    </div>
                </div>
                <p class="mt-2 text-muted">
                    <small>This may take a few seconds...</small>
                </p>
            `;
            uploadForm.appendChild(progressDiv);
        });
    }
});

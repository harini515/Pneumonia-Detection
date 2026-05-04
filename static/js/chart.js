// Chart.js configurations for dashboard

// Create prediction distribution chart
function createPredictionChart(canvasId, data) {
    const ctx = document.getElementById(canvasId);
    if (!ctx) return;
    
    new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Normal', 'Bacterial Pneumonia', 'Viral Pneumonia'],
            datasets: [{
                data: data,
                backgroundColor: [
                    '#48bb78',  // Green for normal
                    '#ed8936',  // Orange for bacterial
                    '#f56565'   // Red for viral
                ],
                borderWidth: 2,
                borderColor: '#fff'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        padding: 15,
                        font: {
                            size: 12
                        }
                    }
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            let label = context.label || '';
                            let value = context.parsed || 0;
                            let total = context.dataset.data.reduce((a, b) => a + b, 0);
                            let percentage = ((value / total) * 100).toFixed(1);
                            return `${label}: ${value} (${percentage}%)`;
                        }
                    }
                }
            }
        }
    });
}

// Create accuracy over time chart
function createAccuracyChart(canvasId, labels, data) {
    const ctx = document.getElementById(canvasId);
    if (!ctx) return;
    
    new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'Accuracy',
                data: data,
                borderColor: '#667eea',
                backgroundColor: 'rgba(102, 126, 234, 0.1)',
                borderWidth: 2,
                fill: true,
                tension: 0.4,
                pointRadius: 4,
                pointHoverRadius: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    mode: 'index',
                    intersect: false
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    max: 1,
                    ticks: {
                        callback: function(value) {
                            return (value * 100).toFixed(0) + '%';
                        }
                    }
                }
            }
        }
    });
}

// Create bar chart for predictions by user
function createUserPredictionsChart(canvasId, users, counts) {
    const ctx = document.getElementById(canvasId);
    if (!ctx) return;
    
    new Chart(ctx, {
        type: 'bar',
        data: {
            labels: users,
            datasets: [{
                label: 'Predictions',
                data: counts,
                backgroundColor: '#667eea',
                borderColor: '#764ba2',
                borderWidth: 1
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    display: false
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    ticks: {
                        stepSize: 1
                    }
                }
            }
        }
    });
}

// Initialize charts when document is ready
document.addEventListener('DOMContentLoaded', function() {
    // Sample data - replace with actual data from backend
    
    // Prediction distribution chart
    if (document.getElementById('predictionChart')) {
        createPredictionChart('predictionChart', [65, 25, 10]);
    }
    
    // Accuracy chart
    if (document.getElementById('accuracyChart')) {
        createAccuracyChart(
            'accuracyChart',
            ['Week 1', 'Week 2', 'Week 3', 'Week 4'],
            [0.85, 0.88, 0.91, 0.93]
        );
    }
    
    // User predictions chart
    if (document.getElementById('userPredictionsChart')) {
        createUserPredictionsChart(
            'userPredictionsChart',
            ['Dr. Smith', 'Dr. Jane', 'Dr. Mike'],
            [45, 32, 28]
        );
    }
});

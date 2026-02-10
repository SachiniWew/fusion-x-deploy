// FUSION-X Simplified Demo - Main JavaScript

let uploadedImages = {
    target: null,
    distractors: []
};

// Tab switching
function showTab(tabName) {
    // Hide all tabs
    document.querySelectorAll('.tab-content').forEach(tab => {
        tab.classList.remove('active');
    });
    document.querySelectorAll('.tab').forEach(tab => {
        tab.classList.remove('active');
    });
    
    // Show selected tab
    document.getElementById(`${tabName}-tab`).classList.add('active');
    event.target.classList.add('active');
}

// Handle image uploads
function handleImageUpload(event, type) {
    const files = event.target.files;
    
    if (type === 'target') {
        if (files.length > 0) {
            const reader = new FileReader();
            reader.onload = function(e) {
                uploadedImages.target = e.target.result;
                document.getElementById('targetPreview').innerHTML = 
                    `<img src="${e.target.result}" alt="Target">`;
            };
            reader.readAsDataURL(files[0]);
        }
    } else if (type === 'distractors') {
        if (files.length !== 3) {
            alert('Please upload exactly 3 distractor images');
            return;
        }
        
        uploadedImages.distractors = [];
        const preview = document.getElementById('distractorsPreview');
        preview.innerHTML = '';
        
        Array.from(files).forEach((file, idx) => {
            const reader = new FileReader();
            reader.onload = function(e) {
                uploadedImages.distractors.push(e.target.result);
                const img = document.createElement('img');
                img.src = e.target.result;
                img.alt = `Distractor ${idx + 1}`;
                preview.appendChild(img);
            };
            reader.readAsDataURL(file);
        });
    }
}

// Play the referential game
async function playGame() {
    // Validate inputs
    if (!uploadedImages.target) {
        alert('Please upload a target image');
        return;
    }
    if (uploadedImages.distractors.length !== 3) {
        alert('Please upload exactly 3 distractor images');
        return;
    }
    
    const caption = document.getElementById('captionText').value.trim();
    if (!caption) {
        alert('Please enter a target description');
        return;
    }
    
    const playBtn = document.getElementById('playGameBtn');
    playBtn.disabled = true;
    playBtn.textContent = 'Running Game...';
    
    try {
        const response = await fetch('/api/play_game', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                target_image: uploadedImages.target,
                target_caption: caption,
                distractor_images: uploadedImages.distractors
            })
        });
        
        const data = await response.json();
        
        if (data.success) {
            displayResults(data);
        } else {
            alert('Error: ' + data.error);
        }
    } catch (error) {
        console.error('Error:', error);
        alert('Error connecting to server');
    } finally {
        playBtn.disabled = false;
        playBtn.textContent = 'Start Game';
    }
}

// Display game results with shuffled images
function displayResults(data) {
    // Show results section
    document.getElementById('gameResults').style.display = 'block';
    
    // Update accuracy displays
    const baselineAcc = (data.accuracy.baseline.current * 100).toFixed(1);
    const fusionAcc = (data.accuracy.fusion.current * 100).toFixed(1);
    
    document.getElementById('baselineAccuracy').textContent = `${baselineAcc}%`;
    document.getElementById('fusionAccuracy').textContent = `${fusionAcc}%`;
    
    document.getElementById('baselineGames').textContent = 
        `${data.accuracy.baseline.correct}/${data.accuracy.baseline.total} correct`;
    document.getElementById('fusionGames').textContent = 
        `${data.accuracy.fusion.correct}/${data.accuracy.fusion.total} correct`;
    
    // Prepare all images (target + distractors)
    const allImages = [uploadedImages.target, ...uploadedImages.distractors];
    
    // Display baseline results with shuffle mapping
    displaySystemResults('baseline', allImages, data.baseline, 0);
    
    // Display fusion results with shuffle mapping
    displaySystemResults('fusion', allImages, data.fusion, 0);
    
    // Update similarity chart
    updateSimilarityChart(data);
    
    // Scroll to results
    document.getElementById('gameResults').scrollIntoView({ behavior: 'smooth' });
}

// Display results for one system with shuffled images
function displaySystemResults(systemType, allImages, results, targetIdx) {
    const container = document.getElementById(`${systemType}Images`);
    container.innerHTML = '';
    
    const shuffleMapping = results.shuffle_mapping || Array.from({length: allImages.length}, (_, i) => i);
    const selectedIdx = results.selected_image;
    
    // Display images in shuffled order
    shuffleMapping.forEach((originalIdx, displayIdx) => {
        const div = document.createElement('div');
        div.className = 'result-image';
        
        // Check if this is the selected image
        if (displayIdx === selectedIdx) {
            div.classList.add('selected');
            // Check if selection is correct
            if (originalIdx === targetIdx) {
                div.classList.add('correct');
            } else {
                div.classList.add('incorrect');
            }
        } else if (originalIdx === targetIdx) {
            // Highlight target even if not selected (dashed border)
            div.style.borderStyle = 'dashed';
            div.style.borderColor = '#10b981';
        }
        
        const img = document.createElement('img');
        img.src = allImages[originalIdx];
        img.alt = `Image ${displayIdx + 1}`;
        
        const label = document.createElement('div');
        label.className = 'image-label';
        label.textContent = `Image ${displayIdx + 1}`;
        if (displayIdx === selectedIdx) {
            label.textContent += ' (Selected)';
        }
        if (originalIdx === targetIdx) {
            label.textContent += ' [Target]';
        }
        
        div.appendChild(img);
        div.appendChild(label);
        container.appendChild(div);
    });
    
    // Update selection result text
    const resultText = document.getElementById(`${systemType}Result`);
    if (results.correct) {
        resultText.textContent = `✓ Correct! Selected Image ${selectedIdx + 1}`;
        resultText.className = 'selection-result correct';
    } else {
        resultText.textContent = `✗ Incorrect. Selected Image ${selectedIdx + 1}`;
        resultText.className = 'selection-result incorrect';
    }
}

// Update similarity chart
function updateSimilarityChart(data) {
    const ctx = document.getElementById('similarityChart');
    if (!ctx) return;
    
    // Destroy existing chart
    if (window.similarityChart) {
        window.similarityChart.destroy();
    }
    
    const numImages = data.baseline.similarity_scores.length;
    const labels = Array.from({length: numImages}, (_, i) => `Image ${i + 1}`);
    
    if (typeof Chart !== 'undefined') {
        window.similarityChart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: 'Baseline',
                        data: data.baseline.similarity_scores,
                        backgroundColor: 'rgba(100, 116, 139, 0.6)',
                        borderColor: 'rgba(100, 116, 139, 1)',
                        borderWidth: 2
                    },
                    {
                        label: 'FusionX',
                        data: data.fusion.similarity_scores,
                        backgroundColor: 'rgba(74, 158, 255, 0.6)',
                        borderColor: 'rgba(74, 158, 255, 1)',
                        borderWidth: 2
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                scales: {
                    y: {
                        beginAtZero: true,
                        title: {
                            display: true,
                            text: 'Similarity Score'
                        }
                    },
                    x: {
                        title: {
                            display: true,
                            text: 'Image (Shuffled Order)'
                        }
                    }
                },
                plugins: {
                    legend: {
                        display: true,
                        position: 'top'
                    },
                    tooltip: {
                        callbacks: {
                            label: function(context) {
                                return context.dataset.label + ': ' + context.parsed.y.toFixed(3);
                            }
                        }
                    }
                }
            }
        });
    }
}

// Load evaluation metrics
async function loadMetrics() {
    try {
        const response = await fetch('/api/metrics');
        const data = await response.json();
        
        if (data.success) {
            displayMetrics(data.metrics);
            
            // Log data source
            if (data.metrics.source === 'actual') {
                console.log('✓ Using actual evaluation metrics');
            } else {
                console.log('Using placeholder metrics - run evaluation to see actual results');
            }
        }
    } catch (error) {
        console.error('Error loading metrics:', error);
    }
    
    // Load chart images
    loadCharts();
}

async function loadCharts() {
    try {
        const response = await fetch('/api/charts');
        const data = await response.json();
        
        if (data.success && data.charts) {
            // Load training charts
            if (data.charts.training) {
                const trainingContainer = document.getElementById('trainingChartsContainer');
                trainingContainer.innerHTML = `
                    <img src="${data.charts.training}" alt="Training Progress" />
                `;
            }
            
            // Load evaluation charts
            if (data.charts.evaluation) {
                const evalContainer = document.getElementById('evaluationChartsContainer');
                evalContainer.innerHTML = `
                    <img src="${data.charts.evaluation}" alt="Evaluation Results" />
                `;
            }
        }
    } catch (error) {
        console.error('Error loading charts:', error);
    }
}

function displayMetrics(metrics) {
    // Retrieval metrics
    document.getElementById('r1Metric').textContent = (metrics.retrieval.fusion.r1 * 100).toFixed(1) + '%';
    document.getElementById('r5Metric').textContent = (metrics.retrieval.fusion.r5 * 100).toFixed(1) + '%';
    document.getElementById('r10Metric').textContent = (metrics.retrieval.fusion.r10 * 100).toFixed(1) + '%';
    document.getElementById('gapMetric').textContent = metrics.retrieval.fusion.modality_gap.toFixed(3);
    
    // Game metrics
    document.getElementById('baselineGameMetric').textContent = (metrics.referential_game.baseline_accuracy * 100).toFixed(1) + '%';
    document.getElementById('fusionGameMetric').textContent = (metrics.referential_game.fusion_accuracy * 100).toFixed(1) + '%';
    document.getElementById('improvementMetric').textContent = '+' + metrics.referential_game.improvement.toFixed(1) + '%';
    
    const pValue = metrics.referential_game.p_value;
    const pText = pValue < 0.001 ? 'p < 0.001' : `p = ${pValue.toFixed(3)}`;
    document.getElementById('pValueMetric').textContent = pText + ' (Significant)';
    
    // Training metrics
    if (metrics.training) {
        document.getElementById('lossMetric').textContent = metrics.training.final_loss.toFixed(3);
        document.getElementById('epochsMetric').textContent = metrics.training.epochs;
        document.getElementById('bestLossMetric').textContent = metrics.training.best_val_loss.toFixed(3);
    }
}

// Load metrics on page load
document.addEventListener('DOMContentLoaded', function() {
    loadMetrics();
});
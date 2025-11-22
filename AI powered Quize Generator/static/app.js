// Global state
let currentMCQs = [];

// Tab switching
function switchTab(tab) {
    // Hide all tabs
    document.querySelectorAll('.tab-content').forEach(content => {
        content.classList.remove('active');
    });
    document.querySelectorAll('.tab-button').forEach(button => {
        button.classList.remove('active');
    });
    
    // Show selected tab
    if (tab === 'text') {
        document.getElementById('text-tab').classList.add('active');
        document.querySelectorAll('.tab-button')[0].classList.add('active');
    } else {
        document.getElementById('pdf-tab').classList.add('active');
        document.querySelectorAll('.tab-button')[1].classList.add('active');
    }
    
    // Clear results
    hideResults();
}

// File upload handling
const fileUploadArea = document.getElementById('file-upload-area');
const pdfInput = document.getElementById('pdf-input');
const fileName = document.getElementById('file-name');

fileUploadArea.addEventListener('click', () => {
    pdfInput.click();
});

fileUploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    fileUploadArea.style.background = '#e9ecef';
});

fileUploadArea.addEventListener('dragleave', () => {
    fileUploadArea.style.background = 'white';
});

fileUploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    fileUploadArea.style.background = 'white';
    const files = e.dataTransfer.files;
    if (files.length > 0 && files[0].type === 'application/pdf') {
        pdfInput.files = files;
        fileName.textContent = files[0].name;
    }
});

pdfInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        fileName.textContent = e.target.files[0].name;
    }
});

// Generate MCQs from text
async function generateFromText() {
    const text = document.getElementById('text-input').value.trim();
    const numQuestions = parseInt(document.getElementById('num-questions').value) || 5;
    
    if (!text) {
        showError('Please enter some text');
        return;
    }
    
    if (text.length < 100) {
        showError('Text must be at least 100 characters long');
        return;
    }
    
    showLoading();
    hideError();
    hideResults();
    
    try {
        const response = await fetch('/generate_mcqs', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                text: text,
                num_questions: numQuestions
            })
        });
        
        const data = await response.json();
        
        if (!response.ok) {
            throw new Error(data.detail || 'Failed to generate MCQs');
        }
        
        currentMCQs = data.mcqs;
        
        // Show message if fewer questions generated than requested
        if (data.requested && data.total < data.requested) {
            showError(`Generated ${data.total} out of ${data.requested} requested questions. ${data.message || 'Try providing more text content.'}`);
        }
        
        displayMCQs(data.mcqs);
        
    } catch (error) {
        showError(error.message || 'An error occurred while generating MCQs');
    } finally {
        hideLoading();
    }
}

// Generate MCQs from PDF
async function generateFromPDF() {
    const fileInput = document.getElementById('pdf-input');
    const numQuestions = parseInt(document.getElementById('num-questions-pdf').value) || 5;
    
    if (!fileInput.files || fileInput.files.length === 0) {
        showError('Please select a PDF file');
        return;
    }
    
    const formData = new FormData();
    formData.append('file', fileInput.files[0]);
    formData.append('num_questions', numQuestions);
    
    showLoading();
    hideError();
    hideResults();
    
    try {
        const response = await fetch('/generate_mcqs_from_pdf', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (!response.ok) {
            throw new Error(data.detail || 'Failed to generate MCQs');
        }
        
        currentMCQs = data.mcqs;
        
        // Show message if fewer questions generated than requested
        if (data.requested && data.total < data.requested) {
            showError(`Generated ${data.total} out of ${data.requested} requested questions. ${data.message || 'Try providing more text content.'}`);
        }
        
        displayMCQs(data.mcqs);
        
    } catch (error) {
        showError(error.message || 'An error occurred while processing PDF');
    } finally {
        hideLoading();
    }
}

// Display MCQs
function displayMCQs(mcqs) {
    const container = document.getElementById('mcqs-container');
    container.innerHTML = '';
    
    mcqs.forEach((mcq, index) => {
        const card = document.createElement('div');
        card.className = 'mcq-card';
        
        const question = document.createElement('div');
        question.className = 'mcq-question';
        question.textContent = `${index + 1}. ${mcq.question}`;
        
        const optionsList = document.createElement('ul');
        optionsList.className = 'mcq-options';
        
        // Sort options by key (A, B, C, D)
        const sortedOptions = Object.entries(mcq.options).sort();
        
        sortedOptions.forEach(([letter, option]) => {
            const optionItem = document.createElement('li');
            optionItem.className = 'mcq-option';
            // Don't highlight correct answer - it's a quiz!
            
            const label = document.createElement('span');
            label.className = 'mcq-option-label';
            label.textContent = `${letter}.`;
            
            const text = document.createElement('span');
            text.textContent = option;
            
            optionItem.appendChild(label);
            optionItem.appendChild(text);
            optionsList.appendChild(optionItem);
        });
        
        // Don't show correct answer - it's a quiz!
        // The correct answer is stored in mcq.correct_answer but not displayed
        
        card.appendChild(question);
        card.appendChild(optionsList);
        container.appendChild(card);
    });
    
    document.getElementById('results').classList.remove('hidden');
}

// Download MCQs
async function downloadMCQs(format) {
    if (!currentMCQs || currentMCQs.length === 0) {
        showError('No MCQs to download');
        return;
    }
    
    try {
        const response = await fetch('/download_mcqs', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                mcqs: currentMCQs,
                format: format
            })
        });
        
        if (!response.ok) {
            throw new Error('Failed to download MCQs');
        }
        
        const blob = await response.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `mcqs.${format}`;
        document.body.appendChild(a);
        a.click();
        window.URL.revokeObjectURL(url);
        document.body.removeChild(a);
        
    } catch (error) {
        showError(error.message || 'An error occurred while downloading');
    }
}

// UI Helper Functions
function showLoading() {
    document.getElementById('loading').classList.remove('hidden');
}

function hideLoading() {
    document.getElementById('loading').classList.add('hidden');
}

function showError(message) {
    const errorDiv = document.getElementById('error');
    errorDiv.textContent = message;
    errorDiv.classList.remove('hidden');
}

function hideError() {
    document.getElementById('error').classList.add('hidden');
}

function hideResults() {
    document.getElementById('results').classList.add('hidden');
}


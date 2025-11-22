# AI Powered Quiz Generator

A complete system that generates high-quality Multiple Choice Questions (MCQs) from PDF files or text input using Python, NLTK, and Hugging Face Transformers.

## 🎯 Features

- **PDF Processing**: Upload and extract text from PDF files
- **Text Input**: Paste text directly for MCQ generation
- **AI-Powered Generation**: Uses Hugging Face models for question generation
- **NLP Processing**: Advanced text processing with NLTK
- **Multiple Export Formats**: Download MCQs as JSON or PDF
- **Modern UI**: Clean, responsive web interface

## 📦 Technologies Used

- **Python 3.8+**
- **FastAPI**: Backend framework
- **NLTK**: Natural language processing (tokenization, POS tagging, keyword extraction)
- **Hugging Face Transformers**: Question generation models
- **PyPDF2/pdfplumber**: PDF text extraction
- **ReportLab**: PDF generation
- **HTML/CSS/JavaScript**: Frontend

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Steps

1. **Clone or download this repository**

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download NLTK data** (will be downloaded automatically on first run, but you can pre-download):
   ```python
   python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('maxent_ne_chunker'); nltk.download('words')"
   ```

## 🏃 Running the Application

1. **Start the FastAPI server**
   ```bash
   python api.py
   ```
   
   Or using uvicorn directly:
   ```bash
   uvicorn api:app --reload --host 0.0.0.0 --port 8000
   ```

2. **Open your browser**
   Navigate to: `http://localhost:8000`

3. **Use the application**
   - Upload a PDF file OR paste text
   - Specify number of questions (1-20)
   - Click "Generate Quiz"
   - Download results as JSON or PDF

## 📁 Project Structure

```
quiz-generator/
├── api.py                 # FastAPI backend with endpoints
├── nlp_pipeline.py        # NLP processing with NLTK
├── question_generator.py  # MCQ generation using HuggingFace
├── pdf_reader.py          # PDF text extraction
├── utils.py               # Utility functions
├── templates/
│   └── index.html         # Main HTML page
├── static/
│   ├── style.css          # CSS styles
│   └── app.js             # Frontend JavaScript
├── models/                # Directory for downloaded models
├── uploads/               # Temporary PDF uploads
├── downloads/             # Generated MCQ files
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## 🔧 API Endpoints

### `GET /`
Serves the main HTML page.

### `POST /upload_pdf`
Uploads a PDF file and extracts text.

**Request**: Multipart form data with PDF file
**Response**: JSON with extracted text

### `POST /generate_mcqs`
Generates MCQs from text input.

**Request Body**:
```json
{
  "text": "Your text here...",
  "num_questions": 5
}
```

**Response**:
```json
{
  "mcqs": [
    {
      "question": "What is...?",
      "options": {
        "A": "Option 1",
        "B": "Option 2",
        "C": "Option 3",
        "D": "Option 4"
      },
      "correct_answer": "A"
    }
  ],
  "total": 5
}
```

### `POST /generate_mcqs_from_pdf`
Generates MCQs directly from uploaded PDF.

**Request**: Multipart form data with PDF file and `num_questions`
**Response**: JSON with generated MCQs

### `POST /download_mcqs`
Downloads MCQs as JSON or PDF file.

**Request Body**:
```json
{
  "mcqs": [...],
  "format": "json"  // or "pdf"
}
```

## 💡 How It Works

1. **Text Extraction**: PDFs are processed to extract raw text
2. **NLP Processing**: 
   - Text cleaning and normalization
   - Sentence segmentation
   - Tokenization and POS tagging
   - Keyword and noun phrase extraction
3. **Question Generation**:
   - Text is chunked into manageable segments
   - Hugging Face models generate questions from context
   - Answers are extracted using NLP techniques
   - Distractors are generated using synonyms, antonyms, and context
4. **Output**: MCQs are formatted and can be exported

## ⚙️ Configuration

- **Model Selection**: The system uses `facebook/bart-large-cnn` for summarization and `iarfmoose/t5-base-question-generator` for question generation
- **Question Count**: Default is 5, can be set between 1-20
- **Text Length**: Minimum 100 characters required

## 🐛 Troubleshooting

### Model Download Issues
If models fail to download automatically, they will be downloaded on first use. Ensure you have internet connection and sufficient disk space (~2-3 GB for models).

### Memory Issues
If you encounter memory errors, try:
- Reducing the number of questions
- Using shorter text inputs
- Closing other applications

### PDF Extraction Issues
If PDF extraction fails, the system will try both pdfplumber and PyPDF2. Ensure your PDF is not password-protected or corrupted.

## 📝 Example Usage

### Using Text Input
1. Paste your text (minimum 100 characters)
2. Set number of questions
3. Click "Generate Quiz"
4. Review and download results

### Using PDF Upload
1. Click "PDF Upload" tab
2. Upload your PDF file
3. Set number of questions
4. Click "Generate Quiz"
5. Review and download results

## 🔒 Notes

- Uploaded PDFs are temporarily stored and deleted after processing
- Generated MCQs are saved in the `downloads/` directory
- Models are cached in the `models/` directory after first download

## 📄 License

This project is provided as-is for educational and development purposes.

## 🤝 Contributing

Feel free to submit issues or pull requests for improvements!

---

**Built with ❤️ using Python, NLTK, and Hugging Face Transformers**


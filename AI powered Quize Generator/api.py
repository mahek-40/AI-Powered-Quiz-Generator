"""
FastAPI Backend
Main API endpoints for the quiz generator
"""

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from jinja2 import Template
from pydantic import BaseModel
from typing import List, Dict, Optional
import os
import tempfile
import shutil

from pdf_reader import extract_text_from_pdf, save_uploaded_pdf
from question_generator import QuestionGenerator
from utils import save_mcqs_to_json, save_mcqs_to_pdf, validate_text_input

# Initialize FastAPI app
app = FastAPI(title="AI Powered Quiz Generator", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Initialize question generator
question_generator = QuestionGenerator()

# Create necessary directories
os.makedirs("models", exist_ok=True)
os.makedirs("uploads", exist_ok=True)
os.makedirs("downloads", exist_ok=True)


# Pydantic models for request/response
class TextInput(BaseModel):
    text: str
    num_questions: int = 5


class MCQResponse(BaseModel):
    mcqs: List[Dict]
    total: int


class DownloadRequest(BaseModel):
    mcqs: List[Dict]
    format: str = "json"


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main HTML page"""
    with open("templates/index.html", "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)


@app.post("/upload_pdf")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload and extract text from PDF file.
    
    Returns:
        Extracted text from PDF
    """
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="File must be a PDF")
    
    try:
        # Save uploaded file
        file_path = save_uploaded_pdf(file, "uploads")
        
        # Extract text
        text = extract_text_from_pdf(file_path)
        
        if not text:
            raise HTTPException(status_code=400, detail="Could not extract text from PDF")
        
        # Clean up uploaded file
        os.remove(file_path)
        
        return JSONResponse(content={
            "text": text,
            "length": len(text),
            "message": "PDF processed successfully"
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {str(e)}")


@app.post("/generate_mcqs")
async def generate_mcqs(input_data: TextInput):
    """
    Generate MCQs from text input.
    
    Args:
        input_data: TextInput model with text and num_questions
    
    Returns:
        List of generated MCQs
    """
    # Validate input
    is_valid, error_msg = validate_text_input(input_data.text, min_length=100)
    if not is_valid:
        raise HTTPException(status_code=400, detail=error_msg)
    
    # Validate num_questions - increased limit to 50
    if input_data.num_questions < 1 or input_data.num_questions > 50:
        raise HTTPException(status_code=400, detail="Number of questions must be between 1 and 50")
    
    try:
        # Generate MCQs
        mcqs = question_generator.generate_mcqs(
            input_data.text,
            num_questions=input_data.num_questions
        )
        
        if not mcqs:
            raise HTTPException(
                status_code=500,
                detail="Failed to generate MCQs. Please try with different text or fewer questions."
            )
        
        # Check if we got the requested number
        if len(mcqs) < input_data.num_questions:
            return JSONResponse(content={
                "mcqs": mcqs,
                "total": len(mcqs),
                "requested": input_data.num_questions,
                "message": f"Generated {len(mcqs)} out of {input_data.num_questions} requested questions. Try providing more text content for additional questions."
            })
        
        return JSONResponse(content={
            "mcqs": mcqs,
            "total": len(mcqs),
            "requested": input_data.num_questions,
            "message": "MCQs generated successfully"
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating MCQs: {str(e)}")


@app.post("/generate_mcqs_from_pdf")
async def generate_mcqs_from_pdf(
    file: UploadFile = File(...),
    num_questions: int = Form(5)
):
    """
    Generate MCQs directly from uploaded PDF.
    
    Args:
        file: PDF file
        num_questions: Number of questions to generate (from form data)
    
    Returns:
        List of generated MCQs
    """
    if not file.filename or not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="File must be a PDF")
    
    if num_questions < 1 or num_questions > 50:
        raise HTTPException(status_code=400, detail="Number of questions must be between 1 and 50")
    
    try:
        # Save and extract text from PDF
        file_path = save_uploaded_pdf(file, "uploads")
        text = extract_text_from_pdf(file_path)
        
        # Clean up uploaded file
        if os.path.exists(file_path):
            os.remove(file_path)
        
        if not text:
            raise HTTPException(status_code=400, detail="Could not extract text from PDF")
        
        # Validate text length
        is_valid, error_msg = validate_text_input(text, min_length=100)
        if not is_valid:
            raise HTTPException(status_code=400, detail=error_msg)
        
        # Generate MCQs
        mcqs = question_generator.generate_mcqs(text, num_questions=num_questions)
        
        if not mcqs:
            raise HTTPException(
                status_code=500,
                detail="Failed to generate MCQs. Please try with different PDF."
            )
        
        return JSONResponse(content={
            "mcqs": mcqs,
            "total": len(mcqs),
            "message": "MCQs generated successfully from PDF"
        })
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {str(e)}")


@app.post("/download_mcqs")
async def download_mcqs(request: DownloadRequest):
    """
    Download MCQs as JSON or PDF.
    
    Args:
        request: DownloadRequest with mcqs list and format
    
    Returns:
        File download response
    """
    if request.format not in ["json", "pdf"]:
        raise HTTPException(status_code=400, detail="Format must be 'json' or 'pdf'")
    
    if not request.mcqs:
        raise HTTPException(status_code=400, detail="MCQs list cannot be empty")
    
    try:
        if request.format == "json":
            filepath = save_mcqs_to_json(request.mcqs, "downloads/mcqs.json")
            return FileResponse(
                filepath,
                media_type="application/json",
                filename="mcqs.json"
            )
        else:
            filepath = save_mcqs_to_pdf(request.mcqs, "downloads/mcqs.pdf")
            return FileResponse(
                filepath,
                media_type="application/pdf",
                filename="mcqs.pdf"
            )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating download file: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


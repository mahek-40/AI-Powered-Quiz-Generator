"""
PDF Reader Module
Extracts text from PDF files using PyPDF2 or pdfplumber
"""

import os
from typing import Optional
import PyPDF2
import pdfplumber


def extract_text_from_pdf(pdf_path: str, use_pdfplumber: bool = True) -> Optional[str]:
    """
    Extract text from a PDF file.
    
    Args:
        pdf_path: Path to the PDF file
        use_pdfplumber: If True, use pdfplumber; otherwise use PyPDF2
    
    Returns:
        Extracted text as string, or None if extraction fails
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    text = ""
    
    try:
        if use_pdfplumber:
            # Try pdfplumber first (better for complex PDFs)
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        else:
            # Fallback to PyPDF2
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
        
        return text.strip() if text else None
    
    except Exception as e:
        # If pdfplumber fails, try PyPDF2 as fallback
        if use_pdfplumber:
            try:
                with open(pdf_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    for page in pdf_reader.pages:
                        text += page.extract_text() + "\n"
                return text.strip() if text else None
            except Exception as e2:
                raise Exception(f"Failed to extract text from PDF: {str(e2)}")
        else:
            raise Exception(f"Failed to extract text from PDF: {str(e)}")


def save_uploaded_pdf(uploaded_file, save_path: str) -> str:
    """
    Save an uploaded PDF file to disk.
    
    Args:
        uploaded_file: FastAPI UploadFile object
        save_path: Directory path to save the file
    
    Returns:
        Full path to the saved file
    """
    os.makedirs(save_path, exist_ok=True)
    file_path = os.path.join(save_path, uploaded_file.filename)
    
    with open(file_path, "wb") as buffer:
        content = uploaded_file.file.read()
        buffer.write(content)
    
    return file_path


"""
Utility Functions
Helper functions for the quiz generator
"""

import json
import os
from typing import List, Dict, Tuple
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.units import inch


def save_mcqs_to_json(mcqs: List[Dict], filepath: str) -> str:
    """
    Save MCQs to a JSON file.
    
    Args:
        mcqs: List of MCQ dictionaries
        filepath: Path to save the JSON file
    
    Returns:
        Path to saved file
    """
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(mcqs, f, indent=2, ensure_ascii=False)
    
    return filepath


def save_mcqs_to_pdf(mcqs: List[Dict], filepath: str) -> str:
    """
    Save MCQs to a PDF file.
    
    Args:
        mcqs: List of MCQ dictionaries
        filepath: Path to save the PDF file
    
    Returns:
        Path to saved file
    """
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
    
    doc = SimpleDocTemplate(filepath, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []
    
    # Title
    title = Paragraph("Generated Quiz Questions", styles['Title'])
    story.append(title)
    story.append(Spacer(1, 0.2*inch))
    
    # Add each MCQ
    for i, mcq in enumerate(mcqs, 1):
        # Question number and text
        question_text = f"<b>Question {i}:</b> {mcq['question']}"
        story.append(Paragraph(question_text, styles['Normal']))
        story.append(Spacer(1, 0.1*inch))
        
        # Options
        for letter, option in mcq['options'].items():
            option_text = f"{letter}. {option}"
            story.append(Paragraph(option_text, styles['Normal']))
        
        # Don't show correct answer - it's a quiz!
        # Correct answer is stored in mcq['correct_answer'] but not displayed
        story.append(Spacer(1, 0.2*inch))
    
    doc.build(story)
    return filepath


def validate_text_input(text: str, min_length: int = 100) -> Tuple[bool, str]:
    """
    Validate text input for MCQ generation.
    
    Args:
        text: Input text
        min_length: Minimum required text length
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not text or not text.strip():
        return False, "Text input is empty"
    
    if len(text.strip()) < min_length:
        return False, f"Text is too short. Minimum {min_length} characters required."
    
    return True, ""


def format_mcqs_for_display(mcqs: List[Dict]) -> List[Dict]:
    """
    Format MCQs for frontend display.
    
    Args:
        mcqs: List of MCQ dictionaries
    
    Returns:
        Formatted list of MCQs
    """
    return mcqs  # Already in correct format


@echo off
echo Installing dependencies for AI Powered Quiz Generator...
echo.

python -m pip install --upgrade pip
echo.

python -m pip install fastapi
python -m pip install "uvicorn[standard]"
python -m pip install python-multipart
python -m pip install nltk
python -m pip install PyPDF2
python -m pip install pdfplumber
python -m pip install reportlab
python -m pip install jinja2
python -m pip install pydantic
python -m pip install "numpy<2.0.0"

echo.
echo Installation complete!
echo.
echo Testing imports...
python -c "import fastapi; print('FastAPI: OK')"
python -c "import uvicorn; print('Uvicorn: OK')"
python -c "import nltk; print('NLTK: OK')"
echo.
echo You can now run: python api.py
pause


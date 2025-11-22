@echo off
echo ========================================
echo   AI Powered Quiz Generator
echo   Starting Server...
echo ========================================
echo.
cd /d "%~dp0"
echo Current directory: %CD%
echo.
echo Checking Python...
python --version
echo.
echo Starting server on http://localhost:8000
echo.
echo Press Ctrl+C to stop the server
echo.
python api.py
pause


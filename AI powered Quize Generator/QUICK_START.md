# 🚀 Quick Start Guide - AI Powered Quiz Generator

## Easy Steps to Run the Project

### Step 1: Open Terminal/Command Prompt
- **Windows**: Press `Win + R`, type `cmd` or `powershell`, press Enter
- **Mac/Linux**: Open Terminal app

### Step 2: Navigate to Project Folder
```bash
cd "C:\Users\Mahek\OneDrive\Desktop\AI powered Quize Generator"
```

### Step 3: Install Dependencies (First Time Only)
```bash
pip install -r requirements.txt
```

### Step 4: Start the Server
```bash
python api.py
```

### Step 5: Open Your Browser
Once you see "Uvicorn running on http://0.0.0.0:8000", open:
```
http://localhost:8000
```

---

## Alternative: One-Line Commands

### Windows (PowerShell):
```powershell
cd "C:\Users\Mahek\OneDrive\Desktop\AI powered Quize Generator"; python api.py
```

### Mac/Linux:
```bash
cd "/path/to/AI powered Quize Generator" && python api.py
```

---

## Troubleshooting

### If you see "Module not found" error:
```bash
pip install -r requirements.txt
```

### If port 8000 is already in use:
Edit `api.py` and change the port:
```python
uvicorn.run(app, host="0.0.0.0", port=8001)  # Change 8000 to 8001
```

### To stop the server:
Press `Ctrl + C` in the terminal

---

## What You'll See

1. **Terminal Output**: Server starting messages
2. **Browser**: Beautiful quiz generator interface
3. **Features**: 
   - Upload PDF or paste text
   - Generate MCQs
   - Download as JSON or PDF

---

**That's it! You're ready to generate quizzes! 🎓**


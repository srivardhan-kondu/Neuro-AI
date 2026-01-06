# NeuroAI - Developer Setup Guide

## 🚀 Quick Start for Developers

This guide will help you set up and run the NeuroAI emotion detection system on your machine in **under 10 minutes**.

---

## 📋 Prerequisites

- **macOS, Linux, or Windows** (with WSL)
- **Python 3.11** (required for TensorFlow compatibility)
- **Git** (for cloning the repository)
- **8GB RAM minimum** (16GB recommended)
- **5GB free disk space**

---

## ⚡ Quick Setup (5 Steps)

### Step 1: Clone/Download the Project

```bash
# If using Git
git clone <your-repo-url>
cd EEG

# Or download and extract the ZIP file
cd EEG
```

### Step 2: Install Python 3.11

**macOS:**
```bash
brew install python@3.11
```

**Ubuntu/Debian:**
```bash
sudo apt update
sudo apt install python3.11 python3.11-venv
```

**Windows (WSL):**
```bash
sudo apt update
sudo apt install python3.11 python3.11-venv
```

### Step 3: Create Virtual Environment

```bash
# Create virtual environment with Python 3.11
python3.11 -m venv venv

# Activate virtual environment
source venv/bin/activate  # macOS/Linux
# OR
venv\Scripts\activate  # Windows
```

### Step 4: Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install all dependencies (this takes 2-3 minutes)
pip install tensorflow numpy pandas scipy matplotlib seaborn Pillow scikit-learn h5py pywavelets mne streamlit

# Optional: Install API dependencies
pip install fastapi uvicorn python-multipart
```

### Step 5: Run the Demo

```bash
# Generate demo dataset (80 synthetic EEG images)
python scripts/generate_demo_dataset.py

# Train quick demo model (2-3 minutes)
python scripts/quick_train.py

# Run Streamlit app
streamlit run app.py
```

**🎉 Done! Open http://localhost:8501 in your browser**

---

## 📖 Detailed Setup Instructions

### Option A: Using the Setup Script (Recommended)

```bash
# Make setup script executable
chmod +x setup.sh

# Run setup
./setup.sh

# Follow the prompts
```

### Option B: Manual Setup

#### 1. Verify Python Version

```bash
python3.11 --version
# Should show: Python 3.11.x
```

If Python 3.11 is not installed, install it first (see Step 2 above).

#### 2. Set Up Virtual Environment

```bash
# Navigate to project directory
cd /path/to/EEG

# Create virtual environment
python3.11 -m venv venv

# Activate it
source venv/bin/activate

# Verify activation (should show venv path)
which python
```

#### 3. Install Core Dependencies

```bash
# Install in order (recommended)
pip install numpy==2.4.0
pip install tensorflow==2.20.0
pip install pandas scipy matplotlib seaborn
pip install Pillow scikit-learn h5py pywavelets
pip install mne streamlit
```

#### 4. Verify Installation

```bash
# Test imports
python -c "import tensorflow as tf; print('TensorFlow:', tf.__version__)"
python -c "import streamlit; print('Streamlit:', streamlit.__version__)"
python -c "import mne; print('MNE:', mne.__version__)"
```

Expected output:
```
TensorFlow: 2.20.0
Streamlit: 1.52.2
MNE: 1.11.0
```

---

## 🎯 Running the Application

### Method 1: Streamlit Web Interface (Recommended)

```bash
# Activate environment
source venv/bin/activate

# Run Streamlit app
streamlit run app.py

# Open browser to http://localhost:8501
```

**Features:**
- Upload EEG images
- Get instant predictions
- View confidence scores
- Track prediction history

### Method 2: FastAPI REST API

```bash
# Activate environment
source venv/bin/activate

# Run API server
python api.py

# Access API docs at http://localhost:8000/docs
```

**Test API:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@examples/demo_prediction.png"
```

### Method 3: Command Line Inference

```bash
# Activate environment
source venv/bin/activate

# Run prediction on image
python src/inference.py examples/demo_prediction.png
```

### Method 4: Docker (Production)

```bash
# Build Docker image
docker build -t neuroai:latest .

# Run container
docker run -p 8501:8501 neuroai:latest

# Or use Docker Compose
docker-compose up -d
```

---

## 🧪 Testing the System

### Quick Test (1 minute)

```bash
# Activate environment
source venv/bin/activate

# Run complete demo
python scripts/demo_complete.py
```

Expected output:
```
✓ Generated EEG data: (32, 384)
✓ Preprocessed: (32, 384)
✓ Spectrogram saved
🎯 Predicted Emotion: Calm
📊 Confidence: 28.9%
```

### Test Individual Modules

```bash
# Test preprocessing
python src/preprocessing.py

# Test image generation
python src/image_generator.py

# Test model architecture
python src/model.py
```

---

## 📊 Training Your Own Model

### Using Demo Data (Quick - 5 minutes)

```bash
# 1. Generate demo dataset
python scripts/generate_demo_dataset.py

# 2. Quick training (5 epochs)
python scripts/quick_train.py

# 3. Run app
streamlit run app.py
```

### Using Real DEAP Data (Production - 2 hours)

```bash
# 1. Download DEAP dataset
# See DATASET_GUIDE.md for instructions
# Place .dat files in data/DEAP/

# 2. Process DEAP data (first 5 subjects for testing)
python scripts/process_deap_dataset.py --subjects 1 2 3 4 5

# 3. Train model
python src/train.py generated_images/dataset_info.json

# 4. Evaluate model
python scripts/evaluate_model.py \
  --dataset generated_images/dataset_info.json \
  --output evaluation

# 5. Run app
streamlit run app.py
```

---

## 🐛 Troubleshooting

### Issue 1: Python 3.11 Not Found

**Solution:**
```bash
# macOS
brew install python@3.11

# Ubuntu/Debian
sudo apt install python3.11 python3.11-venv

# Verify
python3.11 --version
```

### Issue 2: TensorFlow Installation Fails

**Solution:**
```bash
# Make sure you're using Python 3.11
python --version

# Try installing with specific version
pip install tensorflow==2.20.0

# If still fails, check Python version compatibility
```

### Issue 3: Port 8501 Already in Use

**Solution:**
```bash
# Find process using port
lsof -i :8501

# Kill the process
kill -9 <PID>

# Or use different port
streamlit run app.py --server.port=8502
```

### Issue 4: Model Not Found Error

**Solution:**
```bash
# Train the model first
python scripts/quick_train.py

# Verify model exists
ls -lh models/emotion_classifier.h5
```

### Issue 5: Out of Memory During Training

**Solution:**
Edit `src/config.py`:
```python
BATCH_SIZE = 8  # Reduce from 32
```

### Issue 6: Import Errors

**Solution:**
```bash
# Make sure virtual environment is activated
source venv/bin/activate

# Reinstall dependencies
pip install -r requirements.txt
```

---

## 📁 Project Structure Overview

```
EEG/
├── app.py                 # Streamlit web interface
├── api.py                 # FastAPI REST API
├── requirements.txt       # Python dependencies
│
├── src/                   # Core modules
│   ├── config.py          # Configuration
│   ├── preprocessing.py   # EEG preprocessing
│   ├── image_generator.py # Image generation
│   ├── model.py           # CNN architecture
│   ├── train.py           # Training pipeline
│   └── inference.py       # Prediction system
│
├── scripts/               # Utility scripts
│   ├── generate_demo_dataset.py
│   ├── quick_train.py
│   ├── process_deap_dataset.py
│   └── evaluate_model.py
│
├── models/                # Trained models (created after training)
├── generated_images/      # Training images (created by scripts)
└── examples/              # Example images
```

---

## 🎓 Usage Examples

### Example 1: Upload and Predict (Web UI)

1. Run `streamlit run app.py`
2. Open http://localhost:8501
3. Click "Browse files"
4. Upload an EEG spectrogram image
5. Click "🔮 Predict Emotion"
6. View results!

### Example 2: API Prediction (Python)

```python
import requests

url = "http://localhost:8000/predict"
files = {"file": open("examples/demo_prediction.png", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

### Example 3: Batch Processing

```python
from src.inference import EmotionPredictor
import glob

predictor = EmotionPredictor()
images = glob.glob("generated_images/*/*.png")

for img_path in images[:10]:
    result = predictor.predict(img_path)
    print(f"{img_path}: {result['emotion']} ({result['confidence']:.1%})")
```

---

## 🚀 Deployment Options

### Local Development
```bash
streamlit run app.py
```

### Docker
```bash
docker-compose up -d
```

### Cloud Platforms
- **Streamlit Cloud**: Free hosting (see DEPLOYMENT.md)
- **Heroku**: `git push heroku main`
- **AWS/GCP**: See DEPLOYMENT.md for details

---

## 📚 Additional Resources

- **Main Documentation**: [README.md](README.md)
- **Dataset Guide**: [DATASET_GUIDE.md](DATASET_GUIDE.md)
- **Quick Reference**: [QUICK_REFERENCE.md](QUICK_REFERENCE.md)
- **Deployment Guide**: [DEPLOYMENT.md](DEPLOYMENT.md)
- **TensorFlow Setup**: [TENSORFLOW_INSTALL.md](TENSORFLOW_INSTALL.md)

---

## ✅ Verification Checklist

After setup, verify everything works:

- [ ] Python 3.11 installed
- [ ] Virtual environment created and activated
- [ ] All dependencies installed
- [ ] Demo dataset generated (80 images)
- [ ] Model trained successfully
- [ ] Streamlit app runs without errors
- [ ] Prediction works correctly
- [ ] Can upload and predict emotions

---

## 🆘 Getting Help

If you encounter issues:

1. **Check this guide** - Most common issues are covered
2. **Review error messages** - They usually indicate the problem
3. **Check Python version** - Must be 3.11
4. **Verify virtual environment** - Should be activated
5. **Check file paths** - Use absolute paths if needed

---

## 🎉 Success!

If you see this output, you're all set:

```
✓ Model loaded successfully
✓ Configurations loaded successfully

🎯 Predicted Emotion: Calm
📊 Confidence: 28.9%

Streamlit app: http://localhost:8501
```

**Congratulations! NeuroAI is running on your machine!** 🧠✨

---

## 📞 Quick Commands Reference

```bash
# Activate environment
source venv/bin/activate

# Run Streamlit app
streamlit run app.py

# Run FastAPI
python api.py

# Run demo
python scripts/demo_complete.py

# Generate demo data
python scripts/generate_demo_dataset.py

# Quick train
python scripts/quick_train.py

# Process DEAP data
python scripts/process_deap_dataset.py --subjects 1 2 3

# Evaluate model
python scripts/evaluate_model.py --dataset <path> --output evaluation
```

---

**Happy Coding! 🚀**

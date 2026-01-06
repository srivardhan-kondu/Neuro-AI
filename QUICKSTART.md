# NeuroAI - Quick Start for Developers

## 🚀 One-Command Setup

```bash
# Clone/download the project, then run:
./setup_automated.sh
```

That's it! The script will:
1. ✓ Check Python 3.11
2. ✓ Create virtual environment
3. ✓ Install all dependencies
4. ✓ Generate demo dataset
5. ✓ Set up directories

**Time**: ~3-5 minutes

---

## 📖 Manual Setup (5 Steps)

### 1. Install Python 3.11

**macOS:**
```bash
brew install python@3.11
```

**Ubuntu/Linux:**
```bash
sudo apt install python3.11 python3.11-venv
```

### 2. Create Virtual Environment

```bash
python3.11 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install tensorflow numpy pandas scipy matplotlib seaborn Pillow scikit-learn h5py pywavelets mne streamlit
```

### 4. Generate Demo Data

```bash
python scripts/generate_demo_dataset.py
```

### 5. Train Model

```bash
python scripts/quick_train.py
```

---

## 🎯 Run the Application

### Option 1: Streamlit Web UI
```bash
streamlit run app.py
# Open http://localhost:8501
```

### Option 2: FastAPI Server
```bash
python api.py
# Open http://localhost:8000/docs
```

### Option 3: Command Line Demo
```bash
python scripts/demo_complete.py
```

---

## ✅ Verify Installation

```bash
# Test all modules
python src/preprocessing.py
python src/image_generator.py
python src/model.py

# Run complete demo
python scripts/demo_complete.py
```

Expected output:
```
🎯 Predicted Emotion: Calm
📊 Confidence: 28.9%
✓ DEMO COMPLETE!
```

---

## 🐛 Troubleshooting

### Python 3.11 not found?
```bash
# macOS
brew install python@3.11

# Ubuntu
sudo apt install python3.11
```

### Port 8501 in use?
```bash
# Kill existing process
lsof -i :8501
kill -9 <PID>

# Or use different port
streamlit run app.py --server.port=8502
```

### Model not found?
```bash
# Train the model first
python scripts/quick_train.py
```

---

## 📚 Full Documentation

- **Complete Setup**: [SETUP_GUIDE.md](SETUP_GUIDE.md)
- **Main Guide**: [README.md](README.md)
- **Quick Reference**: [QUICK_REFERENCE.md](QUICK_REFERENCE.md)
- **Deployment**: [DEPLOYMENT.md](DEPLOYMENT.md)

---

## 🎉 Success Checklist

- [ ] Python 3.11 installed
- [ ] Virtual environment activated
- [ ] Dependencies installed
- [ ] Demo dataset generated
- [ ] Model trained
- [ ] Streamlit app running
- [ ] Can make predictions

**All done? You're ready to use NeuroAI!** 🧠✨

---

## 📞 Quick Commands

```bash
# Activate environment
source venv/bin/activate

# Run Streamlit
streamlit run app.py

# Run API
python api.py

# Run demo
python scripts/demo_complete.py
```

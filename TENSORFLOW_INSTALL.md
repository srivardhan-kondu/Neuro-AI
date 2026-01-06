# TensorFlow Installation Guide for NeuroAI

## ⚠️ Important: Python Version Compatibility

**TensorFlow 2.9+ requires Python 3.8 - 3.11**

Your current Python version (3.14) is too new for TensorFlow. You have two options:

---

## Option 1: Use Python 3.11 (Recommended)

### Step 1: Install Python 3.11

```bash
# Using Homebrew
brew install python@3.11
```

### Step 2: Create Virtual Environment with Python 3.11

```bash
cd "/Users/srivardhan/EEG "

# Remove existing venv
rm -rf venv

# Create new venv with Python 3.11
python3.11 -m venv venv

# Activate venv
source venv/bin/activate

# Verify Python version
python --version  # Should show Python 3.11.x
```

### Step 3: Install All Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install TensorFlow and other dependencies
pip install tensorflow>=2.9.0
pip install numpy pandas scipy matplotlib seaborn Pillow scikit-learn h5py pywavelets mne streamlit
```

---

## Option 2: Use Conda (Alternative)

### Step 1: Install Miniconda/Anaconda

Download from: https://docs.conda.io/en/latest/miniconda.html

### Step 2: Create Conda Environment

```bash
cd "/Users/srivardhan/EEG "

# Create environment with Python 3.11
conda create -n neuroai python=3.11 -y

# Activate environment
conda activate neuroai
```

### Step 3: Install Dependencies

```bash
# Install TensorFlow
pip install tensorflow>=2.9.0

# Install other packages
pip install numpy pandas scipy matplotlib seaborn Pillow scikit-learn h5py pywavelets mne streamlit
```

---

## Verification

After installation, verify TensorFlow works:

```bash
python -c "import tensorflow as tf; print('TensorFlow version:', tf.__version__)"
```

Expected output:
```
TensorFlow version: 2.x.x
```

---

## Current Status

✅ **Working (Python 3.14)**:
- Preprocessing module
- Image generation module
- Dataset loader
- All EEG processing functions

❌ **Not Working (Python 3.14)**:
- Model architecture (requires TensorFlow)
- Training script (requires TensorFlow)
- Inference (requires TensorFlow)
- Streamlit app (requires trained model)

---

## Quick Start After TensorFlow Installation

```bash
# Activate environment
source venv/bin/activate  # or: conda activate neuroai

# Test model architecture
cd src
python model.py

# Test training (requires dataset)
python train.py ../generated_images/dataset_info.json

# Run Streamlit app
cd ..
streamlit run app.py
```

---

## Alternative: Use Google Colab

If you don't want to manage Python versions locally, you can use Google Colab:

1. Upload project files to Google Drive
2. Open a new Colab notebook
3. Mount Drive and navigate to project
4. TensorFlow is pre-installed in Colab
5. Run training and save model
6. Download trained model for local inference

---

## Next Steps

1. **Install Python 3.11** (Option 1 recommended)
2. **Recreate virtual environment** with Python 3.11
3. **Install TensorFlow** and dependencies
4. **Download DEAP dataset** (see DATASET_GUIDE.md)
5. **Generate training images**
6. **Train model**
7. **Run Streamlit app**

---

For questions, see [README.md](README.md) or [QUICK_REFERENCE.md](QUICK_REFERENCE.md)

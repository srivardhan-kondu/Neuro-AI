#!/bin/bash

# NeuroAI - Automated Setup Script for Developers
# This script automates the entire setup process

set -e  # Exit on error

echo "======================================================================"
echo "  NeuroAI - Automated Setup"
echo "======================================================================"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_info() {
    echo -e "${YELLOW}ℹ $1${NC}"
}

# Step 1: Check Python 3.11
echo "[1/7] Checking Python 3.11..."
if command -v python3.11 &> /dev/null; then
    PYTHON_VERSION=$(python3.11 --version)
    print_success "Python 3.11 found: $PYTHON_VERSION"
else
    print_error "Python 3.11 not found!"
    print_info "Please install Python 3.11 first:"
    print_info "  macOS: brew install python@3.11"
    print_info "  Ubuntu: sudo apt install python3.11 python3.11-venv"
    exit 1
fi

# Step 2: Create virtual environment
echo ""
echo "[2/7] Creating virtual environment..."
if [ -d "venv" ]; then
    print_info "Virtual environment already exists. Removing..."
    rm -rf venv
fi

python3.11 -m venv venv
print_success "Virtual environment created"

# Step 3: Activate virtual environment
echo ""
echo "[3/7] Activating virtual environment..."
source venv/bin/activate
print_success "Virtual environment activated"

# Step 4: Upgrade pip
echo ""
echo "[4/7] Upgrading pip..."
pip install --upgrade pip --quiet
print_success "Pip upgraded"

# Step 5: Install dependencies
echo ""
echo "[5/7] Installing dependencies (this may take 2-3 minutes)..."
print_info "Installing TensorFlow..."
pip install tensorflow --quiet

print_info "Installing scientific libraries..."
pip install numpy pandas scipy matplotlib seaborn --quiet

print_info "Installing ML libraries..."
pip install Pillow scikit-learn h5py pywavelets --quiet

print_info "Installing EEG and UI libraries..."
pip install mne streamlit --quiet

print_success "All dependencies installed"

# Step 6: Create necessary directories
echo ""
echo "[6/7] Creating project directories..."
mkdir -p models data/DEAP data/SEED generated_images examples evaluation
print_success "Directories created"

# Step 7: Generate demo dataset
echo ""
echo "[7/7] Generating demo dataset..."
python scripts/generate_demo_dataset.py

print_success "Demo dataset generated (80 images)"

# Final summary
echo ""
echo "======================================================================"
echo "  Setup Complete!"
echo "======================================================================"
echo ""
print_success "NeuroAI is ready to use!"
echo ""
echo "Next steps:"
echo ""
echo "1. Train quick demo model (2-3 minutes):"
echo "   python scripts/quick_train.py"
echo ""
echo "2. Run Streamlit app:"
echo "   streamlit run app.py"
echo ""
echo "3. Or run FastAPI server:"
echo "   python api.py"
echo ""
echo "4. Or run complete demo:"
echo "   python scripts/demo_complete.py"
echo ""
echo "======================================================================"
echo "Documentation:"
echo "  - Setup Guide: SETUP_GUIDE.md"
echo "  - Main Guide: README.md"
echo "  - Quick Reference: QUICK_REFERENCE.md"
echo "======================================================================"
echo ""
print_info "Don't forget to activate the virtual environment:"
print_info "  source venv/bin/activate"
echo ""

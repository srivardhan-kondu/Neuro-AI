#!/bin/bash

# NeuroAI Quick Start Script
# This script helps you get started with the NeuroAI system

echo "=================================="
echo "  NeuroAI - Quick Start Setup"
echo "=================================="
echo ""

# Check Python version
echo "[1/5] Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python version: $python_version"
echo ""

# Install dependencies
echo "[2/5] Installing dependencies..."
read -p "Install Python packages? (y/n): " install_deps
if [ "$install_deps" = "y" ]; then
    pip3 install -r requirements.txt
    echo "✓ Dependencies installed"
else
    echo "⊘ Skipped dependency installation"
fi
echo ""

# Create necessary directories
echo "[3/5] Creating directories..."
mkdir -p data/DEAP data/SEED generated_images examples models
echo "✓ Directories created"
echo ""

# Check for dataset
echo "[4/5] Checking for datasets..."
deap_count=$(ls -1 data/DEAP/*.dat 2>/dev/null | wc -l)
if [ "$deap_count" -gt 0 ]; then
    echo "✓ Found $deap_count DEAP dataset files"
else
    echo "⚠ No DEAP dataset files found"
    echo "  Please download DEAP dataset and place .dat files in data/DEAP/"
    echo "  See DATASET_GUIDE.md for instructions"
fi
echo ""

# Display next steps
echo "[5/5] Setup complete!"
echo ""
echo "=================================="
echo "  Next Steps"
echo "=================================="
echo ""
echo "1. Download DEAP dataset (if not done):"
echo "   See DATASET_GUIDE.md for instructions"
echo ""
echo "2. Generate image dataset:"
echo "   cd src"
echo "   python -c \"from dataset_loader import generate_image_dataset_from_deap; generate_image_dataset_from_deap(subject_ids=range(1, 6))\""
echo ""
echo "3. Train the model:"
echo "   python train.py ../generated_images/dataset_info.json"
echo ""
echo "4. Run Streamlit app:"
echo "   cd .."
echo "   streamlit run app.py"
echo ""
echo "=================================="
echo "For more information, see README.md"
echo "=================================="

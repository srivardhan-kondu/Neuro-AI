# NeuroAI — EEG Emotion Detection System

![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.52-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Production--Ready-brightgreen.svg)

A production-ready deep learning system that predicts emotions from EEG brain-wave images using convolutional neural networks.

---

## 🚀 Quick Start for Developers

**Get started in 3 minutes:**

```bash
# 1. Run automated setup
./setup_automated.sh

# 2. Train demo model
python scripts/quick_train.py

# 3. Launch app
streamlit run app.py
```

**📖 Detailed Instructions**: See [QUICKSTART.md](QUICKSTART.md) or [SETUP_GUIDE.md](SETUP_GUIDE.md)

---

## 🎯 Features

- **EEG Signal Processing**: Complete preprocessing pipeline with filtering, artifact removal, and normalization
- **Image Generation**: Convert EEG signals to spectrograms and waveform plots
- **Deep Learning**: EfficientNetB0-based CNN for emotion classification
- **4 Emotion Classes**: Happy, Calm, Sad, Angry
- **Web Interface**: Beautiful Streamlit app for easy predictions
- **Dataset Support**: Compatible with DEAP and SEED datasets

## 🚀 Quick Start

### Installation

1. **Clone or download this project**

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

### Running the Streamlit App

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 📊 Dataset Setup

### Option 1: DEAP Dataset (Recommended)

1. **Download DEAP dataset**:
   - Visit: https://www.eecs.qmul.ac.uk/mmv/datasets/deap/
   - Request access and download the preprocessed Python pickle files
   - You need files: `s01.dat` through `s32.dat`

2. **Place files in the data directory**:
```bash
mkdir -p data/DEAP
# Move downloaded .dat files to data/DEAP/
```

### Option 2: SEED Dataset

1. **Download SEED dataset**:
   - Visit: https://bcmi.sjtu.edu.cn/home/seed/
   - Download the dataset files

2. **Place files in the data directory**:
```bash
mkdir -p data/SEED
# Move downloaded files to data/SEED/
```

For detailed instructions, see [DATASET_GUIDE.md](DATASET_GUIDE.md)

## 🎓 Training the Model

### Step 1: Generate Image Dataset

```bash
cd src
python -c "from dataset_loader import generate_image_dataset_from_deap; generate_image_dataset_from_deap(subject_ids=range(1, 6))"
```

This will:
- Process EEG data from subjects 1-5
- Generate spectrogram images
- Save images in `generated_images/` directory
- Create `dataset_info.json`

**Note**: Processing all 32 subjects takes time. Start with 5 subjects for testing.

### Step 2: Train the Model

```bash
python train.py ../generated_images/dataset_info.json
```

Training parameters:
- **Epochs**: 50 (initial) + 20 (fine-tuning)
- **Batch Size**: 32
- **Optimizer**: Adam
- **Architecture**: EfficientNetB0

The trained model will be saved to `models/emotion_classifier.h5`

## 🔮 Making Predictions

### Using Streamlit App (Recommended)

```bash
streamlit run app.py
```

1. Upload an EEG brain-wave image (PNG/JPEG)
2. Click "Predict Emotion"
3. View results with confidence scores

### Using Command Line

```bash
cd src
python inference.py path/to/eeg_image.png
```

### Using Python API

```python
from src.inference import EmotionPredictor

# Initialize predictor
predictor = EmotionPredictor()

# Predict emotion
result = predictor.predict('path/to/eeg_image.png', return_all_probabilities=True)

print(f"Emotion: {result['emotion']}")
print(f"Confidence: {result['confidence']:.2%}")
```

## 📁 Project Structure

```
EEG/
├── app.py                          # Streamlit web interface
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── DATASET_GUIDE.md               # Dataset download instructions
│
├── src/                           # Source code
│   ├── config.py                  # Configuration parameters
│   ├── preprocessing.py           # EEG signal preprocessing
│   ├── image_generator.py         # EEG to image conversion
│   ├── dataset_loader.py          # Dataset handling
│   ├── model.py                   # CNN architecture
│   ├── train.py                   # Training script
│   └── inference.py               # Prediction pipeline
│
├── models/                        # Saved models (created during training)
│   ├── emotion_classifier.h5      # Trained model weights
│   ├── label_mapping.json         # Emotion label mappings
│   └── preprocessing_config.json  # Preprocessing configuration
│
├── data/                          # Datasets (user downloads)
│   ├── DEAP/                      # DEAP dataset files
│   └── SEED/                      # SEED dataset files
│
├── generated_images/              # Training images (created during training)
│   ├── Happy/
│   ├── Calm/
│   ├── Sad/
│   └── Angry/
│
└── examples/                      # Example EEG images
```

## 🧪 Testing Individual Modules

### Test Preprocessing
```bash
cd src
python preprocessing.py
```

### Test Image Generation
```bash
cd src
python image_generator.py
```

### Test Model Architecture
```bash
cd src
python model.py
```

## 🎨 Emotion Mapping

### DEAP Dataset
Uses valence-arousal model:
- **High Valence + High Arousal** → Happy
- **High Valence + Low Arousal** → Calm
- **Low Valence + Low Arousal** → Sad
- **Low Valence + High Arousal** → Angry

### SEED Dataset
Direct mapping:
- **Positive** → Happy
- **Neutral** → Calm
- **Negative** → Sad

## ⚙️ Configuration

Edit `src/config.py` to customize:

- **Image size**: Default 224x224
- **Batch size**: Default 32
- **Learning rate**: Default 0.001
- **Filter frequencies**: Default 0.5-50 Hz
- **Window size**: Default 3 seconds

## 📈 Model Performance

The model uses:
- **Architecture**: EfficientNetB0 (transfer learning)
- **Input**: 224x224 RGB images
- **Output**: 4 emotion classes
- **Metrics**: Accuracy, Precision, Recall

Expected performance (depends on dataset size):
- Training accuracy: 70-85%
- Validation accuracy: 65-80%

## 🐛 Troubleshooting

### Model not found error
```
⚠️ Model not found: models/emotion_classifier.h5
```
**Solution**: Train the model first using `python src/train.py`

### Dataset not found error
```
FileNotFoundError: DEAP file not found
```
**Solution**: Download DEAP dataset and place in `data/DEAP/` directory

### Memory error during training
**Solution**: Reduce batch size in `src/config.py` or process fewer subjects

## 📚 Requirements

- Python 3.8+
- TensorFlow 2.10+
- NumPy, Pandas, SciPy
- Matplotlib, Seaborn
- MNE (EEG processing)
- Streamlit
- Pillow
- scikit-learn

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Support for more EEG datasets
- Additional emotion classes
- Real-time EEG processing
- Mobile app interface

## 📄 License

MIT License - feel free to use for research and education

## 🙏 Acknowledgments

- DEAP Dataset: Koelstra et al.
- SEED Dataset: BCMI Lab, SJTU
- EfficientNet: Google Research

## 📧 Support

For issues or questions:
1. Check [DATASET_GUIDE.md](DATASET_GUIDE.md) for dataset setup
2. Review error messages carefully
3. Ensure all dependencies are installed

---

**Built with ❤️ for neuroscience and AI research**

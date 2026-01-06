# NeuroAI Quick Reference

## 🚀 Quick Commands

### Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Run setup script
./setup.sh
```

### Training Workflow
```bash
# 1. Generate images from DEAP data (subjects 1-5)
cd src
python -c "from dataset_loader import generate_image_dataset_from_deap; generate_image_dataset_from_deap(subject_ids=range(1, 6))"

# 2. Train model
python train.py ../generated_images/dataset_info.json

# 3. Back to root
cd ..
```

### Run Application
```bash
# Launch Streamlit app
streamlit run app.py
```

### Test Modules
```bash
cd src

# Test preprocessing
python preprocessing.py

# Test image generation
python image_generator.py

# Test model
python model.py

# Test inference (after training)
python inference.py path/to/image.png
```

---

## 📁 File Locations

| Component | File Path |
|-----------|-----------|
| **Streamlit App** | `app.py` |
| **Configuration** | `src/config.py` |
| **Preprocessing** | `src/preprocessing.py` |
| **Image Generation** | `src/image_generator.py` |
| **Dataset Loader** | `src/dataset_loader.py` |
| **Model Architecture** | `src/model.py` |
| **Training Script** | `src/train.py` |
| **Inference** | `src/inference.py` |
| **Trained Model** | `models/emotion_classifier.h5` |
| **Dataset** | `data/DEAP/*.dat` |
| **Generated Images** | `generated_images/` |

---

## 🎯 Emotion Labels

| ID | Emotion | DEAP Mapping |
|----|---------|--------------|
| 0 | Happy | High Valence + High Arousal |
| 1 | Calm | High Valence + Low Arousal |
| 2 | Sad | Low Valence + Low Arousal |
| 3 | Angry | Low Valence + High Arousal |

---

## ⚙️ Key Parameters

### EEG Processing
- **Sampling Rate**: 128 Hz
- **Filter Range**: 0.5 - 50 Hz
- **Window Size**: 3 seconds
- **Overlap**: 50%

### Model Training
- **Architecture**: EfficientNetB0
- **Image Size**: 224 × 224
- **Batch Size**: 32
- **Epochs**: 50 + 20 (fine-tune)
- **Learning Rate**: 0.001

### Dataset Split
- **Train**: 70%
- **Validation**: 20%
- **Test**: 10%

---

## 🔧 Common Modifications

### Change Batch Size
Edit `src/config.py`:
```python
BATCH_SIZE = 16  # Default: 32
```

### Change Number of Epochs
Edit `src/config.py`:
```python
EPOCHS = 100  # Default: 50
```

### Change Image Size
Edit `src/config.py`:
```python
IMAGE_SIZE = (256, 256)  # Default: (224, 224)
```

### Use Different Model
Edit `src/model.py`:
```python
from tensorflow.keras.applications import ResNet50
base_model = ResNet50(...)  # Instead of EfficientNetB0
```

---

## 📊 Expected File Sizes

| Item | Size |
|------|------|
| DEAP subject file | ~100-150 MB each |
| Generated image | ~50-100 KB each |
| Trained model | ~15-20 MB |
| Full DEAP dataset | ~3-4 GB |
| Generated images (5 subjects) | ~10-20 MB |
| Generated images (32 subjects) | ~60-100 MB |

---

## 🐛 Quick Troubleshooting

| Error | Solution |
|-------|----------|
| Model not found | Train model first: `python src/train.py` |
| DEAP file not found | Download dataset to `data/DEAP/` |
| Out of memory | Reduce `BATCH_SIZE` in config |
| Low accuracy | Use more subjects, train longer |
| Import error | Install dependencies: `pip install -r requirements.txt` |

---

## 📚 Documentation

- **Main Guide**: [README.md](README.md)
- **Dataset Setup**: [DATASET_GUIDE.md](DATASET_GUIDE.md)
- **Full Walkthrough**: See artifacts

---

## 🎓 Typical Workflow

1. **Download DEAP** → Place in `data/DEAP/`
2. **Generate Images** → Run dataset loader
3. **Train Model** → Run training script
4. **Launch App** → `streamlit run app.py`
5. **Upload Image** → Get emotion prediction!

---

**For detailed information, see [README.md](README.md)**

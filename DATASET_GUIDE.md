# EEG Dataset Download Guide

This guide provides detailed instructions for downloading and setting up the DEAP and SEED datasets for the NeuroAI emotion detection system.

## 📊 DEAP Dataset (Recommended)

### Overview
- **Name**: Database for Emotion Analysis using Physiological Signals
- **Subjects**: 32 participants
- **Trials**: 40 trials per subject (1,280 total)
- **Emotions**: Valence-Arousal ratings
- **Channels**: 32 EEG channels
- **Sampling Rate**: 128 Hz

### Download Instructions

#### Step 1: Request Access

1. Visit the DEAP dataset website:
   ```
   https://www.eecs.qmul.ac.uk/mmv/datasets/deap/
   ```

2. Click on "Download" or "Request Access"

3. Fill out the request form with:
   - Your name
   - Email address
   - Institution/Organization
   - Purpose of use (e.g., "Research on emotion detection using deep learning")

4. Agree to the terms and conditions

5. Submit the form

#### Step 2: Receive Download Link

- You will receive an email with download instructions
- This usually takes 1-2 business days
- The email will contain a link to download the preprocessed data

#### Step 3: Download Files

1. Download the **preprocessed Python pickle files**:
   - Files are named: `s01.dat`, `s02.dat`, ..., `s32.dat`
   - Each file is approximately 100-150 MB
   - Total size: ~3-4 GB

2. **Recommended**: Start with a subset (e.g., subjects 1-5) for testing:
   - `s01.dat` through `s05.dat`
   - This is sufficient for initial training and testing

#### Step 4: Organize Files

1. Create the DEAP directory:
   ```bash
   mkdir -p data/DEAP
   ```

2. Move downloaded files:
   ```bash
   mv ~/Downloads/s*.dat data/DEAP/
   ```

3. Verify files:
   ```bash
   ls data/DEAP/
   # Should show: s01.dat s02.dat s03.dat ...
   ```

### File Format

Each `.dat` file contains:
```python
{
    'data': numpy array (40, 40, 8064)
            # (trials, channels, samples)
            # First 32 channels are EEG
    
    'labels': numpy array (40, 4)
              # (trials, ratings)
              # [valence, arousal, dominance, liking]
              # Scale: 1-9
}
```

### Expected Directory Structure

```
data/
└── DEAP/
    ├── s01.dat
    ├── s02.dat
    ├── s03.dat
    ├── s04.dat
    ├── s05.dat
    └── ... (up to s32.dat)
```

---

## 🌱 SEED Dataset (Alternative)

### Overview
- **Name**: SJTU Emotion EEG Dataset
- **Subjects**: 15 participants
- **Sessions**: 3 sessions per subject
- **Emotions**: Positive, Neutral, Negative
- **Channels**: 62 EEG channels
- **Sampling Rate**: 200 Hz (downsampled to 128 Hz)

### Download Instructions

#### Step 1: Visit Website

1. Go to the SEED dataset page:
   ```
   https://bcmi.sjtu.edu.cn/home/seed/
   ```

2. Navigate to "Downloads" section

#### Step 2: Request Access

1. Click on "SEED Dataset" download link

2. Fill out the application form:
   - Name
   - Email
   - Institution
   - Research purpose

3. Submit and wait for approval email

#### Step 3: Download Files

1. Download the preprocessed MATLAB files:
   - Files are in `.mat` format
   - Organized by subject and session

2. Total size: ~2-3 GB

#### Step 4: Organize Files

1. Create the SEED directory:
   ```bash
   mkdir -p data/SEED
   ```

2. Move downloaded files:
   ```bash
   mv ~/Downloads/SEED/* data/SEED/
   ```

### File Format

SEED files are in MATLAB `.mat` format and require `scipy.io.loadmat` to read.

**Note**: The `dataset_loader.py` module includes a template for SEED loading, but you may need to adjust it based on the actual file structure.

---

## 🔧 Verification

### Test DEAP Loading

```python
import pickle

# Load a sample file
with open('data/DEAP/s01.dat', 'rb') as f:
    data = pickle.load(f, encoding='latin1')

print("Data shape:", data['data'].shape)
print("Labels shape:", data['labels'].shape)
print("✓ DEAP data loaded successfully!")
```

### Test SEED Loading

```python
from scipy.io import loadmat

# Load a sample file
data = loadmat('data/SEED/subject_1_session_1.mat')

print("Keys:", data.keys())
print("✓ SEED data loaded successfully!")
```

---

## 📝 Dataset Comparison

| Feature | DEAP | SEED |
|---------|------|------|
| Subjects | 32 | 15 |
| Trials | 40 per subject | 15 per session |
| Emotions | Valence-Arousal (continuous) | 3 discrete classes |
| Channels | 32 | 62 |
| File Format | Python pickle (.dat) | MATLAB (.mat) |
| Ease of Use | ✓ Easier | Moderate |
| Recommended | ✓ Yes | Alternative |

---

## ⚠️ Important Notes

### DEAP Dataset
- **Preprocessing**: Files are already preprocessed (filtered, downsampled)
- **Baseline**: First 3 seconds of each trial are baseline (can be removed)
- **Channels**: First 32 channels are EEG, rest are peripheral signals
- **License**: Free for research use, cite the paper

### SEED Dataset
- **Language**: Documentation may be in Chinese
- **Format**: Requires MATLAB or scipy to read
- **Adaptation**: May need to modify `dataset_loader.py` for your specific files

---

## 📚 Citations

If you use these datasets, please cite:

### DEAP
```
Koelstra, S., Muhl, C., Soleymani, M., Lee, J. S., Yazdani, A., Ebrahimi, T., ... & Patras, I. (2012).
DEAP: A database for emotion analysis; using physiological signals.
IEEE transactions on affective computing, 3(1), 18-31.
```

### SEED
```
Zheng, W. L., & Lu, B. L. (2015).
Investigating critical frequency bands and channels for EEG-based emotion recognition with deep neural networks.
IEEE Transactions on Autonomous Mental Development, 7(3), 162-175.
```

---

## 🆘 Troubleshooting

### "Access request not approved"
- **Solution**: Wait 1-2 business days, check spam folder, or re-submit request

### "Files corrupted or won't load"
- **Solution**: Re-download files, verify file sizes, check Python version compatibility

### "Not enough disk space"
- **Solution**: Start with fewer subjects (5-10), or use external storage

### "Different file structure than expected"
- **Solution**: Inspect files manually and adjust `dataset_loader.py` accordingly

---

## ✅ Ready to Proceed

Once you have downloaded and organized the dataset files:

1. ✓ Files in `data/DEAP/` or `data/SEED/`
2. ✓ Verified files load correctly
3. ✓ Ready to generate image dataset

Next step: [Generate Image Dataset](README.md#-training-the-model)

---

**Need help?** Check the main [README.md](README.md) or review error messages carefully.

"""
Configuration file for NeuroAI Emotion Detection System
"""
import os

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
GENERATED_IMAGES_DIR = os.path.join(BASE_DIR, 'generated_images')

# Dataset paths
DEAP_DIR = os.path.join(DATA_DIR, 'DEAP')
SEED_DIR = os.path.join(DATA_DIR, 'SEED')

# Model paths
MODEL_PATH = os.path.join(MODELS_DIR, 'emotion_classifier.h5')
PREPROCESSING_CONFIG_PATH = os.path.join(MODELS_DIR, 'preprocessing_config.json')
LABEL_MAPPING_PATH = os.path.join(MODELS_DIR, 'label_mapping.json')

# Image generation parameters
IMAGE_SIZE = (224, 224)  # Input size for EfficientNet
IMAGE_FORMAT = 'png'
DPI = 100

# EEG preprocessing parameters
SAMPLING_RATE = 128  # Hz (DEAP default)
LOWCUT = 0.5  # Hz - High-pass filter
HIGHCUT = 50.0  # Hz - Low-pass filter
FILTER_ORDER = 5
WINDOW_SIZE = 3  # seconds
OVERLAP = 0.5  # 50% overlap between windows

# Emotion label mappings
# Standard 4-class emotion model
EMOTION_LABELS = {
    0: 'Happy',
    1: 'Calm',
    2: 'Sad',
    3: 'Angry'
}

# DEAP dataset emotion mapping (valence-arousal to discrete emotions)
# DEAP uses 1-9 scale for valence and arousal
DEAP_EMOTION_MAPPING = {
    'high_valence_high_arousal': 0,  # Happy
    'high_valence_low_arousal': 1,   # Calm
    'low_valence_low_arousal': 2,    # Sad
    'low_valence_high_arousal': 3    # Angry
}

# SEED dataset emotion mapping
SEED_EMOTION_MAPPING = {
    1: 0,   # Positive -> Happy
    0: 1,   # Neutral -> Calm
    -1: 2   # Negative -> Sad
}

# Model training parameters
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2
TEST_SPLIT = 0.1

# Data augmentation parameters
AUGMENTATION_CONFIG = {
    'rotation_range': 10,
    'width_shift_range': 0.1,
    'height_shift_range': 0.1,
    'zoom_range': 0.1,
    'horizontal_flip': False,  # Don't flip EEG images
    'fill_mode': 'nearest'
}

# EEG channels (DEAP 32 channels)
DEAP_CHANNELS = [
    'Fp1', 'AF3', 'F3', 'F7', 'FC5', 'FC1', 'C3', 'T7',
    'CP5', 'CP1', 'P3', 'P7', 'PO3', 'O1', 'Oz', 'Pz',
    'Fp2', 'AF4', 'Fz', 'F4', 'F8', 'FC6', 'FC2', 'Cz',
    'C4', 'T8', 'CP6', 'CP2', 'P4', 'P8', 'PO4', 'O2'
]

# Spectrogram parameters
NPERSEG = 256  # Length of each segment for STFT
NOVERLAP = 128  # Overlap between segments
NFFT = 512  # FFT points

# Model architecture
MODEL_ARCHITECTURE = 'EfficientNetB0'
INCLUDE_TOP = False
WEIGHTS = 'imagenet'
POOLING = 'avg'
DROPOUT_RATE = 0.5

# Inference parameters
CONFIDENCE_THRESHOLD = 0.5  # Minimum confidence for prediction

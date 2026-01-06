"""
Complete Demo - Generate Image and Predict
Shows the entire workflow from EEG data to emotion prediction
"""
import sys
import os
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocessing import preprocess_eeg
from image_generator import generate_multi_channel_spectrogram
from inference import EmotionPredictor
from config import SAMPLING_RATE, EMOTION_LABELS

print("=" * 70)
print("NEUROAI COMPLETE DEMO")
print("=" * 70)

# Step 1: Generate synthetic EEG data
print("\n[1/4] Generating synthetic EEG data...")
n_channels = 32
duration = 3  # seconds
n_samples = duration * SAMPLING_RATE

t = np.linspace(0, duration, n_samples)
eeg_data = np.random.randn(n_channels, n_samples) * 5

# Add Happy emotion pattern (high beta activity)
for i in range(n_channels):
    eeg_data[i, :] += 15 * np.sin(2 * np.pi * 25 * t)  # Beta
    eeg_data[i, :] += 8 * np.sin(2 * np.pi * 12 * t)   # Alpha

print(f"✓ Generated EEG data: {eeg_data.shape}")

# Step 2: Preprocess
print("\n[2/4] Preprocessing EEG signal...")
processed_eeg = preprocess_eeg(eeg_data, segment=False)
print(f"✓ Preprocessed: {processed_eeg.shape}")

# Step 3: Generate spectrogram image
print("\n[3/4] Generating spectrogram image...")
output_dir = '../examples'
os.makedirs(output_dir, exist_ok=True)
image_path = os.path.join(output_dir, 'demo_prediction.png')

img = generate_multi_channel_spectrogram(processed_eeg, save_path=image_path)
print(f"✓ Spectrogram saved: {image_path}")

# Step 4: Predict emotion
print("\n[4/4] Predicting emotion...")
try:
    predictor = EmotionPredictor()
    result = predictor.predict(image_path, return_all_probabilities=True)
    
    print("\n" + "=" * 70)
    print("PREDICTION RESULTS")
    print("=" * 70)
    print(f"\n🎯 Predicted Emotion: {result['emotion']}")
    print(f"📊 Confidence: {result['confidence']:.1%}")
    
    print("\n📈 All Emotion Probabilities:")
    for emotion, prob in sorted(result['all_probabilities'].items(), 
                                key=lambda x: x[1], reverse=True):
        bar = '█' * int(prob * 50)
        print(f"  {emotion:10s}: {prob:6.1%} {bar}")
    
    print("\n" + "=" * 70)
    print("✓ DEMO COMPLETE!")
    print("=" * 70)
    print(f"\nGenerated image: {image_path}")
    print(f"Streamlit app: http://localhost:8501")
    print(f"FastAPI docs: http://localhost:8000/docs")
    
except Exception as e:
    print(f"\n⚠ Error during prediction: {e}")
    print("Make sure the model is trained first.")

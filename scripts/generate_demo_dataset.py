"""
Demo Dataset Generator
Creates synthetic EEG data and images for testing the training pipeline
"""
import numpy as np
import os
import json
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocessing import preprocess_eeg
from image_generator import generate_eeg_images
from config import EMOTION_LABELS, SAMPLING_RATE, GENERATED_IMAGES_DIR

def generate_demo_dataset(num_samples_per_emotion=20, output_dir='../generated_images'):
    """
    Generate synthetic EEG dataset for demo/testing
    
    Args:
        num_samples_per_emotion: number of samples to generate per emotion
        output_dir: directory to save generated images
    
    Returns:
        dataset_info: dict with dataset information
    """
    print("=" * 70)
    print("DEMO DATASET GENERATOR")
    print("=" * 70)
    print(f"\nGenerating {num_samples_per_emotion} samples per emotion...")
    print(f"Total samples: {num_samples_per_emotion * len(EMOTION_LABELS)}")
    
    all_image_paths = []
    all_labels = []
    
    for emotion_id, emotion_name in EMOTION_LABELS.items():
        print(f"\nGenerating {emotion_name} samples...")
        
        for sample_idx in range(num_samples_per_emotion):
            # Generate synthetic EEG data
            n_channels = 32
            duration = 3  # seconds
            n_samples = duration * SAMPLING_RATE
            
            t = np.linspace(0, duration, n_samples)
            eeg_data = np.random.randn(n_channels, n_samples) * 5
            
            # Add emotion-specific frequency patterns
            if emotion_id == 0:  # Happy - high beta activity
                for i in range(n_channels):
                    eeg_data[i, :] += 15 * np.sin(2 * np.pi * 25 * t)  # Beta
                    eeg_data[i, :] += 8 * np.sin(2 * np.pi * 12 * t)   # Alpha
            
            elif emotion_id == 1:  # Calm - high alpha activity
                for i in range(n_channels):
                    eeg_data[i, :] += 20 * np.sin(2 * np.pi * 10 * t)  # Alpha
                    eeg_data[i, :] += 5 * np.sin(2 * np.pi * 6 * t)    # Theta
            
            elif emotion_id == 2:  # Sad - low frequency activity
                for i in range(n_channels):
                    eeg_data[i, :] += 12 * np.sin(2 * np.pi * 5 * t)   # Theta
                    eeg_data[i, :] += 8 * np.sin(2 * np.pi * 3 * t)    # Delta
            
            elif emotion_id == 3:  # Angry - high beta and gamma
                for i in range(n_channels):
                    eeg_data[i, :] += 18 * np.sin(2 * np.pi * 30 * t)  # Beta
                    eeg_data[i, :] += 10 * np.sin(2 * np.pi * 40 * t)  # Gamma
            
            # Preprocess
            processed_eeg = preprocess_eeg(eeg_data, segment=False)
            
            # Generate images
            emotion_output_dir = os.path.join(output_dir, emotion_name)
            prefix = f'demo_{emotion_name.lower()}_s{sample_idx:03d}'
            
            image_paths = generate_eeg_images(
                processed_eeg,
                emotion_output_dir,
                prefix=prefix,
                generate_waveform=False,  # Only spectrograms for training
                generate_spec=True
            )
            
            # Store spectrogram path
            if 'spectrogram' in image_paths:
                all_image_paths.append(image_paths['spectrogram'])
                all_labels.append(emotion_id)
        
        print(f"✓ Generated {num_samples_per_emotion} {emotion_name} samples")
    
    # Save dataset info
    dataset_info = {
        'image_paths': all_image_paths,
        'labels': all_labels,
        'num_samples': len(all_labels),
        'num_classes': len(EMOTION_LABELS),
        'dataset_type': 'synthetic_demo',
        'samples_per_emotion': num_samples_per_emotion
    }
    
    info_path = os.path.join(output_dir, 'dataset_info.json')
    with open(info_path, 'w') as f:
        json.dump(dataset_info, f, indent=2)
    
    print("\n" + "=" * 70)
    print("DATASET GENERATION COMPLETE!")
    print("=" * 70)
    print(f"Total images: {len(all_image_paths)}")
    print(f"Dataset info saved to: {info_path}")
    print(f"Images saved to: {output_dir}")
    
    # Print distribution
    print("\nEmotion Distribution:")
    for emotion_id, emotion_name in EMOTION_LABELS.items():
        count = all_labels.count(emotion_id)
        print(f"  {emotion_name}: {count} samples")
    
    return dataset_info


if __name__ == "__main__":
    # Generate demo dataset
    dataset_info = generate_demo_dataset(num_samples_per_emotion=20)
    
    print("\n✓ Demo dataset ready for training!")
    print("\nNext step:")
    print("  python src/train.py generated_images/dataset_info.json")

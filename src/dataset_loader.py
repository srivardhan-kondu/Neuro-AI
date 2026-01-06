"""
Dataset Loader for DEAP and SEED EEG Datasets
Handles loading, emotion mapping, and image dataset generation
"""
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
import json

from config import (
    DEAP_DIR, SEED_DIR, EMOTION_LABELS,
    DEAP_EMOTION_MAPPING, SEED_EMOTION_MAPPING,
    GENERATED_IMAGES_DIR, TEST_SPLIT, VALIDATION_SPLIT
)
from preprocessing import preprocess_eeg
from image_generator import generate_eeg_images


def map_valence_arousal_to_emotion(valence, arousal, threshold=5):
    """
    Map valence-arousal values to discrete emotions
    
    Args:
        valence: valence score (1-9)
        arousal: arousal score (1-9)
        threshold: threshold for high/low classification
    
    Returns:
        emotion_label: 0=Happy, 1=Calm, 2=Sad, 3=Angry
    """
    high_valence = valence > threshold
    high_arousal = arousal > threshold
    
    if high_valence and high_arousal:
        return DEAP_EMOTION_MAPPING['high_valence_high_arousal']  # Happy
    elif high_valence and not high_arousal:
        return DEAP_EMOTION_MAPPING['high_valence_low_arousal']  # Calm
    elif not high_valence and not high_arousal:
        return DEAP_EMOTION_MAPPING['low_valence_low_arousal']  # Sad
    else:  # low valence, high arousal
        return DEAP_EMOTION_MAPPING['low_valence_high_arousal']  # Angry


def load_deap_subject(subject_id, deap_dir=DEAP_DIR):
    """
    Load DEAP dataset for a single subject
    
    Args:
        subject_id: subject number (1-32)
        deap_dir: path to DEAP dataset directory
    
    Returns:
        eeg_data: EEG data array
        labels: emotion labels
    """
    filename = os.path.join(deap_dir, f's{subject_id:02d}.dat')
    
    if not os.path.exists(filename):
        raise FileNotFoundError(f"DEAP file not found: {filename}")
    
    # Load pickle file
    with open(filename, 'rb') as f:
        subject_data = pickle.load(f, encoding='latin1')
    
    # Extract EEG data (first 32 channels) and labels
    eeg_data = subject_data['data'][:, :32, :]  # (trials, channels, samples)
    ratings = subject_data['labels']  # (trials, 4) - valence, arousal, dominance, liking
    
    # Map valence-arousal to emotions
    emotions = []
    for trial_ratings in ratings:
        valence = trial_ratings[0]
        arousal = trial_ratings[1]
        emotion = map_valence_arousal_to_emotion(valence, arousal)
        emotions.append(emotion)
    
    return eeg_data, np.array(emotions)


def load_seed_session(subject_id, session_id, seed_dir=SEED_DIR):
    """
    Load SEED dataset for a single subject and session
    
    Args:
        subject_id: subject number
        session_id: session number (1-3)
        seed_dir: path to SEED dataset directory
    
    Returns:
        eeg_data: EEG data array
        labels: emotion labels
    """
    # SEED dataset structure varies, this is a template
    # Users will need to adjust based on actual SEED format
    filename = os.path.join(seed_dir, f'subject_{subject_id}_session_{session_id}.mat')
    
    if not os.path.exists(filename):
        raise FileNotFoundError(f"SEED file not found: {filename}")
    
    # Load .mat file (requires scipy)
    from scipy.io import loadmat
    data = loadmat(filename)
    
    # Extract EEG and labels (adjust keys based on actual SEED format)
    eeg_data = data['eeg_data']  # Adjust key name
    labels = data['labels']  # Adjust key name
    
    # Map SEED labels to our emotion labels
    mapped_labels = np.array([SEED_EMOTION_MAPPING.get(label, 1) for label in labels])
    
    return eeg_data, mapped_labels


def generate_image_dataset_from_deap(subject_ids=None, output_dir=GENERATED_IMAGES_DIR):
    """
    Generate image dataset from DEAP data
    
    Args:
        subject_ids: list of subject IDs to process (None = all)
        output_dir: directory to save generated images
    
    Returns:
        dataset_info: dict with dataset statistics
    """
    if subject_ids is None:
        subject_ids = range(1, 33)  # All 32 subjects
    
    all_image_paths = []
    all_labels = []
    
    for subject_id in subject_ids:
        print(f"Processing DEAP subject {subject_id}...")
        
        try:
            eeg_data, labels = load_deap_subject(subject_id)
            
            # Process each trial
            for trial_idx in range(len(labels)):
                trial_eeg = eeg_data[trial_idx]  # (channels, samples)
                trial_label = labels[trial_idx]
                
                # Preprocess
                processed_eeg = preprocess_eeg(trial_eeg, segment=False)
                
                # Generate images
                emotion_name = EMOTION_LABELS[trial_label]
                trial_output_dir = os.path.join(output_dir, emotion_name)
                prefix = f's{subject_id:02d}_t{trial_idx:02d}'
                
                image_paths = generate_eeg_images(
                    processed_eeg,
                    trial_output_dir,
                    prefix=prefix
                )
                
                # Store spectrogram path (primary image type)
                if 'spectrogram' in image_paths:
                    all_image_paths.append(image_paths['spectrogram'])
                    all_labels.append(trial_label)
        
        except FileNotFoundError as e:
            print(f"Warning: {e}")
            continue
    
    # Save dataset info
    dataset_info = {
        'image_paths': all_image_paths,
        'labels': all_labels,
        'num_samples': len(all_labels),
        'num_classes': len(EMOTION_LABELS)
    }
    
    # Save to JSON
    info_path = os.path.join(output_dir, 'dataset_info.json')
    with open(info_path, 'w') as f:
        json.dump(dataset_info, f, indent=2)
    
    print(f"\nDataset generation complete!")
    print(f"Total images: {len(all_image_paths)}")
    print(f"Saved to: {output_dir}")
    
    return dataset_info


def split_dataset(image_paths, labels, test_size=TEST_SPLIT, val_size=VALIDATION_SPLIT):
    """
    Split dataset into train, validation, and test sets
    
    Args:
        image_paths: list of image file paths
        labels: list of labels
        test_size: fraction for test set
        val_size: fraction for validation set (from remaining after test)
    
    Returns:
        splits: dict with train/val/test splits
    """
    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        image_paths, labels,
        test_size=test_size,
        stratify=labels,
        random_state=42
    )
    
    # Second split: separate validation from training
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_size_adjusted,
        stratify=y_temp,
        random_state=42
    )
    
    splits = {
        'train': {'images': X_train, 'labels': y_train},
        'val': {'images': X_val, 'labels': y_val},
        'test': {'images': X_test, 'labels': y_test}
    }
    
    print(f"Dataset split:")
    print(f"  Train: {len(X_train)} samples")
    print(f"  Val: {len(X_val)} samples")
    print(f"  Test: {len(X_test)} samples")
    
    return splits


if __name__ == "__main__":
    print("Dataset Loader Module")
    print("=" * 50)
    print("\nThis module handles loading DEAP and SEED datasets.")
    print("To generate image dataset, ensure DEAP data is in:", DEAP_DIR)
    print("\nExample usage:")
    print("  from dataset_loader import generate_image_dataset_from_deap")
    print("  dataset_info = generate_image_dataset_from_deap(subject_ids=[1, 2, 3])")

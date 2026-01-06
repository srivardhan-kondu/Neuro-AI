"""
DEAP Dataset Processor
Processes real DEAP dataset files and generates training images
"""
import os
import sys
import pickle
import numpy as np
from tqdm import tqdm
import json

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocessing import preprocess_eeg
from image_generator import generate_eeg_images
from config import EMOTION_LABELS, DEAP_DIR, GENERATED_IMAGES_DIR


def load_deap_subject(subject_id, deap_dir=DEAP_DIR):
    """Load DEAP data for a subject"""
    filename = os.path.join(deap_dir, f's{subject_id:02d}.dat')
    
    if not os.path.exists(filename):
        raise FileNotFoundError(f"DEAP file not found: {filename}\nPlease download DEAP dataset first.")
    
    with open(filename, 'rb') as f:
        subject_data = pickle.load(f, encoding='latin1')
    
    # Extract EEG data (first 32 channels) and labels
    eeg_data = subject_data['data'][:, :32, :]  # (trials, channels, samples)
    ratings = subject_data['labels']  # (trials, 4) - valence, arousal, dominance, liking
    
    return eeg_data, ratings


def map_valence_arousal_to_emotion(valence, arousal, threshold=5):
    """Map valence-arousal to discrete emotions"""
    high_valence = valence > threshold
    high_arousal = arousal > threshold
    
    if high_valence and high_arousal:
        return 0  # Happy
    elif high_valence and not high_arousal:
        return 1  # Calm
    elif not high_valence and not high_arousal:
        return 2  # Sad
    else:
        return 3  # Angry


def process_deap_dataset(subject_ids=None, output_dir=GENERATED_IMAGES_DIR, 
                         skip_existing=True):
    """
    Process DEAP dataset and generate training images
    
    Args:
        subject_ids: list of subject IDs (1-32), None for all
        output_dir: directory to save images
        skip_existing: skip if images already exist
    
    Returns:
        dataset_info: dict with dataset statistics
    """
    if subject_ids is None:
        subject_ids = range(1, 33)  # All 32 subjects
    
    print("=" * 70)
    print("DEAP DATASET PROCESSOR")
    print("=" * 70)
    print(f"\nProcessing {len(subject_ids)} subjects...")
    print(f"Output directory: {output_dir}\n")
    
    all_image_paths = []
    all_labels = []
    emotion_counts = {i: 0 for i in range(4)}
    
    for subject_id in tqdm(subject_ids, desc="Processing subjects"):
        try:
            # Load subject data
            eeg_data, ratings = load_deap_subject(subject_id)
            
            # Process each trial
            for trial_idx in range(len(ratings)):
                trial_eeg = eeg_data[trial_idx]  # (channels, samples)
                valence = ratings[trial_idx][0]
                arousal = ratings[trial_idx][1]
                
                # Map to emotion
                emotion_id = map_valence_arousal_to_emotion(valence, arousal)
                emotion_name = EMOTION_LABELS[emotion_id]
                
                # Check if image already exists
                emotion_output_dir = os.path.join(output_dir, emotion_name)
                prefix = f's{subject_id:02d}_t{trial_idx:02d}'
                spec_path = os.path.join(emotion_output_dir, f'{prefix}_spectrogram.png')
                
                if skip_existing and os.path.exists(spec_path):
                    all_image_paths.append(spec_path)
                    all_labels.append(emotion_id)
                    emotion_counts[emotion_id] += 1
                    continue
                
                # Preprocess EEG
                processed_eeg = preprocess_eeg(trial_eeg, segment=False)
                
                # Generate images (spectrograms only for training)
                image_paths = generate_eeg_images(
                    processed_eeg,
                    emotion_output_dir,
                    prefix=prefix,
                    generate_waveform=False,
                    generate_spec=True
                )
                
                if 'spectrogram' in image_paths:
                    all_image_paths.append(image_paths['spectrogram'])
                    all_labels.append(emotion_id)
                    emotion_counts[emotion_id] += 1
        
        except FileNotFoundError as e:
            print(f"\n⚠ Warning: {e}")
            continue
        except Exception as e:
            print(f"\n⚠ Error processing subject {subject_id}: {e}")
            continue
    
    # Save dataset info
    dataset_info = {
        'image_paths': all_image_paths,
        'labels': all_labels,
        'num_samples': len(all_labels),
        'num_classes': len(EMOTION_LABELS),
        'dataset_type': 'DEAP',
        'subjects_processed': list(subject_ids),
        'emotion_distribution': emotion_counts
    }
    
    info_path = os.path.join(output_dir, 'dataset_info.json')
    with open(info_path, 'w') as f:
        json.dump(dataset_info, f, indent=2)
    
    print("\n" + "=" * 70)
    print("PROCESSING COMPLETE!")
    print("=" * 70)
    print(f"Total images: {len(all_image_paths)}")
    print(f"Dataset info: {info_path}")
    
    print("\nEmotion Distribution:")
    for emotion_id, emotion_name in EMOTION_LABELS.items():
        count = emotion_counts[emotion_id]
        percentage = (count / len(all_labels) * 100) if all_labels else 0
        print(f"  {emotion_name:10s}: {count:4d} samples ({percentage:5.1f}%)")
    
    return dataset_info


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Process DEAP dataset')
    parser.add_argument('--subjects', type=int, nargs='+', 
                       help='Subject IDs to process (1-32)')
    parser.add_argument('--all', action='store_true',
                       help='Process all 32 subjects')
    parser.add_argument('--output', type=str, default='../generated_images',
                       help='Output directory')
    parser.add_argument('--overwrite', action='store_true',
                       help='Overwrite existing images')
    
    args = parser.parse_args()
    
    if args.all:
        subject_ids = range(1, 33)
    elif args.subjects:
        subject_ids = args.subjects
    else:
        # Default: first 5 subjects for testing
        print("No subjects specified. Processing first 5 subjects.")
        print("Use --all for all subjects or --subjects 1 2 3 for specific subjects.\n")
        subject_ids = range(1, 6)
    
    # Process dataset
    dataset_info = process_deap_dataset(
        subject_ids=subject_ids,
        output_dir=args.output,
        skip_existing=not args.overwrite
    )
    
    print("\n✓ Ready for training!")
    print(f"\nNext step:")
    print(f"  python src/train.py {args.output}/dataset_info.json")

"""
EEG Signal Preprocessing Module
Handles filtering, artifact removal, segmentation, and normalization
"""
import numpy as np
from scipy import signal
from scipy.stats import zscore
import warnings
warnings.filterwarnings('ignore')

from config import (
    SAMPLING_RATE, LOWCUT, HIGHCUT, FILTER_ORDER,
    WINDOW_SIZE, OVERLAP
)


def bandpass_filter(eeg_data, lowcut=LOWCUT, highcut=HIGHCUT, fs=SAMPLING_RATE, order=FILTER_ORDER):
    """
    Apply bandpass filter to EEG data
    
    Args:
        eeg_data: numpy array of shape (n_channels, n_samples)
        lowcut: low cutoff frequency (Hz)
        highcut: high cutoff frequency (Hz)
        fs: sampling rate (Hz)
        order: filter order
    
    Returns:
        filtered_data: bandpass filtered EEG data
    """
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    
    b, a = signal.butter(order, [low, high], btype='band')
    
    # Apply filter to each channel
    if len(eeg_data.shape) == 1:
        filtered_data = signal.filtfilt(b, a, eeg_data)
    else:
        filtered_data = np.zeros_like(eeg_data)
        for i in range(eeg_data.shape[0]):
            filtered_data[i, :] = signal.filtfilt(b, a, eeg_data[i, :])
    
    return filtered_data


def remove_artifacts_simple(eeg_data, threshold=3.0):
    """
    Simple artifact removal using threshold-based detection
    
    Args:
        eeg_data: numpy array of shape (n_channels, n_samples)
        threshold: z-score threshold for artifact detection
    
    Returns:
        cleaned_data: EEG data with artifacts removed
    """
    cleaned_data = eeg_data.copy()
    
    # Calculate z-scores for each channel
    for i in range(eeg_data.shape[0]):
        z_scores = np.abs(zscore(eeg_data[i, :]))
        # Replace artifacts with interpolated values
        artifact_indices = z_scores > threshold
        if np.any(artifact_indices):
            # Linear interpolation for artifact regions
            valid_indices = ~artifact_indices
            if np.sum(valid_indices) > 0:
                cleaned_data[i, artifact_indices] = np.interp(
                    np.where(artifact_indices)[0],
                    np.where(valid_indices)[0],
                    eeg_data[i, valid_indices]
                )
    
    return cleaned_data


def segment_signal(eeg_data, window_size=WINDOW_SIZE, overlap=OVERLAP, fs=SAMPLING_RATE):
    """
    Segment EEG signal into time windows
    
    Args:
        eeg_data: numpy array of shape (n_channels, n_samples)
        window_size: window size in seconds
        overlap: overlap ratio (0-1)
        fs: sampling rate (Hz)
    
    Returns:
        segments: list of EEG segments, each of shape (n_channels, window_samples)
    """
    window_samples = int(window_size * fs)
    step_samples = int(window_samples * (1 - overlap))
    
    n_channels, n_samples = eeg_data.shape
    segments = []
    
    start = 0
    while start + window_samples <= n_samples:
        segment = eeg_data[:, start:start + window_samples]
        segments.append(segment)
        start += step_samples
    
    return segments


def normalize_signal(eeg_data, method='zscore'):
    """
    Normalize EEG signal
    
    Args:
        eeg_data: numpy array of shape (n_channels, n_samples)
        method: normalization method ('zscore', 'minmax')
    
    Returns:
        normalized_data: normalized EEG data
    """
    normalized_data = np.zeros_like(eeg_data)
    
    if method == 'zscore':
        # Z-score normalization per channel
        for i in range(eeg_data.shape[0]):
            normalized_data[i, :] = zscore(eeg_data[i, :])
    
    elif method == 'minmax':
        # Min-max normalization per channel to [0, 1]
        for i in range(eeg_data.shape[0]):
            min_val = np.min(eeg_data[i, :])
            max_val = np.max(eeg_data[i, :])
            if max_val - min_val > 0:
                normalized_data[i, :] = (eeg_data[i, :] - min_val) / (max_val - min_val)
            else:
                normalized_data[i, :] = eeg_data[i, :]
    
    return normalized_data


def preprocess_eeg(eeg_data, apply_filter=True, remove_artifacts=True, 
                   normalize=True, segment=False):
    """
    Complete preprocessing pipeline for EEG data
    
    Args:
        eeg_data: numpy array of shape (n_channels, n_samples)
        apply_filter: whether to apply bandpass filter
        remove_artifacts: whether to remove artifacts
        normalize: whether to normalize the signal
        segment: whether to segment into windows
    
    Returns:
        processed_data: preprocessed EEG data (or list of segments if segment=True)
    """
    processed_data = eeg_data.copy()
    
    # Step 1: Bandpass filtering
    if apply_filter:
        processed_data = bandpass_filter(processed_data)
    
    # Step 2: Artifact removal
    if remove_artifacts:
        processed_data = remove_artifacts_simple(processed_data)
    
    # Step 3: Normalization
    if normalize:
        processed_data = normalize_signal(processed_data, method='zscore')
    
    # Step 4: Segmentation (optional)
    if segment:
        processed_data = segment_signal(processed_data)
    
    return processed_data


if __name__ == "__main__":
    # Test preprocessing pipeline
    print("Testing EEG preprocessing pipeline...")
    
    # Generate synthetic EEG data
    n_channels = 32
    duration = 60  # seconds
    n_samples = duration * SAMPLING_RATE
    
    # Simulate EEG with some noise
    t = np.linspace(0, duration, n_samples)
    eeg_test = np.random.randn(n_channels, n_samples) * 10
    
    # Add some signal components
    for i in range(n_channels):
        eeg_test[i, :] += 5 * np.sin(2 * np.pi * 10 * t)  # 10 Hz component
        eeg_test[i, :] += 3 * np.sin(2 * np.pi * 20 * t)  # 20 Hz component
    
    print(f"Original EEG shape: {eeg_test.shape}")
    
    # Test preprocessing
    processed = preprocess_eeg(eeg_test, segment=False)
    print(f"Processed EEG shape: {processed.shape}")
    
    # Test segmentation
    segments = preprocess_eeg(eeg_test, segment=True)
    print(f"Number of segments: {len(segments)}")
    print(f"Each segment shape: {segments[0].shape}")
    
    print("\n✓ Preprocessing pipeline test successful!")

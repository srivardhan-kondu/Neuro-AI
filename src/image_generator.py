"""
EEG to Image Conversion Module
Generates waveform plots, spectrograms, and topographic heatmaps from EEG signals
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from scipy import signal
from PIL import Image
import io
import os

from config import (
    IMAGE_SIZE, IMAGE_FORMAT, DPI,
    SAMPLING_RATE, NPERSEG, NOVERLAP, NFFT,
    DEAP_CHANNELS
)


def generate_waveform_plot(eeg_data, channels=None, fs=SAMPLING_RATE, 
                          save_path=None, show_plot=False):
    """
    Generate multi-channel waveform plot from EEG data
    
    Args:
        eeg_data: numpy array of shape (n_channels, n_samples)
        channels: list of channel names (optional)
        fs: sampling rate (Hz)
        save_path: path to save image (optional)
        show_plot: whether to display plot
    
    Returns:
        img: PIL Image object
    """
    n_channels, n_samples = eeg_data.shape
    time = np.arange(n_samples) / fs
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8), facecolor='black')
    
    # Plot each channel with offset for visibility
    offset = 0
    spacing = np.max(np.abs(eeg_data)) * 2
    
    colors = plt.cm.viridis(np.linspace(0, 1, n_channels))
    
    for i in range(n_channels):
        ax.plot(time, eeg_data[i, :] + offset, color=colors[i], linewidth=0.5, alpha=0.8)
        offset -= spacing
    
    ax.set_xlabel('Time (s)', color='white', fontsize=12)
    ax.set_ylabel('Amplitude (μV)', color='white', fontsize=12)
    ax.set_title('EEG Waveform', color='white', fontsize=14, fontweight='bold')
    ax.set_facecolor('black')
    ax.tick_params(colors='white')
    ax.spines['bottom'].set_color('white')
    ax.spines['top'].set_color('white')
    ax.spines['left'].set_color('white')
    ax.spines['right'].set_color('white')
    
    plt.tight_layout()
    
    # Convert to PIL Image
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=DPI, facecolor='black', edgecolor='none')
    buf.seek(0)
    img = Image.open(buf)
    
    # Resize to standard size
    img = img.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
    
    # Save if path provided
    if save_path:
        img.save(save_path)
    
    if not show_plot:
        plt.close(fig)
    
    return img


def generate_spectrogram(eeg_data, channel_idx=0, fs=SAMPLING_RATE,
                        save_path=None, show_plot=False):
    """
    Generate spectrogram from single EEG channel
    
    Args:
        eeg_data: numpy array of shape (n_channels, n_samples) or (n_samples,)
        channel_idx: which channel to use (if multi-channel)
        fs: sampling rate (Hz)
        save_path: path to save image (optional)
        show_plot: whether to display plot
    
    Returns:
        img: PIL Image object
    """
    # Extract single channel if needed
    if len(eeg_data.shape) > 1:
        signal_data = eeg_data[channel_idx, :]
    else:
        signal_data = eeg_data
    
    # Compute spectrogram
    frequencies, times, Sxx = signal.spectrogram(
        signal_data, fs=fs,
        nperseg=NPERSEG,
        noverlap=NOVERLAP,
        nfft=NFFT
    )
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8), facecolor='black')
    
    # Plot spectrogram with log scale
    pcm = ax.pcolormesh(times, frequencies, 10 * np.log10(Sxx + 1e-10),
                        shading='gouraud', cmap='jet')
    
    ax.set_ylabel('Frequency (Hz)', color='white', fontsize=12)
    ax.set_xlabel('Time (s)', color='white', fontsize=12)
    ax.set_title('EEG Spectrogram', color='white', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 50])  # Focus on 0-50 Hz range
    ax.set_facecolor('black')
    ax.tick_params(colors='white')
    ax.spines['bottom'].set_color('white')
    ax.spines['top'].set_color('white')
    ax.spines['left'].set_color('white')
    ax.spines['right'].set_color('white')
    
    # Add colorbar
    cbar = plt.colorbar(pcm, ax=ax)
    cbar.set_label('Power (dB)', color='white', fontsize=10)
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
    
    plt.tight_layout()
    
    # Convert to PIL Image
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=DPI, facecolor='black', edgecolor='none')
    buf.seek(0)
    img = Image.open(buf)
    
    # Resize to standard size
    img = img.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
    
    # Save if path provided
    if save_path:
        img.save(save_path)
    
    if not show_plot:
        plt.close(fig)
    
    return img


def generate_multi_channel_spectrogram(eeg_data, fs=SAMPLING_RATE,
                                       save_path=None, show_plot=False):
    """
    Generate averaged spectrogram from all EEG channels
    
    Args:
        eeg_data: numpy array of shape (n_channels, n_samples)
        fs: sampling rate (Hz)
        save_path: path to save image (optional)
        show_plot: whether to display plot
    
    Returns:
        img: PIL Image object
    """
    n_channels = eeg_data.shape[0]
    
    # Compute spectrograms for all channels and average
    all_spectrograms = []
    
    for i in range(n_channels):
        frequencies, times, Sxx = signal.spectrogram(
            eeg_data[i, :], fs=fs,
            nperseg=NPERSEG,
            noverlap=NOVERLAP,
            nfft=NFFT
        )
        all_spectrograms.append(Sxx)
    
    # Average across channels
    avg_spectrogram = np.mean(all_spectrograms, axis=0)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8), facecolor='black')
    
    # Plot averaged spectrogram
    pcm = ax.pcolormesh(times, frequencies, 10 * np.log10(avg_spectrogram + 1e-10),
                        shading='gouraud', cmap='jet')
    
    ax.set_ylabel('Frequency (Hz)', color='white', fontsize=12)
    ax.set_xlabel('Time (s)', color='white', fontsize=12)
    ax.set_title('Multi-Channel EEG Spectrogram', color='white', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 50])  # Focus on 0-50 Hz range
    ax.set_facecolor('black')
    ax.tick_params(colors='white')
    ax.spines['bottom'].set_color('white')
    ax.spines['top'].set_color('white')
    ax.spines['left'].set_color('white')
    ax.spines['right'].set_color('white')
    
    # Add colorbar
    cbar = plt.colorbar(pcm, ax=ax)
    cbar.set_label('Power (dB)', color='white', fontsize=10)
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
    
    plt.tight_layout()
    
    # Convert to PIL Image
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=DPI, facecolor='black', edgecolor='none')
    buf.seek(0)
    img = Image.open(buf)
    
    # Resize to standard size
    img = img.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
    
    # Save if path provided
    if save_path:
        img.save(save_path)
    
    if not show_plot:
        plt.close(fig)
    
    return img


def generate_eeg_images(eeg_data, output_dir, prefix='eeg', 
                       generate_waveform=True, generate_spec=True):
    """
    Generate all types of EEG images and save to directory
    
    Args:
        eeg_data: numpy array of shape (n_channels, n_samples)
        output_dir: directory to save images
        prefix: filename prefix
        generate_waveform: whether to generate waveform plot
        generate_spec: whether to generate spectrogram
    
    Returns:
        image_paths: dict of generated image paths
    """
    os.makedirs(output_dir, exist_ok=True)
    image_paths = {}
    
    # Generate waveform plot
    if generate_waveform:
        waveform_path = os.path.join(output_dir, f'{prefix}_waveform.{IMAGE_FORMAT}')
        generate_waveform_plot(eeg_data, save_path=waveform_path)
        image_paths['waveform'] = waveform_path
    
    # Generate multi-channel spectrogram
    if generate_spec:
        spec_path = os.path.join(output_dir, f'{prefix}_spectrogram.{IMAGE_FORMAT}')
        generate_multi_channel_spectrogram(eeg_data, save_path=spec_path)
        image_paths['spectrogram'] = spec_path
    
    return image_paths


if __name__ == "__main__":
    # Test image generation
    print("Testing EEG image generation...")
    
    # Generate synthetic EEG data
    n_channels = 32
    duration = 3  # seconds
    fs = SAMPLING_RATE
    n_samples = duration * fs
    
    t = np.linspace(0, duration, n_samples)
    eeg_test = np.random.randn(n_channels, n_samples) * 5
    
    # Add frequency components
    for i in range(n_channels):
        eeg_test[i, :] += 10 * np.sin(2 * np.pi * 10 * t)  # Alpha (10 Hz)
        eeg_test[i, :] += 5 * np.sin(2 * np.pi * 20 * t)   # Beta (20 Hz)
        eeg_test[i, :] += 3 * np.sin(2 * np.pi * 5 * t)    # Theta (5 Hz)
    
    print(f"Test EEG shape: {eeg_test.shape}")
    
    # Generate images
    output_dir = '../examples'
    os.makedirs(output_dir, exist_ok=True)
    
    print("Generating waveform plot...")
    waveform_img = generate_waveform_plot(eeg_test, save_path=f'{output_dir}/test_waveform.png')
    print(f"✓ Waveform saved: {output_dir}/test_waveform.png")
    
    print("Generating spectrogram...")
    spec_img = generate_multi_channel_spectrogram(eeg_test, save_path=f'{output_dir}/test_spectrogram.png')
    print(f"✓ Spectrogram saved: {output_dir}/test_spectrogram.png")
    
    print("\n✓ Image generation test successful!")

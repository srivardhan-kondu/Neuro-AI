"""
Training Script for EEG Emotion Classifier
Handles data loading, augmentation, training, and model saving
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau,
    TensorBoard, CSVLogger
)
from PIL import Image

from config import (
    MODEL_PATH, PREPROCESSING_CONFIG_PATH, LABEL_MAPPING_PATH,
    EMOTION_LABELS, BATCH_SIZE, EPOCHS, IMAGE_SIZE,
    AUGMENTATION_CONFIG, MODELS_DIR
)
from model import build_emotion_classifier, unfreeze_base_model
from dataset_loader import split_dataset


def load_images_from_paths(image_paths, target_size=IMAGE_SIZE):
    """
    Load images from file paths
    
    Args:
        image_paths: list of image file paths
        target_size: target image size
    
    Returns:
        images: numpy array of images
    """
    images = []
    for path in image_paths:
        try:
            img = Image.open(path).convert('RGB')
            img = img.resize(target_size, Image.Resampling.LANCZOS)
            img_array = np.array(img)
            images.append(img_array)
        except Exception as e:
            print(f"Error loading {path}: {e}")
            continue
    
    return np.array(images)


def create_data_generators(X_train, y_train, X_val, y_val, batch_size=BATCH_SIZE):
    """
    Create data generators with augmentation
    
    Args:
        X_train: training images
        y_train: training labels
        X_val: validation images
        y_val: validation labels
        batch_size: batch size
    
    Returns:
        train_gen, val_gen: data generators
    """
    # Training data generator with augmentation
    train_datagen = ImageDataGenerator(**AUGMENTATION_CONFIG)
    
    # Validation data generator (no augmentation)
    val_datagen = ImageDataGenerator()
    
    # Fit generators
    train_gen = train_datagen.flow(X_train, y_train, batch_size=batch_size, shuffle=True)
    val_gen = val_datagen.flow(X_val, y_val, batch_size=batch_size, shuffle=False)
    
    return train_gen, val_gen


def plot_training_history(history, save_path=None):
    """
    Plot training history
    
    Args:
        history: Keras training history
        save_path: path to save plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Accuracy
    axes[0, 0].plot(history.history['accuracy'], label='Train')
    axes[0, 0].plot(history.history['val_accuracy'], label='Validation')
    axes[0, 0].set_title('Model Accuracy')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Loss
    axes[0, 1].plot(history.history['loss'], label='Train')
    axes[0, 1].plot(history.history['val_loss'], label='Validation')
    axes[0, 1].set_title('Model Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Precision
    if 'precision' in history.history:
        axes[1, 0].plot(history.history['precision'], label='Train')
        axes[1, 0].plot(history.history['val_precision'], label='Validation')
        axes[1, 0].set_title('Model Precision')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
    
    # Recall
    if 'recall' in history.history:
        axes[1, 1].plot(history.history['recall'], label='Train')
        axes[1, 1].plot(history.history['val_recall'], label='Validation')
        axes[1, 1].set_title('Model Recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training history plot saved to: {save_path}")
    
    plt.close()


def train_model(dataset_info_path, epochs=EPOCHS, batch_size=BATCH_SIZE, 
                fine_tune=True, fine_tune_epochs=20):
    """
    Train emotion classifier model
    
    Args:
        dataset_info_path: path to dataset info JSON
        epochs: number of training epochs
        batch_size: batch size
        fine_tune: whether to fine-tune base model
        fine_tune_epochs: epochs for fine-tuning
    
    Returns:
        model: trained model
        history: training history
    """
    print("=" * 70)
    print("EEG EMOTION CLASSIFIER TRAINING")
    print("=" * 70)
    
    # Load dataset info
    print("\n[1/7] Loading dataset info...")
    with open(dataset_info_path, 'r') as f:
        dataset_info = json.load(f)
    
    image_paths = dataset_info['image_paths']
    labels = dataset_info['labels']
    
    print(f"Total samples: {len(image_paths)}")
    print(f"Number of classes: {len(EMOTION_LABELS)}")
    
    # Split dataset
    print("\n[2/7] Splitting dataset...")
    splits = split_dataset(image_paths, labels)
    
    # Load images
    print("\n[3/7] Loading images...")
    print("Loading training images...")
    X_train = load_images_from_paths(splits['train']['images'])
    y_train = to_categorical(splits['train']['labels'], num_classes=len(EMOTION_LABELS))
    
    print("Loading validation images...")
    X_val = load_images_from_paths(splits['val']['images'])
    y_val = to_categorical(splits['val']['labels'], num_classes=len(EMOTION_LABELS))
    
    print("Loading test images...")
    X_test = load_images_from_paths(splits['test']['images'])
    y_test = to_categorical(splits['test']['labels'], num_classes=len(EMOTION_LABELS))
    
    print(f"Train shape: {X_train.shape}, Val shape: {X_val.shape}, Test shape: {X_test.shape}")
    
    # Create data generators
    print("\n[4/7] Creating data generators...")
    train_gen, val_gen = create_data_generators(X_train, y_train, X_val, y_val, batch_size)
    
    # Build model
    print("\n[5/7] Building model...")
    model = build_emotion_classifier()
    print(f"Total parameters: {model.count_params():,}")
    
    # Setup callbacks
    os.makedirs(MODELS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    callbacks = [
        ModelCheckpoint(
            MODEL_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        CSVLogger(os.path.join(MODELS_DIR, f'training_log_{timestamp}.csv')),
        TensorBoard(log_dir=os.path.join(MODELS_DIR, 'logs', timestamp))
    ]
    
    # Train model
    print("\n[6/7] Training model...")
    print(f"Epochs: {epochs}, Batch size: {batch_size}")
    
    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )
    
    # Fine-tuning (optional)
    if fine_tune:
        print("\n[6.5/7] Fine-tuning model...")
        model = unfreeze_base_model(model)
        
        history_fine = model.fit(
            train_gen,
            epochs=fine_tune_epochs,
            validation_data=val_gen,
            callbacks=callbacks,
            verbose=1
        )
        
        # Combine histories
        for key in history.history:
            history.history[key].extend(history_fine.history[key])
    
    # Evaluate on test set
    print("\n[7/7] Evaluating on test set...")
    test_results = model.evaluate(X_test, y_test, verbose=0)
    
    print("\nTest Results:")
    for metric_name, value in zip(model.metrics_names, test_results):
        print(f"  {metric_name}: {value:.4f}")
    
    # Save configurations
    print("\nSaving configurations...")
    
    # Save label mapping
    with open(LABEL_MAPPING_PATH, 'w') as f:
        json.dump(EMOTION_LABELS, f, indent=2)
    
    # Save preprocessing config
    preprocessing_config = {
        'image_size': IMAGE_SIZE,
        'normalization': 'rescaling',
        'scale': 1./127.5,
        'offset': -1
    }
    with open(PREPROCESSING_CONFIG_PATH, 'w') as f:
        json.dump(preprocessing_config, f, indent=2)
    
    # Plot training history
    plot_path = os.path.join(MODELS_DIR, f'training_history_{timestamp}.png')
    plot_training_history(history, save_path=plot_path)
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Label mapping saved to: {LABEL_MAPPING_PATH}")
    print(f"Preprocessing config saved to: {PREPROCESSING_CONFIG_PATH}")
    
    return model, history


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python train.py <dataset_info_path>")
        print("Example: python train.py ../generated_images/dataset_info.json")
        sys.exit(1)
    
    dataset_info_path = sys.argv[1]
    
    if not os.path.exists(dataset_info_path):
        print(f"Error: Dataset info file not found: {dataset_info_path}")
        sys.exit(1)
    
    # Train model
    model, history = train_model(dataset_info_path)

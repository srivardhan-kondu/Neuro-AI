"""
CNN Model Architecture for EEG Emotion Classification
Uses EfficientNetB0 with custom top layers
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.optimizers import Adam

from config import (
    IMAGE_SIZE, EMOTION_LABELS, MODEL_ARCHITECTURE,
    INCLUDE_TOP, WEIGHTS, POOLING, DROPOUT_RATE,
    LEARNING_RATE
)


def build_emotion_classifier(num_classes=len(EMOTION_LABELS), 
                             input_shape=(*IMAGE_SIZE, 3),
                             learning_rate=LEARNING_RATE):
    """
    Build EfficientNetB0-based emotion classifier
    
    Args:
        num_classes: number of emotion classes
        input_shape: input image shape (height, width, channels)
        learning_rate: learning rate for optimizer
    
    Returns:
        model: compiled Keras model
    """
    # Load pre-trained EfficientNetB0
    base_model = EfficientNetB0(
        include_top=INCLUDE_TOP,
        weights=WEIGHTS,
        input_shape=input_shape,
        pooling=POOLING
    )
    
    # Freeze base model layers initially
    base_model.trainable = False
    
    # Build custom top layers
    inputs = keras.Input(shape=input_shape)
    
    # Preprocessing layer (normalize to [-1, 1])
    x = layers.Rescaling(scale=1./127.5, offset=-1)(inputs)
    
    # Base model
    x = base_model(x, training=False)
    
    # Custom classification head
    x = layers.Dense(512, activation='relu', name='fc1')(x)
    x = layers.BatchNormalization(name='bn1')(x)
    x = layers.Dropout(DROPOUT_RATE, name='dropout1')(x)
    
    x = layers.Dense(256, activation='relu', name='fc2')(x)
    x = layers.BatchNormalization(name='bn2')(x)
    x = layers.Dropout(DROPOUT_RATE / 2, name='dropout2')(x)
    
    # Output layer
    outputs = layers.Dense(num_classes, activation='softmax', name='predictions')(x)
    
    # Create model
    model = models.Model(inputs=inputs, outputs=outputs, name='EEG_Emotion_Classifier')
    
    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy', 
                 keras.metrics.TopKCategoricalAccuracy(k=2, name='top_2_accuracy'),
                 keras.metrics.Precision(name='precision'),
                 keras.metrics.Recall(name='recall')]
    )
    
    return model


def unfreeze_base_model(model, num_layers_to_unfreeze=20):
    """
    Unfreeze top layers of base model for fine-tuning
    
    Args:
        model: Keras model
        num_layers_to_unfreeze: number of layers to unfreeze from the top
    
    Returns:
        model: model with unfrozen layers
    """
    # Get base model (EfficientNetB0)
    base_model = model.layers[2]  # Assuming preprocessing is layer 1
    
    # Unfreeze top layers
    base_model.trainable = True
    
    # Freeze all layers except the last num_layers_to_unfreeze
    for layer in base_model.layers[:-num_layers_to_unfreeze]:
        layer.trainable = False
    
    # Recompile with lower learning rate for fine-tuning
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE / 10),
        loss='categorical_crossentropy',
        metrics=['accuracy',
                 keras.metrics.TopKCategoricalAccuracy(k=2, name='top_2_accuracy'),
                 keras.metrics.Precision(name='precision'),
                 keras.metrics.Recall(name='recall')]
    )
    
    return model


def create_data_augmentation():
    """
    Create data augmentation pipeline for EEG images
    
    Returns:
        augmentation: Sequential model with augmentation layers
    """
    augmentation = keras.Sequential([
        layers.RandomRotation(0.05),  # Small rotation
        layers.RandomZoom(0.1),  # Small zoom
        layers.RandomTranslation(0.1, 0.1),  # Small translation
        layers.RandomContrast(0.2),  # Contrast adjustment
    ], name='data_augmentation')
    
    return augmentation


if __name__ == "__main__":
    print("Building EEG Emotion Classifier Model...")
    print("=" * 50)
    
    # Build model
    model = build_emotion_classifier()
    
    # Print model summary
    print("\nModel Summary:")
    model.summary()
    
    print(f"\nTotal parameters: {model.count_params():,}")
    
    # Count trainable parameters
    trainable_params = sum([tf.size(w).numpy() for w in model.trainable_weights])
    print(f"Trainable parameters: {trainable_params:,}")
    
    print("\n✓ Model built successfully!")
    
    # Test model with dummy input
    import numpy as np
    dummy_input = np.random.rand(1, *IMAGE_SIZE, 3).astype(np.float32)
    output = model.predict(dummy_input, verbose=0)
    
    print(f"\nTest prediction shape: {output.shape}")
    print(f"Prediction probabilities: {output[0]}")
    print(f"Predicted class: {np.argmax(output[0])} ({EMOTION_LABELS[np.argmax(output[0])]})")

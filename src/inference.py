"""
Inference Module for EEG Emotion Prediction
Loads trained model and makes predictions on uploaded EEG images
"""
import numpy as np
import json
import os
from PIL import Image
import tensorflow as tf
from tensorflow import keras

from config import (
    MODEL_PATH, PREPROCESSING_CONFIG_PATH, LABEL_MAPPING_PATH,
    IMAGE_SIZE, CONFIDENCE_THRESHOLD
)


class EmotionPredictor:
    """
    Emotion predictor class for loading model and making predictions
    """
    
    def __init__(self, model_path=MODEL_PATH, 
                 label_mapping_path=LABEL_MAPPING_PATH,
                 preprocessing_config_path=PREPROCESSING_CONFIG_PATH):
        """
        Initialize predictor
        
        Args:
            model_path: path to trained model
            label_mapping_path: path to label mapping JSON
            preprocessing_config_path: path to preprocessing config JSON
        """
        self.model_path = model_path
        self.label_mapping_path = label_mapping_path
        self.preprocessing_config_path = preprocessing_config_path
        
        self.model = None
        self.label_mapping = None
        self.preprocessing_config = None
        
        self.load_model()
        self.load_configs()
    
    def load_model(self):
        """Load trained model"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        print(f"Loading model from: {self.model_path}")
        self.model = keras.models.load_model(self.model_path)
        print("✓ Model loaded successfully")
    
    def load_configs(self):
        """Load label mapping and preprocessing config"""
        # Load label mapping
        if os.path.exists(self.label_mapping_path):
            with open(self.label_mapping_path, 'r') as f:
                self.label_mapping = json.load(f)
            # Convert string keys to integers
            self.label_mapping = {int(k): v for k, v in self.label_mapping.items()}
        else:
            # Default mapping
            self.label_mapping = {0: 'Happy', 1: 'Calm', 2: 'Sad', 3: 'Angry'}
        
        # Load preprocessing config
        if os.path.exists(self.preprocessing_config_path):
            with open(self.preprocessing_config_path, 'r') as f:
                self.preprocessing_config = json.load(f)
        else:
            # Default config
            self.preprocessing_config = {
                'image_size': IMAGE_SIZE,
                'normalization': 'rescaling'
            }
        
        print("✓ Configurations loaded successfully")
    
    def preprocess_image(self, image):
        """
        Preprocess image for model input
        
        Args:
            image: PIL Image or numpy array
        
        Returns:
            preprocessed_image: numpy array ready for model
        """
        # Convert to PIL Image if numpy array
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize to model input size
        target_size = tuple(self.preprocessing_config.get('image_size', IMAGE_SIZE))
        image = image.resize(target_size, Image.Resampling.LANCZOS)
        
        # Convert to numpy array
        img_array = np.array(image)
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    def predict(self, image, return_all_probabilities=False):
        """
        Predict emotion from EEG image
        
        Args:
            image: PIL Image, numpy array, or path to image file
            return_all_probabilities: whether to return all class probabilities
        
        Returns:
            prediction: dict with emotion, confidence, and optionally all probabilities
        """
        # Load image if path provided
        if isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"Image not found: {image}")
            image = Image.open(image)
        
        # Preprocess image
        preprocessed = self.preprocess_image(image)
        
        # Make prediction
        probabilities = self.model.predict(preprocessed, verbose=0)[0]
        
        # Get predicted class
        predicted_class = np.argmax(probabilities)
        confidence = float(probabilities[predicted_class])
        emotion = self.label_mapping[predicted_class]
        
        # Prepare result
        result = {
            'emotion': emotion,
            'confidence': confidence,
            'predicted_class': int(predicted_class)
        }
        
        if return_all_probabilities:
            result['all_probabilities'] = {
                self.label_mapping[i]: float(probabilities[i])
                for i in range(len(probabilities))
            }
        
        return result
    
    def predict_batch(self, images):
        """
        Predict emotions for batch of images
        
        Args:
            images: list of PIL Images, numpy arrays, or paths
        
        Returns:
            predictions: list of prediction dicts
        """
        predictions = []
        
        for image in images:
            try:
                prediction = self.predict(image, return_all_probabilities=True)
                predictions.append(prediction)
            except Exception as e:
                print(f"Error predicting image: {e}")
                predictions.append(None)
        
        return predictions


def predict_emotion(image_path, model_path=MODEL_PATH):
    """
    Convenience function to predict emotion from image path
    
    Args:
        image_path: path to EEG image
        model_path: path to trained model
    
    Returns:
        prediction: dict with emotion and confidence
    """
    predictor = EmotionPredictor(model_path=model_path)
    return predictor.predict(image_path, return_all_probabilities=True)


if __name__ == "__main__":
    import sys
    
    print("EEG Emotion Predictor")
    print("=" * 50)
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"\n⚠ Model not found: {MODEL_PATH}")
        print("Please train the model first using train.py")
        sys.exit(1)
    
    # Test prediction
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        
        if not os.path.exists(image_path):
            print(f"Error: Image not found: {image_path}")
            sys.exit(1)
        
        print(f"\nPredicting emotion for: {image_path}")
        
        # Make prediction
        predictor = EmotionPredictor()
        result = predictor.predict(image_path, return_all_probabilities=True)
        
        print("\n" + "=" * 50)
        print("PREDICTION RESULTS")
        print("=" * 50)
        print(f"Emotion: {result['emotion']}")
        print(f"Confidence: {result['confidence']:.2%}")
        
        print("\nAll Probabilities:")
        for emotion, prob in result['all_probabilities'].items():
            bar = '█' * int(prob * 50)
            print(f"  {emotion:10s}: {prob:.2%} {bar}")
    
    else:
        print("\nUsage: python inference.py <image_path>")
        print("Example: python inference.py ../examples/test_spectrogram.png")

"""
Quick Training Script for Demo
Trains model for just a few epochs to verify everything works
"""
import sys
import os

# Reduce TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from train import train_model

if __name__ == "__main__":
    print("=" * 70)
    print("QUICK TRAINING TEST")
    print("=" * 70)
    print("\nTraining for 5 epochs (demo mode)")
    print("This will verify the training pipeline works correctly.\n")
    
    # Train with reduced epochs for quick test
    model, history = train_model(
        dataset_info_path='../generated_images/dataset_info.json',
        epochs=5,  # Just 5 epochs for quick test
        batch_size=8,  # Smaller batch size for demo
        fine_tune=False  # Skip fine-tuning for quick test
    )
    
    print("\n" + "=" * 70)
    print("QUICK TRAINING TEST COMPLETE!")
    print("=" * 70)
    print("\n✓ Training pipeline verified!")
    print("✓ Model saved successfully!")
    print("\nYou can now run the Streamlit app:")
    print("  streamlit run app.py")

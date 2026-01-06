"""
NeuroAI - EEG Emotion Detection Streamlit App
Upload EEG brain-wave images and predict emotions
"""
import streamlit as st
import sys
import os
from PIL import Image
import numpy as np
from datetime import datetime

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.inference import EmotionPredictor
from src.config import MODEL_PATH, EMOTION_LABELS


# Page configuration
st.set_page_config(
    page_title="NeuroAI - Emotion Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .emotion-card {
        padding: 2rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        text-align: center;
        margin: 1rem 0;
    }
    .emotion-name {
        font-size: 2.5rem;
        font-weight: bold;
        margin-bottom: 0.5rem;
    }
    .confidence-score {
        font-size: 1.5rem;
        opacity: 0.9;
    }
    .prob-bar {
        background-color: #f0f0f0;
        border-radius: 5px;
        overflow: hidden;
        margin: 0.5rem 0;
    }
    .prob-fill {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        height: 30px;
        display: flex;
        align-items: center;
        padding-left: 10px;
        color: white;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables"""
    if 'predictor' not in st.session_state:
        st.session_state.predictor = None
    if 'prediction_history' not in st.session_state:
        st.session_state.prediction_history = []
    if 'model_loaded' not in st.session_state:
        st.session_state.model_loaded = False


def load_model():
    """Load the emotion predictor model"""
    try:
        if not os.path.exists(MODEL_PATH):
            st.error(f"⚠️ Model not found at: {MODEL_PATH}")
            st.info("Please train the model first using the training script.")
            return False
        
        with st.spinner("Loading model..."):
            st.session_state.predictor = EmotionPredictor()
            st.session_state.model_loaded = True
        
        st.success("✓ Model loaded successfully!")
        return True
    
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return False


def display_prediction(result, uploaded_image):
    """Display prediction results"""
    st.markdown("---")
    
    # Display image and results side by side
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📊 Uploaded EEG Image")
        st.image(uploaded_image, use_container_width=True)
    
    with col2:
        st.subheader("🎯 Prediction Results")
        
        # Main emotion card
        emotion = result['emotion']
        confidence = result['confidence']
        
        st.markdown(f"""
        <div class="emotion-card">
            <div class="emotion-name">{emotion}</div>
            <div class="confidence-score">Confidence: {confidence:.1%}</div>
        </div>
        """, unsafe_allow_html=True)
        
        # All probabilities
        if 'all_probabilities' in result:
            st.subheader("📈 All Emotion Probabilities")
            
            for emotion_name, prob in sorted(
                result['all_probabilities'].items(),
                key=lambda x: x[1],
                reverse=True
            ):
                # Create progress bar
                st.markdown(f"**{emotion_name}**")
                st.progress(prob)
                st.caption(f"{prob:.1%}")


def main():
    """Main Streamlit app"""
    initialize_session_state()
    
    # Header
    st.markdown('<div class="main-header">🧠 NeuroAI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Emotion Detection from EEG Brain-Wave Images</div>',
        unsafe_allow_html=True
    )
    
    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.write("""
        **NeuroAI** uses deep learning to predict emotions from EEG brain-wave images.
        
        **Supported Emotions:**
        - 😊 Happy
        - 😌 Calm
        - 😢 Sad
        - 😠 Angry
        
        **How to use:**
        1. Upload an EEG brain-wave image
        2. Click 'Predict Emotion'
        3. View the results!
        """)
        
        st.markdown("---")
        
        st.header("📁 Supported Formats")
        st.write("- PNG (.png)")
        st.write("- JPEG (.jpg, .jpeg)")
        
        st.markdown("---")
        
        # Model info
        if st.session_state.model_loaded:
            st.success("✓ Model Ready")
        else:
            st.warning("⚠ Model Not Loaded")
        
        # Load model button
        if not st.session_state.model_loaded:
            if st.button("🔄 Load Model", use_container_width=True):
                load_model()
        
        # Clear history button
        if st.session_state.prediction_history:
            if st.button("🗑️ Clear History", use_container_width=True):
                st.session_state.prediction_history = []
                st.rerun()
    
    # Main content
    # Auto-load model on first run
    if not st.session_state.model_loaded:
        load_model()
    
    if st.session_state.model_loaded:
        # File uploader
        st.subheader("📤 Upload EEG Image")
        uploaded_file = st.file_uploader(
            "Choose an EEG brain-wave image",
            type=['png', 'jpg', 'jpeg'],
            help="Upload a spectrogram or waveform plot of EEG signals"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                st.image(image, caption="Uploaded Image", use_container_width=True)
            
            # Predict button
            st.markdown("---")
            col1, col2, col3 = st.columns([1, 1, 1])
            with col2:
                predict_button = st.button(
                    "🔮 Predict Emotion",
                    use_container_width=True,
                    type="primary"
                )
            
            if predict_button:
                with st.spinner("Analyzing EEG patterns..."):
                    try:
                        # Make prediction
                        result = st.session_state.predictor.predict(
                            image,
                            return_all_probabilities=True
                        )
                        
                        # Display results
                        display_prediction(result, image)
                        
                        # Add to history
                        st.session_state.prediction_history.append({
                            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            'emotion': result['emotion'],
                            'confidence': result['confidence']
                        })
                    
                    except Exception as e:
                        st.error(f"Error during prediction: {e}")
        
        # Prediction history
        if st.session_state.prediction_history:
            st.markdown("---")
            st.subheader("📜 Prediction History")
            
            # Display as table
            history_data = []
            for i, pred in enumerate(reversed(st.session_state.prediction_history[-10:])):
                history_data.append({
                    "#": len(st.session_state.prediction_history) - i,
                    "Timestamp": pred['timestamp'],
                    "Emotion": pred['emotion'],
                    "Confidence": f"{pred['confidence']:.1%}"
                })
            
            st.table(history_data)
    
    else:
        st.warning("⚠️ Please load the model to start making predictions.")
        st.info("Click the 'Load Model' button in the sidebar.")
    
    # Footer
    st.markdown("---")
    st.markdown(
        '<div style="text-align: center; color: #666;">Built with ❤️ using Streamlit & TensorFlow</div>',
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()

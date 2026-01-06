"""
FastAPI REST API for NeuroAI
Provides HTTP endpoints for emotion prediction
"""
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
import io
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from inference import EmotionPredictor
from config import MODEL_PATH

# Initialize FastAPI app
app = FastAPI(
    title="NeuroAI API",
    description="Emotion detection from EEG brain-wave images",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize predictor
predictor = None

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    global predictor
    try:
        predictor = EmotionPredictor()
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"⚠ Warning: Could not load model: {e}")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "NeuroAI Emotion Detection API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "health": "/health",
            "model_info": "/model/info"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": predictor is not None
    }


@app.get("/model/info")
async def model_info():
    """Get model information"""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_path": MODEL_PATH,
        "emotions": predictor.label_mapping,
        "image_size": predictor.preprocessing_config.get('image_size', [224, 224])
    }


@app.post("/predict")
async def predict_emotion(file: UploadFile = File(...)):
    """
    Predict emotion from uploaded EEG image
    
    Args:
        file: Uploaded image file (PNG/JPEG)
    
    Returns:
        JSON with emotion prediction and confidence scores
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Make prediction
        result = predictor.predict(image, return_all_probabilities=True)
        
        return JSONResponse(content={
            "success": True,
            "prediction": {
                "emotion": result['emotion'],
                "confidence": result['confidence'],
                "predicted_class": result['predicted_class']
            },
            "probabilities": result['all_probabilities']
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/predict/batch")
async def predict_batch(files: list[UploadFile] = File(...)):
    """
    Predict emotions for multiple images
    
    Args:
        files: List of uploaded image files
    
    Returns:
        JSON with predictions for all images
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 images per batch")
    
    results = []
    
    for idx, file in enumerate(files):
        try:
            contents = await file.read()
            image = Image.open(io.BytesIO(contents))
            
            result = predictor.predict(image, return_all_probabilities=True)
            
            results.append({
                "file_index": idx,
                "filename": file.filename,
                "emotion": result['emotion'],
                "confidence": result['confidence'],
                "probabilities": result['all_probabilities']
            })
        
        except Exception as e:
            results.append({
                "file_index": idx,
                "filename": file.filename,
                "error": str(e)
            })
    
    return JSONResponse(content={
        "success": True,
        "count": len(results),
        "predictions": results
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

# NeuroAI Deployment Guide

## 🚀 Deployment Options

This guide covers multiple deployment options for the NeuroAI system.

---

## Option 1: Local Deployment (Current)

### Running Locally
```bash
cd "/Users/srivardhan/EEG "
source venv/bin/activate
streamlit run app.py
```

**Access**: http://localhost:8501

---

## Option 2: Docker Deployment

### Build and Run with Docker

```bash
# Build Docker image
docker build -t neuroai:latest .

# Run container
docker run -p 8501:8501 neuroai:latest
```

### Using Docker Compose

```bash
# Start services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

**Access**: http://localhost:8501

---

## Option 3: Streamlit Cloud

### Prerequisites
- GitHub account
- Push code to GitHub repository

### Steps

1. **Prepare Repository**
```bash
# Create .streamlit/config.toml
mkdir -p .streamlit
cat > .streamlit/config.toml << EOF
[server]
headless = true
port = 8501

[theme]
primaryColor = "#667eea"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f0f2f6"
textColor = "#262730"
EOF
```

2. **Push to GitHub**
```bash
git init
git add .
git commit -m "Initial commit"
git remote add origin <your-repo-url>
git push -u origin main
```

3. **Deploy on Streamlit Cloud**
- Go to https://streamlit.io/cloud
- Click "New app"
- Select your repository
- Set main file: `app.py`
- Click "Deploy"

**Note**: Upload your trained model to the repository or use a cloud storage link.

---

## Option 4: FastAPI REST API

### Run API Server

```bash
# Install additional dependencies
pip install fastapi uvicorn python-multipart

# Run API
python api.py
```

**Access**: http://localhost:8000

### API Endpoints

#### Health Check
```bash
curl http://localhost:8000/health
```

#### Predict Emotion
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@path/to/eeg_image.png"
```

#### Batch Prediction
```bash
curl -X POST "http://localhost:8000/predict/batch" \
  -F "files=@image1.png" \
  -F "files=@image2.png"
```

### API Documentation
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

---

## Option 5: Heroku Deployment

### Prerequisites
- Heroku account
- Heroku CLI installed

### Steps

1. **Create Procfile**
```bash
cat > Procfile << EOF
web: streamlit run app.py --server.port=\$PORT --server.address=0.0.0.0
EOF
```

2. **Create setup.sh**
```bash
cat > setup.sh << EOF
mkdir -p ~/.streamlit/
echo "[server]
headless = true
port = \$PORT
enableCORS = false
" > ~/.streamlit/config.toml
EOF
```

3. **Deploy**
```bash
# Login to Heroku
heroku login

# Create app
heroku create neuroai-app

# Push code
git push heroku main

# Open app
heroku open
```

---

## Option 6: AWS Deployment

### Using AWS EC2

1. **Launch EC2 Instance**
- AMI: Ubuntu 22.04
- Instance type: t2.medium or larger
- Security group: Allow ports 22, 8501

2. **Setup on EC2**
```bash
# SSH into instance
ssh -i your-key.pem ubuntu@<ec2-ip>

# Install dependencies
sudo apt update
sudo apt install python3.11 python3.11-venv git

# Clone repository
git clone <your-repo-url>
cd EEG

# Setup virtual environment
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run with nohup
nohup streamlit run app.py &
```

### Using AWS Elastic Beanstalk

1. **Install EB CLI**
```bash
pip install awsebcli
```

2. **Initialize and Deploy**
```bash
eb init -p python-3.11 neuroai
eb create neuroai-env
eb open
```

---

## Option 7: Google Cloud Platform

### Using Cloud Run

1. **Build and Push Container**
```bash
# Build for Cloud Run
gcloud builds submit --tag gcr.io/PROJECT_ID/neuroai

# Deploy
gcloud run deploy neuroai \
  --image gcr.io/PROJECT_ID/neuroai \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated
```

---

## Environment Variables

For production deployments, set these environment variables:

```bash
# TensorFlow logging
export TF_CPP_MIN_LOG_LEVEL=2

# Model path (if using external storage)
export MODEL_PATH=/path/to/model.h5

# API keys (if needed)
export API_KEY=your-secret-key
```

---

## Performance Optimization

### For Production

1. **Model Optimization**
```python
# Convert to TFLite for faster inference
import tensorflow as tf

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open('model.tflite', 'wb') as f:
    f.write(tflite_model)
```

2. **Caching**
```python
# Add caching to Streamlit
@st.cache_resource
def load_model():
    return EmotionPredictor()
```

3. **Load Balancing**
- Use Nginx for load balancing
- Deploy multiple instances
- Use Redis for session management

---

## Monitoring

### Application Monitoring

```bash
# Install monitoring tools
pip install prometheus-client

# Add metrics endpoint
from prometheus_client import Counter, Histogram
predictions_total = Counter('predictions_total', 'Total predictions')
prediction_duration = Histogram('prediction_duration_seconds', 'Prediction duration')
```

### Logging

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('neuroai.log'),
        logging.StreamHandler()
    ]
)
```

---

## Security

### Best Practices

1. **API Authentication**
```python
from fastapi.security import APIKeyHeader

API_KEY = "your-secret-key"
api_key_header = APIKeyHeader(name="X-API-Key")

@app.post("/predict")
async def predict(api_key: str = Depends(api_key_header)):
    if api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")
```

2. **HTTPS**
- Use SSL/TLS certificates
- Enable HTTPS in production
- Use Let's Encrypt for free certificates

3. **Rate Limiting**
```python
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

@app.post("/predict")
@limiter.limit("10/minute")
async def predict():
    ...
```

---

## Cost Estimation

### Monthly Costs (Approximate)

| Platform | Cost | Notes |
|----------|------|-------|
| Streamlit Cloud | Free | Community tier, limited resources |
| Heroku | $7-25 | Hobby/Professional dynos |
| AWS EC2 | $10-50 | t2.medium instance |
| Google Cloud Run | $5-20 | Pay per use |
| Docker (Local) | $0 | Self-hosted |

---

## Troubleshooting

### Common Issues

1. **Model not loading**
```bash
# Check model file exists
ls -lh models/emotion_classifier.h5

# Verify permissions
chmod 644 models/emotion_classifier.h5
```

2. **Port already in use**
```bash
# Find process using port
lsof -i :8501

# Kill process
kill -9 <PID>
```

3. **Memory issues**
```bash
# Reduce batch size in config.py
BATCH_SIZE = 8  # Instead of 32
```

---

## Next Steps

1. Choose deployment option
2. Set up monitoring
3. Configure domain name
4. Enable HTTPS
5. Set up CI/CD pipeline

---

For questions, see [README.md](README.md) or [QUICK_REFERENCE.md](QUICK_REFERENCE.md)

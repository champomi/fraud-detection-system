# ============================================================
# FRAUD DETECTION API — FastAPI
# ============================================================
# THIS IS NOT A NOTEBOOK CELL. This is a standalone Python file.
# It creates a live API that receives transactions and returns
# fraud predictions using our trained XGBoost model.
#
# WHAT IS THIS FILE?
#   A web server that listens for incoming transaction data,
#   passes it through our trained model, and returns:
#   - Is it fraud? (yes/no)
#   - How confident is the model? (probability 0-100%)
#   - Risk level (low/medium/high)
#
# WHAT IS FastAPI?
#   A Python framework that turns our model into an online service.
#   Like building a drive-through window for our model.
#   Anyone can send a transaction → FastAPI receives it →
#   passes to model → model predicts → FastAPI sends back answer.
#
# WHAT IS uvicorn?
#   The engine that runs FastAPI. Like electricity powering a machine.
#   FastAPI = the machine. uvicorn = the power.
#
# WHAT IS AN API?
#   API = Application Programming Interface.
#   A way for computers to talk to each other.
#   A bank's app sends transaction data → our API responds with
#   "fraud" or "not fraud". No human involved. Milliseconds.
#
# WHAT IS AN ENDPOINT?
#   An endpoint is a specific URL that accepts requests.
#   Like different windows at a bank:
#     /predict = "send me a transaction, I'll tell you if it's fraud"
#     /health = "are you alive and working?"
#   Each endpoint does one specific job.
#
# HOW TO RUN THIS:
#   In the terminal, type:
#     cd app
#     uvicorn main:app --reload
#   Then open browser: http://127.0.0.1:8000/docs
#   This opens a test page where you can try the API.
# ============================================================

from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import os

# ============================================================
# STEP 1: CREATE THE FastAPI APP
# ============================================================
# FastAPI() creates the application
# title, description, version = metadata shown on the docs page

app = FastAPI(
    title="Fraud Detection API",
    description="Real-time credit card fraud detection using XGBoost. "
                "Send a transaction and get a fraud prediction back.",
    version="1.0.0"
)

# ============================================================
# STEP 2: LOAD THE TRAINED MODEL AND CONFIG
# ============================================================
# We saved these in Cell 17 of our notebook
# joblib.load() = load the saved model from the .pkl file
# The model is loaded ONCE when the server starts, not every request
# This makes predictions fast (milliseconds)

# Path to our saved model files
# os.path.dirname(__file__) = the folder this file is in (app/)
# ../models/ = go up one level, then into models folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, '..', 'models', 'xgboost_fraud_model.pkl')
CONFIG_PATH = os.path.join(BASE_DIR, '..', 'models', 'model_config.pkl')

model = joblib.load(MODEL_PATH)
config = joblib.load(CONFIG_PATH)
threshold = config['best_threshold']

print(f"Model loaded: {config['model_type']}")
print(f"Threshold: {threshold}")
print(f"Expected features: {len(config['features'])}")

# ============================================================
# STEP 3: DEFINE THE INPUT FORMAT
# ============================================================
# BaseModel tells FastAPI what data to expect.
# When someone sends a transaction, it MUST have these fields.
# If any field is missing, FastAPI automatically returns an error.
#
# We need all 32 features that our model was trained on:
# V1-V28 (from PCA), Amount_scaled, Time_scaled, Hour, Log_Amount

class Transaction(BaseModel):
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount_scaled: float
    Time_scaled: float
    Hour: float
    Log_Amount: float

# ============================================================
# STEP 4: CREATE THE ENDPOINTS
# ============================================================

# ENDPOINT 1: HEALTH CHECK
# Simple endpoint to verify the API is running
# GET request to /health returns {"status": "healthy"}
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model": config['model_type'],
        "threshold": threshold,
        "model_f1": config['f1'],
        "model_precision": config['precision']
    }

# ENDPOINT 2: PREDICT FRAUD
# This is the main endpoint — receives a transaction, returns prediction
# POST request to /predict with transaction data
@app.post("/predict")
def predict_fraud(transaction: Transaction):
    
    # Convert the incoming transaction to a numpy array
    # The model expects a 2D array: [[feature1, feature2, ...]]
    # transaction.dict() = convert to dictionary
    # .values() = get just the numbers
    features = np.array(list(transaction.dict().values())).reshape(1, -1)
    # reshape(1, -1) = make it 1 row with as many columns as needed
    
    # Get probability from the model
    # predict_proba() returns [[prob_not_fraud, prob_fraud]]
    # [0][1] = first transaction, fraud probability
    fraud_probability = model.predict_proba(features)[0][1]
    
    # Apply our tuned threshold (0.9)
    is_fraud = bool(fraud_probability >= threshold)
    
    # Determine risk level based on probability
    if fraud_probability >= 0.9:
        risk_level = "HIGH"
    elif fraud_probability >= 0.5:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"
    
    # Return the prediction
    return {
        "is_fraud": is_fraud,
        "fraud_probability": round(float(fraud_probability), 4),
        "risk_level": risk_level,
        "threshold_used": threshold,
        "message": f"Transaction {'IS FRAUD' if is_fraud else 'is legitimate'} "
                   f"(probability: {fraud_probability*100:.1f}%)"
    }

# ENDPOINT 3: MODEL INFO
# Returns information about the model
@app.get("/model-info")
def model_info():
    return {
        "model_type": config['model_type'],
        "threshold": threshold,
        "metrics": {
            "precision": config['precision'],
            "recall": config['recall'],
            "f1": config['f1'],
            "auc": config['auc']
        },
        "features_required": config['features'],
        "total_features": len(config['features'])
    }

# 🔍 Real-Time Credit Card Fraud Detection System

An end-to-end machine learning system that detects fraudulent credit card transactions in real-time using multiple models, deployed as a REST API with experiment tracking.

## 🎯 Project Overview

This project builds a complete fraud detection pipeline — from data exploration to live API deployment. It demonstrates the full ML engineering lifecycle: data analysis, model training, deep learning, NLP, API development, containerization, and MLOps.

**Dataset:** 284,807 real credit card transactions (Kaggle) with extreme class imbalance (99.83% legitimate, 0.17% fraud).

**Best Model:** XGBoost with tuned threshold achieving 91% precision and 81% recall with only 8 false alarms out of 56,962 test transactions.

## 📊 Model Comparison

| Model | Precision | Recall | F1 Score | AUC | False Alarms |
|-------|-----------|--------|----------|-----|--------------|
| Logistic Regression (baseline) | 0.06 | 0.91 | 0.11 | 0.97 | 1,491 |
| XGBoost (default) | 0.79 | 0.84 | 0.81 | 0.97 | 22 |
| XGBoost + SMOTE | 0.43 | 0.87 | 0.57 | 0.97 | 115 |
| **XGBoost (tuned) ✓** | **0.91** | **0.81** | **0.85** | **0.97** | **8** |
| Autoencoder | 0.46 | 0.57 | 0.46 | 0.95 | 91 |

## 🏗️ Architecture
```
Transaction → FastAPI Endpoint → XGBoost Model → Fraud Prediction
                                → Autoencoder   → Anomaly Score
                                → Response: {is_fraud, probability, risk_level}
```

## 🛠️ Tech Stack

- **ML/DL:** scikit-learn, XGBoost, PyTorch (Autoencoder)
- **NLP:** HuggingFace Transformers (sentence-transformers/all-MiniLM-L6-v2)
- **API:** FastAPI + Uvicorn
- **MLOps:** MLflow experiment tracking
- **Containerization:** Docker
- **Data:** pandas, numpy, matplotlib

## 📁 Project Structure
```
fraud-detection-system/
├── app/
│   └── main.py                 # FastAPI application
├── data/
│   └── creditcard.csv          # Kaggle dataset
├── models/
│   ├── xgboost_fraud_model.pkl # Trained model
│   └── model_config.pkl        # Model configuration
├── notebooks/
│   └── 01_eda_and_baseline.ipynb  # Full analysis notebook
├── monitoring/                 # MLflow tracking
├── Dockerfile                  # Container configuration
├── requirements.txt            # Python dependencies
└── README.md
```

## 🚀 Quick Start

### 1. Clone and Setup
```bash
git clone https://github.com/YOUR_USERNAME/fraud-detection-system.git
cd fraud-detection-system
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the API
```bash
cd app
uvicorn main:app --reload
```
Open `http://127.0.0.1:8000/docs` to test the API.

### 3. View Experiment Tracking
```bash
cd notebooks
mlflow ui
```
Open `http://127.0.0.1:5000` to view the MLflow dashboard.

### 4. Run with Docker
```bash
docker build -t fraud-detection-api .
docker run -p 8000:8000 fraud-detection-api
```

## 📈 Key Results

- **91% Precision:** When the model flags fraud, it's correct 91% of the time
- **81% Recall:** Catches 81% of all fraudulent transactions
- **8 False Alarms:** Only 8 innocent transactions wrongly flagged out of 56,962
- **Real-time:** Predictions returned in milliseconds via REST API
- **Multiple approaches:** Supervised (XGBoost) + Unsupervised (Autoencoder) + NLP

## 🔬 What I Learned

- **Accuracy is misleading** for imbalanced data — a model predicting "not fraud" every time gets 99.83% accuracy but catches zero fraud
- **SMOTE didn't help** because XGBoost's scale_pos_weight already handled class imbalance effectively
- **Threshold tuning** improved F1 from 0.81 to 0.85 by changing the decision cutoff from 0.5 to 0.9
- **Autoencoders** detect fraud differently — by learning what "normal" looks like rather than what "fraud" looks like
- **NLP embeddings** from Transformers can capture merchant text meaning, adding another signal for detection

## 📬 Contact

**Henrique** — Aspiring ML Engineer
- Currently completing BEng General Engineering at Teesside University
- Background in Aerospace Systems Engineering
- Transitioning from Quality Engineering to ML/AI

---
*Built as a portfolio project demonstrating end-to-end ML engineering skills.*
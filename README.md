# FinSecure: Federated AI Platform for Cross-Bank Fraud Detection

A highly scalable **edge-powered fintech security platform** that enables multiple financial institutions to collaboratively detect and prevent complex financial fraud and money laundering attacks **without sharing raw customer data**.

This project was developed for the **Prayatna 3.0 Hackathon (Cybersecurity Track)**.

---

# Problem Statement

Financial fraud and money laundering increasingly involve **multiple banks and multi-hop transaction chains**.

Traditional fraud detection systems operate **within a single bank**, which makes it difficult to detect:

- Cross-bank fraud rings
- Money laundering networks
- Multi-hop transaction chains
- Coordinated fraud attacks

However, sharing raw financial data between institutions is restricted due to:

- Privacy regulations
- Financial compliance policies
- Security risks

This project proposes a **federated AI system** where banks collaborate through **model intelligence rather than raw data sharing**.

---

# Key Features

• Cross-bank fraud detection  
• Privacy-preserving federated learning  
• Graph-based fraud network analysis  
• Edge-based fraud detection models  
• Multi-model ensemble risk scoring  
• API-based model deployment  

---

# System Architecture

The platform consists of **three main layers**.
Bank Edge Models
      │
      ▼
Local Fraud Detection
      │
      ▼
Federated Learning Aggregation
      │
      ▼
Global Fraud Graph Analysis
      │
      ▼
Fraud Detection API
      │
      ▼
Monitoring Dashboard


### Architecture Components

1. **Edge Fraud Detection Layer**
   - Each bank runs AI models locally.
   - Raw transaction data never leaves the bank.

2. **Federated Learning Layer**
   - Banks share model updates instead of data.

3. **Global Fraud Intelligence Layer**
   - Aggregates patterns across institutions.
   - Detects multi-hop fraud networks.

---

# Machine Learning Models

This platform uses a **multi-model fraud detection pipeline**.

## 1 Autoencoder (Anomaly Detection)

Purpose:
Detect previously unseen or unknown fraud patterns.

Approach:

- Trained only on **normal transactions**
- Learns compressed representations of legitimate behaviour
- Fraud transactions produce **high reconstruction error**

Workflow:
Transaction Data
│
Encoder Network
│
Latent Representation
│
Decoder Network
│
Reconstruction Error → Fraud Score

Location:
models/autoencoder/


---

## 2 XGBoost Fraud Classifier

Purpose:

Detect **known fraud patterns** using supervised learning.

XGBoost is chosen due to:

- high performance on tabular data
- strong fraud detection accuracy
- ability to handle class imbalance

Features used include:

- transaction amount
- user behaviour patterns
- time-based features
- transaction frequency

Location:
models/xgboost/


---

## 3 Graph Neural Network (Planned)

Purpose:

Detect **fraud rings and money laundering networks**.

Fraud often appears as **transaction chains** across accounts.

Example:
Account A → Account B → Account C → Account D


These patterns are difficult for traditional models to detect.

A **Graph Neural Network (GNN)** will analyze the **transaction graph structure**.

Recommended models:

- Graph Convolutional Networks (GCN)
- GraphSAGE
- Graph Attention Networks (GAT)

Libraries:
PyTorch Geometric
Deep Graph Library


---

# Ensemble Risk Scoring

Final fraud risk score is computed by combining multiple models.
Final Risk Score =

0.35 * XGBoost Score
+0.35 * Autoencoder Score
+0.30 * Graph Neural Network Score

Transactions exceeding the threshold trigger fraud alerts.

---

# API Layer

The API layer exposes fraud detection services.

Location:
api/

Files include:
autoencoder_api.py
xgboost_api.py
combine_models.py
anomaly_detector_call.py
fraud_detection_call.py


Functions:

• Load trained models  
• Process transaction inputs  
• Generate fraud scores  
• Combine model outputs  

---

# Dataset

Two datasets are used for experimentation.

### Synthetic Banking Dataset

File:
data/users_5_per.csv


Used for:

- training anomaly detection models
- testing behaviour-based fraud patterns

---

### Fraud Detection Dataset

File:
data/fraud_detection_dataset.csv

Used for:

- supervised fraud classification
- training XGBoost model

---

# Recommended External Datasets

Future improvements may use:

Credit Card Fraud Dataset  
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Elliptic Bitcoin Transaction Dataset  
https://www.kaggle.com/datasets/ellipticco/elliptic-data-set

These enable **graph-based money laundering detection**.

---

# Technology Stack

Programming Language
Python


Machine Learning
TensorFlow
Scikit-Learn
XGBoost


Graph Analytics
NetworkX
PyTorch Geometric


Backend
FastAPI


Federated Learning
Flower Framework


---

# Installation

Clone repository:
git clone https://github.com/Krishna19r
/finsecure-federated-fraud-detection

Navigate to project:
cd finsecure-federated-fraud-detection


Create virtual environment:
python -m venv venv


Activate environment:
Windows
venv\Scripts\activate


Install dependencies:
pip install -r requirements.txt


---

# Running the Models

Train Autoencoder:

Open notebook:
models/autoencoder/auto_encoder_new.ipynb


Train XGBoost:


models/xgboost/xgboost_training_old.ipynb


---

# Running API

Example:


python api/combine_models.py


The API will accept transaction data and return a fraud score.

---

# Future Improvements

• Graph Neural Network integration  
• Federated learning across institutions  
• Real-time streaming fraud detection  
• Blockchain-based audit trail  
• Fraud visualization dashboard  

---

# Authors

Developed for **Prayatna 3.0 Hackathon**
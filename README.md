# FraudShield — Federated AI Platform for Cross-Bank Fraud Detection

A highly scalable **edge-powered fintech security platform** that enables multiple financial institutions to collaboratively detect and prevent complex financial fraud and money laundering attacks **without sharing raw customer data**.

Developed for **Prayatna 3.0 Hackathon (Cybersecurity Track)**.

---

## The Problem

Financial fraud and money laundering increasingly involve **multiple banks and multi-hop transaction chains**. Traditional fraud detection operates within a single institution, making it blind to:

- Cross-bank fraud rings
- Multi-hop money laundering networks (A → B → C → D)
- Structuring attacks — splitting amounts to stay below reporting thresholds
- Coordinated fraud across institutions

Sharing raw financial data between banks is prohibited by privacy regulations, compliance policies, and security requirements. FraudShield solves this with **federated AI** — banks collaborate through model intelligence, never raw data.

---

## How It Works

```
Bank A (Edge Agent)    Bank B (Edge Agent)    Bank C (Edge Agent)
       │                       │                       │
  Local Training          Local Training          Local Training
  (data stays here)       (data stays here)       (data stays here)
       │                       │                       │
       └───────────────────────┴───────────────────────┘
                               │
                  Encrypted model updates only
                  (raw transactions never leave)
                               │
                  ┌────────────▼────────────┐
                  │   FL Aggregation Server │
                  │   FedAvg + DP Noise     │
                  └────────────┬────────────┘
                               │
                  ┌────────────▼────────────┐
                  │   Graph Engine          │
                  │   Cross-bank fraud      │
                  │   pattern detection     │
                  └────────────┬────────────┘
                               │
                  ┌────────────▼────────────┐
                  │   FastAPI + React       │
                  │   SOC Dashboard         │
                  └─────────────────────────┘
```

**The core privacy guarantee:** Each bank's raw transactions never leave its perimeter. Only model gradients (with differential privacy noise applied) and SHA-256 hashed entity IDs cross institutional boundaries.

---

## Project Structure

```
fraud-detection/
│
├── data/
│   ├── generate.py              # Synthetic transaction generator (3 banks, fraud patterns)
│   ├── HDFC_transactions.csv    # 5,000 txns with injected fraud rings
│   ├── SBI_transactions.csv
│   ├── ICICI_transactions.csv
│   └── combined_graph.json      # Anonymised cross-bank transaction graph
│
├── bank_agent/
│   ├── client.py                # Flower FL client — trains locally, sends only gradients
│   └── features.py              # 15-feature privacy-safe engineering pipeline
│
├── fl_server/
│   ├── server.py                # Multi-model FL server (MLP + AutoEncoder + XGBoost)
│   ├── run_all.py               # Orchestrator — launches server + 3 bank clients
│   ├── training_log.json        # Per-round metrics (AUC, F1, Recall) written each round
│   ├── global_model.json        # Aggregated global model weights
│   ├── mlp_model.pkl            # Saved MLP weights (post FL aggregation)
│   ├── ae_encoder.pkl           # Saved AutoEncoder encoder weights
│   ├── ae_decoder.pkl           # Saved AutoEncoder decoder weights
│   └── xgb_models.pkl           # Saved XGBoost models (one per bank, soft-voted)
│
├── graph_engine/
│   └── detector.py              # FraudGraphDetector — anonymised graph +
│                                #   STRUCTURING / CYCLING / FAN_OUT detectors
│
├── api/
│   └── main.py                  # FastAPI REST + WebSocket server
│
├── backend/
│   ├── main.py                  # Inference API (model loading + prediction)
│   ├── model_loader.py          # Loads MLP, AutoEncoder, XGBoost from pickle files
│   └── predictor.py             # Ensemble scoring pipeline
│
├── dashboard/                   # React SOC dashboard
│   └── ...
│
├── NewModels/
│   ├── auto_encoder.ipynb       # TensorFlow/Keras AutoEncoder — full training pipeline
│   ├── xgboost.ipynb            # XGBoost classifier — full training pipeline
│   ├── requirements.txt         # Model training dependencies
│   └── test.csv                 # Combined fraud/non-fraud test dataset
│
└── requirements.txt             # Backend dependencies
```

---

## Machine Learning Pipeline

FraudShield uses a **three-model ensemble** where each model catches a different fraud signature.

### Model 1 — MLP Classifier (Federated via FedAvg)

Detects known fraud patterns from structured transaction features. Trained locally at each bank via Flower federated learning. Only weight updates — never data — leave the bank.

- Architecture: `15 → 64 → 32 → 16 → 1`
- Federated via FedAvg weight averaging across all 3 banks
- Differential privacy: Gaussian noise `σ=0.01` applied before each weight transmission
- Implemented in: `bank_agent/client.py`

---

### Model 2 — AutoEncoder (TensorFlow/Keras)

Source: `NewModels/auto_encoder.ipynb`

Detects **novel, previously unseen** fraud patterns through anomaly detection. Trained exclusively on normal (non-fraud) user profiles — fraudulent transactions produce abnormally high reconstruction error.

**Architecture:**
```
Input (user + behavioural features)
           │
    Dense(256, ReLU) + L1 regularisation
           │
    Dense(128, ReLU)
           │
    Latent Representation
           │
    Dense(128, ReLU)
           │
    Dense(256, ReLU)
           │
    Reconstruction Output
           │
    Reconstruction Error → Anomaly Score
```

**Training data:** 100,000 synthetic non-fraud user profiles with realistic distributions across age, geography, account type, subscription plan, and behavioural patterns. 2,500 fraud profiles used for evaluation only.

**Fraud detection threshold:** Hybrid MAD + percentile approach — uses the minimum of:
- Median + 3 × Median Absolute Deviation (robust to outliers)
- 95th percentile of reconstruction errors on normal data

This dual-threshold strategy is more robust than a fixed percentile alone, especially when the reconstruction error distribution has heavy tails.

**Evaluation:** Precision-Recall curve, threshold sensitivity analysis across 90th–99th percentiles, confusion matrix, ROC-AUC.

**Saved artefacts:** `auto_encoder.keras`, `scaler.pkl`, `label_encoders.pkl`

---

### Model 3 — XGBoost Classifier

Source: `NewModels/xgboost.ipynb`

Strong performer on tabular transaction data. Handles class imbalance natively and captures non-linear feature interactions that simpler models miss — particularly useful for per-account behavioural baselines.

**Training data:** 200,000 synthetic transactions with realistic account behaviour, merchant patterns, rolling history, and injected fraud signals.

**Feature engineering:**

| Feature | Description |
|---|---|
| `amount_to_balance_ratio` | Transaction amount relative to account balance |
| `amount_to_income_ratio` | Transaction amount relative to customer income |
| `transaction_hour` | Hour of day |
| `transaction_dow` | Day of week |
| `rolling_avg_amount` | Per-account 5-transaction rolling mean (shift-1 to avoid data leakage) |
| `amount_vs_personal_avg` | Spike detector: this transaction ÷ account rolling average |
| `merchant_fraud_rate` | Per-merchant historical fraud rate, replaces raw merchant ID |

**Threshold selection:** Optimal decision threshold found via Precision-Recall curve — selects the point maximising F1 score rather than defaulting to 0.5.

**Evaluation outputs:** Confusion matrix, ROC curve with AUC, Precision-Recall curve, full classification report.

**Saved artefacts:** `model.pkl`, `label_encoders.pkl`

**Federated strategy — soft voting:**
XGBoost trees cannot be meaningfully weight-averaged the way neural network weights can. Instead, each bank trains its own XGBoost model locally; the server keeps all three and averages their probability outputs at inference:

```
p_final = mean(p_HDFC, p_SBI, p_ICICI)
```

This is equivalent to averaging the calibrated posterior `p(fraud | x)` across data silos. Each bank contributes its learned patterns without sharing any underlying transaction records.

---

### Ensemble Risk Score

```
Final Score = 0.25 × MLP + 0.35 × AutoEncoder + 0.40 × XGBoost
```

XGBoost receives the highest weight due to its stronger performance on tabular transaction data. The AutoEncoder holds 35% because its anomaly detection approach catches novel fraud patterns that the two supervised models, trained only on known fraud examples, may miss entirely.

---

## Graph-Based Fraud Detection

The `FraudGraphDetector` in `graph_engine/detector.py` builds a **privacy-preserving transaction graph** across all three banks. All node IDs are SHA-256 hashed — raw account numbers never appear anywhere in the graph.

**Three pattern detectors run on this graph:**

**STRUCTURING** — Smurfing detection. Flags senders where 80%+ of outgoing transactions fall in the ₹9,000–9,999 band, just below the ₹10,000 regulatory reporting threshold. Confidence: 0.90.

**CYCLING** — Layering/AML detection. Uses `nx.simple_cycles()` to find 3–6 hop cycles where total flow exceeds ₹1,00,000. Classic money laundering layering pattern. Confidence: 0.85.

**FAN_OUT** — Rapid dispersal detection. Flags nodes that send to 9+ receivers within a 2-hour window, indicating a money mule or coordinated fraud network. Confidence: 0.75.

---

## Privacy Architecture

| Layer | Mechanism |
|---|---|
| Raw data isolation | Transactions never leave the bank's local process |
| Identity anonymisation | SHA-256 hashing of all account IDs before graph insertion |
| Gradient privacy | Gaussian noise `σ=0.01` injected into weights before FL transmission |
| Model transport | Pickle serialisation (see Future Work for planned upgrade) |

**What crosses institutional boundaries:**
- Model weight arrays with DP noise applied — no transaction records
- SHA-256 hashed entity IDs — irreversible, cannot reconstruct account numbers
- Aggregated risk scores — no individual transaction details

---

## Feature Engineering Pipeline (15 Features)

Used by the federated MLP. All features are derived statistics — no raw account IDs or personal identifiers used as model inputs.

| Feature | Signal |
|---|---|
| `amount_log` | Log-normalised transaction amount |
| `amount_norm` | Linear normalisation (÷ 100,000) |
| `is_structuring_band` | Hard flag: ₹9,000–9,999 range |
| `is_round_k` | Multiples of ₹1,000 (money mule signal) |
| `amount_zscore` | Z-score vs sender's own transaction history |
| `txn_velocity_1h` | Sender transactions in last 1 hour |
| `txn_velocity_24h` | Sender transactions in last 24 hours |
| `unique_receivers_24h` | Distinct receivers in 24h window (fan-out signal) |
| `sender_avg_amount` | Sender's historical mean amount |
| `sender_std_amount` | Sender's historical std amount |
| `amount_vs_sender_avg` | This transaction ÷ sender mean (spike detector) |
| `receiver_in_degree` | Unique senders flowing into this receiver |
| `is_new_receiver` | 1 if sender has never transacted with this receiver before |
| `hour_of_day_sin` | Cyclical hour encoding (sin component) |
| `hour_of_day_cos` | Cyclical hour encoding (cos component) |

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness check — node, edge, and alert counts |
| `GET` | `/alerts` | All detected fraud alerts from the graph engine |
| `GET` | `/graph` | Transaction graph JSON for Sigma.js (capped at 500 nodes) |
| `POST` | `/score` | Ensemble risk score from all 3 models for a given transaction |
| `GET` | `/stats` | Aggregated stats, FL training log, per-model metrics |
| `GET` | `/model_comparison` | Per-round per-model AUC/F1 breakdown table |
| `WS` | `/ws/feed` | Live scored transaction stream, one message every 2 seconds |

---

## Setup and Running

### Prerequisites

- Python 3.11.9
- Node.js 18+ (for the dashboard)

### Installation

```bash
git clone https://github.com/Krishna19r/finsecure-federated-fraud-detection
cd fraud-detection

python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

### Running the Platform

```bash
# Step 1 — Generate synthetic transaction data (run once)
python data/generate.py

# Step 2 — Run federated learning across all 3 banks
python fl_server/run_all.py

# Step 3 — Start the API server (new terminal)
uvicorn api.main:app --reload --port 8000

# Step 4 — Start the React dashboard (new terminal)
cd dashboard
npm install
npm run dev
```

Dashboard: `http://localhost:5173`  
API docs: `http://localhost:8000/docs`

### Using the Improved Models from NewModels/

The notebooks produce better-trained AutoEncoder and XGBoost models compared to the FL-generated defaults, as they train on larger, more diverse datasets.

```bash
cd NewModels
pip install -r requirements.txt
jupyter notebook
```

1. Run all cells in `auto_encoder.ipynb` → produces `auto_encoder.keras`, `scaler.pkl`, `label_encoders.pkl`
2. Run all cells in `xgboost.ipynb` → produces `model.pkl`, `label_encoders.pkl`
3. Copy the generated files into `fl_server/`
4. Restart the API server — it will load the improved models automatically

---

## Technology Stack

| Layer | Technology |
|---|---|
| Federated Learning | Flower (flwr 1.8.0) |
| MLP (Federated) | scikit-learn MLPClassifier |
| AutoEncoder | TensorFlow / Keras |
| XGBoost | xgboost, scikit-learn |
| Graph Analytics | NetworkX |
| Backend API | FastAPI + Uvicorn |
| Frontend | React 18, JavaScript, Vite |
| Graph Visualisation | Sigma.js |
| Charts | Recharts |
| Data Processing | Pandas, NumPy |
| Privacy | SHA-256 hashing, Gaussian differential privacy noise |

---

## Future Work

### Model Transport Security — Model Masking

Currently, trained models are serialised using Python `pickle` files and exchanged via the local filesystem. This is the standard approach for a prototype environment.

**Planned upgrade:** The platform will adopt **model masking** (secure model aggregation) so that individual weight updates are never visible to the aggregation server:

- Each bank's weight update is encrypted with a per-round shared secret before transmission
- The aggregation server sees only the sum of masked weights — never any individual bank's contribution
- Cryptographically equivalent to secure multiparty computation for the weight averaging operation
- Libraries being evaluated: PySyft (OpenMined), TenSEAL (CKKS homomorphic encryption scheme)

### Additional Planned Improvements

- **Graph Neural Network** — Replace NetworkX pattern matching with GraphSAGE or GAT trained on the transaction graph for continuous, learned node-level fraud scoring
- **Real-time streaming** — Apache Kafka + Flink pipeline for sub-50ms transaction scoring at national scale
- **Zero-knowledge proofs** — Allow banks to prove a transaction is flagged without revealing the underlying reason, preserving privacy in cross-bank alert sharing
- **Regulatory gateway** — Native integration with RBI Financial Intelligence Unit (FIU-IND) reporting API and CRILC
- **Differential privacy accounting** — Replace the fixed `σ=0.01` noise multiplier with proper (ε, δ)-DP budget tracking per round using the Opacus library, with live epsilon reporting on the SOC dashboard

---

## Authors

Developed for **Prayatna 3.0 Hackathon — Cybersecurity Track**

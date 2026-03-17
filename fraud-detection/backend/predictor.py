import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.preprocessing import StandardScaler

from bank_agent.features import build_features, N_FEATURES

# --------------------------------------------------
# Global scaler (initialized once)
# --------------------------------------------------

scaler = StandardScaler()


# --------------------------------------------------
# Load and fit scaler on ALL training data
# --------------------------------------------------

def init_scaler():
    ROOT = Path(__file__).parent.parent
    DATA_DIR = ROOT / "data"

    dfs = []
    for bank in ["HDFC", "SBI", "ICICI"]:
        path = DATA_DIR / f"{bank}_transactions.csv"
        df = pd.read_csv(path)
        dfs.append(df)

    full_df = pd.concat(dfs, ignore_index=True)

    X, _ = build_features(full_df)

    scaler.fit(X)

    print("[PREDICTOR] Scaler initialized")


# --------------------------------------------------
# Preprocess single transaction
# --------------------------------------------------

def preprocess(txn: dict) -> np.ndarray:
    """
    txn must contain:
    sender, receiver, amount, timestamp
    """

    df = pd.DataFrame([txn])

    # Add dummy is_fraud (required by pipeline)
    df["is_fraud"] = 0

    X, _ = build_features(df)

    X_scaled = scaler.transform(X)

    return X_scaled


# --------------------------------------------------
# MLP Prediction
# --------------------------------------------------

def mlp_predict(model, X):
    prob = model.predict_proba(X)[0][1]
    return float(prob)


# --------------------------------------------------
# AutoEncoder Score (Reconstruction Error)
# --------------------------------------------------

def _ae_encode(encoder, X):
    h = X
    for i, (W, b) in enumerate(zip(encoder.coefs_, encoder.intercepts_)):
        h = h @ W + b
        if i < len(encoder.coefs_) - 1:
            h = np.maximum(0, h)
    return h


def _ae_decode(decoder, h):
    out = h
    for i, (W, b) in enumerate(zip(decoder.coefs_, decoder.intercepts_)):
        out = out @ W + b
        if i < len(decoder.coefs_) - 1:
            out = np.maximum(0, out)
    return out


def ae_score(encoder, decoder, X):
    encoded = _ae_encode(encoder, X)
    decoded = _ae_decode(decoder, encoded)

    if decoded.shape[1] != X.shape[1]:
        pad = X.shape[1] - decoded.shape[1]
        decoded = np.pad(decoded, ((0, 0), (0, pad)))

    mse = np.mean((X - decoded) ** 2, axis=1)[0]

    normalized = min(mse / 1.0, 1.0)

    return float(normalized)


# --------------------------------------------------
# XGBoost Prediction (ensemble across banks)
# --------------------------------------------------

def xgb_predict(xgb_models, X):
    probs = []

    for model in xgb_models.values():
        p = model.predict_proba(X)[0][1]
        probs.append(p)

    return float(np.mean(probs))


# --------------------------------------------------
# Ensemble
# --------------------------------------------------

def ensemble(mlp, ae, xgb):
    return 0.25 * mlp + 0.35 * ae + 0.40 * xgb


# --------------------------------------------------
# Main prediction function
# --------------------------------------------------

def predict(models: dict, txn: dict):
    X = preprocess(txn)

    mlp_score_val = mlp_predict(models["mlp"], X)
    ae_score_val = ae_score(models["encoder"], models["decoder"], X)
    xgb_score_val = xgb_predict(models["xgb_models"], X)

    final_score = ensemble(mlp_score_val, ae_score_val, xgb_score_val)

    decision = "fraud" if final_score > 0.5 else "legit"

    return {
        "fraud_score": float(final_score),
        "mlp_score": float(mlp_score_val),
        "ae_score": float(ae_score_val),
        "xgb_score": float(xgb_score_val),
        "decision": decision,
    }

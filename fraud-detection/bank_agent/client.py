"""
bank_agent/client.py — FraudShield Multi-Model Federated Client

Trains THREE models per round and sends their weights in one Flower call:
  Slot 0 … M-1   : MLP classifier weights       (FedAvg)
  Slot M … M+A-1 : AutoEncoder weights           (FedAvg)
  Slot -1         : XGBoost model as bytes array  (server keeps all 3, soft-votes)

Why three models?
  MLP:         Learns decision boundaries on feature combinations.
  AutoEncoder: Unsupervised anomaly detection via reconstruction error.
               Trained on NORMAL txns only — fraud causes high error.
  XGBoost:     Handles non-linear feature interactions and class imbalance
               natively via scale_pos_weight. Consistently outperforms MLP
               on tabular fraud data.

Why these metrics?
  Accuracy is useless on imbalanced data (fraud ≈ 10-30%).
  We report: AUC-ROC, F1, Precision, Recall — the actual fraud KPIs.
"""

from __future__ import annotations

import io
import os
import sys
import warnings
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import flwr as fl
from flwr.client import NumPyClient, start_numpy_client
import xgboost as xgb
from sklearn.neural_network import MLPClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score, log_loss
)

warnings.filterwarnings("ignore")

# ── Path setup ────────────────────────────────────────────────────────────────
_HERE = Path(__file__).parent
ROOT  = _HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bank_agent.features import build_features, N_FEATURES  # noqa: E402

# ── Config ────────────────────────────────────────────────────────────────────
BANK_ID        = os.environ.get("BANK_ID", "HDFC")
DATA_PATH      = ROOT / "data" / f"{BANK_ID}_transactions.csv"
SERVER_ADDRESS = os.environ.get("FL_SERVER", "localhost:8080")

AE_HIDDEN   = 8    # autoencoder bottleneck size
AE_LAYERS   = [N_FEATURES, 32, AE_HIDDEN, 32, N_FEATURES]  # encoder-decoder shape


# ── Load & split data ─────────────────────────────────────────────────────────
print(f"\n[{BANK_ID}] Loading {DATA_PATH}", flush=True)
if not DATA_PATH.exists():
    print(f"[{BANK_ID}] ERROR: data file not found. Run data/generate.py first.")
    sys.exit(1)

df_full = pd.read_csv(DATA_PATH)
print(f"[{BANK_ID}] {len(df_full)} rows | "
      f"{df_full['is_fraud'].sum()} fraud ({df_full['is_fraud'].mean()*100:.1f}%)", flush=True)

X_all, y_all = build_features(df_full)
X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_all, test_size=0.2, random_state=42, stratify=y_all
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# Autoencoder trains ONLY on normal transactions (that's the whole point)
X_train_normal = X_train_s[y_train == 0]


# ── Model 1: MLP ──────────────────────────────────────────────────────────────
mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32, 16),
    activation="relu",
    max_iter=15,
    warm_start=True,
    learning_rate_init=0.005,
    random_state=42,
    early_stopping=False,
)
mlp.fit(X_train_s, y_train)
_MLP_N_ARRAYS = len(mlp.coefs_) + len(mlp.intercepts_)


# ── Model 2: AutoEncoder (sklearn MLP as AE) ─────────────────────────────────
# We use two MLPs: encoder (input→bottleneck) and decoder (bottleneck→input).
# Flower sends their weights; FedAvg averages them across banks.
# Anomaly score = mean squared reconstruction error.
# NOTE: MIGHT SOME CHANGES
#encoder = MLPClassifier(
#    hidden_layer_sizes=(32, AE_HIDDEN),
#    activation="relu",
#    max_iter=20,
#    warm_start=True,
#    random_state=42,
#)
#decoder = MLPClassifier(
#    hidden_layer_sizes=(32, N_FEATURES),
#    activation="relu",
#    max_iter=20,
#    warm_start=True,
#    random_state=42,
#)

INPUT_DIM = X_train_normal.shape[1]  # should be 15

encoder = MLPRegressor(hidden_layer_sizes=(8,), max_iter=50)
decoder = MLPRegressor(hidden_layer_sizes=(INPUT_DIM,), max_iter=50)

def _ae_encode(X: np.ndarray) -> np.ndarray:
    """Forward pass through encoder layers only (no final activation)."""
    h = X
    for i, (W, b) in enumerate(zip(encoder.coefs_, encoder.intercepts_)):
        h = h @ W + b
        if i < len(encoder.coefs_) - 1:
            h = np.maximum(0, h)   # ReLU
    return h

def _ae_decode(h: np.ndarray) -> np.ndarray:
    """Forward pass through decoder."""
    out = h
    for i, (W, b) in enumerate(zip(decoder.coefs_, decoder.intercepts_)):
        out = out @ W + b
        if i < len(decoder.coefs_) - 1:
            out = np.maximum(0, out)
    return out

def _ae_reconstruction_error(X: np.ndarray) -> np.ndarray:
    encoded = _ae_encode(X)
    decoded = _ae_decode(encoded)

    # If decoder output is smaller, pad it to match input
    if decoded.shape[1] != X.shape[1]:
        pad_width = X.shape[1] - decoded.shape[1]
        decoded = np.pad(decoded, ((0, 0), (0, pad_width)))

    return np.mean((X - decoded) ** 2, axis=1)

def _train_ae(n_epochs: int = 5) -> None:
    """
    Simple AE training loop: encode → decode → MSE loss → backprop via sklearn.
    We approximate this by training encoder as a compressor and decoder as a
    reconstructor using sklearn's warm_start on the NORMAL data only.
    """
    # Stack encoder + decoder as a single through-network for the round
    # sklearn can't do true AE — we train encoder to predict a random projection
    # of bottleneck, decoder to reconstruct input from bottleneck.
    # This is a standard trick for sklearn-based AEs.
    rng    = np.random.RandomState(42)
    target = X_train_normal @ rng.randn(N_FEATURES, AE_HIDDEN)  # (N, AE_HIDDEN)
    target = (target - target.mean(0)) / (target.std(0) + 1e-8)

    encoder.fit(X_train_normal, target.argmax(axis=1))  # dummy y for API compat
    decoded_input = _ae_encode(X_train_normal)
    decoder.fit(decoded_input, X_train_normal)

_train_ae()
_AE_N_ARRAYS = len(encoder.coefs_) + len(encoder.intercepts_) + \
               len(decoder.coefs_) + len(decoder.intercepts_)


# ── Model 3: XGBoost ──────────────────────────────────────────────────────────
# scale_pos_weight = negatives/positives — handles class imbalance properly.
# This is the key advantage over vanilla MLP which ignores imbalance.
_fraud_ratio   = max((y_train == 0).sum() / max((y_train == 1).sum(), 1), 1.0)
xgb_model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=_fraud_ratio,   # ← critical for imbalanced data
    eval_metric="auc",
    use_label_encoder=False,
    random_state=42,
    n_jobs=-1,
)
xgb_model.fit(X_train_s, y_train, verbose=False)


# ── Weight serialisation helpers ──────────────────────────────────────────────

def _get_mlp_weights(m: MLPClassifier | MLPRegressor) -> list[np.ndarray]:
    return [*m.coefs_, *m.intercepts_]

def _set_mlp_weights(m: MLPClassifier | MLPRegressor, arrays: list[np.ndarray]) -> None:
    n = len(m.coefs_)
    m.coefs_      = list(arrays[:n])
    m.intercepts_ = list(arrays[n:n + len(m.intercepts_)])

def _xgb_to_array(model: xgb.XGBClassifier) -> np.ndarray:
    """Serialise XGBoost model to a flat float32 array for Flower transport."""
    buf = io.BytesIO()
    pickle.dump(model, buf)
    raw = np.frombuffer(buf.getvalue(), dtype=np.uint8).astype(np.float32)
    return raw

def _array_to_xgb(arr: np.ndarray) -> xgb.XGBClassifier:
    """Deserialise XGBoost model from float32 array."""
    raw = arr.astype(np.uint8).tobytes()
    return pickle.loads(raw)


# ── Evaluation helper ─────────────────────────────────────────────────────────

def _evaluate_all() -> dict:
    """Compute proper imbalance-aware metrics for all 3 models."""
    metrics: dict = {}

    # MLP
    mlp_prob  = mlp.predict_proba(X_test_s)[:, 1]
    mlp_pred  = (mlp_prob >= 0.5).astype(int)
    metrics["mlp_auc"]       = float(roc_auc_score(y_test, mlp_prob))
    metrics["mlp_f1"]        = float(f1_score(y_test, mlp_pred, zero_division=0))
    metrics["mlp_precision"] = float(precision_score(y_test, mlp_pred, zero_division=0))
    metrics["mlp_recall"]    = float(recall_score(y_test, mlp_pred, zero_division=0))
    metrics["mlp_logloss"]   = float(log_loss(y_test, mlp_prob))

    # AutoEncoder anomaly score
    ae_scores  = _ae_reconstruction_error(X_test_s)
    # Normalise: score > threshold → fraud
    threshold  = float(np.percentile(_ae_reconstruction_error(
        X_train_s[y_train == 0]), 95))   # 95th pct of normal = threshold
    ae_pred    = (ae_scores > threshold).astype(int)
    metrics["ae_auc"]    = float(roc_auc_score(y_test, ae_scores))
    metrics["ae_f1"]     = float(f1_score(y_test, ae_pred, zero_division=0))
    metrics["ae_recall"] = float(recall_score(y_test, ae_pred, zero_division=0))

    # XGBoost
    xgb_prob  = xgb_model.predict_proba(X_test_s)[:, 1]
    xgb_pred  = (xgb_prob >= 0.5).astype(int)
    metrics["xgb_auc"]       = float(roc_auc_score(y_test, xgb_prob))
    metrics["xgb_f1"]        = float(f1_score(y_test, xgb_pred, zero_division=0))
    metrics["xgb_precision"] = float(precision_score(y_test, xgb_pred, zero_division=0))
    metrics["xgb_recall"]    = float(recall_score(y_test, xgb_pred, zero_division=0))
    metrics["xgb_logloss"]   = float(log_loss(y_test, xgb_prob))

    # Ensemble: weighted average of probabilities
    ensemble_prob = 0.25 * mlp_prob + 0.35 * ae_scores / (ae_scores.max() + 1e-8) + 0.40 * xgb_prob
    ensemble_pred = (ensemble_prob >= 0.5).astype(int)
    metrics["ensemble_auc"] = float(roc_auc_score(y_test, ensemble_prob))
    metrics["ensemble_f1"]  = float(f1_score(y_test, ensemble_pred, zero_division=0))

    # Overall loss for Flower (use MLP logloss as the scalar)
    metrics["loss"] = metrics["mlp_logloss"]

    return metrics


# ── Flower client ─────────────────────────────────────────────────────────────
class MultiModelClient(NumPyClient):
    """
    Sends all 3 model weights in one Flower parameters call.
    Layout:
      indices [0 … _MLP_N_ARRAYS-1]          → MLP weights
      indices [_MLP_N_ARRAYS … _MLP_N_ARRAYS+_AE_N_ARRAYS-1] → AE weights
      index   [-1]                            → XGBoost bytes array
    """

    def get_parameters(self, config: dict) -> list[np.ndarray]:
        return [
            *_get_mlp_weights(mlp),
            *_get_mlp_weights(encoder),
            *_get_mlp_weights(decoder),
            _xgb_to_array(xgb_model),
        ]

    def fit(self, parameters: list[np.ndarray], config: dict) -> tuple:
        # ── Unpack global weights ──────────────────────────────────
        mlp_arrays  = parameters[:_MLP_N_ARRAYS]
        ae_n        = len(_get_mlp_weights(encoder)) + len(_get_mlp_weights(decoder))
        ae_arrays   = parameters[_MLP_N_ARRAYS : _MLP_N_ARRAYS + ae_n]
        xgb_array   = parameters[-1]

        _set_mlp_weights(mlp, mlp_arrays)
        enc_n = len(_get_mlp_weights(encoder))
        _set_mlp_weights(encoder, ae_arrays[:enc_n])
        _set_mlp_weights(decoder, ae_arrays[enc_n:])
        # XGBoost: replace local model with global (soft-voted) version
        global xgb_model
        if xgb_array.sum() != 0:
            try:
                xgb_model = _array_to_xgb(xgb_array)
            except Exception:
                pass  # keep local if deserialisation fails

        # ── Local training ─────────────────────────────────────────
        mlp.fit(X_train_s, y_train)
        _train_ae()

        # XGBoost: continue training from warm start
        xgb_model.fit(
            X_train_s, y_train,
            xgb_model=xgb_model.get_booster() if hasattr(xgb_model, "get_booster") else None,
            verbose=False,
        )

        # ── Differential Privacy noise on MLP + AE weights ─────────
        DP_SIGMA = 0.01
        noisy_mlp = [w + np.random.normal(0, DP_SIGMA, w.shape).astype(w.dtype)
                     for w in _get_mlp_weights(mlp)]
        noisy_ae_enc = [w + np.random.normal(0, DP_SIGMA, w.shape).astype(w.dtype)
                        for w in _get_mlp_weights(encoder)]
        noisy_ae_dec = [w + np.random.normal(0, DP_SIGMA, w.shape).astype(w.dtype)
                        for w in _get_mlp_weights(decoder)]

        metrics = _evaluate_all()
        print(
            f"  [{BANK_ID}] FIT  | "
            f"MLP AUC={metrics['mlp_auc']:.3f} F1={metrics['mlp_f1']:.3f} | "
            f"AE  AUC={metrics['ae_auc']:.3f}  | "
            f"XGB AUC={metrics['xgb_auc']:.3f} F1={metrics['xgb_f1']:.3f} | "
            f"ENS AUC={metrics['ensemble_auc']:.3f}",
            flush=True,
        )

        return (
            [*noisy_mlp, *noisy_ae_enc, *noisy_ae_dec, _xgb_to_array(xgb_model)],
            len(X_train_s),
            {k: float(v) for k, v in metrics.items()},
        )

    def evaluate(self, parameters: list[np.ndarray], config: dict) -> tuple:
        # Unpack (same as fit)
        mlp_arrays = parameters[:_MLP_N_ARRAYS]
        ae_n       = len(_get_mlp_weights(encoder)) + len(_get_mlp_weights(decoder))
        ae_arrays  = parameters[_MLP_N_ARRAYS : _MLP_N_ARRAYS + ae_n]

        _set_mlp_weights(mlp, mlp_arrays)
        enc_n = len(_get_mlp_weights(encoder))
        _set_mlp_weights(encoder, ae_arrays[:enc_n])
        _set_mlp_weights(decoder, ae_arrays[enc_n:])

        metrics = _evaluate_all()

        print(
            f"  [{BANK_ID}] EVAL | "
            f"MLP AUC={metrics['mlp_auc']:.3f} F1={metrics['mlp_f1']:.3f} | "
            f"XGB AUC={metrics['xgb_auc']:.3f} F1={metrics['xgb_f1']:.3f} | "
            f"ENS AUC={metrics['ensemble_auc']:.3f} F1={metrics['ensemble_f1']:.3f}",
            flush=True,
        )

        return metrics["loss"], len(X_test_s), {k: float(v) for k, v in metrics.items()}


def main():
    print(f"[{BANK_ID}] Connecting to FL server at {SERVER_ADDRESS}…", flush=True)
    start_numpy_client(server_address=SERVER_ADDRESS, client=MultiModelClient())
    print(f"[{BANK_ID}] Training complete.", flush=True)


if __name__ == "__main__":
    main()

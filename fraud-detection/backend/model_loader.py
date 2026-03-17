import pickle
from pathlib import Path
from typing import Dict, Any

import numpy as np
import xgboost as xgb
from sklearn.neural_network import MLPClassifier, MLPRegressor

import warnings
warnings.filterwarnings("ignore")

# --------------------------------------------------
# Paths
# --------------------------------------------------

ROOT = Path(__file__).parent.parent
FL_DIR = ROOT / "fl_server"

MLP_PATH = FL_DIR / "mlp_model.pkl"
AE_ENCODER_PATH = FL_DIR / "ae_encoder.pkl"
AE_DECODER_PATH = FL_DIR / "ae_decoder.pkl"
XGB_PATH = FL_DIR / "xgb_models.pkl"


# --------------------------------------------------
# Helper: Set weights into sklearn MLP
# --------------------------------------------------

def _set_mlp_weights(model, arrays):
    n = len(model.coefs_)
    model.coefs_ = list(arrays[:n])
    model.intercepts_ = list(arrays[n:n + len(model.intercepts_)])


# --------------------------------------------------
# Load MLP
# --------------------------------------------------

def load_mlp() -> MLPClassifier:
    with open(MLP_PATH, "rb") as f:
        arrays = pickle.load(f)

    # Recreate same architecture as training
    model = MLPClassifier(
        hidden_layer_sizes=(64, 32, 16),
        activation="relu",
        max_iter=1,  # dummy
        warm_start=True,
        random_state=42,
    )

    # Dummy fit to initialize shapes
    dummy_X = np.random.rand(10, len(arrays[0]))
    dummy_y = np.random.randint(0, 2, 10)
    model.fit(dummy_X, dummy_y)

    # Inject weights
    _set_mlp_weights(model, arrays)

    return model


# --------------------------------------------------
# Load AutoEncoder (encoder + decoder)
# --------------------------------------------------

def load_autoencoder():
    with open(AE_ENCODER_PATH, "rb") as f:
        enc_arrays = pickle.load(f)

    with open(AE_DECODER_PATH, "rb") as f:
        dec_arrays = pickle.load(f)

    # Recreate models (same as training)
    encoder = MLPRegressor(hidden_layer_sizes=(8,), max_iter=1)
    decoder = MLPRegressor(hidden_layer_sizes=(15,), max_iter=1)  # 15 features

    # Dummy init
    dummy_X = np.random.rand(10, 15)
    encoder.fit(dummy_X, np.random.rand(10))
    decoder.fit(np.random.rand(10, 8), dummy_X)

    # Set weights
    _set_mlp_weights(encoder, enc_arrays)
    _set_mlp_weights(decoder, dec_arrays)

    return encoder, decoder


# --------------------------------------------------
# Load XGBoost models
# --------------------------------------------------

def load_xgb_models() -> Dict[str, xgb.XGBClassifier]:
    with open(XGB_PATH, "rb") as f:
        models = pickle.load(f)

    return models


# --------------------------------------------------
# Master loader
# --------------------------------------------------

def load_all_models() -> Dict[str, Any]:
    print("[MODEL LOADER] Loading models...")

    mlp = load_mlp()
    encoder, decoder = load_autoencoder()
    xgb_models = load_xgb_models()

    print("[MODEL LOADER] Models loaded successfully")

    return {
        "mlp": mlp,
        "encoder": encoder,
        "decoder": decoder,
        "xgb_models": xgb_models,
    }

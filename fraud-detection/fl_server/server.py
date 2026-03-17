"""
fl_server/server.py — FraudShield Multi-Model Federated Server

Aggregates THREE models per round:

  Strategy A — MLP (FedAvg):
    Standard parameter averaging. Works because all banks share the same
    architecture and the loss surface is convex-ish for MLPs.

  Strategy B — AutoEncoder (FedAvg):
    Same as MLP. Averaging encoder/decoder weights across banks generalises
    better than any single bank's AE because it sees all fraud patterns.

  Strategy C — XGBoost (Federated Ensemble / Soft Voting):
    Tree models CANNOT be meaningfully averaged by their weights.
    Instead we keep all 3 bank XGBoost models on the server and do
    soft voting at inference time: p = mean(p_HDFC, p_SBI, p_ICICI).
    This is "federated ensemble" — each bank contributes its own model
    and the server ensembles them without seeing raw data.

Why is XGB soft-voting better than FedAvg for trees?
  FedAvg on tree leaf values doesn't correspond to any valid ensemble
  operation. Soft voting is theoretically sound: it's equivalent to
  averaging the calibrated posterior p(fraud | x) across data silos.

Metrics saved to training_log.json every round:
  mlp_auc, mlp_f1, ae_auc, ae_f1, xgb_auc, xgb_f1, ensemble_auc, ensemble_f1
  — actual fraud KPIs, not accuracy.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import flwr as fl
from flwr.server import start_server, ServerConfig
from flwr.common import (
    FitRes, EvaluateRes, Metrics, Parameters, Scalar,
    parameters_to_ndarrays, ndarrays_to_parameters,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

LOG_PATH   = Path(__file__).parent / "training_log.json"
MODEL_PATH = Path(__file__).parent / "global_models.json"

MLP_PATH = Path(__file__).parent / "mlp_model.pkl"
AE_ENCODER_PATH = Path(__file__).parent / "ae_encoder.pkl"
AE_DECODER_PATH = Path(__file__).parent / "ae_decoder.pkl"
XGB_PATH = Path(__file__).parent / "xgb_models.pkl"

if LOG_PATH.exists():
    LOG_PATH.unlink()

training_log: List[Dict] = []

# ── Global XGBoost models (one per bank, kept on server) ─────────────────────
_xgb_bank_models: Dict[str, Any] = {}   # client_id → xgb model


def _weighted_avg(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Weighted average of any numeric metric across clients."""
    total = sum(int(n) for n, _ in metrics)
    if total == 0:
        return {}
    out: Dict[str, Scalar] = {}
    sample_m = metrics[0][1] if metrics else {}
    for key in sample_m:
        try:
            out[key] = sum(int(n) * float(m.get(key, 0.0)) for n, m in metrics) / total
        except (TypeError, ValueError):
            pass
    return out


def _array_to_xgb(arr: np.ndarray):
    """Deserialise XGBoost model from float32 numpy array."""
    raw = arr.astype(np.uint8).tobytes()
    return pickle.loads(raw)


class MultiModelFedAvg(FedAvg):
    """
    FedAvg on MLP + AutoEncoder weights; federated ensemble for XGBoost.
    Extracts, aggregates, and re-injects each model's slice of the parameters.
    """

    def __init__(self, mlp_n: int, ae_n: int, **kwargs):
        super().__init__(**kwargs)
        self.mlp_n = mlp_n   # number of MLP parameter arrays
        self.ae_n  = ae_n    # number of AE parameter arrays

    # ── Fit aggregation ───────────────────────────────────────────────
    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Any],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:

        if not results:
            return None, {}

        # ── Extract XGBoost models (one per contributing client) ──────
        for client_proxy, fit_res in results:
            arrays = parameters_to_ndarrays(fit_res.parameters)
            cid    = client_proxy.cid
            xgb_arr = arrays[-1]
            if xgb_arr.sum() != 0:
                try:
                    _xgb_bank_models[cid] = _array_to_xgb(xgb_arr)
                    print(f"  [SERVER] Stored XGB model from client {cid[:8]}…")
                except Exception as e:
                    print(f"  [SERVER] XGB deserialise failed for {cid[:8]}: {e}")

        # ── FedAvg on MLP + AE slices only (strip XGB before averaging) ─
        stripped: List[Tuple[ClientProxy, FitRes]] = []
        for client_proxy, fit_res in results:
            arrays_all  = parameters_to_ndarrays(fit_res.parameters)
            arrays_slim = arrays_all[:self.mlp_n + self.ae_n]  # drop XGB

            import copy
            slim_res        = copy.copy(fit_res)
            slim_res.parameters = ndarrays_to_parameters(arrays_slim)
            stripped.append((client_proxy, slim_res))

        agg_params, agg_metrics = super().aggregate_fit(server_round, stripped, failures)

        if agg_params is None:
            return None, agg_metrics

        # ── Re-attach a representative XGB model (first available) ────
        # At inference, the API will soft-vote across all stored models.
        rep_xgb = next(iter(_xgb_bank_models.values()), None)
        if rep_xgb is not None:
            import io as _io
            buf = _io.BytesIO()
            pickle.dump(rep_xgb, buf)
            xgb_bytes = np.frombuffer(buf.getvalue(), dtype=np.uint8).astype(np.float32)
            agg_arrays = parameters_to_ndarrays(agg_params) + [xgb_bytes]
            agg_params = ndarrays_to_parameters(agg_arrays)

        # ── Save global models after final round ──────────────────────
        if server_round == 5:
            _save_global_models(agg_params, server_round, self.mlp_n, self.ae_n)

        return agg_params, agg_metrics

    # ── Evaluate aggregation ──────────────────────────────────────────
    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
        failures: List[Any],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:

        agg_loss, agg_metrics = super().aggregate_evaluate(server_round, results, failures)
        if not agg_metrics:
            return agg_loss, agg_metrics

        # ── Console report ────────────────────────────────────────────
        print(f"\n{'='*65}")
        print(f"  ROUND {server_round}/5")
        print(f"  MLP  — AUC: {agg_metrics.get('mlp_auc', 0):.4f}  "
              f"F1: {agg_metrics.get('mlp_f1', 0):.4f}  "
              f"Prec: {agg_metrics.get('mlp_precision', 0):.4f}  "
              f"Rec: {agg_metrics.get('mlp_recall', 0):.4f}")
        print(f"  AE   — AUC: {agg_metrics.get('ae_auc', 0):.4f}  "
              f"F1: {agg_metrics.get('ae_f1', 0):.4f}  "
              f"Rec: {agg_metrics.get('ae_recall', 0):.4f}")
        print(f"  XGB  — AUC: {agg_metrics.get('xgb_auc', 0):.4f}  "
              f"F1: {agg_metrics.get('xgb_f1', 0):.4f}  "
              f"Prec: {agg_metrics.get('xgb_precision', 0):.4f}  "
              f"Rec: {agg_metrics.get('xgb_recall', 0):.4f}")
        print(f"  ENS  — AUC: {agg_metrics.get('ensemble_auc', 0):.4f}  "
              f"F1: {agg_metrics.get('ensemble_f1', 0):.4f}")
        print(f"  Clients: {len(results)} | Loss: {agg_loss:.4f}")
        print(f"{'='*65}\n")

        # ── Log ───────────────────────────────────────────────────────
        entry = {
            "round":         server_round,
            # keep "accuracy" key for backwards compat with dashboard
            "accuracy":      round(float(agg_metrics.get("ensemble_auc", 0)), 4),
            "loss":          round(float(agg_loss or 0), 4),
            "clients":       len(results),
            "mlp_auc":       round(float(agg_metrics.get("mlp_auc", 0)), 4),
            "mlp_f1":        round(float(agg_metrics.get("mlp_f1", 0)), 4),
            "mlp_recall":    round(float(agg_metrics.get("mlp_recall", 0)), 4),
            "ae_auc":        round(float(agg_metrics.get("ae_auc", 0)), 4),
            "ae_f1":         round(float(agg_metrics.get("ae_f1", 0)), 4),
            "xgb_auc":       round(float(agg_metrics.get("xgb_auc", 0)), 4),
            "xgb_f1":        round(float(agg_metrics.get("xgb_f1", 0)), 4),
            "xgb_recall":    round(float(agg_metrics.get("xgb_recall", 0)), 4),
            "ensemble_auc":  round(float(agg_metrics.get("ensemble_auc", 0)), 4),
            "ensemble_f1":   round(float(agg_metrics.get("ensemble_f1", 0)), 4),
        }
        training_log.append(entry)
        LOG_PATH.write_text(json.dumps(training_log, indent=2))

        return agg_loss, agg_metrics


def _save_global_models(params: Parameters, server_round: int, mlp_n: int, ae_n: int) -> None:
    """Save aggregated MLP/AE weights + XGB model count."""
    arrays = parameters_to_ndarrays(params)

    # ── Split arrays ─────────────────────────────────────
    mlp_arrays = arrays[:mlp_n]
    ae_arrays  = arrays[mlp_n:mlp_n + ae_n]

    # Split AE into encoder + decoder
    # (same logic as client)
    half = len(ae_arrays) // 2
    ae_encoder_arrays = ae_arrays[:half]
    ae_decoder_arrays = ae_arrays[half:]

    # ── Save MLP ─────────────────────────────────────────
    with open(MLP_PATH, "wb") as f:
        pickle.dump(mlp_arrays, f)

    # ── Save AE ──────────────────────────────────────────
    with open(AE_ENCODER_PATH, "wb") as f:
        pickle.dump(ae_encoder_arrays, f)

    with open(AE_DECODER_PATH, "wb") as f:
        pickle.dump(ae_decoder_arrays, f)

    # ── Save XGBoost models ──────────────────────────────
    with open(XGB_PATH, "wb") as f:
        pickle.dump(_xgb_bank_models, f)

    print(f"\n✓ Saved MLP → {MLP_PATH}")
    print(f"✓ Saved AE encoder → {AE_ENCODER_PATH}")
    print(f"✓ Saved AE decoder → {AE_DECODER_PATH}")
    print(f"✓ Saved XGB models → {XGB_PATH}")


def main():
    # These counts must match the client's _MLP_N_ARRAYS and _AE_N_ARRAYS.
    # MLP (64,32,16): input(15)→64→32→16→1 = 4 weight + 4 bias = 8
    # AE encoder (15→32→8): 2W + 2b = 4
    # AE decoder (8→32→15): 2W + 2b = 4
    # Total AE = 8
    MLP_N = 8
    AE_N  = 8

    print("\n" + "="*65)
    print("  FraudShield — Multi-Model Federated Learning Server")
    print("  Models: MLP (FedAvg) + AutoEncoder (FedAvg) + XGBoost (Ensemble)")
    print("  Metrics: AUC-ROC, F1, Precision, Recall  [not accuracy]")
    print("  Waiting for 3 bank clients (HDFC, SBI, ICICI)…")
    print("="*65 + "\n")

    strategy = MultiModelFedAvg(
        mlp_n=MLP_N,
        ae_n=AE_N,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=3,
        min_evaluate_clients=3,
        min_available_clients=3,
        evaluate_metrics_aggregation_fn=_weighted_avg,
        fit_metrics_aggregation_fn=_weighted_avg,
    )

    start_server(
        server_address="0.0.0.0:8080",
        config=ServerConfig(num_rounds=5),
        strategy=strategy,
    )


if __name__ == "__main__":
    main()

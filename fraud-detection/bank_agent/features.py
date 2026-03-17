"""
bank_agent/features.py — Shared feature engineering pipeline
Used identically by all three models so features are consistent across FL rounds.

Why 15 features instead of 4?
  The original 4 (amount_bucket, is_round, velocity, amount_norm) ignored every
  graph-level and behavioural signal that fraud analysts actually look for.
  These 15 features cover the full ACFE fraud triangle:
    - Structural: what the graph looks like around this node
    - Behavioural: how the sender normally acts vs this transaction
    - Amount:      statistical properties of the amount
"""

from __future__ import annotations
import numpy as np
import pandas as pd


FEATURE_NAMES = [
    # ── Amount signals ──────────────────────────────────────────────
    "amount_log",           # log1p(amount) — right-skew normalisation
    "amount_norm",          # amount / 100_000 — linear scale
    "is_structuring_band",  # 9000–9999 hard flag
    "is_round_k",           # multiples of 1000 (money-mule signal)
    "amount_zscore",        # z-score vs sender's own history (local anomaly)

    # ── Velocity / burst signals ─────────────────────────────────────
    "txn_velocity_1h",      # how many txns sender sent in the last 1 hour
    "txn_velocity_24h",     # how many txns sender sent in the last 24 hours
    "unique_receivers_24h", # distinct receivers in last 24 h (fan-out signal)

    # ── Sender behavioural baseline ──────────────────────────────────
    "sender_avg_amount",    # sender's historical mean amount (normalised)
    "sender_std_amount",    # sender's historical std amount (normalised)
    "amount_vs_sender_avg", # ratio: this txn / sender's mean (spike detector)

    # ── Receiver signals ─────────────────────────────────────────────
    "receiver_in_degree",   # how many unique senders → this receiver (normalised)
    "is_new_receiver",      # 1 if sender has never transacted with receiver before

    # ── Time signals ─────────────────────────────────────────────────
    "hour_of_day_sin",      # sin encoding of hour (cyclical, not linear)
    "hour_of_day_cos",      # cos encoding of hour
]

N_FEATURES = len(FEATURE_NAMES)   # 15


def build_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Build the 15-feature matrix from a raw transactions DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Must have columns: sender, receiver, amount, timestamp, is_fraud

    Returns
    -------
    X : np.ndarray  shape (N, 15)  float32
    y : np.ndarray  shape (N,)     int32
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    n = len(df)

    # Pre-compute per-sender stats for behavioural baseline
    sender_stats = (
        df.groupby("sender")["amount"]
        .agg(["mean", "std"])
        .rename(columns={"mean": "s_mean", "std": "s_std"})
    )
    sender_stats["s_std"] = sender_stats["s_std"].fillna(1.0).replace(0, 1.0)

    df = df.join(sender_stats, on="sender")

    # ── Feature arrays ────────────────────────────────────────────────
    # Use .to_numpy() instead of .values to resolve Pylance typing issues
    amount = df["amount"].to_numpy(dtype=np.float64)
    s_mean = df["s_mean"].to_numpy(dtype=np.float64)
    s_std = df["s_std"].to_numpy(dtype=np.float64)

    f_amount_log  = np.log1p(amount) / np.log1p(200_000)          # normalised to ~[0,1]
    f_amount_norm = (amount / 100_000.0).clip(0, 10)

    f_structuring = ((amount >= 9_000) & (amount <= 9_999)).astype(np.float32)
    f_round_k = (amount % 1_000 == 0).astype(np.float32)

    f_amount_zscore = (
        (amount - s_mean) / s_std
    ).clip(-5, 5) / 5.0    # normalise to [-1, 1]

    f_sender_avg = (s_mean / 100_000.0).clip(0, 10)
    f_sender_std = (s_std / 100_000.0).clip(0, 10)
    f_vs_avg     = (amount / s_mean.clip(1)).clip(0, 20) / 20.0

    # Velocity — rolling window binary search per sender
    f_vel_1h  = _rolling_count(df, window_hours=1)
    f_vel_24h = _rolling_count(df, window_hours=24)

    # Unique receivers in 24h per sender
    f_uniq_recv = _unique_receivers_24h(df)

    # Receiver in-degree (normalised by 99th percentile)
    recv_counts  = df.groupby("receiver").cumcount()          # running count
    max_indegree = float(recv_counts.quantile(0.99)) or 1.0
    f_recv_indeg = (recv_counts / max_indegree).clip(0, 1).to_numpy(dtype=np.float32)

    # Is new receiver (sender never sent to this receiver before this row)
    f_is_new_recv = _is_new_receiver(df)

    # Hour encoding
    hours = df["timestamp"].dt.hour.to_numpy(dtype=np.float64)
    f_hour_sin = np.sin(2 * np.pi * hours / 24).astype(np.float32)
    f_hour_cos = np.cos(2 * np.pi * hours / 24).astype(np.float32)

    # ── Stack ─────────────────────────────────────────────────────────
    X = np.column_stack([
        f_amount_log.astype(np.float32),
        f_amount_norm.astype(np.float32),
        f_structuring,
        f_round_k,
        f_amount_zscore.astype(np.float32),
        f_vel_1h,
        f_vel_24h,
        f_uniq_recv,
        f_sender_avg.astype(np.float32),
        f_sender_std.astype(np.float32),
        f_vs_avg.astype(np.float32),
        f_recv_indeg,
        f_is_new_recv,
        f_hour_sin,
        f_hour_cos,
    ]).astype(np.float32)

    y = df["is_fraud"].to_numpy(dtype=np.int32)
    return X, y


# ── Private helpers ────────────────────────────────────────────────────────────

def _rolling_count(df: pd.DataFrame, window_hours: int) -> np.ndarray:
    """For each row, count how many prior txns the same sender made in the window."""
    import bisect
    window = pd.Timedelta(hours=window_hours)
    result = np.zeros(len(df), dtype=np.float32)

    for sender, group in df.groupby("sender", sort=False):
        idx   = group.index.tolist()
        times = group["timestamp"].tolist()

        for pos, (i, t) in enumerate(zip(idx, times)):
            cutoff    = t - window
            left      = bisect.bisect_left(times, cutoff, 0, pos)
            result[i] = float(pos - left)

    # Normalise by 99th percentile
    p99 = float(np.percentile(result[result > 0], 99)) if (result > 0).any() else 1.0
    return (result / max(p99, 1.0)).clip(0, 1)


def _unique_receivers_24h(df: pd.DataFrame) -> np.ndarray:
    """For each row, count distinct receivers the sender used in the prior 24h."""
    from collections import deque
    window = pd.Timedelta(hours=24)
    result = np.zeros(len(df), dtype=np.float32)

    for sender, group in df.groupby("sender", sort=False):
        idx       = group.index.tolist()
        times     = group["timestamp"].tolist()
        receivers = group["receiver"].tolist()
        buf: deque = deque()      # (timestamp, receiver)

        for i, t, r in zip(idx, times, receivers):
            # evict old entries
            while buf and (t - buf[0][0]) > window:
                buf.popleft()
            result[i] = float(len({rx for _, rx in buf}))
            buf.append((t, r))

    p99 = float(np.percentile(result[result > 0], 99)) if (result > 0).any() else 1.0
    return (result / max(p99, 1.0)).clip(0, 1)


def _is_new_receiver(df: pd.DataFrame) -> np.ndarray:
    """1 if this sender has not transacted with this receiver before in the dataset."""
    result = np.zeros(len(df), dtype=np.float32)
    seen: dict[str, set] = {}
    for i, row in df.iterrows():
        s, r = row["sender"], row["receiver"]
        if s not in seen:
            seen[s] = set()
        if r not in seen[s]:
            result[i] = 1.0
            seen[s].add(r)
    return result

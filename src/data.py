"""Leak-free real-data loading, feature engineering, and train/val/test splitting."""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import DATA_PATH, SEED


SplitMode = Literal["stratified", "temporal"]


@dataclass
class PreparedDataset:
    split_mode: SplitMode
    feature_names: List[str]
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler
    raw_test_meta: pd.DataFrame
    train_feature_stats: Dict[str, Dict[str, float]]
    split_summary: Dict[str, Dict[str, float]]


def engineer_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Sample-wise deterministic feature engineering (zero cross-sample leakage):
    - Keeps V1..V28
    - Replaces heavily right-skewed raw Amount with LogAmount = log1p(Amount)
    - Extracts cyclical time-of-day encoding Hour_sin, Hour_cos from Time (seconds)
    """
    out = pd.DataFrame(index=df.index)
    v_cols = [f"V{i}" for i in range(1, 29)]
    for col in v_cols:
        out[col] = df[col].astype(np.float32)

    out["LogAmount"] = np.log1p(np.clip(df["Amount"].to_numpy(dtype=np.float64), 0.0, None)).astype(np.float32)

    hours = (df["Time"].to_numpy(dtype=np.float64) / 3600.0) % 24.0
    angle = 2.0 * np.pi * hours / 24.0
    out["Hour_sin"] = np.sin(angle).astype(np.float32)
    out["Hour_cos"] = np.cos(angle).astype(np.float32)

    feature_names = list(out.columns)
    return out, feature_names


def compute_train_feature_stats(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    feature_names: List[str],
) -> Dict[str, Dict[str, float]]:
    """
    Compute data-driven signal statistics strictly on the training split.
    Used in P1 to initialize adaptive symbolic rule directions and thresholds
    without any test-set leakage.
    """
    fraud_mask = y_train == 1
    legit_mask = y_train == 0
    stats: Dict[str, Dict[str, float]] = {}

    y_centered = y_train - y_train.mean()
    y_norm = np.linalg.norm(y_centered) + 1e-12

    for i, name in enumerate(feature_names):
        col = X_train_scaled[:, i]
        x_centered = col - col.mean()
        corr = float(np.dot(x_centered, y_centered) / ((np.linalg.norm(x_centered) + 1e-12) * y_norm))
        mean_fraud = float(col[fraud_mask].mean())
        mean_legit = float(col[legit_mask].mean())
        median_fraud = float(np.median(col[fraud_mask]))
        q25_fraud = float(np.percentile(col[fraud_mask], 25))
        q75_fraud = float(np.percentile(col[fraud_mask], 75))
        # Direction: +1 means higher feature value indicates higher fraud risk; -1 means lower indicates higher risk
        direction = 1.0 if mean_fraud >= mean_legit else -1.0
        # Midpoint between legit mean and fraud median as a sensible initial soft threshold
        init_threshold = float(0.5 * (mean_legit + median_fraud))

        stats[name] = {
            "corr_with_fraud": corr,
            "abs_corr": abs(corr),
            "direction": direction,
            "mean_legit": mean_legit,
            "mean_fraud": mean_fraud,
            "median_fraud": median_fraud,
            "q25_fraud": q25_fraud,
            "q75_fraud": q75_fraud,
            "init_threshold": init_threshold,
        }
    return stats


def load_and_prepare_data(
    split_mode: SplitMode = "temporal",
    data_path: Path = DATA_PATH,
    seed: int = SEED,
) -> PreparedDataset:
    """
    Load real creditcard.csv and create leak-free Train / Val / Test splits.

    Split modes:
      - 'temporal'   : Chronological 65% / 15% / 20% sorted by Time (strictly future test set).
      - 'stratified' : Stratified 68% / 12% / 20% preserving exact 0.1727% fraud ratio in every split.

    StandardScaler is fit ONLY on X_train.
    """
    df = pd.read_csv(data_path)
    if df.shape != (284807, 31):
        raise ValueError(f"Unexpected dataset shape: {df.shape}")

    if split_mode == "temporal":
        df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
        feat_df, feature_names = engineer_features(df)
        X_all = feat_df.to_numpy(dtype=np.float32)
        y_all = df["Class"].to_numpy(dtype=np.float32)

        n = len(df)
        idx_tr_end = int(n * 0.65)
        idx_va_end = int(n * 0.80)

        tr_idx = np.arange(0, idx_tr_end)
        va_idx = np.arange(idx_tr_end, idx_va_end)
        te_idx = np.arange(idx_va_end, n)
    elif split_mode == "stratified":
        df = df.reset_index(drop=True)
        feat_df, feature_names = engineer_features(df)
        X_all = feat_df.to_numpy(dtype=np.float32)
        y_all = df["Class"].to_numpy(dtype=np.float32)

        all_idx = np.arange(len(df))
        trval_idx, te_idx = train_test_split(
            all_idx, test_size=0.20, random_state=seed, stratify=y_all
        )
        tr_idx, va_idx = train_test_split(
            trval_idx, test_size=0.15, random_state=seed, stratify=y_all[trval_idx]
        )
    else:
        raise ValueError(f"Unsupported split_mode: {split_mode}")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_all[tr_idx]).astype(np.float32)
    X_val = scaler.transform(X_all[va_idx]).astype(np.float32)
    X_test = scaler.transform(X_all[te_idx]).astype(np.float32)

    y_train = y_all[tr_idx].astype(np.float32)
    y_val = y_all[va_idx].astype(np.float32)
    y_test = y_all[te_idx].astype(np.float32)

    raw_test_meta = pd.DataFrame({
        "orig_row_idx": te_idx,
        "Time_sec": df["Time"].iloc[te_idx].to_numpy(dtype=np.float64),
        "Time_hour": (df["Time"].iloc[te_idx].to_numpy(dtype=np.float64) / 3600.0),
        "RawAmount": df["Amount"].iloc[te_idx].to_numpy(dtype=np.float64),
        "Class": y_test.astype(int),
    })

    train_stats = compute_train_feature_stats(X_train, y_train, feature_names)

    def _summarize(idx: np.ndarray, y_part: np.ndarray) -> Dict[str, float]:
        t_hours = df["Time"].iloc[idx].to_numpy(dtype=np.float64) / 3600.0
        return {
            "samples": int(len(y_part)),
            "frauds": int(y_part.sum()),
            "fraud_rate": float(y_part.mean()),
            "time_start_hour": float(t_hours.min()),
            "time_end_hour": float(t_hours.max()),
        }

    split_summary = {
        "train": _summarize(tr_idx, y_train),
        "val": _summarize(va_idx, y_val),
        "test": _summarize(te_idx, y_test),
    }

    return PreparedDataset(
        split_mode=split_mode,
        feature_names=feature_names,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        scaler=scaler,
        raw_test_meta=raw_test_meta,
        train_feature_stats=train_stats,
        split_summary=split_summary,
    )

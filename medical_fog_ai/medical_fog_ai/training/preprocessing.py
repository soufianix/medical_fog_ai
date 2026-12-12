"""
Training-side preprocessing for the Random Forest risk classifier.

Design decisions
----------------
* Patient_ID is an identifier, not a feature  -> dropped.
* ECG_RR_Interval_ms is dropped: in this dataset it is statistically unrelated to
  Heart_Rate_bpm (r = 0.013) although physiologically they must agree, so it is
  an unreliable column. It is also not used by the labeling rule.
* Rows where systolic <= diastolic BP are physiologically impossible -> removed.
* Missing values: the dataset has none. Policy for medical vitals is to DROP rows
  with missing values, never to impute them.
* No scaler: Random Forests are invariant to monotonic feature scaling, so a scaler
  would add complexity without benefit. The feature order, gender encoding and
  validity ranges are saved in models/config.json and reused on the Raspberry Pi.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "dataset" / "remote_health_monitoring_dataset-selected-columns.csv"
PROCESSED_DIR = ROOT / "dataset" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

ID_COL = "Patient_ID"
TARGET_COL = "risk_level"

# Final model input (ORDER MATTERS - identical order is used on the Raspberry Pi)
FEATURES: List[str] = [
    "Age",
    "Gender",
    "Heart_Rate_bpm",
    "SpO2_percent",
    "Body_Temperature_C",
    "Respiration_Rate_bpm",
    "Systolic_BP_mmHg",
    "Diastolic_BP_mmHg",
]
NUMERIC_FEATURES: List[str] = [f for f in FEATURES if f != "Gender"]

GENDER_MAP: Dict[str, int] = {"female": 0, "male": 1}

# JSON field names expected in MQTT messages  ->  dataset feature names
MESSAGE_FIELDS: Dict[str, str] = {
    "Age": "age",
    "Gender": "gender",
    "Heart_Rate_bpm": "heart_rate",
    "SpO2_percent": "spo2",
    "Body_Temperature_C": "temperature",
    "Respiration_Rate_bpm": "resp_rate",
    "Systolic_BP_mmHg": "systolic_bp",
    "Diastolic_BP_mmHg": "diastolic_bp",
}

# Hard physiological plausibility limits [min, max] (NOT the training range).
# Used to reject sensor glitches both in training and on the Raspberry Pi.
VALID_RANGES: Dict[str, List[float]] = {
    "Age": [0, 120],
    "Heart_Rate_bpm": [20, 250],
    "SpO2_percent": [50, 100],
    "Body_Temperature_C": [30, 45],
    "Respiration_Rate_bpm": [4, 60],
    "Systolic_BP_mmHg": [50, 300],
    "Diastolic_BP_mmHg": [20, 200],
}


def load_raw(path: Path = DATASET_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Clean raw data. Returns (clean_df, report of removed rows)."""
    missing_cols = [c for c in [ID_COL] + FEATURES if c not in df.columns]
    if missing_cols:
        raise KeyError(f"Dataset is missing required columns: {missing_cols}")

    report: Dict[str, int] = {"rows_raw": int(len(df))}
    d = df[[ID_COL] + FEATURES].copy()

    for col in NUMERIC_FEATURES:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    n = len(d)
    d = d.dropna(subset=FEATURES)
    report["removed_missing_or_non_numeric"] = n - len(d)

    d["Gender"] = d["Gender"].astype(str).str.strip().str.lower()
    n = len(d)
    d = d[d["Gender"].isin(GENDER_MAP)]
    report["removed_unknown_gender"] = n - len(d)

    n = len(d)
    d = d.drop_duplicates(subset=FEATURES)
    report["removed_duplicates"] = n - len(d)

    n = len(d)
    d = d[d["Systolic_BP_mmHg"] > d["Diastolic_BP_mmHg"]]
    report["removed_systolic_not_above_diastolic"] = n - len(d)

    n = len(d)
    in_range = np.ones(len(d), dtype=bool)
    for col, (lo, hi) in VALID_RANGES.items():
        in_range &= d[col].between(lo, hi).to_numpy()
    d = d[in_range]
    report["removed_outside_valid_ranges"] = n - len(d)

    d = d.reset_index(drop=True)
    report["rows_clean"] = int(len(d))
    return d, report


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model input matrix (FEATURES order, float64, Gender encoded)."""
    X = df[FEATURES].copy()
    X["Gender"] = X["Gender"].astype(str).str.strip().str.lower().map(GENDER_MAP)
    if X["Gender"].isna().any():
        raise ValueError("Unknown gender value found while building features")
    return X.astype("float64")


def split_data(full: pd.DataFrame, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 70 / 15 / 15 split. `full` must contain TARGET_COL."""
    train, tmp = train_test_split(
        full, test_size=0.30, stratify=full[TARGET_COL], random_state=seed
    )
    val, test = train_test_split(
        tmp, test_size=0.50, stratify=tmp[TARGET_COL], random_state=seed
    )
    return train, val, test


def save_splits(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val.to_csv(PROCESSED_DIR / "val.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)


def load_split(name: str) -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / f"{name}.csv")


def training_ranges(train: pd.DataFrame) -> Dict[str, List[float]]:
    """Min/max of every feature in the TRAINING split only."""
    return {f: [float(train[f].min()), float(train[f].max())] for f in FEATURES}

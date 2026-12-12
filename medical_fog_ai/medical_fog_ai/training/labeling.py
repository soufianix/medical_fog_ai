"""
Rule-derived risk labels (simplified NEWS2 scale 1).

IMPORTANT - READ BEFORE USING THE RESULTS
-----------------------------------------
The dataset has NO target column. The labels produced here are *computed from the
vital signs with a published-style scoring rule*; they are NOT clinician
annotations and NOT ground truth. A model trained on them learns to reproduce
this rule. Reported accuracy therefore demonstrates that the ML pipeline works;
it does NOT measure clinical performance.

NEWS2 parameters not available in the dataset (level of consciousness,
supplemental oxygen) are assumed "alert" / "room air" (score 0).

Score bands used (documented simplification of NEWS2 clinical response):
    High   : aggregate score >= 7
    Medium : aggregate score 5-6, OR any single parameter scoring 3
    Low    : everything else
Continuous boundaries are used for non-integer inputs (e.g. SpO2 91.5).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CLASS_NAMES = ["Low", "Medium", "High"]           # index = encoded label
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

# Dataset column names used by the rule
COL_HR = "Heart_Rate_bpm"
COL_SPO2 = "SpO2_percent"
COL_TEMP = "Body_Temperature_C"
COL_RR = "Respiration_Rate_bpm"
COL_SYS = "Systolic_BP_mmHg"


def _score_rr(rr: pd.Series) -> np.ndarray:
    return np.select([rr <= 8, rr <= 11, rr <= 20, rr <= 24], [3, 1, 0, 2], default=3)


def _score_spo2(s: pd.Series) -> np.ndarray:
    return np.select([s < 92, s < 94, s < 96], [3, 2, 1], default=0)


def _score_sys(s: pd.Series) -> np.ndarray:
    return np.select([s <= 90, s <= 100, s <= 110, s < 220], [3, 2, 1, 0], default=3)


def _score_hr(h: pd.Series) -> np.ndarray:
    return np.select([h <= 40, h <= 50, h <= 90, h <= 110, h <= 130], [3, 1, 0, 1, 2], default=3)


def _score_temp(t: pd.Series) -> np.ndarray:
    return np.select([t <= 35.0, t <= 36.0, t <= 38.0, t <= 39.0], [3, 1, 0, 1], default=2)


def compute_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-parameter scores plus total and max single score."""
    scores = pd.DataFrame(index=df.index)
    scores["s_rr"] = _score_rr(df[COL_RR])
    scores["s_spo2"] = _score_spo2(df[COL_SPO2])
    scores["s_sys"] = _score_sys(df[COL_SYS])
    scores["s_hr"] = _score_hr(df[COL_HR])
    scores["s_temp"] = _score_temp(df[COL_TEMP])
    parts = ["s_rr", "s_spo2", "s_sys", "s_hr", "s_temp"]
    scores["total"] = scores[parts].sum(axis=1)
    scores["max_single"] = scores[parts].max(axis=1)
    return scores


def assign_risk(df: pd.DataFrame) -> pd.Series:
    """Return the encoded risk label (0=Low, 1=Medium, 2=High) for each row."""
    sc = compute_scores(df)
    label = np.where(
        sc["total"] >= 7, CLASS_TO_ID["High"],
        np.where((sc["total"] >= 5) | (sc["max_single"] >= 3), CLASS_TO_ID["Medium"], CLASS_TO_ID["Low"]),
    )
    return pd.Series(label, index=df.index, name="risk_level", dtype="int64")

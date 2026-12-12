"""
Dataset analysis (EDA). Writes reports/eda/*.png and reports/eda_summary.json

    python -m training.eda
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training import preprocessing as pp  # noqa: E402
from training.labeling import CLASS_NAMES, assign_risk  # noqa: E402


def main() -> None:
    out_dir = pp.REPORTS_DIR / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = pp.load_raw()
    clean, rep = pp.clean(raw)

    num_cols = [c for c in raw.select_dtypes("number").columns]
    corr = raw[num_cols].corr()
    off_diag = corr.where(~np.eye(len(corr), dtype=bool)).abs().max().max()

    summary = {
        "shape": list(raw.shape),
        "dtypes": {c: str(t) for c, t in raw.dtypes.items()},
        "missing_values": {c: int(v) for c, v in raw.isna().sum().items()},
        "duplicate_rows": int(raw.duplicated().sum()),
        "unique_patient_ids": int(raw[pp.ID_COL].nunique()),
        "rows_per_patient_max": int(raw[pp.ID_COL].value_counts().max()),
        "temporal_columns": [],
        "has_target_column": False,
        "max_abs_pairwise_correlation": float(off_diag),
        "hr_vs_60000_over_RR_correlation": float(
            raw["Heart_Rate_bpm"].corr(60000 / raw["ECG_RR_Interval_ms"])),
        "rows_systolic_not_above_diastolic": int((raw["Systolic_BP_mmHg"] <= raw["Diastolic_BP_mmHg"]).sum()),
        "cleaning_report": rep,
        "describe": json.loads(raw[num_cols].describe().T.to_json()),
    }
    labels = assign_risk(clean)
    summary["rule_derived_class_distribution"] = {
        CLASS_NAMES[k]: int(v) for k, v in labels.value_counts().sort_index().items()}
    (pp.REPORTS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2))

    # histograms
    feats = pp.NUMERIC_FEATURES
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, f in zip(axes.ravel(), feats + ["ECG_RR_Interval_ms"]):
        ax.hist(raw[f], bins=30, edgecolor="white")
        ax.set_title(f)
    axes.ravel()[-1].axis("off")
    plt.tight_layout(); plt.savefig(out_dir / "histograms.png", dpi=130); plt.close()

    # boxplots (outlier view)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, f in zip(axes.ravel(), feats + ["ECG_RR_Interval_ms"]):
        ax.boxplot(raw[f]); ax.set_title(f)
    axes.ravel()[-1].axis("off")
    plt.tight_layout(); plt.savefig(out_dir / "boxplots.png", dpi=130); plt.close()

    # correlation heatmap
    plt.figure(figsize=(8, 6.5))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.xticks(range(len(corr)), corr.columns, rotation=60, ha="right")
    plt.yticks(range(len(corr)), corr.columns)
    plt.colorbar(); plt.title("Correlation matrix (raw data)")
    plt.tight_layout(); plt.savefig(out_dir / "correlation.png", dpi=130); plt.close()

    # class distribution
    plt.figure(figsize=(5, 4))
    counts = labels.value_counts().sort_index()
    plt.bar([CLASS_NAMES[i] for i in counts.index], counts.values, color=["#4caf50", "#ff9800", "#f44336"])
    for i, v in enumerate(counts.values):
        plt.text(i, v, str(v), ha="center", va="bottom")
    plt.title("Rule-derived risk classes (cleaned data)")
    plt.tight_layout(); plt.savefig(out_dir / "class_distribution.png", dpi=130); plt.close()

    print(json.dumps({k: v for k, v in summary.items() if k != "describe"}, indent=2))


if __name__ == "__main__":
    main()

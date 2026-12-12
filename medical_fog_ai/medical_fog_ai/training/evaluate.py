"""
Evaluate the saved model on the held-out TEST split (never used for selection).

    python -m training.evaluate
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training import preprocessing as pp  # noqa: E402
from training.labeling import CLASS_NAMES  # noqa: E402

LABEL_IDS = list(range(len(CLASS_NAMES)))


def metrics_block(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def plot_confusion(cm: np.ndarray, title: str, out: Path) -> None:
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, data, fmt, name in ((axes[0], cm, "d", "Counts"), (axes[1], cm_norm, ".2f", "Row-normalised (recall)")):
        im = ax.imshow(data, cmap="Blues")
        ax.set_xticks(LABEL_IDS, CLASS_NAMES)
        ax.set_yticks(LABEL_IDS, CLASS_NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True (rule-derived)")
        ax.set_title(f"{title} - {name}")
        for i in LABEL_IDS:
            for j in LABEL_IDS:
                ax.text(j, i, format(data[i, j], fmt), ha="center", va="center",
                        color="white" if data[i, j] > data.max() / 2 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def plot_importance(model, out: Path) -> dict:
    imp = dict(zip(pp.FEATURES, model.feature_importances_.tolist()))
    order = sorted(imp, key=imp.get)
    plt.figure(figsize=(7, 4))
    plt.barh(order, [imp[k] for k in order])
    plt.xlabel("Mean decrease in impurity")
    plt.title("Random Forest feature importance")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    return imp


def main() -> None:
    cfg = json.loads((pp.MODELS_DIR / "config.json").read_text())
    rf = joblib.load(pp.MODELS_DIR / cfg["model_file"])
    dt = joblib.load(pp.MODELS_DIR / cfg["baseline_file"])
    assert list(cfg["features"]) == pp.FEATURES, "config.json feature order differs from preprocessing.py"

    splits = {n: pp.load_split(n) for n in ("train", "val", "test")}
    X = {n: d[pp.FEATURES].to_numpy() for n, d in splits.items()}
    y = {n: d[pp.TARGET_COL].to_numpy() for n, d in splits.items()}

    report = {"rf": {}, "baseline_decision_tree": {}}
    for name in ("train", "val", "test"):
        report["rf"][name] = metrics_block(y[name], rf.predict(X[name]))
    for name in ("val", "test"):
        report["baseline_decision_tree"][name] = metrics_block(y[name], dt.predict(X[name]))

    y_pred = rf.predict(X["test"])
    cm = confusion_matrix(y["test"], y_pred, labels=LABEL_IDS)
    cls_rep = classification_report(y["test"], y_pred, labels=LABEL_IDS, target_names=CLASS_NAMES,
                                    digits=4, zero_division=0)
    cls_dict = classification_report(y["test"], y_pred, labels=LABEL_IDS, target_names=CLASS_NAMES,
                                     output_dict=True, zero_division=0)

    high = CLASS_NAMES.index("High")
    n_high = int(cm[high].sum())
    report["rf"]["test_per_class"] = {c: {k: float(v) for k, v in cls_dict[c].items()} for c in CLASS_NAMES}
    report["rf"]["test_confusion_matrix"] = cm.tolist()
    report["rf"]["test_high_risk_safety"] = {
        "high_true_total": n_high,
        "high_recall": float(cm[high, high] / n_high),
        "high_missed_as_low": int(cm[high, CLASS_NAMES.index("Low")]),
        "high_missed_as_medium": int(cm[high, CLASS_NAMES.index("Medium")]),
        "note": "High->Low is the most dangerous error type.",
    }
    report["rf"]["feature_importance"] = plot_importance(rf, pp.REPORTS_DIR / "feature_importance.png")
    plot_confusion(cm, "Test set", pp.REPORTS_DIR / "confusion_matrix_test.png")

    (pp.REPORTS_DIR / "classification_report_test.txt").write_text(cls_rep)
    (pp.REPORTS_DIR / "test_metrics.json").write_text(json.dumps(report, indent=2))

    print("=== Random Forest: TEST set ===")
    print(cls_rep)
    print("Confusion matrix (rows = true, cols = predicted; order Low, Medium, High):")
    print(cm)
    print("\nHigh-risk safety:", json.dumps(report["rf"]["test_high_risk_safety"], indent=2))
    for n in ("train", "val", "test"):
        print(f"RF {n:<5} accuracy={report['rf'][n]['accuracy']:.4f}  macro-F1={report['rf'][n]['f1_macro']:.4f}")
    for n in ("val", "test"):
        b = report["baseline_decision_tree"][n]
        print(f"Decision-tree baseline {n:<5} accuracy={b['accuracy']:.4f}  macro-F1={b['f1_macro']:.4f}")
    print("\nFeature importance:", {k: round(v, 3) for k, v in report["rf"]["feature_importance"].items()})


if __name__ == "__main__":
    main()

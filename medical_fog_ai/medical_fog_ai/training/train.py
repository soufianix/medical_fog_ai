"""
Train the Random Forest risk classifier.

    python -m training.train            # full search
    python -m training.train --quick    # tiny search (smoke test)

Outputs
    models/rf_model.joblib               deployed model
    models/baseline_decision_tree.joblib shallow tree baseline (for comparison only)
    models/config.json                   feature order, encoders, ranges, class names...
    dataset/processed/{train,val,test}.csv
    reports/hyperparameter_search.csv, reports/learning_curve.png, reports/training_summary.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training import preprocessing as pp  # noqa: E402
from training.labeling import CLASS_NAMES, CLASS_TO_ID, assign_risk  # noqa: E402

HIGH_ID = CLASS_TO_ID["High"]
F1_TOLERANCE = 0.005  # models within this macro-F1 of the best are "equivalent"


def parse_max_features(value: str):
    """Inverse of the str() used when storing max_features in the results table."""
    if value == "None":
        return None
    if value == "sqrt":
        return "sqrt"
    return float(value)


def total_nodes(rf: RandomForestClassifier) -> int:
    return int(sum(est.tree_.node_count for est in rf.estimators_))


def run_search(Xtr, ytr, Xva, yva, seed: int, quick: bool):
    if quick:
        grid = itertools.product([30], [8, None], [3], ["sqrt", None])
    else:
        grid = itertools.product([50, 100], [6, 10, None], [1, 3, 5], ["sqrt", 0.75, None])

    rows, models = [], []
    for n_est, depth, leaf, mfeat in grid:
        rf = RandomForestClassifier(
            n_estimators=n_est,
            max_depth=depth,
            min_samples_leaf=leaf,
            max_features=mfeat,
            class_weight="balanced",   # compensates the Low/Medium/High imbalance
            oob_score=True,            # free out-of-bag generalisation estimate
            n_jobs=-1,
            random_state=seed,
        )
        rf.fit(Xtr, ytr)
        p_tr, p_va = rf.predict(Xtr), rf.predict(Xva)
        rows.append({
            "n_estimators": n_est,
            "max_depth": "None" if depth is None else depth,
            "min_samples_leaf": leaf,
            "max_features": "None" if mfeat is None else str(mfeat),
            "train_acc": accuracy_score(ytr, p_tr),
            "val_acc": accuracy_score(yva, p_va),
            "train_f1_macro": f1_score(ytr, p_tr, average="macro"),
            "val_f1_macro": f1_score(yva, p_va, average="macro"),
            "val_recall_high": recall_score(yva, p_va, labels=[HIGH_ID], average=None)[0],
            "oob_acc": rf.oob_score_,
            "total_nodes": total_nodes(rf),
        })
        models.append(rf)
        print(f"  RF n={n_est:<3} depth={str(depth):<4} leaf={leaf} mf={str(mfeat):<4} "
              f"train_acc={rows[-1]['train_acc']:.4f}  val_acc={rows[-1]['val_acc']:.4f}  "
              f"val_F1={rows[-1]['val_f1_macro']:.4f}  nodes={rows[-1]['total_nodes']}")
    return pd.DataFrame(rows), models


def select_model(results: pd.DataFrame) -> int:
    """Smallest forest whose validation macro-F1 is within tolerance of the best."""
    best = results["val_f1_macro"].max()
    eligible = results[results["val_f1_macro"] >= best - F1_TOLERANCE]
    eligible = eligible.sort_values(["total_nodes", "val_f1_macro"], ascending=[True, False])
    return int(eligible.index[0])


def plot_learning_curve(params: dict, X, y, seed: int, out: Path) -> None:
    est = RandomForestClassifier(class_weight="balanced", n_jobs=1, random_state=seed, **params)
    sizes, tr, cv = learning_curve(
        est, X, y,
        train_sizes=np.linspace(0.1, 1.0, 6),
        cv=StratifiedKFold(5, shuffle=True, random_state=seed),
        scoring="f1_macro", n_jobs=-1,
    )
    plt.figure(figsize=(7, 4.5))
    plt.plot(sizes, tr.mean(axis=1), "o-", label="Training macro-F1")
    plt.fill_between(sizes, tr.mean(1) - tr.std(1), tr.mean(1) + tr.std(1), alpha=0.15)
    plt.plot(sizes, cv.mean(axis=1), "s-", label="Cross-validation macro-F1")
    plt.fill_between(sizes, cv.mean(1) - cv.std(1), cv.mean(1) + cv.std(1), alpha=0.15)
    plt.xlabel("Training samples")
    plt.ylabel("Macro F1")
    plt.title("Learning curve (training split only, 5-fold CV)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=pp.DATASET_PATH)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quick", action="store_true", help="tiny search for smoke tests")
    args = ap.parse_args()

    pp.MODELS_DIR.mkdir(exist_ok=True)
    pp.REPORTS_DIR.mkdir(exist_ok=True)

    # ---- 1. load, clean, label ------------------------------------------------
    raw = pp.load_raw(args.data)
    clean, clean_report = pp.clean(raw)
    print("Cleaning report:", json.dumps(clean_report))
    X = pp.build_features(clean)
    y = assign_risk(clean)
    full = X.copy()
    full[pp.ID_COL] = clean[pp.ID_COL].values
    full[pp.TARGET_COL] = y.values
    dist = {CLASS_NAMES[k]: int(v) for k, v in y.value_counts().sort_index().items()}
    print("Class distribution (rule-derived labels):", dist)

    # ---- 2. split (stratified; preprocessing has no fitted state to leak) ----
    train, val, test = pp.split_data(full, args.seed)
    pp.save_splits(train, val, test)
    print(f"Split sizes  train={len(train)}  val={len(val)}  test={len(test)}")

    Xtr, ytr = train[pp.FEATURES].to_numpy(), train[pp.TARGET_COL].to_numpy()
    Xva, yva = val[pp.FEATURES].to_numpy(), val[pp.TARGET_COL].to_numpy()

    # ---- 3. hyper-parameter search on the VALIDATION set ---------------------
    print("Hyper-parameter search (selection uses validation set only):")
    results, models = run_search(Xtr, ytr, Xva, yva, args.seed, args.quick)
    results.to_csv(pp.REPORTS_DIR / "hyperparameter_search.csv", index=False)
    idx = select_model(results)
    rf, chosen = models[idx], results.loc[idx]
    print("\nSelected model:\n", chosen.to_string())

    rf.set_params(n_jobs=1)  # single-threaded: lowest latency for 1-row inference on a Pi

    # ---- 4. baseline for comparison -----------------------------------------
    dt = DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, class_weight="balanced",
                                random_state=args.seed).fit(Xtr, ytr)

    # ---- 5. learning curve ----------------------------------------------------
    depth = None if chosen["max_depth"] == "None" else int(chosen["max_depth"])
    params = {"n_estimators": int(chosen["n_estimators"]), "max_depth": depth,
              "min_samples_leaf": int(chosen["min_samples_leaf"]),
              "max_features": parse_max_features(str(chosen["max_features"]))}
    plot_learning_curve(params, Xtr, ytr, args.seed, pp.REPORTS_DIR / "learning_curve.png")

    # ---- 6. save artefacts ----------------------------------------------------
    joblib.dump(rf, pp.MODELS_DIR / "rf_model.joblib", compress=3)
    joblib.dump(dt, pp.MODELS_DIR / "baseline_decision_tree.joblib", compress=3)

    config = {
        "project": "Real-Time Medical Monitoring Using Fog Computing and AI",
        "model_type": "RandomForestClassifier (scikit-learn)",
        "model_file": "rf_model.joblib",
        "baseline_file": "baseline_decision_tree.joblib",
        "features": pp.FEATURES,
        "gender_map": pp.GENDER_MAP,
        "message_fields": pp.MESSAGE_FIELDS,
        "valid_ranges": pp.VALID_RANGES,
        "training_ranges": pp.training_ranges(train),
        "class_names": CLASS_NAMES,
        "class_to_id": CLASS_TO_ID,
        "sequence_length": 1,
        "sequence_note": "Tabular model: one valid reading -> one prediction. No time window is used "
                         "because the training data has no temporal dimension.",
        "scaler": "none (tree-based model is invariant to feature scaling)",
        "excluded_columns": [pp.ID_COL, "ECG_RR_Interval_ms"],
        "label_source": "Rule-derived (simplified NEWS2) - see training/labeling.py. NOT clinician-annotated.",
        "model_params": {**params, "class_weight": "balanced", "random_state": args.seed},
        "data_cleaning": clean_report,
        "class_distribution": dist,
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "validation_metrics": {
            "accuracy": float(chosen["val_acc"]),
            "f1_macro": float(chosen["val_f1_macro"]),
            "recall_high": float(chosen["val_recall_high"]),
            "oob_accuracy": float(chosen["oob_acc"]),
        },
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "disclaimer": "Research prototype trained on synthetic data with rule-derived labels. "
                      "Not medically validated. Not for clinical use.",
    }
    (pp.MODELS_DIR / "config.json").write_text(json.dumps(config, indent=2))

    summary = {
        "selected": {k: (v.item() if hasattr(v, "item") else v) for k, v in chosen.to_dict().items()},
        "overfitting_gap_train_minus_val_acc": float(chosen["train_acc"] - chosen["val_acc"]),
        "baseline_decision_tree_val_acc": float(accuracy_score(yva, dt.predict(Xva))),
        "baseline_decision_tree_val_f1_macro": float(f1_score(yva, dt.predict(Xva), average="macro")),
    }
    (pp.REPORTS_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved models/rf_model.joblib, models/baseline_decision_tree.joblib, models/config.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

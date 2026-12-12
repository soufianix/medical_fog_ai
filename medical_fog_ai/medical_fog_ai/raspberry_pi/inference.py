"""Load the Random Forest and run a prediction on one feature vector."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np

log = logging.getLogger("fog.inference")


class RiskClassifier:
    def __init__(self, model_dir: Path):
        model_dir = Path(model_dir)
        self.config: Dict[str, Any] = json.loads((model_dir / "config.json").read_text())
        self.class_names = list(self.config["class_names"])
        self.model_version = self.config.get("created_utc", "unknown")

        self._check_sklearn_version()
        self.model = joblib.load(model_dir / self.config["model_file"])

        n_expected = len(self.config["features"])
        if getattr(self.model, "n_features_in_", n_expected) != n_expected:
            raise RuntimeError(
                f"Model expects {self.model.n_features_in_} features but config.json lists {n_expected}")
        # single-row inference is fastest single-threaded
        if hasattr(self.model, "set_params") and "n_jobs" in self.model.get_params():
            self.model.set_params(n_jobs=1)

    def _check_sklearn_version(self) -> None:
        import sklearn
        trained = self.config.get("sklearn_version")
        if trained and trained != sklearn.__version__:
            log.warning(
                "scikit-learn version mismatch: model trained with %s, running %s. "
                "Install the same version (see requirements-pi.txt) or retrain on this machine.",
                trained, sklearn.__version__)

    def warm_up(self, n: int = 3) -> None:
        """Run a few dummy predictions so the first real message is not slower."""
        dummy = np.zeros((1, len(self.config["features"])), dtype=np.float64)
        for _ in range(n):
            self.model.predict_proba(dummy)

    def predict(self, x: np.ndarray) -> Dict[str, Any]:
        """x: float64 array of shape (1, n_features) in training feature order."""
        t0 = time.perf_counter()
        proba = self.model.predict_proba(x)[0]
        inference_ms = (time.perf_counter() - t0) * 1000.0

        probs = {name: 0.0 for name in self.class_names}
        for class_id, p in zip(self.model.classes_, proba):
            probs[self.class_names[int(class_id)]] = float(p)
        best_id = int(self.model.classes_[int(np.argmax(proba))])
        return {
            "predicted_class": self.class_names[best_id],
            "predicted_class_id": best_id,
            "probabilities": probs,
            "inference_ms": inference_ms,
        }

"""
Raspberry Pi preprocessing: validate one incoming MQTT measurement and turn it into the
exact feature vector the model was trained on.

Everything (feature order, gender encoding, validity limits, training ranges) is read from
models/config.json, which is written by training/train.py. This module has no dependency
on the training package. A unit test (tests/test_pipeline.py) checks that it produces
the same vectors as training/preprocessing.py.

Policy for medical safety: an incomplete or implausible reading is REJECTED (with a reason),
never imputed or "fixed". A prediction is only made from a complete, valid reading.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np


class InvalidMeasurement(ValueError):
    """Raised when a message cannot be turned into a valid feature vector."""


def _is_number(value: Any) -> bool:
    # bool is a subclass of int in Python -> must be excluded explicitly
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class VitalsPreprocessor:
    def __init__(self, config: Mapping[str, Any]):
        self.features: List[str] = list(config["features"])
        self.fields: Dict[str, str] = dict(config["message_fields"])
        self.gender_map: Dict[str, int] = dict(config["gender_map"])
        self.valid_ranges: Dict[str, List[float]] = dict(config["valid_ranges"])
        self.training_ranges: Dict[str, List[float]] = dict(config["training_ranges"])

    def build_vector(
        self,
        message: Mapping[str, Any],
        profile: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Parameters
        ----------
        message : decoded JSON from the ESP32 (keys such as heart_rate, spo2, ...)
        profile : static per-patient values (age, gender) used when the message omits them.
                  A value present in the message always takes precedence.

        Returns
        -------
        x : float64 array, shape (1, n_features), columns in training order
        out_of_training_range : names of features outside the range seen in training
                                (the prediction is still made, but flagged as less reliable)
        """
        profile = profile or {}
        values: Dict[str, Any] = {}
        missing: List[str] = []

        for feat in self.features:
            key = self.fields[feat]
            val = message.get(key)
            if val is None:
                val = profile.get(key)
            if val is None:
                missing.append(key)
            else:
                values[feat] = val
        if missing:
            raise InvalidMeasurement(f"missing fields: {', '.join(missing)}")

        numeric: Dict[str, float] = {}
        for feat in self.features:
            raw = values[feat]
            key = self.fields[feat]
            if feat == "Gender":
                if not isinstance(raw, str) or raw.strip().lower() not in self.gender_map:
                    raise InvalidMeasurement(f"invalid {key}: {raw!r} (expected one of {sorted(self.gender_map)})")
                numeric[feat] = float(self.gender_map[raw.strip().lower()])
                continue
            if not _is_number(raw):
                raise InvalidMeasurement(f"invalid {key}: {raw!r} is not a number")
            fval = float(raw)
            if not math.isfinite(fval):
                raise InvalidMeasurement(f"invalid {key}: not finite")
            lo, hi = self.valid_ranges[feat]
            if not lo <= fval <= hi:
                raise InvalidMeasurement(f"{key}={fval:g} outside plausible range [{lo:g}, {hi:g}]")
            numeric[feat] = fval

        if numeric["Systolic_BP_mmHg"] <= numeric["Diastolic_BP_mmHg"]:
            raise InvalidMeasurement("systolic_bp must be greater than diastolic_bp")

        out_of_range = [
            self.fields[f]
            for f in self.features
            if f != "Gender"
            and not (self.training_ranges[f][0] <= numeric[f] <= self.training_ranges[f][1])
        ]
        x = np.array([[numeric[f] for f in self.features]], dtype=np.float64)
        return x, out_of_range

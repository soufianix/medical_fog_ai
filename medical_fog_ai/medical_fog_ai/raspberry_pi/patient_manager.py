"""
Per-patient state for one Fog node.

Each patient has its OWN state object; nothing is shared between patients, so
measurements/predictions of different patients can never be mixed. The Random
Forest uses a single reading per prediction, so no measurement window is needed;
the short prediction history kept here is for monitoring/logging/dashboards only.
"""
from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Iterable, List, Mapping, Optional


@dataclass
class PatientState:
    patient_id: str
    profile: Dict[str, Any]
    history: Deque[Dict[str, Any]]
    n_received: int = 0
    n_predicted: int = 0
    n_rejected: int = 0
    last_prediction: Optional[Dict[str, Any]] = None


class PatientManager:
    def __init__(
        self,
        patient_ids: Iterable[str],
        profiles: Optional[Mapping[str, Mapping[str, Any]]] = None,
        history_size: int = 50,
    ):
        profiles = profiles or {}
        self._lock = threading.Lock()
        self._patients: Dict[str, PatientState] = {}
        for pid in patient_ids:
            self._patients[pid] = PatientState(
                patient_id=pid,
                profile={k: v for k, v in dict(profiles.get(pid, {})).items() if not k.startswith("_")},
                history=deque(maxlen=history_size),
            )

    @property
    def patient_ids(self) -> List[str]:
        return list(self._patients)

    def is_assigned(self, patient_id: str) -> bool:
        return patient_id in self._patients

    def profile(self, patient_id: str) -> Dict[str, Any]:
        return dict(self._patients[patient_id].profile)

    def on_received(self, patient_id: str) -> None:
        with self._lock:
            self._patients[patient_id].n_received += 1

    def on_rejected(self, patient_id: str) -> None:
        with self._lock:
            self._patients[patient_id].n_rejected += 1

    def on_predicted(self, patient_id: str, record: Dict[str, Any]) -> None:
        with self._lock:
            st = self._patients[patient_id]
            st.n_predicted += 1
            st.last_prediction = record
            st.history.append(record)

    def recent(self, patient_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._patients[patient_id].history)

    def summary(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return {
                pid: {
                    "received": st.n_received,
                    "predicted": st.n_predicted,
                    "rejected": st.n_rejected,
                    "last_class": (st.last_prediction or {}).get("predicted_class"),
                }
                for pid, st in self._patients.items()
            }

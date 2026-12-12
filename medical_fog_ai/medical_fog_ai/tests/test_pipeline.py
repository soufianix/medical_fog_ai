"""
Automated checks. Run from the project root:   pytest -v
(requires the trained artefacts in models/ and the splits in dataset/processed/)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from raspberry_pi.cloud_forwarder import CloudForwarder
from raspberry_pi.inference import RiskClassifier
from raspberry_pi.main import FogNode
from raspberry_pi.patient_manager import PatientManager
from raspberry_pi.preprocessing import InvalidMeasurement, VitalsPreprocessor
from training import preprocessing as pp
from training.labeling import CLASS_NAMES, assign_risk

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

pytestmark = pytest.mark.skipif(not (MODEL_DIR / "config.json").exists(), reason="run training first")

TOPICS = {
    "vitals": "medical/patients/{patient_id}/vitals",
    "prediction": "medical/patients/{patient_id}/prediction",
    "rejected": "medical/patients/{patient_id}/rejected",
    "status": "medical/fog/node{node_id}/status",
}
GOOD = {"heart_rate": 78, "spo2": 97.0, "temperature": 36.9, "resp_rate": 16,
        "systolic_bp": 122, "diastolic_bp": 78}
PROFILE = {"age": 50, "gender": "Male"}


@pytest.fixture(scope="module")
def config():
    return json.loads((MODEL_DIR / "config.json").read_text())


@pytest.fixture(scope="module")
def pre(config):
    return VitalsPreprocessor(config)


@pytest.fixture(scope="module")
def clf():
    return RiskClassifier(MODEL_DIR)


# ---------------------------------------------------------------- labeling rule
def _row(hr, spo2, temp, rr, sys_):
    return pd.DataFrame([{"Heart_Rate_bpm": hr, "SpO2_percent": spo2, "Body_Temperature_C": temp,
                          "Respiration_Rate_bpm": rr, "Systolic_BP_mmHg": sys_}])


@pytest.mark.parametrize("vals, expected", [
    ((70, 98, 37.0, 16, 120), "Low"),        # all normal -> total 0
    ((100, 95, 38.5, 10, 120), "Low"),       # total 4, no single 3
    ((100, 95, 38.5, 22, 120), "Medium"),    # total 5
    ((70, 90, 37.0, 16, 120), "Medium"),     # SpO2 <=91 -> single 3
    ((120, 93, 37.0, 22, 120), "Medium"),    # total 6
    ((120, 93, 38.5, 22, 120), "High"),      # total 7
    ((135, 90, 37.0, 26, 120), "High"),      # total 9
])
def test_labeling_rule(vals, expected):
    assert CLASS_NAMES[int(assign_risk(_row(*vals)).iloc[0])] == expected


# ---------------------------------------------------- training/Pi feature parity
def test_pi_vectors_match_training_vectors(pre):
    raw = pp.load_raw()
    clean, _ = pp.clean(raw)
    X_train_side = pp.build_features(clean).to_numpy()
    for i in range(0, len(clean), 37):  # sample across the whole dataset
        r = clean.iloc[i]
        msg = {"heart_rate": r["Heart_Rate_bpm"], "spo2": r["SpO2_percent"],
               "temperature": r["Body_Temperature_C"], "resp_rate": r["Respiration_Rate_bpm"],
               "systolic_bp": r["Systolic_BP_mmHg"], "diastolic_bp": r["Diastolic_BP_mmHg"],
               "age": r["Age"], "gender": str(r["Gender"]).title()}
        msg = {k: (v.item() if hasattr(v, "item") else v) for k, v in msg.items()}
        x, _ = pre.build_vector(msg)
        np.testing.assert_array_equal(x[0], X_train_side[i])


def test_feature_order_in_config_matches_training(config):
    assert config["features"] == pp.FEATURES


# ------------------------------------------------------------------ validation
@pytest.mark.parametrize("mutate, fragment", [
    (lambda m: m.pop("spo2"), "missing fields: spo2"),
    (lambda m: m.update(heart_rate="fast"), "not a number"),
    (lambda m: m.update(heart_rate=True), "not a number"),
    (lambda m: m.update(temperature=float("nan")), "not finite"),
    (lambda m: m.update(temperature=float("inf")), "not finite"),
    (lambda m: m.update(heart_rate=900), "outside plausible range"),
    (lambda m: m.update(spo2=101), "outside plausible range"),
    (lambda m: m.update(systolic_bp=70, diastolic_bp=90), "systolic_bp must be greater"),
    (lambda m: m.update(gender="robot"), "invalid gender"),
])
def test_invalid_messages_are_rejected(pre, mutate, fragment):
    msg = {**GOOD, **PROFILE}
    mutate(msg)
    with pytest.raises(InvalidMeasurement) as e:
        pre.build_vector(msg)
    assert fragment in str(e.value)


def test_profile_fallback_and_message_precedence(pre):
    x1, _ = pre.build_vector(GOOD, PROFILE)
    x2, _ = pre.build_vector({**GOOD, "age": 70, "gender": "female"}, PROFILE)
    assert x1[0, 0] == 50 and x1[0, 1] == 1
    assert x2[0, 0] == 70 and x2[0, 1] == 0
    with pytest.raises(InvalidMeasurement):
        pre.build_vector(GOOD, {"age": None, "gender": None})


def test_out_of_training_range_is_flagged_not_rejected(pre):
    x, flags = pre.build_vector({**GOOD, "heart_rate": 180}, PROFILE)
    assert flags == ["heart_rate"]


# ------------------------------------------------------------------ inference
def test_inference_matches_model_on_test_split(clf):
    test = pp.load_split("test").head(200)
    X = test[pp.FEATURES].to_numpy()
    expected = clf.model.predict(X)
    got = [clf.predict(X[i:i + 1])["predicted_class_id"] for i in range(len(X))]
    assert list(expected) == got


def test_probabilities_sum_to_one(clf, pre):
    x, _ = pre.build_vector(GOOD, PROFILE)
    res = clf.predict(x)
    assert math.isclose(sum(res["probabilities"].values()), 1.0, abs_tol=1e-9)
    assert set(res["probabilities"]) == set(CLASS_NAMES)


def test_saved_model_reproduces_reported_test_accuracy(clf):
    test = pp.load_split("test")
    acc = (clf.model.predict(test[pp.FEATURES].to_numpy()) == test[pp.TARGET_COL].to_numpy()).mean()
    reported = json.loads((ROOT / "reports" / "test_metrics.json").read_text())["rf"]["test"]["accuracy"]
    assert acc == pytest.approx(reported)


# ------------------------------------------- fog node: isolation & robustness
@pytest.fixture()
def node(clf, pre):
    sent = []
    mgr = PatientManager(["P1", "P2"], {"P1": PROFILE, "P2": {"age": 70, "gender": "Female"}})
    n = FogNode("1", TOPICS, clf, pre, mgr, publish=lambda t, p: sent.append((t, json.loads(p))))
    n.sent = sent
    return n


def _send(node, pid, payload):
    body = payload if isinstance(payload, (bytes, bytearray)) else json.dumps(payload).encode()
    return node.handle_message(TOPICS["vitals"].format(patient_id=pid), body)


def test_patients_are_not_mixed(node):
    healthy = {**GOOD}
    critical = {"heart_rate": 135, "spo2": 88.0, "temperature": 39.5, "resp_rate": 27,
                "systolic_bp": 88, "diastolic_bp": 50}
    for _ in range(3):
        _send(node, "P1", healthy)
        _send(node, "P2", critical)
    by_topic = {}
    for topic, body in node.sent:
        by_topic.setdefault(topic, []).append(body)
        assert topic == TOPICS["prediction"].format(patient_id=body["patient_id"])
    p1 = by_topic[TOPICS["prediction"].format(patient_id="P1")]
    p2 = by_topic[TOPICS["prediction"].format(patient_id="P2")]
    assert len(p1) == len(p2) == 3
    assert {b["predicted_class"] for b in p1} == {"Low"}
    assert {b["predicted_class"] for b in p2} == {"High"}
    assert {r["predicted_class"] for r in node.manager.recent("P1")} == {"Low"}
    assert {r["predicted_class"] for r in node.manager.recent("P2")} == {"High"}


def test_unassigned_patient_is_ignored(node):
    assert _send(node, "P3", GOOD) is None
    assert node.sent == []


def test_payload_patient_id_must_match_topic(node):
    assert _send(node, "P1", {**GOOD, "patient_id": "P2"}) is None
    topic, body = node.sent[-1]
    assert topic == TOPICS["rejected"].format(patient_id="P1")
    assert "does not match topic" in body["reason"]
    assert node.manager.summary()["P2"]["received"] == 0


@pytest.mark.parametrize("payload", [b"{not json", b"[1,2,3]", b"\xff\xfe", b"null"])
def test_garbage_payloads_are_rejected_without_crash(node, payload):
    assert _send(node, "P1", payload) is None
    topic, body = node.sent[-1]
    assert topic == TOPICS["rejected"].format(patient_id="P1")


def test_rejected_reading_does_not_produce_prediction(node):
    bad = {**GOOD}
    bad.pop("spo2")
    assert _send(node, "P1", bad) is None
    assert all("rejected" in t for t, _ in node.sent)
    s = node.manager.summary()["P1"]
    assert (s["received"], s["predicted"], s["rejected"]) == (1, 0, 1)


def test_prediction_message_content(node):
    out = _send(node, "P1", {**GOOD, "seq": 7, "sent_at_ms": 123})
    assert out["patient_id"] == "P1" and out["node_id"] == "1" and out["seq"] == 7
    assert out["device_sent_at_ms"] == 123
    assert out["inference_ms"] >= 0 and out["pipeline_ms"] >= out["inference_ms"]


# ---------------------------------------------------------- cloud queue (offline)
def test_cloud_forwarder_queues_when_cloud_unreachable(tmp_path):
    cfg = {"enabled": True, "host": "127.0.0.1", "port": 1, "tls": False, "max_queue": 5}
    fw = CloudForwarder(cfg, "1", tmp_path / "q.jsonl")
    fw.start()
    try:
        for i in range(8):
            fw.forward("P1", json.dumps({"i": i}))
        assert fw.queue_length() <= 5          # bounded
        assert fw.queue_length() >= 1          # nothing lost silently while below the cap
        assert fw.flush_queue() == 0           # still offline -> nothing sent, nothing deleted
        assert fw.queue_length() >= 1
    finally:
        fw.stop()


def test_cloud_disabled_is_noop(tmp_path):
    fw = CloudForwarder({"enabled": False}, "1", tmp_path / "q.jsonl")
    fw.start()
    fw.forward("P1", "{}")
    assert not (tmp_path / "q.jsonl").exists()

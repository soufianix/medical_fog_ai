"""
Simulated ESP32 devices for TESTING the Fog pipeline (no real sensors needed).

All values are randomly generated and every message carries "simulated": true.
They are NOT patient data and must never be used to evaluate model accuracy.

    python tests/simulate_esp32.py --patients P1 P2 --count 20 --interval 1
    python tests/simulate_esp32.py --patients P1 P2 P3 P4 --scenario mixed --invalid-rate 0.2
"""
from __future__ import annotations

import argparse
import socket
import json
import math
import random
import time
from datetime import datetime, timezone

import paho.mqtt.client as mqtt

# Demographics of the SIMULATED patients (placeholders for testing only)
SIM_DEMOGRAPHICS = {
    "P1": {"age": 54, "gender": "Male"},
    "P2": {"age": 67, "gender": "Female"},
    "P3": {"age": 41, "gender": "Female"},
    "P4": {"age": 72, "gender": "Male"},
}

INVALID_KINDS = ["missing_spo2", "text_value", "sys_below_dia", "nan_value", "absurd_hr", "bad_json"]


def make_vitals(scenario: str, rng: random.Random) -> dict:
    if scenario == "normal":
        sys_bp = rng.randint(110, 135)
        return {
            "heart_rate": rng.randint(60, 95),
            "spo2": round(rng.uniform(95.5, 99.5), 1),
            "temperature": round(rng.uniform(36.4, 37.4), 2),
            "resp_rate": rng.randint(12, 19),
            "systolic_bp": sys_bp,
            "diastolic_bp": rng.randint(65, min(85, sys_bp - 20)),
        }
    sys_bp = rng.randint(90, 179)  # "mixed": spans the dataset ranges (low/medium/high)
    return {
        "heart_rate": rng.randint(50, 129),
        "spo2": round(rng.uniform(85, 100), 1),
        "temperature": round(rng.uniform(35.5, 39.5), 2),
        "resp_rate": rng.randint(10, 27),
        "systolic_bp": sys_bp,
        "diastolic_bp": rng.randint(60, min(109, sys_bp - 10)),
    }


def corrupt(msg: dict, kind: str):
    msg = dict(msg)
    if kind == "missing_spo2":
        msg.pop("spo2")
    elif kind == "text_value":
        msg["heart_rate"] = "high"
    elif kind == "sys_below_dia":
        msg["systolic_bp"], msg["diastolic_bp"] = 70, 90
    elif kind == "nan_value":
        msg["temperature"] = float("nan")
    elif kind == "absurd_hr":
        msg["heart_rate"] = 900
    elif kind == "bad_json":
        return "{not json"
    return json.dumps(msg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--patients", nargs="+", default=["P1", "P2"])
    ap.add_argument("--count", type=int, default=10, help="messages per patient")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between rounds")
    ap.add_argument("--scenario", choices=["normal", "mixed"], default="mixed")
    ap.add_argument("--invalid-rate", type=float, default=0.0, help="fraction of corrupted messages")
    ap.add_argument("--no-demographics", action="store_true", help="omit age/gender (use node registry)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--topic", default="medical/patients/{patient_id}/vitals")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    c = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2, client_id="sim-esp32",
                    protocol=mqtt.MQTTv311)
    c.connect(args.host, args.port, 30)
    c.socket().setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    c.loop_start()

    bad_cycle = 0
    for seq in range(1, args.count + 1):
        for pid in args.patients:
            msg = {"patient_id": pid, "seq": seq, "simulated": True,
                   "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "sent_at_ms": int(time.time() * 1000), **make_vitals(args.scenario, rng)}
            if not args.no_demographics and pid in SIM_DEMOGRAPHICS:
                msg.update(SIM_DEMOGRAPHICS[pid])
            if rng.random() < args.invalid_rate:
                payload = corrupt(msg, INVALID_KINDS[bad_cycle % len(INVALID_KINDS)])
                bad_cycle += 1
            else:
                payload = json.dumps(msg)
            c.publish(args.topic.format(patient_id=pid), payload, qos=1).wait_for_publish(timeout=5)
        time.sleep(args.interval)

    c.loop_stop()
    c.disconnect()
    print(f"Sent {args.count} rounds for {args.patients}")


if __name__ == "__main__":
    main()

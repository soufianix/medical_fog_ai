"""
Measure MQTT round-trip latency through the Fog node:

    this script --(vitals)--> broker --> fog node (validate + RF) --> broker --> this script

For each message: end_to_end_ms = time the prediction arrives - sent_at_ms (same machine => same clock).
Across different machines the clocks must be NTP-synchronised, otherwise use round-trip on one host.

    python tests/mqtt_latency.py --host <pi-ip> --patient P1 --n 200
To compare Fog vs Cloud-only: run the same command against the Fog node's broker and against a
broker/inference service hosted in the cloud, then compare the reported statistics.
"""
from __future__ import annotations

import argparse
import socket
import json
import statistics
import threading
import time
from pathlib import Path

import paho.mqtt.client as mqtt

GOOD = {"heart_rate": 78, "spo2": 97.0, "temperature": 36.9, "resp_rate": 16,
        "systolic_bp": 122, "diastolic_bp": 78, "age": 50, "gender": "Male"}


def pct(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--patient", default="P1")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--qos", type=int, default=1, choices=[0, 1])
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("--out", type=Path, default=Path("reports/mqtt_latency.json"))
    args = ap.parse_args()

    pred_topic = f"medical/patients/{args.patient}/prediction"
    vitals_topic = f"medical/patients/{args.patient}/vitals"
    waiting = {"seq": None, "arrived": None, "msg": None}
    got = threading.Event()
    subscribed = threading.Event()

    def on_subscribe(c, u, mid, rcs, props=None):
        subscribed.set()

    def on_message(c, u, m):
        t = time.time() * 1000
        try:
            body = json.loads(m.payload)
        except ValueError:
            return
        if body.get("seq") == waiting["seq"]:
            waiting["arrived"], waiting["msg"] = t, body
            got.set()

    c = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2, client_id="latency-probe",
                    protocol=mqtt.MQTTv311)
    c.on_subscribe, c.on_message = on_subscribe, on_message
    c.connect(args.host, args.port, 30)
    c.socket().setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    c.loop_start()
    c.subscribe(pred_topic, qos=args.qos)
    if not subscribed.wait(5):
        raise SystemExit("Could not subscribe (broker unreachable?)")

    e2e, pipeline, transit, lost = [], [], [], 0
    for seq in range(1, args.n + 1):
        waiting.update(seq=seq, arrived=None, msg=None)
        got.clear()
        sent = time.time() * 1000
        c.publish(vitals_topic, json.dumps({"patient_id": args.patient, "seq": seq,
                                            "sent_at_ms": int(sent), **GOOD}), qos=args.qos)
        if got.wait(args.timeout):
            d = waiting["arrived"] - sent
            e2e.append(d)
            pipeline.append(waiting["msg"]["pipeline_ms"])
            transit.append(d - waiting["msg"]["pipeline_ms"])
        else:
            lost += 1
        time.sleep(0.02)
    c.loop_stop()
    c.disconnect()

    def stats(v):
        return {"mean": statistics.fmean(v), "median": statistics.median(v), "p95": pct(v, .95),
                "p99": pct(v, .99), "max": max(v)} if v else {}

    result = {"host": args.host, "patient": args.patient, "sent": args.n, "answered": len(e2e), "lost": lost,
              "end_to_end_ms": stats(e2e), "node_pipeline_ms": stats(pipeline),
              "network_and_broker_ms": stats(transit)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

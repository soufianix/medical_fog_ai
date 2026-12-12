"""
Fog node application (run one instance per Raspberry Pi).

    python -m raspberry_pi.main --node 1      # Raspberry Pi 1 -> patients P1, P2
    python -m raspberry_pi.main --node 2      # Raspberry Pi 2 -> patients P3, P4

Pipeline per message:
    ESP32 -> MQTT (local broker) -> validate -> feature vector -> Random Forest
          -> prediction + probabilities -> publish (local) [-> optional cloud]

Random Forest = one valid reading -> one prediction, so there is no window to fill.
Incomplete / implausible readings are rejected (published on the 'rejected' topic), never guessed.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import logging.handlers
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from raspberry_pi.cloud_forwarder import CloudForwarder  # noqa: E402
from raspberry_pi.inference import RiskClassifier  # noqa: E402
from raspberry_pi.mqtt_client import FogMqttClient  # noqa: E402
from raspberry_pi.patient_manager import PatientManager  # noqa: E402
from raspberry_pi.preprocessing import InvalidMeasurement, VitalsPreprocessor  # noqa: E402

log = logging.getLogger("fog.node")

PublishFn = Callable[[str, str], Any]


class PredictionLog:
    """Append-only CSV of every prediction (for latency/accuracy analysis)."""

    def __init__(self, path: Path, class_names: List[str]):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._class_names = class_names
        new_file = not path.exists() or path.stat().st_size == 0
        self._fh = path.open("a", newline="", encoding="utf-8")
        self._writer = csv.writer(self._fh)
        if new_file:
            self._writer.writerow(
                ["received_at_ms", "patient_id", "predicted_class"]
                + [f"p_{c}" for c in class_names]
                + ["inference_ms", "pipeline_ms", "out_of_training_range"])
            self._fh.flush()

    def write(self, rec: Mapping[str, Any]) -> None:
        self._writer.writerow(
            [rec["received_at_ms"], rec["patient_id"], rec["predicted_class"]]
            + [f"{rec['probabilities'][c]:.6f}" for c in self._class_names]
            + [f"{rec['inference_ms']:.3f}", f"{rec['pipeline_ms']:.3f}",
               ";".join(rec["out_of_training_range"])])
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


class FogNode:
    """Message-processing logic, independent of the MQTT library (easy to unit-test)."""

    def __init__(
        self,
        node_id: str,
        topics: Mapping[str, str],
        classifier: RiskClassifier,
        preprocessor: VitalsPreprocessor,
        manager: PatientManager,
        publish: PublishFn,
        forwarder: Optional[CloudForwarder] = None,
        pred_log: Optional[PredictionLog] = None,
    ):
        self.node_id = str(node_id)
        self.topics = dict(topics)
        self.classifier = classifier
        self.preprocessor = preprocessor
        self.manager = manager
        self.publish = publish
        self.forwarder = forwarder
        self.pred_log = pred_log
        prefix, suffix = self.topics["vitals"].split("{patient_id}")
        self._vitals_prefix, self._vitals_suffix = prefix, suffix

    # ---- topics --------------------------------------------------------------
    def vitals_topic(self, patient_id: str) -> str:
        return self.topics["vitals"].format(patient_id=patient_id)

    def extract_patient_id(self, topic: str) -> Optional[str]:
        p, s = self._vitals_prefix, self._vitals_suffix
        if not (topic.startswith(p) and topic.endswith(s)) or len(topic) <= len(p) + len(s):
            return None
        pid = topic[len(p): len(topic) - len(s) if s else len(topic)]
        if not pid or any(ch in pid for ch in "/+#"):
            return None
        return pid

    # ---- main entry point ----------------------------------------------------
    def handle_message(self, topic: str, payload: bytes) -> Optional[Dict[str, Any]]:
        received_wall = time.time()
        t0 = time.perf_counter()

        pid = self.extract_patient_id(topic)
        if pid is None or not self.manager.is_assigned(pid):
            log.warning("Ignored message on %s (patient not assigned to node %s)", topic, self.node_id)
            return None
        self.manager.on_received(pid)
        received_ms = int(received_wall * 1000)

        try:
            msg = json.loads(payload)
        except (ValueError, UnicodeDecodeError):
            return self._reject(pid, "payload is not valid JSON", None, received_ms)
        if not isinstance(msg, dict):
            return self._reject(pid, "payload must be a JSON object", None, received_ms)

        claimed = msg.get("patient_id")
        if claimed is not None and str(claimed) != pid:
            return self._reject(
                pid, f"patient_id in payload ({claimed!r}) does not match topic ({pid!r})", msg, received_ms)

        try:
            x, out_of_range = self.preprocessor.build_vector(msg, self.manager.profile(pid))
        except InvalidMeasurement as exc:
            return self._reject(pid, str(exc), msg, received_ms)

        res = self.classifier.predict(x)
        out: Dict[str, Any] = {
            "patient_id": pid,
            "node_id": self.node_id,
            "predicted_class": res["predicted_class"],
            "predicted_class_id": res["predicted_class_id"],
            "probabilities": res["probabilities"],
            "out_of_training_range": out_of_range,
            "inference_ms": round(res["inference_ms"], 3),
            "pipeline_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "received_at_ms": received_ms,
            "device_timestamp": msg.get("timestamp"),
            "device_sent_at_ms": msg.get("sent_at_ms"),
            "seq": msg.get("seq"),
            "model_version": self.classifier.model_version,
            "disclaimer": "research prototype - not for clinical use",
        }
        out["published_at_ms"] = int(time.time() * 1000)
        text = json.dumps(out)
        self.publish(self.topics["prediction"].format(patient_id=pid), text)
        if self.forwarder is not None:
            self.forwarder.forward(pid, text)
        self.manager.on_predicted(pid, out)
        if self.pred_log is not None:
            self.pred_log.write(out)
        log.info("%s -> %s (p=%.2f) inference=%.2f ms pipeline=%.2f ms%s",
                 pid, out["predicted_class"], out["probabilities"][out["predicted_class"]],
                 out["inference_ms"], out["pipeline_ms"],
                 f" OUT-OF-TRAINING-RANGE={out_of_range}" if out_of_range else "")
        return out

    def _reject(self, pid: str, reason: str, msg: Optional[Mapping[str, Any]], received_ms: int) -> None:
        self.manager.on_rejected(pid)
        log.warning("Rejected reading for %s: %s", pid, reason)
        body = {
            "patient_id": pid,
            "node_id": self.node_id,
            "reason": reason,
            "received_at_ms": received_ms,
            "seq": msg.get("seq") if msg else None,
        }
        self.publish(self.topics["rejected"].format(patient_id=pid), json.dumps(body))
        return None


def setup_logging(log_dir: Path, node_id: str, verbose: bool) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    fh = logging.handlers.RotatingFileHandler(
        log_dir / f"fog_node{node_id}.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    root.handlers[:] = [sh, fh]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Fog node: MQTT -> Random Forest -> MQTT")
    ap.add_argument("--node", required=True, help="Fog node id as defined in node_config.json (1 or 2)")
    ap.add_argument("--config", type=Path, default=ROOT / "raspberry_pi" / "node_config.json")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--log-dir", type=Path, default=ROOT / "logs")
    ap.add_argument("--broker-host", help="override mqtt.host")
    ap.add_argument("--broker-port", type=int, help="override mqtt.port")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    node_id = str(args.node)
    setup_logging(args.log_dir, node_id, args.verbose)
    cfg = json.loads(args.config.read_text())
    if node_id not in cfg["nodes"]:
        log.error("Node %r not found in %s (available: %s)", node_id, args.config, list(cfg["nodes"]))
        return 2
    patient_ids = list(cfg["nodes"][node_id]["patients"])
    mq = dict(cfg["mqtt"])
    if args.broker_host:
        mq["host"] = args.broker_host
    if args.broker_port:
        mq["port"] = args.broker_port

    classifier = RiskClassifier(args.model_dir)
    classifier.warm_up()
    preprocessor = VitalsPreprocessor(classifier.config)
    manager = PatientManager(patient_ids, cfg.get("patients", {}), cfg.get("history_size", 50))
    forwarder = CloudForwarder(cfg.get("cloud", {}), node_id, args.log_dir / f"cloud_queue_node{node_id}.jsonl")
    pred_log = PredictionLog(args.log_dir / f"predictions_node{node_id}.csv", classifier.class_names)

    status_topic = cfg["topics"]["status"].format(node_id=node_id)
    client = FogMqttClient(
        host=mq["host"], port=int(mq["port"]), client_id=f"fog-node{node_id}",
        username=mq.get("username"), password=mq.get("password"),
        keepalive=int(mq.get("keepalive", 30)), qos=int(mq.get("qos", 1)),
        tls=bool(mq.get("tls", False)), status_topic=status_topic)

    node = FogNode(node_id, cfg["topics"], classifier, preprocessor, manager,
                   publish=client.publish, forwarder=forwarder, pred_log=pred_log)
    client.set_message_handler(node.handle_message)
    client.set_subscriptions([node.vitals_topic(p) for p in patient_ids])

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    log.info("Fog node %s starting | patients=%s | model=%s | sklearn_trained=%s",
             node_id, patient_ids, classifier.config["model_type"], classifier.config.get("sklearn_version"))
    forwarder.start()
    client.start()

    interval = float(cfg.get("stats_interval_s", 60))
    while not stop.wait(interval):
        log.info("Stats: %s | cloud_queue=%d", json.dumps(manager.summary()),
                 forwarder.queue_length() if forwarder.enabled else 0)

    log.info("Shutting down...")
    client.stop()
    forwarder.stop()
    pred_log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

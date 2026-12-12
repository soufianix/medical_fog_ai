"""
Optional forwarding of predictions to a cloud broker / dashboard.

Cloud connectivity is NOT required for inference. If the cloud is unreachable,
messages are appended to a local JSON-lines queue and re-sent automatically when the
connection returns (oldest dropped if the queue exceeds `max_queue`).
Disabled by default (cloud.enabled = false in node_config.json).
"""
from __future__ import annotations

import json
import logging
import socket
import threading
from pathlib import Path
from typing import Any, Mapping, Optional

import paho.mqtt.client as mqtt

log = logging.getLogger("fog.cloud")


class CloudForwarder:
    def __init__(self, cfg: Mapping[str, Any], node_id: str, queue_path: Path):
        self.enabled = bool(cfg.get("enabled", False))
        self.cfg = cfg
        self.node_id = node_id
        self.queue_path = Path(queue_path)
        self.max_queue = int(cfg.get("max_queue", 10000))
        self.flush_interval = float(cfg.get("flush_interval_s", 10))
        self.topic_prefix = str(cfg.get("topic_prefix", "cloud/medical")).rstrip("/")
        self.connected = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._client: Optional[mqtt.Client] = None

    # ---- lifecycle -----------------------------------------------------------
    def start(self) -> None:
        if not self.enabled:
            log.info("Cloud forwarding disabled (local-only operation)")
            return
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        c = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"fog-node{self.node_id}-cloud",
            protocol=mqtt.MQTTv311,
        )
        if self.cfg.get("username"):
            c.username_pw_set(self.cfg["username"], self.cfg.get("password"))
        if self.cfg.get("tls", False):
            c.tls_set()
        c.reconnect_delay_set(min_delay=2, max_delay=60)
        c.on_connect = self._on_connect
        c.on_disconnect = self._on_disconnect
        c.connect_async(self.cfg["host"], int(self.cfg.get("port", 8883 if self.cfg.get("tls") else 1883)), 30)
        c.loop_start()
        self._client = c
        self._thread = threading.Thread(target=self._flush_loop, daemon=True, name="cloud-flush")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._client is not None:
            self._client.disconnect()
            self._client.loop_stop()

    # ---- public API ----------------------------------------------------------
    def forward(self, patient_id: str, payload: str) -> None:
        if not self.enabled:
            return
        topic = f"{self.topic_prefix}/{patient_id}/prediction"
        if not self._try_publish(topic, payload):
            self._enqueue(topic, payload)

    def queue_length(self) -> int:
        with self._lock:
            return self._count_lines()

    # ---- internals -----------------------------------------------------------
    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        failed = getattr(reason_code, "is_failure", reason_code != 0)
        self.connected = not failed
        try:
            client.socket().setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:  # noqa: BLE001
            pass
        log.info("Cloud broker %s", "connected" if self.connected else f"refused: {reason_code}")

    def _on_disconnect(self, client, userdata, disconnect_flags, reason_code, properties=None):
        self.connected = False
        log.warning("Cloud broker disconnected - predictions are queued locally")

    def _try_publish(self, topic: str, payload: str) -> bool:
        if not self.connected or self._client is None:
            return False
        try:
            return self._client.publish(topic, payload, qos=1).rc == mqtt.MQTT_ERR_SUCCESS
        except Exception:  # noqa: BLE001
            return False

    def _count_lines(self) -> int:
        if not self.queue_path.exists():
            return 0
        with self.queue_path.open("r", encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip())

    def _enqueue(self, topic: str, payload: str) -> None:
        with self._lock:
            if self._count_lines() >= self.max_queue:
                lines = self.queue_path.read_text(encoding="utf-8").splitlines()
                drop = max(1, len(lines) // 10)
                self.queue_path.write_text("\n".join(lines[drop:]) + "\n", encoding="utf-8")
                log.warning("Cloud queue full: dropped %d oldest messages", drop)
            with self.queue_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"topic": topic, "payload": payload}) + "\n")

    def flush_queue(self) -> int:
        """Try to send queued messages. Returns number sent."""
        if not self.connected:
            return 0
        with self._lock:
            if not self.queue_path.exists():
                return 0
            lines = [ln for ln in self.queue_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            sent = 0
            for line in lines:
                item = json.loads(line)
                if not self._try_publish(item["topic"], item["payload"]):
                    break
                sent += 1
            remaining = lines[sent:]
            if remaining:
                self.queue_path.write_text("\n".join(remaining) + "\n", encoding="utf-8")
            else:
                self.queue_path.unlink(missing_ok=True)
        if sent:
            log.info("Flushed %d queued predictions to cloud (%d remaining)", sent, len(lines) - sent)
        return sent

    def _flush_loop(self) -> None:
        while not self._stop.wait(self.flush_interval):
            try:
                self.flush_queue()
            except Exception:  # noqa: BLE001
                log.exception("Cloud flush failed")

"""
Thin, robust wrapper around paho-mqtt (>= 2.0).

* connect_async + loop_start: the node starts even if the broker is not up yet and
  reconnects automatically (works with a LOCAL broker on the Pi, no Internet needed).
* Re-subscribes on every (re)connect.
* Last-Will message marks the node "offline" if it dies unexpectedly.
* Exceptions raised by the message handler are caught so the network thread never dies.
"""
from __future__ import annotations

import logging
import socket
import ssl
from typing import Callable, Iterable, List, Optional

import paho.mqtt.client as mqtt

log = logging.getLogger("fog.mqtt")

MessageHandler = Callable[[str, bytes], None]


class FogMqttClient:
    def __init__(
        self,
        host: str,
        port: int,
        client_id: str,
        username: Optional[str] = None,
        password: Optional[str] = None,
        keepalive: int = 30,
        qos: int = 1,
        tls: bool = False,
        status_topic: Optional[str] = None,
    ):
        self.host, self.port, self.keepalive, self.qos = host, port, keepalive, qos
        self.status_topic = status_topic
        self._topics: List[str] = []
        self._handler: Optional[MessageHandler] = None
        self.connected = False

        self._client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=client_id,
            protocol=mqtt.MQTTv311,
        )
        if username:
            self._client.username_pw_set(username, password)
        if tls:
            self._client.tls_set(cert_reqs=ssl.CERT_REQUIRED)
        if status_topic:
            self._client.will_set(status_topic, "offline", qos=1, retain=True)
        self._client.reconnect_delay_set(min_delay=1, max_delay=30)
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect
        self._client.on_message = self._on_message

    # ---- configuration -------------------------------------------------------
    def set_message_handler(self, handler: MessageHandler) -> None:
        self._handler = handler

    def set_subscriptions(self, topics: Iterable[str]) -> None:
        self._topics = list(topics)

    # ---- lifecycle -----------------------------------------------------------
    def start(self) -> None:
        log.info("Connecting to MQTT broker %s:%s (async, auto-reconnect)", self.host, self.port)
        self._client.connect_async(self.host, self.port, self.keepalive)
        self._client.loop_start()

    def stop(self) -> None:
        try:
            if self.status_topic and self.connected:
                info = self._client.publish(self.status_topic, "offline", qos=1, retain=True)
                info.wait_for_publish(timeout=2)
        except Exception:  # noqa: BLE001 - best effort during shutdown
            pass
        self._client.disconnect()
        self._client.loop_stop()

    # ---- publish -------------------------------------------------------------
    def publish(self, topic: str, payload: str, qos: Optional[int] = None, retain: bool = False) -> bool:
        """Non-blocking publish. Returns False if the message could not be queued."""
        try:
            info = self._client.publish(topic, payload, qos=self.qos if qos is None else qos, retain=retain)
            return info.rc == mqtt.MQTT_ERR_SUCCESS
        except Exception as exc:  # noqa: BLE001
            log.error("Publish to %s failed: %s", topic, exc)
            return False

    # ---- callbacks -----------------------------------------------------------
    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        failed = getattr(reason_code, "is_failure", reason_code != 0)
        if failed:
            log.error("MQTT connection refused: %s", reason_code)
            return
        self.connected = True
        log.info("MQTT connected to %s:%s", self.host, self.port)
        try:  # send small messages immediately (avoids Nagle/delayed-ACK stalls of ~40 ms)
            client.socket().setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:  # noqa: BLE001
            log.debug("could not set TCP_NODELAY")
        for topic in self._topics:
            client.subscribe(topic, qos=self.qos)
            log.info("Subscribed to %s", topic)
        if self.status_topic:
            client.publish(self.status_topic, "online", qos=1, retain=True)

    def _on_disconnect(self, client, userdata, disconnect_flags, reason_code, properties=None):
        self.connected = False
        log.warning("MQTT disconnected (%s) - will retry automatically", reason_code)

    def _on_message(self, client, userdata, msg):
        if self._handler is None:
            return
        try:
            self._handler(msg.topic, msg.payload)
        except Exception:  # noqa: BLE001
            log.exception("Unhandled error while processing message on %s", msg.topic)

"""
MQTT Client and Topic Routing for Emergency Route Sync.
Uses paho-mqtt for persistent connections to EMQX/Mosquitto broker.
"""
import json
import logging
import ssl
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import paho.mqtt.client as mqtt

from app.core.config import settings

logger = logging.getLogger(__name__)


@dataclass
class MQTTMessage:
    """Standardized MQTT message wrapper."""
    topic: str
    payload: Dict[str, Any]
    qos: int = 1
    retain: bool = False
    timestamp: float = field(default_factory=time.time)


class TopicRouter:
    """
    Centralized topic routing for the ERS system.

    Topic Structure:
    - Uplink: device/{device_id}/telemetry
    - Uplink SOS: device/{device_id}/sos
    - Downlink Alert: alerts/{geohash}
    - Downlink Corridor: corridor/{device_id}/grant
    - Control: control/{device_id}/command
    - System: system/{component}/status
    """

    # Topic templates
    DEVICE_TELEMETRY = "device/{device_id}/telemetry"
    DEVICE_SOS = "device/{device_id}/sos"
    DEVICE_STATUS = "device/{device_id}/status"

    ALERT_GEOHASH = "alerts/{geohash}"
    ALERT_BROADCAST = "alerts/broadcast"

    CORRIDOR_GRANT = "corridor/{device_id}/grant"
    CORRIDOR_RELEASE = "corridor/{device_id}/release"

    CONTROL_COMMAND = "control/{device_id}/command"
    CONTROL_CONFIG = "control/{device_id}/config"

    SYSTEM_STATUS = "system/{component}/status"
    SYSTEM_HEALTH = "system/health"

    @classmethod
    def device_telemetry(cls, device_id: str) -> str:
        return cls.DEVICE_TELEMETRY.format(device_id=device_id)

    @classmethod
    def device_sos(cls, device_id: str) -> str:
        return cls.DEVICE_SOS.format(device_id=device_id)

    @classmethod
    def device_status(cls, device_id: str) -> str:
        return cls.DEVICE_STATUS.format(device_id=device_id)

    @classmethod
    def alert_geohash(cls, geohash: str) -> str:
        return cls.ALERT_GEOHASH.format(geohash=geohash)

    @classmethod
    def alert_broadcast(cls) -> str:
        return cls.ALERT_BROADCAST

    @classmethod
    def corridor_grant(cls, device_id: str) -> str:
        return cls.CORRIDOR_GRANT.format(device_id=device_id)

    @classmethod
    def corridor_release(cls, device_id: str) -> str:
        return cls.CORRIDOR_RELEASE.format(device_id=device_id)

    @classmethod
    def control_command(cls, device_id: str) -> str:
        return cls.CONTROL_COMMAND.format(device_id=device_id)

    @classmethod
    def system_status(cls, component: str) -> str:
        return cls.SYSTEM_STATUS.format(component=component)

    @classmethod
    def parse_device_id(cls, topic: str) -> Optional[str]:
        """Extract device_id from device/{device_id}/... topics."""
        parts = topic.split("/")
        if len(parts) >= 2 and parts[0] == "device":
            return parts[1]
        return None

    @classmethod
    def parse_geohash(cls, topic: str) -> Optional[str]:
        """Extract geohash from alerts/{geohash} topics."""
        parts = topic.split("/")
        if len(parts) >= 2 and parts[0] == "alerts":
            return parts[1]
        return None


class ERSMQTTClient:
    """
    Persistent MQTT client for Emergency Route Sync.

    Features:
    - Automatic reconnection with exponential backoff
    - TLS support for production
    - Topic subscription management
    - Message callbacks with typed handlers
    - Health monitoring and stats
    """

    def __init__(
        self,
        client_id: str = None,
        host: str = None,
        port: int = None,
        username: str = None,
        password: str = None,
        use_tls: bool = False,
        ca_certs: str = None,
        certfile: str = None,
        keyfile: str = None,
    ):
        self.client_id = client_id or f"ers-cloud-{int(time.time())}"
        self.host = host or settings.MQTT_HOST
        self.port = port or settings.MQTT_PORT
        self.username = username or settings.MQTT_USERNAME
        self.password = password or settings.MQTT_PASSWORD
        self.use_tls = use_tls or settings.MQTT_USE_TLS
        self.ca_certs = ca_certs or settings.MQTT_CA_CERTS
        self.certfile = certfile or settings.MQTT_CERTFILE
        self.keyfile = keyfile or settings.MQTT_KEYFILE

        self._client: Optional[mqtt.Client] = None
        self._callbacks: Dict[str, List[Callable]] = {}
        self._connected = False
        self._reconnecting = False
        self._stop_event = threading.Event()
        self._lock = threading.RLock()

        # Stats
        self.stats = {
            "messages_published": 0,
            "messages_received": 0,
            "publish_errors": 0,
            "connection_errors": 0,
            "last_connect_time": None,
            "last_disconnect_time": None,
        }

    def connect(self) -> bool:
        """Establish connection to MQTT broker."""
        with self._lock:
            if self._client and self._connected:
                return True

            self._client = mqtt.Client(
                client_id=self.client_id,
                clean_session=True,
                protocol=mqtt.MQTTv311,
            )

            # Callbacks
            self._client.on_connect = self._on_connect
            self._client.on_disconnect = self._on_disconnect
            self._client.on_message = self._on_message
            self._client.on_publish = self._on_publish
            self._client.on_subscribe = self._on_subscribe
            self._client.on_log = self._on_log

            # Authentication
            if self.username and self.password:
                self._client.username_pw_set(self.username, self.password)

            # TLS Configuration
            if self.use_tls:
                self._client.tls_set(
                    ca_certs=self.ca_certs,
                    certfile=self.certfile,
                    keyfile=self.keyfile,
                    tls_version=ssl.PROTOCOL_TLSv1_2,
                )
                self._client.tls_insecure_set(False)

            # Will message for graceful disconnect detection
            self._client.will_set(
                TopicRouter.system_status(self.client_id),
                json.dumps({"status": "offline", "client_id": self.client_id}),
                qos=1,
                retain=True,
            )

            try:
                self._client.connect(self.host, self.port, keepalive=60)
                self._client.loop_start()

                # Wait for connection (max 10 seconds)
                for _ in range(100):
                    if self._connected:
                        break
                    time.sleep(0.1)

                if not self._connected:
                    logger.error("MQTT connection timeout")
                    self.stats["connection_errors"] += 1
                    return False

                logger.info(f"MQTT connected to {self.host}:{self.port}")
                return True

            except Exception as e:
                logger.error(f"MQTT connection failed: {e}")
                self.stats["connection_errors"] += 1
                return False

    def disconnect(self) -> None:
        """Gracefully disconnect from broker."""
        with self._lock:
            self._stop_event.set()
            if self._client:
                # Publish offline status
                try:
                    self._client.publish(
                        TopicRouter.system_status(self.client_id),
                        json.dumps({"status": "offline", "client_id": self.client_id}),
                        qos=1,
                        retain=True,
                    )
                except Exception:
                    pass

                self._client.loop_stop()
                self._client.disconnect()
                self._client = None
                self._connected = False
                logger.info("MQTT disconnected")

    def _on_connect(self, client, userdata, flags, rc) -> None:
        if rc == 0:
            self._connected = True
            self._reconnecting = False
            self.stats["last_connect_time"] = time.time()

            # Publish online status
            self.publish(
                TopicRouter.system_status(self.client_id),
                {"status": "online", "client_id": self.client_id, "timestamp": time.time()},
                retain=True,
            )

            # Resubscribe to all registered topics
            for topic in self._callbacks.keys():
                client.subscribe(topic, qos=1)
                logger.debug(f"Resubscribed to {topic}")
        else:
            logger.error(f"MQTT connection failed with code {rc}: {mqtt.connack_string(rc)}")
            self._connected = False
            self.stats["connection_errors"] += 1

    def _on_disconnect(self, client, userdata, rc) -> None:
        self._connected = False
        self.stats["last_disconnect_time"] = time.time()

        if rc != 0:
            logger.warning(f"Unexpected MQTT disconnection: {rc}")
            self._schedule_reconnect()
        else:
            logger.info("MQTT disconnected gracefully")

    def _schedule_reconnect(self) -> None:
        """Schedule reconnection with exponential backoff."""
        if self._reconnecting or self._stop_event.is_set():
            return

        self._reconnecting = True

        def reconnect_task():
            delay = 1
            max_delay = 60
            while not self._stop_event.is_set() and not self._connected:
                logger.info(f"Attempting MQTT reconnect in {delay}s...")
                time.sleep(delay)
                if self._stop_event.is_set():
                    break
                if self.connect():
                    break
                delay = min(delay * 2, max_delay)
            self._reconnecting = False

        threading.Thread(target=reconnect_task, daemon=True).start()

    def _on_message(self, client, userdata, msg) -> None:
        """Handle incoming messages and dispatch to callbacks."""
        topic = msg.topic
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except json.JSONDecodeError:
            logger.warning(f"Invalid JSON on topic {topic}: {msg.payload[:100]}")
            return

        self.stats["messages_received"] += 1

        # Dispatch to matching callbacks
        for sub_topic, callbacks in self._callbacks.items():
            if self._topic_matches(sub_topic, topic):
                for callback in callbacks:
                    try:
                        callback(topic, payload, msg.qos)
                    except Exception as e:
                        logger.error(f"Callback error for {topic}: {e}")

    def _on_publish(self, client, userdata, mid) -> None:
        self.stats["messages_published"] += 1

    def _on_subscribe(self, client, userdata, mid, granted_qos) -> None:
        logger.debug(f"Subscribed (mid={mid}, qos={granted_qos})")

    def _on_log(self, client, userdata, level, buf) -> None:
        if level <= mqtt.MQTT_LOG_WARNING:
            logger.debug(f"MQTT: {buf}")

    @staticmethod
    def _topic_matches(pattern: str, topic: str) -> bool:
        """Check if topic matches pattern (supports + and # wildcards)."""
        pattern_parts = pattern.split("/")
        topic_parts = topic.split("/")

        for i, p in enumerate(pattern_parts):
            if p == "#":
                return True
            if p == "+":
                continue
            if i >= len(topic_parts) or p != topic_parts[i]:
                return False
        return len(pattern_parts) == len(topic_parts) or pattern_parts[-1] == "#"

    def subscribe(self, topic: str, callback: Callable[[str, Dict, int], None], qos: int = 1) -> None:
        """Subscribe to a topic with a callback."""
        with self._lock:
            if topic not in self._callbacks:
                self._callbacks[topic] = []
            self._callbacks[topic].append(callback)

            if self._client and self._connected:
                self._client.subscribe(topic, qos=qos)
                logger.info(f"Subscribed to {topic}")

    def unsubscribe(self, topic: str, callback: Callable = None) -> None:
        """Unsubscribe from a topic."""
        with self._lock:
            if callback and topic in self._callbacks:
                if callback in self._callbacks[topic]:
                    self._callbacks[topic].remove(callback)
                if not self._callbacks[topic]:
                    del self._callbacks[topic]
                    if self._client and self._connected:
                        self._client.unsubscribe(topic)
            elif not callback:
                if topic in self._callbacks:
                    del self._callbacks[topic]
                    if self._client and self._connected:
                        self._client.unsubscribe(topic)

    def publish(
        self,
        topic: str,
        payload: Dict[str, Any],
        qos: int = 1,
        retain: bool = False,
    ) -> bool:
        """Publish a message to a topic."""
        if not self._client or not self._connected:
            logger.warning("MQTT not connected, cannot publish")
            self.stats["publish_errors"] += 1
            return False

        try:
            message = json.dumps(payload, separators=(",", ":"))
            result = self._client.publish(topic, message, qos=qos, retain=retain)
            result.wait_for_publish(timeout=5.0)
            return True
        except Exception as e:
            logger.error(f"Publish failed to {topic}: {e}")
            self.stats["publish_errors"] += 1
            return False

    def publish_alert(self, geohash: str, alert_data: Dict[str, Any]) -> bool:
        """Publish alert to geohash topic."""
        return self.publish(TopicRouter.alert_geohash(geohash), alert_data, qos=1)

    def publish_broadcast_alert(self, alert_data: Dict[str, Any]) -> bool:
        """Publish alert to broadcast topic (all vehicles)."""
        return self.publish(TopicRouter.alert_broadcast(), alert_data, qos=1)

    def grant_corridor(self, device_id: str, corridor_data: Dict[str, Any]) -> bool:
        """Grant emergency corridor to a specific vehicle."""
        return self.publish(TopicRouter.corridor_grant(device_id), corridor_data, qos=1)

    def release_corridor(self, device_id: str, release_data: Dict[str, Any]) -> bool:
        """Release emergency corridor for a vehicle."""
        return self.publish(TopicRouter.corridor_release(device_id), release_data, qos=1)

    def send_command(self, device_id: str, command: Dict[str, Any]) -> bool:
        """Send control command to a device."""
        return self.publish(TopicRouter.control_command(device_id), command, qos=1)

    def get_stats(self) -> Dict[str, Any]:
        """Get connection statistics."""
        return {
            **self.stats,
            "connected": self._connected,
            "client_id": self.client_id,
            "subscriptions": len(self._callbacks),
        }

    def is_connected(self) -> bool:
        return self._connected


# Global client instance (initialized in main.py)
_mqtt_client: Optional[ERSMQTTClient] = None


def get_mqtt_client() -> ERSMQTTClient:
    """Get the global MQTT client instance."""
    global _mqtt_client
    if _mqtt_client is None:
        _mqtt_client = ERSMQTTClient()
    return _mqtt_client


def init_mqtt() -> ERSMQTTClient:
    """Initialize and connect the global MQTT client."""
    global _mqtt_client
    _mqtt_client = ERSMQTTClient()
    _mqtt_client.connect()
    return _mqtt_client


def shutdown_mqtt() -> None:
    """Shutdown the global MQTT client."""
    global _mqtt_client
    if _mqtt_client:
        _mqtt_client.disconnect()
        _mqtt_client = None
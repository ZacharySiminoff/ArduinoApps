"""MQTT over WebSockets to the course broker.

Callbacks only decode, bound and queue; they never plan or move motors.
Stop requests (the stop topic, or a bare stop word on the cmd topic) bypass
the command queue and set a flag the main loop checks every tick.
"""
import json
import queue
import re
import threading
import uuid

import paho.mqtt.client as mqtt

MAX_PAYLOAD = 512
STOP_WORDS = re.compile(r"^\s*(stop|halt|freeze|e-?stop|emergency stop|stop now|stop!+)\W*\s*$", re.I)


class MqttLink:
    def __init__(self, name, logger, host="test.mosquitto.org", port=8080, path="/mqtt"):
        base = f"ME193/q/{name}"
        self.topic_cmd = f"{base}/cmd"
        self.topic_status = f"{base}/status"
        self.topic_response = f"{base}/response"
        self.topic_stop = f"{base}/stop"
        self.logger = logger
        self.host, self.port = host, port
        self.inbox = queue.Queue(maxsize=4)
        self.stop_requested = threading.Event()
        self.connected = False
        self.received = 0
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                                  client_id=f"robot-dog-{uuid.uuid4().hex[:10]}",
                                  transport="websockets")
        self.client.ws_set_options(path=path)
        self.client.will_set(self.topic_status, json.dumps({"online": False}), qos=1)
        self.client.reconnect_delay_set(min_delay=1, max_delay=30)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message

    def start(self):
        self.client.connect_async(self.host, self.port, keepalive=30)
        self.client.loop_start()

    # ---- callbacks (paho network thread) ----
    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            self.logger.warning(f"MQTT connect failed: {reason_code}")
            return
        self.connected = True
        client.subscribe([(self.topic_cmd, 1), (self.topic_stop, 1)])
        self.logger.info(f"MQTT connected; listening on {self.topic_cmd}")

    def _on_disconnect(self, client, userdata, flags, reason_code, properties):
        self.connected = False
        self.logger.warning(f"MQTT disconnected: {reason_code}")

    def _on_message(self, client, userdata, msg):
        if msg.retain:
            self.logger.info(f"ignoring retained message on {msg.topic}")
            return
        if msg.topic == self.topic_stop:
            self.stop_requested.set()
            return
        if msg.topic != self.topic_cmd:
            return
        if len(msg.payload) > MAX_PAYLOAD:
            self.publish_json(self.topic_response, {"result": "rejected", "reason": "command too long"})
            return
        try:
            text = msg.payload.decode("utf-8").strip()
        except UnicodeDecodeError:
            self.publish_json(self.topic_response, {"result": "rejected", "reason": "not UTF-8 text"})
            return
        self.received += 1
        if STOP_WORDS.match(text):
            self.stop_requested.set()
            return
        try:
            self.inbox.put_nowait(text)
        except queue.Full:
            self.publish_json(self.topic_response, {"command": text, "result": "rejected",
                                                    "reason": "busy: too many queued commands"})

    # ---- publishing (any thread; paho queues it) ----
    def publish(self, topic, text, qos=1):
        if not self.connected:
            raise ConnectionError("MQTT not connected")
        info = self.client.publish(topic, text, qos=qos)
        if info.rc != mqtt.MQTT_ERR_SUCCESS:
            raise ConnectionError(f"publish failed rc={info.rc}")

    def publish_json(self, topic, obj, qos=1):
        try:
            self.publish(topic, json.dumps(obj), qos=qos)
            return True
        except ConnectionError as e:
            self.logger.warning(f"MQTT publish to {topic} dropped: {e}")
            return False

import collections
import threading


class MessageBus:
    """
    In-memory pub/sub message bus simulating MQTT.
    Thread-safe, supports wildcard topics (e.g., 'v2x/bsm/#').
    """

    def __init__(self):
        self.subscribers = collections.defaultdict(list)
        self.queues = collections.defaultdict(lambda: collections.deque(maxlen=500))
        self.lock = threading.Lock()

    def publish(self, topic, message):
        """Publish a message to a topic. Triggers callbacks and queues for polling."""
        # Collect callbacks under lock, then fire them outside to avoid
        # holding the lock during heavy work (e.g. ML inference in RSU).
        matched_callbacks = []
        with self.lock:
            # Queue for poll-based consumers
            self.queues[topic].append(message)

            # Collect matching callbacks
            for sub_topic, callbacks in self.subscribers.items():
                if self._matches(sub_topic, topic):
                    matched_callbacks.extend(callbacks)

        # Fire callbacks outside the lock
        for callback in matched_callbacks:
            try:
                callback(topic, message)
            except Exception as e:
                print(f"[MessageBus] Callback error on '{topic}': {e}")

    def subscribe(self, topic, callback):
        """Subscribe a callback to a topic pattern."""
        with self.lock:
            self.subscribers[topic].append(callback)

    def poll(self, topic):
        """
        Drain all messages from a topic queue.
        Returns a list (possibly empty).
        """
        with self.lock:
            if topic in self.queues and self.queues[topic]:
                messages = list(self.queues[topic])
                self.queues[topic].clear()
                return messages
            return []

    def poll_one(self, topic):
        """Pop a single message from a topic queue, or None."""
        with self.lock:
            if topic in self.queues and self.queues[topic]:
                return self.queues[topic].popleft()
            return None

    def clear(self, topic=None):
        """Clear queues for a specific topic or all topics."""
        with self.lock:
            if topic:
                self.queues[topic].clear()
            else:
                self.queues.clear()

    @staticmethod
    def _matches(pattern, topic):
        """Check if a subscription pattern matches a topic."""
        if pattern == topic:
            return True
        # Wildcard: 'v2x/bsm/#' matches 'v2x/bsm/VEH-A'
        if pattern.endswith('#'):
            prefix = pattern[:-1]
            return topic.startswith(prefix)
        return False

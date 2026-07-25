class AgingScheduler:
    def __init__(self, aging_factor=1.0):
        """
        Manages aging for emergency requests to prevent starvation of lower-priority claims.
        - aging_factor: Points added per second of waiting.
        """
        self.aging_factor = aging_factor

    def update_wait_times(self, active_requests, dt):
        """
        Increments the wait time of all active requests that are currently waiting.
        - active_requests: List of EmergencyRequest objects
        - dt: Time elapsed in seconds (float)
        """
        for req in active_requests:
            req.wait_time_seconds += dt

    def get_sorted_requests(self, requests):
        """
        Sorts requests based on our primary tiebreaking criteria:
        1. Higher priority score (includes tier, confidence, severity, and aging)
        2. If tied, earlier timestamp (FIFO)
        
        Returns: List of EmergencyRequest sorted from highest priority to lowest.
        """
        # We sort by:
        # - Priority score descending (hence negative sign in sort key)
        # - Timestamp ascending (earlier timestamp first)
        # - Request ID alphabetically as absolute tiebreaker
        return sorted(
            requests,
            key=lambda r: (-r.get_priority_score(self.aging_factor), r.timestamp, r.request_id)
        )

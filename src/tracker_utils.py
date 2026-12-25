"""
tracker_utils.py
Maintains per-track depth history to compute closing speed and proximity alerts.
"""

from collections import deque
import time


class TrackHistory:
    def __init__(self, max_len=15, proximity_threshold_m=1.5):
        self.history = {}
        self.max_len = max_len
        self.proximity_threshold_m = proximity_threshold_m

    def update(self, track_id, depth, timestamp=None):
        if timestamp is None:
            timestamp = time.time()
        if track_id not in self.history:
            self.history[track_id] = deque(maxlen=self.max_len)
        self.history[track_id].append((timestamp, depth))

    def get_speed(self, track_id):
        if track_id not in self.history or len(self.history[track_id]) < 2:
            return 0.0
        pts = list(self.history[track_id])
        t0, d0 = pts[0]
        t1, d1 = pts[-1]
        dt = t1 - t0
        if dt <= 0:
            return 0.0
        return (d1 - d0) / dt

    def is_approaching(self, track_id, speed_threshold=-0.1):
        return self.get_speed(track_id) < speed_threshold

    def is_too_close(self, depth):
        return depth is not None and depth < self.proximity_threshold_m

    def cleanup_stale(self, active_ids):
        stale = [tid for tid in self.history if tid not in active_ids]
        for tid in stale:
            del self.history[tid]

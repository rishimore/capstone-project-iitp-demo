"""In-process metrics and structured prediction logging for the API (Part E task 4).

Three metric types:
- counter: total predictions and total errors;
- gauge: share of the last 100 cancel-risk predictions that were flagged;
- distribution: request latencies in milliseconds (P50 / P95 / P99 on demand).

Every prediction writes one JSON line to logs/predictions.jsonl with timestamp, model version, endpoint,
prediction, a confidence value and latency. The raw request body, identifiers, personal data and keys are
never written: callers pass only those fields, and log_prediction() accepts nothing else.
"""
import json
import os
import threading
from collections import deque
from datetime import datetime, timezone

import numpy as np

LOG_PATH = os.environ.get("CAPSTONE_PRED_LOG", "logs/predictions.jsonl")
GAUGE_WINDOW = 100


class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        with self._lock:
            self.predictions_total = 0                     # counter
            self.errors_total = 0                          # counter
            self._flags = deque(maxlen=GAUGE_WINDOW)       # gauge source
            self._latencies_ms = []                        # distribution

    def record_prediction(self, latency_ms, flagged=None):
        with self._lock:
            self.predictions_total += 1
            self._latencies_ms.append(float(latency_ms))
            if flagged is not None:
                self._flags.append(bool(flagged))

    def record_error(self):
        with self._lock:
            self.errors_total += 1

    def flagged_share_last_100(self):
        with self._lock:
            return float(np.mean(self._flags)) if self._flags else 0.0

    def latency_percentiles(self, qs=(50, 95, 99)):
        with self._lock:
            lat = np.array(self._latencies_ms)
        if lat.size == 0:
            return {f"p{q}": None for q in qs}
        return {f"p{q}": float(np.percentile(lat, q)) for q in qs}

    def snapshot(self):
        out = {"predictions_total": self.predictions_total, "errors_total": self.errors_total,
               "cancel_flagged_share_last_100": self.flagged_share_last_100(),
               "latency_count": len(self._latencies_ms)}
        out.update({f"latency_{k}_ms": v for k, v in self.latency_percentiles().items()})
        return out


METRICS = Metrics()


def log_prediction(endpoint, model_version, prediction, confidence, latency_ms, path=None):
    """Append one JSON line. Only these six fields (plus a timestamp) are ever written."""
    path = path or LOG_PATH
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    rec = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
           "model_version": model_version, "endpoint": endpoint, "prediction": prediction,
           "confidence": confidence, "latency_ms": round(float(latency_ms), 3)}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec

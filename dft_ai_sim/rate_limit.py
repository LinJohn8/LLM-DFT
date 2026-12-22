"""Process-local provider request pacing."""
from __future__ import annotations

import threading
import time

_LOCK = threading.Lock()
_LAST_REQUEST = {}


def wait_for_rate_limit(key, requests_per_minute):
    if requests_per_minute is None:
        return
    interval = 60.0 / float(requests_per_minute)
    with _LOCK:
        now = time.monotonic()
        slot = max(now, _LAST_REQUEST.get(key, now - interval) + interval)
        _LAST_REQUEST[key] = slot
    if slot > now:
        time.sleep(slot - now)

"""Thread-safe in-memory sliding-window rate limiter for sensitive API endpoints."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from app.core.exceptions import RateLimitError

_LOCK = threading.Lock()
_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


def clear_rate_limit_buckets() -> None:
    """Clear stored rate-limit counters (useful in isolated tests)."""
    with _LOCK:
        _BUCKETS.clear()


def enforce_rate_limit(
    *,
    scope: str,
    identifier: str,
    max_requests: int,
    window_seconds: int = 60,
) -> None:
    """Record an attempt and raise RateLimitError (HTTP 429) if quota is exceeded."""
    if max_requests <= 0:
        return
    now = time.monotonic()
    cutoff = now - window_seconds
    key = f"{scope}:{identifier}"
    with _LOCK:
        bucket = _BUCKETS[key]
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= max_requests:
            raise RateLimitError(
                f"Too many requests for '{scope}'. Please retry in a minute."
            )
        bucket.append(now)

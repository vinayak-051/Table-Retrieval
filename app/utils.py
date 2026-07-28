"""
Shared utilities: logging setup, timing decorator, query-level LRU cache,
normalisation helpers, and text sanitisation.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import re
import time
from collections import OrderedDict
from threading import Lock
from typing import Any, Callable, TypeVar

from app.config import settings

F = TypeVar("F", bound=Callable[..., Any])


# ── Logging ────────────────────────────────────────────────────────────────────

def get_logger(name: str) -> logging.Logger:
    """Return a named logger configured to the global log level."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(settings.log_format))
        logger.addHandler(handler)
    logger.setLevel(settings.log_level.upper())
    return logger


# ── Timing decorator ───────────────────────────────────────────────────────────

def timeit(func: F) -> F:
    """Decorator that logs execution time in milliseconds."""
    logger = get_logger(func.__module__)

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.debug("%s completed in %.2f ms", func.__qualname__, elapsed_ms)
        return result

    return wrapper  # type: ignore[return-value]


# ── Thread-safe TTL LRU cache ──────────────────────────────────────────────────

class TTLCache:
    """
    Thread-safe, size-bounded cache with per-entry TTL expiry.
    Entries older than `ttl_seconds` are evicted on access.
    When `max_size` is reached the oldest entry is evicted (LRU).
    """

    def __init__(self, max_size: int = 512, ttl_seconds: int = 300) -> None:
        self._store: OrderedDict[str, tuple[Any, float]] = OrderedDict()
        self._max_size = max_size
        self._ttl = ttl_seconds
        self._lock = Lock()
        self._hits = 0
        self._misses = 0

    # ── public interface ───────────────────────────────────────────────────────

    def get(self, key: str) -> Any | None:
        with self._lock:
            if key not in self._store:
                self._misses += 1
                return None
            value, ts = self._store[key]
            if time.time() - ts > self._ttl:
                del self._store[key]
                self._misses += 1
                return None
            self._store.move_to_end(key)
            self._hits += 1
            return value

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (value, time.time())
            if len(self._store) > self._max_size:
                self._store.popitem(last=False)

    def invalidate(self, key: str) -> None:
        with self._lock:
            self._store.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    @property
    def stats(self) -> dict[str, int]:
        return {"hits": self._hits, "misses": self._misses, "size": len(self._store)}


def make_cache_key(query: str, top_k: int, bm25_w: float, emb_w: float) -> str:
    """Deterministic cache key from query + retrieval parameters."""
    raw = f"{query.strip().lower()}|{top_k}|{bm25_w:.4f}|{emb_w:.4f}"
    return hashlib.sha256(raw.encode()).hexdigest()


# ── Text utilities ─────────────────────────────────────────────────────────────

_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_NON_ALNUM = re.compile(r"[^a-z0-9\s]")
_MULTI_SPACE = re.compile(r"\s+")


def camel_to_tokens(text: str) -> str:
    """
    'orderItemId' → 'order item id'
    'tbl_ord_hdr' → 'tbl ord hdr'
    """
    text = _CAMEL_RE.sub(" ", text)
    return text.replace("_", " ").lower()


def clean_text(text: str) -> str:
    """Lowercase, remove punctuation, collapse whitespace."""
    text = camel_to_tokens(text)
    text = _NON_ALNUM.sub(" ", text)
    return _MULTI_SPACE.sub(" ", text).strip()


def tokenise(text: str) -> list[str]:
    """Split cleaned text into word tokens, filter length < 2."""
    return [t for t in clean_text(text).split() if len(t) >= 2]


# ── Score normalisation ────────────────────────────────────────────────────────

def min_max_normalise(scores: dict[str, float]) -> dict[str, float]:
    """Normalise a score dict to [0, 1] using min-max scaling."""
    if not scores:
        return {}
    values = list(scores.values())
    lo, hi = min(values), max(values)
    if hi == lo:
        return {k: 0.5 for k in scores}
    span = hi - lo
    return {k: (v - lo) / span for k, v in scores.items()}


def softmax_normalise(scores: dict[str, float], temperature: float = 1.0) -> dict[str, float]:
    """Softmax normalisation (alternative — preserves relative gaps better)."""
    import math
    if not scores:
        return {}
    vals = {k: v / temperature for k, v in scores.items()}
    max_v = max(vals.values())
    exps = {k: math.exp(v - max_v) for k, v in vals.items()}
    total = sum(exps.values())
    return {k: v / total for k, v in exps.items()}

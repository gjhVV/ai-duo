"""Date-scoped JSON disk cache and polite HTTP JSON client."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import threading
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable, Mapping

import requests


def iso_week_cache_date(cache_date: date | None = None) -> date:
    """Return the Monday date used as a stable cache bucket for an ISO week."""
    day = cache_date or date.today()
    return day - timedelta(days=day.weekday())


class JsonCache:
    """Store JSON responses beneath ``root/YYYY-MM-DD`` by namespace and key."""

    def __init__(self, root: str | Path = "data/cache") -> None:
        self.root = Path(root)

    def path_for(self, namespace: str, key: str, cache_date: date | None = None) -> Path:
        day = (cache_date or date.today()).isoformat()
        safe_namespace = "".join(char for char in namespace if char.isalnum() or char in "-_ ").strip()
        if not safe_namespace:
            raise ValueError("namespace must contain a safe filename character")
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.root / day / safe_namespace / f"{digest}.json"

    def get(self, namespace: str, key: str, cache_date: date | None = None) -> Any | None:
        path = self.path_for(namespace, key, cache_date)
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError):
            # Ignore a truncated cache entry and allow a fresh response to replace it.
            return None

    def set(self, namespace: str, key: str, value: Any, cache_date: date | None = None) -> None:
        path = self.path_for(namespace, key, cache_date)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{threading.get_ident()}.tmp")
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )
        temporary.replace(path)


class RateLimitedJsonClient:
    """GET JSON with date-scoped caching, request spacing, and bounded retries."""

    def __init__(
        self,
        cache: JsonCache | None = None,
        *,
        session: requests.Session | None = None,
        min_interval: float = 0.3,
        max_attempts: int = 3,
        retry_backoff: float = 0.5,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if min_interval < 0 or retry_backoff < 0:
            raise ValueError("request intervals and retry backoff must be non-negative")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.cache = cache or JsonCache()
        self.session = session or requests.Session()
        self.min_interval = min_interval
        self.max_attempts = max_attempts
        self.retry_backoff = retry_backoff
        self._sleep = sleeper
        self._last_request_at: float | None = None
        self._request_lock = threading.Lock()

    @staticmethod
    def _cache_key(url: str, params: Mapping[str, Any] | None) -> str:
        normalized = json.dumps(params or {}, sort_keys=True, ensure_ascii=False, default=str)
        return f"{url}?{normalized}"

    def get_json(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        namespace: str = "http",
        cache_key: str | None = None,
        cache_date: date | None = None,
    ) -> Any:
        key = cache_key or self._cache_key(url, params)
        cached = self.cache.get(namespace, key, cache_date)
        if cached is not None:
            return cached

        last_error: Exception | None = None
        for attempt in range(self.max_attempts):
            with self._request_lock:
                if self._last_request_at is not None:
                    remaining = self.min_interval - (time.monotonic() - self._last_request_at)
                    if remaining > 0:
                        self._sleep(remaining)
                self._last_request_at = time.monotonic()
                try:
                    response = self.session.get(url, params=params, timeout=20)
                    status_code = getattr(response, "status_code", 200)
                    if status_code == 429 or status_code >= 500:
                        raise requests.HTTPError(f"retryable HTTP status {status_code}")
                    response.raise_for_status()
                    payload = response.json()
                    self.cache.set(namespace, key, payload, cache_date)
                    return payload
                except (requests.RequestException, ValueError) as exc:
                    last_error = exc

            if attempt + 1 < self.max_attempts:
                self._sleep(self.retry_backoff * (2**attempt))

        raise RuntimeError(f"GET {url} failed after {self.max_attempts} attempts") from last_error

    def get_bytes(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        namespace: str = "http-bytes",
        cache_key: str | None = None,
        cache_date: date | None = None,
    ) -> bytes:
        """GET a binary response with the same cache, rate limit, and retries.

        Binary values are base64-encoded in the existing JSON cache so ZIP
        downloads such as OpenDART's corpCode.xml can be reused by date.
        """
        key = cache_key or self._cache_key(url, params)
        cached = self.cache.get(namespace, key, cache_date)
        if isinstance(cached, Mapping) and isinstance(cached.get("base64"), str):
            try:
                return base64.b64decode(cached["base64"], validate=True)
            except (ValueError, binascii.Error):
                pass

        last_error: Exception | None = None
        for attempt in range(self.max_attempts):
            with self._request_lock:
                if self._last_request_at is not None:
                    remaining = self.min_interval - (time.monotonic() - self._last_request_at)
                    if remaining > 0:
                        self._sleep(remaining)
                self._last_request_at = time.monotonic()
                try:
                    response = self.session.get(url, params=params, timeout=20)
                    status_code = getattr(response, "status_code", 200)
                    if status_code == 429 or status_code >= 500:
                        raise requests.HTTPError(f"retryable HTTP status {status_code}")
                    response.raise_for_status()
                    payload = bytes(response.content)
                    self.cache.set(
                        namespace,
                        key,
                        {"base64": base64.b64encode(payload).decode("ascii")},
                        cache_date,
                    )
                    return payload
                except (requests.RequestException, ValueError, TypeError, AttributeError) as exc:
                    last_error = exc
            if attempt + 1 < self.max_attempts:
                self._sleep(self.retry_backoff * (2**attempt))

        raise RuntimeError(f"GET {url} failed after {self.max_attempts} attempts") from last_error

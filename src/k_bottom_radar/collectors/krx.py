"""Thin, normalized wrappers around pykrx market data calls."""

from __future__ import annotations

from datetime import date, datetime
import math
import threading
import time
from typing import Any, Callable

from .cache import JsonCache


MARKETS = ("KOSPI", "KOSDAQ")


def _yyyymmdd(value: date | datetime | str) -> str:
    if isinstance(value, datetime):
        return value.strftime("%Y%m%d")
    if isinstance(value, date):
        return value.strftime("%Y%m%d")
    normalized = value.replace("-", "")
    if len(normalized) != 8 or not normalized.isdigit():
        raise ValueError("date must be a date object or YYYYMMDD/YYYY-MM-DD string")
    return normalized


def _records(frame: Any) -> list[tuple[str, dict[str, Any]]]:
    if frame is None or getattr(frame, "empty", False):
        return []
    result: list[tuple[str, dict[str, Any]]] = []
    for index, row in frame.iterrows():
        if hasattr(index, "strftime"):
            day = index.strftime("%Y-%m-%d")
        else:
            day = str(index)[:10]
        result.append((day, row.to_dict()))
    return result


def _number(row: dict[str, Any], *keys: str) -> float | int | None:
    for key in keys:
        value = row.get(key)
        if value is not None:
            try:
                number = float(value)
                if not math.isfinite(number):
                    return None
                return int(number) if number.is_integer() else number
            except (TypeError, ValueError):
                continue
    return None


class KRXCollector:
    """Collect ticker masters, OHLCV/capitalization, and investor flows via pykrx."""

    def __init__(
        self,
        stock_api: Any | None = None,
        *,
        cache: JsonCache | None = None,
        min_interval: float = 0.3,
        max_attempts: int = 3,
        retry_backoff: float = 0.5,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if stock_api is None:
            try:
                from pykrx import stock as stock_api  # type: ignore[no-redef]
            except ImportError as exc:
                raise RuntimeError("pykrx is required for KRX collection") from exc
        if min_interval < 0 or retry_backoff < 0 or max_attempts < 1:
            raise ValueError("invalid request interval or retry configuration")
        self.stock = stock_api
        self.cache = cache or JsonCache()
        self.min_interval = min_interval
        self.max_attempts = max_attempts
        self.retry_backoff = retry_backoff
        self._sleep = sleeper
        self._last_request_at: float | None = None
        self._request_lock = threading.Lock()

    def _call(self, function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        last_error: Exception | None = None
        for attempt in range(self.max_attempts):
            with self._request_lock:
                if self._last_request_at is not None:
                    remaining = self.min_interval - (time.monotonic() - self._last_request_at)
                    if remaining > 0:
                        self._sleep(remaining)
                self._last_request_at = time.monotonic()
                try:
                    return function(*args, **kwargs)
                except Exception as exc:  # pykrx raises several transport/data exception types.
                    last_error = exc
            if attempt + 1 < self.max_attempts:
                self._sleep(self.retry_backoff * (2**attempt))
        raise RuntimeError(f"pykrx call failed after {self.max_attempts} attempts") from last_error

    def get_market_master(self, market_date: date | datetime | str) -> list[dict[str, str]]:
        day = _yyyymmdd(market_date)
        cache_day = date(int(day[:4]), int(day[4:6]), int(day[6:8]))
        cached = self.cache.get("pykrx-master", day, cache_day)
        if cached is not None:
            return cached
        rows: list[dict[str, str]] = []
        for market in MARKETS:
            tickers = self._call(self.stock.get_market_ticker_list, date=day, market=market)
            for ticker in tickers:
                code = str(ticker).zfill(6)
                rows.append({"ticker": code, "name": self.stock.get_market_ticker_name(code), "market": market})
        self.cache.set("pykrx-master", day, rows, cache_day)
        return rows

    def get_daily_market_data(
        self, ticker: str, start_date: date | datetime | str, end_date: date | datetime | str
    ) -> list[dict[str, Any]]:
        start, end = _yyyymmdd(start_date), _yyyymmdd(end_date)
        code = str(ticker).zfill(6)
        cache_day = date(int(end[:4]), int(end[4:6]), int(end[6:8]))
        key = f"{code}:{start}:{end}"
        cached = self.cache.get("pykrx-daily", key, cache_day)
        if cached is not None:
            return cached
        prices = self._call(self.stock.get_market_ohlcv_by_date, start, end, code)
        caps = self._call(self.stock.get_market_cap_by_date, start, end, code)
        cap_by_day = {day: values for day, values in _records(caps)}
        results: list[dict[str, Any]] = []
        for day, values in _records(prices):
            cap_values = cap_by_day.get(day, {})
            row = {
                "date": day,
                "ticker": code,
                "open": _number(values, "시가", "Open"),
                "high": _number(values, "고가", "High"),
                "low": _number(values, "저가", "Low"),
                "close": _number(values, "종가", "Close"),
                "volume": _number(values, "거래량", "Volume"),
                "trading_value": _number(values, "거래대금", "TradingValue"),
                "market_cap": _number(cap_values, "시가총액", "MarketCap"),
                "listed_shares": _number(cap_values, "상장주식수", "ListedShares"),
            }
            results.append(row)
        self.cache.set("pykrx-daily", key, results, cache_day)
        return results

    def get_investor_trading_value(
        self, ticker: str, start_date: date | datetime | str, end_date: date | datetime | str
    ) -> list[dict[str, Any]]:
        start, end = _yyyymmdd(start_date), _yyyymmdd(end_date)
        code = str(ticker).zfill(6)
        cache_day = date(int(end[:4]), int(end[4:6]), int(end[6:8]))
        key = f"{code}:{start}:{end}"
        cached = self.cache.get("pykrx-investor", key, cache_day)
        if cached is not None:
            return cached
        frame = self._call(
            self.stock.get_market_trading_value_by_date, start, end, code, on="순매수"
        )
        rows = [
            {
                "date": day,
                "ticker": code,
                "individual": _number(values, "개인", "individual"),
                "foreign": _number(values, "외국인", "foreign"),
                "institutional": _number(values, "기관합계", "기관", "institutional"),
            }
            for day, values in _records(frame)
        ]
        self.cache.set("pykrx-investor", key, rows, cache_day)
        return rows

    def get_index_daily_market_data(
        self, market: str, start_date: date | datetime | str, end_date: date | datetime | str
    ) -> list[dict[str, Any]]:
        """Return daily index closes for the backtest benchmark.

        ``pykrx`` uses index codes ``1001`` and ``2001`` for KOSPI and KOSDAQ.
        Keeping this call on the collector reuses its request spacing, retries,
        and date-scoped cache just like per-stock data.
        """
        normalized_market = market.upper()
        index_code = {"KOSPI": "1001", "KOSDAQ": "2001"}.get(normalized_market)
        if index_code is None:
            raise ValueError("market must be KOSPI or KOSDAQ")
        start, end = _yyyymmdd(start_date), _yyyymmdd(end_date)
        cache_day = date(int(end[:4]), int(end[4:6]), int(end[6:8]))
        key = f"{index_code}:{start}:{end}"
        cached = self.cache.get("pykrx-index", key, cache_day)
        if cached is not None:
            return cached
        method = getattr(self.stock, "get_index_ohlcv_by_date", None)
        if method is None:
            return []
        frame = self._call(method, start, end, index_code)
        rows = [
            {"date": day, "close": _number(values, "종가", "Close")}
            for day, values in _records(frame)
        ]
        self.cache.set("pykrx-index", key, rows, cache_day)
        return rows

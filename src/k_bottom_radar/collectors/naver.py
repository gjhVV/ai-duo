"""Naver mobile stock API client with tolerant field normalization."""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Iterable, Mapping

from .cache import JsonCache, RateLimitedJsonClient


DEFAULT_BASE_URL = "https://m.stock.naver.com/api"


def _key(value: Any) -> str:
    return re.sub(r"[^a-z0-9가-힣]", "", str(value).lower())


def _walk(value: Any) -> Iterable[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        yield value
        for nested in value.values():
            yield from _walk(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _walk(nested)


def _find(value: Any, aliases: tuple[str, ...]) -> Any | None:
    wanted = {_key(alias) for alias in aliases}
    for mapping in _walk(value):
        for key, item in mapping.items():
            if _key(key) in wanted:
                if isinstance(item, Mapping):
                    for child_key in ("value", "text", "rawValue", "displayValue"):
                        if child_key in item:
                            return item[child_key]
                return item
        # Naver integration responses often encode metrics as {code, value} rows.
        label = next(
            (mapping[k] for k in ("code", "key", "name", "title", "label") if k in mapping),
            None,
        )
        if label is not None and _key(label) in wanted:
            for value_key in ("value", "text", "rawValue", "displayValue"):
                if value_key in mapping:
                    return mapping[value_key]
    return None


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("%", "")
    if not text or text in {"-", "N/A", "—", "없음"}:
        return None
    # Naver may render market-cap values in Korean large-number units.
    if "조" in text or "억" in text:
        total = 0.0
        trillion = re.search(r"(-?\d+(?:\.\d+)?)\s*조", text)
        eok = re.search(r"(-?\d+(?:\.\d+)?)\s*억", text)
        if trillion:
            total += float(trillion.group(1)) * 10_000
        if eok:
            total += float(eok.group(1))
        if total:
            return total
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else None


def _stock_rows(payload: Any) -> list[Mapping[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, Mapping)]
    for mapping in _walk(payload):
        for key in ("stocks", "items", "stockList", "resultList"):
            rows = mapping.get(key)
            if isinstance(rows, list):
                return [item for item in rows if isinstance(item, Mapping)]
    return []


class NaverCollector:
    """Collect Naver listing pages and normalize per-stock profile metrics."""

    def __init__(
        self,
        client: RateLimitedJsonClient | None = None,
        *,
        base_url: str = DEFAULT_BASE_URL,
        cache: JsonCache | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.client = client or RateLimitedJsonClient(cache=cache)

    def get_market_stocks(
        self,
        market: str,
        *,
        page_size: int = 100,
        cache_date: date | None = None,
        max_pages: int = 1000,
    ) -> list[dict[str, Any]]:
        market = market.upper()
        if market not in {"KOSPI", "KOSDAQ"}:
            raise ValueError("market must be KOSPI or KOSDAQ")
        if page_size < 1 or max_pages < 1:
            raise ValueError("page_size and max_pages must be positive")

        normalized: list[dict[str, Any]] = []
        total_count: int | None = None
        for page in range(1, max_pages + 1):
            params = {"page": page, "pageSize": page_size}
            payload = self.client.get_json(
                f"{self.base_url}/stocks/marketValue/{market}",
                params=params,
                namespace="naver-market",
                cache_date=cache_date,
            )
            rows = _stock_rows(payload)
            if not rows:
                break
            if total_count is None:
                count = _find(payload, ("totalCount", "total_count", "totalItems"))
                count_number = _number(count)
                total_count = int(count_number) if count_number is not None else None
            for row in rows:
                ticker = _find(row, ("itemCode", "stockCode", "code", "ticker"))
                name = _find(row, ("stockName", "itemName", "name"))
                if ticker is None or name is None:
                    continue
                normalized.append(
                    {
                        "ticker": str(ticker).zfill(6),
                        "name": str(name),
                        "market": market,
                        "sector": _find(row, ("industryName", "sectorName", "industry", "sector")),
                        "current_price": _number(_find(row, ("closePrice", "currentPrice", "close"))),
                        "market_cap": _number(_find(row, ("marketValue", "marketCap"))),
                        "change_1d_pct": _number(
                            _find(row, ("fluctuationsRatio", "changeRate", "change1dPct"))
                        ),
                    }
                )
            if len(rows) < page_size or (total_count is not None and page * page_size >= total_count):
                break
        return normalized

    def get_stock_profile(self, ticker: str, *, cache_date: date | None = None) -> dict[str, Any]:
        code = str(ticker).zfill(6)
        payload = self.client.get_json(
            f"{self.base_url}/stock/{code}/integration",
            namespace="naver-stock",
            cache_date=cache_date,
        )
        return {
            "ticker": code,
            "name": _find(payload, ("stockName", "itemName", "name")),
            "sector": _find(payload, ("industryName", "sectorName", "industry", "sector")),
            "week52_high": _number(
                _find(payload, ("highPriceOf52Weeks", "high52Week", "52주 최고가", "52주 최고"))
            ),
            "week52_low": _number(
                _find(payload, ("lowPriceOf52Weeks", "low52Week", "52주 최저가", "52주 최저"))
            ),
            "per": _number(_find(payload, ("per", "PER", "주가수익비율"))),
            "pbr": _number(_find(payload, ("pbr", "PBR", "주가순자산비율"))),
            "roe_pct": _number(_find(payload, ("roe", "ROE", "자기자본이익률"))),
            "debt_ratio_pct": _number(
                _find(payload, ("debtRatio", "debtRatioPct", "부채비율"))
            ),
            "op_margin_pct": _number(
                _find(payload, ("operatingProfitMargin", "opMargin", "영업이익률"))
            ),
        }

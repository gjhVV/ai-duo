"""Naver mobile stock API client with tolerant field normalization."""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any, Iterable, Mapping, Sequence

import requests

from .cache import JsonCache, RateLimitedJsonClient


DEFAULT_BASE_URL = "https://m.stock.naver.com/api"
DEFAULT_CHART_BASE_URL = "https://api.stock.naver.com/chart/domestic"
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
WON_PER_EOK = 100_000_000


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


def _as_date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if len(text) >= 8 and text[:8].isdigit():
        return date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    return date.fromisoformat(text.replace(".", "-")[:10])


def _date_from_row(value: Any) -> date | None:
    if value is None:
        return None
    try:
        return _as_date(value)
    except (TypeError, ValueError):
        return None


def _direct_value(row: Mapping[str, Any], aliases: tuple[str, ...]) -> Any | None:
    wanted = {_key(alias) for alias in aliases}
    for key, value in row.items():
        if _key(key) in wanted:
            if isinstance(value, Mapping):
                for child_key in ("value", "text", "rawValue", "displayValue"):
                    if child_key in value:
                        return value[child_key]
            return value
    return None


def _dated_rows(payload: Any, date_aliases: tuple[str, ...]) -> list[Mapping[str, Any]]:
    rows: list[Mapping[str, Any]] = []
    seen: set[int] = set()
    for mapping in _walk(payload):
        marker = id(mapping)
        if marker in seen or _date_from_row(_direct_value(mapping, date_aliases)) is None:
            continue
        seen.add(marker)
        rows.append(mapping)
    return rows


def _market_cap_won(value: Any) -> float | None:
    amount = _number(value)
    if amount is None:
        return None
    text = str(value)
    if "조" in text or "억" in text:
        return amount * WON_PER_EOK
    # Naver's list API uses 억 for compact numeric values and won on some feeds.
    return amount if abs(amount) >= WON_PER_EOK else amount * WON_PER_EOK


def _money_amount_won(value: Any) -> float | None:
    amount = _number(value)
    if amount is None:
        return None
    text = str(value)
    return amount * WON_PER_EOK if "조" in text or "억" in text else amount


def _investor_net_won(row: Mapping[str, Any], kind: str, close: float) -> float:
    names = {
        "foreign": ("foreign", "foreigner", "외국인"),
        "institutional": ("institutional", "institution", "기관"),
        "individual": ("individual", "retail", "개인"),
    }[kind]
    direct_aliases: list[str] = []
    quantity_aliases: list[str] = []
    buy_aliases: list[str] = []
    sell_aliases: list[str] = []
    for name in names:
        direct_aliases.extend(
            (
                f"{name}NetBuyAmount", f"{name}NetBuyValue", f"{name}NetPurchaseAmount",
                f"{name}NetPurchaseValue", f"{name}NetAmount", f"{name}순매수금액", f"{name}순매수대금",
            )
        )
        quantity_aliases.extend(
            (
                f"{name}NetBuyQuantity", f"{name}NetBuyVolume", f"{name}NetBuy",
                f"{name}NetPurchaseQuantity", f"{name}NetPurchaseVolume", f"{name}NetPurchase",
                f"{name}순매수수량", f"{name}순매수량", f"{name}순매수",
            )
        )
        buy_aliases.extend((f"{name}BuyVolume", f"{name}BuyQuantity", f"{name}Buy", f"{name}매수수량", f"{name}매수"))
        sell_aliases.extend((f"{name}SellVolume", f"{name}SellQuantity", f"{name}Sell", f"{name}매도수량", f"{name}매도"))
    direct = _direct_value(row, tuple(direct_aliases))
    if direct is not None:
        return _money_amount_won(direct) or 0.0
    quantity = _direct_value(row, tuple(quantity_aliases))
    parsed_quantity = _number(quantity)
    if parsed_quantity is not None:
        return parsed_quantity * close
    buy = _number(_direct_value(row, tuple(buy_aliases)))
    sell = _number(_direct_value(row, tuple(sell_aliases)))
    if buy is not None or sell is not None:
        return ((buy or 0.0) - (sell or 0.0)) * close
    return 0.0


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
        chart_base_url: str = DEFAULT_CHART_BASE_URL,
        cache: JsonCache | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.chart_base_url = chart_base_url.rstrip("/")
        self.cache = cache or getattr(client, "cache", None) or JsonCache()
        if client is None:
            session = requests.Session()
            session.headers.update(
                {
                    "User-Agent": DEFAULT_USER_AGENT,
                    "Accept": "application/json, text/plain, */*",
                    "Referer": "https://m.stock.naver.com/",
                }
            )
            self.client = RateLimitedJsonClient(cache=self.cache, session=session)
        else:
            self.client = client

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
                        "market_cap": _market_cap_won(_find(row, ("marketValue", "marketCap", "market_cap", "시가총액"))),
                        "change_1d_pct": _number(
                            _find(row, ("fluctuationsRatio", "changeRate", "change1dPct"))
                        ),
                    }
                )
            if len(rows) < page_size or (total_count is not None and page * page_size >= total_count):
                break
        return normalized

    def get_market_master(
        self,
        market_date: date | datetime | str,
        markets: Iterable[str] = ("KOSPI", "KOSDAQ"),
    ) -> list[dict[str, Any]]:
        """Return Naver listings in the common KRX master row shape.

        Market capitalization is normalized to raw won; the shared pipeline
        converts it to 억 for screening just as it does for KRX responses.
        """
        cache_day = _as_date(market_date)
        rows: list[dict[str, Any]] = []
        selected_markets = (markets,) if isinstance(markets, str) else markets
        for market_value in selected_markets:
            market = str(market_value).upper()
            for stock in self.get_market_stocks(market, cache_date=cache_day):
                cap = _market_cap_won(stock.get("market_cap"))
                rows.append(
                    {
                        "ticker": str(stock["ticker"]).zfill(6),
                        "name": str(stock["name"]),
                        "market": market,
                        "market_cap": cap,
                        "sector": stock.get("sector"),
                        "change_1d_pct": stock.get("change_1d_pct"),
                    }
                )
        return rows

    def get_daily_market_data(
        self,
        ticker: str,
        start_date: date | datetime | str,
        end_date: date | datetime | str,
    ) -> list[dict[str, Any]]:
        """Fetch and normalize Naver daily OHLCV for one stock."""
        start_day, end_day = _as_date(start_date), _as_date(end_date)
        code = str(ticker).zfill(6)
        payload = self.client.get_json(
            f"{self.chart_base_url}/item/{code}/day",
            params={
                "startDateTime": start_day.strftime("%Y%m%d") + "0000",
                "endDateTime": end_day.strftime("%Y%m%d") + "0000",
            },
            namespace="naver-daily",
            cache_date=end_day,
        )
        rows: list[dict[str, Any]] = []
        for raw in _dated_rows(payload, ("localDate", "date", "businessDay", "tradingDate")):
            day = _date_from_row(_direct_value(raw, ("localDate", "date", "businessDay", "tradingDate")))
            close = _number(_direct_value(raw, ("closePrice", "close", "종가")))
            if day is None or close is None or close <= 0 or not start_day <= day <= end_day:
                continue
            volume = _number(
                _direct_value(
                    raw,
                    ("accumulatedTradingVolume", "tradingVolume", "volume", "거래량"),
                )
            ) or 0.0
            opening = _number(_direct_value(raw, ("openPrice", "open", "시가"))) or close
            high = _number(_direct_value(raw, ("highPrice", "high", "고가"))) or close
            low = _number(_direct_value(raw, ("lowPrice", "low", "저가"))) or close
            trading_value = _money_amount_won(
                _direct_value(
                    raw,
                    ("accumulatedTradingValue", "tradingValue", "trading_value", "거래대금"),
                )
            )
            market_cap = _market_cap_won(
                _direct_value(raw, ("marketValue", "marketCap", "market_cap", "시가총액"))
            )
            rows.append(
                {
                    "date": day.isoformat(),
                    "ticker": code,
                    "open": int(round(opening)),
                    "high": int(round(high)),
                    "low": int(round(low)),
                    "close": int(round(close)),
                    "volume": int(round(volume)),
                    "trading_value": int(round(trading_value if trading_value is not None else close * volume)),
                    "market_cap": market_cap,
                }
            )
        rows.sort(key=lambda row: row["date"])
        if rows and any(row["market_cap"] is None for row in rows):
            profile = self.get_stock_profile(code, cache_date=end_day)
            profile_cap = profile.get("market_cap")
            if profile_cap is not None:
                for row in rows:
                    if row["market_cap"] is None:
                        row["market_cap"] = profile_cap
        return rows

    def get_investor_trading_value(
        self,
        ticker: str,
        start_date: date | datetime | str,
        end_date: date | datetime | str,
        *,
        page_size: int = 60,
        max_pages: int = 100,
    ) -> list[dict[str, Any]]:
        """Fetch Naver investor trend and estimate net-buy value in won.

        Explicit net-buy amount fields are used directly. Share-quantity fields
        are multiplied by that day's close price to estimate KRW value.
        """
        start_day, end_day = _as_date(start_date), _as_date(end_date)
        if page_size < 1 or max_pages < 1:
            raise ValueError("page_size and max_pages must be positive")
        code = str(ticker).zfill(6)
        rows: list[dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            payload = self.client.get_json(
                f"{self.base_url}/stock/{code}/trend",
                params={"pageSize": page_size, "page": page},
                namespace="naver-investor",
                cache_date=end_day,
            )
            page_rows = _dated_rows(payload, ("localDate", "date", "businessDay", "tradingDate"))
            parsed_days = [
                _date_from_row(_direct_value(row, ("localDate", "date", "businessDay", "tradingDate")))
                for row in page_rows
            ]
            page_rows_with_dates = [
                (row, day) for row, day in zip(page_rows, parsed_days) if day is not None
            ]
            if not page_rows_with_dates:
                break
            for raw, day in page_rows_with_dates:
                if not start_day <= day <= end_day:
                    continue
                close = _number(_direct_value(raw, ("closePrice", "close", "종가")))
                if close is None or close <= 0:
                    continue
                rows.append(
                    {
                        "date": day.isoformat(),
                        "ticker": code,
                        "foreign": _investor_net_won(raw, "foreign", close),
                        "institutional": _investor_net_won(raw, "institutional", close),
                        "individual": _investor_net_won(raw, "individual", close),
                    }
                )
            oldest_page_date = min(day for _, day in page_rows_with_dates)
            if len(page_rows) < page_size or oldest_page_date <= start_day:
                break
        rows.sort(key=lambda row: row["date"])
        return list({row["date"]: row for row in rows}.values())

    def get_index_daily_market_data(
        self,
        market: str,
        start_date: date | datetime | str,
        end_date: date | datetime | str,
    ) -> list[dict[str, Any]]:
        """Fetch Naver KOSPI or KOSDAQ daily index closes for benchmarks."""
        normalized_market = market.upper()
        if normalized_market not in {"KOSPI", "KOSDAQ"}:
            raise ValueError("market must be KOSPI or KOSDAQ")
        start_day, end_day = _as_date(start_date), _as_date(end_date)
        payload = self.client.get_json(
            f"{self.chart_base_url}/index/{normalized_market}/day",
            params={
                "startDateTime": start_day.strftime("%Y%m%d") + "0000",
                "endDateTime": end_day.strftime("%Y%m%d") + "0000",
            },
            namespace="naver-index",
            cache_date=end_day,
        )
        rows: list[dict[str, Any]] = []
        for raw in _dated_rows(payload, ("localDate", "date", "businessDay", "tradingDate")):
            day = _date_from_row(_direct_value(raw, ("localDate", "date", "businessDay", "tradingDate")))
            close = _number(_direct_value(raw, ("closePrice", "close", "종가", "indexValue")))
            if day is not None and close is not None and close > 0 and start_day <= day <= end_day:
                rows.append({"date": day.isoformat(), "close": close})
        rows.sort(key=lambda row: row["date"])
        return list({row["date"]: row for row in rows}.values())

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
            "market_cap": _market_cap_won(
                _find(payload, ("marketValue", "marketCap", "시가총액"))
            ),
        }

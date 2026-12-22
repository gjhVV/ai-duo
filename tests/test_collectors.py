"""Network-free tests for cache, KRX adapters, and Naver response parsing."""

from datetime import date
from typing import Any

import pandas as pd
import pytest
import requests

from k_bottom_radar.collectors.cache import JsonCache, RateLimitedJsonClient
from k_bottom_radar.collectors.krx import KRXCollector
from k_bottom_radar.collectors.naver import NaverCollector


class FakeResponse:
    def __init__(self, payload: Any, status_code: int = 200) -> None:
        self.payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self.payload


class FakeSession:
    def __init__(self, responses: list[FakeResponse | Exception]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    def get(self, url: str, *, params: Any = None, timeout: int = 20) -> FakeResponse:
        self.calls.append((url, params))
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class FakeStockApi:
    def __init__(self) -> None:
        self.calls: dict[str, int] = {}

    def _record(self, name: str) -> None:
        self.calls[name] = self.calls.get(name, 0) + 1

    def get_market_ticker_list(self, *, date: str, market: str) -> list[str]:
        self._record(f"tickers:{market}")
        return {"KOSPI": ["005930"], "KOSDAQ": ["035720"]}[market]

    def get_market_ticker_name(self, ticker: str) -> str:
        return {"005930": "삼성전자", "035720": "카카오"}[ticker]

    def get_market_ohlcv_by_date(self, start: str, end: str, ticker: str) -> pd.DataFrame:
        self._record("ohlcv")
        return pd.DataFrame(
            [{"시가": 100, "고가": 120, "저가": 95, "종가": 115, "거래량": 1000, "거래대금": 112000}],
            index=pd.to_datetime(["2026-12-22"]),
        )

    def get_market_cap_by_date(self, start: str, end: str, ticker: str) -> pd.DataFrame:
        self._record("market_cap")
        return pd.DataFrame(
            [{"시가총액": 1000000, "상장주식수": 100000}], index=pd.to_datetime(["2026-12-22"])
        )

    def get_market_trading_value_by_date(
        self, start: str, end: str, ticker: str, *, on: str
    ) -> pd.DataFrame:
        self._record("investor")
        return pd.DataFrame(
            [{"개인": -100, "외국인": 60, "기관합계": 40}], index=pd.to_datetime(["2026-12-22"])
        )


def test_json_cache_is_date_scoped(tmp_path) -> None:
    cache = JsonCache(tmp_path / "cache")
    cache.set("naver", "ticker:005930", {"price": 100}, date(2026, 12, 22))

    assert cache.get("naver", "ticker:005930", date(2026, 12, 22)) == {"price": 100}
    assert cache.get("naver", "ticker:005930", date(2026, 12, 23)) is None


def test_http_client_retries_then_caches_success(tmp_path) -> None:
    session = FakeSession([FakeResponse({}, 503), FakeResponse({"ok": True})])
    sleeps: list[float] = []
    client = RateLimitedJsonClient(
        JsonCache(tmp_path), session=session, min_interval=0, max_attempts=2,
        retry_backoff=0.25, sleeper=sleeps.append,
    )

    assert client.get_json("https://example.test/data", namespace="test") == {"ok": True}
    assert client.get_json("https://example.test/data", namespace="test") == {"ok": True}
    assert len(session.calls) == 2
    assert sleeps == [0.25]


def test_http_client_raises_after_retry_budget(tmp_path) -> None:
    session = FakeSession([requests.ConnectionError("offline"), requests.ConnectionError("offline")])
    client = RateLimitedJsonClient(
        JsonCache(tmp_path), session=session, min_interval=0, max_attempts=2,
        retry_backoff=0, sleeper=lambda _: None,
    )

    with pytest.raises(RuntimeError, match="failed after 2 attempts"):
        client.get_json("https://example.test/data")
    assert len(session.calls) == 2


def test_krx_collector_normalizes_market_and_daily_data(tmp_path) -> None:
    stock_api = FakeStockApi()
    collector = KRXCollector(
        stock_api, cache=JsonCache(tmp_path), min_interval=0, sleeper=lambda _: None
    )

    master = collector.get_market_master("2026-12-22")
    assert collector.get_market_master("2026-12-22") == master
    assert master == [
        {"ticker": "005930", "name": "삼성전자", "market": "KOSPI"},
        {"ticker": "035720", "name": "카카오", "market": "KOSDAQ"},
    ]
    daily = collector.get_daily_market_data("5930", "2026-12-22", "20261222")
    assert collector.get_daily_market_data("5930", "2026-12-22", "20261222") == daily
    assert daily == [
        {
            "date": "2026-12-22", "ticker": "005930", "open": 100, "high": 120,
            "low": 95, "close": 115, "volume": 1000, "trading_value": 112000,
            "market_cap": 1000000, "listed_shares": 100000,
        }
    ]
    flow = collector.get_investor_trading_value("005930", "20261222", "20261222")
    assert collector.get_investor_trading_value("005930", "20261222", "20261222") == flow
    assert flow[0]["foreign"] == 60
    assert flow[0]["institutional"] == 40
    assert stock_api.calls == {
        "tickers:KOSPI": 1, "tickers:KOSDAQ": 1,
        "ohlcv": 1, "market_cap": 1, "investor": 1,
    }


def test_naver_market_list_paginates_and_normalizes() -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.calls = []

        def get_json(self, url: str, *, params: dict[str, Any], **kwargs: Any) -> Any:
            self.calls.append((url, params))
            if params["page"] == 1:
                return {
                    "totalCount": 3,
                    "stocks": [
                        {"itemCode": "005930", "stockName": "삼성전자", "closePrice": "70,000", "fluctuationsRatio": "1.2", "industryName": "반도체"},
                        {"itemCode": "000660", "stockName": "SK하이닉스", "closePrice": "200,000", "fluctuationsRatio": "-0.5"},
                    ],
                }
            return {"stocks": [{"itemCode": "035720", "stockName": "카카오", "closePrice": "40,000"}]}

    client = FakeClient()
    collector = NaverCollector(client=client, base_url="https://naver.test/api")

    stocks = collector.get_market_stocks("KOSPI", page_size=2)

    assert [stock["ticker"] for stock in stocks] == ["005930", "000660", "035720"]
    assert stocks[0]["current_price"] == 70000
    assert stocks[0]["change_1d_pct"] == 1.2
    assert stocks[0]["sector"] == "반도체"
    assert len(client.calls) == 2


def test_naver_profile_parses_metric_rows() -> None:
    class FakeClient:
        def get_json(self, url: str, **kwargs: Any) -> Any:
            return {
                "stockInfo": {"stockName": "샘플", "industryName": "반도체"},
                "totalInfos": [
                    {"code": "highPriceOf52Weeks", "value": "85,000"},
                    {"code": "lowPriceOf52Weeks", "value": "50,000"},
                    {"code": "per", "value": "12.4"},
                    {"code": "pbr", "value": "1.8"},
                    {"code": "roe", "value": "14.2%"},
                    {"code": "debtRatio", "value": "110.0%"},
                    {"code": "operatingProfitMargin", "value": "18.5%"},
                ],
            }

    profile = NaverCollector(client=FakeClient()).get_stock_profile("5930")

    assert profile == {
        "ticker": "005930", "name": "샘플", "sector": "반도체", "week52_high": 85000.0,
        "week52_low": 50000.0, "per": 12.4, "pbr": 1.8, "roe_pct": 14.2,
        "debt_ratio_pct": 110.0, "op_margin_pct": 18.5,
    }

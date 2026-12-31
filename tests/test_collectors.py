"""Network-free tests for cache, KRX adapters, and Naver response parsing."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import threading
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import requests

import k_bottom_radar.collectors.cache as cache_module
from k_bottom_radar.collectors.cache import JsonCache, RateLimitedJsonClient, iso_week_cache_date
from k_bottom_radar.collectors.krx import KRXCollector
from k_bottom_radar.collectors.naver import (
    DEFAULT_USER_AGENT,
    NaverCollector,
    _industry_map_with_wics_fallback,
)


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


def test_wics_fallback_maps_additional_all_stocks_codes() -> None:
    expected = {
        "269": "디스플레이장비와부품",
        "272": "화학",
        "274": "섬유,의류,신발,호화품",
        "279": "건설",
        "281": "건강관리장비와용품",
        "288": "건강관리기술",
        "292": "핸드셋",
        "294": "통신장비",
        "313": "석유와가스",
        "324": "상업서비스와공급품",
        "329": "상업서비스와공급품",
        "334": "무역회사와판매업체",
    }
    mapping = _industry_map_with_wics_fallback({})
    for code, name in expected.items():
        assert mapping[code] == name
        assert mapping[code.zfill(4)] == name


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


def test_json_cache_can_share_entries_across_one_iso_week(tmp_path) -> None:
    cache = JsonCache(tmp_path / "cache")
    tuesday = date(2026, 12, 22)
    thursday = date(2026, 12, 24)
    cache.set("static", "industry-map", {"001": "반도체"}, iso_week_cache_date(tuesday))

    assert iso_week_cache_date(tuesday) == iso_week_cache_date(thursday) == date(2026, 12, 21)
    assert cache.get("static", "industry-map", iso_week_cache_date(thursday)) == {"001": "반도체"}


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


@pytest.mark.parametrize("method", ["get_json", "get_bytes"])
def test_http_client_runs_requests_in_parallel_while_spacing_their_start(
    tmp_path, monkeypatch, method
) -> None:
    together = threading.Barrier(4, timeout=5)

    class BlockingSession:
        def get(self, url: str, **kwargs: Any) -> Any:
            together.wait()  # Breaks unless all four requests are in flight at once.
            response = FakeResponse({"url": url})
            response.content = url.encode()
            return response

    sleeps: list[float] = []
    monkeypatch.setattr(cache_module, "time", SimpleNamespace(monotonic=lambda: 100.0))
    client = RateLimitedJsonClient(
        JsonCache(tmp_path), session=BlockingSession(), min_interval=0.25, max_attempts=1,
        sleeper=sleeps.append,
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(getattr(client, method), [f"https://example.test/{i}" for i in range(4)]))

    assert len(results) == 4
    assert sorted(sleeps) == [0.25, 0.5, 0.75]


def test_default_http_sessions_keep_enough_pooled_connections(tmp_path) -> None:
    cache = JsonCache(tmp_path)
    for client in (RateLimitedJsonClient(cache), NaverCollector(cache=cache).client):
        assert client.session.get_adapter("https://m.stock.naver.com")._pool_maxsize == 32


def test_naver_profile_can_skip_the_annual_finance_request(tmp_path) -> None:
    session = FakeSession([FakeResponse({"stockName": "테스트", "industryCode": "278"})])
    collector = NaverCollector(
        client=RateLimitedJsonClient(JsonCache(tmp_path), session=session, min_interval=0)
    )
    profile = collector.get_stock_profile("000001", include_finance=False)

    assert [url for url, _ in session.calls] == ["https://m.stock.naver.com/api/stock/000001/integration"]
    assert profile["name"] == "테스트"
    assert profile["op_margin_pct"] is None


def test_naver_investor_flow_can_start_from_a_past_business_day(tmp_path) -> None:
    session = FakeSession([FakeResponse([
        {"bizdate": "20240131", "closePrice": "100", "foreignerPureBuyQuant": "5"},
        {"bizdate": "20240130", "closePrice": "100", "foreignerPureBuyQuant": "3"},
    ])])
    collector = NaverCollector(
        client=RateLimitedJsonClient(JsonCache(tmp_path), session=session, min_interval=0)
    )
    rows = collector.get_investor_trading_value(
        "000001", "2024-01-30", "2026-12-22", bizdate=date(2024, 1, 31), max_pages=2
    )

    assert [params for _, params in session.calls] == [{"pageSize": 60, "page": 1, "bizdate": "20240131"}]
    assert [row["date"] for row in rows] == ["2024-01-30", "2024-01-31"]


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
        "debt_ratio_pct": 110.0, "op_margin_pct": 18.5, "market_cap": None,
        "earnings_turnaround": False, "yoy_op_profit_growth_pct": None,
        "consecutive_operating_loss_years": 0, "industry_code": None,
    }


def test_naver_profile_parses_actual_finance_annual_response() -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def get_json(self, url: str, **kwargs: Any) -> Any:
            self.calls.append(url)
            if url.endswith("/finance/annual"):
                return {
                    "code": "005930",
                    "financeInfo": {
                        "trTitleList": [
                            {"title": "2022.12"}, {"title": "2023.12"},
                            {"title": "2024.12"}, {"title": "2025.12(E)"},
                        ],
                        "rowList": [
                            {"title": "부채비율", "dataList": ["180.2", "140.0", "101.5", "90.0"]},
                            {"title": "ROE", "dataList": ["5.2", "9.0", "13.3", "15.0"]},
                            {"title": "영업이익률", "dataList": ["4.1", "6.0", "9.4", "10.0"]},
                            {"title": "영업이익", "dataList": ["-100", "-50", "+100", "+120"]},
                        ],
                    },
                }
            return {
                "stockInfo": {"stockName": "삼성전자"},
                "industryCompareInfo": {"industryName": "반도체"},
                "totalInfos": [
                    {"code": "highPriceOf52Weeks", "value": "85,000"},
                    {"code": "lowPriceOf52Weeks", "value": "50,000"},
                    {"code": "per", "value": "12.4"},
                    {"code": "pbr", "value": "1.8"},
                    {"code": "marketValue", "value": "420조"},
                ],
            }

    client = FakeClient()
    profile = NaverCollector(client=client).get_stock_profile("5930")

    assert profile["sector"] == "반도체"
    assert profile["debt_ratio_pct"] == 101.5
    assert profile["roe_pct"] == 13.3
    assert profile["op_margin_pct"] == 9.4
    assert profile["earnings_turnaround"] is True
    assert profile["yoy_op_profit_growth_pct"] == 300.0
    assert profile["consecutive_operating_loss_years"] == 0
    assert profile["market_cap"] == 420_000_000_000_000.0
    assert client.calls == [
        "https://m.stock.naver.com/api/stock/005930/integration",
        "https://m.stock.naver.com/api/stock/005930/finance/annual",
    ]


def test_naver_profile_counts_recent_consecutive_operating_losses() -> None:
    class FakeClient:
        def get_json(self, url: str, **kwargs: Any) -> Any:
            if url.endswith("/finance/annual"):
                return {
                    "financeInfo": {
                        "trTitleList": ["2022.12", "2023.12", "2024.12", "2025.12(E)"],
                        "rowList": [{
                            "title": "영업이익",
                            "values": [{"value": "-1,000"}, {"value": "-500"}, {"value": "-200"}, {"value": "80"}],
                        }],
                    }
                }
            return {"stockInfo": {"stockName": "적자기업"}}

    profile = NaverCollector(client=FakeClient()).get_stock_profile("000001")

    assert profile["consecutive_operating_loss_years"] == 3
    assert profile["earnings_turnaround"] is False


def test_naver_profile_keeps_integration_values_when_annual_finance_fails() -> None:
    class FakeClient:
        def get_json(self, url: str, **kwargs: Any) -> Any:
            if url.endswith("/finance/annual"):
                raise RuntimeError("annual statements temporarily unavailable")
            return {
                "stockInfo": {"stockName": "샘플", "industryName": "전자"},
                "totalInfos": [
                    {"code": "debtRatio", "value": "120%"},
                    {"code": "roe", "value": "8.5%"},
                    {"code": "operatingProfitMargin", "value": "6.2%"},
                ],
            }

    profile = NaverCollector(client=FakeClient()).get_stock_profile("005930")

    assert profile["sector"] == "전자"
    assert profile["debt_ratio_pct"] == 120.0
    assert profile["roe_pct"] == 8.5
    assert profile["op_margin_pct"] == 6.2


def test_naver_quarter_finance_parses_confirmed_margin_change_and_turnaround() -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []

        def get_json(self, url: str, **kwargs: Any) -> Any:
            self.calls.append((url, kwargs))
            assert url.endswith("/stock/005930/finance/quarter")
            return {
                "financeInfo": {
                    "trTitleList": [
                        {"title": "2025 Q3", "key": "2025Q3"},
                        {"title": "2025 Q4", "key": "2025Q4"},
                        {"title": "2026 Q1", "key": "2026Q1", "isConsensus": "Y"},
                    ],
                    "rowList": [
                        {
                            "title": "영업이익률",
                            "columns": {
                                "2025Q3": {"value": "2.0"},
                                "2025Q4": {"value": "6.0"},
                                "2026Q1": {"value": "20.0"},
                            },
                        },
                        {
                            "title": "영업이익",
                            "columns": {
                                "2025Q3": {"value": "-100"},
                                "2025Q4": {"value": "50"},
                                "2026Q1": {"value": "999"},
                            },
                        },
                        {
                            "title": "매출액",
                            "columns": {
                                "2025Q3": {"value": "1000"},
                                "2025Q4": {"value": "1200"},
                                "2026Q1": {"value": "1400"},
                            },
                        },
                    ],
                }
            }

    client = FakeClient()
    collector = NaverCollector(client=client)
    metrics = collector.get_quarterly_financial_metrics(
        "5930", cache_date=date(2026, 12, 24)
    )

    assert metrics == {
        "quarterly_trend": [
            {
                "period": "2025.09", "revenue_eok": 1000.0,
                "op_profit_eok": -100.0, "op_margin_pct": 2.0,
                "is_consensus": False,
            },
            {
                "period": "2025.12", "revenue_eok": 1200.0,
                "op_profit_eok": 50.0, "op_margin_pct": 6.0,
                "is_consensus": False,
            },
            {
                "period": "2026.03", "revenue_eok": 1400.0,
                "op_profit_eok": 999.0, "op_margin_pct": 20.0,
                "is_consensus": True,
            },
        ],
        "op_margin_change_qoq_pct": 4.0,
        "quarterly_turnaround": True,
    }
    assert client.calls[0][1]["namespace"] == "naver-finance-quarter"
    assert client.calls[0][1]["cache_date"] == iso_week_cache_date(date(2026, 12, 24))


def test_naver_quarter_trend_keeps_latest_four_periods_oldest_to_newest() -> None:
    class FakeClient:
        def get_json(self, url: str, **kwargs: Any) -> Any:
            return {
                "financeInfo": {
                    "trTitleList": [
                        {"title": "2025 Q1", "key": "2025Q1"},
                        {"title": "2025 Q2", "key": "2025Q2"},
                        {"title": "2025 Q3", "key": "2025Q3"},
                        {"title": "2025 Q4", "key": "2025Q4"},
                        {"title": "2026 Q1(E)", "key": "2026Q1", "isConsensus": "Y"},
                    ],
                    "rowList": [
                        {"title": "매출액", "columns": {
                            "2025Q1": {"value": "100"}, "2025Q2": {"value": "200"},
                            "2025Q3": {"value": "300"}, "2025Q4": {"value": "400"},
                            "2026Q1": {"value": "500"},
                        }},
                        {"title": "영업이익", "columns": {
                            "2025Q1": {"value": "10"}, "2025Q2": {"value": "20"},
                            "2025Q3": {"value": "30"}, "2025Q4": {"value": "40"},
                            "2026Q1": {"value": "50"},
                        }},
                        {"title": "영업이익률", "columns": {
                            "2025Q1": {"value": "10%"}, "2025Q2": {"value": "10%"},
                            "2025Q3": {"value": "10%"}, "2025Q4": {"value": "10%"},
                            "2026Q1": {"value": "10%"},
                        }},
                    ],
                }
            }

    metrics = NaverCollector(client=FakeClient()).get_quarterly_financial_metrics(
        "005930", cache_date=date(2026, 12, 24)
    )

    trend = metrics["quarterly_trend"]
    assert [point["period"] for point in trend] == [
        "2025.06", "2025.09", "2025.12", "2026.03"
    ]
    assert [point["revenue_eok"] for point in trend] == [200, 300, 400, 500]
    assert [point["op_profit_eok"] for point in trend] == [20, 30, 40, 50]
    assert trend[-1]["is_consensus"] is True


def test_naver_profile_keeps_industry_code_without_per_stock_basic_request() -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.urls: list[str] = []

        def get_json(self, url: str, **kwargs: Any) -> Any:
            self.urls.append(url)
            if url.endswith("/integration"):
                return {"stockInfo": {"stockName": "샘플바이오", "industryCode": "0017"}}
            if url.endswith("/finance/annual"):
                return {"financeInfo": {}}
            raise AssertionError(f"unexpected URL: {url}")

    client = FakeClient()
    profile = NaverCollector(client=client).get_stock_profile("1234")

    assert profile["sector"] is None
    assert profile["industry_code"] == "0017"
    assert client.urls == [
        "https://m.stock.naver.com/api/stock/001234/integration",
        "https://m.stock.naver.com/api/stock/001234/finance/annual",
    ]


def test_naver_industry_map_uses_weekly_cached_upjong_endpoint() -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []

        def get_json(self, url: str, **kwargs: Any) -> Any:
            self.calls.append((url, kwargs))
            return {
                "upjongList": [
                    {"industryCode": "0017", "industryName": "생명과학"},
                    {"industryCode": 20, "industryName": "반도체"},
                ]
            }

    client = FakeClient()
    mapping = NaverCollector(client=client).get_industry_map(date(2026, 12, 24))

    assert mapping["0017"] == "생명과학"
    assert mapping["20"] == "반도체"
    assert mapping["0261"] == "제약"
    assert mapping["0278"] == "반도체와반도체장비"
    assert client.calls[0][0].endswith("/stocks/upjong")
    assert client.calls[0][1]["cache_date"] == date(2026, 12, 21)


def test_naver_industry_map_tries_industry_endpoint_after_upjong_failure() -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.urls: list[str] = []

        def get_json(self, url: str, **kwargs: Any) -> Any:
            self.urls.append(url)
            if url.endswith("/stocks/upjong"):
                raise RuntimeError("upjong endpoint unavailable")
            return {"industryList": [{"code": "009", "name": "2차전지"}]}

    client = FakeClient()
    mapping = NaverCollector(client=client).get_industry_map(date(2026, 12, 24))

    assert mapping["009"] == "2차전지"
    assert mapping["0262"] == "생물공학"
    assert client.urls[1].endswith("/stocks/industry")


@pytest.mark.parametrize("encoding", ["cp949", "euc-kr"])
def test_naver_industry_map_falls_back_to_cached_korean_html(encoding: str) -> None:
    html = """<html><body>
      <a href='/sise/sise_group_detail.naver?type=upjong&amp;no=278'>반도체와반도체장비</a>
      <a href='/sise/sise_group_detail.naver?type=upjong&amp;no=264'><span>백화점과일반상점</span></a>
      <a href='/sise/sise_group_detail.naver?type=theme&amp;no=999'>제외테마</a>
    </body></html>"""

    class FakeClient:
        def __init__(self) -> None:
            self.json_calls: list[tuple[str, dict[str, Any]]] = []
            self.bytes_calls: list[tuple[str, dict[str, Any]]] = []

        def get_json(self, url: str, **kwargs: Any) -> Any:
            self.json_calls.append((url, kwargs))
            return {}

        def get_bytes(self, url: str, **kwargs: Any) -> bytes:
            self.bytes_calls.append((url, kwargs))
            return html.encode(encoding)

    client = FakeClient()
    mapping = NaverCollector(client=client).get_industry_map(date(2026, 12, 24))

    assert mapping["278"] == "반도체와반도체장비"
    assert mapping["0278"] == "반도체와반도체장비"
    assert mapping["264"] == "백화점과일반상점"
    assert mapping["0264"] == "백화점과일반상점"
    assert "999" not in mapping
    assert len(client.json_calls) == 3
    assert client.bytes_calls == [(
        "https://finance.naver.com/sise/sise_group.naver?type=upjong",
        {"namespace": "naver-upjong-html", "cache_date": date(2026, 12, 21)},
    )]


def test_naver_annual_finance_cache_hits_across_same_iso_week(tmp_path) -> None:
    class Session:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def get(self, url: str, *, params: Any = None, timeout: int = 20) -> FakeResponse:
            self.calls.append(url)
            if url.endswith("/integration"):
                payload = {"stockInfo": {"stockName": "테스트", "industryName": "반도체"}}
            else:
                payload = {"financeInfo": {}}
            return FakeResponse(payload)

    session = Session()
    client = RateLimitedJsonClient(JsonCache(tmp_path / "cache"), session=session, min_interval=0)
    collector = NaverCollector(client=client)
    collector.get_stock_profile("000001", cache_date=date(2026, 12, 22))
    collector.get_stock_profile("000001", cache_date=date(2026, 12, 24))

    assert session.calls.count("https://m.stock.naver.com/api/stock/000001/integration") == 2
    assert session.calls.count("https://m.stock.naver.com/api/stock/000001/finance/annual") == 1


def test_naver_finance_annual_parses_columns_keys_and_consensus_forecasts() -> None:
    class FakeClient:
        def get_json(self, url: str, **kwargs: Any) -> Any:
            if url.endswith("/finance/annual"):
                return {
                    "financeInfo": {
                        "trTitleList": [
                            {"title": "2023.12", "key": "202312", "isConsensus": "N"},
                            {"title": "2024.12", "key": "202412", "isConsensus": "N"},
                            {"title": "2025.12", "key": "202512", "isConsensus": "Y"},
                        ],
                        "rowList": [
                            {"title": "부채비율", "columns": {
                                "202312": {"value": "45.1"},
                                "202412": {"value": "34.2"},
                                "202512": {"value": "30.0"},
                            }},
                            {"title": "ROE", "columns": {
                                "202312": "10.0", "202412": "12.5", "202512": "15.0",
                            }},
                            {"title": "영업이익률", "columns": {
                                "202312": {"value": "5.0"},
                                "202412": {"value": "6.5"},
                                "202512": {"value": "8.0"},
                            }},
                            {"title": "영업이익", "columns": {
                                "202312": {"value": "-100"},
                                "202412": {"value": "200"},
                                "202512": {"value": "300"},
                            }},
                        ],
                    }
                }
            return {"stockInfo": {"stockName": "열전자", "industryName": "반도체"}}

    profile = NaverCollector(client=FakeClient()).get_stock_profile("000001")

    assert profile["debt_ratio_pct"] == 34.2
    assert profile["roe_pct"] == 12.5
    assert profile["op_margin_pct"] == 6.5
    assert profile["earnings_turnaround"] is True
    assert profile["yoy_op_profit_growth_pct"] == 300.0


def test_naver_investor_trend_stops_on_repeated_page_and_passes_bizdate_cursor() -> None:
    end_day = date(2026, 12, 22)
    page = [
        {
            "bizdate": (end_day - timedelta(days=offset)).strftime("%Y%m%d"),
            "closePrice": "1,000",
            "foreignerPureBuyQuant": "+10",
            "organPureBuyQuant": "-5",
            "individualPureBuyQuant": "-5",
        }
        for offset in range(60)
    ]

    class FakeClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def get_json(self, url: str, *, params: dict[str, Any], **kwargs: Any) -> Any:
            self.calls.append(dict(params))
            return {"result": list(page)}

    client = FakeClient()
    start_day = end_day - timedelta(days=120)
    rows = NaverCollector(client=client).get_investor_trading_value(
        "005930", start_day, end_day, max_pages=2
    )

    assert len(client.calls) == 2
    assert client.calls[0] == {"pageSize": 60, "page": 1}
    assert client.calls[1] == {
        "pageSize": 60,
        "page": 2,
        "bizdate": (end_day - timedelta(days=60)).strftime("%Y%m%d"),
    }
    assert len(rows) == 60


def test_naver_default_session_sets_browser_user_agent() -> None:
    collector = NaverCollector()

    assert collector.client.session.headers["User-Agent"] == DEFAULT_USER_AGENT
    assert collector.client.min_interval == 0.15


def test_naver_daily_market_data_normalizes_chart_response() -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

        def get_json(self, url: str, *, params: dict[str, Any], **kwargs: Any) -> Any:
            self.calls.append((url, params, kwargs))
            return {
                "priceInfos": [
                    {
                        "localDate": "20261222", "openPrice": "70,000", "highPrice": 72_000,
                        "lowPrice": 69_000, "closePrice": "71,000", "accumulatedTradingVolume": "1,200",
                        "accumulatedTradingValue": "852억", "marketValue": "420조",
                    }
                ]
            }

    client = FakeClient()
    collector = NaverCollector(client=client, chart_base_url="https://chart.test/domestic")

    rows = collector.get_daily_market_data("5930", date(2026, 12, 1), date(2026, 12, 22))

    assert rows == [
        {
            "date": "2026-12-22", "ticker": "005930", "open": 70_000, "high": 72_000,
            "low": 69_000, "close": 71_000, "volume": 1_200,
            "trading_value": 85_200_000_000, "market_cap": 420_000_000_000_000.0,
        }
    ]
    assert client.calls[0][0] == "https://chart.test/domestic/item/005930/day"
    assert client.calls[0][1] == {"startDateTime": "202612010000", "endDateTime": "202612220000"}
    assert client.calls[0][2]["namespace"] == "naver-daily"


def test_naver_investor_trading_value_converts_share_quantity_to_won() -> None:
    class FakeClient:
        def get_json(self, url: str, *, params: dict[str, Any], **kwargs: Any) -> Any:
            return {
                "trendInfos": [
                    {
                        "localDate": "20261222", "closePrice": "10,000",
                        "foreignNetBuyQuantity": "12", "institutionBuyQuantity": "20",
                        "institutionSellQuantity": "5", "individualNetBuyAmount": "-3억",
                    }
                ]
            }

    rows = NaverCollector(client=FakeClient()).get_investor_trading_value(
        "1234", date(2026, 12, 1), date(2026, 12, 22)
    )

    assert rows == [
        {
            "date": "2026-12-22", "ticker": "001234", "foreign": 120_000.0,
            "institutional": 150_000.0, "individual": -300_000_000.0,
        }
    ]


def test_naver_investor_trend_parses_actual_bizdate_and_pure_buy_quant_keys() -> None:
    class FakeClient:
        def get_json(self, url: str, *, params: dict[str, Any], **kwargs: Any) -> Any:
            return {
                "result": [
                    {
                        "bizdate": "20261222",
                        "closePrice": "1,000",
                        "foreignerPureBuyQuant": "+123,456",
                        "organPureBuyQuant": "-45,000",
                        "individualPureBuyQuant": "+78,456",
                    }
                ]
            }

    rows = NaverCollector(client=FakeClient()).get_investor_trading_value(
        "5930", date(2026, 12, 1), date(2026, 12, 22)
    )

    assert rows == [
        {
            "date": "2026-12-22", "ticker": "005930", "foreign": 123_456_000.0,
            "institutional": -45_000_000.0, "individual": 78_456_000.0,
        }
    ]


def test_naver_index_and_market_master_use_common_market_shape() -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.urls: list[str] = []

        def get_json(self, url: str, *, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
            self.urls.append(url)
            if "/stocks/marketValue/" in url:
                return {
                    "stocks": [
                        {"itemCode": "5930", "stockName": "삼성전자", "marketValue": "420조",
                         "industryName": "반도체", "closePrice": "72,500", "fluctuationsRatio": "1.3"}
                    ]
                }
            return {"priceInfos": [{"localDate": "20261222", "closePrice": "2,550.5"}]}

    client = FakeClient()
    collector = NaverCollector(client=client, chart_base_url="https://chart.test/domestic")

    master = collector.get_market_master(date(2026, 12, 22), "KOSPI")
    assert len(client.urls) == 1
    index = collector.get_index_daily_market_data("KOSPI", date(2026, 12, 1), date(2026, 12, 22))

    assert master == [
        {
            "ticker": "005930", "name": "삼성전자", "market": "KOSPI",
            "market_cap": 420_000_000_000_000.0, "sector": "반도체",
            "current_price": 72500.0, "change_1d_pct": 1.3,
        }
    ]
    assert index == [{"date": "2026-12-22", "close": 2550.5}]

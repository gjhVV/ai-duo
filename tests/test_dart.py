from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from io import BytesIO
import logging
from pathlib import Path
import time
from typing import Any
from zipfile import ZipFile

import pytest

from k_bottom_radar.cli import _build_snapshot
from k_bottom_radar.collectors.cache import JsonCache, RateLimitedJsonClient
from k_bottom_radar.collectors import dart as dart_module
from k_bottom_radar.collectors.dart import DartApiError, DartCollector, classify_disclosures
from k_bottom_radar.config import RadarConfig
from k_bottom_radar.pipeline import WON_PER_EOK, build_live_bundle


AS_OF = date(2026, 12, 22)


def _corp_zip() -> bytes:
    xml = (
        "<?xml version='1.0' encoding='UTF-8'?>"
        "<result><list><corp_code>00126380</corp_code><corp_name>삼성전자</corp_name>"
        "<stock_code>005930</stock_code><modify_date>20261222</modify_date></list>"
        "<list><corp_code>00401731</corp_code><corp_name>샘플회사</corp_name>"
        "<stock_code>1234</stock_code><modify_date>20261222</modify_date></list></result>"
    ).encode("utf-8")
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("CORPCODE.xml", xml)
    return buffer.getvalue()


class FakeBinaryResponse:
    def __init__(self, content: bytes) -> None:
        self.content = content
        self.status_code = 200

    def raise_for_status(self) -> None:
        return None


class FakeSession:
    def __init__(self, content: bytes) -> None:
        self.content = content
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    def get(self, url: str, *, params: Any = None, timeout: int = 20) -> FakeBinaryResponse:
        self.calls.append((url, params))
        return FakeBinaryResponse(self.content)


class FakeDartClient:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.byte_calls = 0
        self.json_calls: list[tuple[str, dict[str, Any]]] = []

    def get_bytes(self, url: str, **kwargs: Any) -> bytes:
        self.byte_calls += 1
        return _corp_zip()

    def get_json(self, url: str, *, params: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        self.json_calls.append((url, params))
        return self.payload


def test_corp_code_zip_maps_and_date_cache_reuses_download(tmp_path: Path) -> None:
    cache = JsonCache(tmp_path / "cache")
    session = FakeSession(_corp_zip())
    client = RateLimitedJsonClient(cache, session=session, min_interval=0, sleeper=lambda _: None)
    collector = DartCollector("test-api-key", client=client, cache=cache)

    assert collector.get_corp_code("5930", AS_OF) == "00126380"
    assert collector.get_corp_code_map(AS_OF) == {
        "005930": "00126380",
        "001234": "00401731",
    }
    # A new collector reads the date-specific mapping and ZIP from disk.
    second = DartCollector("test-api-key", client=client, cache=cache)
    assert second.get_corp_code("1234", AS_OF + timedelta(days=1)) == "00401731"
    assert len(session.calls) == 1
    assert session.calls[0][0].endswith("/corpCode.xml")


def test_concurrent_corp_code_lookups_share_one_weekly_zip_download(tmp_path: Path) -> None:
    class SlowClient(FakeDartClient):
        def get_bytes(self, url: str, **kwargs: Any) -> bytes:
            self.byte_calls += 1
            time.sleep(0.02)
            return _corp_zip()

    client = SlowClient({})
    collector = DartCollector("test-api-key", client=client, cache=JsonCache(tmp_path / "cache"))

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: collector.get_corp_code("5930", AS_OF), range(8)))

    assert results == ["00126380"] * 8
    assert client.byte_calls == 1


def test_dart_list_classifies_overhang_and_recent_catalyst(tmp_path: Path) -> None:
    client = FakeDartClient(
        {
            "status": "000",
            "total_page": 1,
            "list": [
                {"rcept_dt": "20261001", "report_nm": "유상증자결정(제3자배정)"},
                {"rcept_dt": "20260920", "report_nm": "전환사채권 발행 결정"},
                {"rcept_dt": "20261101", "report_nm": "자기주식취득 결정"},
                {"rcept_dt": "20261105", "report_nm": "단일판매ㆍ공급계약 체결"},
                {"rcept_dt": "20260601", "report_nm": "자기주식소각 결정"},
            ],
        }
    )
    collector = DartCollector("test-api-key", client=client, cache=JsonCache(tmp_path / "cache"))

    events = collector.get_company_events("005930", as_of_date=AS_OF)

    assert events["overhang_event_count"] == 2
    assert events["overhang_safe"] is False
    assert events["shareholder_event"] is True
    assert "자기주식취득 결정" in events["shareholder_event_summary"]
    assert "단일판매ㆍ공급계약 체결" in events["shareholder_event_summary"]
    params = client.json_calls[0][1]
    assert params["crtfc_key"] == "test-api-key"
    assert params["corp_code"] == "00126380"
    assert params["bgn_de"] == "20251222"
    assert params["end_de"] == "20261222"
    assert params["page_count"] == 100


def test_classify_disclosures_applies_lookback_windows() -> None:
    events = classify_disclosures(
        [
            {"rcept_dt": "20251222", "report_nm": "전환사채 발행 결정"},
            {"rcept_dt": "20260923", "report_nm": "임원ㆍ주요주주특정증권등소유상황보고서"},
            {"rcept_dt": "20261223", "report_nm": "자기주식취득 결정"},
        ],
        AS_OF,
    )

    assert events["overhang_event_count"] == 1
    assert events["overhang_safe"] is True
    assert events["shareholder_event"] is True
    assert len(events["shareholder_event_names"]) == 1


def test_classify_disclosures_returns_recent_priority_items_with_dart_links() -> None:
    events = classify_disclosures(
        [
            {"rcept_dt": "20261201", "rcept_no": "20261201000001", "report_nm": "사업보고서"},
            {"rcept_dt": "20261202", "rcept_no": "20261202000002", "report_nm": "전환사채 발행 결정"},
            {"rcept_dt": "20261203", "rcept_no": "20261203000003", "report_nm": "분기보고서"},
            {"rcept_dt": "20261204", "rcept_no": "20261204000004", "report_nm": "자기주식취득 결정"},
            {"rcept_dt": "20261205", "rcept_no": "20261205000005", "report_nm": "반기보고서"},
            {"rcept_dt": "20261206", "rcept_no": "20261206000006", "report_nm": "주요사항보고서"},
        ],
        AS_OF,
    )

    recent = events["recent_disclosures"]
    assert len(recent) == 5
    assert [item["category"] for item in recent if item["category"] != "general"] == [
        "catalyst", "overhang"
    ]
    catalyst = next(item for item in recent if item["category"] == "catalyst")
    assert catalyst["url"] == (
        "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20261204000004"
    )
    assert catalyst["date"] == "2026-12-04"
    assert all(item["url"].startswith("https://dart.fss.or.kr/") for item in recent)


def test_dart_status_013_is_an_empty_disclosure_list(tmp_path: Path) -> None:
    client = FakeDartClient({"status": "013", "message": "조회된 데이터가 없습니다."})
    collector = DartCollector("test-api-key", client=client, cache=JsonCache(tmp_path / "cache"))

    events = collector.get_company_events("005930", as_of_date=AS_OF)

    assert events["available"] is True
    assert events["overhang_safe"] is True
    assert events["shareholder_event"] is False
    assert events["shareholder_event_summary"] == ""


def test_other_dart_statuses_are_logged_and_raised(tmp_path: Path, caplog) -> None:
    client = FakeDartClient({"status": "020", "message": "인증키가 유효하지 않습니다."})
    collector = DartCollector("test-api-key", client=client, cache=JsonCache(tmp_path / "cache"))
    caplog.set_level(logging.WARNING, logger="k_bottom_radar.collectors.dart")

    with pytest.raises(DartApiError, match="status 020"):
        collector.get_disclosures("005930", as_of_date=AS_OF)
    assert "status 020" in caplog.text


def test_config_loads_dart_key_and_event_thresholds(monkeypatch) -> None:
    monkeypatch.setenv("OPENDART_API_KEY", "configured-test-key")
    monkeypatch.setenv("RADAR_OVERHANG_LOOKBACK_DAYS", "400")
    monkeypatch.setenv("RADAR_OVERHANG_MAX_EVENTS", "2")
    monkeypatch.setenv("RADAR_CATALYST_LOOKBACK_DAYS", "75")

    config = RadarConfig.from_env()

    assert config.opendart_api_key == "configured-test-key"
    assert config.overhang_lookback_days == 400
    assert config.overhang_max_events == 2
    assert config.catalyst_lookback_days == 75


class SmallKRXCollector:
    def __init__(self) -> None:
        self.days: list[date] = []
        current = AS_OF
        while len(self.days) < 15:
            if current.weekday() < 5:
                self.days.append(current)
            current -= timedelta(days=1)
        self.days.reverse()

    def get_market_master(self, market_date: date) -> list[dict[str, str]]:
        return [{"ticker": "005930", "name": "테스트전자", "market": "KOSPI"}]

    def get_daily_market_data(self, ticker: str, start_date: date, end_date: date) -> list[dict[str, Any]]:
        return [
            {
                "date": day.isoformat(),
                "open": 100 + index,
                "high": 101 + index,
                "low": 99 + index,
                "close": 100 + index,
                "volume": 1_000,
                "trading_value": 10 * WON_PER_EOK,
                "market_cap": 1_000 * WON_PER_EOK,
            }
            for index, day in enumerate(self.days)
        ]

    def get_investor_trading_value(self, ticker: str, start_date: date, end_date: date) -> list[dict[str, Any]]:
        return [{"date": day.isoformat(), "foreign": 0, "institutional": 0, "individual": 0} for day in self.days]


class SmallNaverCollector:
    def get_market_stocks(self, market: str, *, cache_date: date, max_pages: int = 1000) -> list[dict[str, Any]]:
        return [{"ticker": "005930", "name": "테스트전자", "market": "KOSPI", "sector": "반도체"}]

    def get_stock_profile(self, ticker: str, *, cache_date: date) -> dict[str, Any]:
        return {
            "ticker": ticker,
            "sector": "반도체",
            "week52_high": 120,
            "week52_low": 90,
            "per": 10,
            "pbr": 0.8,
            "roe_pct": 8,
            "debt_ratio_pct": 100,
            "op_margin_pct": 10,
        }


class MockCompanyEvents:
    def __init__(self, *, overhang_safe: bool = True) -> None:
        self.calls: list[dict[str, Any]] = []
        self.overhang_safe = overhang_safe

    def get_company_events(self, ticker: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append({"ticker": ticker, **kwargs})
        return {
            "available": True,
            "overhang_event_count": 1,
            "overhang_safe": self.overhang_safe,
            "shareholder_event": True,
            "shareholder_event_summary": "자기주식취득 결정",
        }


def test_live_pipeline_uses_injected_dart_and_surfaces_catalyst_summary(tmp_path: Path) -> None:
    dart = MockCompanyEvents()
    config = RadarConfig(
        cache_dir=tmp_path / "cache", opendart_api_key=None,
        require_positive_smart_flow=False,
    )

    bundle = build_live_bundle(
        krx_collector=SmallKRXCollector(),
        naver_collector=SmallNaverCollector(),
        dart_collector=dart,
        market_date=AS_OF,
        source="krx",
        config=config,
    )

    assert bundle["data_sources"] == ["pykrx", "naver_stock_api", "opendart"]
    assert dart.calls[0]["ticker"] == "005930"
    assert dart.calls[0]["overhang_lookback_days"] == 365
    assert bundle["stocks"][0]["overhang_safe"] is True
    assert bundle["stocks"][0]["shareholder_event"] is True
    assert bundle["stocks"][0]["shareholder_event_summary"] == "자기주식취득 결정"
    bundle["stocks"][0]["dist_from_52w_high_pct"] = -20.0

    snapshot = _build_snapshot(bundle, min_score=0, config=config)

    assert snapshot.meta.data_sources[-1] == "opendart"
    candidate = snapshot.candidates[0]
    assert candidate.stage1_checks.overhang_safe is True
    assert any("DART 공시: 자기주식취득 결정" in reason for reason in candidate.evidence_reasons)


def test_live_pipeline_skips_dart_without_key_or_when_disabled(tmp_path: Path) -> None:
    config = RadarConfig(cache_dir=tmp_path / "cache", opendart_api_key=None)
    dart = MockCompanyEvents()
    base_args = {
        "krx_collector": SmallKRXCollector(),
        "naver_collector": SmallNaverCollector(),
        "market_date": AS_OF,
        "source": "krx",
        "config": config,
    }

    without_key = build_live_bundle(**base_args)
    disabled = build_live_bundle(**base_args, dart_collector=dart, disable_dart=True)

    assert without_key["data_sources"] == ["pykrx", "naver_stock_api"]
    assert without_key["stocks"][0]["overhang_safe"] is True
    assert disabled["data_sources"] == ["pykrx", "naver_stock_api"]
    assert dart.calls == []


def test_configured_api_key_activates_pipeline_dart_without_network(
    tmp_path: Path, monkeypatch
) -> None:
    dart = MockCompanyEvents()
    monkeypatch.setenv("OPENDART_API_KEY", "configured-test-key")
    monkeypatch.setattr(dart_module, "DartCollector", lambda api_key, cache: dart)

    bundle = build_live_bundle(
        krx_collector=SmallKRXCollector(),
        naver_collector=SmallNaverCollector(),
        market_date=AS_OF,
        source="krx",
        cache_dir=str(tmp_path / "cache"),
    )

    assert bundle["data_sources"] == ["pykrx", "naver_stock_api", "opendart"]
    assert dart.calls[0]["ticker"] == "005930"


def test_dart_overhang_result_drives_stage1_gate(tmp_path: Path) -> None:
    bundle = build_live_bundle(
        krx_collector=SmallKRXCollector(),
        naver_collector=SmallNaverCollector(),
        dart_collector=MockCompanyEvents(overhang_safe=False),
        market_date=AS_OF,
        source="krx",
        config=RadarConfig(cache_dir=tmp_path / "cache", opendart_api_key=None),
    )

    assert bundle["stocks"][0]["overhang_safe"] is False
    snapshot = _build_snapshot(bundle)
    assert snapshot.meta.passed_stage1_count == 0
    assert snapshot.candidates == []


def test_dart_collection_error_is_logged_and_fails_overhang_closed(
    tmp_path: Path, caplog
) -> None:
    class FailingDart:
        def get_company_events(self, stock_code: str, **kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("mock DART request failure")

    caplog.set_level(logging.WARNING, logger="k_bottom_radar.pipeline")
    bundle = build_live_bundle(
        krx_collector=SmallKRXCollector(),
        naver_collector=SmallNaverCollector(),
        dart_collector=FailingDart(),
        market_date=AS_OF,
        source="krx",
        config=RadarConfig(cache_dir=tmp_path / "cache", opendart_api_key=None),
    )

    assert bundle["collection_stats"]["dart_failures"] == 1
    assert bundle["stocks"][0]["overhang_safe"] is False
    assert "OpenDART collection failed for 005930" in caplog.text

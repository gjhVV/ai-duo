from __future__ import annotations

from datetime import date, timedelta
import logging

from k_bottom_radar import cli
from k_bottom_radar.models import RadarSnapshot
from k_bottom_radar.pipeline import (
    WON_PER_EOK,
    _build_stock_features,
    _assign_sector_context,
    _daily_rows,
    build_live_bundle,
)
import k_bottom_radar.pipeline as pipeline_module
from k_bottom_radar.config import RadarConfig
from k_bottom_radar.screener.stage3_flow import score_stage3


MARKET_DATE = date(2026, 12, 22)


def _trading_days(end: date, count: int) -> list[date]:
    days: list[date] = []
    current = end
    while len(days) < count:
        if current.weekday() < 5:
            days.append(current)
        current -= timedelta(days=1)
    return list(reversed(days))


class MockKRXCollector:
    def __init__(self) -> None:
        self.days = _trading_days(MARKET_DATE, 330)
        self.specs = {
            "000001": {"name": "대장전자", "market": "KOSPI", "low": 100, "price": 198, "high": 200, "cap": 2_000},
            "000002": {"name": "후발전자", "market": "KOSPI", "low": 120, "price": 140, "high": 200, "cap": 1_000},
            "000003": {"name": "오류전자", "market": "KOSDAQ", "low": 50, "price": 70, "high": 100, "cap": 800},
        }

    def get_market_master(self, market_date: date) -> list[dict[str, str]]:
        assert market_date == MARKET_DATE
        return [
            {"ticker": ticker, "name": spec["name"], "market": spec["market"]}
            for ticker, spec in self.specs.items()
        ]

    def get_daily_market_data(self, ticker: str, start_date: date, end_date: date) -> list[dict]:
        spec = self.specs[ticker]
        bars: list[dict] = []
        for index, day in enumerate(self.days):
            progress = index / max(1, len(self.days) - 1)
            close = spec["low"] + (spec["price"] - spec["low"]) * progress
            open_price = close * (0.96 if index == len(self.days) - 1 else 0.998)
            volume = 3_000 if index == len(self.days) - 1 else 1_000
            bars.append(
                {
                    "date": day.isoformat(),
                    "open": round(open_price),
                    "high": round(close * 1.01),
                    "low": spec["low"] if index == 0 else round(close * 0.99),
                    "close": round(close),
                    "volume": volume,
                    "trading_value": WON_PER_EOK * 10,
                    "market_cap": spec["cap"] * WON_PER_EOK,
                }
            )
        return bars

    def get_investor_trading_value(self, ticker: str, start_date: date, end_date: date) -> list[dict]:
        rows: list[dict] = []
        for index, day in enumerate(self.days):
            is_current = index >= len(self.days) - 20
            is_prior = len(self.days) - 40 <= index < len(self.days) - 20
            rows.append(
                {
                    "date": day.isoformat(),
                    "foreign": (100_000_000 if is_current else -100_000_000 if is_prior else 0),
                    "institutional": (50_000_000 if is_current else -50_000_000 if is_prior else 0),
                    "individual": -150_000_000 if is_current else 150_000_000 if is_prior else 0,
                }
            )
        return rows

    def get_index_daily_market_data(self, market: str, start_date: date, end_date: date) -> list[dict]:
        return [
            {"date": day.isoformat(), "close": 2_000 + index}
            for index, day in enumerate(self.days)
        ]


class MockNaverCollector:
    def __init__(self) -> None:
        self.market_master_calls: list[dict[str, object]] = []
        self.fail_profile_ticker: str | None = "000003"
        self.data_collector = MockKRXCollector()

    def get_market_stocks(self, market: str, *, cache_date: date, max_pages: int = 1000) -> list[dict]:
        return [
            {"ticker": ticker, "name": spec["name"], "market": spec["market"], "sector": "반도체", "change_1d_pct": 2.1}
            for ticker, spec in self.data_collector.specs.items()
            if spec["market"] == market
        ]

    def get_market_master(
        self, market_date: date, markets: tuple[str, ...], *, max_pages: int = 1000
    ) -> list[dict]:
        self.market_master_calls.append({"market_date": market_date, "markets": markets, "max_pages": max_pages})
        return [
            {**row, "market_cap": self.data_collector.specs[row["ticker"]]["cap"] * WON_PER_EOK}
            for market in markets
            for row in self.get_market_stocks(market, cache_date=market_date)
        ]

    def get_daily_market_data(self, ticker: str, start_date: date, end_date: date) -> list[dict]:
        return self.data_collector.get_daily_market_data(ticker, start_date, end_date)

    def get_investor_trading_value(self, ticker: str, start_date: date, end_date: date) -> list[dict]:
        return self.data_collector.get_investor_trading_value(ticker, start_date, end_date)

    def get_index_daily_market_data(self, market: str, start_date: date, end_date: date) -> list[dict]:
        return self.data_collector.get_index_daily_market_data(market, start_date, end_date)

    def get_stock_profile(self, ticker: str, *, cache_date: date) -> dict:
        if ticker == self.fail_profile_ticker:
            raise RuntimeError("mock profile parse failure")
        spec = self.data_collector.specs[ticker]
        return {
            "ticker": ticker,
            "name": spec["name"],
            "sector": "반도체",
            "week52_high": spec["high"],
            "week52_low": spec["low"],
            "per": 10,
            "pbr": 0.8,
            "roe_pct": 8,
            "debt_ratio_pct": 100,
            "op_margin_pct": 9,
        }


def test_mock_live_pipeline_builds_contract_snapshot_and_backtest() -> None:
    bundle = build_live_bundle(
        krx_collector=MockKRXCollector(),
        naver_collector=MockNaverCollector(),
        market_date=MARKET_DATE,
        markets="KOSPI,KOSDAQ",
        source="krx",
        config=RadarConfig(opendart_api_key=None),
    )
    follower_stock = next(stock for stock in bundle["stocks"] if stock["ticker"] == "000002")
    assert follower_stock["flow_20d"]["divergence_detected"] is True
    assert score_stage3(follower_stock).details["flow_price_divergence"] == 8.0
    # The CLI should re-derive this contract field even if an input bundle has
    # a stale false flag while its price and cumulative-flow series diverge.
    follower_stock["flow_20d"]["divergence_detected"] = False

    snapshot = cli._build_snapshot(bundle, min_score=0)

    assert isinstance(snapshot, RadarSnapshot)
    assert snapshot.meta.data_mode == "live"
    assert snapshot.meta.data_sources == ["pykrx", "naver_stock_api"]
    assert snapshot.meta.market_date == MARKET_DATE
    assert snapshot.meta.universe_count == 3
    assert bundle["reference_observations"]
    assert bundle["backtest_periods"]
    assert snapshot.backtest.sample_picks > 0
    assert {candidate.ticker for candidate in snapshot.candidates} == {"000002"}

    follower = next(candidate for candidate in snapshot.candidates if candidate.ticker == "000002")
    assert follower.market_cap_eok == 1_000  # KRX won -> 억 conversion.
    assert follower.flow_20d.foreign_eok == 20
    assert follower.flow_20d.inst_eok == 10
    assert follower.sector_context.leader_ticker == "000001"
    assert follower.sector_context.leader_dist_52w_high_pct >= -5
    assert follower.sector_context.catchup_gap_pct > 0
    assert follower.flow_20d.divergence_detected is True
    assert len(follower.price_series) == 20


def test_live_cli_passes_options_and_writes_valid_snapshot(tmp_path, monkeypatch, caplog, capsys) -> None:
    krx = MockKRXCollector()
    naver = MockNaverCollector()
    actual_builder = build_live_bundle
    observed: dict[str, object] = {}

    def injected_builder(**kwargs):
        observed.update(kwargs)
        return actual_builder(krx_collector=krx, naver_collector=naver, **kwargs)

    monkeypatch.setattr(cli, "build_live_bundle", injected_builder)
    output = tmp_path / "live.json"
    caplog.set_level(logging.WARNING, logger="k_bottom_radar.pipeline")
    exit_code = cli.main(
        [
            "run", "--live", "--date", MARKET_DATE.isoformat(), "--markets", "KOSPI,KOSDAQ",
            "--max-stocks", "3", "--cache-dir", str(tmp_path / "cache"), "--disable-dart",
            "--source", "naver",
            "--min-score", "0",
            "--output", str(output),
        ]
    )

    assert exit_code == 0
    assert observed["market_date"] == MARKET_DATE
    assert observed["markets"] == "KOSPI,KOSDAQ"
    assert observed["max_stocks"] == 3
    assert observed["cache_dir"] == str(tmp_path / "cache")
    assert observed["source"] == "naver"
    assert observed["disable_dart"] is True
    snapshot = cli.validate_command(output)
    assert snapshot.meta.data_mode == "live"
    assert snapshot.meta.data_sources == ["naver_stock_api"]
    assert naver.market_master_calls[0]["max_pages"] == 1
    assert len(snapshot.candidates) == 1
    assert snapshot.candidates[0].ticker == "000002"
    assert "Skipping 000003" in caplog.text
    assert "Stage 1 exclusions=" in capsys.readouterr().err


def test_auto_live_pipeline_uses_naver_only_without_krx_credentials(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("KRX_ID", raising=False)
    monkeypatch.delenv("KRX_PW", raising=False)

    def fail_if_krx_is_created(*args, **kwargs):
        raise AssertionError("auto source without credentials must not initialize KRX")

    monkeypatch.setattr(pipeline_module, "KRXCollector", fail_if_krx_is_created)
    bundle = build_live_bundle(
        naver_collector=MockNaverCollector(),
        market_date=MARKET_DATE,
        markets="KOSPI,KOSDAQ",
        config=RadarConfig(cache_dir=tmp_path / "cache", opendart_api_key=None),
    )

    snapshot = cli._build_snapshot(bundle, min_score=0)

    assert bundle["collection_stats"]["source"] == "naver"
    assert snapshot.meta.data_sources == ["naver_stock_api"]
    assert snapshot.meta.data_mode == "live"
    assert snapshot.meta.universe_count == 3
    assert {candidate.ticker for candidate in snapshot.candidates} == {"000002"}


def test_unclassified_stocks_do_not_get_a_fake_sector_gap() -> None:
    entries = [
        {"stock": {"ticker": ticker, "name": ticker, "sector": "업종 미분류",
                   "market_cap_eok": cap, "dist_from_52w_low_pct": low,
                   "dist_from_52w_high_pct": high}}
        for ticker, cap, low, high in (("000001", 10_000, 200, -2), ("000002", 500, 20, -30))
    ]

    _assign_sector_context(entries)

    for entry in entries:
        context = entry["stock"]["sector_context"]
        assert context["leader_ticker"] == entry["stock"]["ticker"]
        assert context["sector_high_count"] == 0
        assert context["catchup_gap_pct"] == 0.0


def test_naver_live_sampling_balances_max_stocks_across_markets() -> None:
    krx = MockKRXCollector()
    krx.specs["000004"] = {
        "name": "추가코스닥", "market": "KOSDAQ", "low": 60, "price": 90, "high": 120, "cap": 700
    }
    naver = MockNaverCollector()
    naver.fail_profile_ticker = None
    naver.data_collector = krx

    bundle = build_live_bundle(
        naver_collector=naver,
        market_date=MARKET_DATE,
        markets="KOSPI,KOSDAQ",
        max_stocks=4,
        source="naver",
        config=RadarConfig(opendart_api_key=None),
    )

    assert bundle["universe_count"] == 4
    assert {market: sum(stock["market"] == market for stock in bundle["stocks"])
            for market in ("KOSPI", "KOSDAQ")} == {"KOSPI": 2, "KOSDAQ": 2}
    assert [call["markets"] for call in naver.market_master_calls] == [("KOSPI",), ("KOSDAQ",)]
    assert [call["max_pages"] for call in naver.market_master_calls] == [1, 1]

    build_live_bundle(
        naver_collector=naver,
        market_date=MARKET_DATE,
        markets="KOSPI,KOSDAQ",
        max_stocks=200,
        source="naver",
        config=RadarConfig(opendart_api_key=None),
    )

    assert [call["max_pages"] for call in naver.market_master_calls[2:]] == [1, 1]


def test_auto_live_pipeline_falls_back_to_naver_after_krx_failure(tmp_path, monkeypatch, caplog) -> None:
    monkeypatch.setenv("KRX_ID", "configured-test-id")
    monkeypatch.setenv("KRX_PW", "configured-test-password")

    class FailingKRXCollector:
        def get_market_master(self, market_date: date) -> list[dict]:
            raise RuntimeError("mock KRX login failure")

    caplog.set_level(logging.WARNING, logger="k_bottom_radar.pipeline")
    bundle = build_live_bundle(
        krx_collector=FailingKRXCollector(),
        naver_collector=MockNaverCollector(),
        market_date=MARKET_DATE,
        config=RadarConfig(cache_dir=tmp_path / "cache", opendart_api_key=None),
    )

    assert bundle["collection_stats"]["source"] == "naver"
    assert bundle["data_sources"] == ["naver_stock_api"]
    assert "falling back to Naver only" in caplog.text


def test_pipeline_skips_dart_for_preferred_stock_and_reports_stage1_exclusions(tmp_path) -> None:
    class PreferredNaverCollector(MockNaverCollector):
        def get_market_master(
            self, market_date: date, markets: tuple[str, ...], *, max_pages: int = 1000
        ) -> list[dict]:
            rows = super().get_market_master(market_date, markets, max_pages=max_pages)
            rows.append(
                {
                    "ticker": "005935", "name": "삼성전자우", "market": "KOSPI",
                    "market_cap": 1_000 * WON_PER_EOK, "sector": "반도체", "change_1d_pct": 1.0,
                }
            )
            return rows

        def get_daily_market_data(self, ticker: str, start_date: date, end_date: date) -> list[dict]:
            source_ticker = "000001" if ticker == "005935" else ticker
            return MockKRXCollector().get_daily_market_data(source_ticker, start_date, end_date)

        def get_investor_trading_value(self, ticker: str, start_date: date, end_date: date) -> list[dict]:
            source_ticker = "000001" if ticker == "005935" else ticker
            return MockKRXCollector().get_investor_trading_value(source_ticker, start_date, end_date)

        def get_stock_profile(self, ticker: str, *, cache_date: date) -> dict:
            if ticker == "005935":
                profile = super().get_stock_profile("000001", cache_date=cache_date)
                profile.update({"name": "삼성전자우", "is_common_stock": False})
                return profile
            return super().get_stock_profile(ticker, cache_date=cache_date)

    class RecordingDartCollector:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def get_company_events(self, ticker: str, **kwargs: object) -> dict[str, object]:
            self.calls.append({"ticker": ticker, **kwargs})
            return {
                "available": True,
                "overhang_safe": True,
                "shareholder_event": False,
                "shareholder_event_summary": "",
            }

    naver = PreferredNaverCollector()
    dart = RecordingDartCollector()

    bundle = build_live_bundle(
        naver_collector=naver,
        dart_collector=dart,
        market_date=MARKET_DATE,
        source="naver",
        config=RadarConfig(cache_dir=tmp_path / "cache", opendart_api_key=None),
    )

    assert "005935" in {stock["ticker"] for stock in bundle["stocks"]}
    assert "005935" not in {call["ticker"] for call in dart.calls}
    assert bundle["collection_stats"]["exclusions"]["common_stock"] == 1


def test_historical_cutoff_uses_cutoff_daily_change_not_current_naver_quote() -> None:
    days = _trading_days(MARKET_DATE, 12)
    raw_daily = [
        {
            "date": day.isoformat(),
            "open": 100 + index * 2,
            "high": 102 + index * 2,
            "low": 99 + index * 2,
            "close": 100 + index * 2,
            "volume": 1_000,
            "trading_value": 10 * WON_PER_EOK,
            "market_cap": 1_000 * WON_PER_EOK,
        }
        for index, day in enumerate(days)
    ]
    daily = _daily_rows(raw_daily)
    master = {"ticker": "000010", "name": "컷오프전자", "market": "KOSPI"}
    naver_row = {"sector": "반도체", "change_1d_pct": 91.0}

    historical = _build_stock_features(master, daily, {}, {}, naver_row, end_index=10)
    current = _build_stock_features(master, daily, {}, {}, naver_row)

    assert historical is not None and current is not None
    expected_cutoff_change = round((daily[10]["close"] / daily[9]["close"] - 1) * 100, 4)
    assert historical["change_1d_pct"] == expected_cutoff_change
    assert current["change_1d_pct"] == 91.0

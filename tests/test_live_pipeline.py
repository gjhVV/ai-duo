from __future__ import annotations

from datetime import date, timedelta
import json
import logging
import threading
import time

from k_bottom_radar import cli
from k_bottom_radar.models import RadarSnapshot
from k_bottom_radar.pipeline import (
    WON_PER_EOK,
    _build_stock_features,
    _assign_sector_context,
    _make_backtest_periods,
    _daily_rows,
    build_peak_exit_snapshot,
    build_live_bundle,
    build_lookup_snapshot,
    passes_smart_flow_cutoff,
)
import k_bottom_radar.pipeline as pipeline_module
import k_bottom_radar.analysis.t0_pattern as t0_pattern_module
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
        self.daily_calls: list[str] = []
        self.profile_calls: list[str] = []
        self.flow_calls: list[tuple[str, int]] = []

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
        self.daily_calls.append(ticker)
        return self.data_collector.get_daily_market_data(ticker, start_date, end_date)

    def get_investor_trading_value(
        self, ticker: str, start_date: date, end_date: date, *, max_pages: int = 1
    ) -> list[dict]:
        self.flow_calls.append((ticker, max_pages))
        return self.data_collector.get_investor_trading_value(ticker, start_date, end_date)

    def get_index_daily_market_data(self, market: str, start_date: date, end_date: date) -> list[dict]:
        return self.data_collector.get_index_daily_market_data(market, start_date, end_date)

    def get_stock_profile(self, ticker: str, *, cache_date: date) -> dict:
        self.profile_calls.append(ticker)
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
    naver = MockNaverCollector()
    bundle = build_live_bundle(
        krx_collector=MockKRXCollector(),
        naver_collector=naver,
        market_date=MARKET_DATE,
        markets="KOSPI,KOSDAQ",
        source="krx",
        config=RadarConfig(
            opendart_api_key=None,
            min_candidate_score=0,
            max_candidate_low_distance_pct=100,
            max_candidate_high_distance_pct=0,
            require_positive_smart_flow=False,
        ),
    )
    follower_stock = next(stock for stock in bundle["stocks"] if stock["ticker"] == "000002")
    assert follower_stock["flow_20d"]["divergence_detected"] is True
    assert follower_stock["relative_strength_20d_pct"] is not None
    assert bundle["market_regime"] == "BULL"
    assert score_stage3(follower_stock).details["flow_price_divergence"] == 8.0
    # The CLI should re-derive this contract field even if an input bundle has
    # a stale false flag while its price and cumulative-flow series diverge.
    follower_stock["flow_20d"]["divergence_detected"] = False

    snapshot = cli._build_snapshot(
        bundle, min_score=0, config=RadarConfig(require_positive_smart_flow=False)
    )

    assert isinstance(snapshot, RadarSnapshot)
    assert snapshot.meta.data_mode == "live"
    assert snapshot.meta.data_sources == ["pykrx", "naver_stock_api"]
    assert snapshot.meta.market_date == MARKET_DATE
    assert snapshot.meta.market_regime == "BULL"
    assert snapshot.meta.effective_min_score == 0
    assert snapshot.meta.universe_count == 3
    assert bundle["reference_observations"]
    assert bundle["backtest_periods"]
    assert bundle["backtest_lookback_label"] == "70·95·120·145·170거래일 전 워크포워드 컷오프 검증"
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
    assert follower.relative_strength_20d_pct is not None
    assert len(follower.price_series) == 20
    peak_calls_before = (len(naver.daily_calls), len(naver.flow_calls), len(naver.profile_calls))
    peak_snapshot = build_peak_exit_snapshot(bundle)
    assert len(peak_snapshot.peak_metrics) == 8
    assert len(peak_snapshot.strategy_backtests) == 5
    assert peak_calls_before == (len(naver.daily_calls), len(naver.flow_calls), len(naver.profile_calls))


def test_live_pipeline_scores_t0_only_after_sector_context_is_ready(monkeypatch) -> None:
    observed_contexts = []
    original_score = t0_pattern_module.score_t0_launch_match

    def track_context(stock, *args, **kwargs):
        context = stock.get("sector_context")
        observed_contexts.append(dict(context) if isinstance(context, dict) else None)
        return original_score(stock, *args, **kwargs)

    monkeypatch.setattr(t0_pattern_module, "score_t0_launch_match", track_context)
    bundle = build_live_bundle(
        krx_collector=MockKRXCollector(),
        naver_collector=MockNaverCollector(),
        market_date=MARKET_DATE,
        markets="KOSPI,KOSDAQ",
        source="krx",
        config=RadarConfig(
            opendart_api_key=None,
            min_candidate_score=0,
            max_candidate_low_distance_pct=100,
            max_candidate_high_distance_pct=0,
            require_positive_smart_flow=False,
        ),
    )

    assert observed_contexts
    assert all(context and context.get("leader_name") for context in observed_contexts)
    assert all(stock.get("t0_match_score") is not None for stock in bundle["stocks"])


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
            "--source", "naver", "--workers", "2", "--full-history",
            "--min-score", "0", "--min-price", "0", "--min-rs", "-12",
            "--output", str(output), "--lookup-output", str(tmp_path / "lookup.json"),
        ]
    )

    assert exit_code == 0
    assert observed["market_date"] == MARKET_DATE
    assert observed["markets"] == "KOSPI,KOSDAQ"
    assert observed["max_stocks"] == 3
    assert observed["workers"] == 2
    assert observed["full_history"] is True
    assert observed["min_score"] == 0
    assert observed["config"].min_price_won == 0
    assert observed["config"].min_candidate_rs_20d_pct == -12
    assert observed["cache_dir"] == str(tmp_path / "cache")
    assert observed["source"] == "naver"
    assert observed["disable_dart"] is True
    assert observed["include_undersized_common"] is True
    snapshot = cli.validate_command(output)
    assert snapshot.meta.data_mode == "live"
    assert snapshot.meta.data_sources == ["naver_stock_api"]
    assert naver.market_master_calls[0]["max_pages"] == 1
    assert len(snapshot.candidates) == 1
    assert snapshot.candidates[0].ticker == "000002"
    assert "Skipping 000003" in caplog.text
    assert "Stage 1 exclusions=" in capsys.readouterr().err


def test_cli_rejects_negative_minimum_price(tmp_path, capsys) -> None:
    output = tmp_path / "negative-min-price.json"
    result = cli.main(["run", "--output", str(output), "--min-price", "-1"])
    assert result == 2
    assert not output.exists()
    assert "min_price" in capsys.readouterr().err


def test_cli_min_price_option_blocks_a_coin_stock_only_when_enabled(tmp_path) -> None:
    source = json.loads(cli.SAMPLE_PATH.read_text(encoding="utf-8"))
    stock = source["candidates"][0]
    stock.update({
        "current_price": 946,
        "market_cap_eok": 1_000,
        "avg_value_20d_eok": 10,
        "dist_from_52w_high_pct": -10,
        "normal_listing": True,
        "is_common_stock": True,
        "consecutive_operating_loss_years": 0,
        "capital_impaired": False,
        "debt_ratio_pct": 100,
        "overhang_safe": True,
    })
    bundle = {
        "market_date": "2026-12-22",
        "data_mode": "live",
        "data_sources": ["mock"],
        "universe_count": 1,
        "stocks": [stock],
    }
    input_path = tmp_path / "coin-stock.json"
    input_path.write_text(json.dumps(bundle), encoding="utf-8")
    unfiltered_path = tmp_path / "unfiltered.json"
    filtered_path = tmp_path / "filtered.json"

    assert cli.main([
        "run", "--input", str(input_path), "--output", str(unfiltered_path),
        "--min-score", "0", "--min-price", "0",
    ]) == 0
    assert cli.main([
        "run", "--input", str(input_path), "--output", str(filtered_path),
        "--min-score", "0", "--min-price", "1000",
    ]) == 0

    unfiltered = cli.validate_command(unfiltered_path)
    filtered = cli.validate_command(filtered_path)
    assert unfiltered.meta.passed_stage1_count == 1
    assert filtered.meta.passed_stage1_count == 0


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


def test_sector_leader_prefers_near_high_strength_and_normalizes_range_gap() -> None:
    entries = [
        {
            "stock": {
                "ticker": "000001", "name": "큰비강세", "sector": "전자",
                "market_cap_eok": 10_000, "current_price": 100,
                "week52_low": 50, "week52_high": 200,
                "dist_from_52w_low_pct": 100, "dist_from_52w_high_pct": -50,
            }
        },
        {
            "stock": {
                "ticker": "000002", "name": "강세대장", "sector": "전자",
                "market_cap_eok": 5_000, "current_price": 190,
                "week52_low": 100, "week52_high": 200,
                "dist_from_52w_low_pct": 90, "dist_from_52w_high_pct": -5,
            }
        },
        {
            "stock": {
                "ticker": "000003", "name": "후발", "sector": "전자",
                "market_cap_eok": 1_000, "current_price": 110,
                "week52_low": 100, "week52_high": 200,
                "dist_from_52w_low_pct": 10, "dist_from_52w_high_pct": -45,
            }
        },
        {
            "stock": {
                "ticker": "000004", "name": "폴백대장", "sector": "기계",
                "market_cap_eok": 3_000, "current_price": 100,
                "week52_low": 80, "week52_high": 150,
                "dist_from_52w_low_pct": 25, "dist_from_52w_high_pct": -33,
            }
        },
        {
            "stock": {
                "ticker": "000005", "name": "폴백소형", "sector": "기계",
                "market_cap_eok": 500, "current_price": 100,
                "week52_low": 70, "week52_high": 150,
                "dist_from_52w_low_pct": 42, "dist_from_52w_high_pct": -33,
            }
        },
    ]

    _assign_sector_context(entries)

    electronics = entries[:3]
    assert {entry["stock"]["sector_context"]["leader_ticker"] for entry in electronics} == {"000002"}
    follower_context = entries[2]["stock"]["sector_context"]
    assert follower_context["catchup_gap_pct"] == 80.0
    assert all(0 <= entry["stock"]["sector_context"]["catchup_gap_pct"] <= 100 for entry in entries)
    assert entries[3]["stock"]["sector_context"]["leader_ticker"] == "000004"


def test_quarterly_financials_are_requested_only_for_scoring_survivors() -> None:
    class QuarterlyNaverCollector(MockNaverCollector):
        def __init__(self) -> None:
            super().__init__()
            self.fail_profile_ticker = None
            self.quarter_calls: list[str] = []

        def get_stock_profile(self, ticker: str, *, cache_date: date) -> dict:
            profile = super().get_stock_profile(ticker, cache_date=cache_date)
            if ticker == "000003":
                profile["debt_ratio_pct"] = 1_000
            return profile

        def get_quarterly_financial_metrics(self, ticker: str, *, cache_date: date) -> dict:
            self.quarter_calls.append(ticker)
            if ticker == "000002":
                return {
                    "op_margin_change_qoq_pct": 5.0,
                    "quarterly_turnaround": True,
                    "quarterly_trend": [{
                        "period": "2026.09", "revenue_eok": 1500,
                        "op_profit_eok": 100, "op_margin_pct": 6.7,
                        "is_consensus": False,
                    }],
                }
            return {"op_margin_change_qoq_pct": None, "quarterly_turnaround": False}

    naver = QuarterlyNaverCollector()
    bundle = build_live_bundle(
        krx_collector=MockKRXCollector(),
        naver_collector=naver,
        market_date=MARKET_DATE,
        markets="KOSPI,KOSDAQ",
        max_stocks=3,
        source="krx",
        disable_dart=True,
        config=RadarConfig(
            min_candidate_score=0,
            max_candidate_low_distance_pct=100,
            max_candidate_high_distance_pct=0,
            require_positive_smart_flow=False,
            opendart_api_key=None,
        ),
    )

    assert set(naver.quarter_calls) == {"000001", "000002"}
    enriched = next(stock for stock in bundle["stocks"] if stock["ticker"] == "000002")
    assert enriched["op_margin_change_qoq_pct"] == 5.0
    assert enriched["quarterly_turnaround"] is True
    assert enriched["earnings_turnaround"] is True
    assert enriched["quarterly_trend"][0]["period"] == "2026.09"


def test_naver_live_sampling_balances_max_stocks_across_markets() -> None:
    krx = MockKRXCollector()
    krx.specs["000004"] = {
        "name": "추가코스닥", "market": "KOSDAQ", "low": 60, "price": 90, "high": 120, "cap": 800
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
                "recent_disclosures": [{
                    "date": "2026-12-01", "title": "공급계약", "category": "catalyst",
                    "url": "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20261201000001",
                }],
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

    assert "005935" not in {stock["ticker"] for stock in bundle["stocks"]}
    assert "005935" not in naver.daily_calls
    assert "005935" not in naver.profile_calls
    assert "005935" not in {ticker for ticker, _ in naver.flow_calls}
    assert "005935" not in {call["ticker"] for call in dart.calls}
    assert bundle["collection_stats"]["exclusions"]["common_stock"] == 1
    assert all(entry["recent_disclosures"][0]["category"] == "catalyst" for entry in bundle["stocks"])


def test_two_pass_collection_skips_enrichment_for_small_and_low_liquidity_stocks(tmp_path) -> None:
    class TwoPassNaver:
        def __init__(self) -> None:
            self.rows = [
                ("000001", "양호전자", 1_000, "good"),
                ("005935", "샘플전자우", 1_000, "good"),
                ("000002", "초소형기업", 100, "good"),
                ("000003", "저유동기업", 1_000, "low_value"),
                ("000004", "무거래기업", 1_000, "zero_volume"),
            ]
            self.daily_calls: list[str] = []
            self.flow_calls: list[str] = []
            self.profile_calls: list[str] = []

        def get_market_master(self, market_date, markets, *, max_pages=1000):
            return [
                {
                    "ticker": ticker, "name": name, "market": "KOSPI",
                    "market_cap": cap * WON_PER_EOK, "current_price": 1_000,
                    "change_1d_pct": 1.25, "sector": "전자",
                }
                for ticker, name, cap, _ in self.rows
            ]

        def get_daily_market_data(self, ticker, start_date, end_date):
            self.daily_calls.append(ticker)
            kind = next(kind for code, _, _, kind in self.rows if code == ticker)
            cap = next(cap for code, _, cap, _ in self.rows if code == ticker)
            values = []
            for index in range(30):
                day = end_date - timedelta(days=29 - index)
                volume = 0 if kind == "zero_volume" and index == 29 else 1_000
                value = WON_PER_EOK if kind == "low_value" else 10 * WON_PER_EOK
                values.append({
                    "date": day.isoformat(), "open": 100, "high": 101, "low": 99,
                    "close": 100 + index, "volume": volume, "trading_value": value,
                    "market_cap": cap * WON_PER_EOK,
                })
            return values

        def get_investor_trading_value(self, ticker, start_date, end_date, *, max_pages=1):
            self.flow_calls.append(ticker)
            return []

        def get_stock_profile(self, ticker, *, cache_date):
            self.profile_calls.append(ticker)
            return {
                "ticker": ticker, "sector": "전자", "is_common_stock": True,
                "debt_ratio_pct": 100, "week52_low": 80, "week52_high": 150,
            }

        def get_index_daily_market_data(self, market, start_date, end_date):
            return []

    class RecordingDart:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def get_company_events(self, ticker, **kwargs):
            self.calls.append(ticker)
            return {"available": True, "overhang_safe": True, "shareholder_event": False}

    naver = TwoPassNaver()
    dart = RecordingDart()
    bundle = build_live_bundle(
        naver_collector=naver,
        dart_collector=dart,
        market_date=MARKET_DATE,
        markets="KOSPI",
        source="naver",
        workers=4,
        config=RadarConfig(min_market_cap_eok=800, min_avg_value_20d_eok=5),
    )

    assert set(naver.daily_calls) == {"000001", "000003", "000004"}
    assert naver.flow_calls == ["000001"]
    assert naver.profile_calls == ["000001"]
    assert dart.calls == ["000001"]
    assert bundle["universe_count"] == 5
    assert bundle["collection_stats"]["exclusions"]["common_stock"] == 1
    assert bundle["collection_stats"]["exclusions"]["market_cap_ok"] == 1
    assert bundle["collection_stats"]["exclusions"]["price_ok"] == 0
    assert bundle["collection_stats"]["exclusions"]["liquidity_ok"] == 1
    assert bundle["collection_stats"]["exclusions"]["normal_listing"] == 1

    lookup_only = {row["ticker"]: row for row in bundle["lookup_only_stocks"]}
    assert set(lookup_only) == {"005935", "000002", "000003", "000004"}
    assert lookup_only["005935"]["current_price"] == 1_000
    assert "보통주 외" in lookup_only["005935"]["stage1_failed_reasons"][0]
    assert lookup_only["000002"]["market_cap_eok"] == 100
    assert lookup_only["000003"]["avg_value_20d_eok"] < 5
    assert lookup_only["000004"]["recent_closes"]

    calls_before_lookup = (len(naver.daily_calls), len(naver.flow_calls), len(naver.profile_calls), len(dart.calls))
    radar = cli._build_snapshot(bundle, min_score=0, config=RadarConfig(min_market_cap_eok=800))
    lookup = build_lookup_snapshot(bundle, radar, config=RadarConfig(min_market_cap_eok=800))
    calls_after_lookup = (len(naver.daily_calls), len(naver.flow_calls), len(naver.profile_calls), len(dart.calls))
    assert calls_after_lookup == calls_before_lookup
    assert lookup.meta.total_stocks == 5
    lookup_rows = {item.ticker: item for item in lookup.stocks}
    assert set(lookup_rows) == {"000001", "005935", "000002", "000003", "000004"}
    assert all(lookup_rows[ticker].selection_status == "STAGE1_FAILED" for ticker in lookup_only)
    lookup_path = tmp_path / "stock_lookup.json"
    pipeline_module.write_lookup_snapshot(lookup, lookup_path)
    written_rows = json.loads(lookup_path.read_text(encoding="utf-8"))["stocks"]
    small_cap_row = next(row for row in written_rows if row["ticker"] == "000002")
    assert small_cap_row["market_cap_eok"] == 100
    assert small_cap_row["current_price"] == 1_000
    assert small_cap_row["selection_status"] == "STAGE1_FAILED"

    expanded_naver = TwoPassNaver()
    expanded_dart = RecordingDart()
    expanded_bundle = build_live_bundle(
        naver_collector=expanded_naver,
        dart_collector=expanded_dart,
        market_date=MARKET_DATE,
        markets="KOSPI",
        source="naver",
        workers=2,
        include_undersized_common=True,
        config=RadarConfig(
            min_market_cap_eok=800, min_avg_value_20d_eok=5,
            min_candidate_score=0, require_positive_smart_flow=False,
        ),
    )
    assert "000002" in expanded_naver.daily_calls
    assert "000002" in expanded_naver.flow_calls
    assert "000002" in expanded_naver.profile_calls
    assert "000002" in expanded_dart.calls
    assert "005935" not in expanded_naver.daily_calls
    assert expanded_bundle["collection_stats"]["exclusions"]["market_cap_ok"] == 1
    undersized_stock = next(
        stock for stock in expanded_bundle["stocks"] if stock["ticker"] == "000002"
    )
    assert pipeline_module.score_candidate(undersized_stock, RadarConfig())["total_score"] == 0.0
    expanded_snapshot = cli._build_snapshot(
        expanded_bundle, min_score=0,
        config=RadarConfig(min_market_cap_eok=800, min_candidate_score=0),
    )
    assert "000002" not in {candidate.ticker for candidate in expanded_snapshot.candidates}
    expanded_lookup = build_lookup_snapshot(
        expanded_bundle, expanded_snapshot,
        config=RadarConfig(min_market_cap_eok=800, min_candidate_score=0),
    )
    reference = next(item for item in expanded_lookup.stocks if item.ticker == "000002")
    assert reference.selection_status == "STAGE1_FAILED"
    assert reference.stage1_passed is False
    assert reference.rank is None
    assert reference.total_score > 0
    assert any(score > 0 for score in reference.scores.model_dump().values())
    assert reference.evidence_reasons


def test_industry_code_uses_shared_name_map_then_code_fallback() -> None:
    class CodeNaverCollector(MockNaverCollector):
        def __init__(self) -> None:
            super().__init__()
            self.fail_profile_ticker = None
            self.industry_map_calls = 0
            self.data_collector.specs["000004"] = {
                "name": "신규산업기업", "market": "KOSDAQ", "low": 30,
                "price": 40, "high": 50, "cap": 900,
            }

        def get_industry_map(self, cache_date: date) -> dict[str, str]:
            self.industry_map_calls += 1
            return {"0278": "반도체와반도체장비"}

        def get_stock_profile(self, ticker: str, *, cache_date: date) -> dict:
            profile = super().get_stock_profile(ticker, cache_date=cache_date)
            industry_codes = {
                "000001": "278", "000002": "288", "000003": "324", "000004": "999",
            }
            profile.update({"sector": None, "industry_code": industry_codes[ticker]})
            return profile

    naver = CodeNaverCollector()
    bundle = build_live_bundle(
        naver_collector=naver,
        market_date=MARKET_DATE,
        markets="KOSPI,KOSDAQ",
        source="naver",
        config=RadarConfig(opendart_api_key=None),
    )

    sectors = {stock["ticker"]: stock["sector"] for stock in bundle["stocks"]}
    assert naver.industry_map_calls == 1
    assert sectors == {
        "000001": "반도체와반도체장비",
        "000002": "건강관리기술",
        "000003": "상업서비스와공급품",
        "000004": "업종#999",
    }


def test_naver_trend_is_one_page_by_default_and_expands_only_reference_samples() -> None:
    krx = MockKRXCollector()
    krx.specs["000004"] = {
        "name": "중간반등전자", "market": "KOSDAQ", "low": 100,
        "price": 180, "high": 200, "cap": 900,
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

    initial_calls = [call for call in naver.flow_calls if call[1] == 1]
    expanded_calls = [call for call in naver.flow_calls if call[1] > 1]
    assert len(initial_calls) == 4
    assert {ticker for ticker, _ in expanded_calls} == {"000001", "000002", "000003"}
    assert ("000004", 10) not in expanded_calls
    assert bundle["reference_groups"]["winners"] == 1

    full_naver = MockNaverCollector()
    full_naver.fail_profile_ticker = None
    full_naver.data_collector = krx
    build_live_bundle(
        naver_collector=full_naver,
        market_date=MARKET_DATE,
        markets="KOSPI,KOSDAQ",
        max_stocks=4,
        source="naver",
        full_history=True,
        config=RadarConfig(opendart_api_key=None),
    )
    assert len(full_naver.flow_calls) == 4
    assert set(full_naver.flow_calls) == {
        (ticker, 10) for ticker in ("000001", "000002", "000003", "000004")
    }


def test_parallel_collection_matches_sequential_order_and_content() -> None:
    class SlowNaverCollector(MockNaverCollector):
        def __init__(self) -> None:
            super().__init__()
            self.fail_profile_ticker = None
            self.lock = threading.Lock()
            self.active = 0
            self.max_active = 0

        def get_daily_market_data(self, ticker: str, start_date: date, end_date: date) -> list[dict]:
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            try:
                time.sleep(0.02)
                return super().get_daily_market_data(ticker, start_date, end_date)
            finally:
                with self.lock:
                    self.active -= 1

    sequential_naver = SlowNaverCollector()
    parallel_naver = SlowNaverCollector()
    sequential = build_live_bundle(
        naver_collector=sequential_naver,
        market_date=MARKET_DATE,
        markets="KOSPI,KOSDAQ",
        source="naver",
        workers=1,
        config=RadarConfig(opendart_api_key=None),
    )
    parallel = build_live_bundle(
        naver_collector=parallel_naver,
        market_date=MARKET_DATE,
        markets="KOSPI,KOSDAQ",
        source="naver",
        workers=4,
        config=RadarConfig(opendart_api_key=None),
    )

    assert sequential == parallel
    assert sequential_naver.max_active == 1
    assert parallel_naver.max_active > 1


def test_backtest_periods_apply_final_candidate_cutoffs(monkeypatch) -> None:
    from k_bottom_radar import pipeline as pipeline_module

    distances = {
        "000001": (20.0, -20.0, 60.0, 1.0, -1.0, 0.0),
        "000002": (20.0, -20.0, 60.0, -1.0, 1.0, 0.0),
        "000003": (20.0, -20.0, 60.0, -1.0, -1.0, 0.0),
        "000004": (20.0, -20.0, 49.0, 1.0, 1.0, 0.0),
        "000005": (36.0, -20.0, 60.0, 1.0, 1.0, 0.0),
        "000006": (20.0, -14.0, 60.0, 1.0, 1.0, 0.0),
        "000007": (20.0, -20.0, 60.0, 1.0, 1.0, -16.0),
    }

    def fake_features(master, daily, flow_by_day, profile, naver_row, *, end_index=None):
        low_distance, high_distance, _, flow20, flow5, relative_strength = distances[master["ticker"]]
        return {
            "ticker": master["ticker"], "name": master["ticker"], "sector": "전자",
            "market_cap_eok": 1_000, "dist_from_52w_low_pct": low_distance,
            "dist_from_52w_high_pct": high_distance,
            "relative_strength_20d_pct": relative_strength,
            "flow_20d": {"foreign_eok": flow20, "inst_eok": 0.0},
            "smart_money_5d_eok": flow5,
        }

    def fake_score(stock, config):
        return {"passed": True, "total_score": distances[stock["ticker"]][2]}

    monkeypatch.setattr(pipeline_module, "_build_stock_features", fake_features)
    monkeypatch.setattr(pipeline_module, "score_candidate", fake_score)
    days = _trading_days(MARKET_DATE, 350)
    entries = []
    for ticker in distances:
        entries.append({
            "master": {"ticker": ticker, "name": ticker, "market": "KOSPI"},
            "daily": [
                {"date": day, "close": 100, "high": 101, "low": 99}
                for day in days
            ],
            "flows": {day: {} for day in days}, "profile": {}, "naver_row": {},
        })

    periods = _make_backtest_periods(entries, {}, config=RadarConfig())

    assert len(periods) == 5
    assert all(
        [pick["ticker"] for pick in period["picks"]] == ["000001", "000002"]
        for period in periods
    )


def test_backtest_only_applies_flow_cutoff_when_anchor_window_has_flow_records(monkeypatch) -> None:
    from k_bottom_radar import pipeline as pipeline_module

    def fake_features(master, daily, flow_by_day, profile, naver_row, *, end_index=None):
        bars = daily[:end_index + 1]
        anchor_window = [row["date"] for row in bars[-20:]]
        foreign = sum(flow_by_day.get(day, {}).get("foreign", 0.0) for day in anchor_window)
        institutional = sum(flow_by_day.get(day, {}).get("institutional", 0.0) for day in anchor_window)
        five_day = sum(
            flow_by_day.get(day, {}).get("foreign", 0.0)
            + flow_by_day.get(day, {}).get("institutional", 0.0)
            for day in anchor_window[-5:]
        )
        return {
            "ticker": master["ticker"], "name": master["name"], "sector": "전자",
            "market_cap_eok": 1_000, "avg_value_20d_eok": 10,
            "normal_listing": True, "is_common_stock": True,
            "consecutive_operating_loss_years": 0, "capital_impaired": False,
            "debt_ratio_pct": 100, "overhang_safe": True,
            "dist_from_52w_low_pct": 20, "dist_from_52w_high_pct": -20,
            "relative_strength_20d_pct": 0,
            "flow_20d": {"foreign_eok": foreign, "inst_eok": institutional},
            "smart_money_5d_eok": five_day,
        }

    monkeypatch.setattr(pipeline_module, "_build_stock_features", fake_features)
    monkeypatch.setattr(
        pipeline_module, "score_candidate",
        lambda stock, config: {"passed": True, "total_score": 40.0},
    )
    days = _trading_days(MARKET_DATE, 350)
    daily = [{"date": day, "close": 100, "high": 101, "low": 99} for day in days]
    base_entry = {
        "master": {"ticker": "000001", "name": "검증기업", "market": "KOSPI"},
        "daily": daily, "profile": {}, "naver_row": {},
    }
    config = RadarConfig(min_candidate_score=50, max_candidates_per_sector=0)

    no_flow_periods = _make_backtest_periods(
        [{**base_entry, "flows": {}}], {}, config=config,
    )
    assert len(no_flow_periods) == 5
    assert all(period["picks"][0]["ticker"] == "000001" for period in no_flow_periods)

    negative_flows = {day: {"foreign": -10.0, "institutional": -5.0} for day in days}
    negative_periods = _make_backtest_periods(
        [{**base_entry, "flows": negative_flows}], {},
        config=RadarConfig(min_candidate_score=0, max_candidates_per_sector=0),
    )
    assert negative_periods == []


def test_smart_flow_cutoff_accepts_recent_reversal_and_can_be_disabled() -> None:
    assert passes_smart_flow_cutoff({
        "flow_20d": {"foreign_eok": -2.0, "inst_eok": 1.0},
        "smart_money_5d_eok": 0.1,
    })
    assert not passes_smart_flow_cutoff({
        "flow_20d": {"foreign_eok": -2.0, "inst_eok": 1.0},
        "smart_money_5d_eok": -0.1,
    })
    assert passes_smart_flow_cutoff({
        "flow_20d": {"foreign_eok": -2.0, "inst_eok": 1.0},
        "price_series": [
            {"cum_smart_flow_eok": float(index)} for index in range(10)
        ],
    })
    assert passes_smart_flow_cutoff(
        {"flow_20d": {"foreign_eok": -2.0, "inst_eok": 1.0}},
        RadarConfig(require_positive_smart_flow=False),
    )


def test_build_stock_features_calculates_five_day_smart_flow() -> None:
    days = _trading_days(MARKET_DATE, 12)
    daily = _daily_rows([
        {
            "date": day.isoformat(),
            "open": 100,
            "high": 101,
            "low": 99,
            "close": 100,
            "volume": 1_000,
            "trading_value": 10 * WON_PER_EOK,
            "market_cap": 1_000 * WON_PER_EOK,
        }
        for day in days
    ])
    flows = {
        day: {"foreign": 2.0, "institutional": -0.5, "individual": 0.0}
        for day in days[-5:]
    }

    stock = _build_stock_features(
        {"ticker": "000010", "name": "수급테스트", "market": "KOSPI"},
        daily,
        flows,
        {},
        {},
    )

    assert stock is not None
    assert stock["smart_money_5d_eok"] == 7.5
    assert stock["avg_range_20d_pct"] == 2.0
    assert stock["vol_dryup_10_60_ratio"] == 1.0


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

"""Network-free Phase 5 bootstrap replay and ML guardrail tests."""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path

import pytest

from k_bottom_radar import cli
from k_bottom_radar.config import RadarConfig
from k_bottom_radar.ml.bootstrap import _industry_name, run_ml_bootstrap
from k_bottom_radar.ml.ledger import load_ledger, upsert_ledger_entries
from k_bottom_radar.ml.trainer import train_and_predict
from k_bottom_radar.ml_models import FEATURE_NAMES, LedgerEntry, MLFeatureVector, MLModelArtifact
from k_bottom_radar.models import RadarSnapshot
from k_bottom_radar.collectors.naver import WICS_UPJONG_NAMES
import k_bottom_radar.ml.bootstrap as bootstrap_module


ROOT = Path(__file__).resolve().parents[1]
RADAR_SAMPLE = ROOT / "data/radar_snapshot.sample.json"
END_DAY = date(2026, 12, 22)
WON_PER_EOK = 100_000_000


def _trading_days(end: date, count: int) -> list[date]:
    rows: list[date] = []
    current = end
    while len(rows) < count:
        if current.weekday() < 5:
            rows.append(current)
        current -= timedelta(days=1)
    return list(reversed(rows))


class ReplayKRX:
    def __init__(self) -> None:
        self.days = _trading_days(END_DAY, 400)
        self.offset = 70
        self.anchor = len(self.days) - self.offset - 1

    def get_market_master(self, market_date: date) -> list[dict[str, str]]:
        return [
            {"ticker": "000001", "name": "대장전자", "market": "KOSPI"},
            {"ticker": "000002", "name": "후발전자", "market": "KOSPI"},
        ]

    def get_daily_market_data(self, ticker: str, start_date: date, end_date: date) -> list[dict]:
        rows = []
        for index, day in enumerate(self.days):
            close = 110 if index == self.anchor + 20 else 115 if index == self.anchor + 60 else 100
            high = 130 if index == self.anchor + 8 else 110
            rows.append(
                {
                    "date": day.isoformat(),
                    "open": close,
                    "high": high,
                    "low": 90 if index <= self.anchor else 95,
                    "close": close,
                    "volume": 3_000 if index == self.anchor else 1_000,
                    "trading_value": 10 * WON_PER_EOK,
                    "market_cap": 1_000 * WON_PER_EOK,
                }
            )
        return [row for row in rows if start_date <= date.fromisoformat(row["date"]) <= end_date]

    def get_investor_trading_value(self, ticker: str, start_date: date, end_date: date) -> list[dict]:
        return [
            {
                "date": day.isoformat(),
                "foreign": 100_000_000,
                "institutional": 50_000_000,
                "individual": -150_000_000,
            }
            for day in self.days
            if start_date <= day <= end_date
        ]


class ReplayNaver:
    def __init__(self) -> None:
        self.profile_calls: list[str] = []
        self.trend_pages: list[int] = []
        self.market_data = ReplayKRX()

    def get_market_master(
        self, market_date: date, markets: tuple[str, ...], *, max_pages: int = 1000
    ) -> list[dict]:
        return [
            row for market in markets
            for row in self.get_market_stocks(market, cache_date=market_date, max_pages=max_pages)
        ]

    def get_market_stocks(self, market: str, *, cache_date: date, max_pages: int = 1000) -> list[dict]:
        return [
            {"ticker": code, "name": name, "market": market, "sector": "전자"}
            for code, name in (("000001", "대장전자"), ("000002", "후발전자"))
        ]

    def get_stock_profile(
        self, ticker: str, *, cache_date: date, include_finance: bool = True
    ) -> dict:
        assert include_finance is False
        self.profile_calls.append(ticker)
        return {
            "name": "대장전자" if ticker == "000001" else "후발전자",
            "sector": "전자",
            "is_common_stock": True,
            "security_type": "common",
            "normal_listing": True,
            "pbr": 2.0,
            "roe_pct": 20.0,
            "debt_ratio_pct": 999.0,
            "op_margin_pct": 18.0,
            "earnings_turnaround": True,
            "yoy_op_profit_growth_pct": 100.0,
        }

    def get_industry_map(self, cache_date: date) -> dict[str, str]:
        return {}

    def get_daily_market_data(self, ticker: str, start_date: date, end_date: date) -> list[dict]:
        return self.market_data.get_daily_market_data(ticker, start_date, end_date)

    def get_investor_trading_value(
        self, ticker: str, start_date: date, end_date: date, *, max_pages: int = 1
    ) -> list[dict]:
        self.trend_pages.append(max_pages)
        return self.market_data.get_investor_trading_value(ticker, start_date, end_date)


class NaverBarsWithoutMarketCap(ReplayNaver):
    def get_market_stocks(self, market: str, *, cache_date: date, max_pages: int = 1000) -> list[dict]:
        return [
            {
                "ticker": code,
                "name": name,
                "market": market,
                "sector": "전자",
                "market_cap": 1_000 * WON_PER_EOK,
            }
            for code, name in (("000001", "대장전자"), ("000002", "후발전자"))
        ]

    def get_daily_market_data(self, ticker: str, start_date: date, end_date: date) -> list[dict]:
        rows = self.market_data.get_daily_market_data(ticker, start_date, end_date)
        for row in rows:
            row["market_cap"] = None
        if rows:
            rows[-1]["close"] = 200
            rows[-1]["open"] = 200
            rows[-1]["high"] = 210
        return rows


class LowZoneReplayKRX(ReplayKRX):
    def get_market_master(self, market_date: date) -> list[dict[str, str]]:
        return [
            *super().get_market_master(market_date),
            {"ticker": "000003", "name": "저시총전자", "market": "KOSPI"},
        ]

    def get_daily_market_data(self, ticker: str, start_date: date, end_date: date) -> list[dict]:
        available = [day for day in self.days if start_date <= day <= end_date]
        anchor = len(available) - 71
        rows = []
        for index, day in enumerate(available):
            if index <= anchor:
                close = 100.0
            elif ticker == "000001":
                close = 120.0 if index < anchor + 60 else 130.0
            else:
                close = 90.0 if index < anchor + 60 else 80.0
            historical = index <= anchor
            rows.append({
                "date": day.isoformat(),
                "open": close,
                "high": 160.0 if historical else close * 1.01,
                "low": 90.0 if historical else close * 0.99,
                "close": close,
                "volume": 1_000,
                "trading_value": 10 * WON_PER_EOK,
                "market_cap": (100 if ticker == "000003" else 1_000) * WON_PER_EOK,
            })
        return rows


class TwoPassReplayKRX(ReplayKRX):
    def __init__(self) -> None:
        super().__init__()
        self.trend_calls: list[tuple[str, date, date]] = []

    def get_market_master(self, market_date: date) -> list[dict[str, str]]:
        return [
            {"ticker": "000001", "name": "신고가대장", "market": "KOSPI"},
            {"ticker": "000002", "name": "저가전자", "market": "KOSPI"},
            {"ticker": "000003", "name": "시총미달", "market": "KOSPI"},
            {"ticker": "000004", "name": "비저가전자", "market": "KOSPI"},
        ]

    def get_daily_market_data(self, ticker: str, start_date: date, end_date: date) -> list[dict]:
        available = [day for day in self.days if start_date <= day <= end_date]
        rows = []
        for index, day in enumerate(available):
            if ticker == "000001":
                close, high, low, cap = 160.0, 160.0, 90.0, 2_000
            elif ticker == "000002":
                close, high, low, cap = 100.0, 160.0 if index >= 220 else 110.0, 90.0, 1_000
            elif ticker == "000003":
                close, high, low, cap = 100.0, 160.0, 90.0, 100
            else:
                close, high, low, cap = 100.0, 110.0, 90.0, 1_200
            rows.append({
                "date": day.isoformat(),
                "open": close,
                "high": high,
                "low": low,
                "close": close,
                "volume": 1_000,
                "trading_value": 10 * WON_PER_EOK,
                "market_cap": cap * WON_PER_EOK,
            })
        return rows

    def get_investor_trading_value(self, ticker: str, start_date: date, end_date: date) -> list[dict]:
        self.trend_calls.append((ticker, start_date, end_date))
        return super().get_investor_trading_value(ticker, start_date, end_date)


class TwoPassReplayNaver(ReplayNaver):
    def __init__(self, market_data: TwoPassReplayKRX) -> None:
        super().__init__()
        self.market_data = market_data
        self.trend_requests: list[tuple[str, date, date, int]] = []

    def get_market_stocks(self, market: str, *, cache_date: date, max_pages: int = 1000) -> list[dict]:
        caps = {"000001": 2_000, "000002": 1_000, "000003": 100, "000004": 1_200}
        names = {
            "000001": "신고가대장", "000002": "저가전자",
            "000003": "시총미달", "000004": "비저가전자",
        }
        return [
            {
                "ticker": ticker, "name": names[ticker], "market": market,
                "sector": "전자", "market_cap": caps[ticker] * WON_PER_EOK,
            }
            for ticker in names
        ]

    def get_stock_profile(
        self, ticker: str, *, cache_date: date, include_finance: bool = True
    ) -> dict:
        assert include_finance is False
        self.profile_calls.append(ticker)
        names = {
            "000001": "신고가대장", "000002": "저가전자",
            "000003": "시총미달", "000004": "비저가전자",
        }
        return {
            "name": names[ticker], "sector": "전자", "is_common_stock": True,
            "security_type": "common", "normal_listing": True,
        }

    def get_investor_trading_value(
        self, ticker: str, start_date: date, end_date: date, *, max_pages: int = 1
    ) -> list[dict]:
        self.trend_requests.append((ticker, start_date, end_date, max_pages))
        self.trend_pages.append(max_pages)
        return self.market_data.get_investor_trading_value(ticker, start_date, end_date)


def _run_two_pass_bootstrap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str):
    monkeypatch.setattr(
        bootstrap_module,
        "score_candidate",
        lambda stock, config: {"passed": True, "total_score": 70.0},
    )
    krx = TwoPassReplayKRX()
    naver = TwoPassReplayNaver(krx)
    observed_raw_flows: dict[str, dict] = {}
    original_assign = bootstrap_module._assign_sector_context

    def record_raw_flows(entries):
        for item in entries:
            ticker = str(item["stock"]["ticker"])
            observed_raw_flows.setdefault(ticker, item["entry"]["flows"])
        original_assign(entries)

    monkeypatch.setattr(bootstrap_module, "_assign_sector_context", record_raw_flows)
    output = tmp_path / f"{suffix}.jsonl"
    count = run_ml_bootstrap(
        output_path=output,
        markets="KOSPI",
        max_stocks=0,
        workers=1,
        offsets="70,110,210",
        min_score=99,
        top_per_offset=0,
        source="naver",
        market_date=END_DAY,
        naver_collector=naver,
        low_zone_all=True,
        config=RadarConfig(
            min_candidate_score=99,
            max_candidate_low_distance_pct=1,
            max_candidate_high_distance_pct=-80,
            max_candidates_per_sector=1,
            require_positive_smart_flow=True,
            opendart_api_key=None,
        ),
    )
    return krx, naver, observed_raw_flows, count, load_ledger(output)


def _entry(day: date, ticker: str, *, positive: bool, return60: float) -> LedgerEntry:
    return LedgerEntry(
        market_date=day,
        ticker=ticker,
        name=f"종목{ticker}",
        entry_price=10_000,
        rule_score=75,
        grade="A",
        features=MLFeatureVector(
            dist_from_52w_low_pct=10,
            dist_from_52w_high_pct=-20,
            volume_ratio_20d=1.5,
            smart_money_mcap_pct=1.0,
            twin_buy_days=5,
            divergence_detected=0,
            catchup_gap_pct=20,
            leader_dist_52w_high_pct=-5,
            pbr=1,
            roe_pct=10,
            debt_ratio_pct=50,
            op_margin_pct=8,
        ),
        return_60d_pct=return60,
        evaluated_60d_at=day + timedelta(days=1) if return60 is not None else None,
        max_return_60d_pct=20,
        min_return_60d_pct=-5,
        hit_tp1_60d=positive,
    )


def test_bootstrap_wics_fallback_covers_standard_code_range() -> None:
    assert all(str(code) in WICS_UPJONG_NAMES for code in range(261, 340))
    assert _industry_name("0278", {}) == "반도체와반도체장비"
    assert _industry_name("0324", {}) == "상업서비스와공급품"


def test_bootstrap_replay_masks_fundamentals_scores_future_and_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        bootstrap_module,
        "score_candidate",
        lambda stock, config: {"passed": True, "total_score": 70.0},
    )
    monkeypatch.setattr(bootstrap_module, "_passes_candidate_cutoffs", lambda *args, **kwargs: True)
    monkeypatch.setattr(bootstrap_module, "passes_smart_flow_cutoff", lambda *args, **kwargs: True)
    krx, naver = ReplayKRX(), ReplayNaver()
    output = tmp_path / "history/bootstrap_ledger.jsonl"

    first = run_ml_bootstrap(
        output_path=output,
        markets="KOSPI",
        max_stocks=2,
        workers=2,
        offsets="70",
        min_score=0,
        top_per_offset=2,
        source="krx",
        market_date=END_DAY,
        krx_collector=krx,
        naver_collector=naver,
        config=RadarConfig(
            min_candidate_score=0,
            max_candidate_low_distance_pct=100,
            max_candidate_high_distance_pct=0,
            require_positive_smart_flow=False,
            opendart_api_key=None,
        ),
    )
    second = run_ml_bootstrap(
        output_path=output,
        markets="KOSPI",
        max_stocks=2,
        workers=1,
        offsets="70",
        min_score=0,
        top_per_offset=2,
        source="krx",
        market_date=END_DAY,
        krx_collector=krx,
        naver_collector=naver,
        config=RadarConfig(
            min_candidate_score=0,
            max_candidate_low_distance_pct=100,
            max_candidate_high_distance_pct=0,
            require_positive_smart_flow=False,
            opendart_api_key=None,
        ),
    )

    ledger = load_ledger(output)
    assert first == second == 2
    assert len(ledger) == 2
    assert {entry.market_date for entry in ledger} == {krx.days[krx.anchor]}
    for entry in ledger:
        assert entry.features.pbr is None
        assert entry.features.roe_pct is None
        assert entry.features.debt_ratio_pct is None
        assert entry.features.op_margin_pct is None
        assert entry.return_20d_pct == pytest.approx(10.0)
        assert entry.return_60d_pct == pytest.approx(15.0)
        assert entry.max_return_60d_pct == pytest.approx(30.0)
        assert entry.min_return_60d_pct == pytest.approx(-5.0)
        assert entry.hit_tp1_60d is True
        assert entry.features.ma20_gap_pct is not None
        assert entry.features.ma20_slope_pct is not None
        assert entry.features.vol_breakout_10d == 0.0
        assert entry.features.t0_match_score is not None
    # The feature cutoff ignores the later +30% price spike at anchor+8.
    assert ledger[0].features.dist_from_52w_high_pct == pytest.approx(-9.0909, abs=0.001)
    assert naver.profile_calls.count("000001") == 2


def test_low_zone_all_records_winners_and_losers_without_score_flow_or_sector_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        bootstrap_module, "_passes_candidate_cutoffs",
        lambda *args, **kwargs: pytest.fail("low-zone mode must skip score cutoffs"),
    )
    monkeypatch.setattr(
        bootstrap_module, "passes_smart_flow_cutoff",
        lambda *args, **kwargs: pytest.fail("low-zone mode must skip flow cutoffs"),
    )
    output = tmp_path / "history/low-zone.jsonl"
    summary = tmp_path / "history/low-zone-summary.json"
    count = run_ml_bootstrap(
        output_path=output,
        markets="KOSPI",
        max_stocks=0,
        offsets="70",
        min_score=99,
        top_per_offset=0,
        source="krx",
        market_date=END_DAY,
        krx_collector=LowZoneReplayKRX(),
        naver_collector=ReplayNaver(),
        config=RadarConfig(
            min_candidate_score=99,
            max_candidate_low_distance_pct=1,
            max_candidate_high_distance_pct=-80,
            max_candidates_per_sector=1,
            require_positive_smart_flow=True,
            opendart_api_key=None,
        ),
        low_zone_all=True,
        summary_output=summary,
    )

    ledger = load_ledger(output)
    report = json.loads(summary.read_text(encoding="utf-8"))
    assert count == len(ledger) == 2
    assert {row.ticker for row in ledger} == {"000001", "000002"}
    assert "000003" not in {row.ticker for row in ledger}
    assert sorted(row.return_60d_pct for row in ledger) == pytest.approx([-20.0, 30.0])
    assert all(row.features.pbr is None and row.features.roe_pct is None for row in ledger)
    assert all(row.features.t0_match_score is not None for row in ledger)
    assert report["total_samples"] == 2
    assert report["offset_count"] == 1
    assert report["hit_rate_60d_pct"] == 50.0
    assert report["t0_top_quartile_hit_rate_60d_pct"] in (0.0, 100.0)
    assert report["periods"][0]["offset"] == 70


def test_bootstrap_two_pass_skips_trend_for_stage1_fail_and_non_low_zone_stocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, naver, raw_flows, count, ledger = _run_two_pass_bootstrap(tmp_path, monkeypatch, "two-pass")

    assert count == len(ledger) == 2
    assert {row.ticker for row in ledger} == {"000002"}
    assert naver.profile_calls == ["000001", "000002", "000004"]
    assert [request[0] for request in naver.trend_requests] == ["000002"]
    assert raw_flows["000001"] == {}
    assert raw_flows["000004"] == {}
    assert "000003" not in naver.profile_calls


def test_bootstrap_dynamic_trend_pages_keep_non_lowzone_sector_leader_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    krx, naver, _, _, ledger = _run_two_pass_bootstrap(tmp_path, monkeypatch, "dynamic-trend")

    assert len(naver.trend_requests) == 1
    ticker, trend_start, trend_end, max_pages = naver.trend_requests[0]
    assert ticker == "000002"
    assert max_pages == min(bootstrap_module.FULL_TREND_MAX_PAGES, math.ceil((110 + 30) / 50))
    available = [day for day in krx.days if END_DAY - timedelta(days=550) <= day <= END_DAY]
    oldest_anchor_day = available[len(available) - 110 - 1]
    assert trend_start == max(END_DAY - timedelta(days=550), oldest_anchor_day - timedelta(days=45))
    assert trend_end == END_DAY
    assert len(ledger) == 2
    assert all(row.features.leader_dist_52w_high_pct == pytest.approx(0.0) for row in ledger)
    assert all(row.features.catchup_gap_pct > 0 for row in ledger)


def test_live_60d_sample_count_switches_to_live_only_training(tmp_path: Path) -> None:
    radar = RadarSnapshot.model_validate_json(RADAR_SAMPLE.read_text(encoding="utf-8"))
    actual = [
        _entry(date(2026, 1, 1) + timedelta(days=2 * index), f"{index:06d}", positive=True, return60=12)
        for index in range(60)
    ]
    bootstrap = [
        _entry(date(2024, 1, 1) + timedelta(days=index), f"{index + 100:06d}", positive=False, return60=-8)
        for index in range(80)
    ]

    result = train_and_predict(
        actual,
        radar,
        model_path=tmp_path / "model_active.json",
        bootstrap_entries=bootstrap,
    )

    assert result.validation.train_samples + result.validation.oos_samples == 60
    assert "실전 표본만 사용" in result.meta.promotion_reason


def test_naver_bootstrap_requests_only_needed_trend_pages(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        bootstrap_module,
        "score_candidate",
        lambda stock, config: {"passed": True, "total_score": 70.0},
    )
    monkeypatch.setattr(bootstrap_module, "_passes_candidate_cutoffs", lambda *args, **kwargs: True)
    monkeypatch.setattr(bootstrap_module, "passes_smart_flow_cutoff", lambda *args, **kwargs: True)
    naver = ReplayNaver()

    run_ml_bootstrap(
        output_path=tmp_path / "naver-bootstrap.jsonl",
        markets="KOSPI",
        max_stocks=2,
        offsets="70",
        min_score=0,
        top_per_offset=2,
        source="naver",
        market_date=END_DAY,
        naver_collector=naver,
        config=RadarConfig(
            min_candidate_score=0,
            max_candidate_low_distance_pct=100,
            max_candidate_high_distance_pct=0,
            require_positive_smart_flow=False,
            opendart_api_key=None,
        ),
    )

    assert naver.trend_pages == [2, 2]


def test_ml_bootstrap_reset_replaces_existing_ledger_atomically(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        bootstrap_module,
        "score_candidate",
        lambda stock, config: {"passed": True, "total_score": 70.0},
    )
    monkeypatch.setattr(bootstrap_module, "_passes_candidate_cutoffs", lambda *args, **kwargs: True)
    monkeypatch.setattr(bootstrap_module, "passes_smart_flow_cutoff", lambda *args, **kwargs: True)
    output = tmp_path / "history/bootstrap.jsonl"
    old_entry = _entry(date(2024, 1, 1), "999999", positive=False, return60=-5)
    upsert_ledger_entries(output, [old_entry])

    count = run_ml_bootstrap(
        output_path=output,
        markets="KOSPI",
        max_stocks=2,
        offsets="70",
        min_score=0,
        top_per_offset=2,
        source="krx",
        market_date=END_DAY,
        krx_collector=ReplayKRX(),
        naver_collector=ReplayNaver(),
        config=RadarConfig(
            min_candidate_score=0,
            max_candidate_low_distance_pct=100,
            max_candidate_high_distance_pct=0,
            require_positive_smart_flow=False,
            opendart_api_key=None,
        ),
        reset=True,
    )

    rebuilt = load_ledger(output)
    assert count == len(rebuilt) == 2
    assert "999999" not in {entry.ticker for entry in rebuilt}
    assert all(len(entry.features.model_dump()) == 20 for entry in rebuilt)


def test_bootstrap_applies_sector_cap_per_historical_offset(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        bootstrap_module,
        "score_candidate",
        lambda stock, config: {"passed": True, "total_score": 70.0},
    )
    monkeypatch.setattr(bootstrap_module, "_passes_candidate_cutoffs", lambda *args, **kwargs: True)
    monkeypatch.setattr(bootstrap_module, "passes_smart_flow_cutoff", lambda *args, **kwargs: True)
    output = tmp_path / "sector-capped.jsonl"
    count = run_ml_bootstrap(
        output_path=output,
        markets="KOSPI",
        max_stocks=2,
        offsets="70",
        min_score=0,
        top_per_offset=2,
        source="krx",
        market_date=END_DAY,
        krx_collector=ReplayKRX(),
        naver_collector=ReplayNaver(),
        config=RadarConfig(
            min_candidate_score=0,
            max_candidate_low_distance_pct=100,
            max_candidate_high_distance_pct=0,
            max_candidates_per_sector=1,
            require_positive_smart_flow=False,
            opendart_api_key=None,
        ),
    )

    assert count == 1
    assert len(load_ledger(output)) == 1


def test_naver_missing_daily_market_cap_is_backfilled_by_historical_close(
    tmp_path: Path, monkeypatch
) -> None:
    observed_caps: list[float] = []

    def score(stock, config):
        observed_caps.append(stock["market_cap_eok"])
        return {"passed": True, "total_score": 70.0}

    monkeypatch.setattr(bootstrap_module, "score_candidate", score)
    monkeypatch.setattr(bootstrap_module, "_passes_candidate_cutoffs", lambda *args, **kwargs: True)
    monkeypatch.setattr(bootstrap_module, "passes_smart_flow_cutoff", lambda *args, **kwargs: True)
    naver = NaverBarsWithoutMarketCap()
    output = tmp_path / "naver-no-daily-cap.jsonl"

    count = run_ml_bootstrap(
        output_path=output,
        markets="KOSPI",
        max_stocks=2,
        offsets="70",
        min_score=0,
        top_per_offset=2,
        source="naver",
        market_date=END_DAY,
        naver_collector=naver,
        config=RadarConfig(
            min_market_cap_eok=400,
            min_candidate_score=0,
            max_candidate_low_distance_pct=100,
            max_candidate_high_distance_pct=0,
            require_positive_smart_flow=False,
            opendart_api_key=None,
        ),
    )

    ledger = load_ledger(output)
    assert count == len(ledger) == 2
    assert observed_caps == [500.0, 500.0]
    assert [entry.features.smart_money_mcap_pct for entry in ledger] == pytest.approx([6.0, 6.0])


def test_oos_selection_count_guardrail_rejects_too_few_selected_rows(tmp_path: Path) -> None:
    radar = RadarSnapshot.model_validate_json(RADAR_SAMPLE.read_text(encoding="utf-8"))
    entries = [
        _entry(date(2026, 1, 1) + timedelta(days=index), f"{index:06d}", positive=False, return60=-5)
        for index in range(45)
    ]

    result = train_and_predict(entries, radar, model_path=tmp_path / "model_active.json")

    assert result.meta.promotion_verdict == "REJECTED_GUARDRAIL"
    assert "선택 표본" in result.meta.promotion_reason
    assert result.meta.model_status == "SHADOW"


def test_brier_above_quarter_guardrail_rejects_poor_calibration(tmp_path: Path) -> None:
    radar = RadarSnapshot.model_validate_json(RADAR_SAMPLE.read_text(encoding="utf-8"))
    entries = [
        _entry(
            date(2026, 1, 1) + timedelta(days=index),
            f"{index:06d}",
            positive=index < 32,
            return60=12 if index < 32 else -5,
        )
        for index in range(45)
    ]

    result = train_and_predict(entries, radar, model_path=tmp_path / "model_active.json")

    assert result.validation.brier_score > 0.25
    assert result.meta.promotion_verdict == "REJECTED_GUARDRAIL"
    assert "Brier" in result.meta.promotion_reason


def test_ml_bootstrap_cli_forwards_options_without_network(tmp_path: Path, monkeypatch, capsys) -> None:
    observed: dict[str, object] = {}

    def fake_bootstrap(**kwargs) -> int:
        observed.update(kwargs)
        return 12

    monkeypatch.setattr(cli, "run_ml_bootstrap", fake_bootstrap)
    output = tmp_path / "bootstrap.jsonl"
    result = cli.main(
        [
            "ml-bootstrap", "--force",
            "--output", str(output),
            "--markets", "KOSDAQ",
            "--max-stocks", "all",
            "--workers", "2",
            "--offsets", "70,100",
            "--min-score", "42",
            "--top-per-offset", "4",
            "--reset",
            "--low-zone-all",
            "--summary-output", str(tmp_path / "summary.json"),
            "--source", "naver",
            "--date", END_DAY.isoformat(),
            "--public-prices-dir", str(tmp_path / "prices"),
        ]
    )

    assert result == 0
    assert observed["output_path"] == output
    assert observed["offsets"] == "70,100"
    assert observed["max_stocks"] is None
    assert observed["top_per_offset"] == 4
    assert observed["reset"] is True
    assert observed["low_zone_all"] is True
    assert observed["summary_output"] == tmp_path / "summary.json"
    assert observed["public_prices_dir"] == tmp_path / "prices"
    assert "upserted=12" in capsys.readouterr().out



class MonthlyKRX(ReplayKRX):
    def __init__(self):
        super().__init__()
        self.days = _trading_days(END_DAY, 1300)
        self.anchor = len(self.days) - 71
        self.requests = []

    def get_index_daily_market_data(self, market, start_date, end_date):
        return [{"date": day, "close": 1000 + i} for i, day in enumerate(self.days)
                if start_date <= day <= end_date]

    def get_daily_market_data(self, ticker, start_date, end_date):
        self.requests.append((start_date, end_date))
        rows = super().get_daily_market_data(ticker, start_date, end_date)
        for row in rows:
            row["high"] = 180
        return rows

    def get_investor_trading_value(self, ticker, start_date, end_date):
        if ticker == "000002":
            raise TimeoutError("historical flow unavailable")
        return super().get_investor_trading_value(ticker, start_date, end_date)


def test_monthly_replay_uses_common_sessions_and_missing_flows(tmp_path):
    krx = MonthlyKRX()
    ledger = tmp_path / "replay.jsonl"
    summary = tmp_path / "summary.json"
    options = dict(
        output_path=ledger, summary_output=summary, markets="KOSPI", source="krx",
        market_date=END_DAY, history_years=3, low_zone_all=True, max_stocks=0,
        krx_collector=krx, naver_collector=ReplayNaver(), workers=1,
    )
    assert run_ml_bootstrap(**options) == 72
    saved = ledger.read_bytes()
    run_ml_bootstrap(**options)
    assert ledger.read_bytes() == saved
    assert all(start.year == end.year for start, end in krx.requests)
    rows = load_ledger(ledger)
    assert len({row.market_date for row in rows}) == 36
    for row in rows:
        i = krx.days.index(row.market_date)
        assert krx.days[i + 1].month != row.market_date.month
        assert row.evaluated_60d_at == krx.days[i + 60]
        assert row.benchmark_return_60d_pct == pytest.approx(6000 / (1000 + i), abs=0.0001)
        assert row.features.market_regime_score == 1
        assert (row.features.smart_money_mcap_pct is None) == (row.ticker == "000002")
    report = json.loads(summary.read_text())
    assert report["by_regime"]["BULL"] == {"signal_dates": 36, "samples": 72}
    assert report["missing_flow_samples"] == 36


def test_monthly_replay_refuses_missing_benchmark_and_preserves_ledger(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text("keep me")
    options = dict(output_path=path, source="krx", market_date=END_DAY,
                   krx_collector=ReplayKRX(), naver_collector=ReplayNaver(),
                   history_years=3, reset=True)
    with pytest.raises(ValueError, match="KOSPI"):
        run_ml_bootstrap(**options)
    with pytest.raises(ValueError, match="history_years"):
        run_ml_bootstrap(**options, offsets="70")
    assert path.read_text() == "keep me"


class MonthlyNaver(ReplayNaver):
    """Naver replay whose stocks sit in the low zone only around ``low_days``."""

    def __init__(self, low_offsets: tuple[int, ...] = ()) -> None:
        super().__init__()
        self.market_data = MonthlyKRX()
        self.days = self.market_data.days
        self.low_offsets = low_offsets
        self.daily_calls: list[tuple[str, date, date]] = []
        self.flow_calls: list[dict] = []

    def get_index_daily_market_data(self, market, start_date, end_date):
        return self.market_data.get_index_daily_market_data(market, start_date, end_date)

    def get_daily_market_data(self, ticker, start_date, end_date):
        self.daily_calls.append((ticker, start_date, end_date))
        rows = self.market_data.get_daily_market_data(ticker, start_date, end_date)
        if self.low_offsets:
            low_days = {self.days[-offset - 1] for offset in self.low_offsets}
            for row in rows:
                if date.fromisoformat(row["date"]) not in low_days:
                    row.update(close=170, open=170)
        return rows

    def get_investor_trading_value(
        self, ticker, start_date, end_date, *, max_pages=1, bizdate=None
    ):
        self.flow_calls.append({"start": start_date, "end": bizdate or end_date, "pages": max_pages})
        rows = []
        for index, day in enumerate(self.days):
            if start_date <= day <= (bizdate or end_date):
                # Alternate monthly selling and buying so the prior 20 sessions matter.
                sign = 1 if (len(self.days) - index) // 21 % 2 else -1
                rows.append({"date": day.isoformat(), "foreign": sign * WON_PER_EOK,
                             "institutional": sign * WON_PER_EOK, "individual": 0})
        return rows


def _monthly(path: Path, naver: MonthlyNaver, **overrides) -> int:
    options = dict(
        output_path=path, markets="KOSPI", source="naver", market_date=END_DAY,
        history_years=3, low_zone_all=True, max_stocks=0, naver_collector=naver, workers=1,
    )
    return run_ml_bootstrap(**(options | overrides))


def test_sparse_low_zone_months_jump_to_their_flow_window_without_changing_the_ledger(
    tmp_path: Path, monkeypatch
) -> None:
    offsets = bootstrap_module._monthly_offsets(MonthlyKRX().days, 3)
    matched = (offsets[10], offsets[30])
    jump = MonthlyNaver(matched)
    assert _monthly(tmp_path / "jump.jsonl", jump) == 4

    assert len(jump.flow_calls) == 4  # two stocks, two matched months
    for call in jump.flow_calls:
        anchor = jump.days.index(call["end"]) - bootstrap_module.FLOW_JUMP_MARGIN
        assert len(jump.days) - anchor - 1 in matched
        # The prior 20 sessions feed the sell-to-buy turnaround score.
        assert call["start"] == jump.days[anchor - 39]
        assert call["pages"] == bootstrap_module.FLOW_JUMP_MAX_PAGES

    monkeypatch.setattr(bootstrap_module, "FLOW_JUMP_MAX_PAGES", 1000)
    full = MonthlyNaver(matched)
    _monthly(tmp_path / "full.jsonl", full)
    assert len(full.flow_calls) == 2 and all(call["pages"] > 10 for call in full.flow_calls)
    assert (tmp_path / "jump.jsonl").read_bytes() == (tmp_path / "full.jsonl").read_bytes()


def test_flow_jump_does_not_depend_on_the_bizdate_session_being_returned(tmp_path: Path) -> None:
    class ExclusiveBizdate(MonthlyNaver):
        def get_investor_trading_value(self, *args, bizdate=None, **kwargs):
            rows = super().get_investor_trading_value(*args, bizdate=bizdate, **kwargs)
            return [row for row in rows if bizdate is None or row["date"] < bizdate.isoformat()]

    offsets = bootstrap_module._monthly_offsets(MonthlyKRX().days, 3)
    naver = ExclusiveBizdate((offsets[30],))
    assert _monthly(tmp_path / "ledger.jsonl", naver) == 2
    assert len(naver.flow_calls) == 2  # one jump per stock, no full pagination


def test_incomplete_flow_jump_falls_back_to_full_pagination(tmp_path: Path) -> None:
    class JumpIgnored(MonthlyNaver):
        def get_investor_trading_value(self, *args, bizdate=None, **kwargs):
            rows = super().get_investor_trading_value(*args, bizdate=bizdate, **kwargs)
            return [] if bizdate else rows

    offsets = bootstrap_module._monthly_offsets(MonthlyKRX().days, 3)
    path = tmp_path / "ledger.jsonl"
    assert _monthly(path, JumpIgnored((offsets[30],))) == 2
    assert all(row.features.smart_money_mcap_pct is not None for row in load_ledger(path))


def test_monthly_replay_only_collects_months_missing_from_the_ledger(tmp_path: Path) -> None:
    path, summary = tmp_path / "ledger.jsonl", tmp_path / "summary.json"
    assert _monthly(path, MonthlyNaver(), summary_output=summary) == 72
    complete, full_summary = path.read_bytes(), summary.read_bytes()

    repeat = MonthlyNaver()
    assert _monthly(path, repeat, summary_output=summary) == 0
    assert repeat.daily_calls == [] and repeat.flow_calls == [] and repeat.profile_calls == []
    assert path.read_bytes() == complete
    assert summary.read_bytes() == full_summary

    rows = load_ledger(path)
    newest = max(row.market_date for row in rows)
    bootstrap_module._atomic_write(path, [row for row in rows if row.market_date != newest])
    assert _monthly(path, MonthlyNaver(), summary_output=summary) == 2
    assert path.read_bytes() == complete
    assert summary.read_bytes() == full_summary

    # A month with an unscored pick is not settled yet.
    rows[0] = rows[0].model_copy(update={"evaluated_60d_at": None, "return_60d_pct": None})
    bootstrap_module._atomic_write(path, rows)
    assert _monthly(path, MonthlyNaver()) == 2
    assert path.read_bytes() == complete

    assert _monthly(path, MonthlyNaver(), reset=True) == 72


def test_incremental_replay_rejects_an_empty_new_month(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    _monthly(path, MonthlyNaver())
    rows = load_ledger(path)
    newest = max(row.market_date for row in rows)
    bootstrap_module._atomic_write(path, [row for row in rows if row.market_date != newest])
    before = path.read_bytes()

    class Offline(MonthlyNaver):
        def get_daily_market_data(self, *args):
            raise TimeoutError("offline")

    with pytest.raises(ValueError, match="empty replay"):
        _monthly(path, Offline())
    assert path.read_bytes() == before

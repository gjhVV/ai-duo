from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from k_bottom_radar.analysis.peak_exit import (
    _case_study,
    _daily as peak_daily,
    _entry_index,
    _metric_rows,
    _radar_items,
    _radar_state,
    _sell_stage,
    build_peak_exit_snapshot,
    score_peak_risk,
)
import k_bottom_radar.analysis.peak_exit as peak_exit_module
from k_bottom_radar.cli import main
from k_bottom_radar.config import RadarConfig
from k_bottom_radar.peak_models import PeakExitSnapshot


SAMPLE = Path("data/peak_exit_snapshot.sample.json")


def _days(count: int = 390) -> list[date]:
    result: list[date] = []
    current = date(2025, 1, 2)
    while len(result) < count:
        if current.weekday() < 5:
            result.append(current)
        current += timedelta(days=1)
    return result


def _entry(ticker: str, pattern: str, days: list[date]) -> dict:
    bars: list[dict] = []
    flows: dict[str, dict[str, float]] = {}
    for idx, day in enumerate(days):
        if idx < 200:
            close = 100.0
        elif idx == 200:
            close = 85.0
        elif idx < 260:
            close = 85.0 + (idx - 200) * 1.75
        elif pattern == "peak_then_crash":
            close = max(135.0, 190.0 - max(0, idx - 260) * 1.2)
        else:
            close = 190.0 if idx < 290 else 185.0
        opening = close * 0.99
        high = close * 1.01
        low = close * 0.99
        volume = 1_000
        if idx == 200:
            low = 80.0
        if (pattern == "peak_then_crash" and idx == 260) or (pattern == "trend_hold" and idx == 290):
            high = 200.0
            opening = 174.0
            close = 180.0 if pattern == "peak_then_crash" else 190.0
            volume = 3_500
        if pattern == "trend_hold" and idx > 290:
            close = 185.0
            high = 187.0
        bars.append({
            "date": day.isoformat(), "open": opening, "high": high,
            "low": low, "close": close, "volume": volume,
            "market_cap": 100_000_000_000,
        })
        # The transition group sells into the peak and continues to sell after it.
        net = -3.0 if pattern == "peak_then_crash" and idx >= 255 else 1.0
        flows[day.isoformat()] = {"foreign": net, "institutional": 0.0}
    name = "천장전자" if pattern == "peak_then_crash" else "추세전자"
    return {
        "master": {"ticker": ticker, "name": name, "market": "KOSPI"},
        "profile": {"sector": "반도체", "debt_ratio_pct": 100},
        "naver_row": {"market_cap": 100_000_000_000},
        "stock": {
            "ticker": ticker, "name": name, "market": "KOSPI", "sector": "반도체",
            "normal_listing": True, "is_common_stock": True, "market_cap_eok": 1_000,
            "avg_value_20d_eok": 20, "debt_ratio_pct": 100,
            "consecutive_operating_loss_years": 0, "capital_impaired": False,
            "overhang_safe": True, "naver_url": f"https://stock.naver.com/domestic/stock/{ticker}/price",
        },
        "daily": bars,
        "flows": flows,
    }


def _bundle() -> dict:
    days = _days()
    return {
        "market_date": days[-1].isoformat(), "data_mode": "live",
        "market_regime": "BULL", "data_sources": ["mock"],
        "peak_entries": [
            _entry("000001", "peak_then_crash", days),
            _entry("000002", "trend_hold", days),
        ],
    }


def test_sample_contract_and_validate_peak_cli(capsys) -> None:
    snapshot = PeakExitSnapshot.model_validate_json(SAMPLE.read_text(encoding="utf-8"))
    assert len(snapshot.peak_metrics) == 8
    assert len(snapshot.strategy_backtests) == 5
    assert len(snapshot.peak_cases) <= 10
    assert main(["validate-peak", "--input", str(SAMPLE)]) == 0
    assert "peak exit snapshot valid" in capsys.readouterr().out


def test_peak_contract_rejects_extra_fields_bad_rank_and_score_order() -> None:
    payload = json.loads(SAMPLE.read_text(encoding="utf-8"))
    payload["unexpected"] = True
    with pytest.raises(ValidationError):
        PeakExitSnapshot.model_validate(payload)
    payload = json.loads(SAMPLE.read_text(encoding="utf-8"))
    payload["peak_radar_items"][1]["rank"] = 1
    with pytest.raises(ValidationError, match="ranks"):
        PeakExitSnapshot.model_validate(payload)
    payload = json.loads(SAMPLE.read_text(encoding="utf-8"))
    payload["peak_radar_items"][1]["peak_risk_score"] = 90
    with pytest.raises(ValidationError, match="descending"):
        PeakExitSnapshot.model_validate(payload)


def test_peak_analysis_emits_eight_metrics_five_strategies_and_cases() -> None:
    snapshot = build_peak_exit_snapshot(
        _bundle(), config=RadarConfig(min_market_cap_eok=800, min_avg_value_20d_eok=5)
    )
    assert len(snapshot.peak_metrics) == 8
    assert sum(row.phase == "pre_peak" for row in snapshot.peak_metrics) == 4
    assert sum(row.phase == "post_peak" for row in snapshot.peak_metrics) == 4
    assert snapshot.meta.peaked_sample_count >= 1
    assert snapshot.meta.continued_sample_count >= 1
    assert len(snapshot.strategy_backtests) == 5
    assert {row.trade_count for row in snapshot.strategy_backtests} == {2}
    assert snapshot.strategy_backtests[0].is_recommended is True
    assert snapshot.meta.backtest_trade_count == 2
    assert snapshot.peak_cases
    assert snapshot.peak_cases[0].ticker == "000001"


def test_peak_radar_scores_and_four_sell_stages() -> None:
    assert score_peak_risk({"ma20_gap_pct": 26, "distribution_candle": True,
                            "distribution_volume_ratio": 3, "flow_5d_eok": -100,
                            "market_cap_eok": 1_000, "dist_from_52w_high_pct": -10,
                            "current_price": 90, "ma20": 100}) == 100.0
    snapshot = build_peak_exit_snapshot(_bundle())
    assert snapshot.peak_radar_items
    assert snapshot.peak_radar_items[0].ticker == "000002"
    assert snapshot.peak_radar_items[0].sell_stage in {
        "HOLD_TREND", "SPLIT_SELL_1", "SPLIT_SELL_2", "EXIT_TOP_ALERT",
    }
    assert snapshot.meta.radar_item_count == len(snapshot.peak_radar_items)
    assert [_sell_stage(score)[0] for score in (31.9, 32.0, 50.0, 70.0)] == [
        "HOLD_TREND", "SPLIT_SELL_1", "SPLIT_SELL_2", "EXIT_TOP_ALERT",
    ]


def test_entry_is_first_available_ma20_cross_after_t0() -> None:
    entry = _bundle()["peak_entries"][0]
    bars = entry["daily"]
    index = _entry_index(
        [{**row, "date": date.fromisoformat(row["date"])} for row in bars],
        200,
        260,
    )
    assert index is not None
    assert 200 < index < 260
    flat = [
        {"date": day, "open": 100, "high": 101, "low": 99, "close": 100, "volume": 1_000}
        for day in range(40)
    ]
    assert _entry_index(flat, 10, 35) is None


def test_run_cli_writes_sample_peak_snapshot(tmp_path, capsys) -> None:
    radar_path = tmp_path / "radar.json"
    peak_path = tmp_path / "peak.json"
    assert main(["run", "--output", str(radar_path), "--peak-output", str(peak_path)]) == 0
    peak = PeakExitSnapshot.model_validate_json(peak_path.read_text(encoding="utf-8"))
    assert peak.meta.data_mode == "sample"
    assert "peak exit snapshot written" in capsys.readouterr().out


def test_peak_metric_rounding_uses_rounded_medians() -> None:
    peaked = [{"metrics": {
        "peak_ma20_gap_pct": 0.0004,
        "peak_vol_ratio_20d": 1.0004,
    }}]
    continued = [{"metrics": {
        "peak_ma20_gap_pct": -0.0004,
        "peak_vol_ratio_20d": 0.0006,
    }}]
    metrics = {row.id: row for row in _metric_rows(peaked, continued)}
    assert metrics["peak_ma20_gap_pct"].peaked_median == 0.0
    assert metrics["peak_ma20_gap_pct"].continued_median == 0.0
    assert metrics["peak_ma20_gap_pct"].diff == 0.0
    assert metrics["peak_ma20_gap_pct"].direction == "neutral"
    assert metrics["peak_vol_ratio_20d"].peaked_median == 1.0
    assert metrics["peak_vol_ratio_20d"].continued_median == 0.001
    assert metrics["peak_vol_ratio_20d"].diff == 0.999


def test_peak_zero_ohlc_and_price_rounding_edges_are_safe(monkeypatch) -> None:
    bars = peak_daily({"daily": [{
        "date": "2026-01-01", "open": 0, "high": 0, "low": 0,
        "close": 10, "volume": 1,
    }]})
    assert bars[0]["open"] == bars[0]["high"] == bars[0]["low"] == 10

    entry = _bundle()["peak_entries"][1]
    tiny_entry = {
        **entry,
        "daily": [
            {"date": (date(2026, 1, 1) + timedelta(days=index)).isoformat(),
             "open": 0, "high": 0, "low": 0, "close": 0.4, "volume": 1}
            for index in range(25)
        ],
    }
    assert _radar_state(tiny_entry)["current_price"] == 1
    case = _case_study({
        "entry": entry,
        "bars": [{"date": date(2026, 1, 1), "close": 0.4}],
        "peak_index": 0, "peak_high": 0.4, "t0_index": 0,
        "metrics": {},
    }, None)
    assert case.peak_price == 1

    monkeypatch.setattr(peak_exit_module, "_risk_components", lambda _stock: (49.96, []))
    rounded = _radar_items([entry], RadarConfig(min_market_cap_eok=800, min_avg_value_20d_eok=5))
    assert rounded[0].peak_risk_score == 50.0
    assert rounded[0].sell_stage == "SPLIT_SELL_2"


def test_peak_artistic_capture_lookup_normalizes_ticker() -> None:
    bundle = _bundle()
    entry = bundle["peak_entries"][0]
    entry["master"]["ticker"] = "1"
    entry["stock"]["ticker"] = "1"
    snapshot = build_peak_exit_snapshot(bundle)
    first_case = next(case for case in snapshot.peak_cases if case.ticker == "000001")
    assert first_case.artistic_exit_capture_pct is not None

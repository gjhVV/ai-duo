from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from k_bottom_radar.analysis.t0_pattern import (
    _case_record,
    _daily,
    _groups_as_of,
    _index_maps,
    _score_details,
    build_t0_phase_metrics,
    build_t0_pattern_snapshot,
    run_t0_walk_forward_backtest,
    score_t0_launch_match,
)
from k_bottom_radar.cli import main
from k_bottom_radar.config import RadarConfig
from k_bottom_radar.t0_models import T0PatternSnapshot


SAMPLE = Path("data/t0_pattern_snapshot.sample.json")


def _days(count: int = 380) -> list[date]:
    result: list[date] = []
    current = date(2025, 1, 2)
    while len(result) < count:
        if current.weekday() < 5:
            result.append(current)
        current += timedelta(days=1)
    return result


def _entry(ticker: str, kind: str, days: list[date]) -> dict:
    bars = []
    flows = {}
    for index, day in enumerate(days):
        if kind == "winner":
            close = 100 if index <= 130 else min(160, 100 + (index - 130) * 1.2)
            low = 80 if index == 130 else close * 0.99
            opening = close * 0.99
        elif kind == "control":
            close = 100
            low = 92 if index == 130 else 99
            opening = 99
        else:
            if index < 180:
                close = 150
            elif index < 200:
                close = 150 - (index - 180) * 2.5
            else:
                close = 110
            low = 100 if index == 200 else close * 0.99
            opening = 100 if index == len(days) - 75 else close * 0.99
        volume = 3_000 if kind == "candidate" and index == len(days) - 75 else 1_000
        bars.append({
            "date": day.isoformat(), "open": opening,
            "high": max(close, opening) * 1.01, "low": low,
            "close": close, "volume": volume,
            "trading_value": 2_000_000_000,
            "market_cap": 100_000_000_000,
        })
        flows[day.isoformat()] = {
            "foreign": 1.0, "institutional": 1.0, "individual": -2.0,
        }
    name = {"winner": "성공전자", "control": "대조전자", "candidate": "저가전자"}[kind]
    return {
        "master": {"ticker": ticker, "name": name, "market": "KOSPI"},
        "profile": {"sector": "반도체", "debt_ratio_pct": 100},
        "naver_row": {"market_cap": 100_000_000_000},
        "stock": {
            "ticker": ticker, "name": name, "market": "KOSPI", "sector": "반도체",
            "normal_listing": True, "is_common_stock": True, "market_cap_eok": 1_000,
            "debt_ratio_pct": 100, "avg_value_20d_eok": 20,
            "overhang_safe": True, "fundamentals": {"op_margin_pct": 5},
            "earnings_turnaround": False,
        },
        "daily": bars,
        "flows": flows,
    }


def _bundle() -> dict:
    days = _days()
    index = {day.isoformat(): 2_000 + i * 0.2 for i, day in enumerate(days)}
    return {
        "market_date": days[-1].isoformat(), "data_mode": "live",
        "data_sources": ["mock"], "market_regime": "NEUTRAL",
        "t0_entries": [
            _entry("000001", "winner", days),
            _entry("000002", "control", days),
            _entry("000003", "candidate", days),
        ],
        "t0_index_histories": {"KOSPI": index},
    }


def test_sample_t0_contract_and_validate_cli(capsys) -> None:
    snapshot = T0PatternSnapshot.model_validate_json(SAMPLE.read_text(encoding="utf-8"))
    assert len(snapshot.phase_metrics) == 8
    assert len(snapshot.winner_cases) <= 10
    assert snapshot.backtest.total_periods == len(snapshot.backtest.periods)
    assert main(["validate-t0", "--input", str(SAMPLE)]) == 0
    assert "T0 pattern snapshot valid" in capsys.readouterr().out


def test_t0_contract_rejects_extra_fields_and_bad_rank() -> None:
    payload = json.loads(SAMPLE.read_text(encoding="utf-8"))
    payload["unexpected"] = True
    with pytest.raises(ValidationError):
        T0PatternSnapshot.model_validate(payload)
    payload = json.loads(SAMPLE.read_text(encoding="utf-8"))
    payload["matched_low_candidates"][1]["rank"] = 1
    with pytest.raises(ValidationError, match="ranks"):
        T0PatternSnapshot.model_validate(payload)


def test_t0_build_compares_eight_metrics_and_finds_low_match() -> None:
    snapshot = build_t0_pattern_snapshot(
        _bundle(), config=RadarConfig(min_market_cap_eok=800, min_avg_value_20d_eok=5),
        max_per_sector=0,
    )
    assert len(snapshot.phase_metrics) == 8
    assert len([row for row in snapshot.phase_metrics if row.phase == "pre_t0"]) == 3
    assert len([row for row in snapshot.phase_metrics if row.phase == "launch"]) == 5
    assert snapshot.meta.winner_count >= 1
    assert snapshot.meta.control_count >= 1
    assert snapshot.backtest.total_periods == 5
    assert snapshot.backtest.total_picks > 0
    assert snapshot.matched_low_candidates
    assert snapshot.matched_low_candidates[0].ticker == "000003"
    assert 0 <= score_t0_launch_match({
        "dist_from_52w_low_pct": 10, "avg_range_20d_pct": 2,
        "vol_dryup_10_60_ratio": 0.7, "current_price": 100, "ma20": 95,
        "ma20_slope_positive": True, "volume_breakout": True,
        "flow_20d": {"smart_money_mcap_pct": 0.5, "twin_buy_days": 5},
        "fundamentals": {"op_margin_pct": 5},
    }) <= 100


def test_t0_walk_forward_does_not_read_post_anchor_prices() -> None:
    bundle = _bundle()
    entries = [bundle["t0_entries"][2]]
    indexes = {
        "KOSPI": {
            date.fromisoformat(day): close
            for day, close in bundle["t0_index_histories"]["KOSPI"].items()
        }
    }
    before = run_t0_walk_forward_backtest(
        entries, indexes, offsets=(70,), allow_negative_flow=False, max_per_sector=0,
    )
    changed_entry = json.loads(json.dumps(entries[0]))
    anchor_index = len(changed_entry["daily"]) - 71
    for row in changed_entry["daily"][anchor_index + 1:]:
        row["close"] = 220
        row["high"] = 222
        row["low"] = 218
    after = run_t0_walk_forward_backtest(
        [changed_entry], indexes, offsets=(70,), allow_negative_flow=False, max_per_sector=0,
    )
    assert before.periods[0].pick_count == after.periods[0].pick_count == 1
    assert before.periods[0].avg_return_60d_pct != after.periods[0].avg_return_60d_pct


def test_run_cli_writes_t0_sample_in_sample_mode(tmp_path, capsys) -> None:
    radar_path = tmp_path / "radar.json"
    t0_path = tmp_path / "t0.json"
    assert main(["run", "--output", str(radar_path), "--t0-output", str(t0_path)]) == 0
    snapshot = T0PatternSnapshot.model_validate_json(t0_path.read_text(encoding="utf-8"))
    assert snapshot.meta.data_mode == "sample"
    assert "T0 pattern snapshot written" in capsys.readouterr().out


def test_t0_metric_rounding_uses_rounded_medians() -> None:
    winners = [{"metrics": {
        "pre20_vol_dryup_ratio": 0.0004,
        "pre20_avg_range_pct": 1.0004,
    }}]
    controls = [{"metrics": {
        "pre20_vol_dryup_ratio": -0.0004,
        "pre20_avg_range_pct": 0.0006,
    }}]
    metrics = {row.id: row for row in build_t0_phase_metrics(winners, controls)}
    assert metrics["pre20_vol_dryup_ratio"].winner_median == 0.0
    assert metrics["pre20_vol_dryup_ratio"].control_median == 0.0
    assert metrics["pre20_vol_dryup_ratio"].diff == 0.0
    assert metrics["pre20_vol_dryup_ratio"].direction == "neutral"
    assert metrics["pre20_avg_range_pct"].winner_median == 1.0
    assert metrics["pre20_avg_range_pct"].control_median == 0.001
    assert metrics["pre20_avg_range_pct"].diff == 0.999


def test_t0_zero_ohlc_is_normalized_and_nonpositive_rounded_case_is_skipped() -> None:
    bars = _daily({"daily": [{
        "date": "2026-01-01", "open": 0, "high": 0, "low": 0,
        "close": 10, "volume": 1,
    }]})
    assert bars[0]["open"] == bars[0]["high"] == bars[0]["low"] == 10

    case_bars = [
        {"date": date(2026, 1, 1) + timedelta(days=index), "open": 1,
         "high": 1, "low": 1, "close": 1, "volume": 1}
        for index in range(30)
    ]
    case_bars[-1]["close"] = 0.4
    state = {
        "_bars": case_bars,
        "ticker": "000001", "name": "반올림기업", "market": "KOSPI",
        "sector": "전자", "naver_url": "https://stock.naver.com/domestic/stock/000001/price",
    }
    assert _case_record(state, len(case_bars) - 1, {}) is None


def test_t0_groups_use_post_low_rally_and_expand_unresolved_controls() -> None:
    bundle = _bundle()
    indexes = _index_maps(bundle["t0_index_histories"])
    winners, controls = _groups_as_of(
        bundle["t0_entries"], None, indexes,
        RadarConfig(min_market_cap_eok=800, min_avg_value_20d_eok=5),
    )
    assert any(row["ticker"] == "000001" for row in winners)
    assert all(row["peak_gain_from_t0_pct"] >= 50 for row in winners)
    assert any(row["ticker"] == "000002" for row in controls)


def test_t0_match_score_prefers_near_low_low_range_and_penalizes_deep_drawdown() -> None:
    def score(low_distance: float, avg_range: float, high_distance: float = -20.0) -> float:
        return _score_details({
            "dist_from_52w_low_pct": low_distance,
            "dist_from_52w_high_pct": high_distance,
            "avg_range_20d_pct": avg_range,
        }, None, flow_available=False)[0]

    assert score(10, 3.0) > score(25, 3.0)
    assert score(10, 3.0) > score(10, 5.0)
    assert score(10, 3.0, -60.0) == score(10, 3.0, -20.0) - 5.0

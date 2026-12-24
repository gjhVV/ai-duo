from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from k_bottom_radar.analysis.t0_pattern import (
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

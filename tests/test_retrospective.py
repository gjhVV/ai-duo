"""Retrospective lifts, calibrated score contracts, backtests, and CLI tests."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from k_bottom_radar.analysis.backtest import calculate_max_drawdown, run_walk_forward_backtest
from k_bottom_radar.analysis.retrospective import (
    SIGNALS,
    analyze_retrospective,
    classify_reference_groups,
    signal_hits,
)
from k_bottom_radar.models import RadarSnapshot, StageScores
from k_bottom_radar.cli import _build_snapshot, build_parser, run_command
from k_bottom_radar.config import RadarConfig
from k_bottom_radar.pipeline import _assign_sector_context
from k_bottom_radar.screener import score_candidate
from k_bottom_radar.screener.stage2_price import score_stage2
from k_bottom_radar.screener.stage4_catalyst import score_stage4


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "radar_snapshot.sample.json"


def test_retrospective_computes_rates_and_lift() -> None:
    winners = [{"signals": {signal_id: True for signal_id in SIGNALS}} for _ in range(4)]
    controls = [
        {"signals": {signal_id: i < 2 for signal_id in SIGNALS}} for i in range(10)
    ]

    result = analyze_retrospective(winners, controls)
    signal = next(row for row in result.signals if row.id == "smart_money_turn")

    assert result.winner_count == 4
    assert result.control_count == 10
    assert signal.winner_rate_pct == 100
    assert signal.control_rate_pct == 20
    assert signal.lift == 5
    assert abs(sum(result.calibrated_weights.model_dump().values()) - 100) <= 0.1


def test_retrospective_lift_uses_floor_for_empty_control_rate() -> None:
    result = analyze_retrospective(
        [{"signals": {"smart_money_turn": True}}],
        [{"signals": {"smart_money_turn": False}}],
    )

    signal = next(row for row in result.signals if row.id == "smart_money_turn")
    assert signal.lift == 100


def test_reference_group_classification_uses_documented_bounds() -> None:
    winners, controls = classify_reference_groups(
        [
            {"stage1_passed": True, "dist_from_52w_high_pct": -3,
             "dist_from_52w_low_pct": 50},
            {"stage1_passed": True, "hit_52w_low": True, "return_60d_pct": 9.9},
            {"stage1_passed": False, "dist_from_52w_high_pct": -1,
             "dist_from_52w_low_pct": 80},
            {"stage1_passed": True, "hit_52w_low": True, "return_60d_pct": 10},
        ]
    )

    assert len(winners) == 1
    assert len(controls) == 1


def test_calibrated_weights_are_bounded_and_can_exceed_base_stage_caps() -> None:
    # Price signals lift while flow/catalyst signals are noisier; the projected
    # weights stay within each base budget's +/-20% range and sum back to 100.
    winners = [
        {"signals": {"volume_breakout": True, "ma20_reclaim": True}}
        for _ in range(10)
    ]
    controls = [
        {"signals": {"volume_breakout": False, "ma20_reclaim": False,
                      "smart_money_turn": True, "twin_buy_streak": True,
                      "flow_price_divergence": True, "sector_leader_high": True,
                      "earnings_turnaround": True}}
        for _ in range(10)
    ]
    result = analyze_retrospective(winners, controls)
    weights = result.calibrated_weights.model_dump()

    assert weights["stage2_price"] == 36
    assert weights["stage3_flow"] == 32
    assert weights["stage4_catalyst"] == 32
    assert sum(weights.values()) == 100
    assert StageScores(stage2_price=36, stage3_flow=32, stage4_catalyst=32)


def test_signal_hits_can_be_derived_from_t0_window() -> None:
    window = []
    for offset in range(-30, 31):
        window.append(
            {
                "relative_day": offset,
                "open": 100,
                "close": 104 if offset == 2 else 100 + max(offset, 0) * 0.2,
                "volume_ratio_20d": 2.2 if offset == 2 else 1.0,
                "foreign_eok": 30 if 0 <= offset <= 20 else 0,
                "inst_eok": 25 if 0 <= offset <= 20 else 0,
                "market_cap_eok": 10_000,
                "twin_buy": 0 <= offset <= 3,
                "cum_smart_flow_eok": max(offset, 0) * 10,
                "close_above_ma20": offset >= 4,
                "ma20_slope_positive": offset >= 4,
                "sector_leader_high": offset == 0,
            }
        )
    hits = signal_hits({"window": window, "market_cap_eok": 10_000,
                        "earnings_turnaround": True})

    assert all(hits.values())


def test_backtest_calculates_hits_average_benchmark_and_drawdown() -> None:
    result = run_walk_forward_backtest(
        [
            {
                "picks": [
                    {"return_20d_pct": 5, "return_60d_pct": 10},
                    {"return_20d_pct": -2, "return_60d_pct": -5},
                ],
                "kospi_return_60d_pct": 2,
                "portfolio_return_pct": 3,
            },
            {
                "picks": [{"return_20d_pct": 1, "return_60d_pct": 5}],
                "kospi_return_60d_pct": 4,
                "portfolio_return_pct": -10,
            },
        ],
        lookback_label="테스트 워크포워드",
    )

    assert result.summary.sample_picks == 3
    assert result.summary.hit_rate_20d_pct == pytest.approx(66.7)
    assert result.summary.hit_rate_60d_pct == pytest.approx(66.7)
    assert result.summary.avg_return_60d_pct == pytest.approx(10 / 3, abs=0.01)
    assert result.summary.kospi_benchmark_60d_pct == 3
    assert result.summary.max_drawdown_pct == pytest.approx(-10)
    assert calculate_max_drawdown([100, 120, 90, 110]) == -25


def test_backtest_empty_data_is_valid() -> None:
    summary = run_walk_forward_backtest([]).summary

    assert summary.sample_picks == 0
    assert summary.hit_rate_20d_pct == 0
    assert summary.max_drawdown_pct == 0


def test_snapshot_checks_scores_against_calibrated_weights() -> None:
    payload = json.loads(SAMPLE.read_text(encoding="utf-8"))
    payload["retrospective"]["calibrated_weights"] = {
        "stage2_price": 36, "stage3_flow": 32, "stage4_catalyst": 32
    }
    payload["candidates"][0]["scores"] = {
        "stage2_price": 36, "stage3_flow": 32, "stage4_catalyst": 30
    }
    payload["candidates"][0]["total_score"] = 98

    parsed = RadarSnapshot.model_validate(payload)
    assert parsed.candidates[0].scores.stage2_price == 36

    payload["retrospective"]["calibrated_weights"]["stage2_price"] = 35
    payload["retrospective"]["calibrated_weights"]["stage3_flow"] = 33
    with pytest.raises(ValidationError, match="exceeds its calibrated weight"):
        RadarSnapshot.model_validate(payload)


def test_stage2_boundary_checks_high_discount_before_partial_score() -> None:
    result = score_stage2({"dist_from_52w_low_pct": 2, "dist_from_52w_high_pct": -14})

    assert result.details["bottom_position"] == 0
    assert any("15% 미만" in risk for risk in result.risks)


def test_stage4_does_not_score_catchup_without_sector_leader() -> None:
    result = score_stage4({"sector_context": {"catchup_gap_pct": 30, "sector_high_count": 0}})

    assert result.details["sector_catchup"] == 0
    assert any("대장주" in risk for risk in result.risks)


def test_cli_run_and_validate_end_to_end(tmp_path) -> None:
    output = tmp_path / "snapshot.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    run = subprocess.run(
        [sys.executable, "-m", "k_bottom_radar", "run", "--output", str(output)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert "mode=sample" in run.stdout

    validate = subprocess.run(
        [sys.executable, "-m", "k_bottom_radar", "validate", "--input", str(output)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert validate.returncode == 0, validate.stderr
    assert "snapshot valid" in validate.stdout


def test_cli_runs_scoring_retrospective_and_backtest_bundle(tmp_path) -> None:
    payload = json.loads(SAMPLE.read_text(encoding="utf-8"))
    stock = payload["candidates"][0]
    stock.update(
        {
            "normal_listing": True,
            "is_common_stock": True,
            "consecutive_operating_loss_years": 0,
            "capital_impaired": False,
            "debt_ratio_pct": 34.2,
            "recent_bars": [{"open": 80000, "close": 83000, "volume_ratio_20d": 2.5}],
            "volume_std_20d": 3,
            "volume_std_60d": 5,
            "ma20": 80000,
            "ma20_slope_positive": True,
            "earnings_turnaround": True,
            "shareholder_event": True,
        }
    )
    bundle = {
        "data_mode": "sample",
        "market_date": "2026-12-22",
        "data_sources": ["test fixture"],
        "stocks": [stock],
        "winners": [{"signals": {signal_id: True for signal_id in SIGNALS}}],
        "controls": [{"signals": {signal_id: False for signal_id in SIGNALS}}],
        "backtest_periods": [
            {
                "picks": [{"return_20d_pct": 2, "return_60d_pct": 5}],
                "kospi_return_60d_pct": 1,
                "portfolio_return_pct": 5,
            }
        ],
    }
    input_path = tmp_path / "bundle.json"
    output_path = tmp_path / "generated.json"
    input_path.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")

    run = subprocess.run(
        [sys.executable, "-m", "k_bottom_radar", "run", "--input", str(input_path),
         "--output", str(output_path)],
        cwd=ROOT, env=env, text=True, capture_output=True, check=False,
    )

    assert run.returncode == 0, run.stderr
    generated = RadarSnapshot.model_validate_json(output_path.read_text(encoding="utf-8"))
    assert generated.meta.final_candidate_count == 1
    assert generated.backtest.sample_picks == 1
    assert generated.retrospective.winner_count == 1
    assert generated.candidates[0].grade in {"S", "A", "B"}


def test_candidate_cutoffs_exclude_low_scores_and_far_from_low_but_keep_full_sector_context(
    tmp_path: Path, monkeypatch
) -> None:
    payload = json.loads(SAMPLE.read_text(encoding="utf-8"))
    strong = payload["candidates"][0]
    strong.update(
        {
            "ticker": "000001",
            "name": "바닥반등 후보",
            "sector": "테스트 업종",
            "normal_listing": True,
            "is_common_stock": True,
            "consecutive_operating_loss_years": 0,
            "capital_impaired": False,
            "debt_ratio_pct": 34.2,
            "recent_bars": [{"open": 80000, "close": 83000, "volume_ratio_20d": 2.5}],
            "volume_std_20d": 3,
            "volume_std_60d": 5,
            "ma20": 80000,
            "ma20_slope_positive": True,
            "earnings_turnaround": True,
            "shareholder_event": True,
        }
    )
    weak = json.loads(json.dumps(strong))
    weak.update(
        {
            "ticker": "000002",
            "name": "저득점 후보",
            "market_cap_eok": 1_000,
            "dist_from_52w_low_pct": 20.0,
            "dist_from_52w_high_pct": -30.0,
            "flow_20d": {
                "foreign_eok": 0,
                "inst_eok": 0,
                "retail_eok": 0,
                "smart_money_mcap_pct": 0,
                "twin_buy_days": 0,
                "divergence_detected": False,
            },
            "recent_bars": [],
            "volume_ratio_20d": 0,
            "ma20": None,
            "ma60": None,
            "ma20_slope_positive": False,
            "above_ma60": False,
            "earnings_turnaround": False,
            "shareholder_event": False,
            "pbr": 1.8,
            "roe_pct": 0,
            "smart_money_5d_eok": 1.0,
        }
    )
    far_from_low_leader = json.loads(json.dumps(strong))
    far_from_low_leader.update(
        {
            "ticker": "000003",
            "name": "급등 업종 대장주",
            "market_cap_eok": 100_000,
            "dist_from_52w_low_pct": 269.6,
            "dist_from_52w_high_pct": -1.0,
        }
    )
    early_reversal = json.loads(json.dumps(strong))
    early_reversal.update(
        {
            "ticker": "000004",
            "name": "수급 반전 초입",
            "flow_20d": {
                "foreign_eok": -180,
                "inst_eok": 20,
                "retail_eok": 0,
                "smart_money_mcap_pct": -0.2,
                "twin_buy_days": 0,
                "divergence_detected": False,
            },
            "smart_money_5d_eok": 8.0,
        }
    )
    negative_flow = json.loads(json.dumps(early_reversal))
    negative_flow.update(
        {
            "ticker": "000005",
            "name": "수급 매도 지속",
            "smart_money_5d_eok": -8.0,
        }
    )
    stocks = [strong, weak, far_from_low_leader, early_reversal, negative_flow]
    _assign_sector_context([{"stock": stock} for stock in stocks])
    weak_score = sum(score_candidate(weak)["scores"].values())
    far_leader_score = sum(score_candidate(far_from_low_leader)["scores"].values())
    bundle = {
        "market_date": "2026-12-22",
        "data_mode": "live",
        "data_sources": ["mock"],
        "universe_count": len(stocks),
        "stocks": stocks,
        "reference_observations": [
            {
                "stage1_passed": True,
                "dist_from_52w_low_pct": far_from_low_leader["dist_from_52w_low_pct"],
                "dist_from_52w_high_pct": far_from_low_leader["dist_from_52w_high_pct"],
            },
            {
                "stage1_passed": True,
                "hit_52w_low": True,
                "return_60d_pct": 4.0,
                "dist_from_52w_low_pct": 2.0,
                "dist_from_52w_high_pct": -60.0,
            },
        ],
    }

    no_sector_cap = RadarConfig(max_candidates_per_sector=0)
    default_snapshot = _build_snapshot(bundle, config=no_sector_cap)
    no_score_cutoff = _build_snapshot(bundle, min_score=0, config=no_sector_cap)
    negative_flow_allowed = _build_snapshot(
        bundle, min_score=0,
        config=RadarConfig(require_positive_smart_flow=False, max_candidates_per_sector=0),
    )

    assert weak_score < 50
    assert far_leader_score >= 50
    assert default_snapshot.meta.passed_stage1_count == 5
    assert default_snapshot.retrospective.winner_count == 1
    assert default_snapshot.retrospective.control_count == 1
    assert {candidate.ticker for candidate in default_snapshot.candidates} == {"000001", "000004"}
    assert {candidate.ticker for candidate in no_score_cutoff.candidates} == {
        "000001", "000002", "000004"
    }
    assert {candidate.ticker for candidate in negative_flow_allowed.candidates} == {
        "000001", "000002", "000004", "000005"
    }
    strong_candidate = default_snapshot.candidates[0]
    assert strong_candidate.sector_context.leader_ticker == "000003"
    assert strong_candidate.sector_context.catchup_gap_pct > 0
    reversal_candidate = next(
        candidate for candidate in default_snapshot.candidates if candidate.ticker == "000004"
    )
    assert "20일 누적 수급은 음수이나 최근 5거래일 외인·기관 순매수로 반전 초입" in reversal_candidate.risk_notes
    assert "smart_money_5d_eok" not in reversal_candidate.model_dump()

    monkeypatch.delenv("RADAR_REQUIRE_POSITIVE_SMART_FLOW", raising=False)
    input_path = tmp_path / "bundle.json"
    output_path = tmp_path / "snapshot.json"
    input_path.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    cli_snapshot = run_command(
        input_path,
        output_path,
        min_score=0,
        allow_negative_flow=True,
    )
    assert "000005" in {candidate.ticker for candidate in cli_snapshot.candidates}
    assert output_path.exists()


def test_cli_parses_allow_negative_flow_option() -> None:
    args = build_parser().parse_args([
        "run", "--output", "radar.json", "--allow-negative-flow"
    ])

    assert args.allow_negative_flow is True

"""Boundary, exclusion, grade, and explanation tests for the four-stage funnel."""

import pytest

from k_bottom_radar.screener import (
    evaluate_stage1,
    filter_stage1,
    grade_for_score,
    score_candidate,
    score_stage2,
    score_stage3,
    score_stage4,
)
from k_bottom_radar.config import RadarConfig
from k_bottom_radar.models import Stage1Checks


@pytest.fixture

def safe_stock() -> dict:
    return {
        "normal_listing": True,
        "is_common_stock": True,
        "market_cap_eok": 800,
        "avg_value_20d_eok": 10,
        "consecutive_operating_loss_years": 0,
        "capital_impaired": False,
        "sector": "반도체",
        "debt_ratio_pct": 100,
        "overhang_safe": True,
    }


def test_stage1_accepts_safe_common_stock(safe_stock: dict) -> None:
    result = evaluate_stage1(safe_stock)

    assert result.passed
    assert all(result.checks.values())
    assert not result.failed_reasons


@pytest.mark.parametrize(
    ("field", "value", "failed_check"),
    [
        ("normal_listing", False, "normal_listing"),
        ("is_common_stock", False, "common_stock"),
        ("market_cap_eok", 499, "market_cap_ok"),
        ("avg_value_20d_eok", 4.99, "liquidity_ok"),
        ("consecutive_operating_loss_years", 3, "financial_safe"),
        ("capital_impaired", True, "financial_safe"),
        ("debt_ratio_pct", 300.1, "debt_ok"),
        ("overhang_safe", False, "overhang_safe"),
    ],
)
def test_stage1_blocks_each_failed_gate(
    safe_stock: dict, field: str, value: object, failed_check: str
) -> None:
    safe_stock[field] = value

    result = evaluate_stage1(safe_stock)

    assert not result.passed
    assert not result.checks[failed_check]
    assert result.failed_reasons


def test_stage1_exempts_financial_sector_from_debt_ratio(safe_stock: dict) -> None:
    safe_stock["sector"] = "은행"
    safe_stock["debt_ratio_pct"] = 900

    assert evaluate_stage1(safe_stock).checks["debt_ok"]


def test_stage1_passes_inclusive_numeric_thresholds(safe_stock: dict) -> None:
    safe_stock.update(
        {
            "market_cap_eok": 800,
            "avg_value_20d_eok": 5,
            "debt_ratio_pct": 300,
            "consecutive_operating_loss_years": 2,
        }
    )

    assert evaluate_stage1(safe_stock).passed


def test_stage1_optional_minimum_price_and_private_exclusion_count(safe_stock: dict) -> None:
    safe_stock["current_price"] = 946
    default_result = evaluate_stage1(safe_stock, RadarConfig(min_market_cap_eok=800))
    assert default_result.passed
    assert default_result.checks["price_ok"] is True

    configured = RadarConfig(min_market_cap_eok=800, min_price_won=1000)
    blocked = evaluate_stage1(safe_stock, configured)
    survivors, exclusions = filter_stage1([safe_stock], configured)

    assert blocked.checks["price_ok"] is False
    assert not blocked.passed
    assert survivors == []
    assert exclusions["price_ok"] == 1
    assert set(Stage1Checks.model_fields) == {
        "normal_listing", "liquidity_ok", "financial_safe", "debt_ok", "overhang_safe"
    }


def test_stage2_scores_optimal_bottom_breakout_and_trend(safe_stock: dict) -> None:
    safe_stock.update(
        {
            "dist_from_52w_low_pct": 5,
            "dist_from_52w_high_pct": -30,
            "recent_bars": [{"open": 100, "close": 104, "volume_ratio_20d": 2}],
            "volume_std_20d": 3,
            "volume_std_60d": 5,
            "current_price": 110,
            "ma20": 100,
            "ma20_slope_positive": True,
        }
    )

    result = score_stage2(safe_stock)

    assert result.score == 30
    assert result.details == {
        "bottom_position": 12,
        "volume_breakout": 10,
        "trend_reversal": 8,
        "rebound_confirmed": True,
        "rebound_signals": ("20일선 회복", "거래량 기준봉", "추세 양전환"),
        "rebound_penalty": 0.0,
    }
    assert len(result.evidence) >= 3


def test_stage2_penalizes_stocks_without_a_rebound_signal(safe_stock: dict) -> None:
    safe_stock.update({"dist_from_52w_low_pct": 5, "dist_from_52w_high_pct": -30})

    stage = score_stage2(safe_stock)
    failed_gate = dict(safe_stock, is_common_stock=False)
    candidate = score_candidate(failed_gate)

    assert stage.score == 6.0
    assert stage.details["rebound_confirmed"] is False
    assert stage.details["rebound_signals"] == ()
    assert "아직 20일선 회복" in stage.risks[0]
    assert candidate["total_score"] == 0.0  # Stage 1 hard-gate contract stays intact.
    assert candidate["rebound_confirmed"] is False
    assert candidate["rebound_signals"] == []
    assert any("아직 20일선 회복" in note for note in candidate["risk_notes"])


@pytest.mark.parametrize(("distance", "expected_min"), [(0, 4), (4.9, 7), (25.1, 7), (35, 4)])
def test_stage2_scores_boundary_bottom_distances(
    safe_stock: dict, distance: float, expected_min: float
) -> None:
    safe_stock.update({"dist_from_52w_low_pct": distance, "dist_from_52w_high_pct": -35})

    result = score_stage2(safe_stock)

    assert expected_min <= result.details["bottom_position"] <= 8


def test_stage2_rejects_small_high_discount_and_new_low(safe_stock: dict) -> None:
    safe_stock.update({"dist_from_52w_low_pct": 10, "dist_from_52w_high_pct": -14})
    assert score_stage2(safe_stock).details["bottom_position"] == 0

    safe_stock["dist_from_52w_high_pct"] = -40
    safe_stock["new_52w_low"] = True
    result = score_stage2(safe_stock)
    assert result.details["bottom_position"] == 0
    assert any("신저가" in risk for risk in result.risks)


@pytest.mark.parametrize(
    ("relative_strength", "expected", "reason_key"),
    [(3.0, 2.0, "evidence"), (0.0, 1.0, "evidence"), (-8.0, 0.0, "risk")],
)
def test_stage2_scores_relative_strength_within_trend_cap(
    relative_strength: float, expected: float, reason_key: str,
) -> None:
    result = score_stage2({"relative_strength_20d_pct": relative_strength})

    assert result.details["trend_reversal"] == expected
    assert 0 <= result.details["trend_reversal"] <= 8
    reasons = result.evidence if reason_key == "evidence" else result.risks
    assert any("상대강도" in reason for reason in reasons)


def test_stage3_normalizes_flow_and_scores_boundary_and_divergence(safe_stock: dict) -> None:
    safe_stock["market_cap_eok"] = 10_000
    safe_stock["flow_20d"] = {"smart_money_mcap_pct": 0.3, "twin_buy_days": 4}

    result = score_stage3(safe_stock)

    assert result.details["smart_money_intensity"] == 3.2
    assert result.details["twin_buy_persistence"] == 4
    assert result.score == 7.2

    safe_stock["flow_20d"] = {
        "smart_money_mcap_pct": 1.5,
        "twin_buy_days": 8,
        "divergence_detected": True,
    }
    safe_stock["prior_foreign_20d_eok"] = -100
    safe_stock["prior_inst_20d_eok"] = -100
    safe_stock["flow_20d"].update({"foreign_eok": 100, "inst_eok": 100})
    result = score_stage3(safe_stock)
    assert result.score == 35


def test_stage3_detects_price_flow_divergence_from_series(safe_stock: dict) -> None:
    safe_stock["flow_20d"] = {"smart_money_mcap_pct": 0.2, "twin_buy_days": 0}
    safe_stock["price_series"] = [
        {"close": 100 + index * 0.5, "cum_smart_flow_eok": index * 10}
        for index in range(20)
    ]

    result = score_stage3(safe_stock)

    assert result.details["flow_price_divergence"] == 8


@pytest.mark.parametrize(
    ("five_day", "expected_score", "expected_momentum"),
    [(35.0, 5.2, 2.0), (-30.0, 0.2, -3.0)],
)
def test_stage3_scores_recent_five_day_flow_momentum(
    safe_stock: dict, five_day: float, expected_score: float, expected_momentum: float,
) -> None:
    safe_stock["flow_20d"] = {
        "foreign_eok": 80.0, "inst_eok": 20.0, "smart_money_mcap_pct": 0.3,
        "twin_buy_days": 0,
    }
    safe_stock["smart_money_5d_eok"] = five_day

    result = score_stage3(safe_stock)

    assert result.details["short_term_flow_momentum"] == expected_momentum
    assert result.score == expected_score
    reasons = result.evidence if expected_momentum > 0 else result.risks
    assert any("5거래일" in reason for reason in reasons)


def test_stage4_scores_sector_earnings_valuation_and_event(safe_stock: dict) -> None:
    safe_stock.update(
        {
            "sector_context": {
                "leader_name": "대장주",
                "leader_dist_52w_high_pct": -5,
                "catchup_gap_pct": 35,
                "sector_high_count": 1,
            },
            "earnings_turnaround": True,
            "fundamentals": {"pbr": 1.0, "roe_pct": 2.0},
            "shareholder_event": True,
        }
    )

    result = score_stage4(safe_stock)

    assert result.score == 35
    assert result.details == {
        "sector_catchup": 15, "earnings_turnaround": 12, "valuation_and_events": 8
    }
    assert any("키맞추기 갭" in reason for reason in result.evidence)


def test_stage4_rewards_profitable_undervaluation_and_limits_value_trap(safe_stock: dict) -> None:
    profitable = dict(safe_stock, fundamentals={"pbr": 0.8, "per": 10, "roe_pct": 4})
    profitable_result = score_stage4(profitable)
    assert profitable_result.details["valuation_and_events"] == 7
    assert any("수익성 동반 저평가" in reason for reason in profitable_result.evidence)

    value_trap = dict(
        safe_stock,
        fundamentals={"pbr": 0.7, "per": None, "roe_pct": -4, "op_margin_pct": -3},
        earnings_turnaround=False,
        shareholder_event=False,
    )
    trap_result = score_stage4(value_trap)
    assert trap_result.details["valuation_and_events"] == 2.5
    assert any("밸류트랩" in reason for reason in trap_result.risks)


def test_grade_boundaries() -> None:
    assert grade_for_score(80) == "S"
    assert grade_for_score(79.9) == "A"
    assert grade_for_score(68) == "A"
    assert grade_for_score(67.9) == "B"


def test_candidate_aggregate_scores_and_generates_korean_reasons(safe_stock: dict) -> None:
    safe_stock.update(
        {
            "dist_from_52w_low_pct": 10,
            "dist_from_52w_high_pct": -40,
            "recent_bars": [{"open": 100, "close": 104, "volume_ratio_20d": 2}],
            "volume_std_20d": 3,
            "volume_std_60d": 5,
            "current_price": 110,
            "ma20": 100,
            "ma20_slope_positive": True,
            "flow_20d": {"smart_money_mcap_pct": 1.5, "twin_buy_days": 8,
                         "divergence_detected": True, "foreign_eok": 100, "inst_eok": 100},
            "prior_foreign_20d_eok": -100,
            "prior_inst_20d_eok": -100,
            "sector_context": {"leader_name": "대장주", "leader_dist_52w_high_pct": -2,
                               "catchup_gap_pct": 35, "sector_high_count": 1},
            "earnings_turnaround": True,
            "fundamentals": {"pbr": 0.8, "roe_pct": 8},
            "shareholder_event": True,
        }
    )

    result = score_candidate(safe_stock)

    assert result["passed"]
    assert result["total_score"] == sum(result["scores"].values()) == 100
    assert result["grade"] == "S"
    assert 3 <= len(result["evidence_reasons"]) <= 4
    assert 1 <= len(result["risk_notes"]) <= 2
    assert set(result["stage1_checks"]) == {
        "normal_listing", "liquidity_ok", "financial_safe", "debt_ok", "overhang_safe"
    }


def test_failed_stage1_gate_zeroes_candidate_score(safe_stock: dict) -> None:
    safe_stock["is_common_stock"] = False

    result = score_candidate(safe_stock)

    assert not result["passed"]
    assert result["total_score"] == 0
    assert result["grade"] == "B"
    assert not result["evidence_reasons"]
    assert result["risk_notes"]

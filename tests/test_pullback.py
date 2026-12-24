from __future__ import annotations

from datetime import date
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from k_bottom_radar.cli import main
from k_bottom_radar.pipeline import build_pullback_snapshot
from k_bottom_radar.pullback_models import PullbackSnapshot
from k_bottom_radar.screener.pullback import pullback_gate_failures, score_pullback


SAMPLE_PATH = Path("data/pullback_snapshot.sample.json")


def strong_stock(ticker: str = "000001") -> dict:
    return {
        "ticker": ticker,
        "name": "눌림전자",
        "market": "KOSPI",
        "sector": "반도체",
        "normal_listing": True,
        "is_common_stock": True,
        "market_cap_eok": 2000,
        "debt_ratio_pct": 100,
        "avg_value_20d_eok": 100,
        "current_price": 110,
        "change_1d_pct": 2.0,
        "dist_from_52w_high_pct": -10,
        "dist_from_52w_low_pct": 60,
        "ma20": 100,
        "ma60": 95,
        "volume_ratio_20d": 1.2,
        "vol_dryup_10_60_ratio": 0.7,
        "relative_strength_20d_pct": 7,
        "flow_20d": {
            "foreign_eok": 100,
            "inst_eok": 100,
            "retail_eok": -150,
            "smart_money_mcap_pct": 1.0,
            "twin_buy_days": 10,
            "divergence_detected": False,
        },
        "smart_money_5d_eok": 80,
        "fundamentals": {
            "per": 10,
            "pbr": 1.2,
            "roe_pct": 20,
            "debt_ratio_pct": 100,
            "op_margin_pct": 10,
            "turnaround_label": "영업이익 성장",
        },
        "earnings_turnaround": True,
        "recent_bars": [{"open": 100, "close": 105, "volume_ratio_20d": 2.5}],
        "ma20_slope_positive": True,
        "above_ma60": True,
        "price_series": [
            {"date": f"12-{day:02d}", "close": 100 + day, "cum_smart_flow_eok": float(day)}
            for day in range(1, 11)
        ],
        "naver_url": f"https://stock.naver.com/domestic/stock/{ticker}/price",
    }


def test_sample_pullback_contract_and_cli_validation(capsys) -> None:
    snapshot = PullbackSnapshot.model_validate_json(SAMPLE_PATH.read_text(encoding="utf-8"))
    assert snapshot.meta.final_candidate_count == 2
    assert main(["validate-pullback", "--input", str(SAMPLE_PATH)]) == 0
    assert "pullback snapshot valid" in capsys.readouterr().out


def test_pullback_contract_rejects_extra_fields_and_bad_invariants() -> None:
    payload = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    payload["unexpected"] = True
    with pytest.raises(ValidationError):
        PullbackSnapshot.model_validate(payload)
    payload = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    payload["candidates"][1]["rank"] = 1
    with pytest.raises(ValidationError, match="ranks"):
        PullbackSnapshot.model_validate(payload)
    payload = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    payload["candidates"][0]["scores"]["trend_pullback"] += 1
    with pytest.raises(ValidationError, match="score sum"):
        PullbackSnapshot.model_validate(payload)


def test_pullback_hard_gates_and_negative_flow_override() -> None:
    stock = strong_stock()
    assert pullback_gate_failures(stock, stage1_passed=True) == []
    stock["avg_value_20d_eok"] = 9.9
    stock["dist_from_52w_high_pct"] = -4.9
    stock["current_price"] = 90
    stock["flow_20d"]["smart_money_mcap_pct"] = 0
    stock["smart_money_5d_eok"] = 0
    failures = pullback_gate_failures(stock, stage1_passed=True)
    assert len(failures) == 4
    assert pullback_gate_failures(stock, stage1_passed=True, allow_negative_flow=True) == failures[:-1]
    assert "Stage 1" in pullback_gate_failures(stock, stage1_passed=False)[0]


def test_pullback_blocks_same_day_selloff_at_minus_four_percent() -> None:
    stock = strong_stock()
    stock["change_1d_pct"] = -4.0
    failures = pullback_gate_failures(stock, stage1_passed=True)
    assert "당일 -4% 이하 급락 음봉 (하락 진정 확인 필요)" in failures
    stock["change_1d_pct"] = -3.99
    assert not any("급락 음봉" in reason for reason in pullback_gate_failures(stock, stage1_passed=True))


@pytest.mark.parametrize(
    ("change", "deduction", "risk"),
    [
        (8.0, 5.0, "당일 +8% 이상 단기 급등 구간이므로 눌림 재확인 후 분할 접근을 권장합니다."),
        (11.99, 5.0, "당일 +8% 이상 단기 급등 구간이므로 눌림 재확인 후 분할 접근을 권장합니다."),
        (12.0, 10.0, "당일 +12% 이상 급등 슈팅 구간으로 추격 매수 리스크가 높습니다."),
    ],
)
def test_pullback_intraday_rally_deduction_and_tier_limit(change, deduction, risk) -> None:
    stock = strong_stock()
    stock["relative_strength_20d_pct"] = 1.25
    stock["flow_20d"]["smart_money_mcap_pct"] = 0.37
    stock["flow_20d"]["twin_buy_days"] = 3
    stock["smart_money_5d_eok"] = 71
    stock["vol_dryup_10_60_ratio"] = 1.01
    baseline = score_pullback(stock)
    stock["change_1d_pct"] = change
    result = score_pullback(stock)
    assert result["scores"]["trend_pullback"] == baseline["scores"]["trend_pullback"] - deduction
    assert result["total_score"] == sum(result["scores"].values())
    assert risk in result["risk_notes"]
    if change >= 12:
        assert result["pullback_tier"] == "B_TREND_READY"


def test_pullback_sector_cap_applies_after_score_order_and_zero_disables() -> None:
    stocks = [
        strong_stock("000001"),
        strong_stock("000002"),
        strong_stock("000003"),
        strong_stock("000004"),
    ]
    for stock in stocks[:3]:
        stock["sector"] = "반도체"
    stocks[3]["sector"] = "자동차"
    bundle = {
        "market_date": "2026-12-24",
        "data_mode": "live",
        "market_regime": "BULL",
        "universe_count": 4,
        "data_sources": ["naver_stock_api"],
        "stocks": stocks,
    }
    capped = build_pullback_snapshot(bundle, max_per_sector=1)
    assert [item.ticker for item in capped.candidates] == ["000001", "000004"]
    assert [item.rank for item in capped.candidates] == [1, 2]
    uncapped = build_pullback_snapshot(bundle, max_per_sector=0)
    assert [item.ticker for item in uncapped.candidates] == ["000001", "000002", "000003", "000004"]


def test_pullback_scores_tier_and_same_bundle_build() -> None:
    stock = strong_stock()
    result = score_pullback(stock)
    assert result["total_score"] == 100
    assert result["pullback_tier"] == "A_DOUBLE_PASS"
    assert result["rebound_confirmed"] is True
    bundle = {
        "market_date": "2026-12-24",
        "data_mode": "live",
        "market_regime": "BULL",
        "universe_count": 1,
        "data_sources": ["naver_stock_api"],
        "stocks": [stock],
    }
    snapshot = build_pullback_snapshot(bundle)
    assert snapshot.meta.pullback_qualified_count == 1
    assert snapshot.candidates[0].pullback_tier == "A_DOUBLE_PASS"
    assert snapshot.candidates[0].rank == 1


@pytest.mark.parametrize(
    ("current_price", "expected_tier"),
    [(110, "A_DOUBLE_PASS"), (99, "B_TREND_READY"), (95, "C_WATCH")],
)
def test_pullback_tiers_follow_double_pass_trend_and_watch_rules(current_price, expected_tier) -> None:
    stock = strong_stock()
    if current_price != 110:
        stock["flow_20d"]["smart_money_mcap_pct"] = 0
    stock["current_price"] = current_price
    result = score_pullback(stock)
    assert result["pullback_tier"] == expected_tier


def test_run_sample_mode_writes_pullback_copy(tmp_path) -> None:
    output = tmp_path / "pullback.json"
    assert main(["run", "--output", str(tmp_path / "radar.json"), "--pullback-output", str(output)]) == 0
    copied = PullbackSnapshot.model_validate_json(output.read_text(encoding="utf-8"))
    assert copied.meta.data_mode == "sample"

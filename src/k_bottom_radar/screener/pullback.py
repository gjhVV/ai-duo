"""Hard gates and 100 point scoring for the 52 week high pullback track."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..config import DEFAULT_CONFIG, RadarConfig
from .common import number
from .stage2_price import score_stage2


def _flow(stock: Mapping[str, Any]) -> Mapping[str, Any]:
    value = stock.get("flow_20d")
    return value if isinstance(value, Mapping) else {}


def pullback_gate_failures(
    stock: Mapping[str, Any],
    *,
    stage1_passed: bool,
    allow_negative_flow: bool = False,
) -> list[str]:
    """Return hard-gate failures in a stable, human-readable order."""
    failures: list[str] = []
    if not stage1_passed:
        failures.append("Stage 1 지뢰 제거 기준 미통과")
    if number(stock.get("avg_value_20d_eok")) < 10.0:
        failures.append("20일 평균 거래대금 10억 원 미달")
    high = number(stock.get("dist_from_52w_high_pct"), float("nan"))
    if not -20.0 <= high <= -5.0:
        failures.append("52주 고점 대비 눌림 이격 -20%~-5% 범위 밖")
    change_1d_pct = number(stock.get("change_1d_pct"))
    if change_1d_pct <= -4.0:
        failures.append("당일 -4% 이하 급락 음봉 (하락 진정 확인 필요)")
    price = number(stock.get("current_price"))
    ma60 = number(stock.get("ma60"))
    if ma60 > 0 and price < ma60 * 0.98:
        failures.append("현재가가 60일선의 98% 아래")
    flow = _flow(stock)
    smart_pct = number(flow.get("smart_money_mcap_pct"))
    smart_5d = number(stock.get("smart_money_5d_eok"))
    if not allow_negative_flow and not (smart_pct > 0 or smart_5d > 0):
        failures.append("20일·5일 외인/기관 순매수 기준 미충족")
    return failures


def score_pullback(
    stock: Mapping[str, Any],
    *,
    stage1_passed: bool = True,
    allow_negative_flow: bool = False,
    config: RadarConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Score a stock and return component scores, tier, and concise evidence.

    Hard gates are reported separately from scoring. Callers should only emit
    a candidate when ``gate_failures`` is empty and ``total_score >= 50``.
    """
    failures = pullback_gate_failures(
        stock,
        stage1_passed=stage1_passed,
        allow_negative_flow=allow_negative_flow,
    )
    close = number(stock.get("current_price"))
    change_1d_pct = number(stock.get("change_1d_pct"))
    high_distance = number(stock.get("dist_from_52w_high_pct"), -100.0)
    ma20 = number(stock.get("ma20"))
    ma60 = number(stock.get("ma60"))
    rs = number(stock.get("relative_strength_20d_pct"), 0.0)

    # Pullback depth: 12 points at -14%..-7%, linearly tapering at the edges.
    if -14.0 <= high_distance <= -7.0:
        depth = 12.0
    elif -20.0 <= high_distance < -14.0:
        depth = 12.0 * (high_distance + 20.0) / 6.0
    elif -7.0 < high_distance <= -5.0:
        depth = 12.0 * (-5.0 - high_distance) / 2.0
    else:
        depth = 0.0
    ma_support = (
        10.0
        if ma20 > 0 and close >= ma20
        else 6.0 if ma20 > 0 and close >= ma20 * 0.98 else 0.0
    )
    ma60_support = 5.0 if ma60 > 0 and close >= ma60 else 0.0
    rs_score = 8.0 if rs >= 5.0 else 5.0 if rs >= 0 else max(0.0, 5.0 + rs * 0.5)
    trend = min(35.0, depth + ma_support + ma60_support + rs_score)
    if change_1d_pct >= 12.0:
        trend = max(0.0, trend - 10.0)
    elif change_1d_pct >= 8.0:
        trend = max(0.0, trend - 5.0)
    trend = round(trend, 1)

    flow = _flow(stock)
    smart_pct = number(flow.get("smart_money_mcap_pct"))
    smart_5d = number(stock.get("smart_money_5d_eok"))
    twin_days = max(0.0, number(flow.get("twin_buy_days")))
    flow_strength = min(16.0, max(0.0, smart_pct * 16.0))
    twin_score = min(6.0, twin_days * 0.6)
    net20 = number(flow.get("foreign_eok")) + number(flow.get("inst_eok"))
    if smart_5d > 0 and net20 > 0 and smart_5d >= net20 * 0.35:
        five_day_score = 5.0
    elif smart_5d > 0:
        five_day_score = 3.0
    else:
        five_day_score = 0.0
    dryup_ratio = stock.get("vol_dryup_10_60_ratio")
    if dryup_ratio is None:
        dryup_score = 0.0
    else:
        ratio = max(0.0, number(dryup_ratio, 9.0))
        dryup_score = 8.0 if ratio <= 0.85 else max(0.0, 8.0 * (1.2 - ratio) / 0.35)
    flow_score = round(min(35.0, flow_strength + twin_score + five_day_score + dryup_score), 1)

    fundamentals = stock.get("fundamentals")
    fundamentals = fundamentals if isinstance(fundamentals, Mapping) else {}
    op_margin = number(fundamentals.get("op_margin_pct"))
    roe = number(fundamentals.get("roe_pct"))
    debt = number(fundamentals.get("debt_ratio_pct"), float("inf"))
    growth = number(stock.get("yoy_op_profit_growth_pct"), 0.0) > 0 or number(
        stock.get("op_margin_change_qoq_pct"), 0.0
    ) > 0 or bool(stock.get("earnings_turnaround"))
    earnings_score = (6.0 if op_margin > 0 else 0.0) + (4.0 if growth else 0.0)
    earnings_score += min(3.0, max(0.0, roe / 10.0 * 3.0))
    earnings_score += 3.0 if debt <= 150 else 2.0 if debt <= 250 else 0.0

    stage2 = score_stage2(stock, config)
    rebound_signals = list(stock.get("rebound_signals") or stage2.details.get("rebound_signals", ()))
    rebound_confirmed = bool(stock.get("rebound_confirmed", bool(rebound_signals)))
    rebound_score = min(14.0, len(rebound_signals) / 3.0 * 14.0) if rebound_signals else 0.0
    catalyst = round(min(30.0, earnings_score + rebound_score), 1)
    scores = {
        "trend_pullback": trend,
        "flow_dryup": flow_score,
        "catalyst_rebound": catalyst,
    }
    # Sum the exported component values directly so the public equality
    # invariant remains exact even for binary floating-point tenths.
    total = sum(scores.values())
    close_ma20 = ma20 > 0 and close >= ma20 * 0.98
    if total >= 76 and rebound_confirmed and smart_pct > 0 and change_1d_pct < 12.0:
        tier = "A_DOUBLE_PASS"
    elif total >= 62 and close_ma20:
        tier = "B_TREND_READY"
    elif total >= 50:
        tier = "C_WATCH"
    else:
        tier = None
    grade = "S" if total >= 80 else "A" if total >= 68 else "B"

    evidence = [
        f"52주 고점 대비 {high_distance:.1f}% 눌림, 추세·눌림 {trend:.1f}/35점",
        f"외인·기관 20일 시총비 {smart_pct:+.2f}% 및 거래량 응축 {flow_score:.1f}/35점",
        f"실적·반등 확인 {catalyst:.1f}/30점 ({len(rebound_signals)}개 반등 신호)",
    ]
    risks: list[str] = []
    if not rebound_confirmed:
        risks.append("아직 20일선 회복·거래량 기준봉·추세 양전환 반등 신호가 확인되지 않았습니다.")
    if change_1d_pct >= 12.0:
        risks.append("당일 +12% 이상 급등 슈팅 구간으로 추격 매수 리스크가 높습니다.")
    elif change_1d_pct >= 8.0:
        risks.append("당일 +8% 이상 단기 급등 구간이므로 눌림 재확인 후 분할 접근을 권장합니다.")
    if rs < 0:
        risks.append(f"20일 상대강도가 지수 대비 {rs:.1f}%p로 약합니다.")
    if not failures and total < 50:
        risks.append("눌림목 점수가 50점 미만이라 최종 관찰 후보에서 제외되었습니다.")
    return {
        "gate_failures": failures,
        "scores": scores,
        "total_score": total,
        "grade": grade,
        "pullback_tier": tier,
        "rebound_confirmed": rebound_confirmed,
        "rebound_signals": rebound_signals,
        "evidence_reasons": evidence,
        "risk_notes": risks,
    }

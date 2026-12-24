"""Stage 4: sector catch-up, earnings catalysts, and valuation (35 pts)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..config import DEFAULT_CONFIG, RadarConfig
from .common import StageResult, get_metric, number


def score_stage4(stock: Mapping[str, Any], config: RadarConfig = DEFAULT_CONFIG) -> StageResult:
    """Score sector leadership (15), earnings (12), and valuation/events (8)."""
    sector = stock.get("sector_context")
    sector = sector if isinstance(sector, Mapping) else stock
    leader_name = str(get_metric(sector, "leader_name", "name", default="") or "")
    leader_high_distance = get_metric(
        sector, "leader_dist_52w_high_pct", "leader_high_distance_pct"
    )
    leader_distance = number(leader_high_distance, float("nan"))
    sector_high_count = int(number(get_metric(sector, "sector_high_count", default=0)))
    catchup_gap = number(get_metric(sector, "catchup_gap_pct", "sector_catchup_gap_pct"))
    sector_score = 0.0
    evidence: list[str] = []
    risks: list[str] = []
    leader_at_high = leader_distance == leader_distance and (
        leader_distance >= config.stage4_leader_high_distance_max_pct
    )
    if leader_at_high:
        sector_score += 8.0
        label = f"{leader_name} 대장주" if leader_name else "업종 대장주"
        evidence.append(f"{label}가 52주 신고가권({leader_distance:+.1f}%)에 있습니다.")
    elif sector_high_count > 0:
        sector_score += 4.0
        evidence.append(f"동일 업종에서 52주 신고가권 종목 {sector_high_count}개가 확인됐습니다.")
    else:
        risks.append("동일 업종 대장주의 52주 신고가 선행 신호가 확인되지 않았습니다.")
    leader_signal_present = leader_at_high or sector_high_count > 0
    if catchup_gap > 0 and leader_signal_present:
        catchup_score = min(7.0, catchup_gap / 5.0)
        sector_score += catchup_score
        evidence.append(f"후발 종목의 대장주 대비 키맞추기 갭은 {catchup_gap:.1f}%p입니다.")
    elif catchup_gap > 0:
        risks.append("업종 신고가 대장주가 확인되지 않아 키맞추기 갭은 점수에 반영하지 않았습니다.")
    elif leader_at_high:
        risks.append("업종 대장주는 강하지만 후발 종목의 키맞추기 갭은 제한적입니다.")

    turnaround = bool(stock.get("earnings_turnaround"))
    growth = get_metric(stock, "yoy_op_profit_growth_pct", "operating_profit_yoy_growth_pct")
    growth_pct = number(growth, float("nan"))
    margin_change = number(
        get_metric(stock, "op_margin_change_qoq_pct", "operating_margin_change_qoq_pct"),
        float("nan"),
    )
    if turnaround:
        earnings_score = 12.0
        evidence.append("최근 분기 영업이익 적자에서 흑자로 전환했습니다.")
    elif growth_pct == growth_pct and growth_pct >= config.stage4_earnings_yoy_growth_min_pct:
        earnings_score = 10.0
        evidence.append(f"영업이익이 전년 동기 대비 {growth_pct:.1f}% 개선됐습니다.")
    elif margin_change == margin_change and margin_change > 0:
        earnings_score = min(10.0, 6.0 + margin_change)
        evidence.append(f"영업이익률이 직전 분기 대비 {margin_change:.1f}%p 개선됐습니다.")
    else:
        earnings_score = 0.0
        risks.append("최근 분기 실적 턴어라운드 또는 영업이익 개선이 확인되지 않았습니다.")

    fundamentals = stock.get("fundamentals")
    fundamentals = fundamentals if isinstance(fundamentals, Mapping) else stock
    pbr_value = get_metric(fundamentals, "pbr")
    per_value = get_metric(fundamentals, "per")
    roe_value = get_metric(fundamentals, "roe_pct", "roe")
    op_margin_value = get_metric(fundamentals, "op_margin_pct", "operating_profit_margin_pct")
    pbr = number(pbr_value, float("nan"))
    per = number(per_value, float("nan"))
    roe = number(roe_value, float("nan"))
    op_margin = number(op_margin_value, float("nan"))
    pbr_band = get_metric(fundamentals, "pbr_band_percentile", "historical_pbr_percentile")
    band_pct = number(pbr_band, float("nan"))
    valuation_score = 0.0
    value_trap = pbr == pbr and pbr < 1.0 and op_margin == op_margin and op_margin < 0 and not turnaround
    profitable_undervaluation = pbr == pbr and pbr < 1.0 and (
        (per == per and 0 < per <= 12.0) or (roe == roe and roe >= 10.0)
    )
    if value_trap:
        valuation_score += 2.5
        risks.append("저PBR이나 영업적자 상태(밸류트랩 주의)")
    elif profitable_undervaluation:
        valuation_score += 7.0
        evidence.append("저PBR·수익성 동반 저평가")
    elif (pbr == pbr and pbr <= 1.0 and roe == roe and roe > 0) or (
        band_pct == band_pct and band_pct <= 20
    ):
        valuation_score += 5.0
        evidence.append("PBR·ROE 또는 과거 PBR 밴드가 밸류에이션 하단 조건을 충족합니다.")
    elif pbr_value is None or roe_value is None:
        risks.append("PBR·ROE 데이터가 부족해 밸류에이션 하단 여부를 확인해야 합니다.")
    if stock.get("shareholder_event") or stock.get("shareholder_return_event"):
        valuation_score += 3.0
        evidence.append("최근 자사주·최대주주 매수·대형 수주 등 주주환원/공시 촉매가 있습니다.")

    return StageResult(
        score=round(min(35.0, sector_score + earnings_score + valuation_score), 1),
        maximum=35.0,
        evidence=tuple(evidence),
        risks=tuple(risks),
        details={
            "sector_catchup": round(sector_score, 1),
            "earnings_turnaround": round(earnings_score, 1),
            "valuation_and_events": round(valuation_score, 1),
        },
    )

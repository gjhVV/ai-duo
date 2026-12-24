"""Stage 2: bottom positioning, volume breakout, and trend reversal (30 pts)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..config import DEFAULT_CONFIG, RadarConfig
from .common import StageResult, get_metric, number


def _bottom_position(stock: Mapping[str, Any], config: RadarConfig) -> tuple[float, list[str], list[str]]:
    low_distance = number(stock.get("dist_from_52w_low_pct"), float("nan"))
    high_distance = number(stock.get("dist_from_52w_high_pct"), float("nan"))
    if low_distance != low_distance or high_distance != high_distance:
        return 0.0, [], ["52주 고점·저점 이격 데이터가 없어 바닥 위치를 확인해야 합니다."]
    if stock.get("new_52w_low") or stock.get("sharp_fall_after_low") or low_distance < 0:
        return 0.0, [], ["52주 신저가 갱신 또는 저점 이후 급락 위험이 있습니다."]
    if high_distance > -15:
        return 0.0, [], ["고점 대비 낙폭이 15% 미만이라 저가 매력 구간으로 보기 어렵습니다."]
    if config.stage2_low_distance_min_pct <= low_distance <= config.stage2_low_distance_max_pct:
        if high_distance <= config.stage2_high_distance_max_pct:
            return 12.0, [f"52주 저점 대비 +{low_distance:.1f}%로 바닥권이고 고점 대비 {high_distance:.1f}% 할인 구간입니다."], []
        if high_distance <= -15:
            return 6.0, [f"52주 저점 대비 +{low_distance:.1f}%로 바닥권이지만 고점 할인율은 기준보다 작습니다."], []
        return 0.0, [], ["고점 대비 낙폭이 충분하지 않습니다."]
    if 0 <= low_distance < config.stage2_low_distance_min_pct:
        edge = low_distance / max(config.stage2_low_distance_min_pct, 0.01)
        score = 4.0 + 4.0 * edge
        return round(score, 1), ["52주 저점 부근에서 초기 반등 여부를 관찰할 구간입니다."], ["저점과 거리가 가까워 재차 저점을 시험할 수 있습니다."]
    if config.stage2_low_distance_max_pct < low_distance <= 35:
        edge = (35 - low_distance) / (35 - config.stage2_low_distance_max_pct)
        score = 4.0 + 4.0 * edge
        return round(score, 1), ["52주 저점 대비 반등했으나 바닥 초입 구간을 벗어나고 있습니다."], []
    return 0.0, [], ["52주 저점 대비 이격이 스크리닝 범위를 벗어났습니다."]


def _volume_breakout(stock: Mapping[str, Any], config: RadarConfig) -> tuple[float, list[str], list[str]]:
    bars = stock.get("recent_bars", [])
    breakout = False
    if isinstance(bars, Sequence) and not isinstance(bars, (str, bytes)):
        for bar in list(bars)[-10:]:
            if not isinstance(bar, Mapping):
                continue
            opening = number(get_metric(bar, "open", "시가"))
            close = number(get_metric(bar, "close", "종가"))
            ratio = number(get_metric(bar, "volume_ratio_20d", "volume_ratio"))
            if ratio <= 0:
                volume = number(get_metric(bar, "volume", "거래량"))
                average = number(get_metric(bar, "avg_volume_20d", "volume_avg_20d"))
                ratio = volume / average if average > 0 else 0
            if opening > 0 and close >= opening * 1.03 and ratio >= config.stage2_volume_ratio_min:
                breakout = True
                break
    if not breakout:
        ratio = number(stock.get("volume_ratio_20d"))
        positive_day = number(stock.get("change_1d_pct")) >= 3.0
        breakout = (
            bool(stock.get("volume_breakout")) or positive_day
        ) and ratio >= config.stage2_volume_ratio_min
    if not breakout:
        return 0.0, [], ["최근 10거래일에 20일 평균 대비 2배 이상 거래량 기준봉이 확인되지 않았습니다."]

    std20 = number(get_metric(stock, "volume_std_20d", "volume_volatility_20d"), float("nan"))
    std60 = number(get_metric(stock, "volume_std_60d", "volume_volatility_60d"), float("nan"))
    dried = std20 == std20 and std60 == std60 and std20 < std60
    evidence = ["최근 10거래일 내 20일 평균 대비 2배 이상 거래량을 동반한 +3% 양봉이 나왔습니다."]
    if dried:
        evidence.append("돌파 전 20일 거래량 변동성이 60일보다 낮아 거래량 건조 후 확장 신호가 확인됐습니다.")
        return 10.0, evidence, []
    return 7.0, evidence, ["돌파 전 거래량 건조 여부가 뚜렷하지 않아 기준봉의 지속성을 확인해야 합니다."]


def _trend_reversal(stock: Mapping[str, Any]) -> tuple[float, list[str], list[str]]:
    close = number(get_metric(stock, "current_price", "close"))
    ma20 = number(get_metric(stock, "ma20", "moving_average_20d"))
    ma60 = number(get_metric(stock, "ma60", "moving_average_60d"))
    above20 = close > 0 and ma20 > 0 and close >= ma20
    positive_turn = bool(stock.get("ma20_slope_positive")) or bool(stock.get("above_ma60")) or (
        close > 0 and ma60 > 0 and close >= ma60
    )
    score = (4.0 if above20 else 0.0) + (4.0 if positive_turn else 0.0)
    evidence: list[str] = []
    risks: list[str] = []
    if above20:
        evidence.append("종가가 20일 이동평균선을 웃돌고 있습니다.")
    else:
        risks.append("종가의 20일 이동평균선 회복이 확인되지 않았습니다.")
    if positive_turn:
        evidence.append("20일선 기울기 양전환 또는 60일선 안착 신호가 확인됐습니다.")
    else:
        risks.append("20일선 기울기 양전환·60일선 안착을 추가 확인해야 합니다.")
    relative_strength = number(stock.get("relative_strength_20d_pct"), float("nan"))
    if relative_strength == relative_strength:
        if relative_strength >= 3.0:
            score = min(8.0, score + 2.0)
            evidence.append(
                f"지수 대비 20일 상대강도 강세 ({relative_strength:+.1f}%p)"
            )
        elif relative_strength >= 0.0:
            score = min(8.0, score + 1.0)
            evidence.append(
                f"지수 대비 20일 상대강도가 양수 ({relative_strength:+.1f}%p)입니다."
            )
        elif relative_strength <= -8.0:
            score = max(0.0, score - 2.0)
            risks.append(
                f"지수 대비 20일 상대강도 부진 ({relative_strength:.1f}%p)"
            )
    return score, evidence, risks


def score_stage2(stock: Mapping[str, Any], config: RadarConfig = DEFAULT_CONFIG) -> StageResult:
    """Score location (12), volume impulse (10), and trend reversal (8)."""
    position_score, position_evidence, position_risks = _bottom_position(stock, config)
    volume_score, volume_evidence, volume_risks = _volume_breakout(stock, config)
    trend_score, trend_evidence, trend_risks = _trend_reversal(stock)
    current_price = number(stock.get("current_price"))
    ma20 = number(stock.get("ma20"))
    ma60 = number(stock.get("ma60"))
    rebound_signals: list[str] = []
    if ma20 > 0 and current_price >= ma20:
        rebound_signals.append("20일선 회복")
    if volume_score > 0:
        rebound_signals.append("거래량 기준봉")
    if (
        bool(stock.get("ma20_slope_positive"))
        or bool(stock.get("above_ma60"))
        or (ma60 > 0 and current_price >= ma60)
    ):
        rebound_signals.append("추세 양전환")
    rebound_confirmed = bool(rebound_signals)
    raw_score = position_score + volume_score + trend_score
    rebound_penalty = 0.0 if rebound_confirmed else 6.0
    score = max(0.0, raw_score - rebound_penalty)
    risks = position_risks + volume_risks + trend_risks
    if not rebound_confirmed:
        risks = [
            "아직 20일선 회복·거래량 기준봉·추세 전환 등 실제 반등 신호가 확인되지 않았습니다.",
            *risks,
        ]
    return StageResult(
        score=round(score, 1),
        maximum=30.0,
        evidence=tuple(position_evidence + volume_evidence + trend_evidence),
        risks=tuple(risks),
        details={
            "bottom_position": position_score,
            "volume_breakout": volume_score,
            "trend_reversal": trend_score,
            "rebound_confirmed": rebound_confirmed,
            "rebound_signals": tuple(rebound_signals),
            "rebound_penalty": rebound_penalty,
        },
    )

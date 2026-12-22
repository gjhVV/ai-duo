"""Winner/control signal lift analysis and bounded weight calibration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..models import RetrospectiveSummary

SIGNALS: dict[str, tuple[str, str]] = {
    "smart_money_turn": ("외인·기관 순매수 전환", "stage3"),
    "twin_buy_streak": ("외인·기관 쌍끌이 매수 지속", "stage3"),
    "flow_price_divergence": ("주가 횡보·수급 우상향 다이버전스", "stage3"),
    "volume_breakout": ("거래량 건조 후 기준봉", "stage2"),
    "ma20_reclaim": ("20일 이동평균선 회복", "stage2"),
    "sector_leader_high": ("업종 대장주 52주 신고가 선행", "stage4"),
    "earnings_turnaround": ("실적 턴어라운드", "stage4"),
}
STAGE_SIGNALS = {
    "stage2_price": ("volume_breakout", "ma20_reclaim"),
    "stage3_flow": ("smart_money_turn", "twin_buy_streak", "flow_price_divergence"),
    "stage4_catalyst": ("sector_leader_high", "earnings_turnaround"),
}
DEFAULT_WEIGHTS = {"stage2_price": 30.0, "stage3_flow": 35.0, "stage4_catalyst": 35.0}


def _number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if result == result and abs(result) != float("inf") else default


def _history(observation: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    value = observation.get("window", observation.get("history", []))
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    return [row for row in value if isinstance(row, Mapping)]


def _offset(row: Mapping[str, Any], index: int, count: int, observation: Mapping[str, Any]) -> int:
    for key in ("relative_day", "day_offset", "offset_from_t0"):
        if key in row:
            return int(_number(row[key]))
    t0_index = int(_number(observation.get("t0_index", 30 if count >= 61 else 0)))
    return index - t0_index


def _field(row: Mapping[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in row:
            return row[name]
    return default


def _slope(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    count = len(values)
    xmean, ymean = (count - 1) / 2, sum(values) / count
    denom = sum((i - xmean) ** 2 for i in range(count))
    return sum((i - xmean) * (value - ymean) for i, value in enumerate(values)) / denom


def _infer_hit(observation: Mapping[str, Any], signal_id: str) -> bool:
    history = _history(observation)
    indexed = [
        (offset, row)
        for i, row in enumerate(history)
        if -30 <= (offset := _offset(row, i, len(history), observation)) <= 30
    ]
    forward20 = [row for offset, row in indexed if 0 <= offset <= 20]
    forward10 = [row for offset, row in indexed if 0 <= offset <= 10]

    if signal_id == "smart_money_turn":
        market_cap = _number(observation.get("market_cap_eok"))
        if market_cap <= 0 and forward20:
            market_cap = _number(_field(forward20[0], "market_cap_eok", "market_cap"))
        flows = sum(
            _number(_field(row, "foreign_eok", "foreign"))
            + _number(_field(row, "inst_eok", "institutional", "institution"))
            for row in forward20
        )
        return market_cap > 0 and flows / market_cap * 100 >= 0.5
    if signal_id == "twin_buy_streak":
        days = sum(
            bool(row.get("twin_buy"))
            or (
                _number(_field(row, "foreign_eok", "foreign")) > 0
                and _number(_field(row, "inst_eok", "institutional", "institution")) > 0
            )
            for row in forward20
        )
        return days >= 4
    if signal_id == "flow_price_divergence":
        closes = [_number(_field(row, "close", "price")) for row in forward20]
        flows = [_number(_field(row, "cum_smart_flow_eok", "smart_flow_cumulative_eok"), float("nan")) for row in forward20]
        if len(closes) < 2 or closes[0] <= 0 or any(value != value for value in flows):
            return False
        change_pct = (closes[-1] / closes[0] - 1) * 100
        return -5 <= change_pct <= 12 and _slope(flows) > 0
    if signal_id == "volume_breakout":
        for row in forward10:
            opening = _number(_field(row, "open", "시가"))
            closing = _number(_field(row, "close", "종가"))
            ratio = _number(_field(row, "volume_ratio_20d", "volume_ratio"))
            if opening > 0 and closing >= opening * 1.03 and ratio >= 2.0:
                return True
        return False
    if signal_id == "ma20_reclaim":
        return any(
            bool(row.get("close_above_ma20")) and bool(row.get("ma20_slope_positive"))
            for row in forward20
        )
    if signal_id == "sector_leader_high":
        return bool(observation.get("sector_leader_high")) or any(
            bool(row.get("sector_leader_high")) for _, row in indexed
        )
    if signal_id == "earnings_turnaround":
        return bool(observation.get("earnings_turnaround")) or bool(
            observation.get("operating_profit_turnaround")
        )
    return False


def signal_hits(observation: Mapping[str, Any]) -> dict[str, bool]:
    """Extract explicit hits or derive all seven signals from a T0-relative window."""
    supplied = observation.get("signals", {})
    supplied = supplied if isinstance(supplied, Mapping) else {}
    return {
        signal_id: bool(supplied[signal_id]) if signal_id in supplied
        else bool(observation[signal_id]) if signal_id in observation
        else _infer_hit(observation, signal_id)
        for signal_id in SIGNALS
    }


def classify_reference_groups(
    observations: Sequence[Mapping[str, Any]],
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Select stage-1-passing winners and low-touch control observations.

    Winners must be within 3% of the 52-week high and at least 50% above the
    52-week low. Controls must have touched the 52-week low and returned less
    than 10% over the following 60 trading days.
    """
    winners: list[Mapping[str, Any]] = []
    controls: list[Mapping[str, Any]] = []
    for observation in observations:
        passed = observation.get("stage1_passed", observation.get("passed_stage1"))
        if passed is None:
            checks = observation.get("stage1_checks")
            passed = isinstance(checks, Mapping) and all(
                bool(checks.get(key))
                for key in ("normal_listing", "liquidity_ok", "financial_safe", "debt_ok")
            )
        if not bool(passed):
            continue
        high_distance = _number(observation.get("dist_from_52w_high_pct"), float("nan"))
        low_distance = _number(observation.get("dist_from_52w_low_pct"), float("nan"))
        if high_distance == high_distance and low_distance == low_distance and high_distance >= -3 and low_distance >= 50:
            winners.append(observation)
        elif bool(observation.get("hit_52w_low")) and _number(observation.get("return_60d_pct"), 100) < 10:
            controls.append(observation)
    return winners, controls


def _bounded_weights(raw: Mapping[str, float], base: Mapping[str, float]) -> dict[str, float]:
    total = sum(raw.values())
    if total <= 0:
        return dict(base)
    values = {key: raw[key] / total * 100 for key in base}
    lower = {key: base[key] * 0.8 for key in base}
    upper = {key: base[key] * 1.2 for key in base}
    for key in values:
        values[key] = min(upper[key], max(lower[key], values[key]))
    # Redistribute normalization drift while respecting each stage's ±20% cap.
    for _ in range(len(values) + 1):
        delta = 100 - sum(values.values())
        if abs(delta) < 1e-8:
            break
        eligible = [
            key for key in values
            if (delta > 0 and values[key] < upper[key] - 1e-8)
            or (delta < 0 and values[key] > lower[key] + 1e-8)
        ]
        if not eligible:
            break
        share = delta / len(eligible)
        for key in eligible:
            values[key] = min(upper[key], max(lower[key], values[key] + share))
    return {key: round(value, 1) for key, value in values.items()}


def analyze_retrospective(
    winners: Sequence[Mapping[str, Any]],
    controls: Sequence[Mapping[str, Any]],
    *,
    period_label: str = "최근 52주 신고가 성공군·대조군 비교",
    window_label: str = "최저가 T0 기준 -30D ~ +30D 거래일",
    base_weights: Mapping[str, float] | None = None,
) -> RetrospectiveSummary:
    """Compute signal occurrence rates, Lift, and ±20%-bounded stage weights.

    Each observation may supply a boolean ``signals`` map, or a ``window`` /
    ``history`` sequence containing T0-relative OHLCV and investor flow fields.
    """
    if any(not isinstance(row, Mapping) for row in (*winners, *controls)):
        raise ValueError("winner and control observations must be objects")
    base = dict(base_weights or DEFAULT_WEIGHTS)
    if set(base) != set(STAGE_SIGNALS) or any(value <= 0 for value in base.values()):
        raise ValueError("base_weights must define positive stage2/3/4 weights")
    base_total = sum(base.values())
    base = {key: value / base_total * 100 for key, value in base.items()}
    winner_hits = {item: sum(signal_hits(row)[item] for row in winners) for item in SIGNALS}
    control_hits = {item: sum(signal_hits(row)[item] for row in controls) for item in SIGNALS}
    winner_count, control_count = len(winners), len(controls)
    factors: dict[str, float] = {}
    signal_rows: list[dict[str, Any]] = []
    for signal_id, (name, stage) in SIGNALS.items():
        winner_rate = winner_hits[signal_id] / winner_count if winner_count else 0.0
        control_rate = control_hits[signal_id] / control_count if control_count else 0.0
        lift = winner_rate / max(control_rate, 0.01)
        factors[signal_id] = 0.8 if lift < 1.1 else 1.2 if lift >= 1.5 else 1.0
        signal_rows.append(
            {
                "id": signal_id,
                "name": name,
                "stage": stage,
                "winner_rate_pct": round(winner_rate * 100, 1),
                "control_rate_pct": round(control_rate * 100, 1),
                "lift": round(lift, 2),
                "weight_delta": 0.0,
                "insight": (
                    "성공군에서 더 자주 관찰됐습니다." if lift >= 1.5
                    else "대조군과 차이가 작아 보조 지표로 활용합니다." if lift < 1.1
                    else "성공군과 대조군에서 유사한 빈도로 관찰됐습니다."
                ),
            }
        )
    raw = {
        stage: base[stage] * sum(factors[sig] for sig in signal_ids) / len(signal_ids)
        for stage, signal_ids in STAGE_SIGNALS.items()
    }
    calibrated = _bounded_weights(raw, base)
    stage_delta_per_signal = {
        stage: (calibrated[stage] - base[stage]) / len(signal_ids)
        for stage, signal_ids in STAGE_SIGNALS.items()
    }
    for signal in signal_rows:
        stage_key = next(key for key, ids in STAGE_SIGNALS.items() if signal["id"] in ids)
        signal["weight_delta"] = round(stage_delta_per_signal[stage_key], 2)
    return RetrospectiveSummary.model_validate(
        {
            "period_label": period_label,
            "window_label": window_label,
            "winner_count": winner_count,
            "control_count": control_count,
            "calibrated_weights": calibrated,
            "signals": signal_rows,
        }
    )

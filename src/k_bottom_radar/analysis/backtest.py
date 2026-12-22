"""Walk-forward return metrics and portfolio maximum drawdown."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..models import BacktestSummary


def _float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if result != result or abs(result) == float("inf"):
        return None
    return result


def calculate_max_drawdown(equity_curve: Sequence[float]) -> float:
    """Return the peak-to-trough maximum drawdown as a negative percentage."""
    peak: float | None = None
    max_drawdown = 0.0
    for raw_value in equity_curve:
        value = _float(raw_value)
        if value is None or value < 0:
            raise ValueError("equity curve values must be finite and non-negative")
        peak = value if peak is None else max(peak, value)
        if peak and peak > 0:
            max_drawdown = min(max_drawdown, (value / peak - 1) * 100)
    return round(max_drawdown, 2)


def _equity_curve_from_returns(returns: Sequence[float]) -> list[float]:
    equity = 1.0
    curve = [equity]
    for daily_or_period_return in returns:
        if daily_or_period_return <= -100:
            equity = 0.0
        else:
            equity *= 1 + daily_or_period_return / 100
        curve.append(equity)
    return curve


@dataclass(frozen=True, slots=True)
class BacktestResult:
    summary: BacktestSummary
    portfolio_equity_curve: tuple[float, ...]


def run_walk_forward_backtest(
    periods: Iterable[Mapping[str, Any]],
    *,
    lookback_label: str = "워크포워드 검증",
) -> BacktestResult:
    """Aggregate pick outcomes by historical rebalance period.

    Each period has a ``picks`` sequence with ``return_20d_pct`` and
    ``return_60d_pct``, plus ``kospi_return_60d_pct``. For MDD, provide the
    period portfolio return as ``portfolio_return_pct``; when omitted the
    period's mean 60-day pick return is used as the portfolio proxy.
    """
    picks: list[Mapping[str, Any]] = []
    benchmark_returns: list[float] = []
    portfolio_returns: list[float] = []
    for period in periods:
        period_picks = period.get("picks", [])
        if isinstance(period_picks, Sequence) and not isinstance(period_picks, (str, bytes)):
            normalized_picks = [pick for pick in period_picks if isinstance(pick, Mapping)]
        else:
            normalized_picks = []
        picks.extend(normalized_picks)
        benchmark = _float(period.get("kospi_return_60d_pct"))
        if benchmark is not None:
            benchmark_returns.append(benchmark)
        portfolio_return = _float(period.get("portfolio_return_pct"))
        if portfolio_return is None:
            period_returns = [
                value for pick in normalized_picks
                if (value := _float(pick.get("return_60d_pct"))) is not None
            ]
            if period_returns:
                portfolio_return = sum(period_returns) / len(period_returns)
        if portfolio_return is not None:
            portfolio_returns.append(portfolio_return)

    returns20 = [
        value for pick in picks if (value := _float(pick.get("return_20d_pct"))) is not None
    ]
    returns60 = [
        value for pick in picks if (value := _float(pick.get("return_60d_pct"))) is not None
    ]
    hit20 = sum(value > 0 for value in returns20) / len(returns20) * 100 if returns20 else 0.0
    hit60 = sum(value > 0 for value in returns60) / len(returns60) * 100 if returns60 else 0.0
    average60 = sum(returns60) / len(returns60) if returns60 else 0.0
    benchmark60 = sum(benchmark_returns) / len(benchmark_returns) if benchmark_returns else 0.0
    equity = _equity_curve_from_returns(portfolio_returns)
    summary = BacktestSummary.model_validate(
        {
            "lookback_label": lookback_label,
            "sample_picks": len(picks),
            "hit_rate_20d_pct": round(hit20, 1),
            "hit_rate_60d_pct": round(hit60, 1),
            "avg_return_60d_pct": round(average60, 2),
            "kospi_benchmark_60d_pct": round(benchmark60, 2),
            "max_drawdown_pct": calculate_max_drawdown(equity),
        }
    )
    return BacktestResult(summary=summary, portfolio_equity_curve=tuple(equity))


def run_backtest(
    periods: Iterable[Mapping[str, Any]], *, lookback_label: str = "워크포워드 검증"
) -> BacktestSummary:
    """Convenience API returning only the DATA_CONTRACT backtest model."""
    return run_walk_forward_backtest(periods, lookback_label=lookback_label).summary

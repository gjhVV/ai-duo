"""Historical neighbours for research only, using information available before the signal."""

from __future__ import annotations

from datetime import timedelta
from typing import Sequence

import numpy as np

from ..ml_models import FEATURE_NAMES, LedgerEntry, MLFeatureVector
from ..models import RadarSnapshot
from .ledger import candidate_features, mature_history


def _values(features: MLFeatureVector) -> list[float | None]:
    return [getattr(features, name) for name in FEATURE_NAMES]


def _stats(rows: list[LedgerEntry]) -> dict:
    returns = [r.return_60d_pct for r in rows]
    lows = [r.min_return_60d_pct for r in rows if r.min_return_60d_pct is not None
            and np.isfinite(r.min_return_60d_pct)]
    alpha = [r.return_60d_pct - r.benchmark_return_60d_pct for r in rows
             if r.benchmark_return_60d_pct is not None]
    return {
        "count": len(rows),
        "positive_rate_pct": round(100 * sum(v > 0 for v in returns) / len(rows), 1) if rows else None,
        "avg_return_pct": round(float(np.mean(returns)), 2) if rows else None,
        "avg_min_return_pct": round(float(np.mean(lows)), 2) if lows else None,
        "benchmark_pairs": len(alpha),
        "avg_alpha_pct": round(float(np.mean(alpha)), 2) if alpha else None,
    }


def build_similar_cases(
    radar: RadarSnapshot, live: Sequence[LedgerEntry], bootstrap: Sequence[LedgerEntry],
    *, limit: int = 30,
) -> dict:
    """Rank by shared feature distance only. Read outcomes after selecting neighbours."""
    if not 1 <= limit <= 100:
        raise ValueError("case limit must be between 1 and 100")
    day = radar.meta.market_date
    rows, keys, _ = mature_history(live, bootstrap, as_of=day - timedelta(days=1))
    matrix = np.asarray([_values(r.features) for r in rows], dtype=float).reshape(-1, len(FEATURE_NAMES))
    matrix[~np.isfinite(matrix)] = np.nan
    active = np.isfinite(matrix).any(axis=0)
    scale = np.ones(len(FEATURE_NAMES))
    if active.any():
        # IQR resists extremes. Use a unit floor for constant and binary columns.
        q1, q3 = np.nanpercentile(matrix[:, active], [25, 75], axis=0)
        scale[active] = np.where(q3 > q1, q3 - q1, 1.0)
    regime = {"BULL": 1, "NEUTRAL": 0, "BEAR": -1}.get(radar.meta.market_regime)
    items = []
    for candidate in radar.candidates:
        vector = candidate_features(candidate, market_regime_score=regime)
        target = np.asarray(_values(vector), dtype=float)
        shared = np.isfinite(matrix) & np.isfinite(target)
        counts = shared.sum(axis=1)
        delta = np.where(shared, (matrix - target) / scale, 0.0)
        distance = np.sqrt(np.sum(delta ** 2, axis=1) / np.maximum(counts, 1))
        matches: list[LedgerEntry] = []
        seen = set()
        examples = {}
        for i in np.argsort(distance, kind="stable"):
            if distance[i] > 1.5:
                break
            row = rows[i]
            if counts[i] < 8 or row.ticker in seen:
                continue
            seen.add(row.ticker)
            matches.append(row)
            outcome = "gain" if row.return_60d_pct > 0 else "non_gain"
            examples.setdefault(outcome, {
                "ticker": row.ticker, "name": row.name, "market_date": row.market_date.isoformat(),
                "evaluated_60d_at": row.evaluated_60d_at.isoformat(),
                "return_60d_pct": row.return_60d_pct, "distance": round(float(distance[i]), 4),
                "shared_features": int(counts[i]),
                "source": "live" if (row.market_date, row.ticker) in keys else "bootstrap",
            })
            if len(matches) == limit:
                break
        items.append({
            "ticker": candidate.ticker, "name": candidate.name, "stats": _stats(matches),
            "live_count": sum((r.market_date, r.ticker) in keys for r in matches),
            "same_regime": _stats([r for r in matches if regime is not None
                                   and r.features.market_regime_score == regime]),
            "positive_flow": _stats([r for r in matches if (r.features.smart_money_mcap_pct or 0) > 0]),
            "no_breakout": _stats([r for r in matches if r.features.vol_breakout_10d == 0]),
            "examples": examples,
        })
    return {
        "schema_version": "1.0.0", "market_date": day.isoformat(), "data_mode": radar.meta.data_mode,
        "history_count": len(rows), "horizon_days": 60, "limit": limit, "items": items,
    }

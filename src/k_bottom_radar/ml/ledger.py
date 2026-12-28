"""Idempotent recommendation ledger and delayed outcome scoring."""

from __future__ import annotations

import math
import os
from datetime import date
from pathlib import Path
from typing import Any, Protocol, Sequence

from ..ml_models import LedgerEntry, LedgerStats, MLFeatureVector
from ..models import RadarSnapshot


class DailyMarketCollector(Protocol):
    def get_daily_market_data(
        self, ticker: str, start_date: date, end_date: date
    ) -> list[dict[str, Any]]: ...


def score_future_bars(entry_price: float, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Score normalized bars strictly after entry with the shared TP/stop rule."""
    if entry_price <= 0 or len(rows) < 60:
        raise ValueError("60 future bars and a positive entry price are required")
    first20 = rows[19]
    rows60 = rows[:60]
    close20 = float(first20["close"])
    close60 = float(rows60[59]["close"])
    max_price = max(float(row.get("high", row["close"])) for row in rows60)
    min_price = min(float(row.get("low", row["close"])) for row in rows60)
    stop = entry_price * 0.92
    target = entry_price * 1.18
    hit_target_before_stop = False
    for row in rows60:
        low = float(row.get("low", row["close"]))
        high = float(row.get("high", row["close"]))
        if low <= stop:
            break
        if high >= target:
            hit_target_before_stop = True
            break
    return60 = (close60 / entry_price - 1) * 100
    return {
        "return_20d_pct": round((close20 / entry_price - 1) * 100, 4),
        "return_60d_pct": round(return60, 4),
        "max_return_60d_pct": round((max_price / entry_price - 1) * 100, 4),
        "min_return_60d_pct": round((min_price / entry_price - 1) * 100, 4),
        "hit_tp1_60d": bool(hit_target_before_stop or return60 >= 10.0),
    }


def candidate_features(
    candidate: Any, *, market_regime_score: float | None = None
) -> MLFeatureVector:
    flow = candidate.flow_20d
    sector = candidate.sector_context
    fundamentals = candidate.fundamentals
    return MLFeatureVector(
        dist_from_52w_low_pct=candidate.dist_from_52w_low_pct,
        dist_from_52w_high_pct=candidate.dist_from_52w_high_pct,
        volume_ratio_20d=candidate.volume_ratio_20d,
        smart_money_mcap_pct=flow.smart_money_mcap_pct,
        twin_buy_days=float(flow.twin_buy_days),
        divergence_detected=float(flow.divergence_detected),
        catchup_gap_pct=sector.catchup_gap_pct,
        leader_dist_52w_high_pct=sector.leader_dist_52w_high_pct,
        pbr=fundamentals.pbr,
        roe_pct=fundamentals.roe_pct,
        debt_ratio_pct=fundamentals.debt_ratio_pct,
        op_margin_pct=fundamentals.op_margin_pct,
        relative_strength_20d_pct=candidate.relative_strength_20d_pct,
        market_regime_score=market_regime_score,
        avg_range_20d_pct=candidate.avg_range_20d_pct,
        vol_dryup_10_60_ratio=candidate.vol_dryup_10_60_ratio,
        ma20_gap_pct=candidate.ma20_gap_pct,
        ma20_slope_pct=candidate.ma20_slope_pct,
        vol_breakout_10d=candidate.vol_breakout_10d,
        t0_match_score=candidate.t0_match_score,
    )


def _atomic_write(path: Path, entries: list[LedgerEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for entry in sorted(entries, key=lambda item: (item.market_date, item.ticker)):
            handle.write(entry.model_dump_json() + "\n")
    temporary.replace(path)


def load_ledger(path: str | Path) -> list[LedgerEntry]:
    """Load and validate all non-empty JSONL rows, preserving strict failures."""
    ledger_path = Path(path)
    if not ledger_path.exists():
        return []
    entries: list[LedgerEntry] = []
    with ledger_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                entries.append(LedgerEntry.model_validate_json(line))
            except Exception as exc:
                raise ValueError(f"invalid ledger row at {ledger_path}:{line_number}: {exc}") from exc
    return entries


def mature_history(
    live: Sequence[LedgerEntry], bootstrap: Sequence[LedgerEntry], *,
    as_of: date, min_live_only_samples: int | None = None,
) -> tuple[list[LedgerEntry], set[tuple[date, str]], bool]:
    """Use known outcomes only. Prefer a live pick over its replay duplicate."""
    def eligible(row: LedgerEntry) -> bool:
        return (
            row.data_mode == "live" and row.evaluated_60d_at is not None
            and row.market_date < row.evaluated_60d_at <= as_of
            and row.return_60d_pct is not None and math.isfinite(row.return_60d_pct)
            and (row.benchmark_return_60d_pct is None or math.isfinite(row.benchmark_return_60d_pct))
        )

    history = {(r.market_date, r.ticker): r for r in live if eligible(r)}
    keys = set(history)
    live_only = min_live_only_samples is not None and len(keys) >= min_live_only_samples
    if not live_only:
        for row in bootstrap:
            if eligible(row):
                history.setdefault((row.market_date, row.ticker), row)
    return [history[key] for key in sorted(history)], keys, live_only


def upsert_ledger_entries(
    path: str | Path, new_entries: list[LedgerEntry], *, preserve_picks: bool = False,
) -> int:
    """Upsert entries by (market_date, ticker), retaining existing scores."""
    ledger_path = Path(path)
    keyed = {(item.market_date, item.ticker): item for item in load_ledger(ledger_path)}
    for entry in new_entries:
        key = (entry.market_date, entry.ticker)
        old = keyed.get(key)
        if old is not None:
            if preserve_picks:
                # Re-running on the weekend must not rewrite Friday's signal.
                if old.data_mode == "sample" and entry.data_mode == "live":
                    keyed[key] = entry
                continue
            update = entry.model_dump()
            for field in (
                "return_20d_pct", "return_60d_pct", "benchmark_return_60d_pct", "max_return_60d_pct",
                "min_return_60d_pct", "hit_tp1_60d", "evaluated_20d_at", "evaluated_60d_at",
            ):
                if update[field] is None:
                    update[field] = getattr(old, field)
            entry = LedgerEntry.model_validate(update)
        keyed[key] = entry
    _atomic_write(ledger_path, list(keyed.values()))
    return len(new_entries)


def append_snapshot_to_ledger(
    snapshot: RadarSnapshot,
    ledger_path: str | Path = "data/history/picks_ledger.jsonl",
    *,
    allow_sample: bool = False,
) -> int:
    """Record the snapshot candidates; sample data requires explicit opt-in."""
    mode = snapshot.meta.data_mode
    if mode == "sample" and not allow_sample:
        raise ValueError("sample snapshots require --allow-sample")
    entries = [
        LedgerEntry(
            market_date=snapshot.meta.market_date,
            ticker=candidate.ticker,
            name=candidate.name,
            data_mode=mode,
            entry_price=candidate.current_price,
            rule_score=candidate.total_score,
            grade=candidate.grade,
            features=candidate_features(
                candidate,
                market_regime_score={"BULL": 1.0, "NEUTRAL": 0.0, "BEAR": -1.0}.get(
                    snapshot.meta.market_regime
                ),
            ),
        )
        for candidate in snapshot.candidates
    ]
    return upsert_ledger_entries(ledger_path, entries, preserve_picks=True)


def evaluate_ledger_outcomes(
    ledger_path: str | Path,
    collector: DailyMarketCollector,
    *,
    as_of_date: date,
) -> int:
    """Fill available 20/60-session outcomes using bars after each pick date."""
    path = Path(ledger_path)
    entries = load_ledger(path)
    benchmark_closes: dict[date, float] = {}
    index_getter = getattr(collector, "get_index_daily_market_data", None)
    pending = [entry.market_date for entry in entries if entry.benchmark_return_60d_pct is None]
    if callable(index_getter) and pending:
        try:
            index_rows = index_getter("KOSPI", min(pending), as_of_date)
            for row in index_rows:
                try:
                    day = date.fromisoformat(str(row["date"])[:10])
                    close = float(row["close"])
                except (KeyError, TypeError, ValueError):
                    continue
                if day <= as_of_date and math.isfinite(close) and close > 0:
                    benchmark_closes[day] = close
        except Exception:
            benchmark_closes = {}
    updated = 0
    for index, entry in enumerate(entries):
        if as_of_date <= entry.market_date:
            continue
        if (
            entry.return_20d_pct is not None
            and entry.return_60d_pct is not None and entry.evaluated_60d_at is not None
            and (entry.benchmark_return_60d_pct is not None or not benchmark_closes)
        ):
            continue
        rows = collector.get_daily_market_data(entry.ticker, entry.market_date, as_of_date)
        bars_by_day = {}
        for row in rows:
            try:
                row_date = date.fromisoformat(str(row["date"])[:10])
                close = float(row["close"])
            except (KeyError, TypeError, ValueError):
                continue
            if entry.market_date < row_date <= as_of_date and math.isfinite(close) and close > 0:
                bars_by_day[row_date] = row
        future_rows = sorted(bars_by_day.items())
        changed = False
        if entry.return_20d_pct is None and len(future_rows) >= 20:
            close20 = float(future_rows[19][1]["close"])
            entries[index] = entry.model_copy(
                update={
                    "return_20d_pct": round((close20 / entry.entry_price - 1) * 100, 4),
                    "evaluated_20d_at": future_rows[19][0],
                }
            )
            entry = entries[index]
            changed = True
        if (entry.return_60d_pct is None or entry.evaluated_60d_at is None) and len(future_rows) >= 60:
            outcome = score_future_bars(
                entry.entry_price, [row for _, row in future_rows[:60]]
            )
            entries[index] = entry.model_copy(
                update={
                    "return_60d_pct": outcome["return_60d_pct"],
                    "max_return_60d_pct": outcome["max_return_60d_pct"],
                    "min_return_60d_pct": outcome["min_return_60d_pct"],
                    "hit_tp1_60d": outcome["hit_tp1_60d"],
                    "evaluated_60d_at": future_rows[59][0],
                }
            )
            changed = True
        if entry.benchmark_return_60d_pct is None and benchmark_closes:
            evaluation_day = entries[index].evaluated_60d_at
            start_close = benchmark_closes.get(entry.market_date)
            end_close = benchmark_closes.get(evaluation_day) if evaluation_day else None
            if start_close is not None and end_close is not None and start_close > 0:
                entries[index] = entries[index].model_copy(update={
                    "benchmark_return_60d_pct": round((end_close / start_close - 1) * 100, 4),
                })
                changed = True
        if changed:
            updated += 1
    if updated:
        _atomic_write(path, entries)
    return updated


def compute_ledger_stats(entries: list[LedgerEntry]) -> LedgerStats:
    live = [entry for entry in entries if entry.data_mode == "live"]
    evaluated20 = [entry for entry in live if entry.return_20d_pct is not None]
    evaluated60 = [entry for entry in live if entry.return_60d_pct is not None]
    return LedgerStats(
        total_logged_picks=len(entries),
        evaluated_20d_count=len(evaluated20),
        evaluated_60d_count=len(evaluated60),
        live_hit_rate_20d_pct=(
            round(sum(entry.return_20d_pct > 0 for entry in evaluated20) / len(evaluated20) * 100, 1)
            if evaluated20 else None
        ),
        live_avg_return_20d_pct=(
            round(sum(entry.return_20d_pct for entry in evaluated20) / len(evaluated20), 2)
            if evaluated20 else None
        ),
        live_hit_rate_60d_pct=(
            round(sum(bool(entry.hit_tp1_60d) for entry in evaluated60) / len(evaluated60) * 100, 1)
            if evaluated60 else None
        ),
        live_avg_return_60d_pct=(
            round(sum(entry.return_60d_pct for entry in evaluated60) / len(evaluated60), 2)
            if evaluated60 else None
        ),
        first_logged_date=min((entry.market_date for entry in live), default=None),
        latest_logged_date=max((entry.market_date for entry in live), default=None),
    )

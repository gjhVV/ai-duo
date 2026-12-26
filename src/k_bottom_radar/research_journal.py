"""Append compact closed-loop research metrics and maintain the latest 30 rows."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from .ml_models import MLSnapshot
from .models import RadarSnapshot
from .peak_models import PeakExitSnapshot
from .t0_models import T0PatternSnapshot


CycleType = Literal["post_close", "weekend", "holiday"]


def _load_optional(path: str | Path, model: Any) -> Any | None:
    source = Path(path)
    if not source.exists():
        return None
    return model.model_validate_json(source.read_text(encoding="utf-8"))


def build_research_entry(
    *,
    cycle_type: CycleType,
    radar_path: str | Path,
    t0_path: str | Path,
    peak_path: str | Path,
    ml_path: str | Path,
) -> dict[str, Any]:
    radar = RadarSnapshot.model_validate_json(Path(radar_path).read_text(encoding="utf-8"))
    t0 = _load_optional(t0_path, T0PatternSnapshot)
    peak = _load_optional(peak_path, PeakExitSnapshot)
    ml = _load_optional(ml_path, MLSnapshot)
    artistic = next(
        (row for row in peak.strategy_backtests if row.strategy_id == "artistic_split_exit"),
        None,
    ) if peak is not None else None
    return {
        "market_date": radar.meta.market_date.isoformat(),
        "cycle_type": cycle_type,
        "market_regime": radar.meta.market_regime,
        "ml_model_version": ml.meta.model_version if ml else None,
        "ml_status": ml.meta.model_status if ml else None,
        "ml_oos_auc": ml.validation.oos_auc if ml else None,
        "ml_brier": ml.validation.brier_score if ml else None,
        "t0_alpha_60d_pct": t0.backtest.alpha_60d_pct if t0 else None,
        "peak_artistic_net_pct": artistic.avg_net_return_pct if artistic else None,
        "generated_at": datetime.now().astimezone().isoformat(),
    }


def append_research_entry(
    entry: dict[str, Any],
    *,
    journal_path: str | Path,
    snapshot_path: str | Path,
) -> int:
    """Append a single JSONL row and atomically refresh the newest 30 entries."""
    journal = Path(journal_path)
    snapshot = Path(snapshot_path)
    journal.parent.mkdir(parents=True, exist_ok=True)
    with journal.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
    rows: list[dict[str, Any]] = []
    if journal.exists():
        with journal.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except (TypeError, json.JSONDecodeError):
                    continue
                if isinstance(row, dict):
                    rows.append(row)
    latest = list(reversed(rows[-30:]))
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    temporary = snapshot.with_name(f".{snapshot.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps({"entries": latest}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(snapshot)
    return len(rows)

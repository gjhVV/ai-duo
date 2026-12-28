"""Append compact closed-loop research metrics and maintain the latest 30 rows."""

from __future__ import annotations

import hashlib
import json
from collections import deque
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
    if radar.meta.data_mode == "live":
        for snapshot in (ml, peak, t0):
            if snapshot and (snapshot.meta.data_mode != "live"
                             or snapshot.meta.market_date != radar.meta.market_date):
                raise ValueError("Research snapshots must use the same live trading date")
    artistic = next(
        (row for row in peak.strategy_backtests if row.strategy_id == "artistic_split_exit"),
        None,
    ) if peak is not None else None
    return {
        "market_date": radar.meta.market_date.isoformat(),
        "cycle_type": cycle_type,
        "market_regime": radar.meta.market_regime,
        "data_mode": radar.meta.data_mode,
        "prediction_scope": ml.meta.prediction_scope if ml else None,
        "ml_verdict": ml.meta.promotion_verdict if ml else None,
        "ml_reason": ml.meta.promotion_reason if ml else None,
        "validation": ml.validation.model_dump(mode="json") if ml else None,
        "ml_model_version": ml.meta.model_version if ml else None,
        "ml_status": ml.meta.model_status if ml else None,
        "ml_oos_auc": ml.validation.oos_auc if ml else None,
        "ml_brier": ml.validation.brier_score if ml else None,
        "t0_alpha_60d_pct": t0.backtest.alpha_60d_pct if t0 else None,
        "peak_artistic_net_pct": artistic.avg_net_return_pct if artistic else None,
        "generated_at": datetime.now().astimezone().isoformat(),
    }


def research_key(
    cycle_type: str, radar: RadarSnapshot, ledgers: tuple[Path, Path],
    model: Path, snapshots: list[Path],
) -> str:
    """Fingerprint research inputs, ignoring clock changes and AI wording."""
    digest = hashlib.sha256(cycle_type.encode())

    def add(value: Any) -> None:
        digest.update(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"\n")

    add(radar.model_dump(mode="json", exclude={"meta": {"generated_at"}, "candidates": {"__all__": {"ai_brief"}}}))
    for path in ledgers:
        if path.exists():
            with path.open("rb") as source:
                digest.update(hashlib.file_digest(source, "sha256").digest())
        digest.update(b"\n")
    for path in [model, *snapshots]:
        if not path.exists():
            add(None)
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload.pop("trained_at", None)
        for specialist in payload.get("specialists", {}).values():
            specialist.pop("trained_at", None)
        for field in ("generated_at", "last_trained_at"):
            payload.get("meta", {}).pop(field, None)
        add(payload)
    return digest.hexdigest()


def recent_research(path: Path) -> list[dict[str, Any]]:
    rows = deque(maxlen=30)
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    rows.append(row)
    return list(reversed(rows))


def write_research_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def append_research_entry(
    entry: dict[str, Any], *, journal_path: Path, snapshot_path: Path,
) -> bool:
    """Keep the latest 30 rows and avoid duplicating unchanged cycles."""
    latest = recent_research(journal_path)
    changed = not any(row.get("input_key") == entry["input_key"] for row in latest)
    if changed:
        journal_path.parent.mkdir(parents=True, exist_ok=True)
        with journal_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
        latest.insert(0, entry)
    write_research_text(
        snapshot_path, json.dumps({"entries": latest[:30]}, ensure_ascii=False, indent=2) + "\n"
    )
    return changed

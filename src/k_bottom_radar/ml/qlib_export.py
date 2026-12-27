"""Leakage-safe flat datasets for offline Qlib research experiments."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

from ..ml_models import FEATURE_NAMES, LedgerEntry
from .ledger import load_ledger
from .trainer import _date_balanced_sample_weights, _labels, split_walk_forward


def _atomic_text(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(contents, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def export_qlib_research_dataset(
    ledger_path: str | Path,
    output_dir: str | Path,
    *,
    bootstrap_ledger_path: str | Path | None = None,
    train_fraction: float = 0.70,
    min_live_only_samples: int = 60,
) -> dict[str, Any]:
    """Export mature, as-of feature rows for an offline Qlib PandasDataLoader.

    The output is intentionally a flat CSV interchange format rather than a
    Qlib binary provider directory. It can be loaded into Qlib without adding
    Qlib to the production package, and its date split matches the trainer's
    chronological holdout policy.
    """
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between zero and one")
    if min_live_only_samples < 1:
        raise ValueError("min_live_only_samples must be positive")

    actual = [
        row for row in load_ledger(ledger_path)
        if row.data_mode == "live" and row.return_60d_pct is not None
    ]
    bootstrap = (
        [row for row in load_ledger(bootstrap_ledger_path) if row.return_60d_pct is not None]
        if bootstrap_ledger_path is not None else []
    )
    live_only_mode = len(actual) >= min_live_only_samples
    rows = sorted(
        actual if live_only_mode else [*actual, *bootstrap],
        key=lambda row: (row.market_date, row.ticker),
    )
    if not rows:
        raise ValueError("no mature 60D ledger rows are available for Qlib export")

    train_rows, validation_rows = split_walk_forward(rows, train_fraction=train_fraction)
    labels = _labels(rows)
    actual_keys = {(row.market_date, row.ticker) for row in actual}
    actual_ids = {id(row) for row in actual}
    sample_weights = _date_balanced_sample_weights(rows, actual_keys)

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    csv_path = root / "dataset.csv"
    fields = ["datetime", "instrument", *FEATURE_NAMES, "label", "sample_weight", "source"]
    temporary = root / f".dataset.{os.getpid()}.tmp"
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row, label, sample_weight in zip(rows, labels, sample_weights):
                key = (row.market_date, row.ticker)
                feature_values = row.features.model_dump()
                output: dict[str, Any] = {
                    "datetime": row.market_date.isoformat(),
                    "instrument": row.ticker,
                    "label": label,
                    "sample_weight": round(sample_weight, 10),
                    "source": "live" if id(row) in actual_ids else "bootstrap",
                }
                output.update({name: feature_values.get(name) for name in FEATURE_NAMES})
                writer.writerow(output)
        temporary.replace(csv_path)
    finally:
        temporary.unlink(missing_ok=True)

    split_date = validation_rows[0].market_date if validation_rows else None
    instruments: dict[str, list[Any]] = {}
    for row in rows:
        date_bounds = instruments.setdefault(row.ticker, [row.market_date, row.market_date])
        date_bounds[0] = min(date_bounds[0], row.market_date)
        date_bounds[1] = max(date_bounds[1], row.market_date)
    with (root / "instruments.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("instrument", "start_date", "end_date"))
        for ticker, (first_day, last_day) in sorted(instruments.items()):
            writer.writerow((ticker, first_day.isoformat(), last_day.isoformat()))

    manifest = {
        "format": "qlib-flat-csv-v1",
        "dataset_file": csv_path.name,
        "instrument_file": "instruments.csv",
        "feature_names": list(FEATURE_NAMES),
        "label_name": "label",
        "label_definition": "trainer._labels: 60D benchmark alpha when available, otherwise same-date median alpha for 20+ rows, otherwise TP1 or +10%",
        "row_count": len(rows),
        "live_row_count": len(actual),
        "bootstrap_row_count": len(rows) - len(actual),
        "live_only_mode": live_only_mode,
        "train_fraction": train_fraction,
        "train_row_count": len(train_rows),
        "validation_row_count": len(validation_rows),
        "validation_start_date": split_date.isoformat() if split_date else None,
        "date_ordered": True,
        "feature_leakage_policy": "features are stored as of market_date; labels use only matured 60D outcomes",
    }
    _atomic_text(root / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest

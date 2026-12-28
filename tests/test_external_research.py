from __future__ import annotations

from datetime import date, timedelta
import csv
import json
from pathlib import Path

import pytest

from k_bottom_radar.analysis.peak_exit import build_peak_exit_snapshot
from k_bottom_radar.cli import main
from k_bottom_radar.ml.ledger import upsert_ledger_entries
from k_bottom_radar.ml.qlib_export import export_qlib_research_dataset
from k_bottom_radar.ml.trainer import split_walk_forward, train_and_predict
from k_bottom_radar.models import RadarSnapshot
from k_bottom_radar.ml_models import FEATURE_NAMES, LedgerEntry, MLFeatureVector
from k_bottom_radar.config import RadarConfig


def _entry(
    ticker: str,
    day: date,
    return_60d: float | None,
    benchmark_60d: float | None,
    *,
    source_price: float = 100.0,
) -> LedgerEntry:
    return LedgerEntry(
        market_date=day,
        ticker=ticker,
        name=f"종목 {ticker}",
        data_mode="live",
        entry_price=source_price,
        rule_score=70.0,
        grade="A",
        features=MLFeatureVector(
            dist_from_52w_low_pct=12.0,
            dist_from_52w_high_pct=-30.0,
            volume_ratio_20d=1.2,
            smart_money_mcap_pct=0.4,
            twin_buy_days=3,
            divergence_detected=0.0,
            catchup_gap_pct=10.0,
            leader_dist_52w_high_pct=-8.0,
        ),
        return_60d_pct=return_60d,
        evaluated_60d_at=day + timedelta(days=1) if return_60d is not None else None,
        benchmark_return_60d_pct=benchmark_60d,
        hit_tp1_60d=return_60d is not None and return_60d >= 10.0,
    )


def test_qlib_export_is_mature_only_alpha_labeled_and_chronological(tmp_path: Path) -> None:
    live_path = tmp_path / "picks.jsonl"
    bootstrap_path = tmp_path / "bootstrap.jsonl"
    upsert_ledger_entries(live_path, [
        _entry("000001", date(2026, 1, 5), 8.0, 2.0),
        _entry("000002", date(2026, 1, 5), -2.0, 1.0),
        _entry("000001", date(2026, 1, 6), None, None),
    ])
    upsert_ledger_entries(bootstrap_path, [
        _entry("000003", date(2026, 1, 7), 3.0, 4.0),
        _entry("000004", date(2026, 1, 9), -5.0, 0.0),
    ])

    output = tmp_path / "qlib"
    manifest = export_qlib_research_dataset(live_path, output, bootstrap_ledger_path=bootstrap_path)
    rows = list(csv.DictReader((output / "dataset.csv").open(encoding="utf-8", newline="")))
    instruments = list(csv.DictReader((output / "instruments.csv").open(encoding="utf-8", newline="")))

    assert manifest["row_count"] == 4
    assert manifest["train_row_count"] == 3
    assert manifest["validation_row_count"] == 1
    assert manifest["validation_start_date"] == "2026-01-09"
    assert len(rows[0]) == 2 + len(FEATURE_NAMES) + 3
    assert [row["datetime"] for row in rows] == sorted(row["datetime"] for row in rows)
    labels = {(row["instrument"], row["datetime"]): int(row["label"]) for row in rows}
    assert labels[("000001", "2026-01-05")] == 1
    assert labels[("000002", "2026-01-05")] == 0
    assert labels[("000003", "2026-01-07")] == 0
    assert {row["source"] for row in rows} == {"live", "bootstrap"}
    assert all(float(row["sample_weight"]) > 0 for row in rows)
    assert len(instruments) == 4
    assert json.loads((output / "manifest.json").read_text(encoding="utf-8")) == manifest


def test_qlib_export_cli_and_empty_ledger_guard(tmp_path: Path, capsys) -> None:
    ledger = tmp_path / "picks.jsonl"
    upsert_ledger_entries(ledger, [_entry("000001", date(2026, 1, 5), 12.0, 2.0)])
    output = tmp_path / "qlib"
    assert main([
        "ml-export-qlib", "--ledger", str(ledger), "--bootstrap-ledger", str(tmp_path / "none.jsonl"),
        "--output", str(output),
    ]) == 0
    assert "Qlib research dataset written" in capsys.readouterr().out
    with pytest.raises(ValueError, match="no mature 60D"):
        export_qlib_research_dataset(tmp_path / "none.jsonl", tmp_path / "empty")


def test_event_backtest_slippage_and_fees_reduce_net_return() -> None:
    bundle = {
        "market_date": "2026-12-22",
        "peak_entries": [
            {
                "master": {"ticker": "000001", "name": "모의", "market": "KOSPI"},
                "profile": {"sector": "반도체"},
                "naver_row": {"market_cap": 100_000_000_000},
                "stock": {
                    "ticker": "000001", "name": "모의", "market": "KOSPI", "sector": "반도체",
                    "normal_listing": True, "is_common_stock": True, "market_cap_eok": 1_000,
                    "avg_value_20d_eok": 20, "debt_ratio_pct": 100,
                    "consecutive_operating_loss_years": 0, "capital_impaired": False,
                    "overhang_safe": True,
                },
                "daily": [
                    {
                        "date": (date(2025, 1, 1) + timedelta(days=i)).isoformat(),
                        "open": close * 0.99, "high": close * 1.02, "low": close * 0.98,
                        "close": close, "volume": 1000, "market_cap": 100_000_000_000,
                    }
                    for i, close in enumerate(
                        [100.0] * 180 + [84.0] * 20 + [86.0 + min(110.0, i * 1.7) for i in range(110)]
                    )
                ],
                "flows": {},
            }
        ],
    }
    config = RadarConfig(min_market_cap_eok=800, min_avg_value_20d_eok=5)
    base = build_peak_exit_snapshot(bundle, config=config, fee_bps_round_trip=35, slippage_bps_per_side=0)
    stressed = build_peak_exit_snapshot(bundle, config=config, fee_bps_round_trip=35, slippage_bps_per_side=25)
    higher_fee = build_peak_exit_snapshot(bundle, config=config, fee_bps_round_trip=50, slippage_bps_per_side=0)

    assert base.meta.execution_fee_bps_round_trip == 35
    assert base.meta.execution_slippage_bps_per_side == 0
    assert stressed.meta.execution_slippage_bps_per_side == 25
    assert stressed.strategy_backtests[0].avg_net_return_pct < base.strategy_backtests[0].avg_net_return_pct
    assert higher_fee.strategy_backtests[0].avg_net_return_pct < base.strategy_backtests[0].avg_net_return_pct

def test_purge_applies_to_both_folds_and_export(tmp_path: Path) -> None:
    start = date(2025, 1, 1)
    rows = [_entry(f"{i:06d}", start + timedelta(days=30*i), 5, 1) for i in range(12)]
    for r in rows:
        r.evaluated_60d_at = r.market_date + timedelta(days=90)
    train, validation = split_walk_forward(rows)
    inner, val = split_walk_forward(train, 0.75)
    assert len(train) == 5 and len(validation) == 4
    assert all(r.evaluated_60d_at < validation[0].market_date for r in train)
    assert not inner and val  # invalid to fall back to overlapping dates
    rows.extend([
        rows[0].model_copy(update={"ticker": "900001", "evaluated_60d_at": None}),
        rows[0].model_copy(update={"ticker": "900002", "evaluated_60d_at": date(2030, 1, 1)}),
    ])
    ledger = tmp_path / "picks.jsonl"
    upsert_ledger_entries(ledger, rows)
    manifest = export_qlib_research_dataset(ledger, tmp_path, as_of=date(2026, 3, 1))
    assert manifest["purged_count"] == 3
    assert manifest["live_row_count"] == 9
    with (tmp_path / "dataset.csv").open() as handle:
        assert [r["instrument"] for r in csv.DictReader(handle)] == [
            r.ticker for r in train + validation
        ]



def test_short_live_history_keeps_bootstrap_for_training_and_qlib(tmp_path: Path) -> None:
    live_day = date(2026, 8, 3)
    live = [
        _entry(f"{i:06d}", live_day + timedelta(days=i // 20), 8.0, 2.0)
        for i in range(60)
    ]
    bootstrap = [
        _entry(f"{100 + i:06d}", date(2025, 1, 1) + timedelta(days=20 * (i // 10)), 3.0, 4.0)
        for i in range(100)
    ]
    for row in live + bootstrap:
        row.evaluated_60d_at = row.market_date + timedelta(days=90)
    live_path = tmp_path / "picks.jsonl"
    bootstrap_path = tmp_path / "bootstrap.jsonl"
    upsert_ledger_entries(live_path, live)
    upsert_ledger_entries(bootstrap_path, bootstrap)
    radar = RadarSnapshot.model_validate_json(Path("data/radar_snapshot.sample.json").read_text())

    report = train_and_predict(
        live, radar, bootstrap_entries=bootstrap, model_path=tmp_path / "ml/model_active.json",
    )
    exported = export_qlib_research_dataset(
        live_path, tmp_path / "qlib", bootstrap_ledger_path=bootstrap_path,
        as_of=radar.meta.market_date,
    )
    assert report.validation.train_samples >= 30
    assert report.validation.oos_samples >= 10
    assert exported["bootstrap_row_count"] == 60
    assert exported["purged_count"] == report.validation.purged_samples == 40
    assert exported["train_row_count"] == report.validation.train_samples
    assert exported["validation_start_date"] == report.validation.validation_start.isoformat()

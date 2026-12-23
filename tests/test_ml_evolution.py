"""Network-free ML ledger, model contract, promotion, and CLI tests."""

from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from k_bottom_radar import cli
from k_bottom_radar.ml.ledger import (
    append_snapshot_to_ledger,
    compute_ledger_stats,
    evaluate_ledger_outcomes,
    load_ledger,
    upsert_ledger_entries,
)
from k_bottom_radar.ml.trainer import fit_logistic_regression, split_walk_forward, train_and_predict
from k_bottom_radar.ml_models import (
    FEATURE_NAMES,
    LedgerEntry,
    MLFeatureVector,
    MLModelArtifact,
    MLSnapshot,
)
from k_bottom_radar.models import RadarSnapshot


ROOT = Path(__file__).resolve().parents[1]
RADAR_SAMPLE = ROOT / "data/radar_snapshot.sample.json"
ML_SAMPLE = ROOT / "data/ml_snapshot.sample.json"


def _features(signal: float = 0.0, missing: bool = False) -> MLFeatureVector:
    return MLFeatureVector(
        dist_from_52w_low_pct=signal,
        dist_from_52w_high_pct=-20,
        volume_ratio_20d=1.2,
        smart_money_mcap_pct=signal,
        twin_buy_days=5,
        divergence_detected=0,
        catchup_gap_pct=10,
        leader_dist_52w_high_pct=-15,
        pbr=None if missing else 1.1,
        roe_pct=10,
        debt_ratio_pct=60,
        op_margin_pct=8,
    )


def _entry(
    day: date,
    ticker: str,
    *,
    outcome: bool | None = True,
    return_60: float | None = 12.0,
    signal: float = 1.0,
    data_mode: str = "live",
) -> LedgerEntry:
    return LedgerEntry(
        market_date=day,
        ticker=ticker,
        name=f"종목{ticker}",
        data_mode=data_mode,
        entry_price=10_000,
        rule_score=75,
        grade="A",
        features=_features(signal),
        return_60d_pct=return_60,
        max_return_60d_pct=20,
        min_return_60d_pct=-4,
        hit_tp1_60d=outcome,
    )


def _trading_days(start: date, count: int) -> list[date]:
    rows = []
    current = start
    while len(rows) < count:
        if current.weekday() < 5:
            rows.append(current)
        current += timedelta(days=1)
    return rows


class FakeDailyCollector:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows

    def get_daily_market_data(self, ticker: str, start_date: date, end_date: date) -> list[dict]:
        return [row for row in self.rows if start_date <= date.fromisoformat(row["date"]) <= end_date]


def _champion(path: Path, *, intercept: float) -> bytes:
    artifact = MLModelArtifact(
        model_version="champion-fixture",
        model_status="ACTIVE",
        feature_names=list(FEATURE_NAMES),
        imputation_medians=[0] * len(FEATURE_NAMES),
        feature_means=[0] * len(FEATURE_NAMES),
        feature_scales=[1] * len(FEATURE_NAMES),
        weights=[0] * len(FEATURE_NAMES),
        intercept=intercept,
        l2_reg=1,
        trained_at="2026-01-01T00:00:00+00:00",
        train_samples=50,
        oos_samples=15,
        oos_hit_rate_60d_pct=70,
        oos_avg_return_60d_pct=12,
        brier_score=0.1,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(artifact.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path.read_bytes()


def test_sample_ml_snapshot_matches_contract_and_rejects_invariant_breaks() -> None:
    snapshot = MLSnapshot.model_validate_json(ML_SAMPLE.read_text(encoding="utf-8"))
    assert snapshot.schema_version == "1.0.0"
    assert snapshot.meta.model_status == "SHADOW"
    assert snapshot.predictions[0].win_prob_60d_pct <= 100

    broken_brier = json.loads(ML_SAMPLE.read_text(encoding="utf-8"))
    broken_brier["validation"]["brier_score"] = 1.1
    with pytest.raises(ValidationError, match="less than or equal to 1"):
        MLSnapshot.model_validate(broken_brier)

    broken_order = json.loads(ML_SAMPLE.read_text(encoding="utf-8"))
    broken_order["feature_importances"][0], broken_order["feature_importances"][1] = (
        broken_order["feature_importances"][1],
        broken_order["feature_importances"][0],
    )
    with pytest.raises(ValidationError, match="abs\\(weight\\) descending"):
        MLSnapshot.model_validate(broken_order)


def test_snapshot_tracking_is_idempotent_and_keeps_scored_outcomes(tmp_path: Path) -> None:
    snapshot = RadarSnapshot.model_validate_json(RADAR_SAMPLE.read_text(encoding="utf-8"))
    path = tmp_path / "history/picks_ledger.jsonl"
    with pytest.raises(ValueError, match="--allow-sample"):
        append_snapshot_to_ledger(snapshot, path)

    count = append_snapshot_to_ledger(snapshot, path, allow_sample=True)
    assert count == len(snapshot.candidates)
    assert append_snapshot_to_ledger(snapshot, path, allow_sample=True) == count
    entries = load_ledger(path)
    assert len(entries) == count
    assert len(entries[0].features.model_dump()) == 14
    assert entries[0].features.relative_strength_20d_pct is None
    assert entries[0].features.market_regime_score is None

    scored = entries[0].model_copy(update={"return_60d_pct": 14.2, "hit_tp1_60d": True})
    upsert_ledger_entries(path, [scored])
    append_snapshot_to_ledger(snapshot, path, allow_sample=True)
    refreshed = next(item for item in load_ledger(path) if item.ticker == scored.ticker)
    assert refreshed.return_60d_pct == 14.2
    assert refreshed.hit_tp1_60d is True


def test_outcome_scoring_uses_twenty_and_sixty_future_trading_sessions(tmp_path: Path) -> None:
    start = date(2026, 1, 5)
    days = _trading_days(start + timedelta(days=1), 60)
    rows = [
        {
            "date": day.isoformat(),
            "open": 10_000,
            "high": 12_000 if index == 8 else 10_500,
            "low": 9_800,
            "close": 10_000 + index * 25,
            "volume": 1_000,
        }
        for index, day in enumerate(days)
    ]
    path = tmp_path / "ledger.jsonl"
    upsert_ledger_entries(
        path,
        [_entry(start, "123456", return_60=None, outcome=None).model_copy(update={
            "max_return_60d_pct": None, "min_return_60d_pct": None
        })],
    )

    updated = evaluate_ledger_outcomes(
        path, FakeDailyCollector(rows), as_of_date=days[-1]
    )
    assert updated == 1
    scored = load_ledger(path)[0]
    assert scored.return_20d_pct == pytest.approx((rows[19]["close"] / 10_000 - 1) * 100)
    assert scored.return_60d_pct == pytest.approx((rows[59]["close"] / 10_000 - 1) * 100)
    assert scored.max_return_60d_pct == 20.0
    assert scored.min_return_60d_pct == -2.0
    assert scored.hit_tp1_60d is True
    assert scored.evaluated_20d_at == days[19]
    assert scored.evaluated_60d_at == days[59]

    stats = compute_ledger_stats([scored])
    assert stats.total_logged_picks == stats.evaluated_20d_count == stats.evaluated_60d_count == 1
    assert stats.live_hit_rate_60d_pct == 100


def test_walk_forward_split_keeps_dates_in_one_fold_and_fit_uses_train_stats() -> None:
    entries = [
        _entry(date(2026, 1, 1) + timedelta(days=index // 2), f"{index:06d}")
        for index in range(20)
    ]
    train, oos = split_walk_forward(entries)
    assert train and oos
    assert max(entry.market_date for entry in train) < min(entry.market_date for entry in oos)

    fit = fit_logistic_regression(
        [[1.0, None], [3.0, 10.0], [5.0, 20.0]],
        [0, 1, 1],
        max_iter=10,
    )
    assert fit.medians.tolist() == pytest.approx([3.0, 15.0])
    assert fit.means.tolist() == pytest.approx([3.0, 15.0])
    assert fit.scales[1] > 0
    assert fit.transform([[None, None]])[0].tolist() == pytest.approx([0.0, 0.0])


def test_insufficient_training_data_stays_shadow_without_model_file(tmp_path: Path) -> None:
    radar = RadarSnapshot.model_validate_json(RADAR_SAMPLE.read_text(encoding="utf-8"))
    entries = [_entry(date(2026, 1, 1) + timedelta(days=i), f"{i:06d}") for i in range(10)]
    model_path = tmp_path / "ml/model_active.json"

    result = train_and_predict(entries, radar, model_path=model_path)
    assert result.meta.model_status == "SHADOW"
    assert result.meta.promotion_verdict == "INSUFFICIENT_DATA"
    assert result.predictions == []
    assert not model_path.exists()


def test_walk_forward_challenger_promotes_when_it_matches_rule_baseline(tmp_path: Path) -> None:
    radar = RadarSnapshot.model_validate_json(RADAR_SAMPLE.read_text(encoding="utf-8"))
    entries = [
        _entry(date(2026, 1, 1) + timedelta(days=index), f"{index:06d}", outcome=True)
        for index in range(45)
    ]
    model_path = tmp_path / "ml/model_active.json"

    result = train_and_predict(entries, radar, model_path=model_path)
    assert result.meta.promotion_verdict == "PROMOTED"
    assert result.meta.model_status == "ACTIVE"
    assert result.validation.train_samples >= 30
    assert result.validation.oos_samples >= 10
    assert model_path.exists()
    assert result.predictions
    assert all(0 <= prediction.win_prob_60d_pct <= 100 for prediction in result.predictions)


def test_brier_guardrail_rejects_challenger_and_preserves_champion(tmp_path: Path) -> None:
    radar = RadarSnapshot.model_validate_json(RADAR_SAMPLE.read_text(encoding="utf-8"))
    entries = [
        _entry(
            date(2026, 1, 1) + timedelta(days=index),
            f"{index:06d}",
            outcome=False,
            return_60=-5,
            signal=float(index % 3),
        )
        for index in range(45)
    ]
    model_path = tmp_path / "ml/model_active.json"
    champion_bytes = _champion(model_path, intercept=-30)

    result = train_and_predict(entries, radar, model_path=model_path)
    assert result.meta.model_status == "ACTIVE"
    assert result.meta.promotion_verdict == "KEPT_CHAMPION"
    assert "Brier" in result.meta.promotion_reason
    assert model_path.read_bytes() == champion_bytes
    assert result.predictions


def test_cli_track_train_and_validate_ml_round_trip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    snapshot_path = RADAR_SAMPLE
    ledger_path = tmp_path / "history/picks_ledger.jsonl"
    model_path = tmp_path / "ml/model_active.json"
    output_path = tmp_path / "ml_snapshot.json"

    assert cli.main([
        "track", "--snapshot", str(snapshot_path), "--ledger", str(ledger_path), "--allow-sample"
    ]) == 0
    assert len(load_ledger(ledger_path)) > 0
    assert cli.main([
        "ml-train",
        "--snapshot", str(snapshot_path),
        "--ledger", str(ledger_path),
        "--model", str(model_path),
        "--output", str(output_path),
    ]) == 0
    assert cli.main(["validate-ml", "--input", str(output_path)]) == 0
    assert MLSnapshot.model_validate_json(output_path.read_text(encoding="utf-8"))
    assert "ML snapshot valid" in capsys.readouterr().out

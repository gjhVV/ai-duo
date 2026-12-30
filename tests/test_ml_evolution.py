"""Network-free ML ledger, model contract, promotion, and CLI tests."""

from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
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
from k_bottom_radar.ml.trainer import (
    _inner_decision_threshold,
    _decision_threshold,
    _metric_summary,
    compute_roc_auc,
    fit_logistic_regression,
    fit_platt_calibration,
    fit_residual_stumps,
    _date_balanced_sample_weights,
    _labels,
    select_best_l2_reg,
    select_ensemble_blend_weight,
    select_platt_calibration,
    split_walk_forward,
    train_and_predict,
)
import k_bottom_radar.ml.trainer as trainer_module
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
        evaluated_60d_at=day + timedelta(days=1) if return_60 is not None else None,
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
        last_training_outcome=date(2025, 12, 31),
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
    assert len(entries[0].features.model_dump()) == 20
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
    assert max(abs(value) for value in fit.weights) > 0.1


def test_roc_auc_uses_average_tie_ranks_and_returns_none_without_both_classes() -> None:
    assert compute_roc_auc([0, 1], [0.5, 0.5]) == 0.5
    assert compute_roc_auc([0, 1, 0, 1], [0.1, 0.1, 0.8, 0.5]) == 0.375
    assert compute_roc_auc([1, 1], [0.2, 0.9]) is None
    with pytest.raises(ValueError, match="binary labels"):
        compute_roc_auc([0, 0.5], [0.1, 0.8])


def test_residual_stumps_and_alpha_selection_are_deterministic_and_bounded() -> None:
    entries = [
        _entry(
            date(2026, 1, 1) + timedelta(days=index),
            f"{index:06d}",
            outcome=index % 3 != 0,
            return_60=12 if index % 3 else -5,
            signal=float(index % 5),
        )
        for index in range(40)
    ]
    values = [trainer_module._feature_row(entry.features) for entry in entries[:30]]
    labels = [trainer_module._label(entry) for entry in entries[:30]]
    fit = fit_logistic_regression(values, labels, l2_reg=1.0)
    ensemble_a = fit_residual_stumps(fit, values, labels)
    ensemble_b = fit_residual_stumps(fit, values, labels)
    alpha = select_ensemble_blend_weight(entries, l2_reg=1.0)

    assert ensemble_a.stumps == ensemble_b.stumps
    assert len(ensemble_a.stumps) <= 12
    assert all(stump.feature_index < len(FEATURE_NAMES) for stump in ensemble_a.stumps)
    assert alpha in (0.0, 0.2, 0.35)


def test_select_best_l2_reg_uses_only_inner_train_split_and_brier_then_logloss(monkeypatch) -> None:
    entries = [
        _entry(
            date(2026, 1, 1) + timedelta(days=index),
            f"{index:06d}",
            outcome=index % 2 == 1,
            return_60=12 if index % 2 else -5,
            signal=float(index % 2),
        )
        for index in range(32)
    ]
    entries = [
        entry.model_copy(update={
            "features": entry.features.model_copy(update={"twin_buy_days": float(index)})
        })
        for index, entry in enumerate(entries)
    ]
    observed: list[tuple[int, float]] = []

    def fake_fit(values, labels, *, l2_reg, **kwargs):
        observed.append((len(values), l2_reg))

        def predict(rows):
            probabilities = []
            for row in rows:
                label = int(row[0])
                if l2_reg == 1.0:
                    error = 0.25
                elif l2_reg == 3.0:
                    error = 0.125 if int(row[4]) % 8 < 5 else 0.375
                else:
                    error = 0.5
                probabilities.append(1.0 - error if label else error)
            return np.asarray(probabilities)

        return SimpleNamespace(predict_proba=predict)

    monkeypatch.setattr("k_bottom_radar.ml.trainer.fit_logistic_regression", fake_fit)
    selected = select_best_l2_reg(entries)

    inner_train, validation = split_walk_forward(entries, train_fraction=0.75)
    assert selected == 3.0
    assert len(observed) == 7
    assert {size for size, _ in observed} == {len(inner_train)}
    assert all(size < len(entries) for size, _ in observed)
    assert len(validation) > 0


def test_platt_calibration_is_adopted_only_when_inner_brier_improves(monkeypatch) -> None:
    entries = [
        _entry(
            date(2026, 1, 1) + timedelta(days=index), f"{index:06d}",
            outcome=index % 2 == 1, return_60=12 if index % 2 else -5,
        )
        for index in range(32)
    ]

    class ConstantFit:
        def predict_proba(self, values):
            return np.full(len(values), 0.9)

    monkeypatch.setattr(
        trainer_module, "fit_logistic_regression", lambda *args, **kwargs: ConstantFit()
    )
    monkeypatch.setattr(
        trainer_module, "fit_residual_stumps", lambda *args, **kwargs: SimpleNamespace(stumps=())
    )
    slope, intercept, calibrated, validation = select_platt_calibration(entries, l2_reg=1.0)
    raw = np.full(len(validation), 0.9)
    labels = np.asarray([int(row.hit_tp1_60d is True) for row in validation], dtype=float)

    assert slope > 0
    assert (slope, intercept) != (1.0, 0.0)
    assert np.mean((calibrated - labels) ** 2) < np.mean((raw - labels) ** 2)

    balanced = [False, True] * 10
    identity_slope, identity_intercept = fit_platt_calibration([0.5] * 20, balanced)
    assert identity_slope == pytest.approx(1.0)
    assert identity_intercept == pytest.approx(0.0, abs=1e-6)


def test_inner_threshold_uses_validation_outcomes_and_keeps_minimum_selection_ratio() -> None:
    rows = [
        _entry(
            date(2026, 1, 1) + timedelta(days=index), f"{index:06d}",
            outcome=index >= 16, return_60=20 if index >= 16 else -5,
        )
        for index in range(20)
    ]
    probabilities = np.linspace(0.05, 0.95, len(rows))
    threshold = _inner_decision_threshold(probabilities, rows, fallback=0.51)
    assert 0.20 <= threshold <= 0.70
    assert np.count_nonzero(probabilities >= threshold) / len(rows) >= 0.15


def test_platt_selection_receives_train_rows_only(tmp_path: Path, monkeypatch) -> None:
    radar = RadarSnapshot.model_validate_json(RADAR_SAMPLE.read_text(encoding="utf-8"))
    entries = [
        _entry(
            date(2026, 1, 1) + timedelta(days=index), f"{index:06d}",
            outcome=index % 2 == 0, return_60=12 if index % 2 == 0 else -5,
        )
        for index in range(60)
    ]
    train_rows, oos_rows = split_walk_forward(entries)
    original = trainer_module.select_platt_calibration
    seen_dates: list[date] = []

    def recording_select(rows, **kwargs):
        seen_dates.extend(row.market_date for row in rows)
        return original(rows, **kwargs)

    monkeypatch.setattr(trainer_module, "select_platt_calibration", recording_select)
    result = train_and_predict(
        entries, radar, model_path=tmp_path / "model_active.json", l2_reg=3.0
    )

    assert result.validation.oos_samples == len(oos_rows)
    assert seen_dates
    assert max(seen_dates) < min(row.market_date for row in oos_rows)


def _weekly_entries(weeks: int) -> list[LedgerEntry]:
    """Eight picks per week; outcomes mature after 84 days and one in four defies its signal."""
    rows = []
    for week in range(weeks):
        day = date(2025, 1, 1) + timedelta(weeks=week)
        for index in range(8):
            signal = float(index % 2)
            won = bool(signal) != (week >= 6 and index in (0, 1))
            row = _entry(
                day, f"{index:06d}", outcome=won, return_60=12.0 if won else -5.0, signal=signal,
            )
            rows.append(row.model_copy(update={"evaluated_60d_at": day + timedelta(days=84)}))
    return rows


def test_short_history_still_tunes_inner_models_while_outer_holdout_stays_purged(
    tmp_path: Path,
) -> None:
    radar = RadarSnapshot.model_validate_json(RADAR_SAMPLE.read_text(encoding="utf-8"))
    entries = _weekly_entries(30)
    train_rows, oos_rows = split_walk_forward(entries)
    assert split_walk_forward(train_rows, train_fraction=0.75)[0] == []

    result = train_and_predict(entries, radar, model_path=tmp_path / "model_active.json")

    validation = result.validation
    assert validation.inner_train_samples == 48
    assert validation.inner_validation_samples == 24
    assert "자동 튜닝을 생략" not in result.meta.promotion_reason
    # The outer holdout must still exclude every outcome unknown at its first session.
    assert validation.purged_samples == len(entries) - len(train_rows) - len(oos_rows) > 0
    assert validation.train_samples == len(train_rows)
    assert max(row.evaluated_60d_at for row in train_rows) < validation.validation_start

    selected_l2 = select_best_l2_reg(train_rows)
    assert selected_l2 != trainer_module.DEFAULT_L2_REG
    slope, intercept, probabilities, rows = select_platt_calibration(
        train_rows, l2_reg=selected_l2
    )
    assert (slope, intercept) != (1.0, 0.0)
    assert len(probabilities) == len(rows) == 24
    assert trainer_module._select_hgb_inner(train_rows, set()) is not None


def test_inner_split_keeps_purge_when_history_is_long_enough() -> None:
    entries = _weekly_entries(60)
    expected = split_walk_forward(entries, train_fraction=0.75)
    assert all(expected)
    assert trainer_module._inner_split(entries) == expected


def test_l2_cv_falls_back_for_single_class_validation_and_explicit_threshold_metrics() -> None:
    single_class = [_entry(date(2026, 1, 1) + timedelta(days=i), f"{i:06d}") for i in range(30)]
    assert select_best_l2_reg(single_class) == 1.0
    assert _decision_threshold([0.1, 0.2, 0.3]) == 0.35
    assert _decision_threshold([0.4, 0.55, 0.8]) == 0.55
    assert _decision_threshold([0.8, 0.9, 1.0]) == 0.60

    entries = [
        _entry(date(2026, 1, 1), "000001", outcome=False, return_60=-4),
        _entry(date(2026, 1, 2), "000002", outcome=True, return_60=12),
    ]
    metrics = _metric_summary(entries, np.asarray([0.4, 0.6]), threshold=0.55)
    assert metrics[0] == 100.0
    assert metrics[2] == 12.0


def test_train_and_champion_metrics_use_their_own_decision_thresholds(
    tmp_path: Path, monkeypatch
) -> None:
    radar = RadarSnapshot.model_validate_json(RADAR_SAMPLE.read_text(encoding="utf-8"))
    entries = [
        _entry(date(2026, 1, 1) + timedelta(days=index), f"{index:06d}", outcome=True)
        for index in range(45)
    ]
    model_path = tmp_path / "model_active.json"
    _champion(model_path, intercept=2.0)
    payload = json.loads(model_path.read_text(encoding="utf-8"))
    payload["decision_threshold"] = 0.73
    model_path.write_text(json.dumps(payload), encoding="utf-8")
    original_metric_summary = trainer_module._metric_summary
    seen_thresholds: list[float] = []

    def record_metric_threshold(rows, probabilities, *, threshold=0.5):
        seen_thresholds.append(threshold)
        return original_metric_summary(rows, probabilities, threshold=threshold)

    monkeypatch.setattr(trainer_module, "_decision_threshold", lambda probabilities: 0.42)
    monkeypatch.setattr(trainer_module, "_metric_summary", record_metric_threshold)
    result = train_and_predict(entries, radar, model_path=model_path, l2_reg=3.0)

    assert seen_thresholds[0] == 0.42
    assert 0.73 in seen_thresholds
    saved = MLModelArtifact.model_validate_json(model_path.read_text(encoding="utf-8"))
    assert saved.decision_threshold == 0.42
    assert saved.l2_reg == 3.0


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
    assert result.validation.ensemble_blend_weight in (0.0, 0.2, 0.35)
    saved = MLModelArtifact.model_validate_json(model_path.read_text(encoding="utf-8"))
    assert saved.model_version == "ml-alpha-v4"
    assert saved.calibration_slope > 0
    assert 0.20 <= saved.decision_threshold <= 0.70
    assert saved.oos_auc == result.validation.oos_auc
    assert saved.ensemble_blend_weight == result.validation.ensemble_blend_weight
    assert len(saved.stumps) <= 12


def test_oos_auc_is_written_for_both_outcome_classes(tmp_path: Path) -> None:
    radar = RadarSnapshot.model_validate_json(RADAR_SAMPLE.read_text(encoding="utf-8"))
    entries = [
        _entry(
            date(2026, 1, 1) + timedelta(days=index), f"{index:06d}",
            outcome=index % 2 == 1, return_60=12 if index % 2 else -5,
            signal=float(index % 4),
        )
        for index in range(48)
    ]
    model_path = tmp_path / "ml/model_active.json"

    result = train_and_predict(entries, radar, model_path=model_path)

    assert result.validation.oos_auc is not None
    assert 0 <= result.validation.oos_auc <= 1
    saved_path = model_path if model_path.exists() else model_path.with_name("model_shadow.json")
    saved = MLModelArtifact.model_validate_json(saved_path.read_text(encoding="utf-8"))
    assert saved.oos_auc == result.validation.oos_auc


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
        "ml-train", "--force",
        "--snapshot", str(snapshot_path),
        "--ledger", str(ledger_path),
        "--model", str(model_path),
        "--output", str(output_path),
    ]) == 0
    assert cli.main(["validate-ml", "--input", str(output_path)]) == 0
    assert MLSnapshot.model_validate_json(output_path.read_text(encoding="utf-8"))
    assert "ML snapshot valid" in capsys.readouterr().out


def test_alpha_labels_use_benchmark_or_same_date_median_and_keep_old_rows_compatible() -> None:
    day = date(2026, 1, 5)
    rows = [
        _entry(day, f"{index:06d}", outcome=False, return_60=float(index - 10))
        for index in range(20)
    ]
    assert sum(_labels(rows)) == 10

    benchmark_row = _entry(day, "900001", outcome=True, return_60=10.0).model_copy(
        update={"benchmark_return_60d_pct": 10.0}
    )
    above_benchmark = benchmark_row.model_copy(update={"return_60d_pct": 10.1})
    assert _labels([benchmark_row, above_benchmark]) == [0, 1]
    legacy = benchmark_row.model_dump()
    legacy.pop("benchmark_return_60d_pct")
    assert LedgerEntry.model_validate(legacy).benchmark_return_60d_pct is None


def test_date_balanced_weights_keep_live_twice_bootstrap_with_equal_day_mass() -> None:
    day1, day2 = date(2026, 1, 5), date(2026, 1, 6)
    rows = [
        _entry(day1, "000001", data_mode="live"),
        _entry(day1, "000002", data_mode="sample"),
        _entry(day1, "000003", data_mode="sample"),
        _entry(day2, "000004", data_mode="live"),
    ]
    actual_keys = {(row.market_date, row.ticker) for row in rows if row.data_mode == "live"}
    weights = _date_balanced_sample_weights(rows, actual_keys)
    assert sum(weights[:3]) == pytest.approx(weights[3])
    assert weights[0] == pytest.approx(2 * weights[1])


def test_ledger_outcome_records_kospi_60d_benchmark_when_available(tmp_path: Path) -> None:
    day = date(2026, 1, 5)
    end_day = day + timedelta(days=84)
    entry = _entry(day, "000001", outcome=False, return_60=5.0).model_copy(update={
        "return_20d_pct": 2.0,
        "evaluated_20d_at": day + timedelta(days=28),
        "evaluated_60d_at": end_day,
    })
    path = tmp_path / "ledger.jsonl"
    upsert_ledger_entries(path, [entry])

    class Collector(FakeDailyCollector):
        def get_index_daily_market_data(self, market, start_date, end_date):
            assert market == "KOSPI"
            return [
                {"date": day.isoformat(), "close": 100},
                {"date": end_day.isoformat(), "close": 110},
            ]

    assert evaluate_ledger_outcomes(path, Collector([]), as_of_date=end_day) == 1
    assert load_ledger(path)[0].benchmark_return_60d_pct == 10.0


def test_hgb_wins_inner_brier_comparison_and_round_trips_for_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    radar = RadarSnapshot.model_validate_json(RADAR_SAMPLE.read_text(encoding="utf-8"))
    entries = [
        _entry(
            date(2026, 1, 1) + timedelta(days=index), f"{index:06d}",
            outcome=index % 2 == 0, return_60=15.0 if index % 2 == 0 else -5.0,
        )
        for index in range(60)
    ]

    def alpha_inner(rows, **kwargs):
        _, validation = split_walk_forward(rows, train_fraction=0.75)
        return 1.0, 0.0, np.full(len(validation), 0.5), validation

    def hgb_inner(rows, actual_keys):
        _, validation = split_walk_forward(rows, train_fraction=0.75)
        labels = np.asarray(trainer_module._labels(validation), dtype=float)
        probabilities = np.where(labels > 0.5, 0.9, 0.1)
        return 1.0, 0.0, probabilities, validation

    class ConstantHGB:
        classes_ = np.asarray([0, 1])

        def predict_proba(self, values):
            return np.tile(np.asarray([[0.3, 0.7]]), (len(values), 1))

    monkeypatch.setattr(trainer_module, "select_ensemble_blend_weight", lambda *args, **kwargs: 0.0)
    monkeypatch.setattr(trainer_module, "select_platt_calibration", alpha_inner)
    monkeypatch.setattr(trainer_module, "_select_hgb_inner", hgb_inner)
    monkeypatch.setattr(trainer_module, "_fit_hgb_model", lambda *args, **kwargs: ConstantHGB())
    monkeypatch.setattr(
        trainer_module,
        "_serialize_hgb_model",
        lambda model: {"baseline_prediction": float(np.log(0.7 / 0.3)), "trees": []},
    )

    model_path = tmp_path / "ml/model_active.json"
    result = train_and_predict(entries, radar, model_path=model_path, l2_reg=1.0)
    saved_path = model_path if model_path.exists() else model_path.with_name("model_shadow.json")
    saved = MLModelArtifact.model_validate_json(saved_path.read_text(encoding="utf-8"))
    assert result.meta.model_version == "ml-hgb-v5"
    assert saved.model_version == "ml-hgb-v5"
    assert saved.hgb_model is not None
    assert result.validation.oos_samples > 0
    assert result.predictions


def test_hgb_json_tree_payload_matches_sklearn_probabilities() -> None:
    entries = [
        _entry(
            date(2026, 1, 1) + timedelta(days=index), f"{index:06d}",
            outcome=index >= 60, return_60=15.0 if index >= 60 else -5.0,
            signal=float(index),
        )
        for index in range(120)
    ]
    model = trainer_module._fit_hgb_model(entries)
    assert model is not None
    serialized = trainer_module._serialize_hgb_model(model)
    values = [trainer_module._feature_row(row.features) for row in entries]
    expected = model.predict_proba(trainer_module._hgb_matrix(entries))[:, 1]
    actual = trainer_module._serialized_hgb_probabilities(serialized, values)
    assert np.allclose(actual, expected, atol=1e-12)


def test_unverified_champion_and_net_underperformance_cannot_activate(tmp_path: Path) -> None:
    radar = RadarSnapshot.model_validate_json(RADAR_SAMPLE.read_text())
    path = tmp_path / "model_active.json"
    old = json.loads(_champion(path, intercept=1.0))
    del old["last_training_outcome"]
    path.write_text(json.dumps(old))
    rows = [_entry(date(2026, 1, 1) + timedelta(days=2*i), f"{i:06d}") for i in range(60)]
    for i, row in enumerate(rows):
        row.benchmark_return_60d_pct = row.return_60d_pct - 0.2
        row.features.market_regime_score = float(i % 3 - 1)
    result = train_and_predict(rows, radar, model_path=path)
    assert result.meta.model_status == "SHADOW"
    assert "초과수익률" in result.meta.promotion_reason
    assert result.validation.oos_performance.avg_net_alpha_pct == pytest.approx(-0.25)
    assert set(result.validation.by_regime) == {"BEAR", "NEUTRAL", "BULL"}
    assert sum(g.samples for g in result.validation.by_regime.values()) == result.validation.oos_samples
    assert json.loads(path.read_text()) == old


def test_live_pick_features_are_frozen_and_scoring_respects_available_sessions(tmp_path):
    radar = RadarSnapshot.model_validate_json(RADAR_SAMPLE.read_text())
    radar.meta.data_mode = "live"
    path = tmp_path / "picks.jsonl"
    append_snapshot_to_ledger(radar, path)
    original = load_ledger(path)
    radar.candidates[0].current_price *= 2
    append_snapshot_to_ledger(radar, path)
    assert load_ledger(path) == original

    days = _trading_days(radar.meta.market_date + timedelta(days=1), 60)
    bars = [{"date": day.isoformat(), "close": 10000} for day in days]

    class LooseProvider:
        def get_daily_market_data(self, *args):
            return [bars[0], *bars]  # one duplicate and a bar past the requested end

    evaluate_ledger_outcomes(path, LooseProvider(), as_of_date=days[58])
    assert all(r.return_60d_pct is None for r in load_ledger(path))
    evaluate_ledger_outcomes(path, LooseProvider(), as_of_date=days[59])
    assert all(r.evaluated_60d_at == days[59] for r in load_ledger(path))



def test_regime_support_counts_signal_dates_after_purging(tmp_path: Path) -> None:
    radar = RadarSnapshot.model_validate_json(RADAR_SAMPLE.read_text())
    radar.meta.market_regime = "BEAR"
    rows = []
    for i in range(10):
        for j in range(16):
            day = date(2025, 1, 1) + timedelta(days=30 * i)
            row = _entry(day, f"{j:06d}", signal=j % 2, return_60=10 if j % 2 else -10)
            row.features.market_regime_score = -1 if i in (0, 1, 5, 6, 7) else None
            row.benchmark_return_60d_pct = 0
            row.evaluated_60d_at = day + timedelta(days=60)
            rows.append(row)
    result = train_and_predict(rows, radar, model_path=tmp_path / "model.json", l2_reg=3)
    report = result.validation.specialists["BEAR"]
    assert result.validation.purged_samples == 32
    assert report.train_samples == 32 and report.train_dates == 2
    assert report.oos_samples == 16 and report.oos_dates == 1
    assert result.validation.specialists["NEUTRAL"].train_dates == 0
    assert report.verdict == "INSUFFICIENT_DATA"
    assert result.meta.prediction_scope == "GLOBAL"


def test_regime_routing_is_paired_and_round_trips(tmp_path: Path, monkeypatch) -> None:
    radar = RadarSnapshot.model_validate_json(RADAR_SAMPLE.read_text())
    radar.meta.market_regime = "BULL"
    rows = []
    # The same signal has opposite relationships in different regimes.
    for i in range(30):
        regime = 1 if i % 3 == 0 else -1
        for j in range(8):
            signal = 1 if j % 2 else -1
            day = date(2024, 1, 1) + timedelta(days=i * 30)
            row = _entry(day, f"{j:06d}", signal=signal, return_60=12 if signal == regime else -6)
            row.features.market_regime_score = regime
            row.benchmark_return_60d_pct = 0
            rows.append(row)
    monkeypatch.setattr(trainer_module, "_select_hgb_inner", lambda *args: None)
    monkeypatch.setattr(trainer_module, "select_ensemble_blend_weight", lambda *args, **kwargs: 0.0)
    path = tmp_path / "model_active.json"
    result = train_and_predict(rows, radar, model_path=path, l2_reg=3)
    report = result.validation.specialists["BULL"]
    assert report.verdict == "ACTIVE", report.reason
    assert report.performance.samples == report.global_performance.samples
    assert report.performance.brier_score < report.global_performance.brier_score
    assert report.performance.selected_dates >= 2
    assert result.meta.prediction_scope == "BULL"
    saved = MLModelArtifact.model_validate_json(path.read_text())
    assert result.predictions == trainer_module._predictions(radar, saved.specialists["BULL"])
    assert saved.specialists["BULL"].last_training_outcome < result.validation.validation_start

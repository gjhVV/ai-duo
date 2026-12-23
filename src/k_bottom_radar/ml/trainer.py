"""Pure NumPy L2 logistic regression and time-ordered promotion guardrails."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from ..ml_models import (
    FEATURE_LABELS,
    FEATURE_NAMES,
    CandidatePrediction,
    FeatureImportance,
    LedgerEntry,
    MLFeatureVector,
    MLModelArtifact,
    MLSnapshot,
    MLValidationSummary,
)
from ..models import RadarSnapshot
from .ledger import compute_ledger_stats


L2_REG_GRID = (0.5, 1.0, 3.0, 10.0, 30.0)
DEFAULT_L2_REG = 1.0


@dataclass(frozen=True)
class LogisticFit:
    medians: np.ndarray
    means: np.ndarray
    scales: np.ndarray
    weights: np.ndarray
    intercept: float
    l2_reg: float

    def transform(self, values: Sequence[Sequence[float | None]]) -> np.ndarray:
        matrix = np.asarray(
            [[np.nan if value is None else float(value) for value in row] for row in values],
            dtype=float,
        )
        if matrix.ndim != 2 or matrix.shape[1] != len(self.weights):
            raise ValueError("feature matrix has the wrong shape")
        missing = np.isnan(matrix)
        if missing.any():
            matrix[missing] = np.take(self.medians, np.where(missing)[1])
        return (matrix - self.means) / self.scales

    def predict_proba(self, values: Sequence[Sequence[float | None]]) -> np.ndarray:
        transformed = self.transform(values)
        logits = np.clip(transformed @ self.weights + self.intercept, -35.0, 35.0)
        return 1.0 / (1.0 + np.exp(-logits))


def _to_matrix(values: Sequence[Sequence[float | None]]) -> np.ndarray:
    matrix = np.asarray(
        [[np.nan if value is None else float(value) for value in row] for row in values],
        dtype=float,
    )
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 1:
        raise ValueError("features must be a non-empty two-dimensional matrix")
    if np.isinf(matrix).any():
        raise ValueError("features cannot contain infinite values")
    return matrix


def fit_logistic_regression(
    values: Sequence[Sequence[float | None]],
    labels: Sequence[int | bool],
    sample_weights: Sequence[float] | None = None,
    *,
    l2_reg: float = 1.0,
    max_iter: int = 1600,
) -> LogisticFit:
    """Fit a deterministic full-batch logistic model with train-only scaling."""
    if not math.isfinite(l2_reg) or l2_reg <= 0 or max_iter < 1:
        raise ValueError("l2_reg and max_iter must be positive")
    matrix = _to_matrix(values)
    target = np.asarray(labels, dtype=float)
    if target.shape != (matrix.shape[0],) or not np.isin(target, (0.0, 1.0)).all():
        raise ValueError("labels must be a binary vector matching features")
    weights_sample = (
        np.ones(matrix.shape[0], dtype=float)
        if sample_weights is None
        else np.asarray(sample_weights, dtype=float)
    )
    if (
        weights_sample.shape != target.shape
        or not np.isfinite(weights_sample).all()
        or (weights_sample <= 0).any()
    ):
        raise ValueError("sample_weights must be positive and match labels")

    with np.errstate(all="ignore"):
        medians = np.nanmedian(matrix, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    missing = np.isnan(matrix)
    if missing.any():
        matrix[missing] = np.take(medians, np.where(missing)[1])
    means = matrix.mean(axis=0)
    scales = matrix.std(axis=0)
    scales = np.where(scales > 1e-12, scales, 1.0)
    standardized = (matrix - means) / scales

    model_weights = np.zeros(standardized.shape[1], dtype=float)
    intercept = float(np.log((target.mean() + 1e-3) / (1.0 - target.mean() + 1e-3)))
    normalized_sample_weights = weights_sample / weights_sample.sum()
    # Standardized inputs and L2=1 keep this fixed step size stable. Full-batch
    # updates make results exactly repeatable and require no external optimizer.
    learning_rate = 0.08
    for _ in range(max_iter):
        logits = np.clip(standardized @ model_weights + intercept, -35.0, 35.0)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        residual = (probabilities - target) * normalized_sample_weights
        grad_weights = standardized.T @ residual + (l2_reg / len(target)) * model_weights
        grad_intercept = float(residual.sum())
        model_weights -= learning_rate * grad_weights
        intercept -= learning_rate * grad_intercept
    return LogisticFit(medians, means, scales, model_weights, intercept, l2_reg)


def split_walk_forward(
    entries: Sequence[LedgerEntry], train_fraction: float = 0.7
) -> tuple[list[LedgerEntry], list[LedgerEntry]]:
    """Split by chronological market-date blocks without splitting a date."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between zero and one")
    ordered = sorted(entries, key=lambda entry: (entry.market_date, entry.ticker))
    days = sorted({entry.market_date for entry in ordered})
    if len(days) < 2:
        return ordered, []
    split_at = min(max(int(math.floor(len(days) * train_fraction)), 1), len(days) - 1)
    cutoff = days[split_at]
    return (
        [entry for entry in ordered if entry.market_date < cutoff],
        [entry for entry in ordered if entry.market_date >= cutoff],
    )


def _feature_row(features: MLFeatureVector) -> list[float | None]:
    payload = features.model_dump()
    return [payload[name] for name in FEATURE_NAMES]


def _label(entry: LedgerEntry) -> int:
    return int(
        entry.hit_tp1_60d is True
        or (entry.return_60d_pct is not None and entry.return_60d_pct >= 10.0)
    )


def _binary_log_loss(labels: Sequence[int], probabilities: np.ndarray) -> float:
    target = np.asarray(labels, dtype=float)
    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1.0 - 1e-12)
    return float(-np.mean(target * np.log(clipped) + (1.0 - target) * np.log(1.0 - clipped)))


def select_best_l2_reg(
    train_rows: Sequence[LedgerEntry],
    *,
    candidates: Sequence[float] = L2_REG_GRID,
    default: float = DEFAULT_L2_REG,
) -> float:
    """Choose L2 from a chronological validation split inside training rows only."""
    inner_train, validation = split_walk_forward(train_rows, train_fraction=0.75)
    validation_labels = [_label(entry) for entry in validation]
    if (
        not inner_train
        or not validation
        or len(set(validation_labels)) < 2
        or len({_label(entry) for entry in inner_train}) < 2
    ):
        return default

    train_values = [_feature_row(entry.features) for entry in inner_train]
    train_labels = [_label(entry) for entry in inner_train]
    validation_values = [_feature_row(entry.features) for entry in validation]
    results: list[tuple[float, float, int, float]] = []
    for grid_index, candidate in enumerate(candidates):
        fit = fit_logistic_regression(train_values, train_labels, l2_reg=float(candidate))
        probabilities = fit.predict_proba(validation_values)
        brier = float(np.mean((probabilities - np.asarray(validation_labels, dtype=float)) ** 2))
        log_loss = _binary_log_loss(validation_labels, probabilities)
        results.append((brier, log_loss, grid_index, float(candidate)))
    return min(results)[3] if results else default


def _decision_threshold(probabilities: Sequence[float] | np.ndarray) -> float:
    """Calibrate a selection cutoff from training probabilities only."""
    values = np.asarray(probabilities, dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        return 0.5
    return min(0.60, max(0.35, float(np.median(values))))


def _make_artifact(
    fit: LogisticFit,
    *,
    status: str,
    trained_at: datetime,
    train_samples: int,
    oos_samples: int,
    hit_rate: float,
    avg_return: float,
    brier: float,
    decision_threshold: float,
) -> MLModelArtifact:
    return MLModelArtifact(
        model_version="ml-logreg-v1",
        model_status=status,
        feature_names=list(FEATURE_NAMES),
        imputation_medians=fit.medians.tolist(),
        feature_means=fit.means.tolist(),
        feature_scales=fit.scales.tolist(),
        weights=fit.weights.tolist(),
        intercept=fit.intercept,
        l2_reg=fit.l2_reg,
        trained_at=trained_at,
        train_samples=train_samples,
        oos_samples=oos_samples,
        oos_hit_rate_60d_pct=hit_rate,
        oos_avg_return_60d_pct=avg_return,
        brier_score=brier,
        decision_threshold=decision_threshold,
    )


def _fit_from_artifact(artifact: MLModelArtifact) -> LogisticFit:
    return LogisticFit(
        np.asarray(artifact.imputation_medians, dtype=float),
        np.asarray(artifact.feature_means, dtype=float),
        np.asarray(artifact.feature_scales, dtype=float),
        np.asarray(artifact.weights, dtype=float),
        artifact.intercept,
        artifact.l2_reg,
    )


def _metric_summary(
    entries: Sequence[LedgerEntry],
    probabilities: np.ndarray,
    *,
    threshold: float = 0.5,
) -> tuple[float, float, float, float, float]:
    labels = np.asarray([_label(entry) for entry in entries], dtype=float)
    returns = np.asarray([float(entry.return_60d_pct or 0.0) for entry in entries], dtype=float)
    selected = probabilities >= threshold
    if selected.any():
        ml_hit_rate = float(labels[selected].mean() * 100)
        ml_avg_return = float(returns[selected].mean())
    else:
        ml_hit_rate = 0.0
        ml_avg_return = 0.0
    rule_hit_rate = float(labels.mean() * 100) if len(labels) else 0.0
    rule_avg_return = float(returns.mean()) if len(returns) else 0.0
    brier = float(np.mean((probabilities - labels) ** 2)) if len(labels) else 0.25
    return ml_hit_rate, rule_hit_rate, ml_avg_return, rule_avg_return, brier


def _candidate_features(
    candidate: object, *, market_regime_score: float | None = None
) -> MLFeatureVector:
    return MLFeatureVector(
        dist_from_52w_low_pct=candidate.dist_from_52w_low_pct,
        dist_from_52w_high_pct=candidate.dist_from_52w_high_pct,
        volume_ratio_20d=candidate.volume_ratio_20d,
        smart_money_mcap_pct=candidate.flow_20d.smart_money_mcap_pct,
        twin_buy_days=float(candidate.flow_20d.twin_buy_days),
        divergence_detected=float(candidate.flow_20d.divergence_detected),
        catchup_gap_pct=candidate.sector_context.catchup_gap_pct,
        leader_dist_52w_high_pct=candidate.sector_context.leader_dist_52w_high_pct,
        pbr=candidate.fundamentals.pbr,
        roe_pct=candidate.fundamentals.roe_pct,
        debt_ratio_pct=candidate.fundamentals.debt_ratio_pct,
        op_margin_pct=candidate.fundamentals.op_margin_pct,
        relative_strength_20d_pct=candidate.relative_strength_20d_pct,
        market_regime_score=market_regime_score,
    )


def _feature_importances(artifact: MLModelArtifact) -> list[FeatureImportance]:
    values = [
        FeatureImportance(
            feature=name,
            label=FEATURE_LABELS[name],
            weight=weight,
            direction="positive" if weight > 1e-12 else "negative" if weight < -1e-12 else "neutral",
        )
        for name, weight in zip(artifact.feature_names, artifact.weights)
    ]
    return sorted(values, key=lambda item: abs(item.weight), reverse=True)


def _predictions(
    snapshot: RadarSnapshot, artifact: MLModelArtifact
) -> list[CandidatePrediction]:
    fit = _fit_from_artifact(artifact)
    candidates = snapshot.candidates
    regime_score = {
        "BULL": 1.0,
        "NEUTRAL": 0.0,
        "BEAR": -1.0,
    }.get(snapshot.meta.market_regime)
    rows = [
        _feature_row(_candidate_features(candidate, market_regime_score=regime_score))
        for candidate in candidates
    ]
    probabilities = fit.predict_proba(rows)
    output: list[CandidatePrediction] = []
    for candidate, row, probability in zip(candidates, rows, probabilities):
        transformed = fit.transform([row])[0]
        contributions = transformed * fit.weights
        drivers = []
        for index in np.argsort(np.abs(contributions))[::-1]:
            if len(drivers) == 2:
                break
            if abs(contributions[index]) < 1e-9:
                continue
            sign = "+" if contributions[index] > 0 else "−"
            drivers.append(f"{FEATURE_LABELS[FEATURE_NAMES[index]]}({sign})")
        percent = float(probability * 100)
        confidence = (
            "HIGH" if percent >= 70 or percent <= 30
            else "MEDIUM" if percent >= 60 or percent <= 40
            else "LOW"
        )
        output.append(
            CandidatePrediction(
                ticker=candidate.ticker,
                name=candidate.name,
                win_prob_60d_pct=round(percent, 1),
                confidence=confidence,
                top_drivers=drivers,
            )
        )
    return sorted(output, key=lambda item: item.win_prob_60d_pct, reverse=True)


def _load_active(path: Path) -> MLModelArtifact | None:
    if not path.exists():
        return None
    artifact = MLModelArtifact.model_validate_json(path.read_text(encoding="utf-8"))
    if artifact.model_status != "ACTIVE":
        return None
    if artifact.feature_names != list(FEATURE_NAMES):
        return None
    return artifact


def train_and_predict(
    entries: Sequence[LedgerEntry],
    current_snapshot: RadarSnapshot,
    *,
    model_path: str | Path = "data/ml/model_active.json",
    bootstrap_entries: Sequence[LedgerEntry] = (),
    min_train_samples: int = 30,
    min_oos_samples: int = 10,
    min_live_only_samples: int = 60,
    min_oos_selected: int = 3,
    l2_reg: float | None = None,
) -> MLSnapshot:
    """Train a challenger, evaluate its chronological holdout, and promote safely."""
    active_path = Path(model_path)
    active_path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now().astimezone()
    champion = _load_active(active_path)
    actual = [
        entry for entry in entries
        if entry.data_mode == "live" and entry.return_60d_pct is not None
    ]
    bootstrap = [entry for entry in bootstrap_entries if entry.return_60d_pct is not None]
    actual_keys = {(entry.market_date, entry.ticker) for entry in actual}
    live_only_mode = len(actual) >= min_live_only_samples
    resolved = sorted(
        actual if live_only_mode else [*actual, *bootstrap],
        key=lambda entry: (entry.market_date, entry.ticker),
    )
    train_rows, oos_rows = split_walk_forward(resolved)
    stats = compute_ledger_stats(list(entries))

    if len(train_rows) < min_train_samples or len(oos_rows) < min_oos_samples:
        reason = (
            f"워크포워드 최소 표본 미달: 학습 {len(train_rows)}/{min_train_samples}, "
            f"검증 {len(oos_rows)}/{min_oos_samples}건입니다."
        )
        validation = MLValidationSummary(
            train_samples=len(train_rows), oos_samples=len(oos_rows),
            ml_oos_hit_rate_60d_pct=0, rule_oos_hit_rate_60d_pct=0,
            ml_oos_avg_return_60d_pct=0, rule_oos_avg_return_60d_pct=0, brier_score=0.25,
        )
        return MLSnapshot(
            schema_version="1.0.0",
            meta={
                "generated_at": now, "market_date": current_snapshot.meta.market_date,
                "data_mode": current_snapshot.meta.data_mode,
                "model_status": "ACTIVE" if champion else "SHADOW",
                "model_version": champion.model_version if champion else "ml-logreg-v1",
                "last_trained_at": champion.trained_at if champion else None,
                "promotion_verdict": "INSUFFICIENT_DATA",
                "promotion_reason": reason,
            },
            ledger_stats=stats,
            validation=validation,
            feature_importances=_feature_importances(champion) if champion else [],
            predictions=_predictions(current_snapshot, champion) if champion else [],
        )

    selected_l2_reg = (
        float(l2_reg) if l2_reg is not None else select_best_l2_reg(train_rows)
    )
    fit = fit_logistic_regression(
        [_feature_row(entry.features) for entry in train_rows],
        [_label(entry) for entry in train_rows],
        [2.0 if (entry.market_date, entry.ticker) in actual_keys else 1.0 for entry in train_rows],
        l2_reg=selected_l2_reg,
    )
    train_probabilities = fit.predict_proba(
        [_feature_row(entry.features) for entry in train_rows]
    )
    decision_threshold = _decision_threshold(train_probabilities)
    oos_values = [_feature_row(entry.features) for entry in oos_rows]
    challenger_probabilities = fit.predict_proba(oos_values)
    ml_hit, rule_hit, ml_return, rule_return, brier = _metric_summary(
        oos_rows, challenger_probabilities, threshold=decision_threshold
    )
    meets_rule = ml_hit >= rule_hit and ml_return >= rule_return
    ml_selected_count = int(np.count_nonzero(challenger_probabilities >= decision_threshold))

    champion_metrics_ok = True
    champion_return = champion_brier = 0.0
    if champion:
        champ_probabilities = _fit_from_artifact(champion).predict_proba(oos_values)
        _, _, champion_return, _, champion_brier = _metric_summary(
            oos_rows,
            champ_probabilities,
            threshold=champion.decision_threshold,
        )
        champion_metrics_ok = ml_return >= champion_return and brier <= champion_brier

    validation = MLValidationSummary(
        train_samples=len(train_rows),
        oos_samples=len(oos_rows),
        ml_oos_hit_rate_60d_pct=round(ml_hit, 1),
        rule_oos_hit_rate_60d_pct=round(rule_hit, 1),
        ml_oos_avg_return_60d_pct=round(ml_return, 2),
        rule_oos_avg_return_60d_pct=round(rule_return, 2),
        brier_score=round(min(1.0, max(0.0, brier)), 4),
    )
    guardrail_failures: list[str] = []
    if not meets_rule:
        guardrail_failures.append("ML OOS 승률 또는 평균 수익률이 규칙 엔진 기준에 미달")
    if ml_selected_count < min_oos_selected:
        guardrail_failures.append(
            f"ML OOS 선택 표본 {ml_selected_count}건이 최소 {min_oos_selected}건 미만"
        )
    if brier > 0.25:
        guardrail_failures.append(f"Brier 점수 {brier:.4f}가 상한 0.25 초과")
    if not champion_metrics_ok:
        guardrail_failures.append(
            f"기존 Champion 대비 평균 수익률/Brier 기준 미달 "
            f"(Champion {champion_return:.2f}% / {champion_brier:.4f})"
        )
    promoted = not guardrail_failures
    if promoted:
        verdict = "PROMOTED"
        status = "ACTIVE"
        reason = "ML OOS 승률·평균 수익률이 규칙 엔진 이상이며 Champion 비교 가드레일을 통과했습니다."
    else:
        status = "ACTIVE" if champion else "SHADOW"
        verdict = "KEPT_CHAMPION" if champion else "REJECTED_GUARDRAIL"
        reason = "; ".join(guardrail_failures) + (
            "; 기존 모델을 유지합니다." if champion else "; Challenger 승격을 거부했습니다."
        )
    if live_only_mode:
        reason += " 실전 60D 표본 60건 이상으로 부트스트랩을 제외하고 실전 표본만 사용했습니다."

    final_artifact = champion
    if promoted or champion is None:
        final_fit = fit_logistic_regression(
            [_feature_row(entry.features) for entry in resolved],
            [_label(entry) for entry in resolved],
            [2.0 if (entry.market_date, entry.ticker) in actual_keys else 1.0 for entry in resolved],
            l2_reg=selected_l2_reg,
        )
        final_artifact = _make_artifact(
            final_fit,
            status=status,
            trained_at=now,
            train_samples=len(train_rows),
            oos_samples=len(oos_rows),
            hit_rate=ml_hit,
            avg_return=ml_return,
            brier=brier,
            decision_threshold=decision_threshold,
        )
        if promoted:
            temporary = active_path.with_name(f".{active_path.name}.tmp")
            temporary.write_text(final_artifact.model_dump_json(indent=2) + "\n", encoding="utf-8")
            temporary.replace(active_path)
        else:
            shadow_path = active_path.with_name("model_shadow.json")
            temporary = shadow_path.with_name(f".{shadow_path.name}.tmp")
            temporary.write_text(final_artifact.model_dump_json(indent=2) + "\n", encoding="utf-8")
            temporary.replace(shadow_path)

    return MLSnapshot(
        schema_version="1.0.0",
        meta={
            "generated_at": now,
            "market_date": current_snapshot.meta.market_date,
            "data_mode": current_snapshot.meta.data_mode,
            "model_status": status,
            "model_version": final_artifact.model_version if final_artifact else "ml-logreg-v1",
            "last_trained_at": final_artifact.trained_at if final_artifact else now,
            "promotion_verdict": verdict,
            "promotion_reason": reason,
        },
        ledger_stats=stats,
        validation=validation,
        feature_importances=_feature_importances(final_artifact) if final_artifact else [],
        predictions=_predictions(current_snapshot, final_artifact) if final_artifact else [],
    )

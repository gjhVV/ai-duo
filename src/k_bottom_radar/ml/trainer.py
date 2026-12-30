"""Pure NumPy L2 logistic regression and time-ordered promotion guardrails."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..ml_models import (
    FEATURE_LABELS,
    FEATURE_NAMES,
    CandidatePrediction,
    DecisionStump,
    FeatureImportance,
    LedgerEntry,
    MLFeatureVector,
    MLModelArtifact,
    MLSnapshot,
    MLValidationSummary,
    OOSPerformance,
    Regime,
    RegimeValidation,
)
from ..models import RadarSnapshot
from .ledger import candidate_features, compute_ledger_stats, mature_history


L2_REG_GRID = (0.5, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
DEFAULT_L2_REG = 1.0
REGIME_SCORES: dict[Regime, float] = {"BULL": 1.0, "NEUTRAL": 0.0, "BEAR": -1.0}
MIN_TRAIN_DATES = 4
MIN_OOS_DATES = 2
ROUND_TRIP_COST_PCT = 0.45  # 35 bps fees plus 5 bps slippage per side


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


@dataclass(frozen=True)
class StumpEnsembleFit:
    """Residual correction model using deterministic one-level trees."""

    stumps: tuple[DecisionStump, ...]

    def predict_proba(self, fit: LogisticFit, values: Sequence[Sequence[float | None]]) -> np.ndarray:
        base = fit.predict_proba(values)
        if not self.stumps:
            return base
        transformed = fit.transform(values)
        correction = np.zeros(len(base), dtype=float)
        for stump in self.stumps:
            column = transformed[:, stump.feature_index]
            correction += stump.weight * np.where(
                column <= stump.threshold, stump.left_value, stump.right_value
            )
        return np.clip(base + correction, 1e-6, 1.0 - 1e-6)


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

    # Masked replay fundamentals may be missing across an entire fold.
    present = ~np.isnan(matrix).all(axis=0)
    medians = np.zeros(matrix.shape[1])
    medians[present] = np.nanmedian(matrix[:, present], axis=0)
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
    entries: Sequence[LedgerEntry], train_fraction: float = 0.7, *, purge_days: int | None = None
) -> tuple[list[LedgerEntry], list[LedgerEntry]]:
    """Purge outcomes unavailable before the first session of each holdout.

    ``purge_days`` replaces the actual outcome date with a fixed calendar gap
    after the signal date; zero gives a plain chronological split.
    """
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between zero and one")
    ordered = sorted(
        (r for r in entries if r.evaluated_60d_at is not None
         and r.market_date < r.evaluated_60d_at and r.return_60d_pct is not None),
        key=lambda entry: (entry.market_date, entry.ticker),
    )
    days = sorted({entry.market_date for entry in ordered})
    if len(days) < 2:
        return ordered, []
    split_at = min(max(int(math.floor(len(days) * train_fraction)), 1), len(days) - 1)
    cutoff = days[split_at]
    return (
        [
            entry for entry in ordered
            if (
                entry.evaluated_60d_at if purge_days is None
                else entry.market_date + timedelta(days=purge_days)
            ) < cutoff
        ],
        [entry for entry in ordered if entry.market_date >= cutoff],
    )


def _inner_split(
    train_rows: Sequence[LedgerEntry],
) -> tuple[list[LedgerEntry], list[LedgerEntry]]:
    """Split train rows for tuning only, dropping the purge if it empties a side.

    Unpurged inner scores may be optimistic; promotion relies on the outer holdout.
    """
    inner_train, inner_val = split_walk_forward(train_rows, train_fraction=0.75)
    if not inner_train or not inner_val:
        return split_walk_forward(train_rows, train_fraction=0.75, purge_days=0)
    return inner_train, inner_val


def _split_mature_history(
    live: Sequence[LedgerEntry],
    bootstrap: Sequence[LedgerEntry],
    *,
    as_of: date,
    min_live_only_samples: int,
    min_train_samples: int = 30,
    min_oos_samples: int = 10,
    train_fraction: float = 0.70,
) -> tuple[list[LedgerEntry], list[LedgerEntry], set[tuple[date, str]], bool, int]:
    """Switch to live-only training once its purged split has enough signal dates."""
    rows, actual_keys, live_only = mature_history(
        live, bootstrap, as_of=as_of, min_live_only_samples=min_live_only_samples,
    )
    train, holdout = split_walk_forward(rows, train_fraction=train_fraction)
    if live_only and bootstrap and (
        len(train) < min_train_samples
        or len(holdout) < min_oos_samples
        or len({row.market_date for row in train}) < MIN_TRAIN_DATES
        or len({row.market_date for row in holdout}) < MIN_OOS_DATES
    ):
        combined, _, _ = mature_history(live, bootstrap, as_of=as_of)
        if len(combined) > len(rows):
            rows, live_only = combined, False
            train, holdout = split_walk_forward(rows, train_fraction=train_fraction)
    purged = len(rows) - len(train) - len(holdout)
    return train, holdout, actual_keys, live_only, purged


def _feature_row(
    features: MLFeatureVector, feature_names: Sequence[str] = FEATURE_NAMES
) -> list[float | None]:
    payload = features.model_dump()
    return [payload.get(name) for name in feature_names]


def _label(entry: LedgerEntry) -> int:
    if entry.benchmark_return_60d_pct is not None and entry.return_60d_pct is not None:
        return int(entry.return_60d_pct > entry.benchmark_return_60d_pct)
    return int(
        entry.hit_tp1_60d is True
        or (entry.return_60d_pct is not None and entry.return_60d_pct >= 10.0)
    )


def _labels(entries: Sequence[LedgerEntry]) -> list[int]:
    """Build Alpha labels, using same-date median returns for legacy rows."""
    by_day: dict[object, list[float]] = {}
    for entry in entries:
        if entry.return_60d_pct is not None:
            by_day.setdefault(entry.market_date, []).append(float(entry.return_60d_pct))
    medians = {
        day: float(np.median(values))
        for day, values in by_day.items()
        if len(values) >= 20
    }
    labels: list[int] = []
    for entry in entries:
        if entry.benchmark_return_60d_pct is not None and entry.return_60d_pct is not None:
            labels.append(int(entry.return_60d_pct > entry.benchmark_return_60d_pct))
        elif entry.market_date in medians and entry.return_60d_pct is not None:
            labels.append(int(entry.return_60d_pct > medians[entry.market_date]))
        else:
            labels.append(_label(entry))
    return labels


def _date_balanced_sample_weights(
    rows: Sequence[LedgerEntry], actual_keys: set[tuple[object, str]],
) -> list[float]:
    """Give each market date equal total mass while retaining live's 2x weight."""
    raw = [2.0 if (entry.market_date, entry.ticker) in actual_keys else 1.0 for entry in rows]
    totals: dict[object, float] = {}
    for entry, weight in zip(rows, raw):
        totals[entry.market_date] = totals.get(entry.market_date, 0.0) + weight
    return [weight / totals[entry.market_date] for entry, weight in zip(rows, raw)]


def _hgb_matrix(rows: Sequence[LedgerEntry]) -> np.ndarray:
    return np.asarray(
        [
            [np.nan if value is None else float(value) for value in _feature_row(row.features)]
            for row in rows
        ],
        dtype=float,
    )


def _fit_hgb_model(
    rows: Sequence[LedgerEntry], sample_weights: Sequence[float] | None = None
) -> Any | None:
    labels = np.asarray(_labels(rows), dtype=int)
    if not rows or len(np.unique(labels)) < 2:
        return None
    from sklearn.ensemble import HistGradientBoostingClassifier

    model = HistGradientBoostingClassifier(
        max_depth=3,
        min_samples_leaf=30,
        l2_regularization=10.0,
        max_iter=80,
        random_state=42,
    )
    model.fit(_hgb_matrix(rows), labels, sample_weight=sample_weights)
    return model


def _hgb_probabilities(model: Any, rows: Sequence[LedgerEntry]) -> np.ndarray:
    matrix = _hgb_matrix(rows)
    probabilities = model.predict_proba(matrix)
    positive_index = int(np.flatnonzero(np.asarray(model.classes_) == 1)[0])
    return np.asarray(probabilities[:, positive_index], dtype=float)


def _serialize_hgb_model(model: Any) -> dict[str, Any]:
    trees: list[list[list[dict[str, Any]]]] = []
    for stage in model._predictors:
        serialized_stage: list[list[dict[str, Any]]] = []
        for predictor in stage:
            serialized_stage.append([
                {
                    "value": float(node["value"]),
                    "feature_idx": int(node["feature_idx"]),
                    "num_threshold": float(node["num_threshold"]),
                    "missing_go_to_left": bool(node["missing_go_to_left"]),
                    "left": int(node["left"]),
                    "right": int(node["right"]),
                    "is_leaf": bool(node["is_leaf"]),
                }
                for node in predictor.nodes
            ])
        trees.append(serialized_stage)
    return {
        "baseline_prediction": float(model._baseline_prediction[0, 0]),
        "trees": trees,
    }


def _serialized_hgb_probabilities(
    payload: dict[str, Any], values: Sequence[Sequence[float | None]]
) -> np.ndarray:
    matrix = _to_matrix(values)
    baseline = float(payload["baseline_prediction"])
    output = np.empty(matrix.shape[0], dtype=float)
    for row_index, row in enumerate(matrix):
        raw_score = baseline
        for stage in payload["trees"]:
            for nodes in stage:
                node_index = 0
                while not bool(nodes[node_index]["is_leaf"]):
                    node = nodes[node_index]
                    feature_value = row[int(node["feature_idx"])]
                    if np.isnan(feature_value):
                        go_left = bool(node["missing_go_to_left"])
                    else:
                        go_left = feature_value <= float(node["num_threshold"])
                    node_index = int(node["left"] if go_left else node["right"])
                raw_score += float(nodes[node_index]["value"])
        raw_score = min(35.0, max(-35.0, raw_score))
        output[row_index] = 1.0 / (1.0 + math.exp(-raw_score))
    return output


def _select_hgb_inner(
    train_rows: Sequence[LedgerEntry], actual_keys: set[tuple[object, str]]
) -> tuple[float, float, np.ndarray, list[LedgerEntry]] | None:
    inner_train, validation = _inner_split(train_rows)
    if not inner_train or len(validation) < 4 or len(set(_labels(validation))) < 2:
        return None
    try:
        model = _fit_hgb_model(
            inner_train,
            _date_balanced_sample_weights(inner_train, actual_keys),
        )
        if model is None:
            return None
        raw = _hgb_probabilities(model, validation)
        labels = np.asarray(_labels(validation), dtype=float)
        slope, intercept = fit_platt_calibration(raw, labels)
        calibrated = _calibrate_probabilities(raw, slope, intercept)
        if (
            float(np.mean((calibrated - labels) ** 2))
            >= float(np.mean((raw - labels) ** 2)) - 1e-12
        ):
            return 1.0, 0.0, raw, validation
        return slope, intercept, calibrated, validation
    except Exception:
        return None


def _binary_log_loss(labels: Sequence[int], probabilities: np.ndarray) -> float:
    target = np.asarray(labels, dtype=float)
    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1.0 - 1e-12)
    return float(-np.mean(target * np.log(clipped) + (1.0 - target) * np.log(1.0 - clipped)))


def compute_roc_auc(labels: Sequence[int | bool], scores: Sequence[float]) -> float | None:
    """Compute ROC-AUC with average ranks for score ties (Mann-Whitney U)."""
    raw_target = np.asarray(labels)
    values = np.asarray(scores, dtype=float)
    if raw_target.ndim != 1 or values.ndim != 1 or raw_target.shape != values.shape:
        raise ValueError("labels and scores must be one-dimensional arrays of equal length")
    if not np.isin(raw_target, (0, 1, False, True)).all() or not np.isfinite(values).all():
        raise ValueError("ROC-AUC requires binary labels and finite scores")
    target = raw_target.astype(int)
    positives = int(np.count_nonzero(target == 1))
    negatives = int(np.count_nonzero(target == 0))
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(values, kind="mergesort")
    sorted_scores = values[order]
    average_ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        rank = ((start + 1) + end) / 2.0
        average_ranks[order[start:end]] = rank
        start = end
    positive_rank_sum = float(average_ranks[target == 1].sum())
    auc = (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)
    return round(float(auc), 12)


def fit_residual_stumps(
    fit: LogisticFit,
    values: Sequence[Sequence[float | None]],
    labels: Sequence[int | bool],
    *,
    max_stumps: int = 12,
    learning_rate: float = 0.25,
) -> StumpEnsembleFit:
    """Fit shallow, deterministic residual stumps on the supplied training rows."""
    if max_stumps < 0 or not 0 < learning_rate <= 1:
        raise ValueError("max_stumps must be non-negative and learning_rate in (0, 1]")
    matrix = fit.transform(values)
    target = np.asarray(labels, dtype=float)
    if target.shape != (matrix.shape[0],) or not np.isin(target, (0.0, 1.0)).all():
        raise ValueError("labels must be a binary vector matching features")
    working = fit.predict_proba(values)
    stumps: list[DecisionStump] = []
    quantiles = (0.2, 0.4, 0.6, 0.8)
    for _ in range(max_stumps):
        residual = target - working
        baseline_loss = float(np.dot(residual, residual))
        best: tuple[float, int, float, float, float] | None = None
        for feature_index in range(matrix.shape[1]):
            column = matrix[:, feature_index]
            thresholds = np.unique(np.quantile(column, quantiles))
            for threshold in thresholds:
                left = column <= threshold
                if not left.any() or left.all():
                    continue
                left_value = float(residual[left].mean())
                right_value = float(residual[~left].mean())
                correction = np.where(left, left_value, right_value)
                loss = float(np.dot(residual - learning_rate * correction,
                                    residual - learning_rate * correction))
                candidate = (loss, feature_index, float(threshold), left_value, right_value)
                if best is None or candidate < best:
                    best = candidate
        if best is None or best[0] >= baseline_loss - 1e-12:
            break
        _, feature_index, threshold, left_value, right_value = best
        stump = DecisionStump(
            feature_index=feature_index,
            threshold=threshold,
            left_value=left_value,
            right_value=right_value,
            weight=learning_rate,
        )
        stumps.append(stump)
        column = matrix[:, feature_index]
        working += learning_rate * np.where(
            column <= threshold, left_value, right_value
        )
        working = np.clip(working, 1e-6, 1.0 - 1e-6)
    return StumpEnsembleFit(tuple(stumps))


def _blend_probabilities(
    fit: LogisticFit,
    ensemble: StumpEnsembleFit,
    values: Sequence[Sequence[float | None]],
    blend_weight: float,
) -> np.ndarray:
    logistic = fit.predict_proba(values)
    if blend_weight <= 0 or not ensemble.stumps:
        return logistic
    stump = ensemble.predict_proba(fit, values)
    return np.clip((1.0 - blend_weight) * logistic + blend_weight * stump,
                   1e-6, 1.0 - 1e-6)


def _calibrate_probabilities(
    probabilities: Sequence[float] | np.ndarray,
    slope: float,
    intercept: float,
) -> np.ndarray:
    values = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1.0 - 1e-6)
    logits = np.log(values / (1.0 - values))
    calibrated_logits = np.clip(float(slope) * logits + float(intercept), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-calibrated_logits))


def fit_platt_calibration(
    probabilities: Sequence[float] | np.ndarray,
    labels: Sequence[int | bool],
    *,
    max_iter: int = 120,
) -> tuple[float, float]:
    """Fit a positive-slope 1D Platt transform with small L2 regularization."""
    values = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1.0 - 1e-6)
    target = np.asarray(labels, dtype=float)
    if (
        values.ndim != 1 or target.shape != values.shape or len(values) < 4
        or len(set(target.tolist())) < 2 or not np.isfinite(values).all()
        or not np.isin(target, (0.0, 1.0)).all()
    ):
        return 1.0, 0.0
    logits = np.log(values / (1.0 - values))
    center = float(logits.mean())
    design = np.column_stack((logits - center, np.ones(len(logits))))
    theta = np.asarray([1.0, 0.0], dtype=float)
    penalty = np.diag([1e-3, 1e-4])
    prior = np.asarray([1.0, 0.0], dtype=float)
    for _ in range(max_iter):
        linear = np.clip(design @ theta, -35.0, 35.0)
        fitted = 1.0 / (1.0 + np.exp(-linear))
        gradient = design.T @ (fitted - target) / len(target) + penalty @ (theta - prior)
        variance = np.maximum(fitted * (1.0 - fitted), 1e-8)
        hessian = (design.T * variance) @ design / len(target) + penalty
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            break
        next_theta = theta - step
        next_theta[0] = max(1e-5, next_theta[0])
        if np.max(np.abs(next_theta - theta)) < 1e-8:
            theta = next_theta
            break
        theta = next_theta
    if not np.isfinite(theta).all() or theta[0] <= 0:
        return 1.0, 0.0
    return float(theta[0]), float(theta[1] - theta[0] * center)


def select_platt_calibration(
    train_rows: Sequence[LedgerEntry],
    *,
    l2_reg: float,
    ensemble_blend_weight: float = 0.0,
) -> tuple[float, float, np.ndarray, list[LedgerEntry]]:
    """Fit calibration on the chronological inner validation rows only."""
    inner_train, validation = _inner_split(train_rows)
    if len(validation) < 4 or len(set(_labels(inner_train))) < 2:
        return 1.0, 0.0, np.asarray([], dtype=float), validation
    train_values = [_feature_row(row.features) for row in inner_train]
    train_labels = _labels(inner_train)
    validation_values = [_feature_row(row.features) for row in validation]
    validation_labels = _labels(validation)
    fit = fit_logistic_regression(train_values, train_labels, l2_reg=l2_reg)
    ensemble = fit_residual_stumps(fit, train_values, train_labels)
    raw = _blend_probabilities(fit, ensemble, validation_values, ensemble_blend_weight)
    slope, intercept = fit_platt_calibration(raw, validation_labels)
    calibrated = _calibrate_probabilities(raw, slope, intercept)
    target = np.asarray(validation_labels, dtype=float)
    if float(np.mean((calibrated - target) ** 2)) >= float(np.mean((raw - target) ** 2)) - 1e-12:
        return 1.0, 0.0, raw, validation
    return slope, intercept, calibrated, validation


def _inner_decision_threshold(
    probabilities: Sequence[float] | np.ndarray,
    validation_rows: Sequence[LedgerEntry],
    *,
    fallback: float,
) -> float:
    """Select the strongest inner-validation cutoff while retaining 15% rows."""
    values = np.asarray(probabilities, dtype=float)
    if len(values) < 10 or len(values) != len(validation_rows) or not np.isfinite(values).all():
        return min(0.70, max(0.20, fallback))
    labels = np.asarray(_labels(validation_rows), dtype=float)
    returns = np.asarray([float(row.return_60d_pct or 0.0) for row in validation_rows], dtype=float)
    candidates = {0.20, 0.35, 0.50, 0.60, 0.70}
    candidates.update(float(np.quantile(values, q)) for q in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80))
    best: tuple[float, float, float] | None = None
    selected_threshold = min(0.70, max(0.20, fallback))
    for candidate in candidates:
        threshold = min(0.70, max(0.20, candidate))
        selected = values >= threshold
        if selected.mean() < 0.15:
            continue
        metric = (float(returns[selected].mean()), float(labels[selected].mean()), threshold)
        if best is None or metric > best:
            best = metric
            selected_threshold = threshold
    return selected_threshold


def select_ensemble_blend_weight(
    train_rows: Sequence[LedgerEntry],
    *,
    l2_reg: float,
    candidates: Sequence[float] = (0.0, 0.2, 0.35),
) -> float:
    """Select stump blend weight from a chronological split within train rows."""
    inner_train, validation = _inner_split(train_rows)
    if not inner_train or not validation:
        return 0.0
    train_values = [_feature_row(entry.features) for entry in inner_train]
    train_labels = _labels(inner_train)
    validation_values = [_feature_row(entry.features) for entry in validation]
    validation_labels = _labels(validation)
    fit = fit_logistic_regression(train_values, train_labels, l2_reg=l2_reg)
    ensemble = fit_residual_stumps(fit, train_values, train_labels)
    baseline = fit.predict_proba(validation_values)
    baseline_metric = (
        float(np.mean((baseline - np.asarray(validation_labels, dtype=float)) ** 2)),
        _binary_log_loss(validation_labels, baseline),
    )
    best_metric = baseline_metric
    best_weight = 0.0
    for weight in candidates:
        alpha = float(weight)
        if alpha <= 0 or alpha > 1:
            continue
        probabilities = _blend_probabilities(fit, ensemble, validation_values, alpha)
        metric = (
            float(np.mean((probabilities - np.asarray(validation_labels, dtype=float)) ** 2)),
            _binary_log_loss(validation_labels, probabilities),
        )
        if metric < best_metric:
            best_metric = metric
            best_weight = alpha
    return best_weight


def select_best_l2_reg(
    train_rows: Sequence[LedgerEntry],
    *,
    candidates: Sequence[float] = L2_REG_GRID,
    default: float = DEFAULT_L2_REG,
) -> float:
    """Choose L2 from a chronological validation split inside training rows only."""
    inner_train, validation = _inner_split(train_rows)
    validation_labels = _labels(validation)
    if (
        not inner_train
        or not validation
        or len(set(validation_labels)) < 2
        or len(set(_labels(inner_train))) < 2
    ):
        return default

    train_values = [_feature_row(entry.features) for entry in inner_train]
    train_labels = _labels(inner_train)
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
    last_training_outcome: date,
    train_samples: int,
    oos_samples: int,
    hit_rate: float,
    avg_return: float,
    brier: float,
    decision_threshold: float,
    calibration_slope: float = 1.0,
    calibration_intercept: float = 0.0,
    oos_auc: float | None = None,
    ensemble_blend_weight: float = 0.0,
    stumps: Sequence[DecisionStump] = (),
    model_version: str = "ml-alpha-v4",
    hgb_model: dict[str, Any] | None = None,
) -> MLModelArtifact:
    return MLModelArtifact(
        model_version=model_version,
        model_status=status,
        feature_names=list(FEATURE_NAMES),
        imputation_medians=fit.medians.tolist(),
        feature_means=fit.means.tolist(),
        feature_scales=fit.scales.tolist(),
        weights=fit.weights.tolist(),
        intercept=fit.intercept,
        l2_reg=fit.l2_reg,
        trained_at=trained_at,
        last_training_outcome=last_training_outcome,
        train_samples=train_samples,
        oos_samples=oos_samples,
        oos_hit_rate_60d_pct=hit_rate,
        oos_avg_return_60d_pct=avg_return,
        brier_score=brier,
        decision_threshold=decision_threshold,
        calibration_slope=calibration_slope,
        calibration_intercept=calibration_intercept,
        oos_auc=oos_auc,
        ensemble_blend_weight=ensemble_blend_weight,
        stumps=list(stumps),
        hgb_model=hgb_model,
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


def _artifact_probabilities(
    artifact: MLModelArtifact, feature_vectors: Sequence[MLFeatureVector]
) -> np.ndarray:
    fit = _fit_from_artifact(artifact)
    values = [_feature_row(features, artifact.feature_names) for features in feature_vectors]
    if artifact.model_version == "ml-hgb-v5" and artifact.hgb_model is not None:
        probabilities = _serialized_hgb_probabilities(artifact.hgb_model, values)
    else:
        ensemble = StumpEnsembleFit(tuple(artifact.stumps))
        probabilities = _blend_probabilities(fit, ensemble, values, artifact.ensemble_blend_weight)
    return _calibrate_probabilities(
        probabilities, artifact.calibration_slope, artifact.calibration_intercept
    )


def _metric_summary(
    entries: Sequence[LedgerEntry],
    probabilities: np.ndarray,
    *,
    threshold: float = 0.5,
) -> tuple[float, float, float, float, float]:
    labels = np.asarray(_labels(entries), dtype=float)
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


def _oos_performance(
    entries: Sequence[LedgerEntry], probabilities: np.ndarray, threshold: float,
) -> tuple[OOSPerformance, dict[str, OOSPerformance]]:
    # Build legacy same-day labels once, before dividing into regime groups.
    labels = np.asarray(_labels(entries))
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(entries):
        regime = {1: "BULL", 0: "NEUTRAL", -1: "BEAR"}.get(row.features.market_regime_score, "UNKNOWN")
        groups.setdefault(regime, []).append(i)

    def summarize(indices: list[int]) -> OOSPerformance:
        selected = [entries[i] for i in indices if probabilities[i] >= threshold]
        net = [r.return_60d_pct - ROUND_TRIP_COST_PCT for r in selected]
        alpha = [value - r.benchmark_return_60d_pct for r, value in zip(selected, net)
                 if r.benchmark_return_60d_pct is not None]
        return OOSPerformance(
            samples=len(indices), selected=len(selected), benchmark_pairs=len(alpha),
            selected_dates=len({row.market_date for row in selected}),
            avg_net_return_pct=float(np.mean(net)) if net else None,
            avg_net_alpha_pct=float(np.mean(alpha)) if alpha else None,
            brier_score=float(np.mean((probabilities[indices] - labels[indices]) ** 2)),
        )

    return summarize(list(range(len(entries)))), {k: summarize(v) for k, v in groups.items()}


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
    if not candidates:
        return []
    regime_score = REGIME_SCORES.get(snapshot.meta.market_regime)
    feature_vectors = [
        candidate_features(candidate, market_regime_score=regime_score)
        for candidate in candidates
    ]
    rows = [_feature_row(features, artifact.feature_names) for features in feature_vectors]
    probabilities = _artifact_probabilities(artifact, feature_vectors)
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
            drivers.append(f"{FEATURE_LABELS[artifact.feature_names[index]]}({sign})")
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
    compatible_feature_sets = (
        list(FEATURE_NAMES[:14]),
        list(FEATURE_NAMES[:16]),
        list(FEATURE_NAMES),
    )
    if artifact.feature_names not in compatible_feature_sets:
        return None
    return artifact


def _evaluate_challenger(
    train_rows: Sequence[LedgerEntry],
    oos_rows: Sequence[LedgerEntry],
    actual_keys: set[tuple[date, str]],
    *,
    now: datetime,
    l2_reg: float | None,
    champion: MLModelArtifact | None,
    min_oos_selected: int,
    purged: int = 0,
) -> tuple[MLModelArtifact, MLValidationSummary, list[str]]:
    """Fit on outcomes known before the holdout and apply the promotion gates."""
    cutoff = oos_rows[0].market_date
    inner_train, inner_val = _inner_split(train_rows)
    selected_l2_reg = (
        float(l2_reg) if l2_reg is not None else select_best_l2_reg(train_rows)
    )
    blend_weight = select_ensemble_blend_weight(train_rows, l2_reg=selected_l2_reg)
    fit = fit_logistic_regression(
        [_feature_row(entry.features) for entry in train_rows],
        _labels(train_rows),
        _date_balanced_sample_weights(train_rows, actual_keys),
        l2_reg=selected_l2_reg,
    )
    train_values = [_feature_row(entry.features) for entry in train_rows]
    train_labels = _labels(train_rows)
    ensemble = fit_residual_stumps(fit, train_values, train_labels)
    train_probabilities = _blend_probabilities(fit, ensemble, train_values, blend_weight)
    calibration_slope, calibration_intercept, inner_probabilities, inner_rows = (
        select_platt_calibration(
            train_rows,
            l2_reg=selected_l2_reg,
            ensemble_blend_weight=blend_weight,
        )
    )
    model_version = "ml-alpha-v4"
    hgb_fit = None
    alpha_inner_labels = np.asarray(_labels(inner_rows), dtype=float)
    alpha_inner_brier = (
        float(np.mean((inner_probabilities - alpha_inner_labels) ** 2))
        if len(inner_probabilities) == len(alpha_inner_labels) and len(alpha_inner_labels)
        else float("inf")
    )
    hgb_candidate = _select_hgb_inner(train_rows, actual_keys)
    if hgb_candidate is not None:
        hgb_slope, hgb_intercept, hgb_inner_probabilities, hgb_inner_rows = hgb_candidate
        hgb_labels = np.asarray(_labels(hgb_inner_rows), dtype=float)
        hgb_brier = float(np.mean((hgb_inner_probabilities - hgb_labels) ** 2))
        if hgb_brier < alpha_inner_brier - 1e-12:
            try:
                hgb_fit = _fit_hgb_model(
                    train_rows,
                    _date_balanced_sample_weights(train_rows, actual_keys),
                )
            except Exception:
                hgb_fit = None
            if hgb_fit is not None:
                model_version = "ml-hgb-v5"
                blend_weight = 0.0
                calibration_slope, calibration_intercept = hgb_slope, hgb_intercept
                inner_probabilities, inner_rows = hgb_inner_probabilities, hgb_inner_rows
                train_probabilities = _hgb_probabilities(hgb_fit, train_rows)
    calibrated_train_probabilities = _calibrate_probabilities(
        train_probabilities, calibration_slope, calibration_intercept
    )
    fallback_threshold = _decision_threshold(calibrated_train_probabilities)
    decision_threshold = _inner_decision_threshold(
        inner_probabilities,
        inner_rows,
        fallback=fallback_threshold,
    )
    oos_values = [_feature_row(entry.features) for entry in oos_rows]
    challenger_raw_probabilities = (
        _hgb_probabilities(hgb_fit, oos_rows)
        if hgb_fit is not None
        else _blend_probabilities(fit, ensemble, oos_values, blend_weight)
    )
    challenger_probabilities = _calibrate_probabilities(
        challenger_raw_probabilities, calibration_slope, calibration_intercept
    )
    oos_auc = compute_roc_auc(_labels(oos_rows), challenger_probabilities)
    ml_hit, rule_hit, ml_return, rule_return, brier = _metric_summary(
        oos_rows, challenger_probabilities, threshold=decision_threshold
    )
    meets_rule = ml_hit >= rule_hit and ml_return >= rule_return
    ml_selected_count = int(np.count_nonzero(challenger_probabilities >= decision_threshold))

    champion_metrics_ok = True
    champion_return = champion_brier = 0.0
    if champion:
        champ_probabilities = _artifact_probabilities(
            champion, [entry.features for entry in oos_rows]
        )
        _, _, champion_return, _, champion_brier = _metric_summary(
            oos_rows,
            champ_probabilities,
            threshold=champion.decision_threshold,
        )
        champion_metrics_ok = ml_return >= champion_return and brier <= champion_brier

    overall, by_regime = _oos_performance(oos_rows, challenger_probabilities, decision_threshold)
    validation = MLValidationSummary(
        validation_start=cutoff, purged_samples=purged,
        inner_train_samples=len(inner_train), inner_validation_samples=len(inner_val),
        round_trip_cost_pct=ROUND_TRIP_COST_PCT, oos_performance=overall, by_regime=by_regime,
        train_samples=len(train_rows),
        oos_samples=len(oos_rows),
        ml_oos_hit_rate_60d_pct=round(ml_hit, 1),
        rule_oos_hit_rate_60d_pct=round(rule_hit, 1),
        ml_oos_avg_return_60d_pct=round(ml_return, 2),
        rule_oos_avg_return_60d_pct=round(rule_return, 2),
        brier_score=round(min(1.0, max(0.0, brier)), 4),
        oos_auc=oos_auc,
        ensemble_blend_weight=blend_weight,
    )
    guardrail_failures: list[str] = []
    if overall.avg_net_alpha_pct is not None and overall.avg_net_alpha_pct <= 0:
        guardrail_failures.append("거래비용 차감 후 KOSPI 대비 초과수익률이 0 이하")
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
    # Persist exactly the model evaluated above, keeping the holdout unseen.
    hgb_payload = _serialize_hgb_model(hgb_fit) if hgb_fit is not None else None
    artifact = _make_artifact(
        fit,
        last_training_outcome=max(row.evaluated_60d_at for row in train_rows),
        status="SHADOW" if guardrail_failures else "ACTIVE",
        trained_at=now,
        train_samples=len(train_rows),
        oos_samples=len(oos_rows),
        hit_rate=ml_hit,
        avg_return=ml_return,
        brier=brier,
        decision_threshold=decision_threshold,
        calibration_slope=calibration_slope,
        calibration_intercept=calibration_intercept,
        oos_auc=oos_auc,
        ensemble_blend_weight=(blend_weight if ensemble.stumps else 0.0)
        if model_version == "ml-alpha-v4" else 0.0,
        stumps=ensemble.stumps if model_version == "ml-alpha-v4" else (),
        model_version=model_version,
        hgb_model=hgb_payload,
    )
    return artifact, validation, guardrail_failures


RegimeFold = tuple[list[LedgerEntry], list[LedgerEntry], RegimeValidation]


def _regime_folds(
    train: Sequence[LedgerEntry], holdout: Sequence[LedgerEntry],
) -> dict[Regime, RegimeFold]:
    # Split once globally. Each specialist must use the same as-of cutoff and
    # compare against the global model on identical rows with KOSPI outcomes.
    def matched(rows: Sequence[LedgerEntry], score: float) -> list[LedgerEntry]:
        return [row for row in rows if row.features.market_regime_score == score
                and row.benchmark_return_60d_pct is not None]

    folds = {}
    for regime, score in REGIME_SCORES.items():
        training = matched(train, score)
        validation = matched(holdout, score)
        summary = RegimeValidation(
            train_samples=len(training), train_dates=len({r.market_date for r in training}),
            oos_samples=len(validation), oos_dates=len({r.market_date for r in validation}),
            verdict="INSUFFICIENT_DATA", reason="통합 모델의 학습·검증 표본 부족",
        )
        folds[regime] = training, validation, summary
    return folds


def _train_specialists(
    folds: dict[Regime, RegimeFold],
    actual_keys: set[tuple[date, str]],
    global_model: MLModelArtifact,
    *,
    champion: MLModelArtifact | None,
    min_train: int,
    min_oos: int,
    min_selected: int,
    l2_reg: float | None,
) -> dict[Regime, MLModelArtifact]:
    accepted = {}
    for regime, (train, holdout, report) in folds.items():
        if (
            len(train) < min_train or len(holdout) < min_oos
            or report.train_dates < MIN_TRAIN_DATES or report.oos_dates < MIN_OOS_DATES
        ):
            report.reason = (f"학습 {min_train}건·{MIN_TRAIN_DATES}일, "
                             f"검증 {min_oos}건·{MIN_OOS_DATES}일 이상 필요")
            continue
        if len(set(_labels(train))) < 2 or len(set(_labels(holdout))) < 2:
            report.reason = "학습·검증에 각각 KOSPI 초과 및 미달 사례 필요"
            continue
        previous = champion.specialists.get(regime, champion) if champion else None
        specialist, metrics, failures = _evaluate_challenger(
            train, holdout, actual_keys, now=global_model.trained_at, l2_reg=l2_reg,
            champion=previous, min_oos_selected=min_selected,
        )
        baseline = _artifact_probabilities(global_model, [r.features for r in holdout])
        reference, _ = _oos_performance(holdout, baseline, global_model.decision_threshold)
        result = metrics.oos_performance
        report.performance = result
        report.global_performance = reference
        if result.selected_dates < MIN_OOS_DATES:
            failures.append("선택 종목이 2개 이상 검증일에 분산되지 않음")
        if result.brier_score >= reference.brier_score - 1e-12:
            failures.append("통합 모델 대비 Brier 개선 없음")
        if (reference.avg_net_alpha_pct is not None and
                (result.avg_net_alpha_pct is None or result.avg_net_alpha_pct < reference.avg_net_alpha_pct)):
            failures.append("통합 모델 대비 순초과수익률 미달")
        if global_model.model_status != "ACTIVE":
            failures.append("통합 모델 승격 보류")
        if failures:
            report.verdict = "SHADOW"
            report.reason = " · ".join(failures)
        else:
            report.verdict = "ACTIVE"
            report.reason = "동일 검증 표본에서 통합 모델 대비 Brier 개선 및 순초과수익률 기준 충족"
            accepted[regime] = specialist
    return accepted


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
    train_rows, oos_rows, actual_keys, live_only_mode, purged = _split_mature_history(
        entries, bootstrap_entries, as_of=current_snapshot.meta.market_date,
        min_live_only_samples=min_live_only_samples, min_train_samples=min_train_samples,
        min_oos_samples=min_oos_samples,
    )
    cutoff = oos_rows[0].market_date if oos_rows else current_snapshot.meta.market_date
    # Old artifacts were refit on holdout labels and cannot serve as OOS controls.
    if champion and (champion.last_training_outcome is None or champion.last_training_outcome >= cutoff):
        champion = None
    stats = compute_ledger_stats(list(entries))
    folds = _regime_folds(train_rows, oos_rows)
    reports = {name: fold[2] for name, fold in folds.items()}

    if len(train_rows) < min_train_samples or len(oos_rows) < min_oos_samples:
        reason = (
            f"워크포워드 최소 표본 미달: 학습 {len(train_rows)}/{min_train_samples}, "
            f"검증 {len(oos_rows)}/{min_oos_samples}건입니다."
        )
        validation = MLValidationSummary(
            train_samples=len(train_rows), oos_samples=len(oos_rows),
            purged_samples=purged, validation_start=cutoff if oos_rows else None, specialists=reports,
            ml_oos_hit_rate_60d_pct=0, rule_oos_hit_rate_60d_pct=0,
            ml_oos_avg_return_60d_pct=0, rule_oos_avg_return_60d_pct=0, brier_score=0.25,
        )
        return MLSnapshot(
            schema_version="1.0.0",
            meta={
                "generated_at": now, "market_date": current_snapshot.meta.market_date,
                "data_mode": current_snapshot.meta.data_mode,
                "model_status": "ACTIVE" if champion else "SHADOW",
                "model_version": champion.model_version if champion else "ml-alpha-v4",
                "last_trained_at": champion.trained_at if champion else None,
                "last_training_outcome": champion.last_training_outcome if champion else None,
                "promotion_verdict": "INSUFFICIENT_DATA",
                "promotion_reason": reason,
            },
            ledger_stats=stats,
            validation=validation,
            feature_importances=_feature_importances(champion) if champion else [],
            predictions=_predictions(current_snapshot, champion) if champion else [],
        )

    challenger, validation, guardrail_failures = _evaluate_challenger(
        train_rows, oos_rows, actual_keys, now=now, l2_reg=l2_reg, champion=champion,
        min_oos_selected=min_oos_selected, purged=purged,
    )
    challenger.specialists = _train_specialists(
        folds, actual_keys, challenger, champion=champion, min_train=min_train_samples,
        min_oos=min_oos_samples, min_selected=min_oos_selected, l2_reg=l2_reg,
    )
    validation.specialists = reports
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
    if not validation.inner_train_samples or not validation.inner_validation_samples:
        reason += " 내부 검증 표본 부족으로 자동 튜닝을 생략했습니다."
    if live_only_mode:
        reason += " 실전 표본만 사용했습니다."
    elif len(actual_keys) >= min_live_only_samples:
        reason += " 실전 표본의 날짜별 분할이 충분해질 때까지 부트스트랩을 함께 사용합니다."

    final_artifact = champion
    if promoted or champion is None:
        final_artifact = challenger
        destination = active_path if promoted else active_path.with_name("model_shadow.json")
        temporary = destination.with_name(f".{destination.name}.tmp")
        temporary.write_text(final_artifact.model_dump_json(indent=2) + "\n", encoding="utf-8")
        temporary.replace(destination)

    # Use a specialist only when this run has verified support for its regime.
    scope = current_snapshot.meta.market_regime
    specialist = challenger.specialists.get(scope)
    predictor = specialist or final_artifact
    return MLSnapshot(
        schema_version="1.0.0",
        meta={
            "generated_at": now,
            "market_date": current_snapshot.meta.market_date,
            "data_mode": current_snapshot.meta.data_mode,
            "model_status": status,
            "prediction_scope": scope if specialist else "GLOBAL",
            "model_version": predictor.model_version if predictor else "ml-alpha-v4",
            "last_trained_at": predictor.trained_at if predictor else now,
            "last_training_outcome": predictor.last_training_outcome if predictor else None,
            "promotion_verdict": verdict,
            "promotion_reason": reason,
        },
        ledger_stats=stats,
        validation=validation,
        feature_importances=_feature_importances(predictor) if predictor else [],
        predictions=_predictions(current_snapshot, predictor) if predictor else [],
    )

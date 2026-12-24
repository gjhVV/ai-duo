"""Network-free Phase 6 regime, relative-strength, and diversity regressions."""

from __future__ import annotations

from copy import deepcopy
from datetime import date, timedelta
import json
from pathlib import Path

from k_bottom_radar import cli
from k_bottom_radar.collectors.naver import WICS_UPJONG_NAMES
from k_bottom_radar.config import RadarConfig
from k_bottom_radar.ml.trainer import _load_active, _predictions
from k_bottom_radar.ml.ledger import append_snapshot_to_ledger, load_ledger
from k_bottom_radar.ml_models import FEATURE_NAMES, MLFeatureVector, MLModelArtifact
from k_bottom_radar.models import RadarSnapshot
from k_bottom_radar.pipeline import (
    _assign_sector_context,
    classify_market_regime,
    relative_strength_20d_pct,
)
from k_bottom_radar.screener.stage2_price import score_stage2


ROOT = Path(__file__).resolve().parents[1]


def _days(count: int) -> list[date]:
    result: list[date] = []
    current = date(2026, 1, 1)
    while len(result) < count:
        if current.weekday() < 5:
            result.append(current)
        current += timedelta(days=1)
    return result


def test_phase6_config_environment_defaults(monkeypatch) -> None:
    monkeypatch.setenv("RADAR_MAX_CANDIDATES_PER_SECTOR", "5")
    monkeypatch.setenv("RADAR_BEAR_REGIME_MIN_SCORE_DELTA", "7.5")
    config = RadarConfig.from_env()
    assert config.max_candidates_per_sector == 5
    assert config.bear_regime_min_score_delta == 7.5
    assert RadarConfig().max_candidates_per_sector == 3
    assert RadarConfig().bear_regime_min_score_delta == 5.0
    args = cli.build_parser().parse_args(["run", "--output", "snapshot.json"])
    assert args.max_per_sector == 5


def test_classify_market_regime_bull_bear_neutral_and_short_history() -> None:
    days = _days(70)
    bull = [{"date": day, "close": 100 + index} for index, day in enumerate(days)]
    bear = [{"date": day, "close": 200 - index} for index, day in enumerate(days)]
    neutral_closes = [100 + index for index in range(40)] + [130 - index * 0.25 for index in range(20)]
    neutral = [
        {"date": day, "close": close}
        for day, close in zip(days, neutral_closes)
    ]
    assert classify_market_regime(bull) == "BULL"
    assert classify_market_regime(bear) == "BEAR"
    assert classify_market_regime(neutral) == "NEUTRAL"
    assert classify_market_regime(bull[-40:]) == "NEUTRAL"


def test_relative_strength_uses_twenty_sessions_and_end_index_cutoff() -> None:
    days = _days(22)
    daily = [
        {"date": day, "close": 100 if index == 0 else 115 if index == 20 else 9999}
        for index, day in enumerate(days)
    ]
    benchmark = {
        "KOSPI": {
            day: (100.0 if index == 0 else 110.0 if index == 20 else 1.0)
            for index, day in enumerate(days)
        }
    }
    assert relative_strength_20d_pct(daily, benchmark, "KOSPI", end_index=20) == 5.0
    assert relative_strength_20d_pct(daily[:20], benchmark, "KOSPI") is None


def test_sector_leader_requires_cap_qualified_near_high_candidate() -> None:
    specs = [
        ("000001", 10_000, -35.0),
        ("000002", 8_000, -10.0),
        ("000003", 6_000, -5.0),
        ("000004", 2_000, -1.0),
        ("000005", 1_000, -4.0),
    ]
    entries = [
        {"stock": {
            "ticker": ticker, "name": ticker, "sector": "전자",
            "market_cap_eok": cap, "dist_from_52w_high_pct": high,
            "current_price": 100, "dist_from_52w_low_pct": 10,
            "week52_low": 50, "week52_high": 150,
        }}
        for ticker, cap, high in specs
    ]
    _assign_sector_context(entries)
    # The 1,000억 microcap is near a high but outside both the cap top 30%
    # and the 5,000억 threshold. Among qualified near-high names, 000002 wins.
    assert entries[-1]["stock"]["sector_context"]["leader_ticker"] == "000002"


def test_stage2_relative_strength_adds_trend_support_within_cap() -> None:
    weak_rs = score_stage2({
        "current_price": 100, "ma20": 90, "ma60": 110,
        "ma20_slope_positive": False, "above_ma60": False,
        "dist_from_52w_low_pct": 40, "dist_from_52w_high_pct": -40,
        "relative_strength_20d_pct": 1.0,
    })
    strong_rs = score_stage2({
        "current_price": 100, "ma20": 90, "ma60": 110,
        "ma20_slope_positive": False, "above_ma60": False,
        "dist_from_52w_low_pct": 40, "dist_from_52w_high_pct": -40,
        "relative_strength_20d_pct": 3.0,
    })
    assert weak_rs.details["trend_reversal"] == 5.0
    assert strong_rs.details["trend_reversal"] == 6.0
    assert strong_rs.maximum == 30.0
    assert "상대강도 강세" in " ".join(strong_rs.evidence)


def test_old_twelve_feature_rows_load_and_old_champion_is_ignored(tmp_path: Path) -> None:
    old_payload = {
        "dist_from_52w_low_pct": 10,
        "dist_from_52w_high_pct": -20,
        "volume_ratio_20d": 1,
        "smart_money_mcap_pct": 0.5,
        "twin_buy_days": 3,
        "divergence_detected": 0,
        "catchup_gap_pct": 4,
        "leader_dist_52w_high_pct": -10,
        "pbr": None,
        "roe_pct": None,
        "debt_ratio_pct": None,
        "op_margin_pct": None,
    }
    old_features = MLFeatureVector.model_validate(old_payload)
    assert old_features.relative_strength_20d_pct is None
    assert old_features.market_regime_score is None
    assert len(FEATURE_NAMES) == 20

    artifact = MLModelArtifact(
        model_version="old-12-feature",
        model_status="ACTIVE",
        feature_names=list(FEATURE_NAMES[:12]),
        imputation_medians=[0] * 12,
        feature_means=[0] * 12,
        feature_scales=[1] * 12,
        weights=[0] * 12,
        intercept=0,
        l2_reg=1,
        trained_at="2026-01-01T00:00:00+00:00",
        train_samples=40,
        oos_samples=12,
        oos_hit_rate_60d_pct=60,
        oos_avg_return_60d_pct=8,
        brier_score=0.2,
    )
    old_artifact_payload = artifact.model_dump()
    old_artifact_payload.pop("decision_threshold")
    assert MLModelArtifact.model_validate(old_artifact_payload).decision_threshold == 0.5
    path = tmp_path / "model_active.json"
    path.write_text(artifact.model_dump_json(), encoding="utf-8")
    assert _load_active(path) is None


def test_old_fourteen_feature_champion_still_loads_and_predicts(tmp_path: Path) -> None:
    artifact = MLModelArtifact(
        model_version="old-14-feature",
        model_status="ACTIVE",
        feature_names=list(FEATURE_NAMES[:14]),
        imputation_medians=[0] * 14,
        feature_means=[0] * 14,
        feature_scales=[1] * 14,
        weights=[0] * 14,
        intercept=0.25,
        l2_reg=1,
        trained_at="2026-01-01T00:00:00+00:00",
        train_samples=50,
        oos_samples=12,
        oos_hit_rate_60d_pct=60,
        oos_avg_return_60d_pct=8,
        brier_score=0.2,
    )
    path = tmp_path / "model_active.json"
    path.write_text(artifact.model_dump_json(), encoding="utf-8")

    active = _load_active(path)
    snapshot = RadarSnapshot.model_validate_json(
        (ROOT / "data/radar_snapshot.sample.json").read_text(encoding="utf-8")
    )

    assert active is not None
    assert active.ensemble_blend_weight == 0
    assert active.stumps == []
    predictions = _predictions(snapshot, active)
    assert len(predictions) == len(snapshot.candidates)
    assert predictions[0].win_prob_60d_pct == 56.2


def test_snapshot_ledger_records_rs_and_regime_features(tmp_path: Path) -> None:
    payload = json.loads((ROOT / "data/radar_snapshot.sample.json").read_text(encoding="utf-8"))
    payload["meta"]["market_regime"] = "BEAR"
    payload["candidates"][0].update({
        "relative_strength_20d_pct": 4.5,
        "avg_range_20d_pct": 3.2,
        "vol_dryup_10_60_ratio": 0.45,
        "ma20_gap_pct": 1.25,
        "ma20_slope_pct": 0.8,
        "vol_breakout_10d": 1.0,
        "t0_match_score": 72.4,
    })
    snapshot = RadarSnapshot.model_validate(payload)
    ledger_path = tmp_path / "picks.jsonl"
    append_snapshot_to_ledger(snapshot, ledger_path, allow_sample=True)
    first = next(
        entry for entry in load_ledger(ledger_path)
        if entry.ticker == snapshot.candidates[0].ticker
    )
    assert first.features.relative_strength_20d_pct == 4.5
    assert first.features.market_regime_score == -1.0
    assert first.features.avg_range_20d_pct == 3.2
    assert first.features.vol_dryup_10_60_ratio == 0.45
    assert first.features.ma20_gap_pct == 1.25
    assert first.features.ma20_slope_pct == 0.8
    assert first.features.vol_breakout_10d == 1.0
    assert first.features.t0_match_score == 72.4


def test_ml_feature_labels_include_phase6_features() -> None:
    from k_bottom_radar.ml_models import FEATURE_LABELS

    assert FEATURE_LABELS["relative_strength_20d_pct"] == "20D 지수 대비 상대강도"
    assert FEATURE_LABELS["market_regime_score"] == "시장 국면 점수"
    assert FEATURE_LABELS["ma20_gap_pct"] == "20일선 이격도(%)"
    assert FEATURE_LABELS["t0_match_score"] == "T0 이륙 패턴 점수"


def test_old_sixteen_feature_champion_still_loads_after_v3_expansion(tmp_path: Path) -> None:
    artifact = MLModelArtifact(
        model_version="old-16-feature",
        model_status="ACTIVE",
        feature_names=list(FEATURE_NAMES[:16]),
        imputation_medians=[0] * 16,
        feature_means=[0] * 16,
        feature_scales=[1] * 16,
        weights=[0] * 16,
        intercept=0.25,
        l2_reg=1,
        trained_at="2026-01-01T00:00:00+00:00",
        train_samples=50,
        oos_samples=12,
        oos_hit_rate_60d_pct=60,
        oos_avg_return_60d_pct=8,
        brier_score=0.2,
    )
    path = tmp_path / "model_active.json"
    path.write_text(artifact.model_dump_json(), encoding="utf-8")
    assert _load_active(path) is not None


def test_build_snapshot_applies_bear_score_delta_and_sector_cap(monkeypatch) -> None:
    sample = json.loads((ROOT / "data/radar_snapshot.sample.json").read_text(encoding="utf-8"))
    template = sample["candidates"][0]

    def fake_score(stock, config):
        return {
            "passed": True,
            "scores": {"stage2_price": 17.0, "stage3_flow": 17.0, "stage4_catalyst": 17.0},
            "total_score": 51.0,
            "stage1_checks": template["stage1_checks"],
            "evidence_reasons": ["기본 근거"],
            "risk_notes": [],
        }

    monkeypatch.setattr(cli, "score_candidate", fake_score)
    monkeypatch.setattr(cli, "passes_smart_flow_cutoff", lambda *args, **kwargs: True)
    stocks = []
    for ticker in ("000001", "000002", "000003", "000004"):
        stock = deepcopy(template)
        stock.update({"ticker": ticker, "name": f"후보{ticker}", "sector": "전자"})
        stocks.append(stock)
    bundle = {
        "market_date": "2026-12-22", "data_mode": "live", "universe_count": len(stocks),
        "data_sources": ["mock"], "stocks": stocks,
    }
    config = RadarConfig(max_candidates_per_sector=2, bear_regime_min_score_delta=5.0)
    neutral = cli._build_snapshot({**bundle, "market_regime": "NEUTRAL"}, min_score=50, config=config)
    bear = cli._build_snapshot({**bundle, "market_regime": "BEAR"}, min_score=50, config=config)
    unlocked = cli._build_snapshot({**bundle, "market_regime": "BEAR"}, min_score=0, config=config)

    assert neutral.meta.effective_min_score == 50
    assert bear.meta.effective_min_score == 55
    assert bear.meta.market_regime == "BEAR"
    assert len(neutral.candidates) == 2
    assert len(bear.candidates) == 0
    assert unlocked.meta.effective_min_score == 0
    assert len(unlocked.candidates) == 2


def test_snapshot_rs_reasons_and_wics_mapping(monkeypatch) -> None:
    sample = json.loads((ROOT / "data/radar_snapshot.sample.json").read_text(encoding="utf-8"))
    template = sample["candidates"][0]
    monkeypatch.setattr(cli, "score_candidate", lambda stock, config: {
        "passed": True,
        "scores": {"stage2_price": 20.0, "stage3_flow": 20.0, "stage4_catalyst": 20.0},
        "total_score": 60.0,
        "stage1_checks": template["stage1_checks"],
        "evidence_reasons": ["기본 근거"],
        "risk_notes": [],
    })
    monkeypatch.setattr(cli, "passes_smart_flow_cutoff", lambda *args, **kwargs: True)
    stock = deepcopy(template)
    stock.update({"ticker": "000010", "name": "초과강세", "relative_strength_20d_pct": 4.2})
    snapshot = cli._build_snapshot(
        {"market_date": "2026-12-22", "data_mode": "live", "stocks": [stock]},
        min_score=0,
        config=RadarConfig(max_candidates_per_sector=0),
    )
    assert snapshot.candidates[0].relative_strength_20d_pct == 4.2
    assert any("지수 대비 초과강세" in reason for reason in snapshot.candidates[0].evidence_reasons)
    stock["relative_strength_20d_pct"] = -5.5
    risk_snapshot = cli._build_snapshot(
        {"market_date": "2026-12-22", "data_mode": "live", "stocks": [stock]},
        min_score=0,
        config=RadarConfig(max_candidates_per_sector=0),
    )
    assert any("지수 대비 약세 주의" in risk for risk in risk_snapshot.candidates[0].risk_notes)
    assert WICS_UPJONG_NAMES["266"] == "화장품"

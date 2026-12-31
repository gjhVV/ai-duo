"""Command-line entry points for snapshot generation and contract validation."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Sequence

from pydantic import ValidationError

from .analysis.ai_brief import enrich_candidates_with_ai_brief
from .analysis.backtest import run_backtest
from .analysis.retrospective import analyze_retrospective, classify_reference_groups
from .collectors.cache import JsonCache
from .collectors.kis import KISCollector, has_kis_credentials, sync_watchlist
from .collectors.naver import NaverCollector
from .config import RadarConfig
from .exit_models import ExitSnapshot, Watchlist, WatchlistPosition
from .exit_monitor import build_exit_snapshot, resolve_ticker_query
from .health import check_pipeline_health, write_health_report
from .health_models import HealthReport
from .ml.ledger import (
    append_snapshot_to_ledger,
    evaluate_ledger_outcomes,
    load_ledger,
)
from .ml.bootstrap import run_ml_bootstrap
from .ml.qlib_export import export_qlib_research_dataset
from .ml.similar_cases import build_similar_cases
from .ml.trainer import train_and_predict
from .ml_models import MLSnapshot
from .market_guard import SEOUL, is_krx_trading_hours
from .lookup_models import StockLookupSnapshot
from .models import CandidateStock, RadarSnapshot
from .pullback_models import PullbackSnapshot
from .t0_models import T0PatternSnapshot
from .peak_models import PeakExitSnapshot
from .research_journal import (
    append_research_entry, build_research_entry, recent_research, research_key, write_research_text,
)
from .research_report import render_report, send_digest
from .pipeline import (
    _passes_candidate_cutoffs,
    apply_sector_cap,
    build_live_bundle,
    build_pullback_snapshot,
    build_t0_snapshot,
    build_peak_exit_snapshot,
    build_lookup_snapshot,
    calibrated_scores,
    candidate_explanations,
    inspect_stock_snapshot,
    passes_smart_flow_cutoff,
    write_lookup_snapshot,
)
from .screener import grade_for_score, score_candidate
from .screener.stage3_flow import flow_price_divergence_detected
from .vts_trader import run_intraday_trade


SAMPLE_PATH = Path(__file__).resolve().parents[2] / "data" / "radar_snapshot.sample.json"
EXIT_SAMPLE_PATH = Path(__file__).resolve().parents[2] / "data" / "exit_snapshot.sample.json"
PULLBACK_SAMPLE_PATH = Path(__file__).resolve().parents[2] / "data" / "pullback_snapshot.sample.json"
T0_SAMPLE_PATH = Path(__file__).resolve().parents[2] / "data" / "t0_pattern_snapshot.sample.json"
PEAK_SAMPLE_PATH = Path(__file__).resolve().parents[2] / "data" / "peak_exit_snapshot.sample.json"


def _build_snapshot(
    bundle: dict,
    *,
    min_score: float | None = None,
    config: RadarConfig | None = None,
    max_per_sector: int | None = None,
) -> RadarSnapshot:
    """Run scoring, retrospective calibration, and backtest on a prepared bundle.

    Bundle format: ``stocks`` plus optional ``winners``, ``controls``, and
    ``backtest_periods``. Each stock carries the contract candidate fields and
    the normalized feature fields consumed by ``score_candidate``.
    """
    stocks = bundle.get("stocks")
    if not isinstance(stocks, list):
        raise ValueError("run input must contain a stocks array")
    winners = bundle.get("winners", [])
    controls = bundle.get("controls", [])
    periods = bundle.get("backtest_periods", [])
    references = bundle.get("reference_observations", [])
    if not all(isinstance(rows, list) for rows in (winners, controls, periods, references)):
        raise ValueError("winners, controls, reference_observations, and backtest_periods must be arrays")
    if any(not isinstance(row, dict) for row in (*stocks, *winners, *controls, *references, *periods)):
        raise ValueError("stock, retrospective, and backtest rows must be JSON objects")
    active_config = config or RadarConfig.from_env()
    if max_per_sector is not None:
        if max_per_sector < 0:
            raise ValueError("max_per_sector must be zero or a positive integer")
        active_config = replace(active_config, max_candidates_per_sector=max_per_sector)
    if active_config.max_candidates_per_sector < 0:
        raise ValueError("max_candidates_per_sector must be zero or a positive integer")
    if (
        not math.isfinite(active_config.bear_regime_min_score_delta)
        or active_config.bear_regime_min_score_delta < 0
    ):
        raise ValueError("bear_regime_min_score_delta must be finite and non-negative")
    if (
        active_config.min_candidate_rs_20d_pct is not None
        and not math.isfinite(active_config.min_candidate_rs_20d_pct)
    ):
        raise ValueError("min_candidate_rs_20d_pct must be finite or None")
    base_min_score = active_config.min_candidate_score if min_score is None else min_score
    market_regime = bundle.get("market_regime")
    if market_regime not in {"BULL", "NEUTRAL", "BEAR"}:
        market_regime = None
    effective_min_score = base_min_score
    if market_regime == "BEAR" and base_min_score > 0 and min_score != 0:
        effective_min_score += active_config.bear_regime_min_score_delta
    if not math.isfinite(effective_min_score) or effective_min_score < 0:
        raise ValueError("min_score must be a finite number greater than or equal to zero")
    if references and not winners and not controls:
        winners, controls = classify_reference_groups(references)
    retrospective = analyze_retrospective(
        winners,
        controls,
        period_label=bundle.get("retrospective_period_label", "T0 ± 30거래일 역추적 분석"),
    )
    backtest = run_backtest(
        periods,
        lookback_label=bundle.get("backtest_lookback_label", "과거 기준일 워크포워드 검증"),
    )
    weights = retrospective.calibrated_weights.model_dump()
    passed_stage1 = 0
    stage2_count = stage3_count = 0
    prepared: list[dict] = []
    fields = set(CandidateStock.model_fields)
    for stock in stocks:
        analysis = score_candidate(stock, active_config)
        if not analysis["passed"]:
            continue
        passed_stage1 += 1
        scores, total = calibrated_scores(analysis, weights)
        if scores["stage2_price"] > 0:
            stage2_count += 1
        if scores["stage2_price"] > 0 and scores["stage3_flow"] > 0:
            stage3_count += 1
        if not _passes_candidate_cutoffs(
            stock, total, active_config, min_score=effective_min_score
        ):
            continue
        if not passes_smart_flow_cutoff(stock, active_config):
            continue
        candidate = {key: value for key, value in stock.items() if key in fields}
        if isinstance(candidate.get("flow_20d"), dict):
            flow = dict(candidate["flow_20d"])
            flow["divergence_detected"] = flow_price_divergence_detected(stock)
            candidate["flow_20d"] = flow
        evidence_reasons, risk_notes = candidate_explanations(stock, analysis)
        candidate.update(
            {
                "scores": scores,
                "total_score": total,
                "grade": grade_for_score(total),
                "stage1_checks": analysis["stage1_checks"],
                "evidence_reasons": evidence_reasons,
                "risk_notes": risk_notes,
                "rebound_confirmed": analysis.get("rebound_confirmed"),
                "rebound_signals": list(analysis.get("rebound_signals", [])),
                "quarterly_trend": list(stock.get("quarterly_trend", []) or [])[-4:],
                "recent_disclosures": list(stock.get("recent_disclosures", []) or [])[:5],
                "ma20_gap_pct": stock.get("ma20_gap_pct"),
                "ma20_slope_pct": stock.get("ma20_slope_pct"),
                "vol_breakout_10d": stock.get("vol_breakout_10d"),
                "t0_match_score": stock.get("t0_match_score"),
            }
        )
        prepared.append(candidate)
    prepared.sort(key=lambda candidate: candidate["total_score"], reverse=True)
    prepared = apply_sector_cap(prepared, active_config.max_candidates_per_sector)
    prepared = prepared[:20]
    for rank, candidate in enumerate(prepared, start=1):
        candidate["rank"] = rank

    market_date = bundle.get("market_date") or datetime.now().date().isoformat()
    data_mode = bundle.get("data_mode", "sample")
    universe_count = int(bundle.get("universe_count", len(stocks)))
    if universe_count < len(stocks):
        raise ValueError("universe_count cannot be smaller than the collected stocks array")
    snapshot = RadarSnapshot.model_validate(
        {
            "schema_version": "1.0.0",
            "meta": {
                "generated_at": datetime.now().astimezone().isoformat(),
                "market_date": market_date,
                "data_mode": data_mode,
                "universe_count": universe_count,
                "passed_stage1_count": passed_stage1,
                "final_candidate_count": len(prepared),
                "data_sources": bundle.get("data_sources", []),
                "market_regime": market_regime,
                "effective_min_score": effective_min_score,
            },
            "funnel_stats": [
                {"stage": "universe", "label": "전체 분석 대상", "count": universe_count, "note": "KRX 전체 종목 마스터 기준"},
                {"stage": "stage1", "label": "1단계 지뢰 제거", "count": passed_stage1, "note": "상장·유형·시총·유동성·재무 게이트"},
                {"stage": "stage2", "label": "2단계 바닥 초입", "count": stage2_count, "note": "가격·거래량·추세 점수 반영"},
                {"stage": "stage3", "label": "3단계 수급 전환", "count": stage3_count, "note": "외인·기관 수급 및 다이버전스 반영"},
                {"stage": "stage4", "label": "4단계 최종 후보", "count": len(prepared), "note": "업종·실적·밸류에이션 점수 상위 20개"},
            ],
            "retrospective": retrospective.model_dump(),
            "backtest": backtest.model_dump(),
            "candidates": prepared,
        }
    )
    if snapshot.meta.data_mode == "live":
        enrich_candidates_with_ai_brief(snapshot.candidates)
    return snapshot


def run_command(
    input_path: Path | None,
    output_path: Path,
    *,
    live: bool = False,
    market_date: date | None = None,
    markets: str = "KOSPI,KOSDAQ",
    max_stocks: int | None = None,
    workers: int = 4,
    full_history: bool = False,
    cache_dir: Path | None = None,
    source: str = "auto",
    min_score: float | None = None,
    min_rs: float | None = None,
    disable_dart: bool = False,
    allow_negative_flow: bool = False,
    max_per_sector: int | None = None,
    min_price: int | None = None,
    lookup_output: Path | None = None,
    pullback_output: Path | None = None,
    t0_output: Path | None = None,
    peak_output: Path | None = None,
    peak_fee_bps: float = 35.0,
    peak_slippage_bps: float = 5.0,
) -> RadarSnapshot:
    """Run a prepared bundle, validate a snapshot, or use the sample fixture.

    ``--input`` may be a pipeline bundle (``stocks``/retrospective/backtest
    inputs) or a prebuilt snapshot. Without it, the bundled fixture is written
    unchanged and remains marked ``sample``. Lookup export requires a collected
    bundle, since a prebuilt candidate snapshot lacks the excluded stocks.
    """
    if min_score is not None and (not math.isfinite(min_score) or min_score < 0):
        raise ValueError("min_score must be a finite number greater than or equal to zero")
    if min_rs is not None and not math.isfinite(min_rs):
        raise ValueError("min_rs must be finite when provided")
    if workers < 1:
        raise ValueError("workers must be positive")
    if min_price is not None and min_price < 0:
        raise ValueError("min_price must be zero or a positive integer")
    if (
        not math.isfinite(peak_fee_bps) or peak_fee_bps < 0
        or not math.isfinite(peak_slippage_bps)
        or peak_slippage_bps < 0 or peak_slippage_bps >= 10_000
    ):
        raise ValueError("peak fees must be finite and non-negative; slippage must be below 10,000 bps per side")
    active_config = RadarConfig.from_env()
    if max_per_sector is not None:
        if max_per_sector < 0:
            raise ValueError("max_per_sector must be zero or a positive integer")
        active_config = replace(active_config, max_candidates_per_sector=max_per_sector)
    if allow_negative_flow:
        active_config = replace(active_config, require_positive_smart_flow=False)
    if min_price is not None:
        active_config = replace(active_config, min_price_won=min_price)
    if min_rs is not None:
        active_config = replace(active_config, min_candidate_rs_20d_pct=min_rs)
    bundle = None
    output_paths = [
        path.resolve()
        for path in (output_path, lookup_output, pullback_output, t0_output, peak_output)
        if path is not None
    ]
    if len(output_paths) != len(set(output_paths)):
        raise ValueError("snapshot output paths must be different")
    if live:
        if input_path is not None:
            raise ValueError("--input cannot be combined with --live")
        bundle = build_live_bundle(
            market_date=market_date,
            markets=markets,
            max_stocks=max_stocks,
            workers=workers,
            full_history=full_history,
            min_score=min_score,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            source=source,
            disable_dart=disable_dart,
            include_undersized_common=lookup_output is not None,
            config=active_config,
        )
        stats = bundle.get("collection_stats")
        if isinstance(stats, dict) and isinstance(stats.get("exclusions"), dict):
            print(f"Stage 1 exclusions={stats['exclusions']}", file=sys.stderr)
        snapshot = _build_snapshot(
            bundle, min_score=min_score, config=active_config,
            max_per_sector=max_per_sector,
        )
    elif input_path is None:
        snapshot = RadarSnapshot.model_validate_json(SAMPLE_PATH.read_text(encoding="utf-8"))
    else:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("run input JSON must be an object")
        if isinstance(payload, dict) and "stocks" in payload:
            bundle = payload
            snapshot = _build_snapshot(
                bundle, min_score=min_score, config=active_config,
                max_per_sector=max_per_sector,
            )
        else:
            snapshot = RadarSnapshot.model_validate(payload)
    lookup = None
    if lookup_output is not None:
        if bundle is None:
            raise ValueError("--lookup-output requires --live or a prepared --input bundle with stocks")
        lookup = build_lookup_snapshot(bundle, snapshot, config=active_config)
    pullback = None
    if pullback_output is not None:
        if bundle is None:
            if input_path is not None:
                raise ValueError("--pullback-output requires a collected or prepared bundle")
            pullback = PullbackSnapshot.model_validate_json(
                PULLBACK_SAMPLE_PATH.read_text(encoding="utf-8")
            )
        else:
            pullback = build_pullback_snapshot(
                bundle,
                allow_negative_flow=allow_negative_flow,
                config=active_config,
                max_per_sector=2 if max_per_sector is None else max_per_sector,
            )
    t0_snapshot = None
    if t0_output is not None:
        if bundle is None:
            if input_path is not None:
                raise ValueError("--t0-output requires a collected or prepared bundle")
            t0_snapshot = T0PatternSnapshot.model_validate_json(
                T0_SAMPLE_PATH.read_text(encoding="utf-8")
            )
        else:
            t0_snapshot = build_t0_snapshot(
                bundle,
                config=active_config,
                allow_negative_flow=allow_negative_flow,
                max_per_sector=2 if max_per_sector is None else max_per_sector,
            )
    peak_snapshot = None
    if peak_output is not None:
        if bundle is None:
            if input_path is not None:
                raise ValueError("--peak-output requires a collected or prepared bundle")
            peak_snapshot = PeakExitSnapshot.model_validate_json(
                PEAK_SAMPLE_PATH.read_text(encoding="utf-8")
            )
        else:
            peak_snapshot = build_peak_exit_snapshot(
                bundle,
                config=active_config,
                fee_bps_round_trip=peak_fee_bps,
                slippage_bps_per_side=peak_slippage_bps,
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    temporary.write_text(snapshot.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    if lookup is not None:
        write_lookup_snapshot(lookup, lookup_output)
    if pullback is not None:
        pullback_output.parent.mkdir(parents=True, exist_ok=True)
        temporary = pullback_output.with_name(f".{pullback_output.name}.tmp")
        temporary.write_text(pullback.model_dump_json(indent=2) + "\n", encoding="utf-8")
        temporary.replace(pullback_output)
    if t0_snapshot is not None:
        t0_output.parent.mkdir(parents=True, exist_ok=True)
        temporary = t0_output.with_name(f".{t0_output.name}.tmp")
        temporary.write_text(t0_snapshot.model_dump_json(indent=2) + "\n", encoding="utf-8")
        temporary.replace(t0_output)
    if peak_snapshot is not None:
        peak_output.parent.mkdir(parents=True, exist_ok=True)
        temporary = peak_output.with_name(f".{peak_output.name}.tmp")
        temporary.write_text(peak_snapshot.model_dump_json(indent=2) + "\n", encoding="utf-8")
        temporary.replace(peak_output)
    return snapshot


def validate_pullback_command(input_path: Path) -> PullbackSnapshot:
    """Validate a saved Track B pullback snapshot."""
    return PullbackSnapshot.model_validate_json(input_path.read_text(encoding="utf-8"))


def validate_t0_command(input_path: Path) -> T0PatternSnapshot:
    """Validate a saved T0 analysis snapshot."""
    return T0PatternSnapshot.model_validate_json(input_path.read_text(encoding="utf-8"))


def validate_peak_command(input_path: Path) -> PeakExitSnapshot:
    """Validate a saved Phase 16 peak exit report."""
    return PeakExitSnapshot.model_validate_json(input_path.read_text(encoding="utf-8"))


def kis_sync_command(
    watchlist_path: Path,
    *,
    preset: str = "smallcap",
    market_date: date | None = None,
    replace_all: bool = False,
    dry_run: bool = False,
    environ: dict[str, str] | None = None,
    session: object | None = None,
) -> dict[str, int | str]:
    """Read KIS balances and safely merge them into the local watchlist."""
    import os

    env = os.environ if environ is None else environ
    if preset not in {"smallcap", "standard"}:
        raise ValueError("preset must be 'smallcap' or 'standard'")
    environment = str(env.get("KIS_ENV", "VTS")).strip().upper() or "VTS"
    if environment not in {"VTS", "REAL"}:
        raise ValueError("KIS_ENV must be VTS or REAL")
    if environment == "REAL" and env.get("KIS_CONFIRM_REAL") != "YES_I_UNDERSTAND":
        return {"status": "BLOCKED_REAL_CONFIRM", "holdings": 0, "added": 0, "updated": 0, "removed": 0}
    if not has_kis_credentials(env):
        return {"status": "SKIPPED_NO_CREDENTIALS", "holdings": 0, "added": 0, "updated": 0, "removed": 0}
    if watchlist_path.exists():
        watchlist = Watchlist.model_validate_json(watchlist_path.read_text(encoding="utf-8"))
    else:
        watchlist = Watchlist(schema_version="1.0.0", positions=[])
    collector = KISCollector.from_env(environ=env, session=session)
    if collector is None:
        return {"status": "SKIPPED_NO_CREDENTIALS", "holdings": 0, "added": 0, "updated": 0, "removed": 0}
    holdings = collector.get_holdings()
    merged, counts = sync_watchlist(
        watchlist,
        holdings,
        market_date=market_date or date.today(),
        preset=preset,
        replace_all=replace_all,
    )
    if not dry_run:
        watchlist_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = watchlist_path.with_name(f".{watchlist_path.name}.tmp")
        temporary.write_text(merged.model_dump_json(indent=2) + "\n", encoding="utf-8")
        temporary.replace(watchlist_path)
    return {"status": "DRY_RUN" if dry_run else "SYNCED", "holdings": len(holdings), **counts}


def validate_command(input_path: Path) -> RadarSnapshot:
    """Read and validate a saved snapshot against Pydantic contract v1.0.0."""
    return RadarSnapshot.model_validate_json(input_path.read_text(encoding="utf-8"))


def exit_command(
    output_path: Path,
    *,
    live: bool = False,
    watchlist_path: Path | None = None,
    market_date: date | None = None,
    cache_dir: Path | None = None,
    disable_dart: bool = False,
) -> ExitSnapshot:
    """Write a live Exit Monitor snapshot or the checked-in sample fixture."""
    if live:
        if watchlist_path is None:
            raise ValueError("--watchlist is required with --live")
        watchlist = Watchlist.model_validate_json(watchlist_path.read_text(encoding="utf-8"))
        snapshot = build_exit_snapshot(
            watchlist,
            market_date=market_date,
            cache_dir=cache_dir,
            config=RadarConfig.from_env(),
            disable_dart=disable_dart,
        )
    else:
        snapshot = ExitSnapshot.model_validate_json(EXIT_SAMPLE_PATH.read_text(encoding="utf-8"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    temporary.write_text(snapshot.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    return snapshot


def validate_exit_command(input_path: Path) -> ExitSnapshot:
    """Validate a saved Exit Monitor snapshot against schema v1.0.0."""
    return ExitSnapshot.model_validate_json(input_path.read_text(encoding="utf-8"))


def exit_check_command(
    query: str,
    buy_price: int,
    buy_date: date,
    *,
    preset: str = "smallcap",
    shares: int = 0,
    output_path: Path | None = None,
    market_date: date | None = None,
    cache_dir: Path | None = None,
    disable_dart: bool = False,
) -> ExitSnapshot:
    """Resolve one Naver listing, analyze it, and optionally save the snapshot."""
    if preset not in {"smallcap", "standard"}:
        raise ValueError("preset must be 'smallcap' or 'standard'")
    presets = {
        "standard": (-8.0, 18.0, 35.0, -10.0),
        "smallcap": (-10.0, 20.0, 45.0, -13.0),
    }
    stop_loss, take_profit_1, take_profit_2, trailing_stop = presets[preset]
    active_config = RadarConfig.from_env()
    as_of = market_date or date.today()
    cache = JsonCache(cache_dir or active_config.cache_dir)
    naver = NaverCollector(cache=cache)
    listings = naver.get_market_master(as_of, ("KOSPI", "KOSDAQ"))
    ticker, name = resolve_ticker_query(query, listings)
    watchlist = Watchlist(
        schema_version="1.0.0",
        positions=[
            WatchlistPosition(
                ticker=ticker,
                name=name,
                avg_buy_price=buy_price,
                buy_date=buy_date,
                shares=shares,
                stop_loss_pct=stop_loss,
                take_profit_1_pct=take_profit_1,
                take_profit_2_pct=take_profit_2,
                trailing_stop_pct=trailing_stop,
            )
        ],
    )
    snapshot = build_exit_snapshot(
        watchlist,
        market_date=as_of,
        naver_collector=naver,
        config=active_config,
        cache_dir=cache_dir,
        disable_dart=disable_dart,
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_name(f".{output_path.name}.tmp")
        temporary.write_text(snapshot.model_dump_json(indent=2) + "\n", encoding="utf-8")
        temporary.replace(output_path)
    return snapshot


def track_command(
    snapshot_path: Path,
    ledger_path: Path,
    *,
    allow_sample: bool = False,
    evaluate: bool = False,
    market_date: date | None = None,
    cache_dir: Path | None = None,
) -> tuple[int, int]:
    """Record a radar snapshot and optionally score mature ledger outcomes."""
    snapshot = RadarSnapshot.model_validate_json(snapshot_path.read_text(encoding="utf-8"))
    inserted = append_snapshot_to_ledger(snapshot, ledger_path, allow_sample=allow_sample)
    evaluated = 0
    if evaluate:
        from .collectors.cache import JsonCache
        from .collectors.naver import NaverCollector

        cache = JsonCache(cache_dir or ledger_path.parent / "cache")
        collector = NaverCollector(cache=cache)
        evaluated = evaluate_ledger_outcomes(
            ledger_path, collector, as_of_date=market_date or date.today()
        )
    return inserted, evaluated


def ml_train_command(
    snapshot_path: Path,
    ledger_path: Path,
    model_path: Path,
    output_path: Path,
    *,
    bootstrap_ledger_path: Path | None = None,
) -> MLSnapshot:
    """Train/evaluate a challenger and write the ML output contract."""
    current_snapshot = RadarSnapshot.model_validate_json(snapshot_path.read_text(encoding="utf-8"))
    entries = load_ledger(ledger_path)
    bootstrap_entries = load_ledger(bootstrap_ledger_path) if bootstrap_ledger_path else []
    result = train_and_predict(
        entries,
        current_snapshot,
        model_path=model_path,
        bootstrap_entries=bootstrap_entries,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    temporary.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    return result


def validate_ml_command(input_path: Path) -> MLSnapshot:
    """Validate a saved ML snapshot against its Pydantic contract."""
    return MLSnapshot.model_validate_json(input_path.read_text(encoding="utf-8"))


def health_command(
    data_dir: Path = Path("data"),
    output_path: Path = Path("data/pipeline_health.json"),
    *,
    max_age_hours: float = 72.0,
) -> HealthReport:
    report = check_pipeline_health(data_dir, max_age_hours=max_age_hours)
    write_health_report(report, output_path)
    return report


def validate_health_command(input_path: Path = Path("data/pipeline_health.json")) -> HealthReport:
    return HealthReport.model_validate_json(input_path.read_text(encoding="utf-8"))


def _research_intraday_blocked(force: bool) -> bool:
    allowed = force or os.getenv("RADAR_ALLOW_INTRADAY_RESEARCH", "").strip() == "1"
    return not allowed and is_krx_trading_hours()


def research_cycle_command(
    *,
    cycle_type: str,
    radar_path: Path,
    t0_path: Path,
    peak_path: Path,
    ledger_path: Path,
    bootstrap_ledger_path: Path,
    model_path: Path,
    ml_output_path: Path,
    journal_path: Path,
    snapshot_output_path: Path,
    cases_output_path: Path | None = None,
    report_path: Path | None = None,
    exit_path: Path | None = None,
    notify: bool = False,
    skip_train: bool = False,
    force: bool = False,
    cache_dir: Path | None = None,
) -> dict:
    """Score mature picks, retrain if requested, then append a compact journal row."""
    if cycle_type not in {"post_close", "weekend", "holiday"}:
        raise ValueError("cycle_type must be post_close, weekend, or holiday")
    if _research_intraday_blocked(force):
        return {"status": "BLOCKED_INTRADAY", "recorded": 0}
    radar = RadarSnapshot.model_validate_json(radar_path.read_text(encoding="utf-8"))
    cases_path = cases_output_path or snapshot_output_path.with_name("similar_cases.json")
    report_path = report_path or snapshot_output_path.with_name("research_report.md")
    paths = [
        radar_path, t0_path, peak_path, ledger_path, bootstrap_ledger_path, model_path,
        ml_output_path, journal_path, snapshot_output_path, cases_path, report_path,
    ]
    if exit_path:
        paths.append(exit_path)
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Research input and output paths must be distinct")

    exits = None
    if exit_path and exit_path.exists():
        snapshot = ExitSnapshot.model_validate_json(exit_path.read_text(encoding="utf-8"))
        if snapshot.meta.data_mode == "live" and snapshot.meta.market_date == radar.meta.market_date:
            exits = snapshot
    inputs = [t0_path, peak_path, ml_output_path]
    if exits:
        inputs.append(exit_path)

    def fingerprint() -> str:
        return research_key(
            cycle_type, radar, (ledger_path, bootstrap_ledger_path), model_path, inputs,
        )

    if not skip_train:
        track_command(
            radar_path, ledger_path, evaluate=True, market_date=radar.meta.market_date,
            cache_dir=cache_dir,
        )
        previous = recent_research(journal_path)
        reuse = ml_output_path.exists() and previous and previous[0].get("input_key") == fingerprint()
        if not reuse:
            ml_train_command(
                radar_path, ledger_path, model_path, ml_output_path,
                bootstrap_ledger_path=bootstrap_ledger_path,
            )
    entry = build_research_entry(
        cycle_type=cycle_type, radar_path=radar_path, t0_path=t0_path,
        peak_path=peak_path, ml_path=ml_output_path,
    )
    entry["input_key"] = fingerprint()
    cases = build_similar_cases(radar, load_ledger(ledger_path), load_ledger(bootstrap_ledger_path))
    markdown, digest = render_report(radar, entry, cases, exits)
    write_research_text(cases_path, json.dumps(cases, ensure_ascii=False, allow_nan=False) + "\n")
    write_research_text(report_path, markdown)
    changed = append_research_entry(
        entry, journal_path=journal_path, snapshot_path=snapshot_output_path
    )
    delivery = {}
    if changed and notify and radar.meta.data_mode == "live":
        delivery = send_digest(digest)
    return {
        "status": "RECORDED" if changed else "UNCHANGED", "recorded": int(changed),
        "entry": entry, "delivery": delivery, "report": report_path,
    }


def _parse_bootstrap_max_stocks(value: str) -> int | None:
    if value.strip().lower() == "all":
        return None
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--max-stocks must be a positive integer, 0, or all") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("--max-stocks must be zero or a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="k_bottom_radar")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="validate and write a snapshot")
    run_parser.add_argument("--input", type=Path, help="prepared snapshot input (default: sample fixture)")
    run_parser.add_argument("--output", type=Path, required=True, help="snapshot output path")
    run_parser.add_argument("--live", action="store_true", help="collect live data from the selected source")
    run_parser.add_argument(
        "--date", type=date.fromisoformat, help="market date in YYYY-MM-DD format (default: latest trading day)"
    )
    run_parser.add_argument(
        "--markets", default="KOSPI,KOSDAQ", help="comma-separated market list (KOSPI,KOSDAQ)"
    )
    run_parser.add_argument("--max-stocks", type=int, help="limit the live universe for quick runs")
    run_parser.add_argument(
        "--min-price", type=int, default=None,
        help="minimum share price in won; 0 disables the price filter",
    )
    run_parser.add_argument(
        "--max-per-sector", type=int,
        default=RadarConfig.from_env().max_candidates_per_sector,
        help="maximum final picks per sector; 0 disables the cap (default: 3)",
    )
    run_parser.add_argument(
        "--workers", type=int, default=4, help="parallel stock collection workers (default: 4; use 1 for sequential)"
    )
    run_parser.add_argument(
        "--full-history", action="store_true", help="fetch full investor trend history for every selected stock"
    )
    run_parser.add_argument(
        "--allow-negative-flow", action="store_true",
        help="disable the positive 20D-or-5D foreign/institutional flow cutoff",
    )
    run_parser.add_argument(
        "--min-score",
        type=float,
        default=RadarConfig.from_env().min_candidate_score,
        help="minimum final candidate score; 0 disables the score cutoff",
    )
    run_parser.add_argument(
        "--min-rs", type=float, default=None,
        help="minimum 20D relative strength in percentage points (default: RADAR_MIN_CANDIDATE_RS_20D_PCT)",
    )
    run_parser.add_argument("--cache-dir", type=Path, help="live response cache directory")
    run_parser.add_argument(
        "--source", choices=("auto", "naver", "krx"), default="auto",
        help="live data source (auto uses Naver directly without KRX credentials)",
    )
    run_parser.add_argument(
        "--disable-dart", action="store_true", help="skip OpenDART even when an API key is configured"
    )
    run_parser.add_argument("--lookup-output", type=Path, help="write all collected stocks to a lookup JSON")
    run_parser.add_argument(
        "--pullback-output", type=Path,
        help="write the Track B 52-week high pullback snapshot from the same collection",
    )
    run_parser.add_argument(
        "--t0-output", type=Path,
        help="write T0 pattern analysis and low-match snapshot from the same collection",
    )
    run_parser.add_argument(
        "--peak-output", type=Path,
        help="write Phase 16 peak distribution and exit strategy analysis from the same collection",
    )
    run_parser.add_argument(
        "--peak-fee-bps", type=float, default=35.0,
        help="round-trip fees used by the peak exit backtest (default: 35 bps = 0.35%%)",
    )
    run_parser.add_argument(
        "--peak-slippage-bps", type=float, default=5.0,
        help="estimated slippage per side used by the peak exit backtest (default: 5 bps)",
    )
    lookup_parser = subparsers.add_parser("validate-lookup", help="validate a stock lookup JSON")
    lookup_parser.add_argument("--input", type=Path, required=True, help="lookup JSON path")
    inspect_parser = subparsers.add_parser("inspect", help="diagnose one live stock by name or six-digit ticker")
    inspect_parser.add_argument("--query", required=True, help="Korean listing name or six-digit ticker")
    inspect_parser.add_argument("--date", type=date.fromisoformat, help="market date in YYYY-MM-DD")
    inspect_parser.add_argument("--cache-dir", type=Path, help="live response cache directory")
    inspect_parser.add_argument("--disable-dart", action="store_true", help="skip OpenDART disclosure checks")
    inspect_parser.add_argument("--output", type=Path, help="optional one-stock lookup JSON path")
    validate_parser = subparsers.add_parser("validate", help="validate a snapshot JSON file")
    validate_parser.add_argument("--input", type=Path, required=True, help="snapshot JSON path")
    validate_pullback_parser = subparsers.add_parser(
        "validate-pullback", help="validate a Track B pullback snapshot"
    )
    validate_pullback_parser.add_argument(
        "--input", type=Path, default=Path("data/pullback_snapshot.json"),
        help="pullback snapshot JSON path",
    )
    validate_t0_parser = subparsers.add_parser(
        "validate-t0", help="validate a T0 pattern snapshot"
    )
    validate_t0_parser.add_argument(
        "--input", type=Path, default=Path("data/t0_pattern_snapshot.json"),
        help="T0 pattern snapshot JSON path",
    )
    validate_peak_parser = subparsers.add_parser(
        "validate-peak", help="validate a Phase 16 peak exit snapshot"
    )
    validate_peak_parser.add_argument(
        "--input", type=Path, default=Path("data/peak_exit_snapshot.json"),
        help="peak exit snapshot JSON path",
    )
    exit_parser = subparsers.add_parser("exit", help="generate or copy an Exit Monitor snapshot")
    exit_parser.add_argument("--live", action="store_true", help="collect current Naver and optional OpenDART data")
    exit_parser.add_argument(
        "--watchlist", type=Path, default=Path("data/watchlist.json"),
        help="watchlist JSON input for --live (default: data/watchlist.json)",
    )
    exit_parser.add_argument(
        "--output", type=Path, default=Path("data/exit_snapshot.json"),
        help="Exit Monitor JSON output path",
    )
    exit_parser.add_argument(
        "--date", type=date.fromisoformat, help="market date in YYYY-MM-DD format (default: latest trading day)"
    )
    exit_parser.add_argument("--cache-dir", type=Path, help="live response cache directory")
    exit_parser.add_argument("--disable-dart", action="store_true", help="skip OpenDART disclosure checks")
    validate_exit_parser = subparsers.add_parser("validate-exit", help="validate an Exit Monitor snapshot")
    validate_exit_parser.add_argument("--input", type=Path, required=True, help="Exit Monitor JSON path")
    kis_sync_parser = subparsers.add_parser(
        "kis-sync", help="read KIS account holdings into the Exit Monitor watchlist"
    )
    kis_sync_parser.add_argument(
        "--watchlist", type=Path, default=Path("data/watchlist.json"),
        help="watchlist JSON path",
    )
    kis_sync_parser.add_argument("--preset", choices=("smallcap", "standard"), default="smallcap")
    kis_sync_parser.add_argument("--date", type=date.fromisoformat)
    kis_sync_parser.add_argument("--replace-all", action="store_true")
    kis_sync_parser.add_argument("--dry-run", action="store_true")
    exit_check_parser = subparsers.add_parser(
        "exit-check", help="analyze one stock by its name or six-digit ticker"
    )
    exit_check_parser.add_argument("--query", required=True, help="Korean listing name or six-digit ticker")
    exit_check_parser.add_argument("--buy-price", type=int, required=True, help="average purchase price in won")
    exit_check_parser.add_argument(
        "--buy-date", type=date.fromisoformat, required=True, help="purchase date in YYYY-MM-DD format"
    )
    exit_check_parser.add_argument(
        "--preset", choices=("smallcap", "standard"), default="smallcap",
        help="risk preset (default: smallcap)",
    )
    exit_check_parser.add_argument("--shares", type=int, default=0, help="held share count (default: 0)")
    exit_check_parser.add_argument("--output", type=Path, help="optional ExitSnapshot JSON output path")
    exit_check_parser.add_argument(
        "--date", type=date.fromisoformat, help="market date in YYYY-MM-DD format (default: latest trading day)"
    )
    exit_check_parser.add_argument("--cache-dir", type=Path, help="live response cache directory")
    exit_check_parser.add_argument("--disable-dart", action="store_true", help="skip OpenDART disclosure checks")
    track_parser = subparsers.add_parser("track", help="append a radar snapshot to the recommendation ledger")
    track_parser.add_argument(
        "--snapshot", type=Path, default=Path("data/radar_snapshot.json"),
        help="radar snapshot input (default: data/radar_snapshot.json)",
    )
    track_parser.add_argument(
        "--ledger", type=Path, default=Path("data/history/picks_ledger.jsonl"),
        help="JSONL ledger path",
    )
    track_parser.add_argument("--allow-sample", action="store_true", help="allow tracking a sample snapshot")
    track_parser.add_argument(
        "--evaluate", action="store_true", help="fetch daily bars and score matured 20/60-session outcomes"
    )
    track_parser.add_argument(
        "--date", type=date.fromisoformat, help="evaluation cutoff in YYYY-MM-DD format"
    )
    track_parser.add_argument("--cache-dir", type=Path, help="Naver response cache directory for --evaluate")
    train_parser = subparsers.add_parser("ml-train", help="fit and validate the ML challenger")
    train_parser.add_argument("--snapshot", type=Path, default=Path("data/radar_snapshot.json"))
    train_parser.add_argument("--ledger", type=Path, default=Path("data/history/picks_ledger.jsonl"))
    train_parser.add_argument("--model", type=Path, default=Path("data/ml/model_active.json"))
    train_parser.add_argument("--output", type=Path, default=Path("data/ml_snapshot.json"))
    train_parser.add_argument(
        "--bootstrap-ledger", type=Path, default=Path("data/history/bootstrap_ledger.jsonl"),
        help="historical bootstrap ledger (default: data/history/bootstrap_ledger.jsonl)",
    )
    train_parser.add_argument("--force", action="store_true", help="allow research commands during KRX hours")
    qlib_export_parser = subparsers.add_parser(
        "ml-export-qlib", help="export matured ML ledger rows for offline Qlib research"
    )
    qlib_export_parser.add_argument("--ledger", type=Path, default=Path("data/history/picks_ledger.jsonl"))
    qlib_export_parser.add_argument(
        "--bootstrap-ledger", type=Path, default=Path("data/history/bootstrap_ledger.jsonl")
    )
    qlib_export_parser.add_argument("--output", type=Path, default=Path("data/research/qlib"))
    qlib_export_parser.add_argument("--date", type=date.fromisoformat)
    qlib_export_parser.add_argument("--train-fraction", type=float, default=0.70)
    qlib_export_parser.add_argument("--min-live-only-samples", type=int, default=60)
    validate_ml_parser = subparsers.add_parser("validate-ml", help="validate an ML snapshot")
    validate_ml_parser.add_argument("--input", type=Path, default=Path("data/ml_snapshot.json"))
    health_parser = subparsers.add_parser("health", help="check the five pipeline artifacts")
    health_parser.add_argument("--data-dir", type=Path, default=Path("data"))
    health_parser.add_argument("--output", type=Path, default=Path("data/pipeline_health.json"))
    health_parser.add_argument("--max-age-hours", type=float, default=72.0)
    health_parser.add_argument("--strict", action="store_true")
    validate_health_parser = subparsers.add_parser(
        "validate-health", help="validate a saved pipeline health report"
    )
    validate_health_parser.add_argument("path", type=Path, nargs="?", default=Path("data/pipeline_health.json"))
    bootstrap_parser = subparsers.add_parser(
        "ml-bootstrap", help="replay historical screener cutoffs into the bootstrap ledger"
    )
    bootstrap_parser.add_argument(
        "--output", type=Path, default=Path("data/history/bootstrap_ledger.jsonl")
    )
    bootstrap_parser.add_argument("--markets", default="KOSPI,KOSDAQ")
    bootstrap_parser.add_argument("--max-stocks", type=_parse_bootstrap_max_stocks, default=200)
    bootstrap_parser.add_argument("--workers", type=int, default=4)
    replay = bootstrap_parser.add_mutually_exclusive_group()
    replay.add_argument(
        "--history-years", type=int, choices=range(1, 6),
        help="replay 12 mature KOSPI month ends per year, use --max-stocks 0 for all listings",
    )
    replay.add_argument(
        "--offsets",
        help="comma-separated trading sessions before the latest date",
    )
    bootstrap_parser.add_argument("--min-score", type=float, default=45.0)
    bootstrap_parser.add_argument("--top-per-offset", type=int, default=15)
    bootstrap_parser.add_argument(
        "--low-zone-all", action="store_true",
        help="record every historical Stage 1 passing low-zone stock without score/flow/sector cuts",
    )
    bootstrap_parser.add_argument("--summary-output", type=Path)
    bootstrap_parser.add_argument(
        "--public-prices-dir", type=Path,
        help="local YYYYMMDD.csv.gz price archive, falls back to --source when absent",
    )
    bootstrap_parser.add_argument(
        "--reset", action="store_true",
        help="replace the bootstrap ledger with newly collected records",
    )
    bootstrap_parser.add_argument("--cache-dir", type=Path)
    bootstrap_parser.add_argument(
        "--source", choices=("auto", "naver", "krx"), default="auto"
    )
    bootstrap_parser.add_argument("--date", type=date.fromisoformat)
    bootstrap_parser.add_argument("--force", action="store_true", help="allow research commands during KRX hours")
    research_parser = subparsers.add_parser(
        "research-cycle", help="evaluate matured picks, train ML, and append a research journal row"
    )
    research_parser.add_argument(
        "--cycle-type", choices=("post_close", "weekend", "holiday"), required=True
    )
    research_parser.add_argument("--radar", type=Path, default=Path("data/radar_snapshot.json"))
    research_parser.add_argument("--t0", type=Path, default=Path("data/t0_pattern_snapshot.json"))
    research_parser.add_argument("--peak", type=Path, default=Path("data/peak_exit_snapshot.json"))
    research_parser.add_argument("--ledger", type=Path, default=Path("data/history/picks_ledger.jsonl"))
    research_parser.add_argument(
        "--bootstrap-ledger", type=Path, default=Path("data/history/bootstrap_ledger.jsonl")
    )
    research_parser.add_argument("--model", type=Path, default=Path("data/ml/model_active.json"))
    research_parser.add_argument("--ml-output", type=Path, default=Path("data/ml_snapshot.json"))
    research_parser.add_argument("--journal", type=Path, default=Path("data/history/research_journal.jsonl"))
    research_parser.add_argument("--snapshot-output", type=Path, default=Path("data/research_snapshot.json"))
    research_parser.add_argument("--cases-output", type=Path, help="60D historical neighbours (default: similar_cases.json alongside snapshot)")
    research_parser.add_argument("--report-output", type=Path, help="Korean Markdown report")
    research_parser.add_argument("--exit", type=Path, help="include same-day live exit alerts")
    research_parser.add_argument("--notify", action="store_true", help="send a changed live digest to configured channels")
    research_parser.add_argument("--skip-train", action="store_true")
    research_parser.add_argument("--force", action="store_true")
    research_parser.add_argument("--cache-dir", type=Path)
    intraday_parser = subparsers.add_parser(
        "intraday-trade", help="plan guarded orders or submit explicit KIS VTS orders"
    )
    intraday_parser.add_argument("--radar", type=Path, default=Path("data/radar_snapshot.json"))
    intraday_parser.add_argument(
        "--exit", "--exit-snapshot", dest="exit_snapshot", type=Path,
        default=Path("data/exit_snapshot.json"),
    )
    intraday_parser.add_argument(
        "--ml", "--ml-snapshot", dest="ml_snapshot", type=Path, default=Path("data/ml_snapshot.json")
    )
    intraday_parser.add_argument("--trades", type=Path, default=Path("data/history/vts_trades.jsonl"))
    intraday_parser.add_argument("--max-order-krw", type=int, default=2_000_000)
    intraday_parser.add_argument("--daily-pnl-pct", type=float)
    intraday_parser.add_argument("--execute", action="store_true", help="submit explicitly approved VTS orders")
    intraday_parser.add_argument("--force", action="store_true", help="allow execution outside KRX session for testing")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "run":
            if args.max_stocks is not None and args.max_stocks < 1:
                raise ValueError("--max-stocks must be positive")
            if args.workers < 1:
                raise ValueError("--workers must be positive")
            snapshot = run_command(
                args.input,
                args.output,
                live=args.live,
                market_date=args.date,
                markets=args.markets,
                max_stocks=args.max_stocks,
                workers=args.workers,
                full_history=args.full_history,
                cache_dir=args.cache_dir,
                source=args.source,
                min_score=args.min_score,
                min_rs=args.min_rs,
                disable_dart=args.disable_dart,
                allow_negative_flow=args.allow_negative_flow,
                max_per_sector=args.max_per_sector,
                min_price=args.min_price,
                lookup_output=args.lookup_output,
                pullback_output=args.pullback_output,
                t0_output=args.t0_output,
                peak_output=args.peak_output,
                peak_fee_bps=args.peak_fee_bps,
                peak_slippage_bps=args.peak_slippage_bps,
            )
            print(
                f"snapshot written: {args.output} "
                f"(mode={snapshot.meta.data_mode}, candidates={len(snapshot.candidates)})"
            )
            if args.lookup_output is not None:
                print(f"stock lookup written: {args.lookup_output}")
            if args.pullback_output is not None:
                print(f"pullback snapshot written: {args.pullback_output}")
            if args.t0_output is not None:
                print(f"T0 pattern snapshot written: {args.t0_output}")
            if args.peak_output is not None:
                print(f"peak exit snapshot written: {args.peak_output}")
        elif args.command == "validate-lookup":
            lookup = StockLookupSnapshot.model_validate_json(args.input.read_text(encoding="utf-8"))
            print(f"stock lookup valid: {args.input} (schema={lookup.schema_version}, stocks={len(lookup.stocks)})")
        elif args.command == "inspect":
            lookup = inspect_stock_snapshot(
                args.query, market_date=args.date, cache_dir=args.cache_dir, disable_dart=args.disable_dart,
            )
            item = lookup.stocks[0]
            print(f"{item.name} ({item.ticker}) | {item.selection_status} | 종합 {item.total_score:.1f}점 · {item.grade}등급")
            print(item.selection_summary)
            print(f"현재가 {item.current_price:,}원 ({item.change_1d_pct:+.2f}%) | 시총 {item.market_cap_eok:,}억 | {item.sector}")
            print(f"52주 저점 대비 {item.dist_from_52w_low_pct:+.1f}% | 고점 대비 {item.dist_from_52w_high_pct:+.1f}% | 거래량 비율 {item.volume_ratio_20d:.2f}배")
            relative_strength = "자료 없음" if item.relative_strength_20d_pct is None else f"{item.relative_strength_20d_pct:+.1f}%p"
            print(f"20일선 {item.ma20:,.1f}원 | 20일 평균 거래대금 {item.avg_value_20d_eok:,.1f}억 | 상대강도 {relative_strength}")
            print(f"가격 {item.scores.stage2_price:.1f} · 수급 {item.scores.stage3_flow:.1f} · 촉매 {item.scores.stage4_catalyst:.1f}")
            print(f"20일 외인 {item.flow_20d.foreign_eok:+.2f}억 · 기관 {item.flow_20d.inst_eok:+.2f}억 | 5일 합산 {item.smart_money_5d_eok:+.2f}억")
            for reason in item.evidence_reasons:
                print(f"근거: {reason}")
            for reason in dict.fromkeys([*item.stage1_failed_reasons, *item.risk_notes]):
                print(f"위험: {reason}")
            if args.output is not None:
                write_lookup_snapshot(lookup, args.output)
                print(f"stock lookup written: {args.output}")
        elif args.command == "validate":
            snapshot = validate_command(args.input)
            print(
                f"snapshot valid: {args.input} "
                f"(schema={snapshot.schema_version}, candidates={len(snapshot.candidates)})"
            )
        elif args.command == "validate-pullback":
            snapshot = validate_pullback_command(args.input)
            print(
                f"pullback snapshot valid: {args.input} "
                f"(schema={snapshot.schema_version}, candidates={len(snapshot.candidates)})"
            )
        elif args.command == "validate-t0":
            snapshot = validate_t0_command(args.input)
            print(
                f"T0 pattern snapshot valid: {args.input} "
                f"(schema={snapshot.schema_version}, candidates={len(snapshot.matched_low_candidates)})"
            )
        elif args.command == "validate-peak":
            snapshot = validate_peak_command(args.input)
            print(
                f"peak exit snapshot valid: {args.input} "
                f"(schema={snapshot.schema_version}, radar_items={len(snapshot.peak_radar_items)})"
            )
        elif args.command == "exit":
            snapshot = exit_command(
                args.output,
                live=args.live,
                watchlist_path=args.watchlist,
                market_date=args.date,
                cache_dir=args.cache_dir,
                disable_dart=args.disable_dart,
            )
            print(
                f"exit snapshot written: {args.output} "
                f"(mode={snapshot.meta.data_mode}, positions={len(snapshot.positions)})"
            )
        elif args.command == "validate-exit":
            snapshot = validate_exit_command(args.input)
            print(
                f"exit snapshot valid: {args.input} "
                f"(schema={snapshot.schema_version}, positions={len(snapshot.positions)})"
            )
        elif args.command == "kis-sync":
            result = kis_sync_command(
                args.watchlist,
                preset=args.preset,
                market_date=args.date,
                replace_all=args.replace_all,
                dry_run=args.dry_run,
            )
            print(
                f"KIS sync {result['status']} | holdings={result['holdings']} | "
                f"added={result['added']} updated={result['updated']} removed={result['removed']}"
            )
        elif args.command == "exit-check":
            snapshot = exit_check_command(
                args.query,
                args.buy_price,
                args.buy_date,
                preset=args.preset,
                shares=args.shares,
                output_path=args.output,
                market_date=args.date,
                cache_dir=args.cache_dir,
                disable_dart=args.disable_dart,
            )
            position = snapshot.positions[0]
            print(
                f"{position.name} ({position.ticker}) | {position.status} | "
                f"수익률 {position.return_pct:+.2f}% | 방어 손절가 {position.suggested_stop_price:,}원"
            )
            print(position.action_label)
            for reason in position.reasons:
                print(f"- {reason}")
            if args.output is not None:
                print(f"exit snapshot written: {args.output}")
        elif args.command == "track":
            inserted, evaluated = track_command(
                args.snapshot,
                args.ledger,
                allow_sample=args.allow_sample,
                evaluate=args.evaluate,
                market_date=args.date,
                cache_dir=args.cache_dir,
            )
            print(f"ledger updated: {args.ledger} (upserted={inserted}, evaluated={evaluated})")
        elif args.command == "ml-train":
            if _research_intraday_blocked(args.force):
                print("ml-train blocked during KRX trading hours; use --force or RADAR_ALLOW_INTRADAY_RESEARCH=1")
                return 0
            snapshot = ml_train_command(
                args.snapshot,
                args.ledger,
                args.model,
                args.output,
                bootstrap_ledger_path=args.bootstrap_ledger,
            )
            print(
                f"ML snapshot written: {args.output} "
                f"(status={snapshot.meta.model_status}, verdict={snapshot.meta.promotion_verdict})"
            )
        elif args.command == "ml-export-qlib":
            manifest = export_qlib_research_dataset(
                args.ledger,
                args.output,
                bootstrap_ledger_path=args.bootstrap_ledger,
                train_fraction=args.train_fraction,
                as_of=args.date,
                min_live_only_samples=args.min_live_only_samples,
            )
            print(
                f"Qlib research dataset written: {args.output} "
                f"(rows={manifest['row_count']}, train={manifest['train_row_count']}, "
                f"validation={manifest['validation_row_count']})"
            )
        elif args.command == "ml-bootstrap":
            if _research_intraday_blocked(args.force):
                print("ml-bootstrap blocked during KRX trading hours; use --force or RADAR_ALLOW_INTRADAY_RESEARCH=1")
                return 0
            count = run_ml_bootstrap(
                output_path=args.output,
                markets=args.markets,
                max_stocks=args.max_stocks,
                workers=args.workers,
                offsets=args.offsets,
                history_years=args.history_years,
                min_score=args.min_score,
                top_per_offset=args.top_per_offset,
                cache_dir=args.cache_dir,
                source=args.source,
                market_date=args.date,
                reset=args.reset,
                low_zone_all=args.low_zone_all,
                summary_output=args.summary_output,
                public_prices_dir=args.public_prices_dir,
            )
            print(f"ML bootstrap ledger updated: {args.output} (upserted={count})")
            if args.summary_output is not None:
                print(f"ML bootstrap summary written: {args.summary_output}")
        elif args.command == "research-cycle":
            result = research_cycle_command(
                cycle_type=args.cycle_type,
                radar_path=args.radar,
                t0_path=args.t0,
                peak_path=args.peak,
                ledger_path=args.ledger,
                bootstrap_ledger_path=args.bootstrap_ledger,
                model_path=args.model,
                ml_output_path=args.ml_output,
                journal_path=args.journal,
                snapshot_output_path=args.snapshot_output,
                cases_output_path=args.cases_output,
                report_path=args.report_output,
                exit_path=args.exit,
                notify=args.notify,
                skip_train=args.skip_train,
                force=args.force,
                cache_dir=args.cache_dir,
            )
            if result["status"] == "BLOCKED_INTRADAY":
                print("research-cycle blocked during KRX trading hours; use --force or RADAR_ALLOW_INTRADAY_RESEARCH=1")
                return 0
            print(
                f"research cycle {result['status']} | report={result['report']} "
                f"| notifications={result['delivery']}"
            )
        elif args.command == "intraday-trade":
            result = run_intraday_trade(
                radar_path=args.radar,
                exit_path=args.exit_snapshot,
                ml_path=args.ml_snapshot,
                trades_path=args.trades,
                execute=args.execute,
                force=args.force,
                max_order_krw=args.max_order_krw,
                daily_pnl_pct=args.daily_pnl_pct,
            )
            print(
                f"intraday trade {result['status']} | recorded={result['recorded']} | "
                f"planned={len(result.get('trades', []))}"
            )
            if result["status"] == "RECONCILIATION_REQUIRED":
                return 1
        elif args.command == "health":
            report = health_command(
                args.data_dir, args.output, max_age_hours=args.max_age_hours
            )
            print(f"pipeline health written: {args.output} | {report.overall_status} | {report.summary}")
            if args.strict and report.overall_status == "ERROR":
                return 1
        elif args.command == "validate-health":
            report = validate_health_command(args.path)
            print(
                f"pipeline health valid: {args.path} "
                f"(status={report.overall_status}, files={len(report.files)})"
            )
        else:
            snapshot = validate_ml_command(args.input)
            print(
                f"ML snapshot valid: {args.input} "
                f"(schema={snapshot.schema_version}, predictions={len(snapshot.predictions)})"
            )
    except (OSError, ValidationError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        print(f"k_bottom_radar: {exc}", file=sys.stderr)
        return 2
    return 0

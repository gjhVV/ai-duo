"""Command-line entry points for snapshot generation and contract validation."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Sequence

from pydantic import ValidationError

from .analysis.backtest import run_backtest
from .analysis.retrospective import analyze_retrospective, classify_reference_groups
from .collectors.cache import JsonCache
from .collectors.naver import NaverCollector
from .config import RadarConfig
from .exit_models import ExitSnapshot, Watchlist, WatchlistPosition
from .exit_monitor import build_exit_snapshot, resolve_ticker_query
from .ml.ledger import (
    append_snapshot_to_ledger,
    evaluate_ledger_outcomes,
    load_ledger,
)
from .ml.bootstrap import run_ml_bootstrap
from .ml.trainer import train_and_predict
from .ml_models import MLSnapshot
from .models import CandidateStock, RadarSnapshot
from .pipeline import (
    _passes_candidate_cutoffs,
    _smart_money_flow_totals,
    build_live_bundle,
    passes_smart_flow_cutoff,
)
from .screener import grade_for_score, score_candidate
from .screener.stage3_flow import flow_price_divergence_detected


SAMPLE_PATH = Path(__file__).resolve().parents[2] / "data" / "radar_snapshot.sample.json"
EXIT_SAMPLE_PATH = Path(__file__).resolve().parents[2] / "data" / "exit_snapshot.sample.json"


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
        raw_scores = analysis["scores"]
        scores = {
            "stage2_price": round(raw_scores["stage2_price"] / 30 * weights["stage2_price"], 1),
            "stage3_flow": round(raw_scores["stage3_flow"] / 35 * weights["stage3_flow"], 1),
            "stage4_catalyst": round(raw_scores["stage4_catalyst"] / 35 * weights["stage4_catalyst"], 1),
        }
        total = round(sum(scores.values()), 1)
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
        evidence_reasons = list(analysis["evidence_reasons"])
        event_summary = str(stock.get("shareholder_event_summary", "") or "").strip()
        if stock.get("shareholder_event") and event_summary:
            dart_reason = f"DART 공시: {event_summary}"
            event_reason_index = next(
                (
                    index for index, reason in enumerate(evidence_reasons)
                    if "주주환원/공시 촉매" in reason
                ),
                None,
            )
            if event_reason_index is not None:
                evidence_reasons[event_reason_index] = dart_reason
            elif len(evidence_reasons) < 4:
                evidence_reasons.append(dart_reason)
            elif evidence_reasons:
                evidence_reasons[-1] = dart_reason
        risk_notes = list(analysis["risk_notes"])
        relative_strength = stock.get("relative_strength_20d_pct")
        try:
            relative_strength = float(relative_strength) if relative_strength is not None else None
        except (TypeError, ValueError):
            relative_strength = None
        if relative_strength is not None and math.isfinite(relative_strength):
            if relative_strength >= 3.0:
                evidence_reasons.append(
                    f"지수 대비 초과강세: 20D 상대강도 +{relative_strength:.1f}%p"
                )
            if relative_strength <= -5.0:
                risk_notes.append(
                    f"지수 대비 약세 주의: 20D 상대강도 {relative_strength:.1f}%p"
                )
        twenty_day_flow, five_day_flow = _smart_money_flow_totals(stock)
        if twenty_day_flow <= 0 < five_day_flow:
            guidance = "20일 누적 수급은 음수이나 최근 5거래일 외인·기관 순매수로 반전 초입"
            if guidance not in risk_notes:
                risk_notes.append(guidance)
        candidate.update(
            {
                "scores": scores,
                "total_score": total,
                "grade": grade_for_score(total),
                "stage1_checks": analysis["stage1_checks"],
                "evidence_reasons": evidence_reasons,
                "risk_notes": risk_notes,
            }
        )
        prepared.append(candidate)
    prepared.sort(key=lambda candidate: candidate["total_score"], reverse=True)
    if active_config.max_candidates_per_sector > 0:
        sector_counts: dict[str, int] = {}
        diverse: list[dict] = []
        for candidate in prepared:
            sector = str(candidate.get("sector") or "업종 미분류").strip() or "업종 미분류"
            if sector_counts.get(sector, 0) >= active_config.max_candidates_per_sector:
                continue
            sector_counts[sector] = sector_counts.get(sector, 0) + 1
            diverse.append(candidate)
        prepared = diverse
    prepared = prepared[:20]
    for rank, candidate in enumerate(prepared, start=1):
        candidate["rank"] = rank

    market_date = bundle.get("market_date") or datetime.now().date().isoformat()
    data_mode = bundle.get("data_mode", "sample")
    universe_count = int(bundle.get("universe_count", len(stocks)))
    if universe_count < len(stocks):
        raise ValueError("universe_count cannot be smaller than the collected stocks array")
    return RadarSnapshot.model_validate(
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
    disable_dart: bool = False,
    allow_negative_flow: bool = False,
    max_per_sector: int | None = None,
    min_price: int | None = None,
) -> RadarSnapshot:
    """Run a prepared bundle, validate a snapshot, or use the sample fixture.

    ``--input`` may be a pipeline bundle (``stocks``/retrospective/backtest
    inputs) or a prebuilt snapshot. Without it, the bundled fixture is written
    unchanged and remains marked ``sample``.
    """
    if min_score is not None and (not math.isfinite(min_score) or min_score < 0):
        raise ValueError("min_score must be a finite number greater than or equal to zero")
    if workers < 1:
        raise ValueError("workers must be positive")
    if min_price is not None and min_price < 0:
        raise ValueError("min_price must be zero or a positive integer")
    active_config = RadarConfig.from_env()
    if max_per_sector is not None:
        if max_per_sector < 0:
            raise ValueError("max_per_sector must be zero or a positive integer")
        active_config = replace(active_config, max_candidates_per_sector=max_per_sector)
    if allow_negative_flow:
        active_config = replace(active_config, require_positive_smart_flow=False)
    if min_price is not None:
        active_config = replace(active_config, min_price_won=min_price)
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
            snapshot = _build_snapshot(
                payload, min_score=min_score, config=active_config,
                max_per_sector=max_per_sector,
            )
        else:
            snapshot = RadarSnapshot.model_validate(payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    temporary.write_text(snapshot.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    return snapshot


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
    run_parser.add_argument("--cache-dir", type=Path, help="live response cache directory")
    run_parser.add_argument(
        "--source", choices=("auto", "naver", "krx"), default="auto",
        help="live data source (auto uses Naver directly without KRX credentials)",
    )
    run_parser.add_argument(
        "--disable-dart", action="store_true", help="skip OpenDART even when an API key is configured"
    )
    validate_parser = subparsers.add_parser("validate", help="validate a snapshot JSON file")
    validate_parser.add_argument("--input", type=Path, required=True, help="snapshot JSON path")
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
    validate_ml_parser = subparsers.add_parser("validate-ml", help="validate an ML snapshot")
    validate_ml_parser.add_argument("--input", type=Path, default=Path("data/ml_snapshot.json"))
    bootstrap_parser = subparsers.add_parser(
        "ml-bootstrap", help="replay historical screener cutoffs into the bootstrap ledger"
    )
    bootstrap_parser.add_argument(
        "--output", type=Path, default=Path("data/history/bootstrap_ledger.jsonl")
    )
    bootstrap_parser.add_argument("--markets", default="KOSPI,KOSDAQ")
    bootstrap_parser.add_argument("--max-stocks", type=int, default=200)
    bootstrap_parser.add_argument("--workers", type=int, default=4)
    bootstrap_parser.add_argument(
        "--offsets", default="70,90,110,130,150,170,190,210",
        help="comma-separated trading sessions before the latest date",
    )
    bootstrap_parser.add_argument("--min-score", type=float, default=45.0)
    bootstrap_parser.add_argument("--top-per-offset", type=int, default=15)
    bootstrap_parser.add_argument(
        "--reset", action="store_true",
        help="replace the bootstrap ledger with newly collected records",
    )
    bootstrap_parser.add_argument("--cache-dir", type=Path)
    bootstrap_parser.add_argument(
        "--source", choices=("auto", "naver", "krx"), default="auto"
    )
    bootstrap_parser.add_argument("--date", type=date.fromisoformat)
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
                disable_dart=args.disable_dart,
                allow_negative_flow=args.allow_negative_flow,
                max_per_sector=args.max_per_sector,
                min_price=args.min_price,
            )
            print(
                f"snapshot written: {args.output} "
                f"(mode={snapshot.meta.data_mode}, candidates={len(snapshot.candidates)})"
            )
        elif args.command == "validate":
            snapshot = validate_command(args.input)
            print(
                f"snapshot valid: {args.input} "
                f"(schema={snapshot.schema_version}, candidates={len(snapshot.candidates)})"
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
        elif args.command == "ml-bootstrap":
            count = run_ml_bootstrap(
                output_path=args.output,
                markets=args.markets,
                max_stocks=args.max_stocks,
                workers=args.workers,
                offsets=args.offsets,
                min_score=args.min_score,
                top_per_offset=args.top_per_offset,
                cache_dir=args.cache_dir,
                source=args.source,
                market_date=args.date,
                reset=args.reset,
            )
            print(f"ML bootstrap ledger updated: {args.output} (upserted={count})")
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

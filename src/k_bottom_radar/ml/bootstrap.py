"""Leakage-safe historical pick replay for ML cold-start bootstrap."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
import logging
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ..collectors.cache import JsonCache
from ..collectors.krx import KRXCollector
from ..collectors.naver import NaverCollector, WICS_UPJONG_NAMES
from ..config import RadarConfig
from ..ml_models import LedgerEntry, MLFeatureVector
from ..pipeline import (
    FULL_TREND_MAX_PAGES,
    WON_PER_EOK,
    _assign_sector_context,
    _daily_rows,
    _flow_rows,
    _is_common_stock,
    _market_cap_eok,
    _latest_market_master,
    _market_allocations,
    _sample_market_master,
    _selected_markets,
    _build_stock_features,
    _collect_market_index_histories,
    _combined_market_regime,
    _indexes_as_of,
    market_regime_score,
    relative_strength_20d_pct,
    _passes_candidate_cutoffs,
    passes_smart_flow_cutoff,
)
from ..screener import grade_for_score, score_candidate
from .ledger import _atomic_write, score_future_bars, upsert_ledger_entries


DEFAULT_OFFSETS = (70, 90, 110, 130, 150, 170, 190, 210)
BOOTSTRAP_HISTORY_DAYS = 550


def parse_offsets(value: str | Iterable[int]) -> tuple[int, ...]:
    """Parse positive unique trading-session offsets in caller order."""
    if isinstance(value, str):
        try:
            offsets = tuple(int(item.strip()) for item in value.split(",") if item.strip())
        except ValueError as exc:
            raise ValueError("offsets must be comma-separated positive integers") from exc
    else:
        offsets = tuple(int(item) for item in value)
    if not offsets or any(offset <= 0 for offset in offsets):
        raise ValueError("at least one positive trading-session offset is required")
    if len(set(offsets)) != len(offsets):
        raise ValueError("offsets must not contain duplicates")
    return offsets


def _feature_vector(stock: Mapping[str, Any]) -> MLFeatureVector:
    flow = stock.get("flow_20d")
    flow = flow if isinstance(flow, Mapping) else {}
    sector = stock.get("sector_context")
    sector = sector if isinstance(sector, Mapping) else {}
    return MLFeatureVector(
        dist_from_52w_low_pct=float(stock.get("dist_from_52w_low_pct", 0.0)),
        dist_from_52w_high_pct=float(stock.get("dist_from_52w_high_pct", 0.0)),
        volume_ratio_20d=max(0.0, float(stock.get("volume_ratio_20d", 0.0))),
        smart_money_mcap_pct=float(flow.get("smart_money_mcap_pct", 0.0)),
        twin_buy_days=float(flow.get("twin_buy_days", 0.0)),
        divergence_detected=float(bool(flow.get("divergence_detected", False))),
        catchup_gap_pct=float(sector.get("catchup_gap_pct", 0.0)),
        leader_dist_52w_high_pct=float(sector.get("leader_dist_52w_high_pct", -100.0)),
        pbr=None,
        roe_pct=None,
        debt_ratio_pct=None,
        op_margin_pct=None,
        relative_strength_20d_pct=(
            float(stock["relative_strength_20d_pct"])
            if stock.get("relative_strength_20d_pct") is not None else None
        ),
        market_regime_score=(
            float(stock["market_regime_score"])
            if stock.get("market_regime_score") is not None else None
        ),
        avg_range_20d_pct=(
            float(stock["avg_range_20d_pct"])
            if stock.get("avg_range_20d_pct") is not None else None
        ),
        vol_dryup_10_60_ratio=(
            float(stock["vol_dryup_10_60_ratio"])
            if stock.get("vol_dryup_10_60_ratio") is not None else None
        ),
        ma20_gap_pct=(
            float(stock["ma20_gap_pct"]) if stock.get("ma20_gap_pct") is not None else None
        ),
        ma20_slope_pct=(
            float(stock["ma20_slope_pct"]) if stock.get("ma20_slope_pct") is not None else None
        ),
        vol_breakout_10d=(
            float(stock["vol_breakout_10d"])
            if stock.get("vol_breakout_10d") is not None else None
        ),
        t0_match_score=(
            float(stock["t0_match_score"])
            if stock.get("t0_match_score") is not None else None
        ),
    )


def _masked_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Keep static listing metadata while neutralizing all current fundamentals."""
    result = dict(profile)
    for field in ("pbr", "roe_pct", "debt_ratio_pct", "op_margin_pct"):
        result[field] = None
    result.update(
        {
            # Missing historical statements must not reject a historical pick
            # based on today's debt/earnings values.
            "debt_ratio_pct": 0.0,
            "earnings_turnaround": False,
            "quarterly_turnaround": False,
            "yoy_op_profit_growth_pct": None,
            "op_margin_change_qoq_pct": None,
            "consecutive_operating_loss_years": 0,
            "capital_impaired": False,
            "overhang_safe": True,
            "is_common_stock": bool(profile.get("is_common_stock", True)),
            "security_type": profile.get("security_type", "common"),
            "normal_listing": bool(profile.get("normal_listing", True)),
        }
    )
    # Current list market capitalization is not a historical observation. Use
    # only market-cap values embedded in daily bars at each cutoff.
    for field in ("market_cap", "market_cap_eok"):
        result.pop(field, None)
    return result


def _industry_name(
    industry_code: str, industry_map: Mapping[str, str] | None = None
) -> str | None:
    code = str(industry_code or "").strip()
    if not code:
        return None
    normalized = code.lstrip("0") or "0"
    mapping = industry_map if isinstance(industry_map, Mapping) else {}
    return (
        mapping.get(code)
        or mapping.get(normalized)
        or mapping.get(code.zfill(4))
        or WICS_UPJONG_NAMES.get(code)
        or WICS_UPJONG_NAMES.get(normalized)
        or WICS_UPJONG_NAMES.get(code.zfill(3))
    )


def _fill_missing_historical_market_caps(
    daily: list[dict[str, Any]], naver_row: Mapping[str, Any]
) -> None:
    """Estimate missing historical market caps from current shares outstanding.

    Naver's chart API sometimes omits daily ``market_cap``. The current list
    capitalization and latest close provide an implied share count, which is
    then applied to each historical close. Existing positive bar values stay
    untouched, including KRX's historical capitalization series.
    """
    if not daily:
        return
    latest_close = float(daily[-1].get("close") or 0.0)
    current_cap_won = None
    market_cap_eok = _finite_number(naver_row.get("market_cap_eok"))
    if market_cap_eok is not None and market_cap_eok > 0:
        current_cap_won = market_cap_eok * WON_PER_EOK
    else:
        market_cap = _finite_number(naver_row.get("market_cap"))
        if market_cap is not None and market_cap > 0:
            current_cap_won = market_cap if market_cap >= WON_PER_EOK else market_cap * WON_PER_EOK
    if current_cap_won is None or latest_close <= 0:
        return
    implied_shares = current_cap_won / latest_close
    for bar in daily:
        existing = _finite_number(bar.get("market_cap"))
        if existing is not None and existing > 0:
            continue
        close = float(bar.get("close") or 0.0)
        if close > 0:
            bar["market_cap"] = implied_shares * close


def _finite_number(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _historical_replay_checks(
    daily: Sequence[Mapping[str, Any]],
    offsets: Sequence[int],
    naver_row: Mapping[str, Any],
    config: RadarConfig,
) -> list[dict[str, Any]]:
    """Check historical Stage 1 and low-zone membership from bars alone."""
    checks: list[dict[str, Any]] = []
    for offset in offsets:
        anchor_index = len(daily) - offset - 1
        if anchor_index < 60 or anchor_index + 60 >= len(daily):
            continue
        as_of = daily[:anchor_index + 1]
        trailing20 = as_of[-20:]
        if len(trailing20) < 20:
            continue
        market_cap_eok = _market_cap_eok(as_of, naver_row)
        avg_value_20d_eok = (
            sum(float(row.get("trading_value", 0.0)) for row in trailing20)
            / 20 / WON_PER_EOK
        )
        passed_stage1 = (
            market_cap_eok >= config.min_market_cap_eok
            and avg_value_20d_eok >= config.min_avg_value_20d_eok
        )
        recent252 = as_of[-252:]
        close = float(as_of[-1].get("close", 0.0))
        low = min(float(row.get("low", close)) for row in recent252)
        high = max(float(row.get("high", close)) for row in recent252)
        dist_low = (close / low - 1) * 100 if low > 0 else 0.0
        dist_high = (close / high - 1) * 100 if high > 0 else 0.0
        checks.append({
            "offset": offset,
            "anchor_index": anchor_index,
            "anchor_day": as_of[-1]["date"],
            "stage1_passed": passed_stage1,
            "low_zone": 2.0 <= dist_low <= 35.0 and dist_high <= -25.0,
        })
    return checks


def _resolve_source(source: str, krx_collector: Any | None) -> str:
    if source not in {"auto", "naver", "krx"}:
        raise ValueError("source must be auto, naver, or krx")
    if source != "auto":
        return source
    has_credentials = bool(
        (os.getenv("KRX_ID") or "").strip() and (os.getenv("KRX_PW") or "").strip()
    )
    return "krx" if krx_collector is not None or has_credentials else "naver"


def _collect_bootstrap_entries(
    *,
    markets: str | Iterable[str],
    max_stocks: int | None,
    workers: int,
    offsets: Sequence[int],
    min_score: float,
    top_per_offset: int,
    market_date: date | datetime | str | None,
    cache_dir: str | Path | None,
    source: str,
    krx_collector: Any | None,
    naver_collector: Any | None,
    config: RadarConfig | None,
    low_zone_all: bool = False,
    summary_periods: dict[int, list[LedgerEntry]] | None = None,
) -> list[LedgerEntry]:
    if low_zone_all:
        # The all-zone replay is defined over the full listing master. Avoid
        # introducing a universe sample or per-offset top-N selection bias.
        max_stocks = None
    if max_stocks is not None and max_stocks < 1:
        raise ValueError("max_stocks must be positive or zero for all")
    if workers < 1 or top_per_offset < 0:
        raise ValueError("workers must be positive and top_per_offset non-negative")
    if not math.isfinite(min_score) or min_score < 0:
        raise ValueError("min_score must be finite and non-negative")
    active_config = config or RadarConfig.from_env()
    if active_config.max_candidates_per_sector < 0:
        raise ValueError("max_candidates_per_sector must be zero or a positive integer")
    selected_markets = _selected_markets(markets)
    active_source = _resolve_source(source, krx_collector)
    cache = JsonCache(cache_dir or active_config.cache_dir)
    naver = naver_collector or NaverCollector(cache=cache)
    krx = (krx_collector or KRXCollector(cache=cache)) if active_source == "krx" else None

    requested_day = (
        market_date.date() if isinstance(market_date, datetime)
        else date.fromisoformat(market_date) if isinstance(market_date, str)
        else market_date
    )
    if active_source == "krx":
        end_day, all_master = _latest_market_master(krx, requested_day)
        selected_master = [
            dict(row) for row in all_master
            if str(row.get("market", "")).upper() in selected_markets
        ]
        master = _sample_market_master(selected_master, selected_markets, max_stocks)
    else:
        end_day = requested_day or date.today()
        allocations = _market_allocations(selected_markets, max_stocks)
        master_rows: list[dict[str, Any]] = []
        if allocations is not None and len(selected_markets) > 1:
            for market in selected_markets:
                per_market = allocations[market]
                if per_market <= 0:
                    continue
                page_options = {"max_pages": max(1, math.ceil(per_market / 100))}
                master_rows.extend(
                    dict(row) for row in naver.get_market_master(end_day, (market,), **page_options)
                    if str(row.get("market", "")).upper() == market
                )
        else:
            page_options = {
                "max_pages": (
                    1000 if max_stocks is None else max(1, math.ceil(max_stocks / 100))
                )
            }
            master_rows = [
                dict(row) for row in naver.get_market_master(end_day, selected_markets, **page_options)
                if str(row.get("market", "")).upper() in selected_markets
            ]
        master = _sample_market_master(master_rows, selected_markets, max_stocks)
    if not master:
        raise ValueError("no market listings available for bootstrap replay")

    if active_source == "naver":
        naver_by_ticker = {str(row.get("ticker", "")).zfill(6): dict(row) for row in master}
    else:
        naver_by_ticker: dict[str, dict[str, Any]] = {}
        allocations = _market_allocations(selected_markets, max_stocks)
        for market in selected_markets:
            per_market = allocations[market] if allocations is not None else None
            options: dict[str, Any] = {"cache_date": end_day}
            if per_market is not None:
                options["max_pages"] = max(1, math.ceil(per_market / 100))
            try:
                for row in naver.get_market_stocks(market, **options):
                    if isinstance(row, Mapping) and row.get("ticker"):
                        naver_by_ticker[str(row["ticker"]).zfill(6)] = dict(row)
            except Exception:
                continue

    primary = krx if active_source == "krx" else naver
    start_day = end_day - timedelta(days=BOOTSTRAP_HISTORY_DAYS)
    index_histories = _collect_market_index_histories(
        primary, start_day, end_day, logging.getLogger(__name__)
    )
    get_industry_map = getattr(naver, "get_industry_map", None)
    try:
        industry_map = get_industry_map(end_day) if callable(get_industry_map) else {}
    except Exception:
        industry_map = {}

    masters = []
    for master_row in master:
        ticker = str(master_row.get("ticker", "")).zfill(6)
        name = str(master_row.get("name") or ticker)
        if _is_common_stock(name, master_row):
            masters.append(master_row)

    def collect_one(master_row: dict[str, Any]) -> dict[str, Any] | None:
        ticker = str(master_row.get("ticker", "")).zfill(6)
        naver_row = naver_by_ticker.get(ticker, {})
        try:
            daily = _daily_rows(primary.get_daily_market_data(ticker, start_day, end_day))
            _fill_missing_historical_market_caps(daily, naver_row)
            if len(daily) < min(offsets) + 61:
                return None
            replay_checks = _historical_replay_checks(
                daily, offsets, naver_row, active_config
            )
            stage1_checks = [row for row in replay_checks if row["stage1_passed"]]
            if not stage1_checks:
                return None
            trend_checks = (
                [row for row in stage1_checks if row["low_zone"]]
                if low_zone_all else stage1_checks
            )
            flows: dict[date, dict[str, float]] = {}
            if trend_checks:
                oldest = max(trend_checks, key=lambda row: row["offset"])
                max_matched_offset = int(oldest["offset"])
                oldest_anchor_day = oldest["anchor_day"]
                trend_start = max(start_day, oldest_anchor_day - timedelta(days=45))
                needed_pages = min(
                    FULL_TREND_MAX_PAGES,
                    max(1, math.ceil((max_matched_offset + 30) / 50)),
                )
                if active_source == "naver":
                    flow_rows = primary.get_investor_trading_value(
                        ticker, trend_start, end_day, max_pages=needed_pages
                    )
                else:
                    flow_rows = primary.get_investor_trading_value(
                        ticker, trend_start, end_day
                    )
                flows = _flow_rows(flow_rows)
            try:
                raw_profile = naver.get_stock_profile(ticker, cache_date=end_day)
                profile = dict(raw_profile) if isinstance(raw_profile, Mapping) else {}
            except Exception:
                profile = {}
            industry_code = str(profile.get("industry_code") or "").strip()
            if (
                not profile.get("sector") or profile.get("sector") == "업종 미분류"
            ) and industry_code and isinstance(industry_map, Mapping):
                profile["sector"] = (
                    _industry_name(industry_code, industry_map) or f"업종#{industry_code}"
                )
            profile.setdefault("name", master_row.get("name"))
            profile.setdefault("sector", naver_row.get("sector") or "업종 미분류")
            profile.setdefault("security_type", "common")
            profile.setdefault("is_common_stock", True)
            return {
                "master": master_row,
                "daily": daily,
                "flows": flows,
                "profile": _masked_profile(profile),
                "naver_row": {},
            }
        except Exception:
            return None

    if workers == 1:
        collected = [collect_one(row) for row in masters]
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ml-bootstrap") as pool:
            collected = list(pool.map(collect_one, masters))
    raw_entries = [item for item in collected if item is not None]

    generated: list[LedgerEntry] = []
    for offset in offsets:
        historical: list[dict[str, Any]] = []
        for entry in raw_entries:
            daily = entry["daily"]
            anchor_index = len(daily) - offset - 1
            if anchor_index < 60 or anchor_index + 60 >= len(daily):
                continue
            anchor_day = daily[anchor_index]["date"]
            regime = _combined_market_regime(_indexes_as_of(index_histories, anchor_day))
            stock = _build_stock_features(
                entry["master"], daily, entry["flows"], entry["profile"], entry["naver_row"],
                end_index=anchor_index,
                index_histories=index_histories,
                regime_score=market_regime_score(regime),
            )
            if stock is not None:
                stock["relative_strength_20d_pct"] = relative_strength_20d_pct(
                    daily,
                    index_histories,
                    str(entry["master"].get("market", "KOSPI")),
                    end_index=anchor_index,
                )
            if stock is not None:
                historical.append({"entry": entry, "stock": stock, "anchor_index": anchor_index})
        _assign_sector_context(historical)
        picks: list[LedgerEntry] = []
        for item in historical:
            entry = item["entry"]
            daily = entry["daily"]
            anchor = item["anchor_index"]
            stock = item["stock"]
            analysis = score_candidate(stock, active_config)
            if not analysis["passed"]:
                continue
            if low_zone_all:
                if not (
                    2.0 <= float(stock.get("dist_from_52w_low_pct", -1.0)) <= 35.0
                    and float(stock.get("dist_from_52w_high_pct", 0.0)) <= -25.0
                ):
                    continue
            else:
                score = float(analysis["total_score"])
                if not _passes_candidate_cutoffs(stock, score, active_config, min_score=min_score):
                    continue
                if not passes_smart_flow_cutoff(stock, active_config):
                    continue
            score = float(analysis["total_score"])
            entry_price = float(daily[anchor]["close"])
            future = daily[anchor + 1:anchor + 61]
            if len(future) < 60:
                continue
            outcome = score_future_bars(entry_price, future)
            kospi = index_histories.get("KOSPI", {})
            benchmark_start = kospi.get(daily[anchor]["date"])
            benchmark_end = kospi.get(daily[anchor + 60]["date"])
            benchmark_return = (
                round((benchmark_end / benchmark_start - 1) * 100, 4)
                if (
                    benchmark_start is not None
                    and benchmark_end is not None
                    and benchmark_start > 0
                )
                else None
            )
            picks.append(
                LedgerEntry(
                    market_date=daily[anchor]["date"],
                    ticker=str(stock["ticker"]).zfill(6),
                    name=str(stock["name"]),
                    data_mode="live",
                    entry_price=entry_price,
                    rule_score=score,
                    grade=grade_for_score(score),
                    features=_feature_vector(stock),
                    **outcome,
                    benchmark_return_60d_pct=benchmark_return,
                    evaluated_20d_at=daily[anchor + 20]["date"],
                    evaluated_60d_at=daily[anchor + 60]["date"],
                )
            )
        picks.sort(key=lambda item: item.rule_score, reverse=True)
        if not low_zone_all and active_config.max_candidates_per_sector > 0:
            sector_for_ticker = {
                str(item["stock"]["ticker"]): (
                    str(item["stock"].get("sector") or "업종 미분류").strip()
                    or "업종 미분류"
                )
                for item in historical
            }
            sector_counts: dict[str, int] = {}
            capped: list[LedgerEntry] = []
            for pick in picks:
                sector = sector_for_ticker.get(pick.ticker, "업종 미분류")
                if sector_counts.get(sector, 0) >= active_config.max_candidates_per_sector:
                    continue
                sector_counts[sector] = sector_counts.get(sector, 0) + 1
                capped.append(pick)
            picks = capped
        selected_picks = picks if low_zone_all or top_per_offset == 0 else picks[:top_per_offset]
        generated.extend(selected_picks)
        if summary_periods is not None:
            summary_periods[offset] = list(selected_picks)
    return generated


def _summary_metrics(entries: Sequence[LedgerEntry]) -> dict[str, Any]:
    count = len(entries)
    returns20 = [row.return_20d_pct for row in entries if row.return_20d_pct is not None]
    returns60 = [row.return_60d_pct for row in entries if row.return_60d_pct is not None]
    tp1 = [row.hit_tp1_60d for row in entries if row.hit_tp1_60d is not None]
    return {
        "total_samples": count,
        "hit_rate_20d_pct": round(100 * sum(value > 0 for value in returns20) / len(returns20), 2)
        if returns20 else 0.0,
        "hit_rate_60d_pct": round(100 * sum(value > 0 for value in returns60) / len(returns60), 2)
        if returns60 else 0.0,
        "tp1_hit_rate_60d_pct": round(100 * sum(tp1) / len(tp1), 2) if tp1 else 0.0,
        "avg_return_20d_pct": round(sum(returns20) / len(returns20), 4) if returns20 else 0.0,
        "avg_return_60d_pct": round(sum(returns60) / len(returns60), 4) if returns60 else 0.0,
    }


def _write_low_zone_summary(
    path: str | Path,
    summary_periods: Mapping[int, Sequence[LedgerEntry]],
) -> None:
    entries = [row for rows in summary_periods.values() for row in rows]
    t0_sorted = sorted(
        entries,
        key=lambda row: float(row.features.t0_match_score or 0.0),
    )
    quartile_size = max(1, math.ceil(len(t0_sorted) * 0.25)) if t0_sorted else 0
    bottom = t0_sorted[:quartile_size]
    top = t0_sorted[-quartile_size:] if quartile_size else []
    payload = {
        **_summary_metrics(entries),
        "offset_count": len(summary_periods),
        "t0_top_quartile_hit_rate_60d_pct": _summary_metrics(top)["hit_rate_60d_pct"],
        "t0_bottom_quartile_hit_rate_60d_pct": _summary_metrics(bottom)["hit_rate_60d_pct"],
        "periods": [
            {
                "offset": offset,
                "market_date": rows[0].market_date.isoformat() if rows else None,
                **_summary_metrics(rows),
            }
            for offset, rows in sorted(summary_periods.items())
        ],
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)


def run_ml_bootstrap(
    *,
    output_path: str | Path = "data/history/bootstrap_ledger.jsonl",
    markets: str | Iterable[str] = "KOSPI,KOSDAQ",
    max_stocks: int | None = 200,
    workers: int = 4,
    offsets: str | Iterable[int] = DEFAULT_OFFSETS,
    min_score: float = 45.0,
    top_per_offset: int = 15,
    cache_dir: str | Path | None = None,
    source: str = "auto",
    market_date: date | datetime | str | None = None,
    krx_collector: Any | None = None,
    naver_collector: Any | None = None,
    config: RadarConfig | None = None,
    reset: bool = False,
    low_zone_all: bool = False,
    summary_output: str | Path | None = None,
) -> int:
    """Generate matured historical picks and idempotently persist the ledger."""
    parsed_offsets = parse_offsets(offsets)
    if low_zone_all:
        max_stocks = None
    if max_stocks == 0:
        max_stocks = None
    if max_stocks is not None and max_stocks < 1:
        raise ValueError("max_stocks must be positive or zero for all")
    summary_periods: dict[int, list[LedgerEntry]] = {}
    options = {
        "markets": markets,
        "max_stocks": max_stocks,
        "workers": workers,
        "offsets": parsed_offsets,
        "min_score": min_score,
        "top_per_offset": top_per_offset,
        "market_date": market_date,
        "cache_dir": cache_dir,
        "krx_collector": krx_collector,
        "naver_collector": naver_collector,
        "config": config,
        "low_zone_all": low_zone_all,
        "summary_periods": summary_periods,
    }
    try:
        entries = _collect_bootstrap_entries(source=source, **options)
    except Exception:
        if source != "auto" or _resolve_source(source, krx_collector) != "krx":
            raise
        summary_periods.clear()
        entries = _collect_bootstrap_entries(source="naver", **options)
    if summary_output is not None:
        _write_low_zone_summary(summary_output, summary_periods)
    if reset:
        _atomic_write(Path(output_path), entries)
        return len(entries)
    return upsert_ledger_entries(output_path, entries)

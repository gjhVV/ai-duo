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

from ..analysis.t0_pattern import score_t0_launch_match
from ..collectors.cache import JsonCache
from ..collectors.krx import KRXCollector
from ..collectors.naver import NaverCollector, WICS_UPJONG_NAMES
from ..collectors.public_prices import PublicPrices, load_public_prices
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
    _passes_candidate_cutoffs,
    passes_smart_flow_cutoff,
)
from ..screener import grade_for_score, score_candidate
from .ledger import _atomic_write, load_ledger, score_future_bars, upsert_ledger_entries


DEFAULT_OFFSETS = (70, 90, 110, 130, 150, 170, 190, 210)
BOOTSTRAP_HISTORY_DAYS = 550
# One page normally covers the 40 sessions scored at a cutoff; allow a second.
FLOW_JUMP_MAX_PAGES = 2
# Start a few sessions late: Naver may leave out rows next to the page cursor.
FLOW_JUMP_MARGIN = 5
ARCHIVE_START_SLACK_DAYS = 14
DAILY_PRICE_LIMIT = 0.30


def _load_archive(directory: str | Path | None, start: date, end: date) -> PublicPrices | None:
    """Use the local archive only when it reaches back far enough for the replay."""
    if directory is None:
        return None
    logger = logging.getLogger(__name__)
    archive = load_public_prices(directory, start, end)
    if archive is None:
        logger.warning("No public price files in %s; using the online source", directory)
    elif archive.first_day > start + timedelta(days=ARCHIVE_START_SLACK_DAYS):
        logger.warning(
            "Public prices start on %s, after %s; using the online source", archive.first_day, start
        )
        return None
    return archive


def _with_tail(
    daily: list[dict[str, Any]], tail: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Append newer online bars unless their price basis differs from the archive.

    A jump beyond the daily price limit means a corporate action rescaled the
    tail. Leaving it out drops only the cutoffs that need those newest sessions.
    """
    if not tail or abs(tail[0]["close"] / daily[-1]["close"] - 1) > DAILY_PRICE_LIMIT + 0.01:
        return daily
    return [*daily, *tail]


def _settled_months(path: str | Path) -> dict[date, list[LedgerEntry]]:
    """Group ledger rows by signal date where every row has its 60-session outcome."""
    months: dict[date, list[LedgerEntry]] = {}
    for row in load_ledger(path):
        months.setdefault(row.market_date, []).append(row)
    return {
        day: rows for day, rows in months.items()
        if all(row.evaluated_60d_at and row.return_60d_pct is not None for row in rows)
    }


def _history_windows(start: date, end: date) -> list[tuple[date, date]]:
    """Bound chart requests and keep older monthly cache keys stable."""
    windows = []
    while start <= end:
        stop = min(end, date(start.year, 12, 31))
        windows.append((start, stop))
        start = stop + timedelta(days=1)
    return windows


def _monthly_offsets(sessions: Sequence[date], years: int) -> tuple[int, ...]:
    """Take the last 12N closed months with a full lookback and 60 realised sessions."""
    offsets = [
        len(sessions) - i - 1
        for i in range(len(sessions) - 61, 250, -1)
        if sessions[i].month != sessions[i + 1].month
    ]
    if len(offsets) < years * 12:
        raise ValueError(f"insufficient KOSPI history: {len(offsets)}/{years * 12} mature months")
    return tuple(offsets[:years * 12])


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


def _feature_vector(stock: Mapping[str, Any], *, flow_complete: bool = True) -> MLFeatureVector:
    flow = stock.get("flow_20d")
    flow = flow if isinstance(flow, Mapping) else {}
    sector = stock.get("sector_context")
    sector = sector if isinstance(sector, Mapping) else {}
    return MLFeatureVector(
        dist_from_52w_low_pct=float(stock.get("dist_from_52w_low_pct", 0.0)),
        dist_from_52w_high_pct=float(stock.get("dist_from_52w_high_pct", 0.0)),
        volume_ratio_20d=max(0.0, float(stock.get("volume_ratio_20d", 0.0))),
        smart_money_mcap_pct=float(flow.get("smart_money_mcap_pct", 0.0)) if flow_complete else None,
        twin_buy_days=float(flow.get("twin_buy_days", 0.0)) if flow_complete else None,
        divergence_detected=float(bool(flow.get("divergence_detected", False))) if flow_complete else None,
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
    sessions: Sequence[date] = (),
    min_history: int = 251,
) -> list[dict[str, Any]]:
    """Check historical Stage 1 and low-zone membership from bars alone."""
    checks: list[dict[str, Any]] = []
    positions = {row["date"]: i for i, row in enumerate(daily)} if sessions else {}
    for offset in offsets:
        if sessions:
            if offset >= len(sessions):
                continue
            anchor_index = positions.get(sessions[-offset - 1], -1)
            if anchor_index < min_history:
                continue
        else:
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
    history_years: int | None = None,
    summary_periods: dict[int, list[LedgerEntry]] | None = None,
    public_prices_dir: str | Path | None = None,
    settled_months: Mapping[date, list[LedgerEntry]] | None = None,
) -> list[LedgerEntry]:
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
    if history_years:
        # One year of warm-up, the requested month ends and 60 future sessions.
        start_day = end_day - timedelta(days=366 * (history_years + 1) + 150)
    else:
        start_day = end_day - timedelta(days=BOOTSTRAP_HISTORY_DAYS)
    windows = _history_windows(start_day, end_day) if history_years else [(start_day, end_day)]
    index_histories: dict[str, dict[date, float]] = {}
    for start, stop in windows:
        indexes = _collect_market_index_histories(primary, start, stop, logging.getLogger(__name__))
        if history_years and "KOSPI" not in indexes and (stop - start).days > 7:
            raise ValueError(f"missing KOSPI benchmark for {start} ~ {stop}")
        for market, prices in indexes.items():
            index_histories.setdefault(market, {}).update(
                (day, price) for day, price in prices.items() if start <= day <= stop
            )
    sessions = sorted(index_histories.get("KOSPI", {})) if history_years else []
    if history_years:
        offsets = _monthly_offsets(sessions, history_years)
        if settled_months:
            settled = {
                offset: settled_months[sessions[-offset - 1]]
                for offset in offsets if sessions[-offset - 1] in settled_months
            }
            if summary_periods is not None:
                summary_periods.update(settled)
            offsets = tuple(offset for offset in offsets if offset not in settled)
            if not offsets:
                return []

    archive = _load_archive(public_prices_dir, start_day, end_day)
    market_days = sorted(index_histories.get("KOSPI", {}))
    needs_tail = archive is not None and archive.last_day < (market_days or [end_day])[-1]
    delisted: set[str] = set()
    if archive is not None and max_stocks is None:
        # Only an unlimited master can tell a delisted stock from an unsampled one.
        listed = {str(row.get("ticker", "")).zfill(6) for row in master}
        gone = [
            row for ticker, row in archive.listings.items()
            if ticker not in listed and row["market"] in selected_markets
        ]
        delisted = {row["ticker"] for row in gone}
        master = [*master, *gone]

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
            daily = _daily_rows(archive.daily(ticker)) if archive is not None else []
            if not daily:
                daily = _daily_rows(
                    row for start, stop in windows
                    for row in primary.get_daily_market_data(ticker, start, stop)
                )
            elif needs_tail and ticker not in delisted:
                daily = _with_tail(daily, _daily_rows(primary.get_daily_market_data(
                    ticker, archive.last_day + timedelta(days=1), end_day
                )))
            daily = [row for row in daily if row["date"] <= end_day]
            _fill_missing_historical_market_caps(daily, naver_row)
            if ticker in delisted:
                # Its last bar is not today, so place cutoffs on market sessions.
                if not market_days:
                    return None
                replay_checks = _historical_replay_checks(
                    daily, offsets, naver_row, active_config, market_days,
                    min_history=251 if sessions else 60,
                )
            elif len(daily) < min(offsets) + 61:
                return None
            else:
                replay_checks = _historical_replay_checks(
                    daily, offsets, naver_row, active_config, sessions
                )
            stage1_checks = [row for row in replay_checks if row["stage1_passed"]]
            if not stage1_checks:
                return None
            trend_checks = (
                [row for row in stage1_checks if row["low_zone"]]
                if low_zone_all else stage1_checks
            )
            flows: dict[date, dict[str, float]] = {}
            if trend_checks and ticker not in delisted:
                oldest = max(trend_checks, key=lambda row: row["offset"])
                max_matched_offset = int(oldest["offset"])
                oldest_anchor_day = oldest["anchor_day"]
                trend_start = max(start_day, oldest_anchor_day - timedelta(days=45))
                needed_pages = max(1, math.ceil((max_matched_offset + 30) / 50))
                if not history_years:
                    needed_pages = min(FULL_TREND_MAX_PAGES, needed_pages)
                try:
                    if (
                        active_source == "naver"
                        and len(trend_checks) * FLOW_JUMP_MAX_PAGES < needed_pages
                    ):
                        for check in trend_checks:
                            index = check["anchor_index"]
                            cursor = daily[min(index + FLOW_JUMP_MARGIN, len(daily) - 1)]["date"]
                            # Turnaround scoring compares with the prior 20 sessions.
                            flows.update(_flow_rows(primary.get_investor_trading_value(
                                ticker, daily[max(0, index - 39)]["date"], end_day,
                                max_pages=FLOW_JUMP_MAX_PAGES, bizdate=cursor,
                            )))
                    if not flows or any(
                        row["date"] not in flows for check in trend_checks
                        for row in daily[check["anchor_index"] - 19:check["anchor_index"] + 1]
                    ):
                        if active_source == "naver":
                            flow_rows = primary.get_investor_trading_value(
                                ticker, trend_start, end_day, max_pages=needed_pages
                            )
                        else:
                            flow_rows = primary.get_investor_trading_value(ticker, trend_start, end_day)
                        flows.update(_flow_rows(flow_rows))
                except Exception:
                    if not history_years:
                        raise
                    logging.getLogger(__name__).debug("Historical flow unavailable for %s", ticker)
            try:
                raw_profile = {} if ticker in delisted else naver.get_stock_profile(
                    ticker, cache_date=end_day, include_finance=False
                )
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
                "anchors": {check["offset"]: check["anchor_index"] for check in replay_checks},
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

    regime_scores: dict[date, float | None] = {}
    generated: list[LedgerEntry] = []
    for offset in offsets:
        historical: list[dict[str, Any]] = []
        for entry in raw_entries:
            daily = entry["daily"]
            anchor_index = entry["anchors"].get(offset)
            if anchor_index is None:
                continue
            anchor_day = daily[anchor_index]["date"]
            if anchor_day not in regime_scores:
                indexes = _indexes_as_of(index_histories, anchor_day)
                valid = {m: rows for m, rows in indexes.items() if anchor_day in rows and len(rows) >= 60}
                regime_scores[anchor_day] = market_regime_score(_combined_market_regime(valid)) if valid else None
            # RS uses just two closes. Avoid rebuilding multi-year maps for each stock.
            start_20d = daily[anchor_index - 20]["date"]
            rs_indexes = {
                market: {d: prices[d] for d in (start_20d, anchor_day) if d in prices}
                for market, prices in index_histories.items()
            }
            flows = entry["flows"]
            is_delisted = str(entry["master"].get("ticker", "")).zfill(6) in delisted
            flow_complete = (not history_years and not is_delisted) or all(
                row["date"] in flows for row in daily[anchor_index - 19:anchor_index + 1]
            )
            stock = _build_stock_features(
                entry["master"], daily, flows if flow_complete else {}, entry["profile"], entry["naver_row"],
                end_index=anchor_index, index_histories=rs_indexes, regime_score=regime_scores[anchor_day],
            )
            if stock is not None:
                historical.append({
                    "entry": entry, "stock": stock, "anchor_index": anchor_index,
                    "anchor_day": anchor_day, "flow_complete": flow_complete,
                })
        by_day: dict[date, list[dict[str, Any]]] = {}
        for item in historical:
            by_day.setdefault(item["anchor_day"], []).append(item)
        for group in by_day.values():
            _assign_sector_context(group)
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
            if sessions and any(
                daily[anchor + step]["date"] != sessions[-offset - 1 + step]
                for step in (20, 60)
            ):
                continue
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
            stock["t0_match_score"] = score_t0_launch_match(
                stock, flow_available=bool(stock.get("flow_available"))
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
                    features=_feature_vector(stock, flow_complete=item["flow_complete"]),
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
    by_regime = {}
    for regime in ("BULL", "NEUTRAL", "BEAR", "UNKNOWN"):
        score = market_regime_score(regime)
        group = [row for row in entries if row.features.market_regime_score == score]
        by_regime[regime] = {
            "samples": len(group), "signal_dates": len({row.market_date for row in group}),
        }
    payload = {
        **_summary_metrics(entries),
        "offset_count": len(summary_periods),
        "signal_dates": len({row.market_date for row in entries}),
        "missing_flow_samples": sum(row.features.smart_money_mcap_pct is None for row in entries),
        "by_regime": by_regime,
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
    offsets: str | Iterable[int] | None = None,
    history_years: int | None = None,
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
    public_prices_dir: str | Path | None = None,
) -> int:
    """Generate matured historical picks and idempotently persist the ledger.

    Monthly replays skip months already settled in the ledger. Use ``reset``
    after changing the screening options, which the ledger does not record.
    """
    if history_years is not None and (offsets is not None or not 1 <= history_years <= 5):
        raise ValueError("history_years must be 1..5 and cannot be combined with offsets")
    parsed_offsets = parse_offsets(DEFAULT_OFFSETS if offsets is None else offsets)
    if low_zone_all and history_years is None:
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
        "history_years": history_years,
        "min_score": min_score,
        "top_per_offset": top_per_offset,
        "market_date": market_date,
        "cache_dir": cache_dir,
        "krx_collector": krx_collector,
        "naver_collector": naver_collector,
        "config": config,
        "low_zone_all": low_zone_all,
        "summary_periods": summary_periods,
        "public_prices_dir": public_prices_dir,
        "settled_months": _settled_months(output_path) if history_years and not reset else None,
    }
    try:
        entries = _collect_bootstrap_entries(source=source, **options)
    except Exception:
        if source != "auto" or _resolve_source(source, krx_collector) != "krx":
            raise
        summary_periods.clear()
        entries = _collect_bootstrap_entries(source="naver", **options)
    # Skipped months keep their rows here, so an empty period is a failed collection.
    settled = bool(summary_periods) and all(summary_periods.values())
    if not entries and (history_years or reset) and not settled:
        raise ValueError("empty replay, existing bootstrap ledger left unchanged")
    if summary_output is not None:
        _write_low_zone_summary(summary_output, summary_periods)
    if reset:
        _atomic_write(Path(output_path), entries)
        return len(entries)
    return upsert_ledger_entries(output_path, entries)

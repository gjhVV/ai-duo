"""Leakage-safe historical pick replay for ML cold-start bootstrap."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ..collectors.cache import JsonCache
from ..collectors.krx import KRXCollector
from ..collectors.naver import NaverCollector
from ..config import RadarConfig
from ..ml_models import LedgerEntry, MLFeatureVector
from ..pipeline import (
    FULL_TREND_MAX_PAGES,
    _assign_sector_context,
    _daily_rows,
    _flow_rows,
    _is_common_stock,
    _latest_market_master,
    _market_allocations,
    _sample_market_master,
    _selected_markets,
    _build_stock_features,
    _passes_candidate_cutoffs,
    passes_smart_flow_cutoff,
)
from ..screener import grade_for_score, score_candidate
from .ledger import score_future_bars, upsert_ledger_entries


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
    max_stocks: int,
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
) -> list[LedgerEntry]:
    if max_stocks < 1 or workers < 1 or top_per_offset < 1:
        raise ValueError("max_stocks, workers, and top_per_offset must be positive")
    if not math.isfinite(min_score) or min_score < 0:
        raise ValueError("min_score must be finite and non-negative")
    active_config = config or RadarConfig.from_env()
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
            page_options = {"max_pages": max(1, math.ceil(max_stocks / 100))}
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
            if len(daily) < min(offsets) + 61:
                return None
            if active_source == "naver":
                flow_rows = primary.get_investor_trading_value(
                    ticker, start_day, end_day, max_pages=FULL_TREND_MAX_PAGES
                )
            else:
                flow_rows = primary.get_investor_trading_value(ticker, start_day, end_day)
            flows = _flow_rows(flow_rows)
            try:
                raw_profile = naver.get_stock_profile(ticker, cache_date=end_day)
                profile = dict(raw_profile) if isinstance(raw_profile, Mapping) else {}
            except Exception:
                profile = {}
            industry_code = str(profile.get("industry_code") or "").strip()
            if not profile.get("sector") and industry_code and isinstance(industry_map, Mapping):
                normalized = industry_code.lstrip("0") or "0"
                profile["sector"] = (
                    industry_map.get(industry_code)
                    or industry_map.get(normalized)
                    or industry_map.get(industry_code.zfill(4))
                    or f"업종#{industry_code}"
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
            stock = _build_stock_features(
                entry["master"], daily, entry["flows"], entry["profile"], entry["naver_row"],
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
            score = float(analysis["total_score"])
            if not _passes_candidate_cutoffs(stock, score, active_config, min_score=min_score):
                continue
            if not passes_smart_flow_cutoff(stock, active_config):
                continue
            entry_price = float(daily[anchor]["close"])
            future = daily[anchor + 1:anchor + 61]
            if len(future) < 60:
                continue
            outcome = score_future_bars(entry_price, future)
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
                    evaluated_20d_at=daily[anchor + 20]["date"],
                    evaluated_60d_at=daily[anchor + 60]["date"],
                )
            )
        picks.sort(key=lambda item: item.rule_score, reverse=True)
        generated.extend(picks[:top_per_offset])
    return generated


def run_ml_bootstrap(
    *,
    output_path: str | Path = "data/history/bootstrap_ledger.jsonl",
    markets: str | Iterable[str] = "KOSPI,KOSDAQ",
    max_stocks: int = 200,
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
) -> int:
    """Generate matured historical picks and idempotently persist the ledger."""
    parsed_offsets = parse_offsets(offsets)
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
    }
    try:
        entries = _collect_bootstrap_entries(source=source, **options)
    except Exception:
        if source != "auto" or _resolve_source(source, krx_collector) != "krx":
            raise
        entries = _collect_bootstrap_entries(source="naver", **options)
    return upsert_ledger_entries(output_path, entries)

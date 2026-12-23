"""Stage 1 hard exclusion gate for listing, security type, and financial risk."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from ..config import DEFAULT_CONFIG, RadarConfig
from .common import GateResult, number


EXCLUDED_SECURITY_TERMS = ("SPAC", "ETF", "ETN", "REIT", "리츠", "스팩", "우선주", "PREFERRED")
FINANCIAL_SECTOR_TERMS = ("금융", "보험", "증권", "은행", "FINANCIAL", "BANK", "INSURANCE")
NORMAL_STATUS_TERMS = ("정상", "정상거래", "거래중", "NORMAL", "ACTIVE", "TRADING")


def _bool(stock: Mapping[str, Any], *keys: str, default: bool = False) -> bool:
    for key in keys:
        if key in stock:
            return bool(stock[key])
    return default


def _normal_listing(stock: Mapping[str, Any]) -> bool:
    if "normal_listing" in stock:
        return bool(stock["normal_listing"])
    if "is_trading" in stock:
        return bool(stock["is_trading"]) and not bool(stock.get("trading_halted", False))
    status = str(stock.get("listing_status", stock.get("status", ""))).upper()
    return bool(status) and any(term.upper() in status for term in NORMAL_STATUS_TERMS)


def _common_stock(stock: Mapping[str, Any]) -> bool:
    if "is_common_stock" in stock:
        return bool(stock["is_common_stock"])
    security_type = str(stock.get("security_type", stock.get("stock_type", ""))).upper()
    if not security_type:
        return False
    return not any(term.upper() in security_type for term in EXCLUDED_SECURITY_TERMS)


def evaluate_stage1(
    stock: Mapping[str, Any], config: RadarConfig = DEFAULT_CONFIG
) -> GateResult:
    """Evaluate hard gates and return each decision plus Korean failure reasons.

    Financial-sector companies are exempt from the debt-ratio gate as specified
    in the project strategy. Overhang screening is optional and defaults to pass
    until the Phase 2 disclosure feed is available.
    """
    market_cap = number(stock.get("market_cap_eok"), -1)
    avg_value = number(stock.get("avg_value_20d_eok"), -1)
    current_price = number(stock.get("current_price"), 0)
    consecutive_losses = int(number(stock.get("consecutive_operating_loss_years"), 0))
    capital_impaired = _bool(stock, "capital_impaired", "capital_impairment", default=False)
    financial_safe = consecutive_losses < config.max_consecutive_loss_years and not capital_impaired

    sector = str(stock.get("sector", "")).upper()
    financial_sector = any(term.upper() in sector for term in FINANCIAL_SECTOR_TERMS)
    debt_ratio = stock.get("debt_ratio_pct")
    debt_ok = financial_sector or (
        debt_ratio is not None and number(debt_ratio, float("inf")) <= config.max_debt_ratio_pct
    )
    checks = {
        "normal_listing": _normal_listing(stock),
        "common_stock": _common_stock(stock),
        "market_cap_ok": market_cap >= config.min_market_cap_eok,
        "price_ok": config.min_price_won <= 0 or current_price >= config.min_price_won,
        "liquidity_ok": avg_value >= config.min_avg_value_20d_eok,
        "financial_safe": financial_safe,
        "debt_ok": debt_ok,
        "overhang_safe": _bool(stock, "overhang_safe", default=True),
    }
    reasons = {
        "normal_listing": "정상 거래 상태가 아니거나 거래정지 종목입니다.",
        "common_stock": "보통주가 아닌 SPAC·ETF·ETN·리츠·우선주입니다.",
        "market_cap_ok": f"시가총액이 최소 기준 {config.min_market_cap_eok:g}억 원보다 작습니다.",
        "price_ok": f"현재 주가가 최소 기준 {config.min_price_won:,}원보다 낮습니다.",
        "liquidity_ok": f"20일 평균 거래대금이 최소 기준 {config.min_avg_value_20d_eok:g}억 원보다 작습니다.",
        "financial_safe": "3년 연속 영업적자 또는 자본잠식 위험이 확인됐습니다.",
        "debt_ok": f"부채비율이 기준 {config.max_debt_ratio_pct:g}%를 초과하거나 자료가 없습니다.",
        "overhang_safe": "최근 유상증자·전환사채 등 오버행 위험이 있습니다.",
    }
    failed = tuple(reasons[key] for key, passed in checks.items() if not passed)
    return GateResult(passed=not failed, checks=checks, failed_reasons=failed)


def filter_stage1(
    stocks: Iterable[Mapping[str, Any]], config: RadarConfig = DEFAULT_CONFIG
) -> tuple[list[Mapping[str, Any]], dict[str, int]]:
    """Return passing stocks and per-gate exclusion counts."""
    survivors: list[Mapping[str, Any]] = []
    exclusions: dict[str, int] = {key: 0 for key in (
        "normal_listing", "common_stock", "market_cap_ok", "price_ok", "liquidity_ok",
        "financial_safe", "debt_ok", "overhang_safe",
    )}
    for stock in stocks:
        result = evaluate_stage1(stock, config)
        if result.passed:
            survivors.append(stock)
        for key, passed in result.checks.items():
            if not passed:
                exclusions[key] += 1
    return survivors, exclusions

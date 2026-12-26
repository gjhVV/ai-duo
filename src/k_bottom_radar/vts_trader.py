"""Guarded KIS VTS order planning for existing radar and Exit Monitor snapshots."""

from __future__ import annotations

import json
import math
import os
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping
from zoneinfo import ZoneInfo

from .collectors.kis import KISCollector
from .exit_models import ExitSnapshot
from .market_guard import is_krx_trading_hours
from .ml_models import MLSnapshot
from .models import RadarSnapshot, normalize_ticker_code


SEOUL = ZoneInfo("Asia/Seoul")
MAX_OPEN_POSITIONS = 5
MAX_ORDER_KRW = 2_000_000
DAILY_LOSS_LIMIT_PCT = -3.0
_FULL_EXIT_SIGNALS = (
    ("stop_loss_hit", "STOP_LOSS"),
    ("below_ma20", "MA20_BREAK"),
    ("trailing_stop_hit", "TRAILING_STOP"),
    ("overhang_alert", "OVERHANG_ALERT"),
    ("flow_reversal", "FLOW_REVERSAL"),
    ("climax_volume", "CLIMAX_VOLUME"),
    ("time_stop_hit", "TIME_STOP"),
    ("zombie_stagnant", "ZOMBIE_STAGNANT"),
)


def _journal_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                rows.append(value)
    return rows


def _append_records(path: Path, records: list[dict[str, Any]]) -> int:
    existing = _journal_rows(path)
    known = {str(row.get("trade_id")) for row in existing if row.get("trade_id")}
    pending = [record for record in records if record["trade_id"] not in known]
    if not pending:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in pending:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return len(pending)


def _write_blocked_run(path: Path, market_day: date, mode: str) -> dict[str, Any]:
    record = {
        "trade_id": f"{market_day.isoformat()}:run:BLOCKED_OUTSIDE_HOURS:{mode}",
        "market_date": market_day.isoformat(),
        "side": "NONE",
        "signal": "BLOCKED_OUTSIDE_HOURS",
        "status": "BLOCKED_OUTSIDE_HOURS",
        "mode": mode,
        "quantity": 0,
        "price": 0,
    }
    count = _append_records(path, [record])
    return {"status": "BLOCKED_OUTSIDE_HOURS", "recorded": count, "trades": [record]}


def _daily_pnl_from_journal(rows: list[dict[str, Any]], market_day: date) -> float:
    for row in reversed(rows):
        if row.get("market_date") == market_day.isoformat():
            try:
                value = float(row.get("daily_pnl_pct", 0.0))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                return value
    return 0.0


def _order_record(
    *, market_day: date, mode: str, ticker: str, name: str, side: str,
    signal: str, quantity: int, price: int, chunk: int,
) -> dict[str, Any]:
    return {
        "trade_id": f"{market_day.isoformat()}:{ticker}:{side}:{signal}:{chunk}:{mode}",
        "market_date": market_day.isoformat(),
        "ticker": ticker,
        "name": name,
        "side": side,
        "signal": signal,
        "quantity": quantity,
        "price": price,
        "estimated_order_krw": quantity * price,
        "mode": mode,
    }


def run_intraday_trade(
    *,
    radar_path: str | Path = "data/radar_snapshot.json",
    exit_path: str | Path = "data/exit_snapshot.json",
    ml_path: str | Path = "data/ml_snapshot.json",
    trades_path: str | Path = "data/history/vts_trades.jsonl",
    execute: bool = False,
    force: bool = False,
    max_order_krw: int = MAX_ORDER_KRW,
    daily_pnl_pct: float | None = None,
    now_kst: datetime | None = None,
    kis_collector: Any | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Plan orders by default; submit only explicit VTS orders inside the session."""
    env = os.environ if environ is None else environ
    kis_environment = str(env.get("KIS_ENV", "VTS")).strip().upper() or "VTS"
    if kis_environment == "REAL":
        raise RuntimeError("REAL account auto-trading is hard-blocked")
    if kis_environment != "VTS":
        raise RuntimeError("intraday trading requires KIS_ENV=VTS")
    if not isinstance(max_order_krw, int) or not 1 <= max_order_krw <= MAX_ORDER_KRW:
        raise ValueError(f"--max-order-krw must be between 1 and {MAX_ORDER_KRW}")

    current = now_kst or datetime.now(SEOUL)
    if current.tzinfo is None:
        current = current.replace(tzinfo=SEOUL)
    else:
        current = current.astimezone(SEOUL)
    market_day = current.date()
    path = Path(trades_path)
    mode = "EXECUTE" if execute else "DRY_RUN"
    if execute and not force and not is_krx_trading_hours(current):
        return _write_blocked_run(path, market_day, mode)

    radar = RadarSnapshot.model_validate_json(Path(radar_path).read_text(encoding="utf-8"))
    exits = ExitSnapshot.model_validate_json(Path(exit_path).read_text(encoding="utf-8"))
    ml: MLSnapshot | None = None
    ml_source = Path(ml_path)
    if ml_source.exists():
        ml = MLSnapshot.model_validate_json(ml_source.read_text(encoding="utf-8"))
    journal_rows = _journal_rows(path)
    if daily_pnl_pct is None:
        daily_pnl_pct = _daily_pnl_from_journal(journal_rows, market_day)
    if not math.isfinite(float(daily_pnl_pct)):
        raise ValueError("daily_pnl_pct must be finite")

    trader = kis_collector
    account_holdings: list[dict[str, Any]] = []
    if execute:
        trader = trader or KISCollector.from_env(environ=env)
        if trader is None:
            raise RuntimeError("KIS VTS credentials are not configured")
        account_holdings = trader.get_holdings()
    held_by_ticker = {
        str(normalize_ticker_code(row.get("ticker"))): row
        for row in account_holdings
        if int(row.get("shares", 0) or 0) > 0
    } if execute else {
        position.ticker: {"ticker": position.ticker, "shares": position.shares}
        for position in exits.positions if position.shares > 0
    }

    records: list[dict[str, Any]] = []
    for position in exits.positions:
        held = held_by_ticker.get(position.ticker)
        shares = int(held.get("shares", 0)) if held else 0
        if shares <= 0:
            continue
        alert_name = next(
            (label for field, label in _FULL_EXIT_SIGNALS if getattr(position.signals, field)),
            None,
        )
        if alert_name:
            signal, target_quantity = alert_name, shares
        elif position.signals.take_profit_1_hit or position.signals.take_profit_2_hit:
            signal = "TAKE_PROFIT_1" if position.signals.take_profit_1_hit else "TAKE_PROFIT_2"
            target_quantity = max(1, shares * 30 // 100)
        else:
            continue
        max_chunk = max_order_krw // max(1, position.current_price)
        if max_chunk < 1:
            continue
        chunk_index = 1
        remaining = target_quantity
        while remaining > 0:
            quantity = min(remaining, max_chunk)
            record = _order_record(
                market_day=market_day, mode=mode, ticker=position.ticker,
                name=position.name, side="SELL", signal=signal,
                quantity=quantity, price=position.current_price, chunk=chunk_index,
            )
            records.append(record)
            remaining -= quantity
            chunk_index += 1

    ml_is_active = ml is not None and ml.meta.model_status == "ACTIVE"
    ml_probabilities = {
        item.ticker: item.win_prob_60d_pct
        for item in ml.predictions
    } if ml_is_active and ml is not None else {}
    buy_blocked = (
        float(daily_pnl_pct) <= DAILY_LOSS_LIMIT_PCT
        or radar.meta.market_regime == "BEAR"
    )
    pending_buy_tickers = {
        str(row.get("ticker")) for row in journal_rows
        if row.get("market_date") == market_day.isoformat()
        and row.get("side") == "BUY" and row.get("status") == "SUBMITTED"
    }
    occupied_tickers = set(held_by_ticker) | pending_buy_tickers
    available_positions = max(0, MAX_OPEN_POSITIONS - len(occupied_tickers))
    if not buy_blocked and available_positions and ml_is_active:
        existing = set(occupied_tickers)
        candidate_rows = sorted(radar.candidates, key=lambda item: item.total_score, reverse=True)
        for candidate in candidate_rows:
            if available_positions <= 0:
                break
            if candidate.ticker in existing:
                continue
            if candidate.grade not in {"S", "A"} or candidate.rebound_confirmed is not True:
                continue
            if ml_probabilities.get(candidate.ticker, 0) < 55.0:
                continue
            quantity = max_order_krw // candidate.current_price
            if quantity < 1:
                continue
            record = _order_record(
                market_day=market_day, mode=mode, ticker=candidate.ticker,
                name=candidate.name, side="BUY", signal="RADAR_REBOUND",
                quantity=quantity, price=candidate.current_price, chunk=1,
            )
            records.append(record)
            existing.add(candidate.ticker)
            available_positions -= 1

    for record in records:
        if not execute:
            record["status"] = "DRY_RUN"
            continue
        try:
            result = trader.place_order(
                record["ticker"], record["side"], record["quantity"], record["price"]
            )
            record["status"] = "SUBMITTED"
            if isinstance(result, Mapping) and result.get("order_no"):
                record["order_no"] = str(result["order_no"])
        except Exception:
            record["status"] = "FAILED"

    recorded = _append_records(path, records)
    status = "DRY_RUN" if not execute else (
        "EXECUTED" if any(row.get("status") == "SUBMITTED" for row in records) else "NO_ORDERS"
    )
    if buy_blocked:
        status = "BEAR_BUY_BLOCKED" if radar.meta.market_regime == "BEAR" else "DAILY_LOSS_BUY_BLOCKED"
    return {"status": status, "recorded": recorded, "trades": records}

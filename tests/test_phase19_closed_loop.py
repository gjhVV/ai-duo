from __future__ import annotations

from datetime import date, datetime
import json
from pathlib import Path

import pytest

from k_bottom_radar import cli
from k_bottom_radar.market_guard import SEOUL, is_krx_trading_day, is_krx_trading_hours
from k_bottom_radar.vts_trader import run_intraday_trade


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def test_krx_calendar_and_session_guard() -> None:
    assert is_krx_trading_day(date(2026, 12, 24))
    assert not is_krx_trading_day(date(2026, 12, 26))
    assert not is_krx_trading_day(date(2026, 2, 17))  # Seollal
    assert not is_krx_trading_day(date(2025, 10, 8))  # Chuseok substitute holiday
    assert not is_krx_trading_day(date(2027, 5, 13))  # Buddha's Birthday
    assert is_krx_trading_hours(datetime(2026, 12, 24, 8, 50, tzinfo=SEOUL))
    assert is_krx_trading_hours(datetime(2026, 12, 24, 15, 40, tzinfo=SEOUL))
    assert not is_krx_trading_hours(datetime(2026, 12, 24, 8, 49, tzinfo=SEOUL))
    assert not is_krx_trading_hours(datetime(2026, 12, 24, 15, 41, tzinfo=SEOUL))
    assert not is_krx_trading_hours(datetime(2026, 12, 26, 10, 0, tzinfo=SEOUL))


def test_research_commands_block_intraday_and_allow_force_or_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "is_krx_trading_hours", lambda: True)
    assert cli.main(["ml-train"]) == 0
    assert "blocked during KRX trading hours" in capsys.readouterr().out
    assert cli.main(["ml-bootstrap"]) == 0
    assert "blocked during KRX trading hours" in capsys.readouterr().out

    journal = tmp_path / "research.jsonl"
    snapshot = tmp_path / "research_snapshot.json"
    args = [
        "research-cycle", "--cycle-type", "weekend", "--skip-train",
        "--radar", str(DATA / "radar_snapshot.sample.json"),
        "--t0", str(DATA / "t0_pattern_snapshot.sample.json"),
        "--peak", str(DATA / "peak_exit_snapshot.sample.json"),
        "--ml-output", str(DATA / "ml_snapshot.sample.json"),
        "--journal", str(journal), "--snapshot-output", str(snapshot),
    ]
    assert cli.main(args) == 0
    assert not journal.exists()
    assert "research-cycle blocked" in capsys.readouterr().out

    monkeypatch.setenv("RADAR_ALLOW_INTRADAY_RESEARCH", "1")
    assert cli.main(args) == 0
    rows = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["cycle_type"] == "weekend"
    assert rows[0]["market_date"] == "2026-12-22"
    saved = json.loads(snapshot.read_text(encoding="utf-8"))
    assert saved["entries"] == rows
    assert "ml_model_version" in rows[0] and "t0_alpha_60d_pct" in rows[0]


class FakeTrader:
    def __init__(self, holdings: list[dict[str, object]]) -> None:
        self.holdings = holdings
        self.prior_orders = set()
        self.orders: list[tuple[str, str, int, int]] = []

    def get_daily_orders(self, day):
        return self.prior_orders

    def get_holdings(self) -> list[dict[str, object]]:
        return self.holdings

    def place_order(self, ticker: str, side: str, quantity: int, price: int) -> dict[str, str]:
        self.orders.append((ticker, side, quantity, price))
        return {"order_no": f"mock-{len(self.orders)}"}


def _active_ml_snapshot(path: Path) -> None:
    ml = json.loads((DATA / "ml_snapshot.sample.json").read_text(encoding="utf-8"))
    ml["meta"].update(data_mode="live", market_date="2026-12-22")
    ml["meta"]["model_status"] = "ACTIVE"
    ml["meta"]["last_training_outcome"] = "2026-06-17"
    ml["validation"]["validation_start"] = "2026-07-08"
    path.write_text(json.dumps(ml), encoding="utf-8")


def _eligible_radar_snapshot(path: Path, *, regime: str = "NEUTRAL") -> None:
    radar = json.loads((DATA / "radar_snapshot.sample.json").read_text(encoding="utf-8"))
    radar["meta"]["data_mode"] = "live"
    radar["meta"]["market_regime"] = regime
    radar["candidates"][0]["rebound_confirmed"] = True
    path.write_text(json.dumps(radar), encoding="utf-8")


def test_vts_trader_real_hard_block_and_dry_run(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="REAL account auto-trading is hard-blocked"):
        run_intraday_trade(
            radar_path=DATA / "radar_snapshot.sample.json",
            exit_path=DATA / "exit_snapshot.sample.json",
            trades_path=tmp_path / "real.jsonl",
            execute=True,
            environ={"KIS_ENV": "REAL"},
        )

    result = run_intraday_trade(
        radar_path=DATA / "radar_snapshot.sample.json",
        exit_path=DATA / "exit_snapshot.sample.json",
        trades_path=tmp_path / "dry.jsonl",
        execute=False,
        now_kst=datetime(2026, 12, 24, 10, 0, tzinfo=SEOUL),
        environ={"KIS_ENV": "VTS"},
    )
    assert result["status"] == "DRY_RUN"
    assert result["trades"]
    assert all(row["status"] == "DRY_RUN" for row in result["trades"])


def _live_exit(path: Path) -> Path:
    exits = json.loads((DATA / "exit_snapshot.sample.json").read_text())
    exits["meta"].update(data_mode="live", market_date="2026-12-23", market_regime="NEUTRAL")
    path.write_text(json.dumps(exits))
    return path


def test_vts_trader_blocks_bear_buys_and_submits_mock_orders(tmp_path: Path) -> None:
    radar = tmp_path / "radar.json"
    ml = tmp_path / "ml.json"
    _eligible_radar_snapshot(radar, regime="BEAR")
    _active_ml_snapshot(ml)
    trader = FakeTrader([
        {"ticker": "096530", "shares": 120},
        {"ticker": "102710", "shares": 100},
    ])
    result = run_intraday_trade(
        radar_path=radar,
        exit_path=_live_exit(tmp_path / "exits.json"),
        daily_pnl_pct=0.0,
        ml_path=ml,
        trades_path=tmp_path / "bear.jsonl",
        execute=True,
        force=True,
        now_kst=datetime(2026, 12, 23, 10, 0, tzinfo=SEOUL),
        kis_collector=trader,
        environ={"KIS_ENV": "VTS"},
    )
    assert result["status"] == "BEAR_BUY_BLOCKED"
    assert trader.orders
    assert all(side == "SELL" for _, side, _, _ in trader.orders)
    assert all(quantity * price <= 2_000_000 for _, _, quantity, price in trader.orders)

    _eligible_radar_snapshot(radar, regime="NEUTRAL")
    trader = FakeTrader([
        {"ticker": "096530", "shares": 120},
        {"ticker": "102710", "shares": 100},
    ])
    result = run_intraday_trade(
        radar_path=radar,
        exit_path=_live_exit(tmp_path / "exits.json"),
        daily_pnl_pct=0.0,
        ml_path=ml,
        trades_path=tmp_path / "orders.jsonl",
        execute=True,
        force=True,
        now_kst=datetime(2026, 12, 23, 10, 0, tzinfo=SEOUL),
        kis_collector=trader,
        environ={"KIS_ENV": "VTS"},
    )
    assert result["status"] == "EXECUTED"
    assert {side for _, side, _, _ in trader.orders} == {"BUY", "SELL"}
    assert all(quantity * price <= 2_000_000 for _, _, quantity, price in trader.orders)
    records = [json.loads(line) for line in (tmp_path / "orders.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["status"] for r in records] == ["PENDING", "SUBMITTED"] * len(trader.orders)


def test_vts_execute_outside_hours_is_journaled_and_blocked(tmp_path: Path) -> None:
    path = tmp_path / "blocked.jsonl"
    result = run_intraday_trade(
        radar_path=DATA / "radar_snapshot.sample.json",
        exit_path=DATA / "exit_snapshot.sample.json",
        trades_path=path,
        execute=True,
        now_kst=datetime(2026, 12, 26, 10, 0, tzinfo=SEOUL),
        kis_collector=FakeTrader([]),
        environ={"KIS_ENV": "VTS"},
    )
    assert result["status"] == "BLOCKED_OUTSIDE_HOURS"
    assert json.loads(path.read_text(encoding="utf-8").strip())["status"] == "BLOCKED_OUTSIDE_HOURS"

def test_vts_blocks_replays_samples_unknown_pnl_and_ambiguous_orders(tmp_path: Path) -> None:
    _eligible_radar_snapshot(tmp_path / "radar.json")
    _active_ml_snapshot(tmp_path / "ml.json")
    trader = FakeTrader([{"ticker": "096530", "shares": 120}])
    options = dict(
        radar_path=tmp_path / "radar.json", ml_path=tmp_path / "ml.json",
        exit_path=DATA / "exit_snapshot.sample.json", execute=True, force=True,
        trades_path=tmp_path / "orders.jsonl", kis_collector=trader,
        now_kst=datetime(2026, 12, 23, 10, 0, tzinfo=SEOUL), environ={"KIS_ENV": "VTS"},
    )
    with pytest.raises(ValueError, match="sample"):
        run_intraday_trade(**options)
    options["exit_path"] = _live_exit(tmp_path / "exits.json")
    trader.prior_orders.add(("096530", "SELL"))
    assert not run_intraday_trade(**options)["trades"]
    trader.prior_orders.clear()
    result = run_intraday_trade(**options)
    assert result["status"] == "PNL_UNAVAILABLE_BUY_BLOCKED"
    assert trader.orders and all(side == "SELL" for _, side, _, _ in trader.orders)
    assert not run_intraday_trade(**options)["trades"]
    trader.daily_pnl_pct = -3.0
    assert not run_intraday_trade(**options, daily_pnl_pct=1.0)["trades"]
    trader.daily_pnl_pct = 0.0
    old = json.loads(options["ml_path"].read_text())
    del old["meta"]["last_training_outcome"]
    options["ml_path"].write_text(json.dumps(old))
    assert run_intraday_trade(**options)["status"] == "UNVERIFIED_MODEL_BUY_BLOCKED"
    _active_ml_snapshot(options["ml_path"])
    trader.place_order = lambda *args: None
    assert run_intraday_trade(**options)["status"] == "RECONCILIATION_REQUIRED"
    assert not run_intraday_trade(**options)["trades"]
    options["now_kst"] = datetime(2026, 12, 24, 10, tzinfo=SEOUL)
    with pytest.raises(ValueError, match="Stale"):
        run_intraday_trade(**options)

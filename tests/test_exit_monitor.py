"""Network-free Exit Monitor model, signal, and CLI regression tests."""

from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from k_bottom_radar import cli
from k_bottom_radar.collectors.naver import NaverCollector
from k_bottom_radar.exit_models import ExitSnapshot, Watchlist
from k_bottom_radar.exit_monitor import build_exit_snapshot, evaluate_position
import k_bottom_radar.exit_monitor as exit_monitor


ROOT = Path(__file__).resolve().parents[1]
AS_OF = date(2026, 12, 23)


def _trading_days(end: date, count: int) -> list[date]:
    days: list[date] = []
    current = end
    while len(days) < count:
        if current.weekday() < 5:
            days.append(current)
        current -= timedelta(days=1)
    return list(reversed(days))


def _daily(
    closes: list[float],
    *,
    volumes: list[float] | None = None,
    opens: list[float] | None = None,
    highs: list[float] | None = None,
    end_day: date = AS_OF,
) -> list[dict[str, Any]]:
    days = _trading_days(end_day, len(closes))
    volumes = volumes or [100.0] * len(closes)
    opens = opens or closes.copy()
    highs = highs or [max(close, opening) for close, opening in zip(closes, opens)]
    return [
        {
            "date": day.isoformat(),
            "open": opening,
            "high": high,
            "low": min(close, opening),
            "close": close,
            "volume": volume,
        }
        for day, close, opening, high, volume in zip(days, closes, opens, highs, volumes)
    ]


def _position(*, buy_date: date | None = None, avg_buy_price: int = 100) -> dict[str, Any]:
    days = _trading_days(AS_OF, 40)
    return {
        "ticker": "123456",
        "name": "테스트종목",
        "avg_buy_price": avg_buy_price,
        "buy_date": (buy_date or days[-10]).isoformat(),
        "shares": 10,
    }


def _evaluate(
    closes: list[float],
    *,
    flows: list[dict[str, Any]] | None = None,
    volumes: list[float] | None = None,
    opens: list[float] | None = None,
    highs: list[float] | None = None,
    buy_date: date | None = None,
    avg_buy_price: int = 100,
    market_cap_eok: float = 1_000,
    overhang_event_count: int = 0,
    trailing_stop_pct: float = -11.0,
    market_regime: str | None = None,
    use_atr_trailing: bool = False,
):
    position = _position(buy_date=buy_date, avg_buy_price=avg_buy_price)
    position["trailing_stop_pct"] = trailing_stop_pct
    position["use_atr_trailing"] = use_atr_trailing
    return evaluate_position(
        position,
        _daily(closes, volumes=volumes, opens=opens, highs=highs),
        flows or [],
        market="KOSPI",
        sector="테스트업종",
        as_of_date=AS_OF,
        market_cap_eok=market_cap_eok,
        overhang_event_count=overhang_event_count,
        market_regime=market_regime,
    )


def test_sample_watchlist_and_exit_snapshot_match_contract() -> None:
    watchlist = Watchlist.model_validate_json(
        (ROOT / "data/watchlist.sample.json").read_text(encoding="utf-8")
    )
    snapshot = ExitSnapshot.model_validate_json(
        (ROOT / "data/exit_snapshot.sample.json").read_text(encoding="utf-8")
    )

    assert len(watchlist.positions) == 3
    assert snapshot.meta.total_positions == len(snapshot.positions) == 3
    assert [position.status for position in snapshot.positions] == [
        "EXIT_ALERT", "TAKE_PROFIT", "HOLD"
    ]
    assert snapshot.meta.market_regime is None
    assert all(position.use_atr_trailing is False for position in watchlist.positions)
    assert all(position.signals.overheated_ma20 is False for position in snapshot.positions)
    assert all(position.signals.zombie_stagnant is False for position in snapshot.positions)
    assert all(position.net_return_pct is None for position in snapshot.positions)
    assert all(position.atr_20d_pct is None for position in snapshot.positions)
    assert all(position.dynamic_trailing_stop_pct is None for position in snapshot.positions)


def test_snapshot_contract_rejects_broken_counts_order_and_state_signals() -> None:
    payload = json.loads((ROOT / "data/exit_snapshot.sample.json").read_text(encoding="utf-8"))
    bad_count = json.loads(json.dumps(payload))
    bad_count["meta"]["hold_count"] = 0
    with pytest.raises(ValidationError, match="status counts"):
        ExitSnapshot.model_validate(bad_count)

    bad_order = json.loads(json.dumps(payload))
    bad_order["positions"].reverse()
    with pytest.raises(ValidationError, match="urgency-sorted"):
        ExitSnapshot.model_validate(bad_order)

    same_status_order = json.loads(json.dumps(payload))
    higher_return_take_profit = json.loads(json.dumps(same_status_order["positions"][1]))
    higher_return_take_profit.update({"ticker": "999999", "return_pct": 25.0})
    same_status_order["positions"].insert(2, higher_return_take_profit)
    same_status_order["meta"]["total_positions"] = 4
    same_status_order["meta"]["take_profit_count"] = 2
    with pytest.raises(ValidationError, match="urgency-sorted"):
        ExitSnapshot.model_validate(same_status_order)

    bad_state = json.loads(json.dumps(payload))
    bad_state["positions"][0]["status"] = "HOLD"
    with pytest.raises(ValidationError, match="HOLD requires"):
        ExitSnapshot.model_validate(bad_state)


def test_absolute_stop_loss_uses_inclusive_boundary() -> None:
    result = _evaluate([100.0] * 39 + [92.0])

    assert result.signals.stop_loss_hit is True
    assert result.status == "EXIT_ALERT"
    assert result.suggested_stop_price == 92
    assert "절대 손절 기준" in result.reasons[0]


def test_trailing_stop_requires_peak_gain_then_applies_drawdown() -> None:
    highs = [100.0] * 40
    highs[-2] = 120.0
    result = _evaluate([100.0] * 38 + [115.0, 106.8], highs=highs)

    assert result.signals.trailing_stop_hit is True
    assert result.peak_price_since_buy == 120
    assert result.drawdown_from_peak_pct <= -11.0


def test_below_ma20_and_flow_reversal_conditions() -> None:
    slight_single_day = _evaluate([100.0] * 39 + [99.0])
    two_day_confirmation = _evaluate([100.0] * 38 + [99.5, 99.0])
    decisive_break = _evaluate([100.0] * 39 + [97.8])
    flow_rows = [
        {"date": day.isoformat(), "foreign": -100_000_000, "institutional": 0}
        for day in _trading_days(AS_OF, 5)
    ]
    reversal = _evaluate([100.0] * 40, flows=flow_rows)

    assert slight_single_day.signals.below_ma20 is False
    assert two_day_confirmation.signals.below_ma20 is True
    assert decisive_break.signals.below_ma20 is True
    assert reversal.signals.flow_reversal is True
    assert reversal.flow_5d_eok == -5.0
    assert reversal.flow_20d_eok == -5.0


def test_climax_volume_requires_three_x_volume_and_bearish_close() -> None:
    volumes = [100.0] * 39 + [400.0]
    result = _evaluate([100.0] * 39 + [97.0], volumes=volumes, opens=[100.0] * 40)

    assert result.volume_ratio_20d == 4.0
    assert result.signals.climax_volume is True


def test_climax_volume_does_not_fire_for_a_large_bullish_candle() -> None:
    result = _evaluate(
        [100.0] * 39 + [105.0],
        volumes=[100.0] * 39 + [400.0],
        opens=[100.0] * 40,
    )

    assert result.signals.climax_volume is False


def test_breakeven_lock_raises_stop_one_percent_above_cost_and_explains_it() -> None:
    highs = [100.0] * 39 + [112.0]
    result = _evaluate([100.0] * 39 + [105.0], highs=highs, avg_buy_price=100)

    assert result.suggested_stop_price >= 101
    assert any("본전 보호 잠금" in reason for reason in result.reasons)


def test_overheated_ma20_is_take_profit_with_specific_action_label() -> None:
    result = _evaluate([100.0] * 39 + [130.0], avg_buy_price=130)

    assert result.signals.overheated_ma20 is True
    assert result.status == "TAKE_PROFIT"
    assert result.action_label == "🟡 단기 과열 분할 익절 (MA20 +25%↑)"


def test_bear_regime_tightens_trailing_stop_by_two_percentage_points() -> None:
    closes = [100.0] * 38 + [120.0, 109.2]
    highs = [100.0] * 38 + [120.0, 109.2]
    neutral = _evaluate(
        closes, highs=highs, avg_buy_price=100, trailing_stop_pct=-10.0
    )
    bear = _evaluate(
        closes, highs=highs, avg_buy_price=100, trailing_stop_pct=-10.0,
        market_regime="BEAR",
    )

    assert neutral.signals.trailing_stop_hit is False
    assert bear.signals.trailing_stop_hit is True
    assert bear.suggested_stop_price > neutral.suggested_stop_price


def test_atr_trailing_fields_and_activation_threshold() -> None:
    closes = [100.0] * 39 + [105.0]
    highs = [100.0] * 39 + [110.0]
    fixed = _evaluate(closes, highs=highs, avg_buy_price=100, trailing_stop_pct=-11)
    dynamic = _evaluate(
        closes, highs=highs, avg_buy_price=100, trailing_stop_pct=-11,
        use_atr_trailing=True,
    )
    bear = _evaluate(
        closes, highs=highs, avg_buy_price=100, trailing_stop_pct=-11,
        use_atr_trailing=True, market_regime="BEAR",
    )

    assert dynamic.atr_20d_pct == pytest.approx(0.4762, abs=0.0001)
    assert dynamic.dynamic_trailing_stop_pct == -4.0
    assert dynamic.signals.trailing_stop_hit is True  # 10% peak activates ATR at +8%.
    assert fixed.signals.trailing_stop_hit is False
    assert dynamic.net_return_pct == 4.65
    assert bear.dynamic_trailing_stop_pct == -3.0
    assert bear.signals.trailing_stop_hit is True


def test_zombie_stagnant_is_an_exit_alert_after_twenty_sessions() -> None:
    buy_date = _trading_days(AS_OF, 40)[-30]
    result = _evaluate([100.0] * 39 + [102.0], buy_date=buy_date)

    assert result.holding_trading_days >= 20
    assert result.signals.zombie_stagnant is True
    assert result.status == "EXIT_ALERT"
    assert any("20일 횡보(좀비) 기준" in reason for reason in result.reasons)


def test_overhang_alert_and_time_stop_are_independent_exit_signals() -> None:
    overhang = _evaluate([100.0] * 40, overhang_event_count=1)
    days = _trading_days(AS_OF, 40)
    time_stop = _evaluate([102.0] * 40, buy_date=days[0])

    assert overhang.signals.overhang_alert is True
    assert overhang.status == "EXIT_ALERT"
    assert time_stop.holding_trading_days == 39
    assert time_stop.signals.time_stop_hit is True


def test_first_and_second_take_profit_signals_raise_defensive_stop() -> None:
    first = _evaluate([100.0] * 39 + [118.0])
    second = _evaluate([100.0] * 39 + [140.0])

    assert first.status == "TAKE_PROFIT"
    assert first.signals.take_profit_1_hit is True
    assert first.signals.take_profit_2_hit is False
    assert first.suggested_stop_price >= 100
    assert second.status == "TAKE_PROFIT"
    assert second.signals.take_profit_1_hit is True
    assert second.signals.take_profit_2_hit is True


def test_second_take_profit_can_trigger_near_52_week_high() -> None:
    highs = [125.0] * 39 + [125.0]
    result = _evaluate([100.0] * 39 + [120.0], highs=highs)

    assert result.return_pct == 20.0
    assert result.dist_from_52w_high_pct >= -8.0
    assert result.signals.take_profit_2_hit is True


def test_empty_watchlist_returns_without_touching_collectors() -> None:
    class UnexpectedCollector:
        def __getattr__(self, name: str) -> Any:
            raise AssertionError(f"external collector called: {name}")

    snapshot = build_exit_snapshot(
        Watchlist(schema_version="1.0.0", positions=[]),
        market_date=AS_OF,
        naver_collector=UnexpectedCollector(),
        dart_collector=UnexpectedCollector(),
    )

    assert snapshot.positions == []
    assert snapshot.meta.total_positions == 0
    assert snapshot.meta.data_sources == []


def test_exit_cli_live_and_validate_use_mock_naver_and_dart(tmp_path: Path, monkeypatch, capsys) -> None:
    days = _trading_days(AS_OF, 40)
    buy_date = days[-10]

    class MockNaver:
        def __init__(self, **kwargs: Any) -> None:
            self.daily_calls = 0
            self.flow_calls = 0

        def get_market_master(self, market_date: date, markets: tuple[str, ...]) -> list[dict[str, Any]]:
            return [{
                "ticker": "123456", "name": "테스트종목", "market": "KOSDAQ",
                "market_cap": 100_000_000_000,
            }]

        def get_industry_map(self, market_date: date) -> dict[str, str]:
            return {"0262": "생물공학"}

        def get_stock_profile(self, ticker: str, *, cache_date: date) -> dict[str, Any]:
            return {"name": "테스트종목", "sector": None, "industry_code": "262"}

        def get_daily_market_data(self, ticker: str, start_date: date, end_date: date) -> list[dict[str, Any]]:
            self.daily_calls += 1
            return _daily([100.0] * 39 + [105.0], end_day=end_date)

        def get_investor_trading_value(
            self, ticker: str, start_date: date, end_date: date, *, max_pages: int
        ) -> list[dict[str, Any]]:
            self.flow_calls += 1
            return [
                {"date": day.isoformat(), "foreign": 100_000_000, "institutional": 50_000_000}
                for day in days[-20:]
            ]

        def get_index_daily_market_data(
            self, market: str, start_date: date, end_date: date
        ) -> list[dict[str, Any]]:
            index_days = _trading_days(end_date, 60)
            return [
                {"date": day.isoformat(), "close": 2_000.0 - index}
                for index, day in enumerate(index_days)
            ]

    class MockDart:
        calls: list[dict[str, Any]] = []

        def __init__(self, api_key: str, **kwargs: Any) -> None:
            assert api_key == "test-key"

        def get_company_events(self, ticker: str, **kwargs: Any) -> dict[str, Any]:
            self.calls.append({"ticker": ticker, **kwargs})
            return {"available": True, "overhang_event_count": 1}

    monkeypatch.setenv("OPENDART_API_KEY", "test-key")
    MockDart.calls.clear()
    monkeypatch.setattr(exit_monitor, "NaverCollector", MockNaver)
    monkeypatch.setattr(exit_monitor, "DartCollector", MockDart)
    watchlist_path = tmp_path / "watchlist.json"
    output_path = tmp_path / "exit.json"
    watchlist_path.write_text(
        json.dumps({
            "schema_version": "1.0.0",
            "positions": [{
                "ticker": "123456", "name": "테스트종목", "avg_buy_price": 100,
                "buy_date": buy_date.isoformat(), "shares": 10,
            }],
        }),
        encoding="utf-8",
    )

    result = cli.main([
        "exit", "--live", "--watchlist", str(watchlist_path), "--output", str(output_path),
        "--date", AS_OF.isoformat(),
    ])
    assert result == 0, capsys.readouterr().err
    snapshot = ExitSnapshot.model_validate_json(output_path.read_text(encoding="utf-8"))
    position = snapshot.positions[0]
    assert snapshot.meta.market_regime == "BEAR"
    assert position.market == "KOSDAQ"
    assert position.sector == "생물공학"
    assert position.signals.overhang_alert is True
    assert snapshot.meta.data_sources == ["naver_stock_api", "opendart"]
    assert MockDart.calls[0]["overhang_lookback_days"] == (AS_OF - buy_date).days - 1

    validate_result = cli.main(["validate-exit", "--input", str(output_path)])
    assert validate_result == 0

    no_dart_path = tmp_path / "exit-without-dart.json"
    disabled_result = cli.main([
        "exit", "--live", "--watchlist", str(watchlist_path), "--output", str(no_dart_path),
        "--date", AS_OF.isoformat(), "--disable-dart",
    ])
    assert disabled_result == 0
    without_dart = ExitSnapshot.model_validate_json(no_dart_path.read_text(encoding="utf-8"))
    assert without_dart.meta.data_sources == ["naver_stock_api"]
    assert without_dart.positions[0].signals.overhang_alert is False
    assert without_dart.positions[0].status == "HOLD"


def test_exit_cli_without_live_writes_sample_fixture(tmp_path: Path) -> None:
    output_path = tmp_path / "sample-exit.json"

    assert cli.main(["exit", "--output", str(output_path)]) == 0
    written = ExitSnapshot.model_validate_json(output_path.read_text(encoding="utf-8"))
    assert written.meta.data_mode == "sample"


def test_resolve_ticker_query_prefers_exact_then_partial_name() -> None:
    listings = [
        {"ticker": "000001", "name": "삼성전자우"},
        {"ticker": "000002", "name": "삼성전자"},
    ]

    assert exit_monitor.resolve_ticker_query("000002", listings) == ("000002", "삼성전자")
    assert exit_monitor.resolve_ticker_query("삼성전자", listings) == ("000002", "삼성전자")
    assert exit_monitor.resolve_ticker_query("삼성", listings) == ("000001", "삼성전자우")
    assert exit_monitor.resolve_ticker_query("테스트 (123456)", listings) == ("123456", "테스트 (123456)")
    with pytest.raises(ValueError, match="찾을 수 없습니다"):
        exit_monitor.resolve_ticker_query("존재하지 않는 종목", listings)


def test_exit_check_cli_resolves_name_and_writes_snapshot(tmp_path: Path, monkeypatch, capsys) -> None:
    buy_date = _trading_days(AS_OF, 40)[-10]

    class MockNaver:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def get_market_master(self, market_date: date, markets: tuple[str, ...]) -> list[dict[str, Any]]:
            return [{
                "ticker": "123456", "name": "테스트종목", "market": "KOSDAQ",
                "market_cap": 100_000_000_000,
            }]

        def get_industry_map(self, market_date: date) -> dict[str, str]:
            return {}

        def get_stock_profile(self, ticker: str, *, cache_date: date) -> dict[str, Any]:
            return {"name": "테스트종목", "sector": "테스트업종", "market": "KOSDAQ"}

        def get_daily_market_data(self, ticker: str, start_date: date, end_date: date) -> list[dict[str, Any]]:
            return _daily([100.0] * 39 + [119.0], end_day=end_date)

        def get_investor_trading_value(
            self, ticker: str, start_date: date, end_date: date, *, max_pages: int
        ) -> list[dict[str, Any]]:
            return []

    monkeypatch.setattr(cli, "NaverCollector", MockNaver)
    output = tmp_path / "exit-check.json"
    result = cli.main([
        "exit-check", "--query", "테스트", "--buy-price", "100", "--buy-date", buy_date.isoformat(),
        "--date", AS_OF.isoformat(), "--output", str(output), "--disable-dart",
    ])

    captured = capsys.readouterr()
    assert result == 0, captured.err
    snapshot = ExitSnapshot.model_validate_json(output.read_text(encoding="utf-8"))
    assert snapshot.positions[0].ticker == "123456"
    assert snapshot.positions[0].name == "테스트종목"
    assert snapshot.positions[0].status == "HOLD"
    assert "테스트종목 (123456)" in captured.out

    standard = cli.exit_check_command(
        "123456", 100, buy_date, preset="standard", market_date=AS_OF, disable_dart=True
    )
    assert standard.positions[0].status == "TAKE_PROFIT"


def test_naver_static_wics_fallback_provides_korean_names_when_network_fails() -> None:
    class OfflineClient:
        def get_json(self, url: str, **kwargs: Any) -> Any:
            raise RuntimeError("offline")

        def get_bytes(self, url: str, **kwargs: Any) -> bytes:
            raise RuntimeError("blocked")

    mapping = NaverCollector(client=OfflineClient()).get_industry_map(AS_OF)

    assert mapping["0261"] == "제약"
    assert mapping["262"] == "생물공학"
    assert mapping["0264"] == "백화점과일반상점"
    assert mapping["0267"] == "IT서비스"
    assert mapping["0278"] == "반도체와반도체장비"
    assert mapping["0282"] == "전자장비와기기"
    assert mapping["0299"] == "기계"

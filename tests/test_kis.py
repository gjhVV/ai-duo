from __future__ import annotations

from datetime import date
import json

from k_bottom_radar.cli import kis_sync_command, main
from k_bottom_radar.collectors.kis import KISCollector, sync_watchlist
from k_bottom_radar.exit_models import Watchlist, WatchlistPosition


ENV = {
    "KIS_APP_KEY": "fake-key-secret",
    "KIS_APP_SECRET": "fake-app-secret",
    "KIS_ACCOUNT_NO": "1234567801",
    "KIS_ENV": "VTS",
}


class Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, balance_responses):
        self.balance_responses = list(balance_responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append(("post", url, kwargs))
        return Response({"access_token": "private-token-value"})

    def get(self, url, **kwargs):
        self.calls.append(("get", url, kwargs))
        return Response(self.balance_responses.pop(0))


def existing_watchlist() -> Watchlist:
    return Watchlist(
        schema_version="1.0.0",
        positions=[
            WatchlistPosition(
                ticker="000001", name="기존 종목", avg_buy_price=1000,
                buy_date=date(2026, 1, 2), shares=4, stop_loss_pct=-7,
                take_profit_1_pct=12, take_profit_2_pct=25,
                trailing_stop_pct=-9, use_atr_trailing=False, notes="수동 기록",
            ),
            WatchlistPosition(
                ticker="000002", name="매도된 KIS 종목", avg_buy_price=1000,
                buy_date=date(2026, 1, 2), shares=3, notes="[KIS: old sync]",
            ),
            WatchlistPosition(
                ticker="000003", name="수동 보유", avg_buy_price=1000,
                buy_date=date(2026, 1, 3), shares=2, notes="수동 종목",
            ),
        ],
    )


def test_kis_read_only_endpoints_retries_opsq0008_once() -> None:
    session = FakeSession([
        {"rt_cd": "1", "msg_cd": "OPSQ0008"},
        {"rt_cd": "0", "output1": [{"pdno": "000001", "prdt_name": "종목", "hldg_qty": "4", "pchs_avg_pric": "1234.5"}]},
    ])
    holdings = KISCollector.from_env(environ=ENV, session=session).get_holdings()
    assert holdings == [{"ticker": "000001", "name": "종목", "shares": 4, "avg_buy_price": 1234}]
    assert len(session.calls) == 3
    urls = [call[1] for call in session.calls]
    assert urls[0].endswith("/oauth2/tokenP")
    assert all(url.endswith("/uapi/domestic-stock/v1/trading/inquire-balance") for url in urls[1:])
    assert session.calls[1][2]["headers"]["tr_id"] == "VTTC8434R"
    assert "order" not in " ".join(urls).lower()


def test_vts_place_order_uses_only_mock_vts_cash_order_endpoint() -> None:
    class OrderSession:
        def __init__(self):
            self.calls = []

        def post(self, url, **kwargs):
            self.calls.append((url, kwargs))
            if url.endswith("/oauth2/tokenP"):
                return Response({"access_token": "private-token-value"})
            return Response({"rt_cd": "0", "output": {"ODNO": "mock-order-1"}})

    session = OrderSession()
    collector = KISCollector.from_env(environ=ENV, session=session)
    result = collector.place_order("000001", "BUY", 10, 1000)
    assert result == {"status": "SUBMITTED", "order_no": "mock-order-1"}
    order_url, order_request = session.calls[-1]
    assert order_url.endswith("/uapi/domestic-stock/v1/trading/order-cash")
    assert order_request["headers"]["tr_id"] == "VTTC0802U"
    assert order_request["json"]["ORD_QTY"] == "10"
    assert all("/uapi/domestic-stock/v1/trading/order-cash" in url or url.endswith("/oauth2/tokenP") for url, _ in session.calls)


def test_kis_merge_preserves_manual_rules_removes_only_tagged_and_adds_preset() -> None:
    old = existing_watchlist()
    merged, counts = sync_watchlist(
        old,
        [
            {"ticker": "000001", "name": "갱신 이름", "shares": 8, "avg_buy_price": 1200},
            {"ticker": "000004", "name": "신규 종목", "shares": 5, "avg_buy_price": 2000},
        ],
        market_date=date(2026, 12, 24),
        preset="standard",
    )
    positions = {position.ticker: position for position in merged.positions}
    assert set(positions) == {"000001", "000003", "000004"}
    assert positions["000001"].buy_date == date(2026, 1, 2)
    assert positions["000001"].stop_loss_pct == -7
    assert positions["000001"].use_atr_trailing is False
    assert positions["000001"].notes == "수동 기록"
    assert positions["000001"].shares == 8
    assert positions["000004"].buy_date == date(2026, 12, 24)
    assert positions["000004"].use_atr_trailing is True
    assert positions["000004"].stop_loss_pct == -8
    assert counts == {"added": 1, "updated": 1, "removed": 1}


def test_replace_all_replaces_manual_positions() -> None:
    merged, counts = sync_watchlist(
        existing_watchlist(),
        [{"ticker": "000009", "name": "KIS only", "shares": 1, "avg_buy_price": 2000}],
        market_date=date(2026, 12, 24), preset="smallcap", replace_all=True,
    )
    assert [position.ticker for position in merged.positions] == ["000009"]
    assert counts == {"added": 1, "updated": 0, "removed": 0}


def test_no_credentials_preserves_watchlist_and_real_is_blocked(tmp_path, capsys) -> None:
    path = tmp_path / "watchlist.json"
    original = existing_watchlist().model_dump_json(indent=2)
    path.write_text(original, encoding="utf-8")
    result = kis_sync_command(path, environ={})
    assert result["status"] == "SKIPPED_NO_CREDENTIALS"
    assert path.read_text(encoding="utf-8") == original
    blocked = kis_sync_command(
        path, environ={**ENV, "KIS_ENV": "REAL"}, session=FakeSession([])
    )
    assert blocked["status"] == "BLOCKED_REAL_CONFIRM"
    try:
        KISCollector("fake-key", "fake-secret", "12345678", environment="REAL")
    except PermissionError:
        pass
    else:
        raise AssertionError("direct REAL collector construction must require confirmation")
    assert main(["kis-sync", "--watchlist", str(path)]) == 0
    assert "SKIPPED_NO_CREDENTIALS" in capsys.readouterr().out


def test_dry_run_does_not_write_watchlist() -> None:
    session = FakeSession([{"rt_cd": "0", "output1": []}])
    from k_bottom_radar.cli import kis_sync_command
    # The missing path is not opened when no output write is requested only
    # after validation; use an existing valid watchlist here.
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "watchlist.json"
        content = existing_watchlist().model_dump_json(indent=2)
        path.write_text(content, encoding="utf-8")
        result = kis_sync_command(path, environ=ENV, session=session, dry_run=True)
        assert result["status"] == "DRY_RUN"
        assert path.read_text(encoding="utf-8") == content


def test_first_sync_creates_missing_watchlist(tmp_path) -> None:
    path = tmp_path / "watchlist.json"
    session = FakeSession([{
        "rt_cd": "0",
        "output1": [{"pdno": "000005", "prdt_name": "첫 보유", "hldg_qty": "2", "pchs_avg_pric": "500"}],
    }])
    result = kis_sync_command(path, environ=ENV, session=session, market_date=date(2026, 12, 24))
    saved = Watchlist.model_validate_json(path.read_text(encoding="utf-8"))
    assert result["status"] == "SYNCED"
    assert saved.positions[0].ticker == "000005"
    assert saved.positions[0].buy_date == date(2026, 12, 24)


def test_daily_vts_orders_share_balance_token_and_read_account_pnl():
    session = FakeSession([
        {"rt_cd": "0", "output1": [], "output2": [{"asst_icdc_erng_rt": "-3.26"}]},
        {"rt_cd": "0", "output1": [
            {"ord_dt": "20261223", "pdno": "0008Z0", "sll_buy_dvsn_cd": "01"},
            {"ord_dt": "20261223", "pdno": "000001", "sll_buy_dvsn_cd": "02"},
        ]},
    ])
    trader = KISCollector.from_env(environ=ENV, session=session)
    assert trader.get_holdings() == []
    assert trader.daily_pnl_pct == -3.26
    assert trader.get_daily_orders(date(2026, 12, 23)) == {("0008Z0", "SELL"), ("000001", "BUY")}
    assert len(session.calls) == 3
    assert session.calls[-1][2]["headers"]["tr_id"] == "VTTC0081R"

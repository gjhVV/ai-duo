"""KIS balance sync plus an explicit VTS-only domestic cash order endpoint.

The order method hard-blocks REAL accounts and is only called by the guarded
intraday trader after its explicit execute flag and market-hours checks.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
import math
import os
from time import monotonic
from typing import Any

from ..exit_models import Watchlist, WatchlistPosition
from ..models import normalize_ticker_code


REAL_BASE_URL = "https://openapi.koreainvestment.com:9443"
VTS_BASE_URL = "https://openapivts.koreainvestment.com:29443"
TOKEN_PATH = "/oauth2/tokenP"
BALANCE_PATH = "/uapi/domestic-stock/v1/trading/inquire-balance"
REAL_BALANCE_TR = "TTTC8434R"
VTS_BALANCE_TR = "VTTC8434R"
DAILY_ORDERS_PATH = "/uapi/domestic-stock/v1/trading/inquire-daily-ccld"
ORDER_PATH = "/uapi/domestic-stock/v1/trading/order-cash"
VTS_BUY_ORDER_TR = "VTTC0802U"
VTS_SELL_ORDER_TR = "VTTC0801U"
REAL_CONFIRMATION = "YES_I_UNDERSTAND"


def has_kis_credentials(environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    return all(str(env.get(key, "")).strip() for key in ("KIS_APP_KEY", "KIS_APP_SECRET", "KIS_ACCOUNT_NO"))


def _parse_account(value: str) -> tuple[str, str]:
    digits = str(value).strip()
    if not digits.isdigit() or len(digits) not in {8, 10}:
        raise ValueError("KIS_ACCOUNT_NO must contain 8 or 10 digits")
    return (digits[:8], digits[8:] if len(digits) == 10 else "01")


def _number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


class KISCollector:
    """Fetch account holdings over the documented read-only KIS endpoints."""

    def __init__(
        self,
        app_key: str,
        app_secret: str,
        account_no: str,
        *,
        environment: str = "VTS",
        confirm_real: str | None = None,
        session: Any | None = None,
    ) -> None:
        self.app_key = app_key
        self.app_secret = app_secret
        self.cano, self.product_code = _parse_account(account_no)
        self.environment = environment.upper()
        if self.environment not in {"VTS", "REAL"}:
            raise ValueError("KIS environment must be VTS or REAL")
        if self.environment == "REAL" and confirm_real != REAL_CONFIRMATION:
            raise PermissionError("KIS REAL mode is blocked without explicit confirmation")
        self.base_url = REAL_BASE_URL if self.environment == "REAL" else VTS_BASE_URL
        self.balance_tr = REAL_BALANCE_TR if self.environment == "REAL" else VTS_BALANCE_TR
        self._cached_access_token: str | None = None
        self._access_token_expires_at = 0.0
        if session is None:
            import requests

            session = requests.Session()
        self.session = session
        self.daily_pnl_pct: float | None = None

    @classmethod
    def from_env(
        cls,
        *,
        environ: Mapping[str, str] | None = None,
        session: Any | None = None,
    ) -> KISCollector | None:
        env = os.environ if environ is None else environ
        if not has_kis_credentials(env):
            return None
        environment = str(env.get("KIS_ENV", "VTS")).strip().upper() or "VTS"
        if environment == "REAL" and env.get("KIS_CONFIRM_REAL") != REAL_CONFIRMATION:
            raise PermissionError("KIS REAL mode is blocked without explicit confirmation")
        return cls(
            str(env["KIS_APP_KEY"]),
            str(env["KIS_APP_SECRET"]),
            str(env["KIS_ACCOUNT_NO"]),
            environment=environment,
            confirm_real=env.get("KIS_CONFIRM_REAL"),
            session=session,
        )

    def _request_json(self, method: str, url: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = getattr(self.session, method)(url, timeout=15, **kwargs)
            if hasattr(response, "raise_for_status"):
                response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            # Do not include transport exception text: some HTTP clients attach
            # request headers or query parameters to their messages.
            raise RuntimeError("KIS API request failed") from None
        if not isinstance(payload, dict):
            raise RuntimeError("KIS API returned an invalid response")
        if getattr(response, "headers", {}).get("tr_cont") in {"F", "M"}:
            raise RuntimeError("KIS response is incomplete, refusing partial account state")
        return payload

    def _access_token(self) -> str:
        now = monotonic()
        if self._cached_access_token and now < self._access_token_expires_at:
            return self._cached_access_token
        payload = self._request_json(
            "post",
            f"{self.base_url}{TOKEN_PATH}",
            json={
                "grant_type": "client_credentials",
                "appkey": self.app_key,
                "appsecret": self.app_secret,
            },
            headers={"content-type": "application/json"},
        )
        token = payload.get("access_token")
        if not isinstance(token, str) or not token:
            raise RuntimeError("KIS token issuance failed")
        lifetime = _number(payload.get("expires_in"), 300.0)
        if lifetime <= 0:
            lifetime = 300.0
        self._cached_access_token = token
        self._access_token_expires_at = now + max(1.0, lifetime - min(60.0, lifetime * 0.05))
        return token

    def get_holdings(self) -> list[dict[str, Any]]:
        self.daily_pnl_pct = None
        token = self._access_token()
        headers = {
            "authorization": f"Bearer {token}",
            "appkey": self.app_key,
            "appsecret": self.app_secret,
            "tr_id": self.balance_tr,
            "custtype": "P",
        }
        params = {
            "CANO": self.cano,
            "ACNT_PRDT_CD": self.product_code,
            "AFHR_FLPR_YN": "N",
            "OFL_YN": "",
            "INQR_DVSN": "02",
            "UNPR_DVSN": "01",
            "FUND_STTL_ICLD_YN": "N",
            "FNCG_AMT_AUTO_RDPT_YN": "N",
            "PRCS_DVSN": "00",
            "CTX_AREA_FK100": "",
            "CTX_AREA_NK100": "",
        }
        payload: dict[str, Any] | None = None
        for attempt in range(2):
            payload = self._request_json(
                "get", f"{self.base_url}{BALANCE_PATH}", params=params, headers=headers
            )
            if str(payload.get("rt_cd")) == "0":
                break
            if payload.get("msg_cd") == "OPSQ0008" and attempt == 0:
                continue
            raise RuntimeError("KIS balance inquiry failed")
        if payload is None or str(payload.get("rt_cd")) != "0":
            raise RuntimeError("KIS balance inquiry failed")
        summary = payload.get("output2")
        if isinstance(summary, list) and summary and isinstance(summary[0], Mapping):
            rate = _number(summary[0].get("asst_icdc_erng_rt"), math.nan)
            if math.isfinite(rate):
                self.daily_pnl_pct = rate
        rows = payload.get("output1")
        if not isinstance(rows, list):
            raise RuntimeError("KIS balance response has invalid holdings")
        holdings: list[dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            shares = int(max(0, _number(row.get("hldg_qty"))))
            if shares <= 0:
                continue
            ticker = normalize_ticker_code(row.get("pdno", row.get("ticker")))
            try:
                ticker = str(ticker)
                if len(ticker) != 6 or not ticker.isalnum():
                    continue
            except Exception:
                continue
            price = int(round(_number(row.get("pchs_avg_pric", row.get("avg_buy_price")))))
            if price <= 0:
                continue
            holdings.append(
                {
                    "ticker": ticker,
                    "name": str(row.get("prdt_name", row.get("name", ticker)) or ticker),
                    "shares": shares,
                    "avg_buy_price": price,
                }
            )
        return holdings

    def get_daily_orders(self, day: date) -> set[tuple[str, str]]:
        """Reconcile today's VTS orders, including unfilled and partial orders."""
        if self.environment != "VTS":
            raise RuntimeError("Order reconciliation requires VTS")
        trading_day = day.strftime("%Y%m%d")
        payload = self._request_json(
            "get", f"{self.base_url}{DAILY_ORDERS_PATH}",
            headers={
                "authorization": f"Bearer {self._access_token()}",
                "appkey": self.app_key, "appsecret": self.app_secret,
                "tr_id": "VTTC0081R", "custtype": "P",
            },
            params={
                "CANO": self.cano, "ACNT_PRDT_CD": self.product_code,
                "INQR_STRT_DT": trading_day, "INQR_END_DT": trading_day,
                "SLL_BUY_DVSN_CD": "00", "PDNO": "", "CCLD_DVSN": "00",
                "INQR_DVSN": "00", "INQR_DVSN_3": "00", "ORD_GNO_BRNO": "",
                "ODNO": "", "INQR_DVSN_1": "", "CTX_AREA_FK100": "",
                "CTX_AREA_NK100": "", "EXCG_ID_DVSN_CD": "KRX",
            },
        )
        rows = payload.get("output1")
        if str(payload.get("rt_cd")) != "0" or not isinstance(rows, list):
            raise RuntimeError("VTS order reconciliation failed")
        orders = set()
        for row in rows:
            if not isinstance(row, Mapping) or row.get("ord_dt") != trading_day:
                raise RuntimeError("Invalid VTS order date")
            side = {"01": "SELL", "02": "BUY"}.get(row.get("sll_buy_dvsn_cd"))
            ticker = normalize_ticker_code(row.get("pdno"))
            if not side or not isinstance(ticker, str) or not ticker.isalnum() or len(ticker) != 6:
                raise RuntimeError("Invalid VTS order details")
            orders.add((ticker, side))
        return orders

    def place_order(
        self, ticker: str, side: str, quantity: int, price: int
    ) -> dict[str, Any]:
        """Submit one limit order through the VTS cash-order endpoint only."""
        if self.environment == "REAL":
            raise RuntimeError("REAL account auto-trading is hard-blocked")
        if self.environment != "VTS":
            raise RuntimeError("KIS cash orders are only available in VTS")
        normalized_side = str(side).upper()
        if normalized_side not in {"BUY", "SELL"}:
            raise ValueError("side must be BUY or SELL")
        normalized_ticker = normalize_ticker_code(ticker)
        if not isinstance(normalized_ticker, str) or len(normalized_ticker) != 6 or not normalized_ticker.isalnum():
            raise ValueError("ticker must be a six-character KRX code")
        if quantity < 1 or price < 1:
            raise ValueError("quantity and limit price must be positive")
        payload = self._request_json(
            "post",
            f"{self.base_url}{ORDER_PATH}",
            json={
                "CANO": self.cano,
                "ACNT_PRDT_CD": self.product_code,
                "PDNO": normalized_ticker,
                "ORD_DVSN": "00",
                "ORD_QTY": str(quantity),
                "ORD_UNPR": str(price),
            },
            headers={
                "content-type": "application/json; charset=utf-8",
                "authorization": f"Bearer {self._access_token()}",
                "appkey": self.app_key,
                "appsecret": self.app_secret,
                "tr_id": VTS_BUY_ORDER_TR if normalized_side == "BUY" else VTS_SELL_ORDER_TR,
                "custtype": "P",
            },
        )
        if str(payload.get("rt_cd")) != "0":
            raise RuntimeError("KIS VTS order submission failed")
        output = payload.get("output", {})
        order_no = output.get("ODNO") if isinstance(output, Mapping) else None
        return {"status": "SUBMITTED", "order_no": str(order_no) if order_no else None}


def sync_watchlist(
    watchlist: Watchlist,
    holdings: Sequence[Mapping[str, Any]],
    *,
    market_date: date,
    preset: str,
    replace_all: bool = False,
) -> tuple[Watchlist, dict[str, int]]:
    """Merge current positive balances while retaining manual trade settings."""
    if preset not in {"smallcap", "standard"}:
        raise ValueError("preset must be 'smallcap' or 'standard'")
    rules = {
        "smallcap": (-10.0, 20.0, 45.0, -13.0),
        "standard": (-8.0, 18.0, 35.0, -10.0),
    }[preset]
    held: dict[str, dict[str, Any]] = {}
    for raw in holdings:
        ticker = str(normalize_ticker_code(raw.get("ticker")))
        shares = int(max(0, _number(raw.get("shares"))))
        price = int(round(_number(raw.get("avg_buy_price"))))
        if shares > 0 and price > 0:
            held[ticker] = {
                "ticker": ticker,
                "name": str(raw.get("name") or ticker),
                "shares": shares,
                "avg_buy_price": price,
            }
    old_by_ticker = {position.ticker: position for position in watchlist.positions}
    merged: list[WatchlistPosition] = []
    added = updated = removed = 0
    if not replace_all:
        for position in watchlist.positions:
            current = held.get(position.ticker)
            if current is not None:
                merged.append(
                    position.model_copy(
                        update={
                            "name": current["name"],
                            "avg_buy_price": current["avg_buy_price"],
                            "shares": current["shares"],
                        }
                    )
                )
                updated += 1
            elif "[KIS:" not in position.notes.upper():
                merged.append(position)
            else:
                removed += 1
    for ticker, current in held.items():
        if ticker in old_by_ticker and not replace_all:
            continue
        stop_loss, take_profit_1, take_profit_2, trailing_stop = rules
        merged.append(
            WatchlistPosition(
                ticker=ticker,
                name=current["name"],
                avg_buy_price=current["avg_buy_price"],
                buy_date=market_date,
                shares=current["shares"],
                stop_loss_pct=stop_loss,
                take_profit_1_pct=take_profit_1,
                take_profit_2_pct=take_profit_2,
                trailing_stop_pct=trailing_stop,
                use_atr_trailing=True,
                notes="[KIS: synced holding]",
            )
        )
        added += 1
    merged.sort(key=lambda position: position.ticker)
    return Watchlist(schema_version=watchlist.schema_version, positions=merged), {
        "added": added,
        "updated": updated,
        "removed": removed,
    }

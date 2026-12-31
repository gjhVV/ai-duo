"""Daily bars from a local archive of the public KRX price feed."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import logging
from pathlib import Path
from typing import Any
import zlib

import numpy as np
import pandas as pd

from ..pipeline import _is_common_stock


_COLUMNS = ("ticker", "name", "market", "close", "change", "high", "low", "volume", "shares")
_TEXT = {name: str for name in _COLUMNS[:3]}


@dataclass(frozen=True)
class PublicPrices:
    """Archive rows per common stock, including stocks that were later delisted."""

    first_day: date
    last_day: date
    listings: dict[str, dict[str, str]]
    frames: dict[str, pd.DataFrame]

    def daily(self, ticker: str) -> list[dict[str, Any]]:
        """Return bars on the latest close's price basis, oldest first.

        The feed has no opening price, so the adjusted previous close clamped to
        the day's range stands in for it. Market cap and trading value stay on
        the actual prices and share count of each day.
        """
        frame = self.frames.get(ticker)
        if frame is None:
            return []
        close, change, high, low, volume, shares = (
            frame[name].to_numpy(dtype=float) for name in _COLUMNS[3:]
        )
        # KRX quotes the change against a base price that already reflects splits
        # and rights issues, so base / previous close is that day's adjustment.
        base = close - change
        base_ok = np.isfinite(base) & (base > 0)
        steps = np.ones(len(close))
        steps[1:] = np.where(base_ok[1:], base[1:] / close[:-1], 1.0)
        factor = np.append(np.cumprod(steps[::-1])[::-1][1:], 1.0)
        # Halted sessions report zero for the high and low.
        high = np.where(high > 0, high, close)
        low = np.where(low > 0, low, close)
        opening = np.where(base_ok, np.clip(base, low, high), close)
        volume, shares = np.nan_to_num(volume), np.nan_to_num(shares)
        columns = (
            *(np.round(values * factor, 4).tolist() for values in (opening, high, low, close)),
            volume.tolist(), (close * volume).tolist(), (close * shares).tolist(),
        )
        keys = ("date", "open", "high", "low", "close", "volume", "trading_value", "market_cap")
        return [dict(zip(keys, row)) for row in zip(frame["date"], *columns)]


def load_public_prices(directory: str | Path, start: date, end: date) -> PublicPrices | None:
    """Read headerless ``YYYYMMDD.csv.gz`` files, or return None when there are none."""
    frames: list[pd.DataFrame] = []
    for path in sorted(Path(directory).glob("*.csv.gz")):
        try:
            day = datetime.strptime(path.name, "%Y%m%d.csv.gz").date()
        except ValueError:
            continue
        if not start <= day <= end:
            continue
        try:
            frame = pd.read_csv(
                path, header=None, names=_COLUMNS, usecols=range(len(_COLUMNS)),
                dtype=_TEXT, keep_default_na=False,
            )
        except (OSError, EOFError, ValueError, zlib.error) as exc:
            logging.getLogger(__name__).warning("Unreadable price archive %s: %s", path.name, exc)
            continue
        for name in _COLUMNS[3:]:
            frame[name] = pd.to_numeric(frame[name], errors="coerce")
        frame = frame[frame["market"].isin(("KOSPI", "KOSDAQ")) & (frame["close"] > 0)]
        if not frame.empty:
            frames.append(frame.assign(date=day, ticker=frame["ticker"].str.strip().str[-6:]))
    if not frames:
        return None
    data = pd.concat(frames, ignore_index=True)
    latest = data.drop_duplicates("ticker", keep="last")
    listings = {
        ticker: {"ticker": ticker, "name": name, "market": market}
        for ticker, name, market in zip(latest["ticker"], latest["name"], latest["market"])
        if _is_common_stock(name, {})
    }
    by_ticker = data.drop(columns=["name", "market"]).groupby("ticker", sort=False)
    return PublicPrices(
        first_day=data["date"].iloc[0],
        last_day=data["date"].iloc[-1],
        listings=listings,
        frames={ticker: frame for ticker, frame in by_ticker if ticker in listings},
    )

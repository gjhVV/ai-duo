"""Local public-data price archive loading and bootstrap integration."""

from __future__ import annotations

import gzip
from datetime import date, timedelta
from pathlib import Path

import pytest

import k_bottom_radar.ml.bootstrap as bootstrap_module
from k_bottom_radar.collectors.public_prices import load_public_prices
from k_bottom_radar.ml.ledger import load_ledger

from test_ml_bootstrap import END_DAY, MonthlyNaver, _monthly

SHARES = 1_000_000_000


def _write(folder: Path, day: date, *rows: tuple) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    text = "".join(",".join(map(str, row)) + "\n" for row in rows)
    (folder / f"{day:%Y%m%d}.csv.gz").write_bytes(gzip.compress(text.encode("utf-8")))


def test_loader_adjusts_prices_and_keeps_actual_market_cap(tmp_path: Path) -> None:
    first, second, third = date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 7)
    # A 5:1 split takes effect on the second day: 10,000 becomes a 2,000 base price.
    _write(tmp_path, first, ("A000001", "분할전자", "KOSPI", 10_000, 500, 10_100, 9_000, 100, 1_000))
    _write(tmp_path, second, ("000001", "분할전자", "KOSPI", 2_200, 200, 2_300, 2_100, 500, 5_000))
    # Trading halt: the archive reports zero highs, lows and volume.
    _write(tmp_path, third, ("000001", "분할전자", "KOSPI", 2_200, 0, 0, 0, 0, 5_000))

    prices = load_public_prices(tmp_path, first, third)
    assert prices is not None
    assert (prices.first_day, prices.last_day) == (first, third)
    split, after, halted = prices.daily("000001")

    assert split["date"] == first
    assert [split[key] for key in ("open", "high", "low", "close")] == pytest.approx([1900, 2020, 1800, 2000])
    assert split["market_cap"] == 10_000 * 1_000
    assert split["trading_value"] == 10_000 * 100
    # The previous close (2,000) sits below the day's low, so the open is clamped.
    assert [after[key] for key in ("open", "high", "low", "close")] == [2100, 2300, 2100, 2200]
    assert after["market_cap"] == 2_200 * 5_000
    assert [halted[key] for key in ("open", "high", "low", "close")] == [2200] * 4


def test_loader_ignores_invalid_change_and_non_common_listings(tmp_path: Path) -> None:
    first, second = date(2026, 1, 5), date(2026, 1, 6)
    _write(
        tmp_path, first,
        ("000001", "상폐전자", "KOSDAQ", 500, 0, 510, 490, 10, 100),
        ("000002", "정상전자", "KOSPI", 1_000, 0, 1_010, 990, 10, 100),
        ("000005", "정상전자우", "KOSPI", 1_000, 0, 1_010, 990, 10, 100),
        ("000006", "코넥스전자", "KONEX", 1_000, 0, 1_010, 990, 10, 100),
        ("000007", "무가격", "KOSPI", 0, 0, 0, 0, 0, 100),
    )
    _write(tmp_path, second, ("000002", "정상전자", "KOSPI", 1_100, 1_100, 1_110, 1_090, 10, 100))
    (tmp_path / "20260107.csv.gz").write_bytes(b"not gzip")
    (tmp_path / "20260108.csv").write_text("ignored")

    prices = load_public_prices(tmp_path, first, date(2026, 1, 31))
    assert prices is not None
    assert prices.last_day == second
    assert prices.listings == {
        "000001": {"ticker": "000001", "name": "상폐전자", "market": "KOSDAQ"},
        "000002": {"ticker": "000002", "name": "정상전자", "market": "KOSPI"},
    }
    old, latest = prices.daily("000002")
    assert old["close"] == 1_000  # close - vs == 0 cannot be used as a base price.
    assert latest["open"] == latest["close"] == 1_100
    assert prices.daily("999999") == []


@pytest.mark.parametrize("prepare", [lambda path: None, lambda path: path.mkdir()])
def test_loader_returns_none_without_usable_files(tmp_path: Path, prepare) -> None:
    folder = tmp_path / "prices"
    prepare(folder)
    assert load_public_prices(folder, date(2020, 1, 1), END_DAY) is None


def _archive(folder: Path, naver: MonthlyNaver, last_day: date, first_day: date = date.min) -> date:
    """Mirror the fake Naver bars, plus a listing that vanished 200 sessions ago."""
    delisted_after = naver.days[-200]
    bars = naver.market_data.get_daily_market_data("000001", naver.days[0], END_DAY)
    previous = 100
    for day, bar in zip(naver.days, bars):
        values = (bar["close"], bar["close"] - previous, bar["high"], bar["low"], 10_000_000, SHARES)
        previous = bar["close"]
        rows = [("000001", "대장전자", "KOSPI", *values), ("000002", "후발전자", "KOSPI", *values)]
        if day <= delisted_after:
            rows += [("000009", "상폐전자", "KOSPI", *values), ("000008", "타시장", "KOSDAQ", *values)]
        if first_day <= day <= last_day:
            _write(folder, day, *rows)
    return delisted_after


def test_bootstrap_reads_archive_and_only_fetches_the_missing_tail(tmp_path: Path) -> None:
    naver = MonthlyNaver()
    last_day = naver.days[-6]
    delisted_after = _archive(tmp_path / "prices", naver, last_day)
    path = tmp_path / "ledger.jsonl"
    _monthly(path, naver, public_prices_dir=tmp_path / "prices")

    assert naver.daily_calls == [
        (ticker, last_day + timedelta(days=1), END_DAY) for ticker in ("000001", "000002")
    ]
    rows = load_ledger(path)
    assert len({row.market_date for row in rows if row.ticker == "000001"}) == 36
    delisted = [row for row in rows if row.ticker == "000009"]
    assert delisted and max(row.evaluated_60d_at for row in delisted) <= delisted_after
    assert all(row.features.smart_money_mcap_pct is None for row in delisted)
    assert "000009" not in naver.profile_calls
    assert "000008" not in {row.ticker for row in rows}


def test_bootstrap_skips_tail_requests_when_archive_is_current(tmp_path: Path) -> None:
    naver = MonthlyNaver()
    _archive(tmp_path / "prices", naver, naver.days[-1])
    _monthly(
        tmp_path / "ledger.jsonl", naver, public_prices_dir=tmp_path / "prices",
        market_date=END_DAY + timedelta(days=1),
    )
    assert naver.daily_calls == []


def test_tail_with_a_corporate_action_is_not_joined_to_archive_prices(tmp_path: Path) -> None:
    class SplitInTail(MonthlyNaver):
        def get_daily_market_data(self, ticker, start_date, end_date):
            rows = super().get_daily_market_data(ticker, start_date, end_date)
            if ticker == "000002":
                for row in rows:
                    row.update({key: row[key] / 5 for key in ("open", "high", "low", "close")})
            return rows

    offset = bootstrap_module._monthly_offsets(MonthlyNaver().days, 3)[0]
    naver = SplitInTail()
    # The newest month needs tail bars to reach its 60th session.
    _archive(tmp_path / "prices", naver, naver.days[-offset - 1 + 59])
    path = tmp_path / "ledger.jsonl"
    _monthly(path, naver, public_prices_dir=tmp_path / "prices")

    newest = naver.days[-offset - 1]
    rows = load_ledger(path)
    assert {row.ticker for row in rows if row.market_date == newest} == {"000001"}
    assert min(row.return_60d_pct for row in rows) > -50


def test_offset_replay_places_delisted_stocks_on_market_sessions(tmp_path: Path) -> None:
    naver = MonthlyNaver()
    _archive(tmp_path / "prices", naver, naver.days[-1])
    path = tmp_path / "ledger.jsonl"
    _monthly(path, naver, public_prices_dir=tmp_path / "prices", history_years=None, offsets="70,270")

    rows = load_ledger(path)
    assert {row.market_date for row in rows if row.ticker == "000009"} == {naver.days[-271]}
    assert {row.market_date for row in rows} == {naver.days[-71], naver.days[-271]}
    assert all(
        (row.features.smart_money_mcap_pct is None) == (row.ticker == "000009") for row in rows
    )


@pytest.mark.parametrize("kind", ["missing", "empty", "too_short"])
def test_bootstrap_falls_back_to_naver_without_a_usable_archive(tmp_path: Path, kind: str) -> None:
    folder = tmp_path / "prices"
    if kind == "empty":
        folder.mkdir()
    elif kind == "too_short":
        source = MonthlyNaver()
        _archive(folder, source, source.days[-1], first_day=source.days[-300])
    baseline, fallback = MonthlyNaver(), MonthlyNaver()
    _monthly(tmp_path / "baseline.jsonl", baseline)
    _monthly(tmp_path / "fallback.jsonl", fallback, public_prices_dir=folder)

    assert fallback.daily_calls == baseline.daily_calls
    assert (tmp_path / "fallback.jsonl").read_bytes() == (tmp_path / "baseline.jsonl").read_bytes()

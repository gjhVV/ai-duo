"""Conservative KRX calendar and regular-session guards."""

from __future__ import annotations

from datetime import date, datetime, time
from zoneinfo import ZoneInfo


SEOUL = ZoneInfo("Asia/Seoul")
_FIXED_HOLIDAYS = {(1, 1), (3, 1), (5, 1), (5, 5), (6, 6), (8, 15), (10, 3), (10, 9), (12, 25), (12, 31)}

# Confirmed lunar holidays and substitute/temporary holidays for the supported
# years. The fixed holiday rules above continue to cover future years.
_HOLIDAYS_2025_2027 = {
    date.fromisoformat(value)
    for value in (
        "2025-01-27", "2025-01-28", "2025-01-29", "2025-01-30",
        "2025-03-03", "2025-05-06", "2025-10-05", "2025-10-06",
        "2025-10-07", "2025-10-08",
        "2026-02-16", "2026-02-17", "2026-02-18", "2026-03-02",
        "2026-05-24", "2026-05-25", "2026-08-17", "2026-09-24",
        "2026-09-25", "2026-09-26", "2026-09-28", "2026-10-05",
        "2027-02-05", "2027-02-06", "2027-02-07", "2027-02-08",
        "2027-05-13", "2027-08-16", "2027-09-14", "2027-09-15",
        "2027-09-16", "2027-10-04", "2027-10-11", "2027-12-27",
    )
}


def is_krx_trading_day(day: date) -> bool:
    """Return whether ``day`` is a regular KRX business day."""
    if isinstance(day, datetime):
        day = day.date()
    if not isinstance(day, date):
        raise TypeError("day must be a datetime.date")
    if day.weekday() >= 5:
        return False
    if (day.month, day.day) in _FIXED_HOLIDAYS:
        return False
    if day in _HOLIDAYS_2025_2027:
        return False
    return True


def is_krx_trading_hours(now_kst: datetime | None = None) -> bool:
    """Return whether current Korea time is inside the KRX guarded session."""
    current = now_kst or datetime.now(SEOUL)
    if current.tzinfo is None:
        current = current.replace(tzinfo=SEOUL)
    else:
        current = current.astimezone(SEOUL)
    return (
        is_krx_trading_day(current.date())
        and time(8, 50) <= current.timetz().replace(tzinfo=None) <= time(15, 40)
    )

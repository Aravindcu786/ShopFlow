"""Shared IST (Asia/Kolkata, UTC+05:30) timestamp utilities.

Uses datetime.timezone(datetime.timedelta(hours=5, minutes=30)) so it never
depends on the OS tzdata package (avoiding ZoneInfoNotFoundError on Windows).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

IST_TZ = timezone(timedelta(hours=5, minutes=30), name="IST")
IST_DISPLAY_FORMAT = "%d %b %Y, %I:%M %p IST"
IST_DISPLAY_FORMAT_SECONDS = "%d %b %Y, %I:%M:%S %p IST"


def utc_now() -> datetime:
    """Return current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def utc_now_naive() -> datetime:
    """Return current UTC datetime without tzinfo for legacy DB DateTime columns."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def now_ist() -> datetime:
    """Return current timezone-aware IST (UTC+05:30) datetime."""
    return datetime.now(IST_TZ)


def to_ist(dt: Optional[datetime]) -> Optional[datetime]:
    """Convert a datetime to timezone-aware IST (UTC+05:30).

    Naive datetimes from database columns are treated as UTC before conversion.
    """
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(IST_TZ)


def to_ist_iso(dt: Optional[datetime]) -> Optional[str]:
    """Convert a datetime to an ISO-8601 string with +05:30 offset."""
    ist_dt = to_ist(dt)
    return ist_dt.isoformat() if ist_dt is not None else None


def format_ist(dt: Optional[datetime], fmt: str = IST_DISPLAY_FORMAT) -> Optional[str]:
    """Format a datetime for UI display in IST (e.g. '16 Dec 2026, 01:55 AM IST')."""
    ist_dt = to_ist(dt)
    return ist_dt.strftime(fmt) if ist_dt is not None else None


def format_epoch_ist(
    epoch_seconds: Optional[float] = None,
    fmt: str = IST_DISPLAY_FORMAT_SECONDS,
) -> str:
    """Format a UNIX epoch timestamp (or current time) in IST."""
    if epoch_seconds is None:
        dt = now_ist()
    else:
        dt = datetime.fromtimestamp(float(epoch_seconds), tz=IST_TZ)
    return dt.strftime(fmt)

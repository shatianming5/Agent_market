"""Shared choice lists and LEAN binary default used by the factor_lab CLI parsers."""
from __future__ import annotations

import os
from pathlib import Path


FUTURES_VENUE_CHOICES = ["okx", "bybit", "binance"]
DATA_VENUE_CHOICES = ["auto", "kucoin", "okx", "bybit", "binance"]
MINING_DATA_VENUE_CHOICES = ["kucoin", "okx", "bybit", "binance"]


def _default_lean_bin() -> str:
    configured = str(os.environ.get("LEAN_BIN") or "").strip()
    if configured:
        return configured
    user_bin = Path.home() / ".local" / "bin" / "lean"
    if user_bin.exists():
        return str(user_bin)
    return "lean"

"""Rank portfolio constants, config dataclasses and pair helpers.

Split out of rank_portfolio.py; rank_portfolio re-exports every name here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from .timeframes import bars_for_hours, bars_for_minutes, normalize_timeframe, timeframe_minutes


DEFAULT_TAG = "gpt54_purealpha_v2_full1000_fix1"
RISK_PROFILE_UNIFIED = "unified"
ALLOWED_LEVERAGES = (10, 8, 5, 3, 2, 1)
FUTURES_VENUES = {"okx", "bybit", "binance"}


def snap_funding_timestamp(ts: Any, *, max_drift_sec: float = 300.0) -> pd.Timestamp:
    """Snap near-boundary funding timestamps (e.g. Gate.io 08:00:01Z or OKX 04:00:01Z) to exact 4h/8h UTC instants."""
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    snapped = t.round("4h")
    return snapped if abs((t - snapped).total_seconds()) <= float(max_drift_sec) else t


@dataclass
class RiskConfig:
    profile: str = RISK_PROFILE_UNIFIED
    gross_cap: float = 1.0
    net_cap: float = 1.0
    single_pair_cap: float = 1.0
    maintenance_margin: float = 0.005
    fee_buffer: float = 0.003
    fee_rate: float = 0.0004
    slippage: float = 0.0003
    top_k: int = 2
    min_pairs_for_top_k: int = 8
    low_pair_top_k: int = 2
    side_mode: str = "both"
    min_abs_score_z: float = 0.0
    hold_score_threshold: Optional[float] = None
    hold_buffer_k: int = 0
    rebalance_hours: int = 12
    rebalance_bars: Optional[int] = None
    timeframe: str = "4h"
    rebalance_minutes: int = 2880
    rebalance_anchor: str = "utc_epoch"
    leverage_cap: float = 1.0
    basis: str = "lean_k2"
    weighting: str = "top_k_2"
    ewma_lambda: float = 0.0
    horizon_mode: str = "mh_decay_roll_4h_12h_24h"
    failclosed_policy: str = "hold_freeze"
    tau_cg_cgpro_hours: float = 8.0
    tau_funding_hours: float = 12.0
    strict_sidecar_failclosed: bool = True
    exclude_pairs: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.rebalance_bars is None:
            self.rebalance_bars = max(1, int(self.rebalance_hours))

    @classmethod
    def from_profile(
        cls,
        profile: str = RISK_PROFILE_UNIFIED,
        *,
        gross_cap: Optional[float] = None,
        net_cap: Optional[float] = None,
        top_k: Optional[int] = None,
        min_pairs_for_top_k: Optional[int] = None,
        low_pair_top_k: Optional[int] = None,
        single_pair_cap: Optional[float] = None,
        side_mode: Optional[str] = None,
        min_abs_score_z: Optional[float] = None,
        hold_score_threshold: Optional[float] = None,
        hold_buffer_k: Optional[int] = None,
        rebalance_hours: Optional[int] = None,
        rebalance_minutes: Optional[int] = None,
        rebalance_bars: Optional[int] = None,
        rebalance_anchor: Optional[str] = None,
        timeframe: str = "4h",
        leverage_cap: Optional[float] = None,
        basis: Optional[str] = None,
        weighting: Optional[str] = None,
        ewma_lambda: Optional[float] = None,
        horizon_mode: Optional[str] = None,
        failclosed_policy: Optional[str] = None,
        tau_cg_cgpro_hours: Optional[float] = None,
        tau_funding_hours: Optional[float] = None,
        strict_sidecar_failclosed: Optional[bool] = None,
        exclude_pairs: Optional[Sequence[str] | str] = None,
    ) -> "RiskConfig":
        profile_name = str(profile or "").strip().lower()
        if profile_name != RISK_PROFILE_UNIFIED:
            raise ValueError(f"unsupported risk profile {profile!r}; expected {RISK_PROFILE_UNIFIED!r}")
        tf = normalize_timeframe(timeframe)
        cfg = cls(profile=RISK_PROFILE_UNIFIED, timeframe=tf)
        if gross_cap is not None:
            cfg.gross_cap = float(gross_cap)
        if net_cap is not None:
            cfg.net_cap = float(net_cap)
        if top_k is not None:
            cfg.top_k = int(top_k)
        if min_pairs_for_top_k is not None:
            cfg.min_pairs_for_top_k = int(min_pairs_for_top_k)
        if low_pair_top_k is not None:
            cfg.low_pair_top_k = int(low_pair_top_k)
        if single_pair_cap is not None:
            cfg.single_pair_cap = float(single_pair_cap)
        if side_mode is not None:
            sm = str(side_mode).strip().lower()
            if sm not in {"both", "long", "short"}:
                raise ValueError(f"side_mode must be 'both', 'long', or 'short', got {side_mode!r}")
            cfg.side_mode = sm
        if min_abs_score_z is not None:
            cfg.min_abs_score_z = float(min_abs_score_z)
        if hold_score_threshold is not None:
            cfg.hold_score_threshold = float(hold_score_threshold)
        if hold_buffer_k is not None:
            cfg.hold_buffer_k = max(0, int(hold_buffer_k))
        if basis is not None:
            cfg.basis = str(basis).strip().lower()
        if weighting is not None:
            wm = str(weighting).strip().lower()
            if wm not in {"top_k_2", "full_universe"}:
                raise ValueError(f"unsupported weighting={weighting!r}; expected 'top_k_2' or 'full_universe'")
            cfg.weighting = wm
        if ewma_lambda is not None:
            cfg.ewma_lambda = float(ewma_lambda)
        if horizon_mode is not None:
            cfg.horizon_mode = str(horizon_mode).strip().lower()
        if failclosed_policy is not None:
            fp = str(failclosed_policy).strip().lower()
            if fp not in {"hold_freeze", "flatten_zero"}:
                raise ValueError(f"failclosed_policy must be 'hold_freeze' or 'flatten_zero', got {failclosed_policy!r}")
            cfg.failclosed_policy = fp
        if tau_cg_cgpro_hours is not None:
            cfg.tau_cg_cgpro_hours = float(tau_cg_cgpro_hours)
        if tau_funding_hours is not None:
            cfg.tau_funding_hours = float(tau_funding_hours)
        if strict_sidecar_failclosed is not None:
            cfg.strict_sidecar_failclosed = bool(strict_sidecar_failclosed)
        if rebalance_anchor is not None:
            cfg.rebalance_anchor = str(rebalance_anchor).strip().lower()
        if str(cfg.rebalance_anchor or "").strip().lower() not in {"utc_epoch", "window_start"}:
            raise ValueError(
                f"rebalance_anchor must be 'utc_epoch' or 'window_start', got {cfg.rebalance_anchor!r}"
            )
        cfg.rebalance_anchor = str(cfg.rebalance_anchor).strip().lower()
        if rebalance_bars is not None:
            bars = max(1, int(rebalance_bars))
            cfg.rebalance_bars = bars
            cfg.rebalance_hours = bars
            cfg.rebalance_minutes = bars * timeframe_minutes(cfg.timeframe)
        elif rebalance_minutes is not None:
            cfg.rebalance_minutes = int(rebalance_minutes)
            cfg.rebalance_hours = bars_for_minutes(int(rebalance_minutes), cfg.timeframe)
            cfg.rebalance_bars = cfg.rebalance_hours
        else:
            hrs = int(rebalance_hours) if rebalance_hours is not None else 48
            cfg.rebalance_minutes = hrs * 60
            cfg.rebalance_hours = bars_for_hours(hrs, cfg.timeframe)
            cfg.rebalance_bars = cfg.rebalance_hours
        if leverage_cap is not None:
            cfg.leverage_cap = float(leverage_cap)
        if exclude_pairs is not None:
            cfg.exclude_pairs = _parse_pair_list(exclude_pairs)
        return cfg


@dataclass
class SelectionConfig:
    n: int = 50
    strict_abs_ic: float = 0.012
    fallback_abs_ic: float = 0.008
    min_residual_ratio: float = 0.8
    min_sign_agree: int = 6
    strict_corr_gate: float = 0.65
    fallback_corr_gate: float = 0.75
    min_before_fallback: int = 30
    family_cap: int = 10
    score_mode: str = "portfolio"


@dataclass
class SelectedFactor:
    name: str
    expression: str
    direction: float
    weight: float
    ensemble_score: float
    neutralized_ic: float
    oos_ic: float
    residual_ic_ratio: float
    sign_agree: int
    primary_family: str
    max_corr_to_kept: float = 0.0
    origin: str = ""
    selection_mode: str = "strict"


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if np.isfinite(out) else default


def _normalize_pair(pair: str) -> str:
    raw = str(pair).strip()
    raw = raw.split(":")[0]
    raw = raw.replace("_", "/") if "/" not in raw and "_" in raw else raw
    parts = raw.split("_")
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}"
    return raw


def _parse_pair_list(value: Optional[Sequence[str] | str]) -> Tuple[str, ...]:
    if value in (None, ""):
        return ()
    if isinstance(value, str):
        raw_items = value.replace(";", ",").split(",")
    else:
        raw_items = list(value)
    pairs = []
    for item in raw_items:
        text = str(item).strip()
        if not text:
            continue
        pairs.append(_normalize_pair(text))
    return tuple(dict.fromkeys(pairs))

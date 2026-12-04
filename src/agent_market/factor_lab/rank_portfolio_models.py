"""Rank portfolio constants, config dataclasses, account risk controller and pair helpers.

Split out of rank_portfolio.py; rank_portfolio re-exports every name here.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from .timeframes import bars_for_hours, bars_for_minutes, normalize_timeframe, timeframe_minutes


DEFAULT_TAG = "gpt54_purealpha_v2_full1000_fix1"
RISK_PROFILE_AGGRESSIVE = "aggressive"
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
    profile: str = RISK_PROFILE_AGGRESSIVE
    gross_cap: float = 1.0
    net_cap: float = 2.5
    single_pair_cap: float = 2.0
    risk_per_trade: float = 0.008
    daily_loss_limit: float = 1.0
    weekly_loss_limit: float = 0.08
    drawdown_safe_mode: float = 0.20
    consecutive_loss_limit: int = 8
    pause_hours: int = 24
    maintenance_margin: float = 0.005
    fee_buffer: float = 0.003
    fee_rate: float = 0.0004
    slippage: float = 0.0003
    min_stop_pct: float = 0.01
    max_stop_pct: float = 0.06
    atr_stop_mult: float = 2.0
    top_k: int = 3
    min_pairs_for_top_k: int = 8
    low_pair_top_k: int = 2
    side_mode: str = "both"
    min_abs_score_z: float = 0.0
    hold_score_threshold: Optional[float] = None
    hold_buffer_k: int = 0
    stop_mode: str = "stateful"
    rebalance_hours: int = 1
    rebalance_bars: int = 12
    timeframe: str = "1h"
    rebalance_minutes: int = 60
    rebalance_anchor: str = "utc_epoch"
    leverage_cap: float = 10.0
    basis: str = "lean_k2"
    weighting: str = "legacy"
    ewma_lambda: float = 0.0
    horizon_mode: str = "mh_decay_roll_4h_12h_24h"
    failclosed_policy: str = "hold_freeze"
    tau_cg_cgpro_hours: float = 8.0
    tau_funding_hours: float = 12.0
    strict_sidecar_failclosed: bool = True
    edge_mode: str = "off"
    edge_lookback_hours: int = 336
    edge_min_periods: int = 168
    edge_deadband: float = 0.005
    pair_edge_leverage: bool = True
    pair_edge_deadband: float = 0.01
    pair_edge_strong_ic: float = 0.05
    pair_edge_very_strong_ic: float = 0.10
    pair_edge_weak_cap: float = 2.0
    pair_edge_min_entry_ic: float = 0.0
    pair_edge_min_hold_ic: float = 0.0
    regime_mode: str = "off"
    regime_min_edge_ic: float = 0.0
    regime_min_pair_edge_ic: float = 0.0
    regime_min_pair_count: int = 0
    regime_short_max_market_mom_24h: Optional[float] = None
    regime_short_max_market_mom_72h: Optional[float] = None
    regime_max_market_atr_pct: Optional[float] = None
    short_max_mom_24h: Optional[float] = None
    short_max_mom_72h: Optional[float] = None
    long_min_mom_24h: Optional[float] = None
    max_entry_atr_pct: Optional[float] = None
    short_max_market_mom_24h: Optional[float] = None
    short_max_market_mom_72h: Optional[float] = None
    short_max_market_ma_gap: Optional[float] = None
    short_exit_mom_24h: Optional[float] = None
    short_exit_mom_72h: Optional[float] = None
    short_exit_market_mom_24h: Optional[float] = None
    short_exit_market_ma_gap: Optional[float] = None
    exclude_pairs: Tuple[str, ...] = ()

    @classmethod
    def from_profile(
        cls,
        profile: str = RISK_PROFILE_AGGRESSIVE,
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
        stop_mode: Optional[str] = None,
        rebalance_hours: Optional[int] = None,
        rebalance_minutes: Optional[int] = None,
        rebalance_bars: Optional[int] = None,
        rebalance_anchor: Optional[str] = None,
        timeframe: str = "1h",
        risk_per_trade: Optional[float] = None,
        leverage_cap: Optional[float] = None,
        basis: Optional[str] = None,
        weighting: Optional[str] = None,
        ewma_lambda: Optional[float] = None,
        horizon_mode: Optional[str] = None,
        failclosed_policy: Optional[str] = None,
        tau_cg_cgpro_hours: Optional[float] = None,
        tau_funding_hours: Optional[float] = None,
        strict_sidecar_failclosed: Optional[bool] = None,
        edge_mode: Optional[str] = None,
        edge_lookback_hours: Optional[int] = None,
        edge_min_periods: Optional[int] = None,
        edge_deadband: Optional[float] = None,
        pair_edge_leverage: Optional[bool] = None,
        pair_edge_deadband: Optional[float] = None,
        pair_edge_strong_ic: Optional[float] = None,
        pair_edge_very_strong_ic: Optional[float] = None,
        pair_edge_weak_cap: Optional[float] = None,
        pair_edge_min_entry_ic: Optional[float] = None,
        pair_edge_min_hold_ic: Optional[float] = None,
        regime_mode: Optional[str] = None,
        regime_min_edge_ic: Optional[float] = None,
        regime_min_pair_edge_ic: Optional[float] = None,
        regime_min_pair_count: Optional[int] = None,
        regime_short_max_market_mom_24h: Optional[float] = None,
        regime_short_max_market_mom_72h: Optional[float] = None,
        regime_max_market_atr_pct: Optional[float] = None,
        short_max_mom_24h: Optional[float] = None,
        short_max_mom_72h: Optional[float] = None,
        long_min_mom_24h: Optional[float] = None,
        max_entry_atr_pct: Optional[float] = None,
        short_max_market_mom_24h: Optional[float] = None,
        short_max_market_mom_72h: Optional[float] = None,
        short_max_market_ma_gap: Optional[float] = None,
        short_exit_mom_24h: Optional[float] = None,
        short_exit_mom_72h: Optional[float] = None,
        short_exit_market_mom_24h: Optional[float] = None,
        short_exit_market_ma_gap: Optional[float] = None,
        exclude_pairs: Optional[Sequence[str] | str] = None,
    ) -> "RiskConfig":
        profile_name = str(profile or RISK_PROFILE_AGGRESSIVE).lower()
        cfg = cls(profile=profile_name)
        cfg.timeframe = normalize_timeframe(timeframe)
        if profile_name in {RISK_PROFILE_UNIFIED, "phase2"}:
            cfg.gross_cap = 1.0
            cfg.net_cap = 1.0
            cfg.single_pair_cap = 1.0
            cfg.daily_loss_limit = 1.0
            cfg.top_k = 2
            cfg.min_pairs_for_top_k = 8
            cfg.low_pair_top_k = 2
            cfg.side_mode = "both"
            cfg.min_abs_score_z = 0.0
            cfg.stop_mode = "none"
            cfg.rebalance_hours = 48
            cfg.rebalance_bars = 12
            cfg.leverage_cap = 1.0
            cfg.edge_mode = "off"
            cfg.basis = "lean_k2"
            cfg.weighting = "top_k_2"
            cfg.ewma_lambda = 0.0
            cfg.horizon_mode = "mh_decay_roll_4h_12h_24h"
            cfg.failclosed_policy = "hold_freeze"
            cfg.tau_cg_cgpro_hours = 8.0
            cfg.tau_funding_hours = 12.0
            cfg.strict_sidecar_failclosed = True
        elif profile_name == RISK_PROFILE_AGGRESSIVE:
            # Evidence-backed default after OKX holdout diagnostics: keep the
            # high-conviction short rank sleeve, rebalance daily, and avoid the
            # churn-heavy long sleeve that costs overwhelm.
            cfg.gross_cap = 1.0
            cfg.net_cap = 1.0
            cfg.single_pair_cap = 1.0
            cfg.risk_per_trade = 0.04
            cfg.top_k = 2
            cfg.low_pair_top_k = 1
            cfg.side_mode = "short"
            cfg.min_abs_score_z = 1.5
            cfg.rebalance_hours = 8
            cfg.leverage_cap = 5.0
            cfg.edge_mode = "rolling_ic"
            cfg.edge_lookback_hours = 336
            cfg.edge_min_periods = 168
            cfg.edge_deadband = 0.005
            cfg.weighting = "legacy"
        env_overrides = {
            "gross_cap": ("RP_GROSS_CAP", float),
            "daily_loss_limit": ("RP_DAILY_LOSS_LIMIT", float),
            "risk_per_trade": ("RP_RISK_PER_TRADE", float),
            "min_abs_score_z": ("RP_SCORE_THRESHOLD", float),
            "hold_score_threshold": ("RP_HOLD_SCORE_THRESHOLD", float),
            "hold_buffer_k": ("RP_HOLD_BUFFER_K", int),
            "rebalance_hours": ("RP_REBALANCE_HOURS", int),
            "rebalance_bars": ("RP_REBALANCE_BARS", int),
            "leverage_cap": ("RP_MAX_LEVERAGE", float),
            "min_pairs_for_top_k": ("RP_MIN_PAIRS_FOR_TOP_K", int),
            "low_pair_top_k": ("RP_LOW_PAIR_TOP_K", int),
            "ewma_lambda": ("RP_EWMA_LAMBDA", float),
            "tau_cg_cgpro_hours": ("RP_TAU_CG_CGPRO_HOURS", float),
            "tau_funding_hours": ("RP_TAU_FUNDING_HOURS", float),
            "edge_lookback_hours": ("RP_EDGE_LOOKBACK_HOURS", int),
            "edge_min_periods": ("RP_EDGE_MIN_PERIODS", int),
            "edge_deadband": ("RP_EDGE_DEADBAND", float),
            "pair_edge_deadband": ("RP_PAIR_EDGE_DEADBAND", float),
            "pair_edge_strong_ic": ("RP_PAIR_EDGE_STRONG_IC", float),
            "pair_edge_very_strong_ic": ("RP_PAIR_EDGE_VERY_STRONG_IC", float),
            "pair_edge_weak_cap": ("RP_PAIR_EDGE_WEAK_CAP", float),
            "pair_edge_min_entry_ic": ("RP_PAIR_EDGE_MIN_ENTRY_IC", float),
            "pair_edge_min_hold_ic": ("RP_PAIR_EDGE_MIN_HOLD_IC", float),
            "regime_min_edge_ic": ("RP_REGIME_MIN_EDGE_IC", float),
            "regime_min_pair_edge_ic": ("RP_REGIME_MIN_PAIR_EDGE_IC", float),
            "regime_min_pair_count": ("RP_REGIME_MIN_PAIR_COUNT", int),
            "regime_short_max_market_mom_24h": ("RP_REGIME_SHORT_MAX_MARKET_MOM_24H", float),
            "regime_short_max_market_mom_72h": ("RP_REGIME_SHORT_MAX_MARKET_MOM_72H", float),
            "regime_max_market_atr_pct": ("RP_REGIME_MAX_MARKET_ATR_PCT", float),
            "short_max_mom_24h": ("RP_SHORT_MAX_MOM_24H", float),
            "short_max_mom_72h": ("RP_SHORT_MAX_MOM_72H", float),
            "long_min_mom_24h": ("RP_LONG_MIN_MOM_24H", float),
            "max_entry_atr_pct": ("RP_MAX_ENTRY_ATR_PCT", float),
            "short_max_market_mom_24h": ("RP_SHORT_MAX_MARKET_MOM_24H", float),
            "short_max_market_mom_72h": ("RP_SHORT_MAX_MARKET_MOM_72H", float),
            "short_max_market_ma_gap": ("RP_SHORT_MAX_MARKET_MA_GAP", float),
            "short_exit_mom_24h": ("RP_SHORT_EXIT_MOM_24H", float),
            "short_exit_mom_72h": ("RP_SHORT_EXIT_MOM_72H", float),
            "short_exit_market_mom_24h": ("RP_SHORT_EXIT_MARKET_MOM_24H", float),
            "short_exit_market_ma_gap": ("RP_SHORT_EXIT_MARKET_MA_GAP", float),
        }
        for attr, (env_name, caster) in env_overrides.items():
            raw = os.environ.get(env_name)
            if raw not in (None, ""):
                try:
                    setattr(cfg, attr, caster(raw))
                except Exception:
                    pass
        env_side = os.environ.get("RP_SIDE_MODE")
        if env_side:
            cfg.side_mode = str(env_side).strip().lower()
        env_stop_mode = os.environ.get("RP_STOP_MODE")
        if env_stop_mode:
            cfg.stop_mode = str(env_stop_mode).strip().lower()
        env_edge = os.environ.get("RP_EDGE_MODE")
        if env_edge:
            cfg.edge_mode = str(env_edge).strip().lower()
        env_pair_edge = os.environ.get("RP_PAIR_EDGE_LEVERAGE")
        if env_pair_edge not in (None, ""):
            cfg.pair_edge_leverage = str(env_pair_edge).strip().lower() not in {"0", "false", "no", "off"}
        env_regime = os.environ.get("RP_REGIME_MODE")
        if env_regime:
            cfg.regime_mode = str(env_regime).strip().lower()
        for attr, env_name in (
            ("basis", "RP_BASIS"),
            ("weighting", "RP_WEIGHTING"),
            ("horizon_mode", "RP_HORIZON_MODE"),
            ("failclosed_policy", "RP_FAILCLOSED_POLICY"),
            ("rebalance_anchor", "RP_REBALANCE_ANCHOR"),
        ):
            env_val = os.environ.get(env_name)
            if env_val:
                setattr(cfg, attr, str(env_val).strip().lower())
        env_strict_fc = os.environ.get("RP_STRICT_SIDECAR_FAILCLOSED")
        if env_strict_fc not in (None, ""):
            cfg.strict_sidecar_failclosed = str(env_strict_fc).strip().lower() not in {"0", "false", "no", "off"}
        if gross_cap is not None:
            cfg.gross_cap = float(gross_cap)
            if net_cap is None and profile_name == RISK_PROFILE_AGGRESSIVE:
                cfg.net_cap = float(gross_cap)
            if single_pair_cap is None and profile_name == RISK_PROFILE_AGGRESSIVE:
                cfg.single_pair_cap = min(float(gross_cap), 2.0)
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
            cfg.side_mode = str(side_mode).strip().lower()
        if min_abs_score_z is not None:
            cfg.min_abs_score_z = float(min_abs_score_z)
        if hold_score_threshold is not None:
            cfg.hold_score_threshold = float(hold_score_threshold)
        if hold_buffer_k is not None:
            cfg.hold_buffer_k = max(0, int(hold_buffer_k))
        if stop_mode is not None:
            sm = str(stop_mode).strip().lower()
            if sm not in {"stateful", "none"}:
                raise ValueError(f"stop_mode must be 'stateful' or 'none', got {stop_mode!r}")
            cfg.stop_mode = sm
        if basis is not None:
            cfg.basis = str(basis).strip().lower()
        if weighting is not None:
            cfg.weighting = str(weighting).strip().lower()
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
        if (
            profile_name == RISK_PROFILE_AGGRESSIVE
            and cfg.weighting != "legacy"
            and low_pair_top_k is None
            and os.environ.get("RP_LOW_PAIR_TOP_K") in (None, "")
        ):
            cfg.low_pair_top_k = 2
        if rebalance_bars is not None or os.environ.get("RP_REBALANCE_BARS") not in (None, ""):
            bars = max(1, int(rebalance_bars if rebalance_bars is not None else cfg.rebalance_bars))
            cfg.rebalance_bars = bars
            cfg.rebalance_hours = bars
            cfg.rebalance_minutes = bars * timeframe_minutes(cfg.timeframe)
        elif rebalance_minutes is not None:
            cfg.rebalance_minutes = int(rebalance_minutes)
            cfg.rebalance_hours = bars_for_minutes(int(rebalance_minutes), cfg.timeframe)
            cfg.rebalance_bars = cfg.rebalance_hours
        elif rebalance_hours is not None:
            cfg.rebalance_minutes = int(rebalance_hours) * 60
            cfg.rebalance_hours = bars_for_hours(int(rebalance_hours), cfg.timeframe)
            cfg.rebalance_bars = cfg.rebalance_hours
        else:
            if profile_name == RISK_PROFILE_AGGRESSIVE and cfg.weighting != "legacy" and os.environ.get("RP_REBALANCE_HOURS") in (None, ""):
                cfg.rebalance_hours = 48
            cfg.rebalance_minutes = int(cfg.rebalance_hours) * 60
            cfg.rebalance_hours = bars_for_hours(int(cfg.rebalance_hours), cfg.timeframe)
            cfg.rebalance_bars = cfg.rebalance_hours
        if risk_per_trade is not None:
            cfg.risk_per_trade = float(risk_per_trade)
        if leverage_cap is not None:
            cfg.leverage_cap = float(leverage_cap)
        if edge_mode is not None:
            cfg.edge_mode = str(edge_mode).strip().lower()
        if edge_lookback_hours is not None:
            cfg.edge_lookback_hours = int(edge_lookback_hours)
        if edge_min_periods is not None:
            cfg.edge_min_periods = int(edge_min_periods)
        if edge_deadband is not None:
            cfg.edge_deadband = float(edge_deadband)
        if pair_edge_leverage is not None:
            cfg.pair_edge_leverage = bool(pair_edge_leverage)
        if pair_edge_deadband is not None:
            cfg.pair_edge_deadband = float(pair_edge_deadband)
        if pair_edge_strong_ic is not None:
            cfg.pair_edge_strong_ic = float(pair_edge_strong_ic)
        if pair_edge_very_strong_ic is not None:
            cfg.pair_edge_very_strong_ic = float(pair_edge_very_strong_ic)
        if pair_edge_weak_cap is not None:
            cfg.pair_edge_weak_cap = float(pair_edge_weak_cap)
        if pair_edge_min_entry_ic is not None:
            cfg.pair_edge_min_entry_ic = float(pair_edge_min_entry_ic)
        if pair_edge_min_hold_ic is not None:
            cfg.pair_edge_min_hold_ic = float(pair_edge_min_hold_ic)
        if regime_mode is not None:
            cfg.regime_mode = str(regime_mode).strip().lower()
        if regime_min_edge_ic is not None:
            cfg.regime_min_edge_ic = float(regime_min_edge_ic)
        if regime_min_pair_edge_ic is not None:
            cfg.regime_min_pair_edge_ic = float(regime_min_pair_edge_ic)
        if regime_min_pair_count is not None:
            cfg.regime_min_pair_count = int(regime_min_pair_count)
        if regime_short_max_market_mom_24h is not None:
            cfg.regime_short_max_market_mom_24h = float(regime_short_max_market_mom_24h)
        if regime_short_max_market_mom_72h is not None:
            cfg.regime_short_max_market_mom_72h = float(regime_short_max_market_mom_72h)
        if regime_max_market_atr_pct is not None:
            cfg.regime_max_market_atr_pct = float(regime_max_market_atr_pct)
        if short_max_mom_24h is not None:
            cfg.short_max_mom_24h = float(short_max_mom_24h)
        if short_max_mom_72h is not None:
            cfg.short_max_mom_72h = float(short_max_mom_72h)
        if long_min_mom_24h is not None:
            cfg.long_min_mom_24h = float(long_min_mom_24h)
        if max_entry_atr_pct is not None:
            cfg.max_entry_atr_pct = float(max_entry_atr_pct)
        if short_max_market_mom_24h is not None:
            cfg.short_max_market_mom_24h = float(short_max_market_mom_24h)
        if short_max_market_mom_72h is not None:
            cfg.short_max_market_mom_72h = float(short_max_market_mom_72h)
        if short_max_market_ma_gap is not None:
            cfg.short_max_market_ma_gap = float(short_max_market_ma_gap)
        if short_exit_mom_24h is not None:
            cfg.short_exit_mom_24h = float(short_exit_mom_24h)
        if short_exit_mom_72h is not None:
            cfg.short_exit_mom_72h = float(short_exit_mom_72h)
        if short_exit_market_mom_24h is not None:
            cfg.short_exit_market_mom_24h = float(short_exit_market_mom_24h)
        if short_exit_market_ma_gap is not None:
            cfg.short_exit_market_ma_gap = float(short_exit_market_ma_gap)
        env_exclude = os.environ.get("RP_EXCLUDE_PAIRS")
        if exclude_pairs is None and env_exclude:
            exclude_pairs = env_exclude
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


@dataclass
class AccountRiskStatus:
    mode: str = "normal"
    allow_new_entries: bool = True
    leverage_cap: float = 10.0
    gross_cap: Optional[float] = None


@dataclass
class AccountRiskController:
    cfg: RiskConfig
    day: Optional[pd.Timestamp] = None
    week: Optional[Tuple[int, int]] = None
    day_start_equity: float = 1.0
    week_start_equity: float = 1.0
    high_water: float = 1.0
    consecutive_losses: int = 0
    pause_until: Optional[pd.Timestamp] = None
    safe_mode_reason: str = ""
    last_status: AccountRiskStatus = field(default_factory=AccountRiskStatus)

    def update(
        self,
        timestamp: Any,
        equity: float,
        realized_pnl: Optional[float] = None,
    ) -> AccountRiskStatus:
        ts = pd.Timestamp(timestamp)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        equity = float(max(equity, 1e-12))
        day = ts.normalize()
        iso = ts.isocalendar()
        week = (int(iso.year), int(iso.week))

        if self.day is None or day != self.day:
            self.day = day
            self.day_start_equity = equity
        if self.week is None or week != self.week:
            self.week = week
            self.week_start_equity = equity

        self.high_water = max(float(self.high_water), equity)
        if realized_pnl is not None:
            pnl = float(realized_pnl)
            if pnl < 0:
                self.consecutive_losses += 1
            elif pnl > 0:
                self.consecutive_losses = 0
            if self.consecutive_losses >= int(self.cfg.consecutive_loss_limit):
                self.pause_until = ts + timedelta(hours=int(self.cfg.pause_hours))
                self.consecutive_losses = 0

        day_loss = (self.day_start_equity - equity) / max(self.day_start_equity, 1e-12)
        week_loss = (self.week_start_equity - equity) / max(self.week_start_equity, 1e-12)
        drawdown = (self.high_water - equity) / max(self.high_water, 1e-12)

        if self.pause_until is not None and ts < self.pause_until:
            status = AccountRiskStatus(mode="loss_pause", allow_new_entries=False, leverage_cap=0.0, gross_cap=0.0)
        elif (
            float(self.cfg.daily_loss_limit) < 1.0
            and str(getattr(self.cfg, "profile", "") or "").strip().lower() not in {RISK_PROFILE_UNIFIED, "phase2"}
            and day_loss >= float(self.cfg.daily_loss_limit)
        ):
            status = AccountRiskStatus(mode="daily_halt", allow_new_entries=False, leverage_cap=0.0, gross_cap=0.0)
        elif week_loss >= float(self.cfg.weekly_loss_limit):
            self.safe_mode_reason = "weekly_safe"
            status = AccountRiskStatus(mode="weekly_safe", allow_new_entries=True, leverage_cap=1.0, gross_cap=1.0)
        elif drawdown >= float(self.cfg.drawdown_safe_mode):
            self.safe_mode_reason = "drawdown_safe"
            status = AccountRiskStatus(mode="drawdown_safe", allow_new_entries=True, leverage_cap=1.0, gross_cap=1.0)
        else:
            status = AccountRiskStatus(mode="normal", allow_new_entries=True, leverage_cap=float(max(ALLOWED_LEVERAGES)), gross_cap=None)

        self.last_status = status
        return status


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

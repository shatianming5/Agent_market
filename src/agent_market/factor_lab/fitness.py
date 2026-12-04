"""Composite fitness utilities — what replaces plain |IC| × sign_agree.

The goals:
    1. Penalize high turnover (naïve IC ignores trading cost).
    2. Penalize instability across rolling sub-periods (min-over-window).
    3. Optionally use cross-sectional rank IC instead of per-pair time-series IC.
    4. Keep everything numpy-only for speed (called inside tight loops).

Call-site API:
    timeseries_ic_mean(factor, fwd, pair_mask_by_pair, window_mask)
    cross_sectional_ic(factor_wide, fwd_wide, window_mask)
    turnover(series)
    composite_fitness(ics_by_window, turnover_, cfg)

Everything that does a "score" is a dict of floats — callers pick fields.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import NormalDist
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .paths import DEFAULT_SLIPPAGE, DEFAULT_TAKER_FEE


# ============================================================
# Low-level IC primitives
# ============================================================

def _spearman(a: np.ndarray, b: np.ndarray, min_n: int = 200) -> float:
    """Spearman rank corr, NaN-safe. Returns 0.0 when too few obs or constant."""
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < min_n:
        return 0.0
    av, bv = a[mask], b[mask]
    if av.std() == 0 or bv.std() == 0:
        return 0.0
    ra = pd.Series(av).rank(method="average").values
    rb = pd.Series(bv).rank(method="average").values
    return float(np.corrcoef(ra, rb)[0, 1])


def timeseries_ic(factor: np.ndarray, fwd: np.ndarray,
                  mask: Optional[np.ndarray] = None,
                  min_n: int = 200) -> float:
    """Per-column Spearman IC on an optional window mask."""
    if mask is None:
        return _spearman(factor, fwd, min_n=min_n)
    return _spearman(factor[mask], fwd[mask], min_n=min_n)


def cross_sectional_ic(factor_wide: pd.DataFrame, fwd_wide: pd.DataFrame,
                        min_pairs: int = 3) -> float:
    """Mean XS rank IC: at each timestamp, rank factor values and forward returns
    across the asset axis, then take corr and average across time.

    Expected shape: rows = time, cols = pair names. NaN rows are dropped.
    """
    if factor_wide.empty or fwd_wide.empty:
        return 0.0
    df = factor_wide.align(fwd_wide, axis=0)
    f, y = df
    ics: List[float] = []
    for t in f.index:
        fv = f.loc[t].dropna()
        yv = y.loc[t].dropna()
        common = fv.index.intersection(yv.index)
        if len(common) < min_pairs:
            continue
        fr = fv.loc[common].rank()
        yr = yv.loc[common].rank()
        if fr.std() == 0 or yr.std() == 0:
            continue
        ics.append(float(np.corrcoef(fr, yr)[0, 1]))
    if not ics:
        return 0.0
    return float(np.mean(ics))


# ============================================================
# Turnover / trading-cost penalty
# ============================================================

def turnover(series: np.ndarray, skip_first: int = 100) -> float:
    """Normalized |Δseries| per step — proxy for how often a factor rotates.

    For a rank-transformed or z-scored factor, turnover ∈ [0, 1]; factors that
    flip sign every bar approach 1.0, slow-moving factors approach 0.
    """
    if len(series) <= skip_first:
        return 0.0
    s = series[skip_first:]
    finite = np.isfinite(s)
    if finite.sum() < 10:
        return 0.0
    s = s[finite]
    # Normalize to z-score first so the turnover is scale-invariant
    mu = s.mean(); sd = s.std()
    if sd == 0:
        return 0.0
    z = (s - mu) / sd
    diff = np.abs(np.diff(z))
    return float(diff.mean() / 2.0)  # diff mean / 2 ∈ roughly [0, 1]


def cost_multiplier(turnover_val: float, *,
                    fee: float = DEFAULT_TAKER_FEE,
                    slippage: float = DEFAULT_SLIPPAGE,
                    turnover_leverage: float = 50.0) -> float:
    """Return (1 - turnover × cost) clipped to [0, 1].

    turnover_leverage scales the raw turnover value into a per-bar trade rate
    estimate. 50x means turnover=0.02 → 1 trade per bar.
    """
    trade_rate = turnover_val * turnover_leverage
    cost = trade_rate * (fee + slippage)
    return float(max(0.0, min(1.0, 1.0 - cost)))


# ============================================================
# Multi-period aggregation (rolling windows inside VAL)
# ============================================================

def ics_by_windows(factor: np.ndarray, fwd: np.ndarray,
                   date_series: pd.Series,
                   windows: Sequence[Tuple[str, str]],
                   min_n: int = 200) -> List[float]:
    """IC inside each explicit sub-window. Returns list aligned with `windows`."""
    if not windows:
        raise ValueError("ics_by_windows requires explicit non-empty windows")
    out: List[float] = []
    for start, end in windows:
        ts = pd.Timestamp(start, tz="UTC")
        te = pd.Timestamp(end, tz="UTC")
        m = (date_series >= ts) & (date_series < te)
        out.append(timeseries_ic(factor, fwd, m.values, min_n=min_n))
    return out


def aggregate_multi_period(ics: Sequence[float], mode: str = "min_abs") -> float:
    """Collapse per-window IC list into a single robustness score.

    mode:
      - "mean"    : plain mean
      - "min_abs" : min over |IC| (worst window matters most → anti-overfit)
      - "median"  : middle window
    """
    arr = np.asarray(list(ics), dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if mode == "min_abs":
        # worst window in abs but preserve sign from mean direction
        sign = np.sign(arr.mean()) or 1.0
        return float(sign * np.min(np.abs(arr)))
    if mode == "median":
        return float(np.median(arr))
    return float(arr.mean())


# ============================================================
# Composite fitness
# ============================================================

@dataclass
class FitnessConfig:
    fee: float = DEFAULT_TAKER_FEE
    slippage: float = DEFAULT_SLIPPAGE
    turnover_weight: float = 1.0          # 0 = disable cost penalty
    stability_mode: str = "min_abs"       # how to collapse multi-period IC
    xs_weight: float = 0.0                # 0 = pure TS, 1.0 = pure XS
    decay_weight: float = 0.0             # reward when OOS IC ≥ train IC


def composite_fitness(*, ts_ics: Sequence[float], xs_ic: float, turnover_val: float,
                      sign_agree: int, n_pairs: int,
                      train_ic: Optional[float] = None,
                      cfg: FitnessConfig) -> Dict[str, float]:
    """Compose one scalar fitness + breakdown. All ingredients must be precomputed."""
    ts_agg = aggregate_multi_period(ts_ics, cfg.stability_mode)
    combined_ic = (1.0 - cfg.xs_weight) * ts_agg + cfg.xs_weight * xs_ic
    cost_mult = cost_multiplier(turnover_val, fee=cfg.fee, slippage=cfg.slippage) \
                if cfg.turnover_weight > 0 else 1.0
    # Cost scaled by its weight
    cost_mult = 1.0 - cfg.turnover_weight * (1.0 - cost_mult)
    cost_mult = max(0.0, min(1.0, cost_mult))
    sign_factor = (sign_agree / max(n_pairs, 1)) if n_pairs > 0 else 0.0
    decay_factor = 1.0
    if cfg.decay_weight > 0 and train_ic is not None and train_ic != 0:
        # ratio in [0, 1.5]; reward when OOS IC maintains strength
        ratio = min(abs(combined_ic) / (abs(train_ic) + 1e-9), 1.5)
        decay_factor = 1.0 + cfg.decay_weight * (ratio - 1.0)
        decay_factor = max(0.1, decay_factor)
    fitness = abs(combined_ic) * sign_factor * cost_mult * decay_factor
    return {
        "fitness": float(fitness),
        "combined_ic": float(combined_ic),
        "ts_agg": float(ts_agg),
        "xs_ic": float(xs_ic),
        "turnover": float(turnover_val),
        "cost_mult": float(cost_mult),
        "sign_agree": int(sign_agree),
        "n_pairs": int(n_pairs),
        "decay_factor": float(decay_factor),
    }


# ============================================================
# Phase 2 / Phase 3 Statistical Inference & Promotion Gate Defaults
# ============================================================

@dataclass(frozen=True)
class ProductionPromotionGateDefaults:
    min_bars_4h: int = 600
    nw_maxlags_4h: int = 12
    single_factor_nw_t_min: float = 1.96
    bh_fdr_max_q: float = 0.05
    ensemble_min_dsr: float = 0.95
    n_total_for_dsr: int = 3918
    min_post_cost_taker_sharpe_ann: float = 0.50
    max_drawdown_pct: float = 10.0
    max_mean_two_sided_turnover_per_4h: float = 0.12
    max_abs_net_exposure_rebalance_bar: float = 1e-9
    primary_cost_bps: float = 7.0
    reference_maker_bps: float = 2.5


def xs_newey_west_tstat(
    ic_series: Sequence[float] | np.ndarray,
    maxlags: int = 12,
) -> Dict[str, float]:
    """Cross-sectional Newey-West HAC t-statistic (Bartlett kernel, 0.25*gamma0 LRV floor)."""
    x = np.asarray(ic_series, dtype=np.float64).ravel()
    valid = np.isfinite(x)
    n_obs = int(valid.sum())
    lags = max(0, int(maxlags))
    if n_obs < 2:
        return {
            "mean_ic": float(x[valid][0]) if n_obs == 1 else 0.0,
            "se": 0.0,
            "t_stat": 0.0,
            "p_value": 1.0,
            "n_obs": float(n_obs),
            "maxlags": float(lags),
        }
    n = float(n_obs)
    mu = float(np.nansum(x) / n)
    e = np.where(valid, x - mu, 0.0)
    gamma0 = float(np.sum(e * e) / n)
    lrv = gamma0
    for lag in range(1, lags + 1):
        if lag >= len(x):
            break
        w = 1.0 - float(lag) / (float(lags) + 1.0)
        gamma = float(np.sum(e[lag:] * e[:-lag]) / n)
        lrv += 2.0 * w * gamma
    lrv = max(lrv, 0.25 * gamma0)
    se = float(math.sqrt(max(lrv / n, 1e-18)))
    t_stat = float(mu / se) if gamma0 > 1e-16 else 0.0
    p_value = float(math.erfc(abs(t_stat) / math.sqrt(2.0))) if gamma0 > 1e-16 else 1.0
    return {
        "mean_ic": mu,
        "se": se,
        "t_stat": t_stat,
        "p_value": p_value,
        "n_obs": float(n_obs),
        "maxlags": float(lags),
    }


def xs_newey_west_tstat_segmented(
    segments: Sequence[Sequence[float] | np.ndarray],
    maxlags: int = 12,
) -> Dict[str, float]:
    """Cross-sectional Newey-West HAC t-statistic across disjoint contiguous segments.

    Computes Bartlett-weighted autocovariances strictly within each contiguous segment
    so zero cross-gap autocovariance lags are computed across train/val boundaries.
    """
    lags = max(0, int(maxlags))
    arrays: List[np.ndarray] = []
    valids: List[np.ndarray] = []
    n_obs = 0
    total_sum = 0.0
    single_val = 0.0
    for seg in segments:
        arr = np.asarray(seg, dtype=np.float64).ravel()
        if arr.size == 0:
            continue
        valid = np.isfinite(arr)
        cnt = int(valid.sum())
        if cnt > 0:
            total_sum += float(np.sum(arr[valid]))
            single_val = float(arr[valid][0])
            n_obs += cnt
        arrays.append(arr)
        valids.append(valid)

    if n_obs < 2:
        return {
            "mean_ic": single_val if n_obs == 1 else 0.0,
            "se": 0.0,
            "t_stat": 0.0,
            "p_value": 1.0,
            "n_obs": float(n_obs),
            "maxlags": float(lags),
        }

    n = float(n_obs)
    mu = float(total_sum / n)
    residuals = [np.where(valid, arr - mu, 0.0) for arr, valid in zip(arrays, valids)]
    gamma0 = float(sum(float(np.sum(e * e)) for e in residuals) / n)
    lrv = gamma0
    for lag in range(1, lags + 1):
        cov_sum = 0.0
        has_any = False
        for e in residuals:
            if lag < len(e):
                has_any = True
                cov_sum += float(np.sum(e[lag:] * e[:-lag]))
        if not has_any:
            break
        w = 1.0 - float(lag) / (float(lags) + 1.0)
        lrv += 2.0 * w * (cov_sum / n)
    lrv = max(lrv, 0.25 * gamma0)
    se = float(math.sqrt(max(lrv / n, 1e-18)))
    t_stat = float(mu / se) if gamma0 > 1e-16 else 0.0
    p_value = float(math.erfc(abs(t_stat) / math.sqrt(2.0))) if gamma0 > 1e-16 else 1.0
    return {
        "mean_ic": mu,
        "se": se,
        "t_stat": t_stat,
        "p_value": p_value,
        "n_obs": float(n_obs),
        "maxlags": float(lags),
    }


def bh_fdr(
    p_vals: Sequence[float] | np.ndarray,
    q: float = 0.05,
) -> Dict[str, Any]:
    """Benjamini-Hochberg FDR adjusted q-values and rejection mask at level ``q``."""
    p_raw = np.asarray(p_vals, dtype=np.float64).ravel()
    m = len(p_raw)
    if m == 0:
        return {
            "q_values": np.zeros(0, dtype=np.float64),
            "rejected": np.zeros(0, dtype=bool),
            "q": float(q),
            "n_rejected": 0,
        }
    p = np.where(np.isfinite(p_raw), np.clip(p_raw, 0.0, 1.0), 1.0)
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    adj = ranked * float(m) / np.arange(1, m + 1, dtype=np.float64)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    q_values = np.empty(m, dtype=np.float64)
    q_values[order] = np.clip(adj, 0.0, 1.0)
    rejected = np.isfinite(p_raw) & (q_values <= float(q))
    return {
        "q_values": q_values,
        "rejected": rejected,
        "q": float(q),
        "n_rejected": int(np.sum(rejected)),
    }


def compute_trial_var(
    cand_bar_returns_2d: np.ndarray,
    *,
    ddof: int = 1,
) -> float:
    """Dynamic sample variance (ddof=1) of per-bar Sharpe ratios across candidate strategies.

    ``cand_bar_returns_2d`` has shape (M_candidates, T_bars) evaluated at the active
    rebalance cadence ``reb`` and active weighting scheme (never hardcoded).
    """
    arr = np.asarray(cand_bar_returns_2d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] <= int(ddof):
        return 0.0
    srs: List[float] = []
    for row in arr:
        fin = row[np.isfinite(row)]
        if len(fin) < 2:
            continue
        sd = float(np.std(fin, ddof=1))
        srs.append(float(np.mean(fin) / sd) if sd > 1e-14 else 0.0)
    if len(srs) <= int(ddof):
        return 0.0
    return float(np.var(np.asarray(srs, dtype=np.float64), ddof=int(ddof)))


def deflated_sharpe_ratio(
    bar_returns: Sequence[float] | np.ndarray,
    *,
    trial_var: Optional[float] = None,
    cand_bar_returns_2d: Optional[np.ndarray] = None,
    n_trials: int = ProductionPromotionGateDefaults.n_total_for_dsr,
    bars_per_year: float = 6.0 * 365.0,
) -> Dict[str, Any]:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio with dynamic trial variance."""
    if trial_var is None:
        if cand_bar_returns_2d is None:
            raise ValueError("deflated_sharpe_ratio requires explicit trial_var or cand_bar_returns_2d")
        tv = compute_trial_var(cand_bar_returns_2d, ddof=1)
    else:
        tv = float(trial_var)
    x = np.asarray(bar_returns, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    n_t = max(int(n_trials), 2)
    n_note = f"raw_unclustered_N_total={n_t}"
    if len(x) < 10 or float(np.std(x, ddof=1)) <= 1e-14:
        return {
            "sr_per_bar": 0.0,
            "sr_ann": 0.0,
            "sr0_per_bar": 0.0,
            "dsr": 0.0,
            "trial_var": tv,
            "n_trials": n_t,
            "n_bars": int(len(x)),
            "n_total_note": n_note,
        }
    mu = float(np.mean(x))
    d = x - mu
    m2 = float(np.mean(d * d))
    sd = float(np.std(x, ddof=1))
    sr = mu / sd
    nd = NormalDist()
    euler_gamma = 0.5772156649
    sr0 = float(
        math.sqrt(max(tv, 0.0))
        * ((1.0 - euler_gamma) * nd.inv_cdf(1.0 - 1.0 / float(n_t))
           + euler_gamma * nd.inv_cdf(1.0 - 1.0 / (float(n_t) * math.e)))
    )
    m3 = float(np.mean(d * d * d))
    m4 = float(np.mean(d * d * d * d))
    sk = m3 / max(m2 ** 1.5, 1e-24)
    ku = m4 / max(m2 * m2, 1e-24)
    denom = math.sqrt(max(1e-12, 1.0 - sk * sr + ((ku - 1.0) / 4.0) * (sr ** 2)))
    z = (sr - sr0) * math.sqrt(float(len(x) - 1)) / denom
    return {
        "sr_per_bar": float(sr),
        "sr_ann": float(sr * math.sqrt(float(bars_per_year))),
        "sr0_per_bar": sr0,
        "dsr": float(nd.cdf(z)),
        "trial_var": tv,
        "n_trials": n_t,
        "n_bars": int(len(x)),
        "n_total_note": n_note,
    }

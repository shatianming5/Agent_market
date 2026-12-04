"""Panel loading, ensemble scores, leverage, edge/regime filters, signal build and write-out.

Split out of rank_portfolio.py; rank_portfolio re-exports every name here.
"""
from __future__ import annotations

import ast
import re
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from agent_market import paths as repo_paths
from agent_market.freqai.features import apply_configured_features
from . import purification, tensor_factor
from .paths import DEFAULT_PAIRS, FEATURE_FILE, KUCOIN_DIR, OKX_FUTURES_DIR, feather_for_pair, resolve_feature_file
from .timeframes import bars_for_hours, normalize_timeframe, timeframe_minutes
from .rank_portfolio_models import (
    ALLOWED_LEVERAGES,
    FUTURES_VENUES,
    RiskConfig,
    SelectedFactor,
    _normalize_pair,
    _parse_pair_list,
    _safe_float,
)


def _excluded_pair_set(cfg: RiskConfig) -> set[str]:
    return set(_parse_pair_list(getattr(cfg, "exclude_pairs", ())))


def _pair_file_token(pair: str) -> str:
    base = _normalize_pair(pair).replace("/", "_")
    if base.endswith("_USDT"):
        return f"{base}_USDT"
    return base


def _market_data_root(*, data_venue: str = "kucoin", data_dir: Optional[str | Path] = None) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    venue = str(data_venue or "kucoin").strip().lower()
    if venue in FUTURES_VENUES:
        root = repo_paths.user_data_root() / "data" / venue / "futures"
        if venue == "okx" and not root.exists():
            return OKX_FUTURES_DIR
        return root
    return KUCOIN_DIR


def _market_data_path(pair: str, *, timeframe: str, data_venue: str = "kucoin", data_dir: Optional[str | Path] = None) -> Path:
    tf = normalize_timeframe(timeframe)
    venue = str(data_venue or "kucoin").strip().lower()
    root = _market_data_root(data_venue=venue, data_dir=data_dir)
    if venue in FUTURES_VENUES:
        return root / f"{_pair_file_token(pair)}-{tf}-futures.feather"
    return feather_for_pair(pair, timeframe=tf, data_dir=root)


def load_feature_panel(
    *,
    pairs: Optional[Sequence[str]] = None,
    timeframe: str = "1h",
    data_venue: str = "kucoin",
    data_dir: Optional[str | Path] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    pair_list = list(pairs or DEFAULT_PAIRS)
    tf = normalize_timeframe(timeframe)
    root = _market_data_root(data_venue=data_venue, data_dir=data_dir)
    feat_path = resolve_feature_file(FEATURE_FILE)
    feat_cfg = json.loads(feat_path.read_text(encoding="utf-8-sig")) if feat_path.exists() else {"features": []}
    from .live_evaluator import enrich_pair_ohlcv_in_memory, side_feature_dirs  # local: live_evaluator imports us

    side_dirs = side_feature_dirs(root)
    frames: List[pd.DataFrame] = []
    missing: List[str] = []
    for pair in pair_list:
        path = _market_data_path(pair, timeframe=tf, data_venue=data_venue, data_dir=root)
        if not path.exists():
            missing.append(str(path))
            continue
        df = pd.read_feather(path)
        df["date"] = pd.to_datetime(df["date"], utc=True)
        # Same causal side-feature merge as mining.build_big and the live evaluator.
        df = (enrich_pair_ohlcv_in_memory(df, pair, timeframe=tf, feature_cfg=feat_cfg, **side_dirs)
              if side_dirs else apply_configured_features(df, feat_cfg))
        df["__pair__"] = _normalize_pair(pair)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no {data_venue} {tf} feature feathers found under {root}; missing={missing[:10]}")
    panel = pd.concat(frames, ignore_index=True).sort_values(["__pair__", "date"]).reset_index(drop=True)
    if start:
        panel = panel.loc[panel["date"] >= pd.Timestamp(start, tz="UTC")]
    if end:
        panel = panel.loc[panel["date"] < pd.Timestamp(end, tz="UTC")]
    return panel.reset_index(drop=True)


def load_venue_ohlcv(
    *,
    venue: str = "okx",
    timeframe: str = "1h",
    pairs: Optional[Sequence[str]] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    venue_s = str(venue or "okx").lower()
    if venue_s not in FUTURES_VENUES:
        raise ValueError(f"rank portfolio futures venue must be one of {sorted(FUTURES_VENUES)}, got {venue!r}")
    tf = normalize_timeframe(timeframe)
    pair_list = list(pairs or DEFAULT_PAIRS)
    root = repo_paths.user_data_root() / "data" / venue_s / "futures"
    if venue_s == "okx" and not root.exists():
        root = OKX_FUTURES_DIR
    frames: List[pd.DataFrame] = []
    missing: List[str] = []
    for pair in pair_list:
        token = _pair_file_token(pair)
        path = root / f"{token}-{tf}-futures.feather"
        if not path.exists():
            missing.append(str(path))
            continue
        df = pd.read_feather(path)
        df["date"] = pd.to_datetime(df["date"], utc=True)
        df["__pair__"] = _normalize_pair(pair)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no {venue_s} {tf} futures feathers found under {root}; missing={missing[:10]}")
    out = pd.concat(frames, ignore_index=True).sort_values(["__pair__", "date"]).reset_index(drop=True)
    if start:
        out = out.loc[out["date"] >= pd.Timestamp(start, tz="UTC")]
    if end:
        out = out.loc[out["date"] < pd.Timestamp(end, tz="UTC")]
    return out.reset_index(drop=True)


def _eval_expression_by_pair(panel: pd.DataFrame, expression: str) -> pd.Series:
    return tensor_factor.factor_values(panel, expression)  # DSL per pair or tensor (T, N), one evaluator


def _row_median_2d(x: np.ndarray) -> np.ndarray:
    """NaN-skipping median along axis=-1, keepdims."""
    arr = np.where(np.isfinite(x), x, np.nan)
    srt = np.sort(arr, axis=-1)
    cnt = np.sum(~np.isnan(arr), axis=-1, keepdims=True)
    lo = np.take_along_axis(srt, np.maximum((cnt - 1) // 2, 0), axis=-1)
    hi = np.take_along_axis(srt, np.maximum(cnt // 2, 0), axis=-1)
    return np.where(cnt > 0, (lo + hi) / 2.0, np.nan)


def _mad_zscore_xs_2d(mat: np.ndarray) -> np.ndarray:
    """Cross-sectional MAD-winsorized z-score matching Phase 2 (5*1.4826*MAD clip, ddof=0)."""
    x = np.asarray(mat, dtype=np.float64)
    x = np.where(np.isfinite(x), x, np.nan)
    med = _row_median_2d(x)
    mad = _row_median_2d(np.abs(x - med))
    width = 5.0 * 1.4826 * mad
    xc = np.where(mad > 1e-12, np.clip(x, med - width, med + width), x)
    ok = np.isfinite(xc)
    cnt = np.maximum(ok.sum(axis=-1, keepdims=True), 1)
    xc0 = np.where(ok, xc, 0.0)
    mu = xc0.sum(axis=-1, keepdims=True) / cnt
    diff = np.where(ok, xc - mu, 0.0)
    sd = np.sqrt((diff * diff).sum(axis=-1, keepdims=True) / cnt)
    z = np.where(sd > 1e-12, diff / (sd + 1e-9), 0.0)
    return np.where(np.isfinite(x), z, np.nan)


def _xs_z_2d(mat: np.ndarray) -> np.ndarray:
    """Cross-sectional z-score without .fillna(0.0) masking."""
    x = np.asarray(mat, dtype=np.float64)
    x = np.where(np.isfinite(x), x, np.nan)
    ok = np.isfinite(x)
    cnt = np.maximum(ok.sum(axis=-1, keepdims=True), 1)
    x0 = np.where(ok, x, 0.0)
    mu = x0.sum(axis=-1, keepdims=True) / cnt
    diff = np.where(ok, x - mu, 0.0)
    sd = np.sqrt((diff * diff).sum(axis=-1, keepdims=True) / cnt)
    z = np.where(ok, diff / (sd + 1e-9), 0.0)
    return np.where(np.isfinite(x), z, np.nan)


def _causal_roll_mean_2d(mat: np.ndarray, window: int) -> np.ndarray:
    """Causal trailing mean along axis=0 over `window` bars (NaN-aware, min_periods=1 if any finite)."""
    if window <= 1:
        return np.array(mat, dtype=np.float64, copy=True)
    t_cnt, n_cnt = mat.shape
    out = np.full((t_cnt, n_cnt), np.nan, dtype=np.float64)
    for t in range(t_cnt):
        s = max(0, t - window + 1)
        sl = mat[s : t + 1]
        ok = np.isfinite(sl)
        cnt = ok.sum(axis=0)
        val = np.sum(np.where(ok, sl, 0.0), axis=0)
        out[t] = np.where(cnt > 0, val / np.maximum(cnt, 1), np.nan)
    return out


def _causal_bucket_resample_2d(mat: np.ndarray, bucket_bars: int) -> np.ndarray:
    """Causal upward resample: aggregate closed bucket [k*B .. (k+1)*B - 1], emit ONLY at/after close, ffill."""
    if bucket_bars <= 1:
        return np.array(mat, dtype=np.float64, copy=True)
    rolled = _causal_roll_mean_2d(mat, bucket_bars)
    t_cnt, n_cnt = mat.shape
    out = np.full((t_cnt, n_cnt), np.nan, dtype=np.float64)
    last_val = np.full(n_cnt, np.nan, dtype=np.float64)
    for t in range(t_cnt):
        if (t + 1) % bucket_bars == 0:
            last_val = rolled[t].copy()
        out[t] = np.where(np.isfinite(mat[t]), last_val, np.nan)
    return out


def build_horizon_signal(mat_base: np.ndarray, horizon_mode: str = "mh_decay_roll_4h_12h_24h") -> np.ndarray:
    """Construct causal single- or multi-horizon signal from basis-projected matrix (T, N)."""
    mode = str(horizon_mode or "single_4h").strip().lower()
    arr = np.asarray(mat_base, dtype=np.float64)
    if mode in {"single_4h", "single"}:
        return arr
    z4 = _mad_zscore_xs_2d(arr)
    if mode in {"mh_equal_roll_4h_12h_24h", "mh_decay_roll_4h_12h_24h"}:
        z12 = _mad_zscore_xs_2d(_causal_roll_mean_2d(z4, 3))
        z24 = _mad_zscore_xs_2d(_causal_roll_mean_2d(z4, 6))
        weights = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0) if "equal" in mode else (0.50, 0.30, 0.20)
    elif mode in {"mh_equal_bucket_4h_12h_24h", "mh_decay_bucket_4h_12h_24h"}:
        z12 = _mad_zscore_xs_2d(_causal_bucket_resample_2d(z4, 3))
        z24 = _mad_zscore_xs_2d(_causal_bucket_resample_2d(z4, 6))
        weights = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0) if "equal" in mode else (0.50, 0.30, 0.20)
    else:
        raise ValueError(f"unsupported horizon_mode={horizon_mode!r}")

    valid = np.isfinite(z4) & np.isfinite(z12) & np.isfinite(z24)
    blend = weights[0] * np.nan_to_num(z4) + weights[1] * np.nan_to_num(z12) + weights[2] * np.nan_to_num(z24)
    return np.where(valid, blend, np.nan)


_FUND_SIDECAR_COLS = frozenset({
    "funding_rate", "funding_rate_8h_equiv", "funding_rate_4h_cashflow",
    "funding_abs_ma24", "funding_cumsum_72", "funding_shift_8h", "funding_z_200",
})


def required_sidecar_columns(expression: str) -> set[str]:
    """Sidecar feature columns referenced by an expression (for U3=(B) fail-closed checks)."""
    cols = _expression_columns(expression)
    return {
        c for c in cols
        if c in _FUND_SIDECAR_COLS
        or c.startswith(("funding_", "cg_", "cg4h_", "lsr_"))
    }


def _xs_z(values: pd.Series, dates: pd.Series) -> pd.Series:
    s = pd.Series(values, index=values.index, dtype="float64").replace([np.inf, -np.inf], np.nan)
    date_key = pd.Series(pd.to_datetime(pd.Series(dates).to_numpy(), utc=True), index=s.index)
    mean = s.groupby(date_key, sort=False).transform("mean")
    sq_mean = s.pow(2).groupby(date_key, sort=False).transform("mean")
    std = np.sqrt((sq_mean - mean.pow(2)).clip(lower=0.0))
    z = (s - mean) / (std + 1e-9)
    return z.replace([np.inf, -np.inf], np.nan)


def compute_ensemble_scores(
    feature_panel: pd.DataFrame,
    selected_factors: Sequence[SelectedFactor | Dict[str, Any]],
    *,
    basis: str = "raw",
    horizon_mode: str = "single_4h",
    strict_failclosed: bool = False,
    tradable_mask: Optional[np.ndarray] = None,
    trading_start: Optional[Any] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    panel = feature_panel.copy()
    if "__pair__" not in panel.columns:
        raise ValueError("feature_panel must include __pair__")
    panel["date"] = pd.to_datetime(panel["date"], utc=True)
    factors = [
        f if isinstance(f, SelectedFactor) else SelectedFactor(**{k: f[k] for k in SelectedFactor.__dataclass_fields__ if k in f})
        for f in selected_factors
    ]
    basis_norm = str(basis or "raw").strip().lower()
    horizon_norm = str(horizon_mode or "single_4h").strip().lower()

    dates = np.sort(panel["date"].unique())
    pairs = sorted(panel["__pair__"].astype(str).unique())
    t_cnt, n_cnt = len(dates), len(pairs)
    t_codes = np.searchsorted(dates, panel["date"].to_numpy())
    p_codes = np.searchsorted(np.asarray(pairs, dtype=object), panel["__pair__"].astype(str).to_numpy())

    if tradable_mask is not None:
        active_2d = np.asarray(tradable_mask, dtype=bool)
    elif {"close", "volume"}.issubset(panel.columns):
        close_2d = np.full((t_cnt, n_cnt), np.nan, dtype=np.float64)
        vol_2d = np.full((t_cnt, n_cnt), np.nan, dtype=np.float64)
        close_2d[t_codes, p_codes] = pd.to_numeric(panel["close"], errors="coerce").to_numpy(dtype=np.float64)
        vol_2d[t_codes, p_codes] = pd.to_numeric(panel["volume"], errors="coerce").to_numpy(dtype=np.float64)
        active_2d = np.isfinite(close_2d) & (close_2d > 0.0) & np.isfinite(vol_2d) & (vol_2d > 0.0)
    elif "close" in panel.columns:
        close_2d = np.full((t_cnt, n_cnt), np.nan, dtype=np.float64)
        close_2d[t_codes, p_codes] = pd.to_numeric(panel["close"], errors="coerce").to_numpy(dtype=np.float64)
        active_2d = np.isfinite(close_2d) & (close_2d > 0.0)
    else:
        active_2d = np.ones((t_cnt, n_cnt), dtype=bool)

    exposures_3d: Optional[np.ndarray] = None
    if basis_norm in {"lean_k2", "lean_k3"} and "close" in panel.columns:
        close_exp = np.full((t_cnt, n_cnt), np.nan, dtype=np.float64)
        close_exp[t_codes, p_codes] = pd.to_numeric(panel["close"], errors="coerce").to_numpy(dtype=np.float64)
        rv_72_2d: Optional[np.ndarray] = None
        if "rv_72" in panel.columns:
            rv_72_2d = np.full((t_cnt, n_cnt), np.nan, dtype=np.float64)
            rv_72_2d[t_codes, p_codes] = pd.to_numeric(panel["rv_72"], errors="coerce").to_numpy(dtype=np.float64)
        try:
            exposures_3d, _ = purification.build_lean_exposures(
                close_exp,
                pairs,
                rv_72=rv_72_2d,
                active_mask=active_2d,
            )
        except Exception:
            exposures_3d = None

    req_sidecars: set[str] = set()
    for f in factors:
        req_sidecars |= required_sidecar_columns(f.expression)

    trading_start_ts = _coerce_utc_timestamp(trading_start)
    dates_idx = pd.DatetimeIndex(pd.to_datetime(dates, utc=True))
    eval_mask = (
        np.asarray(dates_idx >= trading_start_ts, dtype=bool)
        if trading_start_ts is not None
        else np.ones(t_cnt, dtype=bool)
    )

    halt_bars = np.zeros(t_cnt, dtype=bool)
    failclosed_reasons: List[str] = []
    if strict_failclosed and req_sidecars:
        missing_cols = sorted(c for c in req_sidecars if c not in panel.columns)
        if missing_cols:
            halt_bars |= eval_mask
            failclosed_reasons.append(f"missing_required_sidecars:{','.join(missing_cols[:8])}")
        else:
            for col in sorted(req_sidecars):
                col_2d = np.full((t_cnt, n_cnt), np.nan, dtype=np.float64)
                col_2d[t_codes, p_codes] = pd.to_numeric(panel[col], errors="coerce").to_numpy(dtype=np.float64)
                bad_bar = np.any(active_2d & eval_mask[:, None] & (~np.isfinite(col_2d)), axis=1)
                if np.any(bad_bar):
                    halt_bars |= bad_bar
                    failclosed_reasons.append(f"stale_or_nan_sidecar:{col}")

    errors: List[Dict[str, str]] = []
    used = 0
    z_grids: List[Tuple[float, np.ndarray]] = []
    total_w = sum(max(0.0, float(f.weight)) for f in factors)
    use_mad = basis_norm not in {"raw", "k0", "off", "none"} or horizon_norm not in {"single_4h", "single"}

    for factor in factors:
        w = float(factor.weight) / total_w if total_w > 0 else (1.0 / max(1, len(factors)))
        try:
            raw = _eval_expression_by_pair(panel, factor.expression)
            directed = pd.to_numeric(raw, errors="coerce").to_numpy(dtype=np.float64) * float(factor.direction)
            mat = np.full((t_cnt, n_cnt), np.nan, dtype=np.float64)
            mat[t_codes, p_codes] = directed
            mat = np.where(active_2d & np.isfinite(mat), mat, np.nan)
            if basis_norm not in {"raw", "k0", "off", "none"}:
                mat = purification.neutralize_xs(
                    mat,
                    exposures_3d=exposures_3d,
                    basis=basis_norm,
                    active_mask=active_2d,
                )
            if horizon_norm not in {"single_4h", "single"}:
                mat = build_horizon_signal(mat, horizon_norm)
            z_mat = _mad_zscore_xs_2d(mat) if use_mad else _xs_z_2d(mat)
            z_grids.append((w, z_mat))
            used += 1
        except Exception as exc:  # noqa: BLE001
            errors.append({"name": factor.name, "expression": factor.expression, "error": str(exc)[:240]})
            if strict_failclosed:
                halt_bars[:] = True
                failclosed_reasons.append(f"factor_eval_error:{factor.name}")

    # Block partial-factor renormalization: a cell is valid only when ALL factors are finite.
    if used == len(factors) and z_grids:
        combined_2d = np.zeros((t_cnt, n_cnt), dtype=np.float64)
        all_finite = np.ones((t_cnt, n_cnt), dtype=bool)
        for w, z_mat in z_grids:
            all_finite &= np.isfinite(z_mat)
            combined_2d += w * np.where(np.isfinite(z_mat), z_mat, 0.0)
        combined_2d = np.where(all_finite & active_2d, combined_2d, np.nan)
        score_z_2d = _mad_zscore_xs_2d(combined_2d) if use_mad else _xs_z_2d(combined_2d)
    else:
        combined_2d = np.full((t_cnt, n_cnt), np.nan, dtype=np.float64)
        score_z_2d = np.full((t_cnt, n_cnt), np.nan, dtype=np.float64)
        if factors and strict_failclosed:
            halt_bars[:] = True

    out = panel[["date", "__pair__"]].copy()
    out["rp_score"] = combined_2d[t_codes, p_codes]
    out["rp_score_z"] = score_z_2d[t_codes, p_codes]
    out["rp_failclosed_halt"] = halt_bars[t_codes]
    out.attrs["rp_purified"] = basis_norm not in {"raw", "k0", "off", "none"}
    out.attrs["rp_horizon_applied"] = horizon_norm not in {"single_4h", "single"}
    return out, {
        "factor_count": len(factors),
        "used_factor_count": used,
        "errors": errors[:100],
        "basis": basis_norm,
        "horizon_mode": horizon_norm,
        "strict_failclosed": bool(strict_failclosed),
        "required_sidecar_columns": sorted(req_sidecars),
        "failclosed_halt": bool(np.any(halt_bars)),
        "failclosed_halted_bars": int(np.sum(halt_bars)),
        "failclosed_reasons": sorted(set(failclosed_reasons)),
    }


def add_risk_columns(venue_panel: pd.DataFrame, *, timeframe: str = "1h") -> pd.DataFrame:
    tf = normalize_timeframe(timeframe)
    df = venue_panel.copy()
    df["date"] = pd.to_datetime(df["date"], utc=True)
    pieces: List[pd.DataFrame] = []
    bars_24h = bars_for_hours(24, tf)
    bars_72h = bars_for_hours(72, tf)
    bars_96h = bars_for_hours(96, tf)
    bars_30d = bars_for_hours(24 * 30, tf)
    min_vol_periods = min(bars_30d, bars_for_hours(24, tf))
    for _, sub in df.sort_values(["__pair__", "date"]).groupby("__pair__", sort=False):
        sub = sub.copy()
        close = sub["close"].astype("float64")
        high = sub["high"].astype("float64")
        low = sub["low"].astype("float64")
        prev = close.shift(1)
        tr = np.maximum(high - low, np.maximum((high - prev).abs(), (low - prev).abs()))
        atr = pd.Series(tr, index=sub.index).ewm(span=14, adjust=False).mean()
        sub["rp_atr_pct"] = (atr / (close.abs() + 1e-12)).replace([np.inf, -np.inf], np.nan)
        sub["rp_mom_24h"] = (close / close.shift(bars_24h) - 1.0).replace([np.inf, -np.inf], np.nan)
        sub["rp_mom_72h"] = (close / close.shift(bars_72h) - 1.0).replace([np.inf, -np.inf], np.nan)
        ema = close.ewm(span=bars_96h, adjust=False).mean()
        sub["rp_ma_gap_96h"] = (close / (ema + 1e-12) - 1.0).replace([np.inf, -np.inf], np.nan)
        med = sub["volume"].astype("float64").rolling(bars_30d, min_periods=min_vol_periods).median()
        sub["rp_volume_ratio"] = (sub["volume"].astype("float64") / (med + 1e-12)).replace([np.inf, -np.inf], np.nan)
        pieces.append(sub)
    out = pd.concat(pieces, ignore_index=True).sort_values(["date", "__pair__"]).reset_index(drop=True)
    market = (
        out.groupby("date", sort=True)[["rp_mom_24h", "rp_mom_72h", "rp_ma_gap_96h", "rp_atr_pct"]]
        .median(numeric_only=True)
        .rename(
            columns={
                "rp_mom_24h": "rp_market_mom_24h",
                "rp_mom_72h": "rp_market_mom_72h",
                "rp_ma_gap_96h": "rp_market_ma_gap_96h",
                "rp_atr_pct": "rp_market_atr_pct",
            }
        )
        .reset_index()
    )
    return out.merge(market, on="date", how="left").sort_values(["date", "__pair__"]).reset_index(drop=True)


def stop_pct_from_atr(atr_pct: Any, cfg: RiskConfig) -> float:
    atr = _safe_float(atr_pct, default=0.02)
    if atr <= 0:
        atr = 0.02
    stop = float(cfg.atr_stop_mult) * atr
    return float(max(float(cfg.min_stop_pct), min(float(cfg.max_stop_pct), stop)))


def liquidation_distance(leverage: float, *, maintenance_margin: float = 0.005, fee_buffer: float = 0.003) -> float:
    lev = max(1.0, float(leverage))
    return float((1.0 / lev) - float(maintenance_margin) - float(fee_buffer))


def reduce_leverage_for_liq(
    requested_leverage: float,
    stop_pct: float,
    *,
    maintenance_margin: float = 0.005,
    fee_buffer: float = 0.003,
    ten_x_requested: bool = False,
) -> Tuple[float, float, bool]:
    requested = max(1.0, float(requested_leverage))
    levels = [lev for lev in ALLOWED_LEVERAGES if lev <= requested + 1e-9]
    if not levels:
        levels = [1]
    for lev in levels:
        dist = liquidation_distance(lev, maintenance_margin=maintenance_margin, fee_buffer=fee_buffer)
        required = (5.0 if ten_x_requested and lev >= 10 else 3.0) * float(stop_pct)
        if dist >= required:
            return float(lev), float(dist), False
    lev = 1.0
    dist = liquidation_distance(lev, maintenance_margin=maintenance_margin, fee_buffer=fee_buffer)
    return lev, dist, bool(dist < 3.0 * float(stop_pct))


def choose_dynamic_leverage(
    *,
    side_rank: int,
    score_z: float,
    atr_pct: float,
    volume_ratio: float,
    stop_pct: float,
    pair_edge_ic: float = 0.0,
    edge_sign: float = 1.0,
    cfg: RiskConfig,
) -> Tuple[float, float, bool]:
    abs_z = abs(_safe_float(score_z, default=0.0))
    atr = max(0.0, _safe_float(atr_pct, default=0.02))
    vol_ratio = _safe_float(volume_ratio, default=1.0)
    if abs_z < 1.0:
        requested = 2.0
    elif abs_z < 1.25:
        requested = 3.0
    elif abs_z < 1.75:
        requested = 5.0
    else:
        requested = 8.0

    ten_x_ok = side_rank == 1 and abs_z >= 1.75 and atr <= 0.025 and vol_ratio >= 1.0
    if ten_x_ok:
        requested = 10.0
    if atr > 0.04:
        requested = min(requested, 3.0)
    elif atr > 0.025:
        requested = min(requested, 5.0)
    if vol_ratio < 0.6:
        requested = min(requested, 3.0)

    if bool(getattr(cfg, "pair_edge_leverage", True)) and _edge_mode(cfg) == "rolling_ic":
        edge = _safe_float(pair_edge_ic, default=0.0)
        global_sign = _safe_float(edge_sign, default=0.0)
        edge_abs = abs(edge)
        aligned = global_sign != 0.0 and (edge * global_sign) > float(cfg.pair_edge_deadband)
        if not aligned:
            requested = min(requested, float(cfg.pair_edge_weak_cap))
        elif edge_abs < float(cfg.pair_edge_strong_ic):
            requested = min(requested, 3.0)
        elif edge_abs < float(cfg.pair_edge_very_strong_ic):
            requested = min(requested, 5.0)

    requested = min(requested, float(cfg.leverage_cap))

    return reduce_leverage_for_liq(
        requested,
        stop_pct,
        maintenance_margin=cfg.maintenance_margin,
        fee_buffer=cfg.fee_buffer,
        ten_x_requested=ten_x_ok,
    )


def _effective_top_k(
    valid_count: int,
    cfg: Optional[RiskConfig] = None,
    *,
    top_k: int = 2,
    min_pairs: int = 8,
    low_k: int = 2,
) -> int:
    if valid_count < 4:
        return 0
    if cfg is not None:
        k_hi = int(cfg.top_k)
        min_p = int(cfg.min_pairs_for_top_k)
        k_lo = int(cfg.low_pair_top_k)
    else:
        k_hi = int(top_k)
        min_p = int(min_pairs)
        k_lo = int(low_k)
    k = k_hi if valid_count >= min_p else k_lo
    return max(1, min(k, valid_count // 2))


def _xs_rank_weights_2d(score_2d: np.ndarray) -> np.ndarray:
    t_cnt, n_cnt = score_2d.shape
    out = np.zeros((t_cnt, n_cnt), dtype=np.float64)
    for t in range(t_cnt):
        row = score_2d[t]
        valid = np.flatnonzero(np.isfinite(row))
        n_val = len(valid)
        if n_val < 4:
            continue
        vals = row[valid]
        if np.all(vals == vals[0]):
            continue
        ranks = pd.Series(vals).rank(method="average").to_numpy(dtype=np.float64)
        pct = ranks / float(n_val)
        centered = pct - float(np.mean(pct))
        gross = float(np.sum(np.abs(centered)))
        if gross > 1e-12:
            out[t, valid] = centered / gross
    return out


def _topk_effective_weights_2d(
    score_2d: np.ndarray,
    tradable_mask: np.ndarray,
    *,
    top_k: int,
    min_pairs_for_top_k: int = 8,
    low_pair_top_k: int = 2,
) -> np.ndarray:
    t_cnt, n_cnt = score_2d.shape
    out = np.zeros((t_cnt, n_cnt), dtype=np.float64)
    for t in range(t_cnt):
        row = score_2d[t]
        valid = np.flatnonzero(np.isfinite(row) & tradable_mask[t])
        k_eff = _effective_top_k(
            len(valid),
            top_k=top_k,
            min_pairs=min_pairs_for_top_k,
            low_k=low_pair_top_k,
        )
        if k_eff <= 0:
            continue
        order = valid[np.argsort(row[valid], kind="stable")]
        shorts, longs = order[:k_eff], order[-k_eff:]
        if row[longs[0]] <= row[shorts[-1]]:
            continue
        out[t, longs] = 0.5 / k_eff
        out[t, shorts] = -0.5 / k_eff
    return out


def _require_timeframe(cfg: Any) -> str:
    raw_tf = getattr(cfg, "timeframe", None)
    if raw_tf is None or not str(raw_tf).strip():
        raise ValueError("timeframe must be a non-empty valid timeframe string")
    return normalize_timeframe(str(raw_tf).strip())


def _resolve_rebalance_anchor(rebalance_anchor: Optional[str], cfg: Optional[RiskConfig] = None) -> str:
    raw = getattr(cfg, "rebalance_anchor", "utc_epoch") if rebalance_anchor is None else rebalance_anchor
    anchor = str(raw or "").strip().lower()
    if anchor not in {"utc_epoch", "window_start"}:
        raise ValueError(f"rebalance_anchor must be 'utc_epoch' or 'window_start', got {raw!r}")
    return anchor


def _rebalance_bar_mask(
    eval_vec: np.ndarray,
    *,
    reb_i: int,
    dates: Optional[pd.DatetimeIndex | Sequence[Any]] = None,
    bar_minutes: int = 240,
    epoch_anchor: Any = None,
) -> np.ndarray:
    """Return boolean mask of bars where rebalance triggers.

    When ``dates`` is provided, phase is anchored to ``epoch_anchor`` (or UTC
    ``1970-01-01T00:00:00Z`` when None) so rolling windows stay phase-invariant.
    When ``dates`` is None, preserves sequential 0-based ``step_i % reb_i == 0``.
    """
    eval_arr = np.asarray(eval_vec, dtype=bool)
    reb_step = max(1, int(reb_i))
    if dates is not None:
        dates_idx = pd.DatetimeIndex(pd.to_datetime(dates, utc=True)).as_unit("ns")
        if len(dates_idx) != len(eval_arr):
            raise ValueError(f"dates length {len(dates_idx)} must match eval_vec length {len(eval_arr)}")
        if int(bar_minutes) <= 0:
            raise ValueError(f"bar_minutes must be > 0, got {bar_minutes!r}")
        anchor_ts = _coerce_utc_timestamp(epoch_anchor)
        if anchor_ts is None:
            anchor_ts = pd.Timestamp("1970-01-01T00:00:00Z")
        anchor_ns = int(anchor_ts.as_unit("ns").value)
        step_ns = int(bar_minutes) * 60 * 1_000_000_000
        bar_idx = (dates_idx.asi8 - anchor_ns) // step_ns
        return eval_arr & ((bar_idx % reb_step) == 0)

    out = np.zeros(len(eval_arr), dtype=bool)
    step_i = 0
    for t in range(len(eval_arr)):
        if not bool(eval_arr[t]):
            step_i = 0
            continue
        if step_i % reb_step == 0:
            out[t] = True
        step_i += 1
    return out


def compute_target_weights(
    panel_scores: np.ndarray,
    tradable_mask: np.ndarray,
    *,
    exposures: Optional[np.ndarray] = None,
    basis: str = "lean_k2",
    weighting: str = "top_k_2",
    reb: int = 12,
    lam: float = 0.0,
    gross_cap: float = 1.0,
    max_weight: Optional[float] = None,
    horizon_mode: str = "mh_decay_roll_4h_12h_24h",
    min_pairs_for_top_k: int = 8,
    low_pair_top_k: int = 2,
    halt_mask: Optional[np.ndarray] = None,
    failclosed_policy: str = "hold_freeze",
    active_eval_mask: Optional[np.ndarray] = None,
    neutralize_scores: bool = True,
    apply_horizon: bool = True,
    ridge_alpha: float = 1e-3,
    winsor_k: float = 5.0,
    close_prices: Optional[np.ndarray] = None,
    pairs: Optional[Sequence[str]] = None,
    rv_72: Optional[np.ndarray] = None,
    dates: Optional[pd.DatetimeIndex | Sequence[Any]] = None,
    bar_minutes: int = 240,
    epoch_anchor: Optional[Any] = None,
    rebalance_anchor: Optional[str] = None,
) -> np.ndarray:
    """Single pure causal portfolio weight pipeline shared across research, FMZ gate, live, shadow, and Freqtrade."""
    anchor = _resolve_rebalance_anchor(rebalance_anchor)
    scores = np.asarray(panel_scores, dtype=np.float64)
    mask = np.asarray(tradable_mask, dtype=bool)
    if scores.ndim != 2 or mask.shape != scores.shape:
        raise ValueError(f"panel_scores {scores.shape} and tradable_mask {mask.shape} must be matching 2D arrays")

    t_cnt, n_cnt = scores.shape
    scores = np.where(mask & np.isfinite(scores), scores, np.nan)

    basis_norm = str(basis or "lean_k2").strip().lower()
    if neutralize_scores and basis_norm not in {"raw", "k0", "off", "none"}:
        exp_3d = exposures
        if exp_3d is None and close_prices is not None and pairs is not None and basis_norm in {"lean_k2", "lean_k3"}:
            exp_3d, _ = purification.build_lean_exposures(
                close_prices,
                pairs,
                rv_72=rv_72,
                active_mask=mask,
            )
        scores = purification.neutralize_xs(
            scores,
            exposures_3d=exp_3d,
            basis=basis_norm,
            ridge_alpha=float(ridge_alpha),
            active_mask=mask,
            winsor_k=float(winsor_k),
        )

    if apply_horizon:
        scores = build_horizon_signal(scores, horizon_mode)

    scores = np.where(mask & np.isfinite(scores), scores, np.nan)

    w_mode = str(weighting or "top_k_2").strip().lower()
    if w_mode in {"full_universe", "xs_rank"}:
        w_raw = _xs_rank_weights_2d(scores)
    elif w_mode == "top_k_2":
        w_raw = _topk_effective_weights_2d(
            scores, mask, top_k=2, min_pairs_for_top_k=min_pairs_for_top_k, low_pair_top_k=low_pair_top_k
        )
    elif w_mode == "top_k_5":
        w_raw = _topk_effective_weights_2d(
            scores, mask, top_k=5, min_pairs_for_top_k=min_pairs_for_top_k, low_pair_top_k=low_pair_top_k
        )
    elif w_mode.startswith("top_k_"):
        try:
            k_val = int(w_mode.split("top_k_", 1)[1])
        except ValueError as exc:
            raise ValueError(f"unsupported weighting={weighting!r}") from exc
        if k_val < 1:
            raise ValueError(f"top_k must be >= 1, got {weighting!r}")
        w_raw = _topk_effective_weights_2d(
            scores, mask, top_k=k_val, min_pairs_for_top_k=min_pairs_for_top_k, low_pair_top_k=low_pair_top_k
        )
    elif w_mode in {"top_k", "unified"}:
        w_raw = _topk_effective_weights_2d(
            scores, mask, top_k=2, min_pairs_for_top_k=min_pairs_for_top_k, low_pair_top_k=low_pair_top_k
        )
    else:
        raise ValueError(f"unsupported weighting={weighting!r}")

    policy = str(failclosed_policy or "hold_freeze").strip().lower()
    if policy not in {"hold_freeze", "flatten_zero"}:
        raise ValueError(f"unsupported failclosed_policy={failclosed_policy!r}")

    halt_vec = np.asarray(halt_mask, dtype=bool) if halt_mask is not None else None
    if halt_vec is not None and halt_vec.shape != (t_cnt,):
        raise ValueError(f"halt_mask shape {halt_vec.shape} must match ({t_cnt},)")
    eval_vec = np.asarray(active_eval_mask, dtype=bool) if active_eval_mask is not None else np.ones(t_cnt, dtype=bool)
    if eval_vec.shape != (t_cnt,):
        raise ValueError(f"active_eval_mask shape {eval_vec.shape} must match ({t_cnt},)")

    reb_i = max(1, int(reb))
    if rebalance_anchor is not None:
        if anchor == "utc_epoch":
            eff_epoch_anchor = None
        elif epoch_anchor is not None:
            eff_epoch_anchor = epoch_anchor
        elif dates is not None and eval_vec.any():
            eff_epoch_anchor = pd.DatetimeIndex(pd.to_datetime(dates, utc=True))[eval_vec][0]
        else:
            eff_epoch_anchor = None
    else:
        eff_epoch_anchor = epoch_anchor
    rebal_mask = _rebalance_bar_mask(
        eval_vec,
        reb_i=reb_i,
        dates=dates,
        bar_minutes=bar_minutes,
        epoch_anchor=eff_epoch_anchor,
    )
    lam_f = float(lam)
    cap_f = max(0.0, float(gross_cap))
    mw_f = float(max_weight) if (max_weight is not None and float(max_weight) > 0.0) else None

    out = np.zeros((t_cnt, n_cnt), dtype=np.float64)
    prev = np.zeros(n_cnt, dtype=np.float64)

    for t in range(t_cnt):
        if not bool(eval_vec[t]):
            prev = np.zeros(n_cnt, dtype=np.float64)
            continue
        if halt_vec is not None and bool(halt_vec[t]):
            if policy == "hold_freeze":
                prev = np.where(mask[t], prev, 0.0)
            else:
                prev = np.zeros(n_cnt, dtype=np.float64)
            out[t] = prev
            continue
        if bool(rebal_mask[t]):
            wt = np.where(mask[t], w_raw[t], 0.0)
            if np.abs(wt).sum() <= 1e-12 or cap_f <= 0.0:
                cur = np.zeros(n_cnt, dtype=np.float64)
            else:
                cur = wt if (lam_f <= 0.0 or np.abs(prev).sum() <= 1e-12) else (lam_f * prev + (1.0 - lam_f) * wt)
                cur = np.where(mask[t], cur, 0.0)
                live = mask[t]
                nz = live & (np.abs(cur) > 1e-12)
                if nz.any():
                    cur[nz] = cur[nz] - np.mean(cur[nz])
                g = float(np.abs(cur).sum())
                cur = cur * (cap_f / g) if g > 1e-12 else np.zeros(n_cnt, dtype=np.float64)
                if mw_f is not None and np.any(np.abs(cur) > mw_f + 1e-12):
                    for _ in range(4):
                        cur = np.clip(cur, -mw_f, mw_f)
                        nz_clip = live & (np.abs(cur) > 1e-12)
                        if nz_clip.any():
                            cur[nz_clip] = cur[nz_clip] - np.mean(cur[nz_clip])
                        g2 = float(np.abs(cur).sum())
                        if g2 > cap_f and g2 > 1e-12:
                            cur = cur * (cap_f / g2)
                        if np.all(np.abs(cur) <= mw_f + 1e-9) and abs(float(np.sum(cur))) <= 1e-9:
                            break
                    if np.any(np.abs(cur) > mw_f + 1e-9):
                        pos = np.clip(cur, 0.0, mw_f)
                        neg = np.clip(cur, -mw_f, 0.0)
                        ps, ns = float(pos.sum()), float(-neg.sum())
                        bal = min(ps, ns, 0.5 * cap_f)
                        if bal > 1e-12:
                            cur = (pos * (bal / ps) if ps > 0 else 0.0) + (neg * (bal / ns) if ns > 0 else 0.0)
                        else:
                            cur = np.zeros(n_cnt, dtype=np.float64)
            prev = cur
        else:
            prev = np.where(mask[t], prev, 0.0)
        out[t] = prev
    return out


def _side_mode(cfg: RiskConfig) -> str:
    mode = str(getattr(cfg, "side_mode", "both") or "both").strip().lower()
    return mode if mode in {"both", "long", "short"} else "both"


def _edge_mode(cfg: RiskConfig) -> str:
    mode = str(getattr(cfg, "edge_mode", "off") or "off").strip().lower()
    return mode if mode in {"off", "rolling_ic"} else "off"


def _regime_mode(cfg: RiskConfig) -> str:
    mode = str(getattr(cfg, "regime_mode", "off") or "off").strip().lower()
    return mode if mode in {"off", "hq"} else "off"


def _cross_sectional_rank_ic(group: pd.DataFrame) -> float:
    valid = (
        group["rp_score"].notna()
        & group["rp_fwd_ret"].notna()
        & np.isfinite(group["rp_score"].astype(float))
        & np.isfinite(group["rp_fwd_ret"].astype(float))
    )
    if int(valid.sum()) < 4:
        return np.nan
    scores = group.loc[valid, "rp_score"].astype(float).rank(method="average")
    returns = group.loc[valid, "rp_fwd_ret"].astype(float).rank(method="average")
    corr = scores.corr(returns)
    return float(corr) if np.isfinite(corr) else np.nan


def add_causal_edge_columns(merged: pd.DataFrame, cfg: RiskConfig) -> pd.DataFrame:
    """Attach a causal rolling IC direction estimate to each timestamp.

    `rp_edge_ic` at timestamp t is computed from IC observations ending at
    t-1. Each IC observation uses score_t versus close-to-close return t->t+1,
    which is only known after the next candle closes. This keeps the rank
    direction used for candle t from reading candle t->t+1.
    """
    out = merged.copy()
    out["rp_edge_ic"] = 0.0
    out["rp_edge_sign"] = 1.0
    out["rp_pair_edge_ic"] = 0.0
    out["rp_pair_edge_sign"] = 0.0
    out["rp_sort_score"] = out["rp_score"].astype("float64")
    out["rp_sort_score_z"] = out["rp_score_z"].astype("float64")
    if _edge_mode(cfg) != "rolling_ic":
        return out

    out["rp_fwd_ret"] = (
        out.sort_values(["__pair__", "date"])
        .groupby("__pair__", sort=False)["close"]
        .shift(-1)
        .reindex(out.index)
        / out["close"]
        - 1.0
    )
    by_pair = out.sort_values(["__pair__", "date"]).groupby("__pair__", sort=False)
    ic_by_date = out.groupby("date", sort=True)[["rp_score", "rp_fwd_ret"]].apply(_cross_sectional_rank_ic)
    tf = _require_timeframe(cfg)
    lookback = max(1, bars_for_hours(float(getattr(cfg, "edge_lookback_hours", 336) or 336), tf))
    min_period_hours = float(getattr(cfg, "edge_min_periods", getattr(cfg, "edge_lookback_hours", 336)) or getattr(cfg, "edge_lookback_hours", 336))
    min_periods = max(1, min(lookback, bars_for_hours(min_period_hours, tf)))
    edge = ic_by_date.rolling(lookback, min_periods=min_periods).mean().shift(1)
    deadband = abs(float(getattr(cfg, "edge_deadband", 0.0) or 0.0))
    signs = pd.Series(0.0, index=edge.index, dtype="float64")
    signs.loc[edge > deadband] = 1.0
    signs.loc[edge < -deadband] = -1.0
    out["rp_edge_ic"] = out["date"].map(edge).astype("float64").fillna(0.0)
    out["rp_edge_sign"] = out["date"].map(signs).astype("float64").fillna(0.0)

    def _pair_rolling_ic(sub: pd.DataFrame) -> pd.Series:
        score = sub["rp_score"].astype("float64")
        fwd = sub["rp_fwd_ret"].astype("float64")
        return score.rolling(lookback, min_periods=min_periods).corr(fwd).shift(1)

    pair_edge = by_pair[["rp_score", "rp_fwd_ret"]].apply(_pair_rolling_ic).reset_index(level=0, drop=True)
    pair_edge = pair_edge.reindex(out.index).replace([np.inf, -np.inf], np.nan)
    pair_sign = pd.Series(0.0, index=out.index, dtype="float64")
    pair_sign.loc[pair_edge > float(cfg.pair_edge_deadband)] = 1.0
    pair_sign.loc[pair_edge < -float(cfg.pair_edge_deadband)] = -1.0
    out["rp_pair_edge_ic"] = pair_edge.astype("float64").fillna(0.0)
    out["rp_pair_edge_sign"] = pair_sign.fillna(0.0)
    out["rp_sort_score"] = out["rp_score"].astype("float64") * out["rp_edge_sign"]
    out["rp_sort_score_z"] = out["rp_score_z"].astype("float64") * out["rp_edge_sign"]
    out = out.drop(columns=["rp_fwd_ret"])
    return out


def _enforce_exposure_caps(group: pd.DataFrame, cfg: RiskConfig) -> pd.DataFrame:
    out = group.copy()
    weights = out["rp_target_weight"].astype("float64")
    gross = float(weights.abs().sum())
    if gross > float(cfg.gross_cap) and gross > 0:
        weights = weights * (float(cfg.gross_cap) / gross)
    pos_sum = float(weights[weights > 0].sum())
    neg_sum = float((-weights[weights < 0]).sum())
    net = pos_sum - neg_sum
    if net > float(cfg.net_cap) and pos_sum > 0:
        target_pos = float(cfg.net_cap) + neg_sum
        weights.loc[weights > 0] = weights.loc[weights > 0] * max(0.0, target_pos / pos_sum)
    elif net < -float(cfg.net_cap) and neg_sum > 0:
        target_neg = float(cfg.net_cap) + pos_sum
        weights.loc[weights < 0] = weights.loc[weights < 0] * max(0.0, target_neg / neg_sum)
    out["rp_target_weight"] = weights
    return out


def _optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        out = float(value)
    except Exception:
        return None
    return out if np.isfinite(out) else None


def _regime_allows_entries(group: pd.DataFrame, cfg: RiskConfig, side_mode: str) -> bool:
    if _regime_mode(cfg) != "hq":
        return True
    if group.empty:
        return False

    min_edge = float(max(0.0, getattr(cfg, "regime_min_edge_ic", 0.0) or 0.0))
    edge_ic = _optional_float(group["rp_edge_ic"].iloc[0] if "rp_edge_ic" in group.columns else None)
    if min_edge > 0.0 and (edge_ic is None or abs(edge_ic) < min_edge):
        return False

    max_mkt_atr = _optional_float(getattr(cfg, "regime_max_market_atr_pct", None))
    mkt_atr = _optional_float(group["rp_market_atr_pct"].iloc[0] if "rp_market_atr_pct" in group.columns else None)
    if max_mkt_atr is not None and mkt_atr is not None and mkt_atr > max_mkt_atr:
        return False

    if side_mode in {"both", "short"}:
        regime_m24 = _optional_float(getattr(cfg, "regime_short_max_market_mom_24h", None))
        regime_m72 = _optional_float(getattr(cfg, "regime_short_max_market_mom_72h", None))
        m24 = _optional_float(group["rp_market_mom_24h"].iloc[0] if "rp_market_mom_24h" in group.columns else None)
        m72 = _optional_float(group["rp_market_mom_72h"].iloc[0] if "rp_market_mom_72h" in group.columns else None)
        if regime_m24 is not None and m24 is not None and m24 > regime_m24:
            return False
        if regime_m72 is not None and m72 is not None and m72 > regime_m72:
            return False

    min_pair_edge = float(max(0.0, getattr(cfg, "regime_min_pair_edge_ic", 0.0) or 0.0))
    min_pair_count = int(max(0, getattr(cfg, "regime_min_pair_count", 0) or 0))
    if min_pair_edge > 0.0 or min_pair_count > 0:
        if "rp_pair_edge_ic" not in group.columns:
            return False
        edge_sign = _safe_float(group["rp_edge_sign"].iloc[0] if "rp_edge_sign" in group.columns else 0.0, default=0.0)
        pair_edge = group["rp_pair_edge_ic"].astype("float64")
        if abs(edge_sign) <= 1e-12:
            aligned_count = 0
        else:
            aligned = (pair_edge * edge_sign) > float(getattr(cfg, "pair_edge_deadband", 0.0) or 0.0)
            if min_pair_edge > 0.0:
                aligned = aligned & (pair_edge.abs() >= min_pair_edge)
            aligned_count = int(aligned.sum())
        if aligned_count < min_pair_count:
            return False

    return True


def _passes_entry_filters(row: pd.Series, side: int, cfg: RiskConfig) -> bool:
    pair = str(row.get("__pair__") or row.get("pair") or "")
    if pair and pair in _excluded_pair_set(cfg):
        return False

    min_pair_entry = float(max(0.0, getattr(cfg, "pair_edge_min_entry_ic", 0.0) or 0.0))
    if min_pair_entry > 0.0 and _edge_mode(cfg) == "rolling_ic":
        edge_sign = _safe_float(row.get("rp_edge_sign"), default=0.0)
        pair_edge = _safe_float(row.get("rp_pair_edge_ic"), default=0.0)
        if edge_sign == 0.0 or (pair_edge * edge_sign) < min_pair_entry:
            return False

    max_atr = _optional_float(getattr(cfg, "max_entry_atr_pct", None))
    atr = _optional_float(row.get("rp_atr_pct"))
    if max_atr is not None and atr is not None and atr > max_atr:
        return False

    mom24 = _optional_float(row.get("rp_mom_24h"))
    if side < 0:
        short_max_24 = _optional_float(getattr(cfg, "short_max_mom_24h", None))
        if short_max_24 is not None and mom24 is not None and mom24 > short_max_24:
            return False
        mom72 = _optional_float(row.get("rp_mom_72h"))
        short_max_72 = _optional_float(getattr(cfg, "short_max_mom_72h", None))
        if short_max_72 is not None and mom72 is not None and mom72 > short_max_72:
            return False
        market24 = _optional_float(row.get("rp_market_mom_24h"))
        market_max_24 = _optional_float(getattr(cfg, "short_max_market_mom_24h", None))
        if market_max_24 is not None and market24 is not None and market24 > market_max_24:
            return False
        market72 = _optional_float(row.get("rp_market_mom_72h"))
        market_max_72 = _optional_float(getattr(cfg, "short_max_market_mom_72h", None))
        if market_max_72 is not None and market72 is not None and market72 > market_max_72:
            return False
        market_gap = _optional_float(row.get("rp_market_ma_gap_96h"))
        market_max_gap = _optional_float(getattr(cfg, "short_max_market_ma_gap", None))
        if market_max_gap is not None and market_gap is not None and market_gap > market_max_gap:
            return False
    elif side > 0:
        long_min_24 = _optional_float(getattr(cfg, "long_min_mom_24h", None))
        if long_min_24 is not None and mom24 is not None and mom24 < long_min_24:
            return False
    return True


def _should_exit_held(row: pd.Series, side: int, cfg: RiskConfig) -> bool:
    min_pair_hold = float(max(0.0, getattr(cfg, "pair_edge_min_hold_ic", 0.0) or 0.0))
    if min_pair_hold > 0.0 and _edge_mode(cfg) == "rolling_ic":
        edge_sign = _safe_float(row.get("rp_edge_sign"), default=0.0)
        pair_edge = _safe_float(row.get("rp_pair_edge_ic"), default=0.0)
        if edge_sign == 0.0 or (pair_edge * edge_sign) < min_pair_hold:
            return True

    if side < 0:
        mom24 = _optional_float(row.get("rp_mom_24h"))
        exit_24 = _optional_float(getattr(cfg, "short_exit_mom_24h", None))
        if exit_24 is not None and mom24 is not None and mom24 > exit_24:
            return True
        mom72 = _optional_float(row.get("rp_mom_72h"))
        exit_72 = _optional_float(getattr(cfg, "short_exit_mom_72h", None))
        if exit_72 is not None and mom72 is not None and mom72 > exit_72:
            return True
        market24 = _optional_float(row.get("rp_market_mom_24h"))
        market_exit_24 = _optional_float(getattr(cfg, "short_exit_market_mom_24h", None))
        if market_exit_24 is not None and market24 is not None and market24 > market_exit_24:
            return True
        market_gap = _optional_float(row.get("rp_market_ma_gap_96h"))
        market_exit_gap = _optional_float(getattr(cfg, "short_exit_market_ma_gap", None))
        if market_exit_gap is not None and market_gap is not None and market_gap > market_exit_gap:
            return True
    return False


def _passes_score_threshold(row: pd.Series, side: int, cfg: RiskConfig) -> bool:
    threshold = float(getattr(cfg, "min_abs_score_z", 0.0) or 0.0)
    if threshold <= 0:
        return True
    z = _safe_float(row.get("rp_score_z", 0.0), default=0.0)
    return abs(z) >= threshold


def _coerce_utc_timestamp(value: Any) -> Optional[pd.Timestamp]:
    if value in (None, ""):
        return None
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


# position of the look-back window among each DSL function's arguments (freqai.expression_engine)
_WINDOW_ARG = {**dict.fromkeys(("shift", "diff", "pct_change", "roll_mean", "roll_std", "rolling_mean", "rolling_std",
                                "rolling_sum", "rolling_max", "rolling_min", "decay_linear", "robust_z", "ts_z",
                                "zscore", "ema"), 1), "impact_proxy": 0}


def expression_lookback_bars(expression: str) -> int:
    """Bars of history ``expression`` reads before the bar it scores; nested windows add up. A tensor factor
    reports its measured W(f) (``tensor_factor.lookback_bars``)."""
    if tensor_factor.is_tensor(expression):
        return tensor_factor.lookback_bars(expression)
    def walk(node: ast.AST) -> int:
        inner = max((walk(child) for child in ast.iter_child_nodes(node)), default=0)
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _WINDOW_ARG):
            return inner
        name, idx = node.func.id, _WINDOW_ARG[node.func.id]
        if idx >= len(node.args):
            return inner + (name == "diff")  # diff(x) is one bar; zscore(x) has no window
        arg = node.args[idx]
        if not all(isinstance(n.value, (int, float)) if isinstance(n, ast.Constant)
                   else isinstance(n, (ast.BinOp, ast.UnaryOp, ast.operator, ast.unaryop)) for n in ast.walk(arg)):
            return inner  # shortcut: a window that reads a column counts as 0, upgrade if the DSL ever allows one
        try:  # a number or constant arithmetic such as 24*7, as the engine evaluates it
            window = abs(int(eval(compile(ast.Expression(arg), "<window>", "eval"), {"__builtins__": {}})))
        except (ArithmeticError, TypeError, ValueError):
            return inner
        if name == "ema":  # no hard window: count bars until the weight left on older history is below 1e-12
            return inner + tensor_factor._iir_bars(1.0 - 2.0 / (window + 1.0))  # noqa: SLF001
        return inner + window

    try:
        return walk(ast.parse(expression, mode="eval"))
    except SyntaxError:  # the evaluation reports it
        return 0


OHLCV_COLUMNS = frozenset({"open", "high", "low", "close", "volume"})
DERIVED_WARMUP_BARS = 72  # longest rolling window of the in-memory derived features (rv_72, vol_z_72, amihud_72)
_IIR_COLUMN_MARKS = ("ema", "rsi", "atr", "adx", "_di_")  # EMA / Wilder smoothed derived features


def derived_column_warmup_bars(column: str) -> int:
    """Bars a derived panel column needs before its first exact value when it is computed from the loaded window
    (live, ``enrich_pair_ohlcv_in_memory``): its trailing ``_<n>`` window, the IIR tail to 1e-12 of smoothed /
    multi-stage indicators, and DERIVED_WARMUP_BARS for a column whose name carries no window."""
    # shortcut: read from the column name (and cumulative feat_obv_delta_* divides by OBV from bar 0 when TA-Lib /
    # pandas_ta is installed), upgrade to a per-feature registry if a feature's window stops matching its name
    if column in OHLCV_COLUMNS:
        return 0
    m = re.search(r"_(\d+)$", column)
    n = int(m.group(1)) if m else DERIVED_WARMUP_BARS
    if "vwap_slope" in column:
        return 2 * n  # n-bar rolling VWAP -> 1-bar diff -> n-bar rolling mean
    if "t3_" in column:
        return 6 * tensor_factor._iir_bars(1.0 - 2.0 / (n + 1.0))  # noqa: SLF001
    if "tema" in column:
        return 3 * tensor_factor._iir_bars(1.0 - 2.0 / (n + 1.0))  # noqa: SLF001
    if "dema" in column:
        return 2 * tensor_factor._iir_bars(1.0 - 2.0 / (n + 1.0))  # noqa: SLF001
    if any(mark in column for mark in ("adx", "dx", "stochrsi")):
        return 2 * tensor_factor._iir_bars(1.0 - 1.0 / max(n, 2)) + 8  # noqa: SLF001
    if "kama" in column:
        return n + tensor_factor._iir_bars(1.0 - (2.0 / 31.0) ** 2)  # noqa: SLF001 - slowest KAMA sc=(2/31)^2
    if "macd" in column or "ppo" in column:
        return tensor_factor._iir_bars(1.0 - 2.0 / 27.0) + tensor_factor._iir_bars(1.0 - 2.0 / 10.0)  # noqa: SLF001
    if any(mark in column for mark in ("psar", "mama", "fama", "ht_")):
        return tensor_factor._iir_bars(0.98)  # noqa: SLF001 - slowest PSAR af=0.02 / MAMA slowlimit=0.05
    if any(mark in column for mark in _IIR_COLUMN_MARKS):
        return tensor_factor._iir_bars(1.0 - 1.0 / max(n, 2))  # noqa: SLF001 - Wilder alpha 1/n bounds an EMA's 2/(n+1)
    if "stoch_" in column:
        return n + 6  # fastk(n) -> slowk(3) -> slowd(3)
    return n


def _expression_columns(expression: str) -> set[str]:
    if tensor_factor.is_tensor(expression):
        return tensor_factor.referenced_columns(expression)
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return set()
    called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id not in called}


def factor_warmup_bars(expression: str) -> int:
    """Bars of raw OHLCV a factor needs before the bar it scores when its derived columns are built from the same
    window: its own look-back plus the longest warmup of the derived columns it reads."""
    derived = max((derived_column_warmup_bars(c) for c in _expression_columns(expression)), default=0)
    return expression_lookback_bars(expression) + derived


def _warmup_start_for_rank_signals(start: Optional[str], cfg: RiskConfig, expressions: Sequence[str] = ()
                                   ) -> Tuple[Optional[str], Dict[str, Any]]:
    """Where to start loading so that the bar at ``start`` already has its risk columns, its rolling edge and
    the longest look-back of ``expressions``."""
    tf = _require_timeframe(cfg)
    start_ts = _coerce_utc_timestamp(start)
    if start_ts is None:
        return start, {"enabled": False, "requested_start": str(start) if start else None}
    risk_warmup_hours = int(max(24 * 30, 96, 72, 24))
    edge_warmup_hours = 0
    if _edge_mode(cfg) == "rolling_ic":
        edge_warmup_hours = int(max(
            0,
            int(getattr(cfg, "edge_lookback_hours", 0) or 0),
            int(getattr(cfg, "edge_min_periods", 0) or 0),
        ))
    # precomputed feature panels are sliced here, so derived columns are already warm; live adds factor_warmup_bars
    expression_bars = max((expression_lookback_bars(e) for e in expressions), default=0)
    # Round trip through bars so non-1h timeframes request enough whole candles.
    warmup_bars = int(max(
        0,
        bars_for_hours(risk_warmup_hours, tf),
        bars_for_hours(edge_warmup_hours, tf) + expression_bars,  # the rolling edge reads warmed scores
    ))
    if warmup_bars <= 0:
        return start, {"enabled": False, "requested_start": start_ts.isoformat()}

    # Capped at 100 years so an absurd window is reported as not covered instead of overflowing the timestamp.
    warmup_minutes = min(int(warmup_bars * timeframe_minutes(tf)), 100 * 365 * 24 * 60)
    load_start_ts = start_ts - pd.Timedelta(minutes=warmup_minutes)
    load_start = load_start_ts.strftime("%Y-%m-%d %H:%M:%S")
    return load_start, {
        "enabled": True,
        "requested_start": start_ts.isoformat(),
        "load_start": load_start_ts.isoformat(),
        "warmup_hours": float(warmup_minutes) / 60.0,
        "warmup_bars": warmup_bars,
        "edge_warmup_hours": edge_warmup_hours,
        "risk_warmup_hours": risk_warmup_hours,
        "expression_lookback_bars": expression_bars,
    }


def panel_warmup_report(warmup: Dict[str, Any], load_start: Optional[str], dates: pd.Series) -> Dict[str, Any]:
    """``warmup`` plus where the loaded panel starts and whether that reaches back to ``load_start``."""
    first = pd.to_datetime(dates, utc=True).min()
    covers = load_start is None or bool(first <= _coerce_utc_timestamp(load_start))
    return {**warmup, "panel_start": first.isoformat(), "panel_covers_warmup": covers}


def _is_unified_weight_mode(cfg: RiskConfig) -> bool:
    w_mode = str(getattr(cfg, "weighting", "legacy") or "legacy").strip().lower()
    if w_mode in {"legacy", "discrete", "slot"}:
        return False
    return w_mode in {"top_k_2", "top_k_5", "full_universe", "xs_rank", "top_k", "unified"} or w_mode.startswith("top_k_")


def _build_rank_signals_unified(
    score_frame: pd.DataFrame,
    venue_panel: pd.DataFrame,
    cfg: RiskConfig,
    *,
    trading_start: Optional[Any] = None,
    halt_mask: Optional[np.ndarray] = None,
    tradable_mask: Optional[np.ndarray] = None,
    rebalance_anchor: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    tf = _require_timeframe(cfg)
    anchor = _resolve_rebalance_anchor(rebalance_anchor, cfg)
    risk_columns = {
        "rp_atr_pct",
        "rp_mom_24h",
        "rp_mom_72h",
        "rp_volume_ratio",
        "rp_ma_gap_96h",
        "rp_market_mom_24h",
        "rp_market_mom_72h",
        "rp_market_ma_gap_96h",
        "rp_market_atr_pct",
    }
    if risk_columns.issubset(set(venue_panel.columns)):
        venue = venue_panel.copy()
        venue["date"] = pd.to_datetime(venue["date"], utc=True)
    else:
        venue = add_risk_columns(venue_panel, timeframe=tf)

    scores = score_frame.copy()
    scores["date"] = pd.to_datetime(scores["date"], utc=True)
    merged = venue.merge(scores, on=["date", "__pair__"], how="left")
    merged["rp_score"] = pd.to_numeric(merged["rp_score"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    merged["rp_score_z"] = pd.to_numeric(merged["rp_score_z"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    merged["rp_edge_ic"] = 0.0
    merged["rp_edge_sign"] = 1.0
    merged["rp_pair_edge_ic"] = 0.0
    merged["rp_pair_edge_sign"] = 0.0
    merged["rp_sort_score"] = merged["rp_score"].astype("float64")
    merged["rp_sort_score_z"] = merged["rp_score_z"].astype("float64")

    dates = np.sort(merged["date"].unique())
    pairs = sorted(merged["__pair__"].astype(str).unique())
    t_cnt, n_cnt = len(dates), len(pairs)
    t_codes = np.searchsorted(dates, merged["date"].to_numpy())
    p_codes = np.searchsorted(np.asarray(pairs, dtype=object), merged["__pair__"].astype(str).to_numpy())

    score_2d = np.full((t_cnt, n_cnt), np.nan, dtype=np.float64)
    score_2d[t_codes, p_codes] = merged["rp_score"].to_numpy(dtype=np.float64)
    close_2d = np.full((t_cnt, n_cnt), np.nan, dtype=np.float64)
    close_2d[t_codes, p_codes] = pd.to_numeric(merged["close"], errors="coerce").to_numpy(dtype=np.float64)
    vol_2d = np.full((t_cnt, n_cnt), np.nan, dtype=np.float64)
    if "volume" in merged.columns:
        vol_2d[t_codes, p_codes] = pd.to_numeric(merged["volume"], errors="coerce").to_numpy(dtype=np.float64)

    tradable_2d = np.isfinite(close_2d) & (close_2d > 0.0)
    if "volume" in merged.columns and np.any(np.isfinite(vol_2d)):
        tradable_2d &= np.isfinite(vol_2d) & (vol_2d > 0.0)
    excluded = _excluded_pair_set(cfg)
    if excluded:
        col_ok = np.array([p not in excluded for p in pairs], dtype=bool)
        tradable_2d &= col_ok[None, :]
    if tradable_mask is not None:
        tradable_2d &= np.asarray(tradable_mask, dtype=bool)

    halt_vec = np.zeros(t_cnt, dtype=bool)
    if halt_mask is not None:
        halt_vec |= np.asarray(halt_mask, dtype=bool)
    if "rp_failclosed_halt" in merged.columns:
        fc_2d = np.zeros((t_cnt, n_cnt), dtype=bool)
        fc_2d[t_codes, p_codes] = merged["rp_failclosed_halt"].fillna(False).astype(bool).to_numpy()
        halt_vec |= np.any(fc_2d, axis=1)

    trading_start_ts = _coerce_utc_timestamp(trading_start)
    dates_idx = pd.DatetimeIndex(pd.to_datetime(dates, utc=True))
    eval_mask = np.asarray(dates_idx >= trading_start_ts, dtype=bool) if trading_start_ts is not None else np.ones(t_cnt, dtype=bool)
    bar_minutes = timeframe_minutes(tf)
    epoch_anchor_ts = None if anchor == "utc_epoch" else trading_start_ts

    reb = max(1, int(getattr(cfg, "rebalance_bars", 0) or getattr(cfg, "rebalance_hours", 12) or 12))
    lam = float(getattr(cfg, "ewma_lambda", 0.0) or 0.0)
    basis = str(getattr(cfg, "basis", "lean_k2") or "lean_k2")
    weighting = str(getattr(cfg, "weighting", "top_k_2") or "top_k_2")
    horizon_mode = str(getattr(cfg, "horizon_mode", "mh_decay_roll_4h_12h_24h") or "mh_decay_roll_4h_12h_24h")
    failclosed_policy = str(getattr(cfg, "failclosed_policy", "hold_freeze") or "hold_freeze")
    gross_cap = float(getattr(cfg, "gross_cap", 1.0))
    single_cap = getattr(cfg, "single_pair_cap", None)
    max_weight = float(single_cap) if (single_cap is not None and 0.0 < float(single_cap) < gross_cap) else None

    already_purified = bool(score_frame.attrs.get("rp_purified", False))
    already_horizon = bool(score_frame.attrs.get("rp_horizon_applied", False))
    w_2d = compute_target_weights(
        score_2d,
        tradable_2d,
        basis=basis,
        weighting=weighting,
        reb=reb,
        lam=lam,
        gross_cap=gross_cap,
        max_weight=max_weight,
        horizon_mode=horizon_mode,
        min_pairs_for_top_k=int(getattr(cfg, "min_pairs_for_top_k", 8) or 8),
        low_pair_top_k=int(getattr(cfg, "low_pair_top_k", 2) or 2),
        halt_mask=halt_vec,
        failclosed_policy=failclosed_policy,
        active_eval_mask=eval_mask,
        neutralize_scores=not already_purified,
        apply_horizon=not already_horizon,
        close_prices=close_2d,
        pairs=pairs,
        dates=dates_idx,
        bar_minutes=bar_minutes,
        epoch_anchor=epoch_anchor_ts,
        rebalance_anchor=anchor,
    )

    rebal_vec = _rebalance_bar_mask(
        eval_mask,
        reb_i=reb,
        dates=dates_idx,
        bar_minutes=bar_minutes,
        epoch_anchor=epoch_anchor_ts,
    ) & (~halt_vec)

    prev_w = np.zeros(n_cnt, dtype=np.float64)
    exit_long_2d = np.zeros((t_cnt, n_cnt), dtype=bool)
    exit_short_2d = np.zeros((t_cnt, n_cnt), dtype=bool)
    for t in range(t_cnt):
        if not eval_mask[t]:
            prev_w = np.zeros(n_cnt, dtype=np.float64)
            continue
        exit_long_2d[t] = (prev_w > 1e-12) & (w_2d[t] <= 1e-12)
        exit_short_2d[t] = (prev_w < -1e-12) & (w_2d[t] >= -1e-12)
        prev_w = w_2d[t]

    rank_2d = np.zeros((t_cnt, n_cnt), dtype=int)
    for t in range(t_cnt):
        ok = np.isfinite(score_2d[t]) & tradable_2d[t]
        if ok.any():
            rank_2d[t, ok] = pd.Series(score_2d[t, ok]).rank(method="first", ascending=False).astype(int).to_numpy()

    merged["rp_rank"] = rank_2d[t_codes, p_codes]
    w_flat = w_2d[t_codes, p_codes]
    merged["rp_target_weight"] = w_flat
    merged["rp_side"] = np.where(w_flat > 1e-12, 1, np.where(w_flat < -1e-12, -1, 0))
    merged["rp_leverage"] = 1.0
    merged["rp_stop_pct"] = merged["rp_atr_pct"].map(lambda x: stop_pct_from_atr(x, cfg))
    merged["rp_liq_distance"] = liquidation_distance(1.0, maintenance_margin=cfg.maintenance_margin, fee_buffer=cfg.fee_buffer)
    merged["rp_liq_reject"] = False
    merged["rp_failclosed_halt"] = halt_vec[t_codes]
    merged["rp_kill_mode"] = np.where(halt_vec[t_codes], "failclosed_halt", "normal")
    merged["rp_rebalance"] = rebal_vec[t_codes]
    merged["rp_exit_long"] = exit_long_2d[t_codes, p_codes]
    merged["rp_exit_short"] = exit_short_2d[t_codes, p_codes]

    if trading_start_ts is not None:
        merged = merged.loc[merged["date"] >= trading_start_ts].copy()
    signals = merged.sort_values(["date", "__pair__"]).reset_index(drop=True)
    signals["pair"] = signals["__pair__"]

    cols_first = [
        "date", "pair", "rp_score", "rp_score_z", "rp_rank", "rp_side",
        "rp_target_weight", "rp_leverage", "rp_stop_pct", "rp_kill_mode",
        "rp_rebalance", "rp_failclosed_halt", "rp_edge_ic", "rp_edge_sign",
        "rp_sort_score", "rp_sort_score_z", "rp_pair_edge_ic", "rp_pair_edge_sign",
        "rp_atr_pct", "rp_mom_24h", "rp_mom_72h", "rp_volume_ratio",
        "rp_ma_gap_96h", "rp_market_mom_24h", "rp_market_mom_72h", "rp_market_ma_gap_96h",
        "rp_market_atr_pct", "rp_liq_distance", "rp_liq_reject", "rp_exit_long", "rp_exit_short",
        "open", "high", "low", "close", "volume",
    ]
    keep = [c for c in cols_first if c in signals.columns]
    other = [c for c in signals.columns if c not in keep and not c.startswith("__")]
    signals = signals[keep + other]

    exec_rebal_bars = rebal_vec & eval_mask & (np.sum(np.abs(w_2d), axis=1) > 1e-12)
    max_abs_net_reb = float(np.max(np.abs(np.sum(w_2d[exec_rebal_bars], axis=1)))) if exec_rebal_bars.any() else 0.0
    diagnostics = {
        "timeframe": tf,
        "rebalance_anchor": anchor,
        "rebalance_bars": int(reb),
        "rebalance_minutes": int(getattr(cfg, "rebalance_minutes", reb * 60) or reb * 60),
        "basis": basis,
        "weighting": weighting,
        "ewma_lambda": lam,
        "horizon_mode": horizon_mode,
        "failclosed_policy": failclosed_policy,
        "failclosed_halted_bars": int(np.sum(halt_vec & eval_mask)),
        "rows": int(len(signals)),
        "dates": int(signals["date"].nunique()),
        "pairs": int(signals["pair"].nunique()),
        "liquidation_rejects": 0,
        "regime_blocks": 0,
        "avg_gross": float(signals.groupby("date")["rp_target_weight"].apply(lambda s: s.abs().sum()).mean() or 0.0) if not signals.empty else 0.0,
        "max_gross": float(signals.groupby("date")["rp_target_weight"].apply(lambda s: s.abs().sum()).max() or 0.0) if not signals.empty else 0.0,
        "max_abs_net": float(signals.groupby("date")["rp_target_weight"].sum().abs().max() or 0.0) if not signals.empty else 0.0,
        "max_abs_net_rebalance": max_abs_net_reb,
    }
    return signals, diagnostics


def build_rank_signals(
    score_frame: pd.DataFrame,
    venue_panel: pd.DataFrame,
    cfg: RiskConfig,
    *,
    trading_start: Optional[Any] = None,
    halt_mask: Optional[np.ndarray] = None,
    tradable_mask: Optional[np.ndarray] = None,
    rebalance_anchor: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    tf = _require_timeframe(cfg)
    anchor = _resolve_rebalance_anchor(rebalance_anchor, cfg)
    if _is_unified_weight_mode(cfg):
        return _build_rank_signals_unified(
            score_frame,
            venue_panel,
            cfg,
            trading_start=trading_start,
            halt_mask=halt_mask,
            tradable_mask=tradable_mask,
            rebalance_anchor=anchor,
        )
    risk_columns = {
        "rp_atr_pct",
        "rp_mom_24h",
        "rp_mom_72h",
        "rp_volume_ratio",
        "rp_ma_gap_96h",
        "rp_market_mom_24h",
        "rp_market_mom_72h",
        "rp_market_ma_gap_96h",
        "rp_market_atr_pct",
    }
    if risk_columns.issubset(set(venue_panel.columns)):
        venue = venue_panel.copy()
        venue["date"] = pd.to_datetime(venue["date"], utc=True)
    else:
        venue = add_risk_columns(venue_panel, timeframe=tf)
    scores = score_frame.copy()
    scores["date"] = pd.to_datetime(scores["date"], utc=True)
    merged = venue.merge(scores, on=["date", "__pair__"], how="left")
    merged["rp_score"] = merged["rp_score"].replace([np.inf, -np.inf], np.nan)
    merged["rp_score_z"] = merged["rp_score_z"].replace([np.inf, -np.inf], np.nan)
    merged = add_causal_edge_columns(merged, cfg)
    merged["rp_rank"] = 0
    merged["rp_side"] = 0
    merged["rp_target_weight"] = 0.0
    merged["rp_leverage"] = 1.0
    merged["rp_stop_pct"] = merged["rp_atr_pct"].map(lambda x: stop_pct_from_atr(x, cfg))
    merged["rp_liq_distance"] = liquidation_distance(1.0, maintenance_margin=cfg.maintenance_margin, fee_buffer=cfg.fee_buffer)
    merged["rp_liq_reject"] = False
    merged["rp_kill_mode"] = "normal"
    merged["rp_rebalance"] = False
    merged["rp_exit_long"] = False
    merged["rp_exit_short"] = False

    rows: List[pd.DataFrame] = []
    liquidation_rejects = 0
    regime_blocks = 0
    held: Dict[str, Dict[str, float]] = {}
    side_mode = _side_mode(cfg)
    use_stop_signals = str(getattr(cfg, "stop_mode", "stateful") or "stateful").strip().lower() != "none"
    rebalance_bars = max(1, int(getattr(cfg, "rebalance_hours", 1) or 1))
    step_ns = timeframe_minutes(tf) * 60 * 1_000_000_000
    trading_start_ts = _coerce_utc_timestamp(trading_start)
    trade_date_i = 0
    for _, group in merged.groupby("date", sort=True):
        group_date = pd.Timestamp(group["date"].iloc[0])
        if trading_start_ts is not None and group_date < trading_start_ts:
            continue
        date_i = trade_date_i
        trade_date_i += 1
        if anchor == "utc_epoch":
            bar_idx = int(pd.Timestamp(group_date).as_unit("ns").value) // step_ns
            is_rebalance_bar = (bar_idx % rebalance_bars) == 0
        else:
            is_rebalance_bar = (date_i % rebalance_bars) == 0
        g = group.copy()
        if "rp_failclosed_halt" in g.columns and bool(g["rp_failclosed_halt"].fillna(False).astype(bool).any()):
            g["rp_kill_mode"] = "failclosed_halt"
            g["rp_rebalance"] = False
            fc_policy = str(getattr(cfg, "failclosed_policy", "hold_freeze") or "hold_freeze").strip().lower()
            if fc_policy == "flatten_zero":
                for idx in g.index:
                    pair = str(g.at[idx, "__pair__"])
                    prev = held.pop(pair, None)
                    if prev:
                        if int(prev["side"]) > 0:
                            g.at[idx, "rp_exit_long"] = True
                        elif int(prev["side"]) < 0:
                            g.at[idx, "rp_exit_short"] = True
            else:
                for idx in g.index:
                    pair = str(g.at[idx, "__pair__"])
                    prev = held.get(pair)
                    if not prev:
                        continue
                    g.at[idx, "rp_side"] = int(prev["side"])
                    g.at[idx, "rp_target_weight"] = float(prev["target_weight"])
                    g.at[idx, "rp_leverage"] = float(prev["leverage"])
                    g.at[idx, "rp_stop_pct"] = stop_pct_from_atr(g.at[idx, "rp_atr_pct"], cfg)
                    g.at[idx, "rp_liq_distance"] = float(prev["liq_distance"])
            rows.append(g)
            continue
        valid = (
            g["rp_score"].notna()
            & np.isfinite(g["rp_score"])
            & g["rp_sort_score"].notna()
            & np.isfinite(g["rp_sort_score"])
            & (g["rp_edge_sign"].astype(float) != 0.0)
            & g["close"].notna()
        )
        valid_count = int(valid.sum())
        if valid_count:
            ranks = g.loc[valid, "rp_sort_score"].rank(method="first", ascending=False).astype(int)
            g.loc[valid, "rp_rank"] = ranks
        k = _effective_top_k(valid_count, cfg)
        if held:
            for idx in g.index:
                pair = str(g.at[idx, "__pair__"])
                prev = held.get(pair)
                if not prev:
                    continue
                raw_open = g.at[idx, "open"] if "open" in g.columns else np.nan
                entry_px = float(raw_open) if pd.notna(raw_open) and float(raw_open) > 0 else float(prev.get("close", 0.0) or 0.0)
                if entry_px <= 0:
                    continue
                hi_px = float(g.at[idx, "high"]) if "high" in g.columns and pd.notna(g.at[idx, "high"]) else entry_px
                lo_px = float(g.at[idx, "low"]) if "low" in g.columns and pd.notna(g.at[idx, "low"]) else entry_px
                adv = (entry_px - lo_px) / entry_px if int(prev["side"]) > 0 else (hi_px - entry_px) / entry_px
                liq_d = float(prev.get("liq_distance", 999.0) or 999.0)
                stp_d = float(prev.get("stop_pct", 0.02) or 0.02)
                if adv >= liq_d or (use_stop_signals and adv >= stp_d):
                    held.pop(pair, None)
        is_rebalance = is_rebalance_bar
        if not is_rebalance:
            for idx in g.index:
                pair = str(g.at[idx, "__pair__"])
                prev = held.get(pair)
                if not prev:
                    continue
                held_side = int(prev["side"])
                if _should_exit_held(g.loc[idx], held_side, cfg):
                    if held_side > 0:
                        g.at[idx, "rp_exit_long"] = True
                    elif held_side < 0:
                        g.at[idx, "rp_exit_short"] = True
                    held.pop(pair, None)
                    continue
                g.at[idx, "rp_side"] = int(prev["side"])
                g.at[idx, "rp_target_weight"] = float(prev["target_weight"])
                g.at[idx, "rp_leverage"] = float(prev["leverage"])
                g.at[idx, "rp_stop_pct"] = stop_pct_from_atr(g.at[idx, "rp_atr_pct"], cfg)
                g.at[idx, "rp_liq_distance"] = float(prev["liq_distance"])
                prev["stop_pct"] = float(g.at[idx, "rp_stop_pct"])
                if pd.notna(g.at[idx, "close"]) and float(g.at[idx, "close"]) > 0:
                    prev["close"] = float(g.at[idx, "close"])
            rows.append(g)
            continue
        g["rp_rebalance"] = True
        prev_held = dict(held)
        held = {}
        if k <= 0:
            rows.append(g)
            continue
        if not _regime_allows_entries(g.loc[valid], cfg, side_mode):
            regime_blocks += 1
            g["rp_kill_mode"] = "regime_hq"
            rows.append(g)
            continue
        valid_idx = g.loc[valid].sort_values("rp_sort_score", ascending=False).index.tolist()
        buf_k = max(0, int(getattr(cfg, "hold_buffer_k", 0) or 0))
        raw_hold_thr = getattr(cfg, "hold_score_threshold", None)
        use_hysteresis = buf_k > 0 or raw_hold_thr is not None
        hold_thr = float(raw_hold_thr) if raw_hold_thr is not None else float(getattr(cfg, "min_abs_score_z", 0.0) or 0.0)

        def _select_sleeve(side: int, ordered_pool: List[int]) -> List[Tuple[int, bool]]:
            if not ordered_pool:
                return []
            if not use_hysteresis or not prev_held:
                return [(idx, False) for idx in ordered_pool[:k]]
            keep_band = ordered_pool[: k + buf_k]
            chosen: List[Tuple[int, bool]] = []
            chosen_set: set[int] = set()
            for idx in keep_band:
                if len(chosen) >= k:
                    break
                p_name = str(g.at[idx, "__pair__"])
                ph = prev_held.get(p_name)
                if not ph or int(ph.get("side", 0)) != side:
                    continue
                if _should_exit_held(g.loc[idx], side, cfg):
                    continue
                z_val = float(g.at[idx, "rp_sort_score_z"] or 0.0)
                if (z_val if side > 0 else -z_val) >= hold_thr:
                    chosen.append((idx, True))
                    chosen_set.add(idx)
            for idx in ordered_pool[:k]:
                if len(chosen) >= k:
                    break
                if idx not in chosen_set:
                    chosen.append((idx, False))
                    chosen_set.add(idx)
            return chosen

        long_sel = _select_sleeve(1, valid_idx) if side_mode in {"both", "long"} else []
        short_sel = _select_sleeve(-1, list(reversed(valid_idx))) if side_mode in {"both", "short"} else []
        sleeve_count = (1 if long_sel else 0) + (1 if short_sel else 0)
        gross_slot = float(cfg.gross_cap) / float(max(1, sleeve_count * k))

        for side, sel_items in ((1, long_sel), (-1, short_sel)):
            for side_rank, (idx, is_retained) in enumerate(sel_items, start=1):
                if not is_retained:
                    if not _passes_score_threshold(g.loc[idx], side, cfg):
                        continue
                    if not _passes_entry_filters(g.loc[idx], side, cfg):
                        continue
                stop_pct = stop_pct_from_atr(g.at[idx, "rp_atr_pct"], cfg)
                risk_cap = float(cfg.risk_per_trade) / max(stop_pct, 1e-9)
                pair_name = str(g.at[idx, "__pair__"])
                if is_retained and pair_name in prev_held:
                    target_abs = min(abs(float(prev_held[pair_name]["target_weight"])), gross_slot, float(cfg.single_pair_cap))
                else:
                    target_abs = min(gross_slot, float(cfg.single_pair_cap), risk_cap)
                lev, liq_dist, rejected = choose_dynamic_leverage(
                    side_rank=side_rank,
                    score_z=float(g.at[idx, "rp_score_z"] or 0.0),
                    atr_pct=float(g.at[idx, "rp_atr_pct"] if pd.notna(g.at[idx, "rp_atr_pct"]) else 0.02),
                    volume_ratio=float(g.at[idx, "rp_volume_ratio"] if pd.notna(g.at[idx, "rp_volume_ratio"]) else 1.0),
                    stop_pct=stop_pct,
                    pair_edge_ic=float(g.at[idx, "rp_pair_edge_ic"] if pd.notna(g.at[idx, "rp_pair_edge_ic"]) else 0.0),
                    edge_sign=float(g.at[idx, "rp_edge_sign"] if pd.notna(g.at[idx, "rp_edge_sign"]) else 0.0),
                    cfg=cfg,
                )
                if rejected:
                    liquidation_rejects += 1
                    g.at[idx, "rp_liq_reject"] = True
                    g.at[idx, "rp_liq_distance"] = liq_dist
                    continue
                g.at[idx, "rp_side"] = side
                g.at[idx, "rp_target_weight"] = float(side) * float(target_abs)
                g.at[idx, "rp_leverage"] = float(lev)
                g.at[idx, "rp_stop_pct"] = float(stop_pct)
                g.at[idx, "rp_liq_distance"] = float(liq_dist)

        g = _enforce_exposure_caps(g, cfg)
        for _, row in g.loc[g["rp_target_weight"].abs() > 0].iterrows():
            held[str(row["__pair__"])] = {
                "side": float(row["rp_side"]),
                "target_weight": float(row["rp_target_weight"]),
                "leverage": float(row["rp_leverage"]),
                "stop_pct": float(row["rp_stop_pct"]),
                "liq_distance": float(row["rp_liq_distance"]),
                "close": float(row["close"]) if pd.notna(row["close"]) else 0.0,
            }
        rows.append(g)

    signals = pd.concat(rows, ignore_index=True).sort_values(["date", "__pair__"]).reset_index(drop=True)
    signals["pair"] = signals["__pair__"]
    cols_first = [
        "date", "pair", "rp_score", "rp_score_z", "rp_rank", "rp_side",
        "rp_target_weight", "rp_leverage", "rp_stop_pct", "rp_kill_mode",
        "rp_rebalance", "rp_edge_ic", "rp_edge_sign", "rp_sort_score", "rp_sort_score_z",
        "rp_pair_edge_ic", "rp_pair_edge_sign",
        "rp_atr_pct", "rp_mom_24h", "rp_mom_72h", "rp_volume_ratio",
        "rp_ma_gap_96h", "rp_market_mom_24h", "rp_market_mom_72h", "rp_market_ma_gap_96h",
        "rp_market_atr_pct", "rp_liq_distance", "rp_liq_reject", "rp_exit_long", "rp_exit_short",
        "open", "high", "low", "close", "volume",
    ]
    keep = [c for c in cols_first if c in signals.columns]
    other = [c for c in signals.columns if c not in keep and not c.startswith("__")]
    signals = signals[keep + other]
    diagnostics = {
        "timeframe": tf,
        "rebalance_anchor": anchor,
        "rebalance_bars": int(rebalance_bars),
        "rebalance_minutes": int(getattr(cfg, "rebalance_minutes", rebalance_bars * 60) or rebalance_bars * 60),
        "rows": int(len(signals)),
        "dates": int(signals["date"].nunique()),
        "pairs": int(signals["pair"].nunique()),
        "liquidation_rejects": int(liquidation_rejects),
        "regime_blocks": int(regime_blocks),
        "avg_gross": float(signals.groupby("date")["rp_target_weight"].apply(lambda s: s.abs().sum()).mean() or 0.0),
        "max_gross": float(signals.groupby("date")["rp_target_weight"].apply(lambda s: s.abs().sum()).max() or 0.0),
        "max_abs_net": float(signals.groupby("date")["rp_target_weight"].sum().abs().max() or 0.0),
    }
    return signals, diagnostics


def _artifact_dir(tag: str) -> Path:
    out = repo_paths.artifacts_root() / "rank_portfolio" / tag
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_signal_files(signals: pd.DataFrame, signal_dir: Path) -> Dict[str, Any]:
    signal_dir.mkdir(parents=True, exist_ok=True)
    all_path = signal_dir / "all.feather"
    signals.reset_index(drop=True).to_feather(all_path)
    per_pair: Dict[str, str] = {}
    for pair, sub in signals.groupby("pair", sort=True):
        token = _pair_file_token(pair)
        path = signal_dir / f"{token}.feather"
        sub.reset_index(drop=True).to_feather(path)
        per_pair[str(pair)] = str(path)
    return {"all": str(all_path), "per_pair": per_pair}


def write_selected_factors(selected: Sequence[SelectedFactor], path: Path, report: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "rank-portfolio-v1",
        "timestamp": time.time(),
        "selected_n": len(selected),
        "selection_report": report,
        "factors": [asdict(f) for f in selected],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

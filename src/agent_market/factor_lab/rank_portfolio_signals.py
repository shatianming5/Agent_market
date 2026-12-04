"""Panel loading, ensemble scores, liquidation distance, signal build and write-out.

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
    FUTURES_VENUES,
    RiskConfig,
    SelectedFactor,
    _normalize_pair,
    _parse_pair_list,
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


def liquidation_distance(leverage: float, *, maintenance_margin: float = 0.005, fee_buffer: float = 0.003) -> float:
    lev = max(1.0, float(leverage))
    return float((1.0 / lev) - float(maintenance_margin) - float(fee_buffer))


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
    top_k: int = 2,
    min_pairs_for_top_k: int = 8,
    low_pair_top_k: int = 2,
    side_mode: str = "both",
    net_cap: Optional[float] = None,
    min_abs_score_z: float = 0.0,
    hold_score_threshold: Optional[float] = None,
    hold_buffer_k: int = 0,
    score_z_2d: Optional[np.ndarray] = None,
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
    s_mode = str(side_mode or "both").strip().lower()
    if s_mode not in {"both", "long", "short"}:
        raise ValueError(f"side_mode must be 'both', 'long', or 'short', got {side_mode!r}")
    w_mode = str(weighting or "").strip().lower()
    if w_mode not in {"top_k_2", "full_universe"}:
        raise ValueError(f"unsupported weighting={weighting!r}")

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

    k_req = max(1, int(top_k))
    min_z = float(min_abs_score_z or 0.0)
    buf_k = max(0, int(hold_buffer_k or 0))
    use_custom_sel = (s_mode != "both") or (min_z > 0.0) or (hold_score_threshold is not None) or (buf_k > 0)

    if w_mode == "full_universe":
        w_raw = _xs_rank_weights_2d(scores)
        if s_mode == "long":
            w_raw = np.maximum(w_raw, 0.0)
        elif s_mode == "short":
            w_raw = np.minimum(w_raw, 0.0)
    else:
        w_raw = (
            np.zeros((t_cnt, n_cnt), dtype=np.float64)
            if use_custom_sel
            else _topk_effective_weights_2d(
                scores, mask, top_k=k_req, min_pairs_for_top_k=min_pairs_for_top_k, low_pair_top_k=low_pair_top_k
            )
        )

    z_2d = (
        np.asarray(score_z_2d, dtype=np.float64)
        if (use_custom_sel and score_z_2d is not None and score_z_2d.shape == scores.shape and not neutralize_scores and not apply_horizon)
        else (_xs_z_2d(scores) if use_custom_sel else None)
    )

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
    net_cap_f = max(0.0, float(net_cap)) if net_cap is not None else None
    mw_f = float(max_weight) if (max_weight is not None and float(max_weight) > 0.0) else None
    hold_thr = float(hold_score_threshold) if hold_score_threshold is not None else min_z
    use_hyst = (buf_k > 0) or (hold_score_threshold is not None)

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
            if w_mode == "top_k_2" and use_custom_sel:
                wt = np.zeros(n_cnt, dtype=np.float64)
                row = scores[t]
                z_row = z_2d[t] if z_2d is not None else row
                valid = np.flatnonzero(np.isfinite(row) & mask[t])
                k_eff = _effective_top_k(
                    len(valid), top_k=k_req, min_pairs=min_pairs_for_top_k, low_k=low_pair_top_k
                )
                if k_eff > 0:
                    asc = valid[np.argsort(row[valid], kind="stable")]
                    desc = valid[np.argsort(-row[valid], kind="stable")]
                    if row[desc[0]] > row[asc[0]]:
                        has_prev = use_hyst and bool(np.any(np.abs(prev) > 1e-12))

                        def _pick(ordered: np.ndarray, sign: int, exclude: set[int]) -> List[int]:
                            picked: List[int] = []
                            if has_prev:
                                for idx_c in ordered[: k_eff + buf_k]:
                                    ic = int(idx_c)
                                    if ic in exclude or len(picked) >= k_eff:
                                        continue
                                    if (prev[ic] > 1e-12 if sign > 0 else prev[ic] < -1e-12):
                                        zv = float(z_row[ic]) if np.isfinite(z_row[ic]) else 0.0
                                        if (zv if sign > 0 else -zv) >= hold_thr:
                                            picked.append(ic)
                            for idx_c in ordered[:k_eff]:
                                ic = int(idx_c)
                                if ic in exclude or ic in picked or len(picked) >= k_eff:
                                    continue
                                zv = float(z_row[ic]) if np.isfinite(z_row[ic]) else 0.0
                                if min_z <= 0.0 or abs(zv) >= min_z:
                                    picked.append(ic)
                            return picked

                        longs = _pick(desc, 1, set()) if s_mode in {"both", "long"} else []
                        shorts = _pick(asc, -1, set(longs)) if s_mode in {"both", "short"} else []
                        sleeves = (1 if s_mode in {"both", "long"} else 0) + (1 if s_mode in {"both", "short"} else 0)
                        slot_w = 1.0 / float(max(1, sleeves * k_eff))
                        if longs:
                            wt[longs] = slot_w
                        if shorts:
                            wt[shorts] = -slot_w
            else:
                wt = np.where(mask[t], w_raw[t], 0.0)

            if np.abs(wt).sum() <= 1e-12 or cap_f <= 0.0:
                cur = np.zeros(n_cnt, dtype=np.float64)
            elif not use_custom_sel:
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
            else:
                cur = wt if (lam_f <= 0.0 or np.abs(prev).sum() <= 1e-12) else (lam_f * prev + (1.0 - lam_f) * wt)
                cur = np.where(mask[t], cur, 0.0)
                if s_mode == "long":
                    cur = np.maximum(cur, 0.0)
                elif s_mode == "short":
                    cur = np.minimum(cur, 0.0)
                g = float(np.abs(cur).sum())
                eff_cap = min(cap_f, net_cap_f) if (s_mode != "both" and net_cap_f is not None) else cap_f
                if g > 1e-12:
                    cur = cur * (eff_cap / g) if (w_mode == "full_universe" or g > eff_cap + 1e-12 or s_mode != "both") else cur * cap_f
                if mw_f is not None:
                    cur = np.clip(cur, -mw_f, mw_f)
                g2 = float(np.abs(cur).sum())
                if g2 > cap_f + 1e-12:
                    cur = cur * (cap_f / g2)
                if net_cap_f is not None:
                    pos_s = float(cur[cur > 0].sum())
                    neg_s = float((-cur[cur < 0]).sum())
                    net_s = pos_s - neg_s
                    if net_s > net_cap_f + 1e-12 and pos_s > 1e-12:
                        cur = np.where(cur > 0, cur * max(0.0, (net_cap_f + neg_s) / pos_s), cur)
                    elif net_s < -(net_cap_f + 1e-12) and neg_s > 1e-12:
                        cur = np.where(cur < 0, cur * max(0.0, (net_cap_f + pos_s) / neg_s), cur)
            prev = cur
        else:
            prev = np.where(mask[t], prev, 0.0)
        out[t] = prev
    return out


def _side_mode(cfg: RiskConfig) -> str:
    mode = str(getattr(cfg, "side_mode", "both") or "both").strip().lower()
    return mode if mode in {"both", "long", "short"} else "both"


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
    """Where to start loading so that the bar at ``start`` already has its risk columns and
    the longest look-back of ``expressions``."""
    tf = _require_timeframe(cfg)
    start_ts = _coerce_utc_timestamp(start)
    if start_ts is None:
        return start, {"enabled": False, "requested_start": str(start) if start else None}
    risk_warmup_hours = int(max(24 * 30, 96, 72, 24))
    # precomputed feature panels are sliced here, so derived columns are already warm; live adds factor_warmup_bars
    expression_bars = max((expression_lookback_bars(e) for e in expressions), default=0)
    # Round trip through bars so non-1h timeframes request enough whole candles.
    warmup_bars = int(max(0, bars_for_hours(risk_warmup_hours, tf), expression_bars))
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
        "risk_warmup_hours": risk_warmup_hours,
        "expression_lookback_bars": expression_bars,
    }


def panel_warmup_report(warmup: Dict[str, Any], load_start: Optional[str], dates: pd.Series) -> Dict[str, Any]:
    """``warmup`` plus where the loaded panel starts and whether that reaches back to ``load_start``."""
    first = pd.to_datetime(dates, utc=True).min()
    covers = load_start is None or bool(first <= _coerce_utc_timestamp(load_start))
    return {**warmup, "panel_start": first.isoformat(), "panel_covers_warmup": covers}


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
    weighting = str(getattr(cfg, "weighting", "top_k_2") or "").strip().lower()
    if weighting not in {"top_k_2", "full_universe"}:
        raise ValueError(f"unsupported weighting={getattr(cfg, 'weighting', None)!r}")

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

    dates = np.sort(merged["date"].unique())
    pairs = sorted(merged["__pair__"].astype(str).unique())
    t_cnt, n_cnt = len(dates), len(pairs)
    t_codes = np.searchsorted(dates, merged["date"].to_numpy())
    p_codes = np.searchsorted(np.asarray(pairs, dtype=object), merged["__pair__"].astype(str).to_numpy())

    score_2d = np.full((t_cnt, n_cnt), np.nan, dtype=np.float64)
    score_2d[t_codes, p_codes] = merged["rp_score"].to_numpy(dtype=np.float64)
    score_z_grid = np.full((t_cnt, n_cnt), np.nan, dtype=np.float64)
    score_z_grid[t_codes, p_codes] = merged["rp_score_z"].to_numpy(dtype=np.float64)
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

    reb = max(1, int(getattr(cfg, "rebalance_bars", None) or getattr(cfg, "rebalance_hours", 12) or 12))
    lam = float(getattr(cfg, "ewma_lambda", 0.0) or 0.0)
    basis = str(getattr(cfg, "basis", "lean_k2") or "lean_k2")
    horizon_mode = str(getattr(cfg, "horizon_mode", "mh_decay_roll_4h_12h_24h") or "mh_decay_roll_4h_12h_24h")
    failclosed_policy = str(getattr(cfg, "failclosed_policy", "hold_freeze") or "hold_freeze")
    gross_cap = float(getattr(cfg, "gross_cap", 1.0))
    net_cap = getattr(cfg, "net_cap", None)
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
        top_k=int(getattr(cfg, "top_k", 2) or 2),
        min_pairs_for_top_k=int(getattr(cfg, "min_pairs_for_top_k", 8) or 8),
        low_pair_top_k=int(getattr(cfg, "low_pair_top_k", 2) or 2),
        side_mode=str(getattr(cfg, "side_mode", "both") or "both"),
        net_cap=float(net_cap) if net_cap is not None else None,
        min_abs_score_z=float(getattr(cfg, "min_abs_score_z", 0.0) or 0.0),
        hold_score_threshold=getattr(cfg, "hold_score_threshold", None),
        hold_buffer_k=int(getattr(cfg, "hold_buffer_k", 0) or 0),
        score_z_2d=score_z_grid,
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

    lev_val = max(1.0, float(getattr(cfg, "leverage_cap", 1.0) or 1.0))
    merged["rp_rank"] = rank_2d[t_codes, p_codes]
    w_flat = w_2d[t_codes, p_codes]
    merged["rp_target_weight"] = w_flat
    merged["rp_side"] = np.where(w_flat > 1e-12, 1, np.where(w_flat < -1e-12, -1, 0))
    merged["rp_leverage"] = lev_val
    merged["rp_liq_distance"] = liquidation_distance(
        lev_val, maintenance_margin=cfg.maintenance_margin, fee_buffer=cfg.fee_buffer
    )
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
        "rp_target_weight", "rp_leverage", "rp_kill_mode",
        "rp_rebalance", "rp_failclosed_halt",
        "rp_atr_pct", "rp_mom_24h", "rp_mom_72h", "rp_volume_ratio",
        "rp_ma_gap_96h", "rp_market_mom_24h", "rp_market_mom_72h", "rp_market_ma_gap_96h",
        "rp_market_atr_pct", "rp_liq_distance", "rp_exit_long", "rp_exit_short",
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
        "rebalance_minutes": int(getattr(cfg, "rebalance_minutes", reb * bar_minutes) or reb * bar_minutes),
        "basis": basis,
        "weighting": weighting,
        "ewma_lambda": lam,
        "horizon_mode": horizon_mode,
        "failclosed_policy": failclosed_policy,
        "failclosed_halted_bars": int(np.sum(halt_vec & eval_mask)),
        "rows": int(len(signals)),
        "dates": int(signals["date"].nunique()),
        "pairs": int(signals["pair"].nunique()),
        "avg_gross": float(signals.groupby("date")["rp_target_weight"].apply(lambda s: s.abs().sum()).mean() or 0.0) if not signals.empty else 0.0,
        "max_gross": float(signals.groupby("date")["rp_target_weight"].apply(lambda s: s.abs().sum()).max() or 0.0) if not signals.empty else 0.0,
        "max_abs_net": float(signals.groupby("date")["rp_target_weight"].sum().abs().max() or 0.0) if not signals.empty else 0.0,
        "max_abs_net_rebalance": max_abs_net_reb,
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

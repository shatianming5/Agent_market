"""Cross-sectional factor purification and exposure diagnostics.

The functions here are intentionally lightweight and dependency-free.  They
operate per timestamp and never inspect labels, so they can run inside mining
without creating a forward-return leakage path.
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist
import warnings
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PurifyConfig:
    mode: str = "off"
    winsor: str = "mad"
    standardize: str = "zscore"
    neutralize: str = "ridge"
    ridge_alpha: float = 1e-3
    cache_dir: str | None = None
    no_cache: bool = False
    panel_fingerprint: str = ""
    basis: str = "lean_k2"


def normalize_basis(basis: str | None) -> str:
    raw = str(basis or "lean_k2").strip().lower()
    if raw == "raw":
        return "raw"
    if raw in {"lean_k1", "k1"}:
        return "lean_k1"
    if raw in {"lean_k2", "k2"}:
        return "lean_k2"
    if raw in {"lean_k3", "k3"}:
        return "lean_k3"
    raise ValueError(f"unknown purification basis: {basis!r}")


@dataclass
class PurifyResult:
    raw: pd.Series
    clean: pd.Series
    neutralized: pd.Series
    selected: pd.Series
    exposure_frame: pd.DataFrame
    exposure_columns: List[str]
    diagnostics: Dict[str, float | int | str | List[str]]


def _safe_series(series: pd.Series, index: pd.Index) -> pd.Series:
    return pd.Series(series, index=index, dtype="float64").replace([np.inf, -np.inf], np.nan)


def _date_groups(panel: pd.DataFrame) -> pd.core.groupby.SeriesGroupBy:
    if "date" not in panel.columns:
        raise ValueError("purification requires a date column")
    return panel["date"]


def winsorize_cross_section(
    panel: pd.DataFrame,
    factor: pd.Series,
    method: str = "mad",
    *,
    mad_k: float = 5.0,
    quantile: float = 0.01,
) -> pd.Series:
    """Clip factor extremes within each timestamp cross-section."""
    mode = str(method or "none").lower()
    s = _safe_series(factor, panel.index)
    if mode == "none":
        return s
    group_sizes = panel.groupby(_date_groups(panel), sort=False).size()
    if group_sizes.empty or int(group_sizes.max()) < 3:
        return s

    dates = _date_groups(panel)
    work = pd.DataFrame({"date": dates, "x": s}, index=panel.index)
    grouped = work.groupby("date", sort=False)["x"]
    if mode == "mad":
        med = grouped.transform("median")
        mad = (work["x"] - med).abs().groupby(dates, sort=False).transform("median")
        width = float(mad_k) * 1.4826 * mad
        out = work["x"].clip(med - width, med + width).where(mad > 1e-12, work["x"])
    elif mode == "quantile":
        q = min(max(float(quantile), 0.0), 0.49)
        lo = grouped.transform(lambda x: x.quantile(q))
        hi = grouped.transform(lambda x: x.quantile(1.0 - q))
        out = work["x"].clip(lo, hi)
    elif mode == "iqr":
        q1 = grouped.transform(lambda x: x.quantile(0.25))
        q3 = grouped.transform(lambda x: x.quantile(0.75))
        iqr = q3 - q1
        out = work["x"].clip(q1 - 3.0 * iqr, q3 + 3.0 * iqr).where(iqr > 1e-12, work["x"])
    else:
        raise ValueError(f"unknown winsorization method: {method}")
    return _safe_series(out, panel.index)


def standardize_cross_section(
    panel: pd.DataFrame,
    factor: pd.Series,
    method: str = "zscore",
) -> pd.Series:
    """Normalize factor values within each timestamp cross-section."""
    mode = str(method or "none").lower()
    s = _safe_series(factor, panel.index)
    if mode == "none":
        return s
    work = pd.DataFrame({"date": _date_groups(panel), "x": s}, index=panel.index)

    if mode == "zscore":
        dates = work["date"]
        mean = work.groupby("date", sort=False)["x"].transform("mean")
        centered = work["x"] - mean
        std = np.sqrt((centered ** 2).groupby(dates, sort=False).transform("mean"))
        out = (work["x"] - mean) / (std + 1e-9)
        out = out.where(std > 1e-12, 0.0).where(work["x"].notna(), np.nan)
        return _safe_series(out, panel.index)

    if mode == "rank":
        rank = work.groupby("date", sort=False)["x"].rank(method="average", pct=True)
        return _safe_series(2.0 * rank - 1.0, panel.index)

    if mode == "rank_gaussianize":
        pct = work.groupby("date", sort=False)["x"].rank(method="average", pct=True)
        clipped = pct.clip(1e-4, 1.0 - 1e-4)
        nd = NormalDist()
        out = clipped.map(nd.inv_cdf)
        return standardize_cross_section(panel, out, "zscore")

    raise ValueError(f"unknown standardization method: {method}")


def _standardize_matrix(x: pd.DataFrame) -> pd.DataFrame:
    mean = x.mean(axis=0)
    std = x.std(axis=0, ddof=0)
    good = std > 1e-12
    if not good.any():
        return pd.DataFrame(index=x.index)
    return (x.loc[:, good.index[good]] - mean.loc[good]) / (std.loc[good] + 1e-9)


def _select_exposure_subset(x: pd.DataFrame, y: pd.Series, max_cols: int) -> pd.DataFrame:
    if x.empty or max_cols <= 0:
        return pd.DataFrame(index=x.index)
    if x.shape[1] <= max_cols:
        return x
    scores: Dict[str, float] = {}
    for col in x.columns:
        xv = x[col]
        mask = xv.notna() & y.notna()
        if mask.sum() < 3 or xv.loc[mask].std(ddof=0) <= 1e-12:
            scores[col] = 0.0
            continue
        scores[col] = abs(float(xv.loc[mask].corr(y.loc[mask])))
    keep = [col for col, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:max_cols]]
    return x[keep]


def _sample_group_items(panel: pd.DataFrame, max_groups: int = 128) -> List[Tuple[object, np.ndarray]]:
    items = [(k, np.asarray(v, dtype=int)) for k, v in panel.groupby(_date_groups(panel), sort=False).groups.items()]
    if len(items) <= max_groups:
        return items
    take = np.linspace(0, len(items) - 1, int(max_groups), dtype=int)
    return [items[int(i)] for i in take]


def exposure_r2_by_date(
    panel: pd.DataFrame,
    factor: pd.Series,
    exposures: pd.DataFrame,
    exposure_cols: Sequence[str],
    *,
    ridge_alpha: float = 1e-3,
) -> float:
    if not exposure_cols:
        return 0.0
    group_sizes = panel.groupby(_date_groups(panel), sort=False).size()
    if group_sizes.empty or int(group_sizes.max()) < 4:
        return 0.0
    y_all = _safe_series(factor, panel.index)
    values: List[float] = []
    for _, idx in _sample_group_items(panel, max_groups=128):
        idx = pd.Index(idx)
        y = y_all.loc[idx]
        x = exposures.loc[idx, list(exposure_cols)]
        valid = y.notna() & np.isfinite(y)
        valid &= x.notna().sum(axis=1) > 0
        if valid.sum() < 4 or y.loc[valid].std(ddof=0) <= 1e-12:
            continue
        yv = y.loc[valid].astype("float64")
        xv = x.loc[valid].astype("float64").loc[:, lambda d: d.notna().sum(axis=0) >= 3]
        if xv.empty:
            continue
        xv = _standardize_matrix(xv.fillna(xv.median(axis=0)))
        xv = _select_exposure_subset(xv, yv, max_cols=max(1, int(valid.sum()) - 2))
        if xv.empty:
            continue
        y0 = yv - yv.mean()
        xmat = xv.to_numpy(dtype=float)
        yvec = y0.to_numpy(dtype=float)
        try:
            xtx = xmat.T @ xmat
            beta = np.linalg.solve(xtx + max(float(ridge_alpha), 1e-9) * np.eye(xtx.shape[0]), xmat.T @ yvec)
            pred = xmat @ beta
        except np.linalg.LinAlgError:
            continue
        denom = float(np.sum((yvec - yvec.mean()) ** 2))
        if denom <= 1e-12:
            continue
        r2 = 1.0 - float(np.sum((yvec - pred) ** 2)) / denom
        values.append(max(0.0, min(1.0, r2)))
    return float(np.mean(values)) if values else 0.0


def max_abs_exposure_corr(
    panel: pd.DataFrame,
    factor: pd.Series,
    exposures: pd.DataFrame,
    exposure_cols: Sequence[str],
    *,
    max_groups: int = 128,
) -> float:
    if not exposure_cols:
        return 0.0
    group_sizes = panel.groupby(_date_groups(panel), sort=False).size()
    if group_sizes.empty or int(group_sizes.max()) < 3:
        return 0.0
    y_all = _safe_series(factor, panel.index)
    by_col: Dict[str, List[float]] = {c: [] for c in exposure_cols}
    for _, idx in _sample_group_items(panel, max_groups=max_groups):
        idx = pd.Index(idx)
        y = y_all.loc[idx]
        if y.notna().sum() < 3 or y.std(ddof=0) <= 1e-12:
            continue
        for col in exposure_cols:
            x = exposures.loc[idx, col]
            mask = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
            if mask.sum() < 3 or x.loc[mask].std(ddof=0) <= 1e-12:
                continue
            corr = y.loc[mask].corr(x.loc[mask])
            if np.isfinite(corr):
                by_col[col].append(abs(float(corr)))
    means = [float(np.mean(vals)) for vals in by_col.values() if vals]
    return float(max(means)) if means else 0.0


def residual_exposure_r2(panel: pd.DataFrame, clean: pd.Series, residual: pd.Series) -> float:
    """Fast global R2 implied by neutralization residuals."""
    y = _safe_series(clean, panel.index)
    r = _safe_series(residual, panel.index)
    mean = y.groupby(_date_groups(panel), sort=False).transform("mean")
    y0 = y - mean
    mask = y0.notna() & r.notna() & np.isfinite(y0) & np.isfinite(r)
    if int(mask.sum()) < 10:
        return 0.0
    denom = float(np.sum(np.square(y0.loc[mask].to_numpy(dtype=float))))
    if denom <= 1e-12:
        return 0.0
    resid_ss = float(np.sum(np.square(r.loc[mask].to_numpy(dtype=float))))
    return float(max(0.0, min(1.0, 1.0 - resid_ss / denom)))


def _row_median_2d(x: np.ndarray) -> np.ndarray:
    srt = np.sort(x, axis=-1)
    cnt = np.sum(~np.isnan(x), axis=-1, keepdims=True)
    lo = np.take_along_axis(srt, np.maximum((cnt - 1) // 2, 0), axis=-1)
    hi = np.take_along_axis(srt, np.maximum(cnt // 2, 0), axis=-1)
    return np.where(cnt > 0, (lo + hi) / 2.0, np.nan)


def _mad_winsor_zscore_2d(scores_2d: np.ndarray, *, winsor_k: float = 5.0) -> np.ndarray:
    x = np.asarray(scores_2d, dtype=np.float64)
    if float(winsor_k) > 0.0:
        with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            med = _row_median_2d(x)
            mad = _row_median_2d(np.abs(x - med))
            width = float(winsor_k) * 1.4826 * mad
            xc = np.where(mad > 1e-12, np.clip(x, med - width, med + width), x)
    else:
        xc = x
    ok = np.isfinite(xc)
    cnt = np.maximum(ok.sum(axis=-1, keepdims=True), 1)
    xc0 = np.where(ok, xc, 0.0)
    mu = xc0.sum(axis=-1, keepdims=True) / cnt
    diff = np.where(ok, xc - mu, 0.0)
    sd = np.sqrt((diff * diff).sum(axis=-1, keepdims=True) / cnt)
    z = np.where(sd > 1e-12, diff / (sd + 1e-9), 0.0)
    return np.where(np.isfinite(x), z, np.nan)


def build_lean_exposures(
    close: np.ndarray,
    pairs: Sequence[str],
    rv_72: np.ndarray | None = None,
    *,
    active_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build causal 72-bar (min_periods=24) BTC beta and rv_72 standardized (T, N, 1/2) exposures."""
    px = np.asarray(close, dtype=np.float64)
    if px.ndim != 2:
        raise ValueError(f"close must be 2D (T, N), got shape {px.shape}")
    t_cnt, n_cnt = px.shape
    pair_list = [str(p) for p in pairs]
    if len(pair_list) != n_cnt:
        raise ValueError(f"pairs length {len(pair_list)} != close columns {n_cnt}")
    mask = np.asarray(active_mask, dtype=bool) if active_mask is not None else np.isfinite(px)

    ret1 = np.full_like(px, np.nan)
    if t_cnt > 1:
        prev = px[:-1]
        cur = px[1:]
        valid_r = np.isfinite(prev) & np.isfinite(cur) & (prev > 1e-12)
        ret1[1:] = np.where(valid_r, cur / np.maximum(prev, 1e-12) - 1.0, np.nan)

    btc_idx: int | None = None
    for idx, p in enumerate(pair_list):
        base = p.split(":", 1)[0].strip().upper()
        if base == "BTC/USDT":
            btc_idx = idx
            break
    if btc_idx is not None:
        r_btc = ret1[:, btc_idx]
    else:
        with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            r_btc = np.nanmean(ret1, axis=1)

    s_btc = pd.Series(r_btc)
    v_btc = s_btc.rolling(72, min_periods=24).var(ddof=0).to_numpy(dtype=np.float64)
    beta = np.full_like(px, np.nan)
    for j in range(n_cnt):
        cov_j = pd.Series(ret1[:, j]).rolling(72, min_periods=24).cov(s_btc, ddof=0).to_numpy(dtype=np.float64)
        fallback_val = 1.0 if (btc_idx is not None and j == btc_idx) else 0.0
        b_j = np.where(np.isfinite(v_btc) & (v_btc > 1e-14) & np.isfinite(cov_j), cov_j / (v_btc + 1e-14), fallback_val)
        beta[:, j] = np.where(np.isfinite(px[:, j]) & np.isfinite(b_j), b_j, np.nan)

    if rv_72 is None:
        rv_arr = np.full_like(px, np.nan)
        for j in range(n_cnt):
            rv_j = pd.Series(ret1[:, j]).rolling(72, min_periods=24).std(ddof=0).to_numpy(dtype=np.float64)
            rv_arr[:, j] = np.where(np.isfinite(px[:, j]) & np.isfinite(rv_j), rv_j, np.nan)
    else:
        rv_arr = np.asarray(rv_72, dtype=np.float64)

    def _std_masked(arr: np.ndarray) -> np.ndarray:
        a = np.where(mask & np.isfinite(arr), arr, np.nan)
        with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = np.nanmean(a, axis=1, keepdims=True)
            sd = np.nanstd(a, axis=1, keepdims=True)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        sd = np.where(np.isfinite(sd), sd, 0.0)
        std = np.where(np.isfinite(a) & (sd > 1e-12), (a - mu) / (sd + 1e-9), 0.0)
        return std[:, :, None]

    beta1_std = _std_masked(beta)
    rv_std = _std_masked(rv_arr)
    return beta1_std, np.concatenate([beta1_std, rv_std], axis=2)


def neutralize_xs(
    scores_2d: np.ndarray,
    exposures_3d: np.ndarray | None = None,
    *,
    basis: str = "lean_k2",
    ridge_alpha: float = 1e-3,
    active_mask: np.ndarray | None = None,
    winsor_k: float = 5.0,
) -> np.ndarray:
    """Purify 2D (T, N) factor scores via MAD winsor + XS z-score + per-bar demean + ridge neutralization."""
    basis_norm = normalize_basis(basis)
    x = np.asarray(scores_2d, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"scores_2d must be 2D (T, N), got shape {x.shape}")
    mask = np.isfinite(x) if active_mask is None else (np.asarray(active_mask, dtype=bool) & np.isfinite(x))
    x_masked = np.where(mask, x, np.nan)
    if basis_norm == "raw":
        return x_masked

    clean = _mad_winsor_zscore_2d(x_masked, winsor_k=winsor_k)
    valid = np.isfinite(clean)
    cnt = np.maximum(valid.sum(axis=1, keepdims=True), 1)
    y_mean = np.sum(np.where(valid, clean, 0.0), axis=1, keepdims=True) / cnt
    y0 = np.where(valid, clean - y_mean, 0.0)
    if basis_norm == "lean_k1":
        return np.where(valid, y0, np.nan)

    if exposures_3d is None:
        raise ValueError(f"exposures_3d is required for basis={basis_norm!r}")
    exp = np.asarray(exposures_3d, dtype=np.float64)
    if exp.ndim == 2:
        exp = exp[:, :, None]
    if exp.ndim != 3 or exp.shape[:2] != x.shape:
        raise ValueError(f"exposures_3d shape {exp.shape} incompatible with scores_2d shape {x.shape}")
    if basis_norm == "lean_k2":
        if exp.shape[2] < 1:
            raise ValueError("lean_k2 requires at least 1 exposure column")
        x_use = exp[:, :, :1]
    else:  # "lean_k3"
        if exp.shape[2] < 2:
            raise ValueError("lean_k3 requires at least 2 exposure columns")
        x_use = exp[:, :, :2]

    k_cols = x_use.shape[2]
    if k_cols == 0:
        return np.where(valid, y0, np.nan)

    alpha = max(float(ridge_alpha), 1e-9)
    eye = alpha * np.eye(k_cols, dtype=np.float64)[None, :, :]
    cnt_t = np.maximum(valid.sum(axis=1, keepdims=True), 1)[:, :, None]
    xe_raw = np.where(valid[:, :, None] & np.isfinite(x_use), x_use, 0.0)
    xe_mean = np.sum(xe_raw, axis=1, keepdims=True) / cnt_t
    xe = np.where(valid[:, :, None], xe_raw - xe_mean, 0.0)
    xtx = np.einsum("tnk,tnl->tkl", xe, xe) + eye
    xty = np.einsum("tn,tnk->tk", y0, xe)
    try:
        beta = np.linalg.solve(xtx, xty[..., None])[..., 0]
    except np.linalg.LinAlgError:
        beta = np.einsum("tkl,tl->tk", np.linalg.pinv(xtx), xty)
    out = y0 - np.einsum("tk,tnk->tn", beta, xe)
    return np.where(valid, out, np.nan)


def apply_purification(
    panel: pd.DataFrame,
    raw_factor: pd.Series,
    cfg: PurifyConfig,
) -> PurifyResult:
    raw = _safe_series(raw_factor, panel.index)
    mode = str(cfg.mode or "off").lower()
    basis_norm = normalize_basis(getattr(cfg, "basis", "lean_k2"))
    if mode == "off":
        return PurifyResult(
            raw=raw,
            clean=raw,
            neutralized=raw,
            selected=raw,
            exposure_frame=pd.DataFrame(index=panel.index),
            exposure_columns=[],
            diagnostics={
                "purify_mode": "off",
                "purify_basis": basis_norm,
                "purify_basis_requested": basis_norm,
                "purify_degraded": False,
                "purify_fallback_reason": "",
                "purify_winsor": cfg.winsor,
                "purify_standardize": cfg.standardize,
                "purify_neutralize": cfg.neutralize,
                "exposure_count": 0,
                "exposure_r2": 0.0,
                "max_exposure_corr": 0.0,
            },
        )

    effective_basis = basis_norm
    fallback_reason = ""
    if basis_norm == "raw":
        clean = raw
        neutralized = raw
        exposure_frame = pd.DataFrame(index=panel.index)
        exposure_cols: List[str] = []
    elif basis_norm == "lean_k1":
        if {"date", "__pair__"}.issubset(panel.columns) and panel["__pair__"].nunique() >= 3:
            date_codes, _ = pd.factorize(panel["date"], sort=True)
            pair_codes, _ = pd.factorize(panel["__pair__"], sort=True)
            t_count, p_count = int(date_codes.max()) + 1, int(pair_codes.max()) + 1
            raw_grid = np.full((t_count, p_count), np.nan, dtype=np.float64)
            exists_grid = np.zeros((t_count, p_count), dtype=bool)
            raw_grid[date_codes, pair_codes] = raw.to_numpy(dtype=np.float64)
            exists_grid[date_codes, pair_codes] = True
            clean_grid = neutralize_xs(raw_grid, basis="lean_k1", active_mask=exists_grid)
            clean = _safe_series(pd.Series(clean_grid[date_codes, pair_codes], index=panel.index), panel.index)
        else:
            reasons: List[str] = []
            if not {"date", "__pair__"}.issubset(panel.columns):
                reasons.append("missing_date_or_pair")
            elif panel["__pair__"].nunique() < 3:
                reasons.append("lt_3_pairs")
            fallback_reason = ",".join(reasons) or "fallback"
            effective_basis = f"degraded_cross_section:{fallback_reason}"
            clean = winsorize_cross_section(panel, raw, cfg.winsor)
            clean = standardize_cross_section(panel, clean, cfg.standardize)
        neutralized = clean
        exposure_frame = pd.DataFrame(index=panel.index)
        exposure_cols = []
    elif {"date", "__pair__", "close"}.issubset(panel.columns) and panel["__pair__"].nunique() >= 3:
        date_codes, _ = pd.factorize(panel["date"], sort=True)
        pair_codes, pair_uniques = pd.factorize(panel["__pair__"], sort=True)
        t_count, p_count = int(date_codes.max()) + 1, int(pair_codes.max()) + 1
        raw_grid = np.full((t_count, p_count), np.nan, dtype=np.float64)
        close_grid = np.full((t_count, p_count), np.nan, dtype=np.float64)
        exists_grid = np.zeros((t_count, p_count), dtype=bool)
        raw_grid[date_codes, pair_codes] = raw.to_numpy(dtype=np.float64)
        close_grid[date_codes, pair_codes] = pd.to_numeric(panel["close"], errors="coerce").to_numpy(dtype=np.float64)
        exists_grid[date_codes, pair_codes] = True
        rv_grid = None
        if "rv_72" in panel.columns:
            rv_grid = np.full((t_count, p_count), np.nan, dtype=np.float64)
            rv_grid[date_codes, pair_codes] = pd.to_numeric(panel["rv_72"], errors="coerce").to_numpy(dtype=np.float64)
        beta1_std, lean2_std = build_lean_exposures(
            close_grid, [str(p) for p in pair_uniques], rv_grid, active_mask=exists_grid
        )
        clean_grid = neutralize_xs(raw_grid, basis="lean_k1", active_mask=exists_grid)
        exp_3d = beta1_std if basis_norm == "lean_k2" else lean2_std
        neut_grid = neutralize_xs(
            raw_grid, exp_3d, basis=basis_norm, ridge_alpha=cfg.ridge_alpha, active_mask=exists_grid
        )
        clean = _safe_series(pd.Series(clean_grid[date_codes, pair_codes], index=panel.index), panel.index)
        neutralized = _safe_series(pd.Series(neut_grid[date_codes, pair_codes], index=panel.index), panel.index)
        exposure_cols = ["beta_btc_72"] if basis_norm == "lean_k2" else ["beta_btc_72", "rv_72"]
        exposure_frame = pd.DataFrame(
            {c: exp_3d[date_codes, pair_codes, idx] for idx, c in enumerate(exposure_cols)},
            index=panel.index,
        )
    else:
        reasons = []
        if "close" not in panel.columns:
            reasons.append("missing_close")
        if not {"date", "__pair__"}.issubset(panel.columns):
            reasons.append("missing_date_or_pair")
        elif panel["__pair__"].nunique() < 3:
            reasons.append("lt_3_pairs")
        fallback_reason = ",".join(reasons) or "fallback"
        effective_basis = f"degraded_cross_section:{fallback_reason}"
        clean = winsorize_cross_section(panel, raw, cfg.winsor)
        clean = standardize_cross_section(panel, clean, cfg.standardize)
        neutralized = clean
        exposure_frame = pd.DataFrame(index=panel.index)
        exposure_cols = []

    selected = clean if mode == "clean" else (neutralized if mode in {"neutralized", "blend"} else raw)
    target_for_corr = neutralized if mode in {"neutralized", "blend"} else clean
    diagnostics: Dict[str, float | int | str | List[str]] = {
        "purify_mode": mode,
        "purify_basis": effective_basis,
        "purify_basis_requested": basis_norm,
        "purify_degraded": bool(fallback_reason),
        "purify_fallback_reason": fallback_reason,
        "purify_winsor": cfg.winsor,
        "purify_standardize": cfg.standardize,
        "purify_neutralize": cfg.neutralize,
        "exposure_count": int(len(exposure_cols)),
        "exposure_r2": residual_exposure_r2(panel, clean, neutralized),
        "max_exposure_corr": max_abs_exposure_corr(panel, target_for_corr, exposure_frame, exposure_cols)
        if exposure_cols else 0.0,
    }
    return PurifyResult(
        raw=raw,
        clean=clean,
        neutralized=neutralized,
        selected=selected,
        exposure_frame=exposure_frame,
        exposure_columns=exposure_cols,
        diagnostics=diagnostics,
    )

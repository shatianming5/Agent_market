"""Pair indexing, purification config/metrics, pure-residual gates and per-pair IC helpers.

Split out of mining.py; mining re-exports every name here.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from agent_market.freqai.expression_engine import safe_eval_expression

from . import fitness as F
from . import tensor_factor
from .cache import CACHE_VERSION, get_cache, panel_fingerprint, stable_hash
from .mining_state import CandidateRecord, MiningConfig, _record_rejection
from .purification import PurifyConfig, normalize_basis, parse_exposure_groups
from .timeframes import lane_manifest, normalize_lane, parse_label_horizons


_PAIR_INDEXERS_ATTR = "factor_lab_pair_indexers"


def _pair_indexers_in_big(big: pd.DataFrame) -> List[Tuple[str, slice | np.ndarray]]:
    cached = big.attrs.get(_PAIR_INDEXERS_ATTR)
    if isinstance(cached, dict) and int(cached.get("length", -1)) == len(big):
        indexers = cached.get("indexers")
        if isinstance(indexers, list):
            return indexers

    pair_values = big["__pair__"].to_numpy()
    if len(pair_values) == 0:
        big.attrs[_PAIR_INDEXERS_ATTR] = {"length": 0, "indexers": []}
        return []

    boundaries = np.flatnonzero(pair_values[1:] != pair_values[:-1]) + 1
    starts = np.r_[0, boundaries]
    stops = np.r_[boundaries, len(pair_values)]

    seen: set[str] = set()
    indexers: List[Tuple[str, slice | np.ndarray]] = []
    contiguous = True
    for start, stop in zip(starts, stops):
        pair = str(pair_values[int(start)])
        if pair in seen:
            contiguous = False
            break
        seen.add(pair)
        indexers.append((pair, slice(int(start), int(stop))))

    if not contiguous:
        indexers = [
            (str(pair), np.asarray(idx, dtype=np.int64))
            for pair, idx in big.groupby("__pair__", sort=False).indices.items()
        ]

    big.attrs[_PAIR_INDEXERS_ATTR] = {"length": len(big), "indexers": indexers}
    return indexers


def _iter_pair_frames(big: pd.DataFrame):
    for pair, indexer in _pair_indexers_in_big(big):
        yield pair, indexer, big.iloc[indexer]


def _pairs_in_big(big: pd.DataFrame) -> List[str]:
    return [pair for pair, _ in _pair_indexers_in_big(big)]


def _is_composite_eval_mode(cfg: MiningConfig) -> bool:
    return str(cfg.eval_mode or "legacy").lower() in {"composite", "portfolio"}


def _alpha_objective(cfg: MiningConfig) -> str:
    mode = str(getattr(cfg, "alpha_objective", "blend") or "blend").strip().lower()
    return mode if mode in {"blend", "pure_residual"} else "blend"


def _pure_residual_enabled(cfg: MiningConfig) -> bool:
    return _alpha_objective(cfg) == "pure_residual"


def _pure_residual_gates(cfg: MiningConfig) -> Dict[str, float | int]:
    return {
        "min_abs_neutralized_ic": float(cfg.pure_residual_ic_gate),
        "min_sign_agree": int(cfg.pure_residual_sign_gate),
        "min_residual_ic_ratio": float(cfg.pure_residual_ratio_gate),
        "max_exposure_r2": float(cfg.pure_residual_exposure_r2_gate),
        "max_exposure_corr": float(cfg.pure_residual_max_exposure_corr_gate),
    }


def _effective_purify_mode(cfg: MiningConfig) -> str:
    if _pure_residual_enabled(cfg):
        return "neutralized"
    return str(cfg.purify_mode or "off").lower()


def _purify_config(cfg: MiningConfig) -> PurifyConfig:
    return PurifyConfig(
        mode=_effective_purify_mode(cfg),
        winsor=str(cfg.purify_winsor or "mad").lower(),
        standardize=str(cfg.purify_standardize or "zscore").lower(),
        neutralize=str(cfg.purify_neutralize or "ridge").lower(),
        exposures=parse_exposure_groups(cfg.purify_exposures),
        ridge_alpha=float(cfg.purify_ridge_alpha),
        cache_dir=str(cfg.cache_dir) if getattr(cfg, "cache_dir", None) else None,
        no_cache=bool(getattr(cfg, "no_cache", False)),
        basis=normalize_basis(getattr(cfg, "purify_basis", "lean_k2")),
    )


def _purification_enabled(cfg: MiningConfig) -> bool:
    return _effective_purify_mode(cfg) != "off"


def _cache_enabled(cfg: MiningConfig) -> bool:
    return bool(getattr(cfg, "cache_dir", None)) and not bool(getattr(cfg, "no_cache", False))


def _cache_for_cfg(cfg: MiningConfig):
    return get_cache(getattr(cfg, "cache_dir", None), no_cache=not _cache_enabled(cfg))


def _purify_config_for_panel(big: pd.DataFrame, cfg: MiningConfig) -> PurifyConfig:
    base = _purify_config(cfg)
    return PurifyConfig(
        mode=base.mode,
        winsor=base.winsor,
        standardize=base.standardize,
        neutralize=base.neutralize,
        exposures=base.exposures,
        ridge_alpha=base.ridge_alpha,
        cache_dir=base.cache_dir,
        no_cache=base.no_cache,
        panel_fingerprint=panel_fingerprint(big),
        basis=base.basis,
    )


def _purify_payload(pcfg: PurifyConfig) -> Dict[str, Any]:
    return {
        "mode": pcfg.mode,
        "basis": normalize_basis(getattr(pcfg, "basis", "lean_k2")),
        "winsor": pcfg.winsor,
        "standardize": pcfg.standardize,
        "neutralize": pcfg.neutralize,
        "exposures": list(pcfg.exposures),
        "ridge_alpha": float(pcfg.ridge_alpha),
    }


def _eval_payload(big: pd.DataFrame, expr: str, cfg: MiningConfig) -> Dict[str, Any]:
    return {
        "kind": "factor_eval",
        "cache_version": CACHE_VERSION,
        "panel": panel_fingerprint(big),
        "expression": stable_hash({"expr": str(expr)}),
        "evaluation_lane": str(cfg.evaluation_lane),
        "label_horizons": list(_effective_label_horizons(cfg)),
        "embargo_bars": int(cfg.embargo_bars or 0),
        "eval_mode": "composite" if _is_composite_eval_mode(cfg) else "legacy",
        "train": list(cfg.train),
        "oos": list(cfg.oos),
        "train3": list(cfg.train3),
        "val3": list(cfg.val3),
        "val_windows": [list(w) for w in cfg.val_windows],
        "ic_gate": float(cfg.ic_gate),
        "sign_gate": int(cfg.sign_gate),
        "xs_weight": float(cfg.xs_weight),
        "turnover_weight": float(cfg.turnover_weight),
        "stability_mode": str(cfg.stability_mode),
        "fee_rate": float(cfg.fee_rate),
        "slippage": float(cfg.slippage),
        "purify": _purify_payload(_purify_config_for_panel(big, cfg)),
        "nw_maxlags": int(getattr(cfg, "nw_maxlags", 12) or 12),
        "alpha_objective": _alpha_objective(cfg),
        "pure_residual_gates": _pure_residual_gates(cfg) if _pure_residual_enabled(cfg) else None,
    }


def _effective_lane(cfg: MiningConfig):
    return normalize_lane(getattr(cfg, "evaluation_lane", "") or "auto", timeframe=cfg.timeframe)


def _effective_label_horizons(cfg: MiningConfig) -> tuple[int, ...]:
    lane = _effective_lane(cfg)
    return parse_label_horizons(getattr(cfg, "label_horizons", ()), default=lane.label_horizons)


def _effective_embargo_bars(cfg: MiningConfig) -> int:
    lane = _effective_lane(cfg)
    raw = int(getattr(cfg, "embargo_bars", 0) or 0)
    return raw if raw > 0 else int(lane.embargo_bars)


def mining_lane_manifest(cfg: MiningConfig) -> dict[str, Any]:
    horizons = _effective_label_horizons(cfg)
    fee_bps = float(cfg.fee_rate) * 10_000.0
    slippage_bps = float(cfg.slippage) * 10_000.0
    quality = str(getattr(cfg, "micro_data_quality", "") or "unknown")
    if _effective_lane(cfg).lane in {"1m_micro", "5m_micro"} and quality == "unknown":
        quality = "ohlcv_only"
    return lane_manifest(
        lane=_effective_lane(cfg).lane,
        timeframe=cfg.timeframe,
        data_venue=str(getattr(cfg, "data_venue", "kucoin") or "kucoin"),
        label_horizons=horizons,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        embargo_bars=_effective_embargo_bars(cfg),
        micro_data_quality=quality,
    )


def _effective_purify_sign_gate(big: pd.DataFrame, cfg: MiningConfig) -> int:
    return min(int(cfg.sign_gate), max(1, int(big["__pair__"].nunique())))


def _eval_factor_by_pair(big: pd.DataFrame, expr: str) -> pd.Series:
    """Evaluate an expression per pair to preserve rolling-window causality."""
    if tensor_factor.is_tensor(expr):  # (T, N) factor: evaluated once on the whole panel
        return tensor_factor.factor_values(big, expr)
    out = pd.Series(np.nan, index=big.index, dtype="float64")
    for _, indexer, sub in _iter_pair_frames(big):
        if sub.empty:
            continue
        values = safe_eval_expression(expr, sub)
        out.iloc[indexer] = np.asarray(values, dtype=np.float64)
    return out.replace([np.inf, -np.inf], np.nan)


def _legacy_metrics_for_series(
    big: pd.DataFrame,
    factor: pd.Series,
    cfg: MiningConfig,
    return_oos_series: bool = False,
) -> Dict:
    ics_tr, ics_oo = [], []
    oos_chunks: List[np.ndarray] = []
    series = pd.Series(factor, index=big.index, dtype="float64").replace([np.inf, -np.inf], np.nan)
    for _, _, sub in _iter_pair_frames(big):
        s_pair = series.loc[sub.index]
        m_tr = ((sub["date"] >= pd.Timestamp(cfg.train[0], tz="UTC"))
                & (sub["date"] < pd.Timestamp(cfg.train[1], tz="UTC")))
        m_oo = ((sub["date"] >= pd.Timestamp(cfg.oos[0], tz="UTC"))
                & (sub["date"] < pd.Timestamp(cfg.oos[1], tz="UTC")))
        ic_t = spearman(s_pair[m_tr.values], sub.loc[m_tr, "__fwd_ret__"])
        ic_o = spearman(s_pair[m_oo.values], sub.loc[m_oo, "__fwd_ret__"])
        if not np.isnan(ic_t): ics_tr.append(ic_t)
        if not np.isnan(ic_o): ics_oo.append(ic_o)
        if return_oos_series:
            oos_chunks.append(np.asarray(s_pair[m_oo.values], dtype=np.float64))
    if not ics_tr or not ics_oo:
        return {"status": "insufficient"}
    tr = float(np.mean(ics_tr)); oo = float(np.mean(ics_oo))
    sig = sum(1 for ic in ics_oo if ic * oo > 0)
    result = {
        "status": "ok",
        "train_ic": tr,
        "oos_ic": oo,
        "sign_agree": sig,
        "n_pairs": len(ics_oo),
        "combined": abs(oo) * sig / 10.0,
        "fitness": abs(oo) * sig / 10.0,
        "passes": abs(oo) >= cfg.ic_gate and sig >= cfg.sign_gate,
        "eval_mode": "legacy",
    }
    if return_oos_series and oos_chunks:
        result["oos_series"] = np.concatenate(oos_chunks)
    return result


def _merge_purification_metrics(
    selected: Dict,
    raw_metrics: Dict,
    clean_metrics: Dict,
    neutralized_metrics: Dict,
    diagnostics: Dict[str, Any],
    mode: str,
) -> Dict:
    out = dict(selected)
    raw_ic = float(raw_metrics.get("oos_ic", 0.0) or 0.0)
    clean_ic = float(clean_metrics.get("oos_ic", 0.0) or 0.0)
    neutralized_ic = float(neutralized_metrics.get("oos_ic", 0.0) or 0.0)
    out.update({
        "raw_ic": raw_ic,
        "clean_ic": clean_ic,
        "neutralized_ic": neutralized_ic,
        "residual_ic_ratio": float(abs(neutralized_ic) / (abs(clean_ic) + 1e-9)),
        "exposure_r2": float(diagnostics.get("exposure_r2", 0.0) or 0.0),
        "max_exposure_corr": float(diagnostics.get("max_exposure_corr", 0.0) or 0.0),
        "exposure_count": int(diagnostics.get("exposure_count", 0) or 0),
        "purify_mode": mode,
    })
    return out


def _blend_selected_metrics(
    raw_metrics: Dict,
    clean_metrics: Dict,
    neutralized_metrics: Dict,
    diagnostics: Dict[str, Any],
) -> Dict:
    selected = dict(neutralized_metrics if neutralized_metrics.get("status") == "ok" else clean_metrics)
    raw_ic = float(raw_metrics.get("oos_ic", 0.0) or 0.0)
    clean_ic = float(clean_metrics.get("oos_ic", 0.0) or 0.0)
    neutralized_ic = float(neutralized_metrics.get("oos_ic", 0.0) or 0.0)
    ratio = abs(neutralized_ic) / (abs(clean_ic) + 1e-9)
    sign_source = neutralized_ic if abs(neutralized_ic) > 1e-12 else clean_ic
    if abs(sign_source) <= 1e-12:
        sign_source = raw_ic
    sign = float(np.sign(sign_source) or 1.0)
    blend_abs = 0.10 * abs(raw_ic) + 0.45 * abs(clean_ic) + 0.45 * abs(neutralized_ic)
    collapse_penalty = max(0.0, min(1.0, ratio / 0.50))
    sign_agree = int(selected.get("sign_agree", 0) or 0)
    selected["oos_ic"] = float(sign * blend_abs)
    selected["combined"] = float(blend_abs * sign_agree / 10.0 * collapse_penalty)
    selected["fitness"] = selected["combined"]
    selected["raw_ic"] = raw_ic
    selected["clean_ic"] = clean_ic
    selected["neutralized_ic"] = neutralized_ic
    selected["residual_ic_ratio"] = float(ratio)
    selected["exposure_r2"] = float(diagnostics.get("exposure_r2", 0.0) or 0.0)
    selected["max_exposure_corr"] = float(diagnostics.get("max_exposure_corr", 0.0) or 0.0)
    selected["exposure_count"] = int(diagnostics.get("exposure_count", 0) or 0)
    selected["purify_mode"] = "blend"
    return selected


def _pure_residual_rejection_reasons(metrics: Dict[str, Any], cfg: MiningConfig) -> List[str]:
    if metrics.get("status") != "ok":
        return ["invalid_expr"]

    reasons: List[str] = []
    neutralized_ic = abs(float(metrics.get("neutralized_ic", metrics.get("oos_ic", 0.0)) or 0.0))
    sign_agree = int(metrics.get("sign_agree", 0) or 0)
    residual_ratio = float(metrics.get("residual_ic_ratio", 0.0) or 0.0)
    exposure_r2 = float(metrics.get("exposure_r2", 0.0) or 0.0)
    max_exposure_corr = float(metrics.get("max_exposure_corr", 0.0) or 0.0)

    if neutralized_ic < float(cfg.pure_residual_ic_gate):
        reasons.append("low_neutralized_ic")
    if sign_agree < int(cfg.pure_residual_sign_gate):
        reasons.append("sign_instability")
    if residual_ratio < float(cfg.pure_residual_ratio_gate):
        reasons.append("low_residual_ratio")
    if exposure_r2 > float(cfg.pure_residual_exposure_r2_gate):
        reasons.append("high_exposure_r2")
    if max_exposure_corr > float(cfg.pure_residual_max_exposure_corr_gate):
        reasons.append("high_exposure_r2")
    return reasons


def _apply_pure_residual_objective(metrics: Dict[str, Any], cfg: MiningConfig) -> Dict[str, Any]:
    out = dict(metrics)
    neutralized_ic = float(out.get("neutralized_ic", out.get("oos_ic", 0.0)) or 0.0)
    sign_agree = int(out.get("sign_agree", 0) or 0)
    n_pairs = max(1, int(out.get("n_pairs", 10) or 10))
    cost_mult = float(out.get("cost_mult", 1.0) or 1.0)
    residual_ratio = max(0.0, float(out.get("residual_ic_ratio", 0.0) or 0.0))
    exposure_r2 = max(0.0, min(1.0, float(out.get("exposure_r2", 0.0) or 0.0)))
    max_exposure_corr = max(0.0, min(1.0, float(out.get("max_exposure_corr", 0.0) or 0.0)))

    sign_agree_ratio = max(0.0, min(1.0, sign_agree / float(n_pairs)))
    residual_ratio_bonus = min(2.0, residual_ratio / max(float(cfg.pure_residual_ratio_gate), 1e-9))
    exposure_penalty = max(0.0, 1.0 - exposure_r2) * max(0.0, 1.0 - max_exposure_corr)
    score = abs(neutralized_ic) * sign_agree_ratio * cost_mult * residual_ratio_bonus * exposure_penalty

    out.update({
        "alpha_objective": "pure_residual",
        "objective_score": float(score),
        "oos_ic": neutralized_ic,
        "combined": float(score),
        "fitness": float(score),
        "pure_residual_gates": _pure_residual_gates(cfg),
    })
    reasons = _pure_residual_rejection_reasons(out, cfg)
    out["reject_reasons"] = reasons
    out["passes"] = out.get("status") == "ok" and not reasons and score > 0.0
    return out


def _candidate_pure_residual_rejection_reasons(cand: CandidateRecord, cfg: MiningConfig) -> List[str]:
    return _pure_residual_rejection_reasons({
        "status": "ok",
        "neutralized_ic": cand.neutralized_ic if cand.neutralized_ic else cand.oos_ic,
        "sign_agree": cand.sign_agree,
        "residual_ic_ratio": cand.residual_ic_ratio,
        "exposure_r2": cand.exposure_r2,
        "max_exposure_corr": cand.max_exposure_corr,
    }, cfg)


# ============================================================
# IC evaluation
# ============================================================

def spearman(x, y) -> float:
    mask = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 300: return float("nan")
    xa, ya = x[mask], y[mask]
    if xa.std() == 0 or ya.std() == 0: return float("nan")
    return float(xa.rank(method="average").corr(ya.rank(method="average")))


def _xs_rank_ic_series_wide(factor_wide: pd.DataFrame, fwd_wide: pd.DataFrame, *, min_pairs: int = 3) -> np.ndarray:
    if factor_wide.empty or fwd_wide.empty:
        return np.zeros(0, dtype=np.float64)
    f_al, y_al = factor_wide.align(fwd_wide, join="inner", axis=0)
    cols = f_al.columns.intersection(y_al.columns)
    if len(cols) < min_pairs:
        return np.zeros(0, dtype=np.float64)
    f_mat = f_al[cols].to_numpy(dtype=np.float64)
    y_mat = y_al[cols].to_numpy(dtype=np.float64)
    ics = np.full(f_mat.shape[0], np.nan, dtype=np.float64)
    for t in range(f_mat.shape[0]):
        fv = f_mat[t]
        yv = y_mat[t]
        m = np.isfinite(fv) & np.isfinite(yv)
        if int(m.sum()) < min_pairs:
            continue
        fa, ya = fv[m], yv[m]
        if float(np.std(fa)) <= 1e-12 or float(np.std(ya)) <= 1e-12:
            continue
        fr = pd.Series(fa).rank(method="average").to_numpy(dtype=np.float64)
        yr = pd.Series(ya).rank(method="average").to_numpy(dtype=np.float64)
        if float(np.std(fr)) <= 1e-12 or float(np.std(yr)) <= 1e-12:
            continue
        ics[t] = float(np.corrcoef(fr, yr)[0, 1])
    return ics


def _eval_composite_series(big: pd.DataFrame, factor: pd.Series, cfg: MiningConfig,
                           return_oos_series: bool) -> Dict:
    factor_wide_parts: Dict[str, pd.Series] = {}
    fwd_wide_parts: Dict[str, pd.Series] = {}
    train_wide_parts: Dict[str, pd.Series] = {}
    train_fwd_wide_parts: Dict[str, pd.Series] = {}
    ts_ics_per_pair_window: List[List[float]] = []
    train_ics: List[float] = []
    per_pair_val_ic: List[float] = []
    oos_chunks: List[np.ndarray] = []
    turnovers: List[float] = []

    series_all = pd.Series(factor, index=big.index, dtype="float64").replace([np.inf, -np.inf], np.nan)
    ts_train = pd.Timestamp(cfg.train3[0], tz="UTC")
    te_train = pd.Timestamp(cfg.train3[1], tz="UTC")
    ts_val   = pd.Timestamp(cfg.val3[0],   tz="UTC")
    te_val   = pd.Timestamp(cfg.val3[1],   tz="UTC")

    for pair, _, sub in _iter_pair_frames(big):
        if len(sub) < 500:
            continue
        s_arr = np.asarray(series_all.loc[sub.index], dtype=np.float64)
        fwd = np.asarray(sub["__fwd_ret__"].values, dtype=np.float64)
        dates = sub["date"].values
        m_tr = (sub["date"] >= ts_train) & (sub["date"] < te_train)
        m_val_full = (sub["date"] >= ts_val) & (sub["date"] < te_val)
        ic_train = F.timeseries_ic(s_arr[m_tr.values], fwd[m_tr.values])
        ic_val = F.timeseries_ic(s_arr[m_val_full.values], fwd[m_val_full.values])
        train_ics.append(ic_train)
        per_pair_val_ic.append(ic_val)
        per_win = F.ics_by_windows(s_arr, fwd, sub["date"], cfg.val_windows)
        ts_ics_per_pair_window.append(per_win)
        turnovers.append(F.turnover(s_arr[m_tr.values]))
        if m_tr.sum() > 0:
            ds_tr = pd.Series(dates[m_tr.values])
            train_wide_parts[pair] = pd.Series(s_arr[m_tr.values], index=ds_tr.values)
            train_fwd_wide_parts[pair] = pd.Series(fwd[m_tr.values], index=ds_tr.values)
        ds_val = pd.Series(dates[m_val_full.values])
        if m_val_full.sum() > 0:
            factor_wide_parts[pair] = pd.Series(s_arr[m_val_full.values],
                                                index=ds_val.values)
            fwd_wide_parts[pair] = pd.Series(fwd[m_val_full.values],
                                             index=ds_val.values)
        if return_oos_series:
            oos_chunks.append(s_arr[m_val_full.values])

    if not train_ics or not per_pair_val_ic:
        return {"status": "insufficient"}

    per_pair_mean_val_ic = [float(np.mean(w)) for w in ts_ics_per_pair_window]
    val_ic_mean = float(np.mean(per_pair_mean_val_ic))
    sign_agree = sum(1 for ic in per_pair_mean_val_ic if ic * val_ic_mean > 0)

    arr = np.asarray(ts_ics_per_pair_window, dtype=np.float64)
    per_window_cross_pair = [float(np.nanmean(arr[:, w])) for w in range(arr.shape[1])]

    xs_ic_series_tr = (
        _xs_rank_ic_series_wide(pd.DataFrame(train_wide_parts).sort_index(), pd.DataFrame(train_fwd_wide_parts).sort_index())
        if train_wide_parts else np.zeros(0, dtype=np.float64)
    )
    xs_ic_series_val = (
        _xs_rank_ic_series_wide(pd.DataFrame(factor_wide_parts).sort_index(), pd.DataFrame(fwd_wide_parts).sort_index())
        if factor_wide_parts else np.zeros(0, dtype=np.float64)
    )
    xs_ic_tr = float(np.nanmean(xs_ic_series_tr)) if np.isfinite(xs_ic_series_tr).any() else 0.0
    xs_ic = float(np.nanmean(xs_ic_series_val)) if np.isfinite(xs_ic_series_val).any() else 0.0
    nw_stats = F.xs_newey_west_tstat_segmented(
        [xs_ic_series_tr, xs_ic_series_val],
        maxlags=int(getattr(cfg, "nw_maxlags", 12) or 12),
    )

    turnover_mean = float(np.mean(turnovers)) if turnovers else 0.0
    fcfg = F.FitnessConfig(
        fee=cfg.fee_rate, slippage=cfg.slippage,
        turnover_weight=cfg.turnover_weight,
        stability_mode=cfg.stability_mode,
        xs_weight=cfg.xs_weight,
    )
    fit = F.composite_fitness(
        ts_ics=per_window_cross_pair, xs_ic=xs_ic,
        turnover_val=turnover_mean, sign_agree=sign_agree,
        n_pairs=len(per_pair_mean_val_ic),
        train_ic=float(np.mean(train_ics)),
        cfg=fcfg,
    )
    passes = (abs(fit["combined_ic"]) >= cfg.ic_gate
              and sign_agree >= cfg.sign_gate
              and fit["fitness"] > 0)
    result = {
        "status": "ok", "eval_mode": "composite",
        "train_ic": float(np.mean(train_ics)),
        "oos_ic": float(fit["combined_ic"]),
        "ts_agg": float(fit["ts_agg"]),
        "xs_ic": float(xs_ic),
        "xs_ic_train": float(xs_ic_tr),
        "xs_ic_val": float(xs_ic),
        "xs_nw_tstat": float(nw_stats["t_stat"]),
        "xs_nw_p_value": float(nw_stats["p_value"]),
        "turnover": turnover_mean,
        "cost_mult": fit["cost_mult"],
        "sign_agree": sign_agree,
        "n_pairs": len(per_pair_mean_val_ic),
        "combined": fit["fitness"],
        "fitness": fit["fitness"],
        "per_window_ic": per_window_cross_pair,
        "passes": passes,
    }
    if return_oos_series and oos_chunks:
        result["oos_series"] = np.concatenate(oos_chunks)
    return result


def _record_eval_rejection(
    summary: Dict[str, Any],
    loop_counts: Dict[str, int],
    metrics: Dict[str, Any],
    cfg: MiningConfig,
    *,
    expression: str,
) -> None:
    status = str(metrics.get("status") or "unknown")
    if status != "ok":
        _record_rejection(
            summary,
            loop_counts,
            f"status_{status}",
            expression=expression,
            detail=str(metrics.get("error", status)),
        )
        return
    reasons = list(metrics.get("reject_reasons") or [])
    if not reasons and _pure_residual_enabled(cfg):
        reasons = _pure_residual_rejection_reasons(metrics, cfg)
    if not reasons:
        if abs(float(metrics.get("oos_ic", 0.0) or 0.0)) < float(cfg.ic_gate):
            reasons.append("low_neutralized_ic" if _pure_residual_enabled(cfg) else "invalid_expr")
        if int(metrics.get("sign_agree", 0) or 0) < int(cfg.sign_gate):
            reasons.append("sign_instability")
    for reason in reasons or ["invalid_expr"]:
        _record_rejection(summary, loop_counts, reason, expression=expression)

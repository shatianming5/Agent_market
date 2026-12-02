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
from . import tensor_factor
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


def _xs_z(values: pd.Series, dates: pd.Series) -> pd.Series:
    s = pd.Series(values, index=values.index, dtype="float64").replace([np.inf, -np.inf], np.nan)
    date_key = pd.Series(pd.to_datetime(pd.Series(dates).to_numpy(), utc=True), index=s.index)
    mean = s.groupby(date_key, sort=False).transform("mean")
    sq_mean = s.pow(2).groupby(date_key, sort=False).transform("mean")
    std = np.sqrt((sq_mean - mean.pow(2)).clip(lower=0.0))
    z = (s - mean) / (std + 1e-9)
    return z.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def compute_ensemble_scores(
    feature_panel: pd.DataFrame,
    selected_factors: Sequence[SelectedFactor | Dict[str, Any]],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    panel = feature_panel.copy()
    if "__pair__" not in panel.columns:
        raise ValueError("feature_panel must include __pair__")
    panel["date"] = pd.to_datetime(panel["date"], utc=True)
    score = pd.Series(0.0, index=panel.index, dtype="float64")
    errors: List[Dict[str, str]] = []
    used = 0
    factors = [
        f if isinstance(f, SelectedFactor) else SelectedFactor(**{k: f[k] for k in SelectedFactor.__dataclass_fields__ if k in f})
        for f in selected_factors
    ]
    for factor in factors:
        try:
            raw = _eval_expression_by_pair(panel, factor.expression)
            directed = raw * float(factor.direction)
            score = score + _xs_z(directed, panel["date"]) * float(factor.weight)
            used += 1
        except Exception as exc:  # noqa: BLE001
            errors.append({"name": factor.name, "expression": factor.expression, "error": str(exc)[:240]})
    out = panel[["date", "__pair__"]].copy()
    out["rp_score"] = score.replace([np.inf, -np.inf], np.nan)
    out["rp_score_z"] = _xs_z(out["rp_score"], out["date"])
    return out, {"factor_count": len(factors), "used_factor_count": used, "errors": errors[:100]}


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


def _effective_top_k(valid_count: int, cfg: RiskConfig) -> int:
    if valid_count < 4:
        return 0
    k = int(cfg.top_k) if valid_count >= int(cfg.min_pairs_for_top_k) else int(cfg.low_pair_top_k)
    return max(1, min(k, valid_count // 2))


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
    tf = normalize_timeframe(getattr(cfg, "timeframe", "1h"))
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
    start_ts = _coerce_utc_timestamp(start)
    if start_ts is None:
        return start, {"enabled": False, "requested_start": str(start) if start else None}

    tf = normalize_timeframe(getattr(cfg, "timeframe", "1h"))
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


def build_rank_signals(
    score_frame: pd.DataFrame,
    venue_panel: pd.DataFrame,
    cfg: RiskConfig,
    *,
    trading_start: Optional[Any] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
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
        venue = add_risk_columns(venue_panel, timeframe=getattr(cfg, "timeframe", "1h"))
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
    trading_start_ts = _coerce_utc_timestamp(trading_start)
    trade_date_i = 0
    for _, group in merged.groupby("date", sort=True):
        group_date = pd.Timestamp(group["date"].iloc[0])
        if trading_start_ts is not None and group_date < trading_start_ts:
            continue
        date_i = trade_date_i
        trade_date_i += 1
        g = group.copy()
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
        is_rebalance = (date_i % rebalance_bars) == 0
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
        "timeframe": getattr(cfg, "timeframe", "1h"),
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

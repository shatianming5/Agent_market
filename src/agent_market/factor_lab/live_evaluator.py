"""Live in-memory causal feature enrichment and cross-sectional rank signal evaluation.

Shared by ``ELRankPortfolioLeverageStrategy`` (candle-by-candle Freqtrade live / dry-run)
and ``shadow_trading`` (zero-key dry-run shadow book & backtest reconciler) without ever
mutating raw 6-column OHLCV feather files on disk.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from agent_market import paths as repo_paths
from agent_market.freqai.features import apply_configured_features

from .coinglass_history import (
    CB_PREMIUM_FILE,
    CG_CB_PREMIUM_COLS,
    CG_COLS,
    CG_MTF4H_COLS,
    CG_PRO_COLS,
    _engineer_mtf4h,
    _engineer_same_tf,
    _sort_dedupe_utc,
    default_coinglass_dir,
)
from .consensus_overlay import (
    RiskBrakeDecision,
    apply_consensus_brake_to_signals,
    compute_macro_risk_brake,
)
from . import mining, tensor_factor
from .features import FUND_COLS
from .lsr_collector import LSR_COLS, _LSR_SOURCE_MAP
from .paths import EXPRESSIONS_FILE, FEATURE_FILE, FUNDING_DIR, USER_DATA, resolve_feature_file
from .rank_portfolio_models import (
    DEFAULT_TAG,
    RiskConfig,
    SelectedFactor,
    SelectionConfig,
    _normalize_pair,
    _parse_pair_list,
)
from .rank_portfolio_selection import _candidate_from_row, factor_direction, load_candidates, select_factor_records
from .rank_portfolio_signals import build_rank_signals, compute_ensemble_scores
from .timeframes import normalize_timeframe, timeframe_minutes

_LIVE_EXTRA_LSR_MAP: tuple[tuple[str, str], ...] = (
    ("long_profit_share", "lsr_long_profit_share"),
    ("whale_long_profit_share", "lsr_whale_long_profit_share"),
    ("whale_short_profit_share", "lsr_whale_short_profit_share"),
    ("oi_mcap_ratio", "lsr_oi_mcap_ratio"),
    ("whale_delta_4h", "lsr_whale_delta_4h"),
    # Average entry prices (price units, so only unit-free forms like close / entry carry signal). Live only:
    # the saved LSR history has no pre-holdout rows of them, so they stay out of _LSR_SOURCE_MAP / mining.
    ("long_avg_entry", "lsr_long_avg_entry"), ("short_avg_entry", "lsr_short_avg_entry"),
    ("whale_long_avg_entry", "lsr_whale_long_avg_entry"), ("whale_short_avg_entry", "lsr_whale_short_avg_entry"),
)
_ALL_LIVE_LSR_COLS: tuple[str, ...] = (
    *LSR_COLS,
    *(dst for _, dst in _LIVE_EXTRA_LSR_MAP),
)

# Strictly pre-holdout / OOS causal IC keys; never read *_rt3_* or *real_test* or *holdout*.
_CAUSAL_IC_KEYS: tuple[str, ...] = (
    "neutralized_ic",
    "oos_ic",
    "val3_ic",
    "ic",
    "train3_ic",
    "train_ic",
)


_FEATURE_CFG_CACHE: Dict[str, Dict[str, Any]] = {}


def _resolve_readable_path(raw: str | Path) -> Path:
    p = repo_paths.resolve_repo_path(str(raw))
    if not p.exists() and not Path(raw).is_absolute():
        fallback = (repo_paths.REPO_ROOT / str(raw)).resolve()
        if fallback.exists():
            return fallback
    return p


def _finite_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def _extract_causal_ic(row: Mapping[str, Any]) -> Optional[float]:
    for key in _CAUSAL_IC_KEYS:
        val = _finite_float(row.get(key))
        if val is not None and abs(val) > 1e-12:
            return val
    for key in _CAUSAL_IC_KEYS:
        val = _finite_float(row.get(key))
        if val is not None:
            return val
    return None


def _selected_from_explicit_rows(rows: Sequence[Mapping[str, Any]], max_factors: int) -> List[SelectedFactor]:
    kept: List[SelectedFactor] = []
    for idx, row in enumerate(rows[: max(1, int(max_factors))], start=1):
        expr = tensor_factor.factor_expression(row)  # expression / formula / tensor record
        if not expr:
            continue
        ic = _extract_causal_ic(row) or 0.0
        raw_dir = _finite_float(row.get("direction"))
        # no explicit direction: the rule rank-export and the mine gate use, with the causal IC for other rows
        direction = (float(np.sign(raw_dir)) if (raw_dir is not None and raw_dir != 0.0)
                     else factor_direction(_candidate_from_row({**row, "neutralized_ic": ic})))
        weight = abs(_finite_float(row.get("weight")) or abs(ic) or 1.0)
        kept.append(
            SelectedFactor(
                name=str(row.get("name") or f"live_f{idx:03d}"),
                expression=expr,
                direction=direction,
                weight=weight,
                ensemble_score=float(_finite_float(row.get("ensemble_score")) or abs(ic) or weight),
                neutralized_ic=float(_finite_float(row.get("neutralized_ic")) or ic),
                oos_ic=float(_finite_float(row.get("oos_ic")) or ic),
                residual_ic_ratio=float(_finite_float(row.get("residual_ic_ratio")) or 1.0),
                sign_agree=int(_finite_float(row.get("sign_agree")) or 0),
                primary_family=str(row.get("primary_family") or row.get("category") or "live"),
                max_corr_to_kept=float(_finite_float(row.get("max_corr_to_kept")) or 0.0),
            )
        )
    total_w = sum(f.weight for f in kept)
    if kept and total_w > 0:
        kept = [
            SelectedFactor(**{**f.__dict__, "weight": float(f.weight / total_w)})
            for f in kept
        ]
    return kept


def load_live_selected_factors(
    *,
    expressions_file: Optional[str | Path] = None,
    selected_factors_file: Optional[str | Path] = None,
    tag: Optional[str] = None,
    max_factors: int = 30,
) -> Tuple[List[SelectedFactor], Dict[str, Any]]:
    """Resolve and load ``SelectedFactor`` specs for live / shadow evaluation."""
    if selected_factors_file:
        sf_path = _resolve_readable_path(selected_factors_file)
        payload = json.loads(sf_path.read_text(encoding="utf-8-sig"))
        factors = _selected_from_explicit_rows(payload.get("factors") or payload.get("expressions") or [], max_factors)
        if not factors:
            raise ValueError(f"no valid factors in {sf_path}")
        return factors, {"source": str(sf_path), "mode": "selected_factors_file", "count": len(factors)}

    # Agentic tag: only its gated export is servable. Checkpoint survivors never passed a gate, and neither did a
    # `rank-export` / `rank-backtest` selection, which is drawn from them.
    agentic = bool(tag) and (mining.LAB_STATE / "mining" / str(tag) / "workflow").is_dir()
    if expressions_file is None and tag and not agentic:
        sf_candidate = repo_paths.artifacts_root() / "rank_portfolio" / str(tag) / "selected_factors.json"
        if sf_candidate.exists():
            payload = json.loads(sf_candidate.read_text(encoding="utf-8-sig"))
            factors = _selected_from_explicit_rows(payload.get("factors") or [], max_factors)
            if factors:
                return factors, {"source": str(sf_candidate), "mode": "tag_selected_factors", "count": len(factors)}

    expr_path: Optional[Path] = None
    if expressions_file is not None:
        expr_path = _resolve_readable_path(expressions_file)
    elif tag:
        for cand in (
            repo_paths.user_data_root() / f"freqai_expressions_{tag}.json",
            USER_DATA / f"freqai_expressions_{tag}.json",
        ):
            if cand.exists():
                expr_path = cand
                break
        if expr_path is None:
            if agentic:
                raise FileNotFoundError(
                    f"tag `{tag}` was mined by the agentic workflow and has no gated export: its latest `mine` run "
                    "failed a gate, was interrupted, or is still running")
            cands, src = load_candidates(str(tag))
            selected, sel_rep = select_factor_records(cands, config=SelectionConfig(n=int(max_factors)))
            if selected:
                return selected, {"source": src, "mode": "tag_candidates", "count": len(selected), "selection": sel_rep}
    else:
        default_expr = repo_paths.user_data_root() / "freqai_expressions.json"
        expr_path = default_expr if default_expr.exists() else EXPRESSIONS_FILE

    if expr_path is None or not expr_path.exists():
        raise FileNotFoundError(f"expressions file not found: {expr_path or expressions_file or tag or DEFAULT_TAG}")

    payload = json.loads(expr_path.read_text(encoding="utf-8-sig"))
    raw_rows = (
        payload.get("factors")
        or payload.get("expressions")
        or payload.get("survivors")
        or payload.get("candidates")
        or []
    )
    if not raw_rows:
        raise ValueError(f"no factor rows in {expr_path}")

    if any(("direction" in r or "weight" in r) for r in raw_rows if isinstance(r, Mapping)):
        factors = _selected_from_explicit_rows(raw_rows, max_factors)
        if not factors:
            raise ValueError(f"no valid explicit factors in {expr_path}")
        return factors, {"source": str(expr_path), "mode": "explicit_rows", "count": len(factors)}

    normalized_rows: List[Dict[str, Any]] = []
    for r in raw_rows:
        if not isinstance(r, Mapping):
            continue
        item = dict(r)
        ic = _extract_causal_ic(item)
        if ic is not None and _finite_float(item.get("oos_ic")) is None:
            item["oos_ic"] = ic
        if ic is not None and _finite_float(item.get("neutralized_ic")) is None:
            item["neutralized_ic"] = ic
        normalized_rows.append(item)

    if any(int(_finite_float(r.get("sign_agree")) or 0) > 0 for r in normalized_rows):
        cands = [_candidate_from_row(r) for r in normalized_rows]
        selected, sel_rep = select_factor_records(cands, config=SelectionConfig(n=int(max_factors)))
        if selected:
            return selected, {"source": str(expr_path), "mode": "select_factor_records", "count": len(selected), "selection": sel_rep}

    ranked_rows = sorted(
        normalized_rows,
        key=lambda r: abs(_extract_causal_ic(r) or 0.0),
        reverse=True,
    )
    factors = _selected_from_explicit_rows(ranked_rows, max_factors)
    if not factors:
        raise ValueError(f"could not build live SelectedFactor list from {expr_path}")
    return factors, {"source": str(expr_path), "mode": "ic_weighted_expressions", "count": len(factors)}


def _add_pure_pandas_ohlcv_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add fast pure-Pandas OHLCV derived features so expressions work even without TA-Lib."""
    out = df.copy()
    close = pd.to_numeric(out["close"], errors="coerce").astype("float64")
    open_ = pd.to_numeric(out["open"], errors="coerce").astype("float64")
    high = pd.to_numeric(out["high"], errors="coerce").astype("float64")
    low = pd.to_numeric(out["low"], errors="coerce").astype("float64")
    volume = pd.to_numeric(out["volume"], errors="coerce").astype("float64")
    eps = 1e-12

    ret_1 = close.pct_change(fill_method=None)
    logret_1 = np.log(close.clip(lower=eps)).diff()
    defaults: Dict[str, pd.Series] = {
        "ret_1": ret_1,
        "logret_1": logret_1,
        "range_pct": (high - low) / (close + eps),
        "body_pct": (close - open_) / (open_ + eps),
        "wick_up_pct": (high - np.maximum(open_, close)) / (close + eps),
        "wick_down_pct": (np.minimum(open_, close) - low) / (close + eps),
    }
    for w in (12, 24, 72):
        defaults[f"rv_{w}"] = logret_1.rolling(w, min_periods=max(2, w // 2)).std(ddof=0)
        v_mean = volume.rolling(w, min_periods=max(2, w // 2)).mean()
        v_std = volume.rolling(w, min_periods=max(2, w // 2)).std(ddof=0)
        defaults[f"vol_z_{w}"] = (volume - v_mean) / (v_std + eps)
        defaults[f"amihud_{w}"] = (ret_1.abs() / (volume + eps)).rolling(w, min_periods=max(2, w // 2)).mean()

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_48 = close.ewm(span=48, adjust=False).mean()
    defaults["ema_12"] = ema_12
    defaults["ema_48"] = ema_48
    defaults["ema_gap_12"] = close / (ema_12 + eps) - 1.0
    defaults["ema_gap_48"] = close / (ema_48 + eps) - 1.0
    defaults["ema_spread"] = (ema_12 - ema_48) / (close + eps)
    defaults["realized_vol_24"] = ret_1.rolling(24, min_periods=12).std(ddof=0) * np.sqrt(24.0 * 365.0)
    defaults["realized_vol_72"] = ret_1.rolling(72, min_periods=24).std(ddof=0) * np.sqrt(24.0 * 365.0)
    rm24 = ret_1.rolling(24, min_periods=12).mean()
    rs24 = ret_1.rolling(24, min_periods=12).std(ddof=0)
    defaults["return_zscore_24"] = (ret_1 - rm24) / (rs24 + 1e-9)

    prev_c = close.shift(1)
    tr = np.maximum(high - low, np.maximum((high - prev_c).abs(), (low - prev_c).abs()))
    tr_s = pd.Series(tr, index=out.index, dtype="float64")
    defaults["atr_norm_7"] = tr_s.ewm(alpha=1.0 / 7.0, adjust=False).mean() / (close + 1e-9)
    defaults["atr_norm_14"] = tr_s.ewm(alpha=1.0 / 14.0, adjust=False).mean() / (close + 1e-9)

    pr = (high - low).replace(0.0, np.nan)
    mfv = (((close - low) - (high - close)) / pr).fillna(0.0) * volume
    defaults["cmf_20"] = mfv.rolling(20, min_periods=10).sum() / (volume.rolling(20, min_periods=10).sum() + 1e-9)

    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    defaults["rsi_14"] = 100.0 - (100.0 / (1.0 + gain / (loss + 1e-12)))

    for name, series in defaults.items():
        if name not in out.columns:
            out[name] = series
    return out


def enrich_pair_ohlcv_in_memory(
    df: pd.DataFrame,
    pair: str,
    *,
    timeframe: str = "1h",
    feature_cfg: Optional[Dict[str, Any]] = None,
    cg_dir: Optional[str | Path] = None,
    lsr_dir: Optional[str | Path] = None,
    funding_dir: Optional[str | Path] = None,
    include_mtf4h: bool = True,
    max_lsr_staleness_hours: float = 12.0,
    cg_pro_dir: Optional[str | Path] = None,
    tau_funding_hours: float = 12.0,
    tau_cg_cgpro_hours: float = 8.0,
) -> pd.DataFrame:
    """Causally enrich a single pair's OHLCV DataFrame in memory without touching disk."""
    tf = normalize_timeframe(timeframe)
    tf_delta = pd.Timedelta(minutes=timeframe_minutes(tf))
    norm_pair = _normalize_pair(pair)
    sym = norm_pair.split("/", 1)[0].upper()
    sanitized = norm_pair.replace("/", "_")

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], utc=True).dt.as_unit("ns")
    work = work.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    if work.empty:
        work["__pair__"] = norm_pair
        return work

    feat_cfg = feature_cfg
    if feat_cfg is None:
        target_feat = resolve_feature_file(FEATURE_FILE)
        key = str(target_feat)
        if key not in _FEATURE_CFG_CACHE:
            _FEATURE_CFG_CACHE[key] = (
                json.loads(target_feat.read_text(encoding="utf-8-sig")) if target_feat.exists() else {"features": []}
            )
        feat_cfg = _FEATURE_CFG_CACHE[key]
    work = apply_configured_features(work, feat_cfg)
    work = _add_pure_pandas_ohlcv_features(work)

    max_date = work["date"].max()

    # 1. Causal funding history sidecar (U3=(B) strict tolerance, zero .fillna(0.0) masking)
    # Note: Live OKX/Coinglass API publication latency vs offline 4h bar alignment is 未验证 until G1/G4 dry-run telemetry runs.
    f_root = Path(funding_dir) if funding_dir is not None else (repo_paths.user_data_root() / "data" / "funding")
    if not f_root.exists() and funding_dir is None:
        f_root = FUNDING_DIR
    pf = f_root / f"{sym}_USDT-funding.feather"
    if pf.exists() and not set(FUND_COLS).issubset(work.columns):
        fund = pd.read_feather(pf)
        fund["date"] = pd.to_datetime(fund["date"], utc=True).dt.as_unit("ns")
        fund = fund.loc[fund["date"] <= max_date].sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
        if not fund.empty and "funding_rate" in fund.columns:
            fr = pd.to_numeric(fund["funding_rate"], errors="coerce")
            fund["funding_rate"] = fr
            fund["funding_abs_ma24"] = fr.abs().rolling(3, min_periods=1).mean()
            fund["funding_cumsum_72"] = fr.rolling(9, min_periods=1).sum()
            fund["funding_shift_8h"] = fr.diff(1)
            mu = fr.rolling(25, min_periods=3).mean()
            sd = fr.rolling(25, min_periods=3).std(ddof=0)
            fund["funding_z_200"] = (fr - mu) / (sd + 1e-9)
            work = pd.merge_asof(
                work.drop(columns=[c for c in FUND_COLS if c in work.columns]),
                fund[["date", *FUND_COLS]],
                on="date",
                direction="backward",
                tolerance=pd.Timedelta(hours=float(tau_funding_hours)),
            )
            if "funding_rate_8h_equiv" not in work.columns and "funding_rate" in work.columns:
                work["funding_rate_8h_equiv"] = work["funding_rate"]

    # 2. Causal Coinglass sidecar (configurable tau_cg_cgpro_hours tolerance, trimmed strictly <= max_date)
    cg_tol = pd.Timedelta(hours=float(tau_cg_cgpro_hours))
    cg_root = Path(cg_dir) if cg_dir is not None else default_coinglass_dir()
    p_cg = cg_root / f"{sanitized}-{tf}-cg.feather"
    if p_cg.exists():
        same_tf = _engineer_same_tf(pd.read_feather(p_cg), tf_delta=tf_delta, max_date=max_date)
        same_tf["date"] = pd.to_datetime(same_tf["date"], utc=True).dt.as_unit("ns")
        work = pd.merge_asof(
            work.drop(columns=[c for c in CG_COLS if c in work.columns]),
            same_tf,
            on="date",
            direction="backward",
            tolerance=cg_tol,
        )
        work["cg_price_oi_div_4"] = pd.to_numeric(work["close"], errors="coerce").pct_change(4, fill_method=None) - work["cg_oi_chg_4"]
    # Raw same-tf columns (intrabar OI/funding extremes, Pro history and market-wide Coinbase premium; Pro dir
    # defaults to coinglass_pro/ next to cg_root) use configurable tau_cg_cgpro_hours alignment.
    pro_root = Path(cg_pro_dir) if cg_pro_dir is not None else cg_root.parent / "coinglass_pro"
    for p_raw, raw_cols in (
        (p_cg, ["cg_oi_open", "cg_oi_high", "cg_oi_low", "cg_funding_open", "cg_funding_high", "cg_funding_low"]),
        (pro_root / f"{sanitized}-{tf}-cgpro.feather", CG_PRO_COLS),
        (pro_root / CB_PREMIUM_FILE.format(tf=tf), CG_CB_PREMIUM_COLS),
    ):
        if p_raw.exists():
            raw = _sort_dedupe_utc(pd.read_feather(p_raw))
            raw_cols = [c for c in raw_cols if c in raw.columns]  # cg feathers may hold only the close columns
            work = pd.merge_asof(
                work.drop(columns=[c for c in raw_cols if c in work.columns]),
                raw.loc[raw["date"] <= max_date, ["date", *raw_cols]],
                on="date",
                direction="backward",
                tolerance=cg_tol,
            )
    # Coinglass' Binance taker endpoint fills taker_*_volume_usd in base coin (BTC median ~1e4 per 4h bar, no
    # price elasticity), so price it at the same bar's close to make the column what its name says.
    for col in ("cg_taker_buy_usd", "cg_taker_sell_usd"):
        if col in work.columns:
            work[col] = work[col] * pd.to_numeric(work["close"], errors="coerce")
    p4_cg = cg_root / f"{sanitized}-4h-cg.feather"
    if include_mtf4h and tf == "1h" and p4_cg.exists():
        mtf4 = _engineer_mtf4h(pd.read_feather(p4_cg), max_date=max_date)
        mtf4["date"] = pd.to_datetime(mtf4["date"], utc=True).dt.as_unit("ns")
        work = pd.merge_asof(
            work.drop(columns=[c for c in CG_MTF4H_COLS if c in work.columns]),
            mtf4,
            on="date",
            direction="backward",
            tolerance=cg_tol,
        )

    # 3. Causal LSR sidecar (snapshot_date <= bar_close = date + tf_delta)
    l_root = Path(lsr_dir) if lsr_dir is not None else (repo_paths.user_data_root() / "data" / "lsr")
    p_lsr = l_root / f"{sanitized}-lsr.feather"
    if p_lsr.exists():
        lsr = pd.read_feather(p_lsr)
        lsr["date"] = pd.to_datetime(lsr["date"], utc=True).dt.as_unit("ns")
        max_close = max_date + tf_delta
        lsr = lsr.loc[lsr["date"] <= max_close].sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
        if not lsr.empty:
            lsr_small = pd.DataFrame({"__bar_close__": lsr["date"]})
            for src_col, dst_col in (*_LSR_SOURCE_MAP, *_LIVE_EXTRA_LSR_MAP):
                col_name = src_col if src_col in lsr.columns else dst_col
                lsr_small[dst_col] = pd.to_numeric(lsr[col_name], errors="coerce") if col_name in lsr.columns else np.nan
            work = pd.merge_asof(
                work.drop(columns=[c for c in _ALL_LIVE_LSR_COLS if c in work.columns]).assign(__bar_close__=(work["date"] + tf_delta).dt.as_unit("ns")),
                lsr_small,
                on="__bar_close__",
                direction="backward",
                tolerance=pd.Timedelta(hours=float(max_lsr_staleness_hours)),
            ).drop(columns=["__bar_close__"])

    work = work.replace([np.inf, -np.inf], np.nan)
    work["__pair__"] = norm_pair
    return work


def side_feature_dirs(ohlcv_dir: str | Path) -> Dict[str, Path]:
    """Funding / Coinglass / LSR dirs next to an OHLCV dir (``<data>/<venue>/futures`` or ``<data>/<exchange>``).

    Empty when none exists, so panel builders keep their plain configured-feature path.
    """
    root = Path(ohlcv_dir)
    base = root.parent.parent if root.name == "futures" else root.parent
    dirs = {"funding_dir": base / "funding", "cg_dir": base / "coinglass", "lsr_dir": base / "lsr", "cg_pro_dir": base / "coinglass_pro"}
    return dirs if any(d.is_dir() for d in dirs.values()) else {}


def resolve_consensus_brake(
    brake_or_path: RiskBrakeDecision | Mapping[str, Any] | str | Path | None,
) -> RiskBrakeDecision | Mapping[str, Any] | None:
    """Resolve a ``RiskBrakeDecision``, brake dict, raw consensus payload, or JSON file path."""
    if brake_or_path is None or brake_or_path == "":
        return None
    if isinstance(brake_or_path, RiskBrakeDecision):
        return brake_or_path
    payload: Any = brake_or_path
    if isinstance(brake_or_path, (str, Path)):
        path = repo_paths.resolve_repo_path(str(brake_or_path))
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(payload, Mapping):
        if "max_net_long_scale" in payload and "max_net_short_scale" in payload:
            return payload
        if isinstance(payload.get("brake"), Mapping):
            return payload["brake"]
        return compute_macro_risk_brake(payload)
    if isinstance(payload, list):
        return compute_macro_risk_brake(payload)
    raise TypeError(f"unsupported consensus_brake payload: {type(payload).__name__}")


def _apply_panel_consensus_brake(
    signals: pd.DataFrame,
    brake_or_path: RiskBrakeDecision | Mapping[str, Any] | str | Path | None,
    *,
    timeframe: str,
    base_net_cap: float,
) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    """Apply either a static consensus brake or a time-series causal ``history`` brake log."""
    if brake_or_path is None or brake_or_path == "" or signals.empty:
        return signals, None
    raw_payload: Any = brake_or_path
    if isinstance(brake_or_path, (str, Path)):
        path = repo_paths.resolve_repo_path(str(brake_or_path))
        if not path.exists():
            return signals, None
        raw_payload = json.loads(path.read_text(encoding="utf-8-sig"))

    if isinstance(raw_payload, Mapping) and isinstance(raw_payload.get("history"), list) and raw_payload["history"]:
        entries: List[Tuple[pd.Timestamp, Any]] = []
        for item in raw_payload["history"]:
            if not isinstance(item, Mapping) or not item.get("timestamp"):
                continue
            ts = pd.Timestamp(item["timestamp"])
            ts_utc = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
            entry_brake = resolve_consensus_brake(item.get("brake") if "brake" in item else item)
            if entry_brake is not None:
                entries.append((ts_utc, entry_brake))
        entries.sort(key=lambda pair: pair[0])
        if entries:
            tf_delta = pd.Timedelta(minutes=timeframe_minutes(normalize_timeframe(timeframe)))
            out = signals.copy()
            out["date"] = pd.to_datetime(out["date"], utc=True).dt.as_unit("ns")
            clamped_bars = adv_total = active_brake_bars = 0
            before_nets: List[float] = []
            after_nets: List[float] = []
            for bar_dt, idx in out.groupby("date", sort=True).groups.items():
                bar_close = pd.Timestamp(bar_dt) + tf_delta
                matched = None
                for snap_ts, snap_brake in entries:
                    if snap_ts <= bar_close:
                        matched = snap_brake
                    else:
                        break
                sub = out.loc[idx]
                before_net = float(pd.to_numeric(sub["rp_target_weight"], errors="coerce").fillna(0.0).sum())
                before_nets.append(before_net)
                if matched is None:
                    after_nets.append(before_net)
                    continue
                active_brake_bars += 1
                sub_adj, sub_rep = apply_consensus_brake_to_signals(
                    sub,
                    matched,
                    base_net_cap=float(base_net_cap),
                    weight_col="rp_target_weight",
                )
                assert isinstance(sub_adj, pd.DataFrame)
                out.loc[idx, "rp_target_weight"] = sub_adj["rp_target_weight"].to_numpy()
                if "rp_side" in out.columns and "rp_side" in sub_adj.columns:
                    out.loc[idx, "rp_side"] = sub_adj["rp_side"].to_numpy()
                after_nets.append(float(pd.to_numeric(sub_adj["rp_target_weight"], errors="coerce").fillna(0.0).sum()))
                clamped_bars += int(sub_rep.get("clamped_bars", 0))
                adv_total += int(sub_rep.get("adverse_capped_rows", 0))
            n = len(before_nets)
            return out, {
                "mode": "causal_history",
                "history_entries": len(entries),
                "active_brake_bars": active_brake_bars,
                "total_bars": n,
                "clamped_bars": clamped_bars,
                "adverse_capped_rows": adv_total,
                "before_avg_net": float(sum(before_nets) / n) if n else 0.0,
                "after_avg_net": float(sum(after_nets) / n) if n else 0.0,
                "before_max_abs_net": float(max((abs(x) for x in before_nets), default=0.0)),
                "after_max_abs_net": float(max((abs(x) for x in after_nets), default=0.0)),
            }

    resolved_brake = resolve_consensus_brake(raw_payload)
    if resolved_brake is None:
        return signals, None
    clamped_df, brake_summary = apply_consensus_brake_to_signals(
        signals,
        resolved_brake,
        base_net_cap=float(base_net_cap),
        weight_col="rp_target_weight",
    )
    assert isinstance(clamped_df, pd.DataFrame)
    return clamped_df, brake_summary


def evaluate_live_rank_panel(
    ohlcv_by_pair: Mapping[str, pd.DataFrame],
    *,
    selected_factors: Sequence[SelectedFactor | Dict[str, Any]],
    risk_cfg: RiskConfig,
    timeframe: str = "1h",
    trading_start: Optional[Any] = None,
    feature_cfg: Optional[Dict[str, Any]] = None,
    cg_dir: Optional[str | Path] = None,
    cg_pro_dir: Optional[str | Path] = None,
    lsr_dir: Optional[str | Path] = None,
    funding_dir: Optional[str | Path] = None,
    apply_lsr_crowding: bool = False,
    lsr_crowding_damp: float = 0.5,
    consensus_brake: RiskBrakeDecision | Mapping[str, Any] | str | Path | None = None,
    tau_funding_hours: Optional[float] = None,
    tau_cg_cgpro_hours: Optional[float] = None,
    strict_sidecar_failclosed: Optional[bool] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Evaluate factor expressions, cross-sectional ranks, and overlays across a live pair panel."""
    if bool(apply_lsr_crowding):
        raise ValueError("apply_lsr_crowding is permanently disabled for symmetric long/short neutrality")
    tf = normalize_timeframe(timeframe)
    excluded = set(_parse_pair_list(getattr(risk_cfg, "exclude_pairs", ())))
    eff_tau_funding = float(
        tau_funding_hours if tau_funding_hours is not None else getattr(risk_cfg, "tau_funding_hours", 12.0)
    )
    eff_tau_cg = float(
        tau_cg_cgpro_hours if tau_cg_cgpro_hours is not None else getattr(risk_cfg, "tau_cg_cgpro_hours", 8.0)
    )
    eff_strict_fc = bool(
        strict_sidecar_failclosed
        if strict_sidecar_failclosed is not None
        else getattr(risk_cfg, "strict_sidecar_failclosed", True)
    )

    enriched_frames: List[pd.DataFrame] = []
    venue_frames: List[pd.DataFrame] = []
    for raw_pair, raw_df in ohlcv_by_pair.items():
        if raw_df is None or raw_df.empty:
            continue
        norm_pair = _normalize_pair(raw_pair)
        if norm_pair in excluded:
            continue
        enriched = enrich_pair_ohlcv_in_memory(
            raw_df,
            norm_pair,
            timeframe=tf,
            feature_cfg=feature_cfg,
            cg_dir=cg_dir,
            cg_pro_dir=cg_pro_dir,
            lsr_dir=lsr_dir,
            funding_dir=funding_dir,
            tau_funding_hours=eff_tau_funding,
            tau_cg_cgpro_hours=eff_tau_cg,
        )
        if enriched.empty:
            continue
        enriched_frames.append(enriched)
        venue_frames.append(enriched[["date", "open", "high", "low", "close", "volume", "__pair__"]].copy())

    if not enriched_frames:
        raise ValueError("no non-empty pair OHLCV frames available for live evaluation")

    feature_panel = pd.concat(enriched_frames, ignore_index=True).sort_values(["__pair__", "date"]).reset_index(drop=True)
    venue_panel = pd.concat(venue_frames, ignore_index=True).sort_values(["__pair__", "date"]).reset_index(drop=True)

    is_unified = str(getattr(risk_cfg, "weighting", "legacy") or "legacy").strip().lower() != "legacy"
    scores, score_report = compute_ensemble_scores(
        feature_panel,
        selected_factors,
        basis=str(getattr(risk_cfg, "basis", "lean_k2") or "lean_k2") if is_unified else "raw",
        horizon_mode=str(getattr(risk_cfg, "horizon_mode", "mh_decay_roll_4h_12h_24h") or "mh_decay_roll_4h_12h_24h")
        if is_unified
        else "single_4h",
        strict_failclosed=eff_strict_fc,
        trading_start=trading_start,
    )
    if int(score_report.get("used_factor_count", 0) or 0) <= 0 and not score_report.get("failclosed_halt"):
        raise ValueError(f"live rank evaluator could not evaluate any selected factors: {score_report.get('errors', [])[:5]}")

    signals, signal_report = build_rank_signals(scores, venue_panel, risk_cfg, trading_start=trading_start)

    signals, brake_summary = _apply_panel_consensus_brake(
        signals,
        consensus_brake,
        timeframe=tf,
        base_net_cap=float(risk_cfg.net_cap),
    )

    latest_halted = False
    if not signals.empty and "rp_failclosed_halt" in signals.columns:
        latest_dt = signals["date"].max()
        latest_halted = bool(signals.loc[signals["date"] == latest_dt, "rp_failclosed_halt"].any())

    report = {
        "timeframe": tf,
        "pair_count": int(signals["pair"].nunique()) if not signals.empty else 0,
        "tau_funding_hours": eff_tau_funding,
        "tau_cg_cgpro_hours": eff_tau_cg,
        "strict_sidecar_failclosed": eff_strict_fc,
        "failclosed_halt": bool(score_report.get("failclosed_halt", False)),
        "latest_bar_failclosed_halt": latest_halted,
        "failclosed_halted_bars": int(signal_report.get("failclosed_halted_bars", score_report.get("failclosed_halted_bars", 0))),
        "failclosed_reasons": list(score_report.get("failclosed_reasons", [])),
        "live_api_latency_status": "未验证 until G1/G4 telemetry runs",
        "scores": score_report,
        "signal_report": signal_report,
        "lsr_crowding_damped_rows": 0,
        "consensus_brake": brake_summary,
    }
    return signals, report


__all__ = [
    "enrich_pair_ohlcv_in_memory",
    "evaluate_live_rank_panel",
    "load_live_selected_factors",
    "resolve_consensus_brake",
    "side_feature_dirs",
]

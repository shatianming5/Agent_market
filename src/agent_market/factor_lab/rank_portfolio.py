"""Cross-sectional rank portfolio engine with dynamic leverage controls."""
from __future__ import annotations

import bisect
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .paths import DEFAULT_FUNDING_DAILY, FUNDING_DIR
from .timeframes import manifest_matches_profile, normalize_timeframe

# Split-out modules; rank_portfolio re-exports every name they define.
from .rank_portfolio_models import (  # noqa: F401
    DEFAULT_TAG, RISK_PROFILE_AGGRESSIVE, RISK_PROFILE_UNIFIED, ALLOWED_LEVERAGES, FUTURES_VENUES, RiskConfig,
    SelectionConfig, SelectedFactor, AccountRiskStatus, AccountRiskController, _safe_float,
    _normalize_pair, _parse_pair_list, snap_funding_timestamp,
)
from .rank_portfolio_selection import (  # noqa: F401
    _candidate_from_row, load_candidates, _ic_for_direction, factor_direction, _residual_ratio, _factor_score,
    _passes_factor_gates, _rank_corr_from_cache, _greedy_select, select_factor_records,
    _mining_config_from_tag, _mining_config_from_candidate_state, _candidate_state_manifest,
    _resolve_rank_pair_universe, build_rank_cache_for_selection,
)
from .rank_portfolio_signals import (  # noqa: F401
    _excluded_pair_set, _pair_file_token, _market_data_root, _market_data_path, load_feature_panel,
    load_venue_ohlcv, _eval_expression_by_pair, _xs_z, build_horizon_signal, compute_ensemble_scores,
    compute_target_weights, required_sidecar_columns, add_risk_columns,
    stop_pct_from_atr, liquidation_distance, reduce_leverage_for_liq, choose_dynamic_leverage,
    _effective_top_k, _side_mode, _edge_mode, _regime_mode, _cross_sectional_rank_ic,
    add_causal_edge_columns, _enforce_exposure_caps, _optional_float, _regime_allows_entries,
    _passes_entry_filters, _should_exit_held, _passes_score_threshold, _coerce_utc_timestamp,
    _warmup_start_for_rank_signals, build_rank_signals, _artifact_dir, write_signal_files,
    write_selected_factors, expression_lookback_bars, panel_warmup_report,
)


def rank_export(
    *,
    tag: str = DEFAULT_TAG,
    n: int = 50,
    risk_profile: str = RISK_PROFILE_AGGRESSIVE,
    venue: str = "okx",
    timeframe: str = "1h",
    data_venue: str = "auto",
    pairs: Optional[Sequence[str] | str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    top_k: Optional[int] = None,
    min_pairs_for_top_k: Optional[int] = None,
    low_pair_top_k: Optional[int] = None,
    gross_cap: Optional[float] = None,
    net_cap: Optional[float] = None,
    single_pair_cap: Optional[float] = None,
    side_mode: Optional[str] = None,
    min_abs_score_z: Optional[float] = None,
    hold_score_threshold: Optional[float] = None,
    hold_buffer_k: Optional[int] = None,
    stop_mode: Optional[str] = None,
    rebalance_hours: Optional[int] = None,
    rebalance_minutes: Optional[int] = None,
    risk_per_trade: Optional[float] = None,
    leverage_cap: Optional[float] = None,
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
    candidate_state: Optional[str | Path] = None,
    recompute_corr: bool = True,
) -> Dict[str, Any]:
    tf = normalize_timeframe(timeframe)
    feature_venue = str(data_venue or "auto").strip().lower()
    if feature_venue == "auto":
        venue_s = str(venue or "okx").strip().lower()
        feature_venue = "kucoin" if tf == "1h" and venue_s == "okx" else venue_s
    candidates, source = load_candidates(tag, candidate_state=candidate_state)
    state_manifest = _candidate_state_manifest(candidate_state)
    if str(data_venue or "auto").strip().lower() == "auto" and state_manifest.get("data_venue"):
        feature_venue = str(state_manifest.get("data_venue") or feature_venue).strip().lower()
    ok, reason = manifest_matches_profile(state_manifest, {"timeframe": tf})
    if not ok:
        raise ValueError(reason)
    selection_cfg = SelectionConfig(n=int(n))
    rank_cache: Dict[str, np.ndarray] = {}
    rank_cache_report: Dict[str, Any] = {"ranked": 0, "skipped": True}
    if recompute_corr:
        rank_cache, rank_cache_report = build_rank_cache_for_selection(
            tag,
            candidates,
            config=selection_cfg,
            candidate_state=candidate_state,
        )
    selected, selection_report = select_factor_records(candidates, config=selection_cfg, rank_cache=rank_cache)
    selection_report["candidate_source"] = source
    selection_report["rank_cache"] = rank_cache_report
    selection_report["timeframe"] = tf
    selection_report["data_venue"] = feature_venue
    selection_report["candidate_state_manifest"] = state_manifest
    pairs, pair_report = _resolve_rank_pair_universe(
        tag=tag,
        candidate_state=candidate_state,
        timeframe=tf,
        feature_venue=feature_venue,
        pairs=pairs,
    )
    selection_report["pair_universe"] = pair_report

    risk_cfg = RiskConfig.from_profile(
        risk_profile,
        gross_cap=gross_cap,
        net_cap=net_cap,
        top_k=top_k,
        min_pairs_for_top_k=min_pairs_for_top_k,
        low_pair_top_k=low_pair_top_k,
        single_pair_cap=single_pair_cap,
        side_mode=side_mode,
        min_abs_score_z=min_abs_score_z,
        hold_score_threshold=hold_score_threshold,
        hold_buffer_k=hold_buffer_k,
        stop_mode=stop_mode,
        rebalance_hours=rebalance_hours,
        rebalance_minutes=rebalance_minutes,
        timeframe=tf,
        risk_per_trade=risk_per_trade,
        leverage_cap=leverage_cap,
        edge_mode=edge_mode,
        edge_lookback_hours=edge_lookback_hours,
        edge_min_periods=edge_min_periods,
        edge_deadband=edge_deadband,
        pair_edge_leverage=pair_edge_leverage,
        pair_edge_deadband=pair_edge_deadband,
        pair_edge_strong_ic=pair_edge_strong_ic,
        pair_edge_very_strong_ic=pair_edge_very_strong_ic,
        pair_edge_weak_cap=pair_edge_weak_cap,
        pair_edge_min_entry_ic=pair_edge_min_entry_ic,
        pair_edge_min_hold_ic=pair_edge_min_hold_ic,
        regime_mode=regime_mode,
        regime_min_edge_ic=regime_min_edge_ic,
        regime_min_pair_edge_ic=regime_min_pair_edge_ic,
        regime_min_pair_count=regime_min_pair_count,
        regime_short_max_market_mom_24h=regime_short_max_market_mom_24h,
        regime_short_max_market_mom_72h=regime_short_max_market_mom_72h,
        regime_max_market_atr_pct=regime_max_market_atr_pct,
        short_max_mom_24h=short_max_mom_24h,
        short_max_mom_72h=short_max_mom_72h,
        long_min_mom_24h=long_min_mom_24h,
        max_entry_atr_pct=max_entry_atr_pct,
        short_max_market_mom_24h=short_max_market_mom_24h,
        short_max_market_mom_72h=short_max_market_mom_72h,
        short_max_market_ma_gap=short_max_market_ma_gap,
        short_exit_mom_24h=short_exit_mom_24h,
        short_exit_mom_72h=short_exit_mom_72h,
        short_exit_market_mom_24h=short_exit_market_mom_24h,
        short_exit_market_ma_gap=short_exit_market_ma_gap,
        exclude_pairs=exclude_pairs,
    )
    load_start, warmup_report = _warmup_start_for_rank_signals(start, risk_cfg, [f.expression for f in selected])
    feature_panel = load_feature_panel(pairs=pairs, timeframe=tf, data_venue=feature_venue, start=load_start, end=end)
    venue_panel = load_venue_ohlcv(venue=venue, timeframe=tf, pairs=pairs, start=load_start, end=end)
    is_unified = str(getattr(risk_cfg, "weighting", "legacy") or "legacy").strip().lower() != "legacy"
    scores, score_report = compute_ensemble_scores(
        feature_panel,
        selected,
        basis=risk_cfg.basis if is_unified else "raw",
        horizon_mode=risk_cfg.horizon_mode if is_unified else "single_4h",
        strict_failclosed=bool(getattr(risk_cfg, "strict_sidecar_failclosed", True)),
        trading_start=start,
    )
    if int(score_report.get("used_factor_count", 0) or 0) <= 0:
        raise ValueError(f"rank ensemble could not evaluate any selected factors: {score_report.get('errors', [])[:5]}")
    signals, signal_report = build_rank_signals(scores, venue_panel, risk_cfg, trading_start=start)

    out_dir = _artifact_dir(tag)
    selected_path = out_dir / "selected_factors.json"
    signal_dir = out_dir / "signals"
    write_selected_factors(selected, selected_path, selection_report)
    signal_paths = write_signal_files(signals, signal_dir)
    summary = {
        "tag": tag,
        "risk_profile": risk_profile,
        "venue": venue,
        "timeframe": tf,
        "data_venue": feature_venue,
        "pair_count": len(pairs),
        "pair_universe": pair_report,
        "candidate_state_manifest": state_manifest,
        "risk_config": asdict(risk_cfg),
        "selected_factors": str(selected_path),
        "signals": signal_paths,
        "selection": selection_report,
        "scores": score_report,
        "signal_report": signal_report,
        "signal_warmup": panel_warmup_report(warmup_report, load_start, feature_panel["date"]),
    }
    (out_dir / "rank_export.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def _max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    high = equity.cummax()
    dd = (high - equity) / high.replace(0.0, np.nan)
    return float(dd.max() or 0.0)


def _load_funding_panel(pairs: Iterable[str]) -> Dict[Tuple[str, pd.Timestamp], float]:
    """Load per-8h funding rates for known pairs.

    Returns dict keyed by (normalised_pair, utc_timestamp).
    Pairs whose feather is absent are silently skipped; callers use DEFAULT_FUNDING_8H as fallback.
    """
    panel: Dict[Tuple[str, pd.Timestamp], float] = {}
    for raw_pair in pairs:
        sym = raw_pair.split("/")[0].upper()
        pf = FUNDING_DIR / f"{sym}_USDT-funding.feather"
        if not pf.exists():
            continue
        try:
            df = pd.read_feather(pf)
            df["date"] = pd.to_datetime(df["date"], utc=True)
            norm = raw_pair.upper().replace(" ", "")
            for ts, rate in zip(df["date"], df["funding_rate"]):
                panel[(norm, snap_funding_timestamp(ts))] = float(rate)
        except Exception:
            pass
    return panel


DEFAULT_FUNDING_8H: float = DEFAULT_FUNDING_DAILY / 3  # per-8h fallback when feather absent


def _hold_spans(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """When the position each row sets is held: from its pair's next open to the open after, the span the row's
    price P&L (open[T+1] -> open[T+2]) covers. The last two rows of a pair have no such span: no price P&L, no funding."""
    dates = df.groupby("pair", sort=False)["date"]
    return dates.shift(-1), dates.shift(-2)


def _funding_times_by_pair(
    funding_panel: Optional[Mapping[Tuple[str, pd.Timestamp], float]],
) -> Dict[str, List[pd.Timestamp]]:
    """Index sorted UTC settlement instants present in ``funding_panel`` per normalized pair."""
    by_pair: Dict[str, set[pd.Timestamp]] = {}
    if not funding_panel:
        return {}
    for pair_key, raw_ts in funding_panel.keys():
        norm = str(pair_key).upper().replace(" ", "")
        ts = pd.Timestamp(raw_ts)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        by_pair.setdefault(norm, set()).add(ts)
    return {norm: sorted(ts_set) for norm, ts_set in by_pair.items()}


def _settlements(
    start: Any,
    end: Any,
    extra_instants: Optional[Sequence[pd.Timestamp]] = None,
) -> List[pd.Timestamp]:
    """Funding instants in [start, end): always includes 8h UTC boundaries (00/08/16), plus any pair-specific
    instants present in ``extra_instants`` (e.g. 04/12/20 UTC for 4h-settled OKX perpetuals)."""
    if pd.isna(start) or pd.isna(end):
        return []
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    s = s.tz_localize("UTC") if s.tzinfo is None else s.tz_convert("UTC")
    e = e.tz_localize("UTC") if e.tzinfo is None else e.tz_convert("UTC")
    if e <= s:
        return []
    base = [t for t in pd.date_range(s.ceil("8h"), e, freq="8h") if t < e]
    if not extra_instants:
        return base
    lo = bisect.bisect_left(extra_instants, s)
    hi = bisect.bisect_left(extra_instants, e)
    if lo >= hi:
        return base
    insts = set(base)
    insts.update(extra_instants[lo:hi])
    return sorted(insts)


def run_research_backtest(signals: pd.DataFrame, cfg: RiskConfig) -> Dict[str, Any]:
    df = signals.copy().sort_values(["pair", "date"]).reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    pieces: List[pd.DataFrame] = []
    for _, sub in df.groupby("pair", sort=False):
        sub = sub.copy()
        sub["next_open"] = sub["open"].shift(-1)
        sub["next_close"] = sub["close"].shift(-1)
        sub["next_high"] = sub["high"].shift(-1)
        sub["next_low"] = sub["low"].shift(-1)
        # Full-bar return: entry at open[T+1], exit at open[T+2] (next-open-to-next-next-open).
        # This captures overnight gaps while preserving per-bar early-exit semantics.
        sub["next_next_open"] = sub["open"].shift(-2)
        sub["ret_next"] = (sub["next_next_open"] / sub["next_open"].clip(lower=1e-12)) - 1.0
        pieces.append(sub)
    df = pd.concat(pieces, ignore_index=True)
    df["hold_start"], df["hold_end"] = _hold_spans(df)

    # Load funding rates (8h cadence + any 4h settlement timestamps present). Missing pairs fall back to DEFAULT_FUNDING_8H.
    unique_pairs = list(df["pair"].unique())
    funding_panel = _load_funding_panel(unique_pairs)
    pair_funding_times = _funding_times_by_pair(funding_panel)
    total_funding_paid: float = 0.0

    controller = AccountRiskController(cfg)
    prev_weights: Dict[str, float] = {}
    prev_spans: Dict[str, Tuple[Any, Any]] = {}
    stopped_sides: Dict[str, int] = {}
    has_rebal = "rp_rebalance" in df.columns
    use_stop = str(getattr(cfg, "stop_mode", "stateful") or "stateful").strip().lower() != "none"
    equity = 1.0
    rows: List[Dict[str, Any]] = []
    simulated_liquidations = 0
    stop_exits = 0
    liquidation_terminated_at: Any = None
    trades = 0
    for date, group in df.groupby("date", sort=True):
        if liquidation_terminated_at is not None:
            break
        status = controller.update(date, equity)
        g = group.copy()
        if has_rebal:
            for idx_r in g.index:
                p_r = str(g.at[idx_r, "pair"])
                if bool(g.at[idx_r, "rp_rebalance"]):
                    stopped_sides.pop(p_r, None)
                else:
                    w_r = float(g.at[idx_r, "rp_target_weight"] or 0.0)
                    st_s = stopped_sides.get(p_r, 0)
                    if st_s != 0 and int(np.sign(w_r)) == st_s:
                        g.at[idx_r, "rp_target_weight"] = 0.0
        if not status.allow_new_entries:
            g["rp_target_weight"] = 0.0
            g["rp_leverage"] = 1.0
            g["rp_kill_mode"] = status.mode
        elif status.gross_cap is not None:
            gross = float(g["rp_target_weight"].abs().sum())
            if gross > float(status.gross_cap) and gross > 0:
                g["rp_target_weight"] = g["rp_target_weight"] * (float(status.gross_cap) / gross)
            g["rp_leverage"] = np.minimum(g["rp_leverage"].astype(float), float(status.leverage_cap))
            g["rp_kill_mode"] = status.mode

        pnl = 0.0
        stop_exit_turnover = 0.0
        weights_now: Dict[str, float] = {}
        end_weights: Dict[str, float] = {}
        spans: Dict[str, Tuple[Any, Any]] = {}
        for _, row in g.iterrows():
            pair = str(row["pair"])
            weight = float(row.get("rp_target_weight", 0.0) or 0.0)
            weights_now[pair] = weight
            end_weights[pair] = weight
            spans[pair] = (row["hold_start"], row["hold_end"])
            if abs(weight) <= 0 or not np.isfinite(row.get("ret_next", np.nan)):
                continue
            side = 1.0 if weight > 0 else -1.0
            stop = float(row.get("rp_stop_pct", 0.02) or 0.02)
            entry = float(row.get("next_open") or row["close"])
            if entry <= 0:
                entry = float(row["close"])
            if side > 0:
                adverse = (entry - float(row.get("next_low", entry))) / max(entry, 1e-12)
                side_ret = float(row["ret_next"])
            else:
                adverse = (float(row.get("next_high", entry)) - entry) / max(entry, 1e-12)
                side_ret = -float(row["ret_next"])
            if adverse >= float(row.get("rp_liq_distance", 999.0) or 999.0):
                simulated_liquidations += 1
                side_ret = -float(row.get("rp_liq_distance", stop))
                liquidation_terminated_at = date
            elif use_stop and adverse >= stop:
                side_ret = -stop
                stop_exits += 1
                stop_exit_turnover += abs(weight)
                end_weights[pair] = 0.0
                if has_rebal:
                    stopped_sides[pair] = int(np.sign(weight))
            pnl += abs(weight) * side_ret

        for pair, w in prev_weights.items():  # the positions the previous bar set, each over its own span
            if abs(w) < 1e-9:
                continue
            norm = pair.upper().replace(" ", "")
            for instant in _settlements(*prev_spans[pair], pair_funding_times.get(norm)):  # 8h + any 4h pair instants
                fr = funding_panel.get((norm, instant), DEFAULT_FUNDING_8H)
                funding_adj = -w * fr
                pnl += funding_adj
                total_funding_paid -= funding_adj

        all_pairs = set(prev_weights) | set(weights_now)
        turnover = sum(abs(weights_now.get(pair, 0.0) - prev_weights.get(pair, 0.0)) for pair in all_pairs) + stop_exit_turnover
        entry_count = sum(1 for pair in all_pairs if abs(prev_weights.get(pair, 0.0)) <= 1e-12 and abs(weights_now.get(pair, 0.0)) > 1e-12)
        trades += int(entry_count)
        cost = turnover * (float(cfg.fee_rate) + float(cfg.slippage))
        net_ret = pnl - cost
        equity *= max(0.0, 1.0 + net_ret)
        controller.update(date, equity)
        prev_weights, prev_spans = end_weights, spans
        rows.append({
            "date": date,
            "equity": equity,
            "return": net_ret,
            "gross": sum(abs(v) for v in weights_now.values()),
            "net": sum(weights_now.values()),
            "turnover": turnover,
            "risk_mode": status.mode,
        })

    curve = pd.DataFrame(rows)
    equity_series = curve["equity"] if not curve.empty else pd.Series(dtype="float64")
    leverage_dist = (
        signals.loc[signals["rp_target_weight"].abs() > 0, "rp_leverage"]
        .round(2)
        .value_counts()
        .sort_index()
        .to_dict()
    )
    risk_mode_counts = curve["risk_mode"].value_counts().to_dict() if not curve.empty else {}
    total_return = float(equity - 1.0)
    max_dd = _max_drawdown(equity_series)
    return {
        "start_equity": 1.0,
        "end_equity": float(equity),
        "total_return": total_return,
        "total_return_pct": total_return * 100.0,
        "max_drawdown": max_dd,
        "max_drawdown_pct": max_dd * 100.0,
        "profit_over_max_drawdown": float(total_return / max(max_dd, 1e-12)),
        "trades": int(trades),
        "stop_exits": int(stop_exits),
        "simulated_liquidations": int(simulated_liquidations),
        "liquidation_terminated_at": str(liquidation_terminated_at) if liquidation_terminated_at is not None else None,
        "liquidation_rejects": int(signals.get("rp_liq_reject", pd.Series(dtype=bool)).sum()),
        "leverage_distribution": {str(k): int(v) for k, v in leverage_dist.items()},
        "risk_mode_counts": {str(k): int(v) for k, v in risk_mode_counts.items()},
        "avg_gross": float(curve["gross"].mean() if not curve.empty else 0.0),
        "max_gross": float(curve["gross"].max() if not curve.empty else 0.0),
        "avg_turnover": float(curve["turnover"].mean() if not curve.empty else 0.0),
        "total_funding_cost": float(total_funding_paid),
        "periods": int(len(curve)),
        "curve": (
            [
                {"date": str(row["date"]), "equity": float(row["equity"])}
                for _, row in curve[["date", "equity"]].iterrows()
            ]
            if not curve.empty
            else []
        ),
    }


def _require_explicit_window(start: Any, end: Any, caller: str) -> Tuple[pd.Timestamp, pd.Timestamp]:
    if start in (None, "") or end in (None, ""):
        raise ValueError(f"{caller} requires explicit start and end timestamps (silent defaults are disabled)")
    s_ts = _coerce_utc_timestamp(start)
    e_ts = _coerce_utc_timestamp(end)
    if s_ts is None or e_ts is None or e_ts <= s_ts:
        raise ValueError(f"{caller} requires valid window start < end, got start={start!r}, end={end!r}")
    return s_ts, e_ts


def _candidate_expressions_for_audit(
    tag: str,
    *,
    candidate_state: Optional[str | Path],
    n: int,
) -> List[str]:
    if candidate_state is not None:
        p = Path(candidate_state).expanduser()
        if not p.exists():
            return []
    try:
        candidates, _ = load_candidates(tag, candidate_state=candidate_state)
    except (OSError, json.JSONDecodeError, ValueError):
        return []
    return [str(getattr(c, "expression", c)) for c in candidates[: int(n)]]


def rank_backtest(
    *,
    tag: str = DEFAULT_TAG,
    venue: str = "okx",
    timeframe: str = "1h",
    data_venue: str = "auto",
    pairs: Optional[Sequence[str] | str] = None,
    top_k: int = 2,
    min_pairs_for_top_k: Optional[int] = None,
    low_pair_top_k: Optional[int] = None,
    gross_cap: float = 2.0,
    net_cap: Optional[float] = None,
    single_pair_cap: Optional[float] = None,
    risk_profile: str = RISK_PROFILE_AGGRESSIVE,
    n: int = 50,
    start: Optional[str] = None,
    end: Optional[str] = None,
    side_mode: Optional[str] = None,
    min_abs_score_z: Optional[float] = None,
    hold_score_threshold: Optional[float] = None,
    hold_buffer_k: Optional[int] = None,
    stop_mode: Optional[str] = None,
    rebalance_hours: Optional[int] = None,
    rebalance_minutes: Optional[int] = None,
    risk_per_trade: Optional[float] = None,
    leverage_cap: Optional[float] = None,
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
    candidate_state: Optional[str | Path] = None,
    recompute_corr: bool = True,
    window_role: str = "window",
) -> Dict[str, Any]:
    _require_explicit_window(start, end, "rank_backtest")
    tf = normalize_timeframe(timeframe)
    from . import holdout_audit

    if holdout_audit._should_record_look():  # noqa: SLF001
        holdout_audit.record_window_look(
            tag,
            start,
            end,
            source="rank_portfolio.rank_backtest",
            fingerprint_payload={
                "venue": venue,
                "timeframe": tf,
                "n": int(n),
                "risk_profile": risk_profile,
                "candidate_state": str(candidate_state) if candidate_state else None,
                "expressions": _candidate_expressions_for_audit(tag, candidate_state=candidate_state, n=n),
            },
            window_role=window_role,
            top_level=True,
        )
    export_summary = rank_export(
        tag=tag,
        n=n,
        risk_profile=risk_profile,
        venue=venue,
        timeframe=tf,
        data_venue=data_venue,
        pairs=pairs,
        start=start,
        end=end,
        top_k=top_k,
        min_pairs_for_top_k=min_pairs_for_top_k,
        low_pair_top_k=low_pair_top_k,
        gross_cap=gross_cap,
        net_cap=net_cap,
        single_pair_cap=single_pair_cap,
        side_mode=side_mode,
        min_abs_score_z=min_abs_score_z,
        hold_score_threshold=hold_score_threshold,
        hold_buffer_k=hold_buffer_k,
        stop_mode=stop_mode,
        rebalance_hours=rebalance_hours,
        rebalance_minutes=rebalance_minutes,
        risk_per_trade=risk_per_trade,
        leverage_cap=leverage_cap,
        edge_mode=edge_mode,
        edge_lookback_hours=edge_lookback_hours,
        edge_min_periods=edge_min_periods,
        edge_deadband=edge_deadband,
        pair_edge_leverage=pair_edge_leverage,
        pair_edge_deadband=pair_edge_deadband,
        pair_edge_strong_ic=pair_edge_strong_ic,
        pair_edge_very_strong_ic=pair_edge_very_strong_ic,
        pair_edge_weak_cap=pair_edge_weak_cap,
        pair_edge_min_entry_ic=pair_edge_min_entry_ic,
        pair_edge_min_hold_ic=pair_edge_min_hold_ic,
        regime_mode=regime_mode,
        regime_min_edge_ic=regime_min_edge_ic,
        regime_min_pair_edge_ic=regime_min_pair_edge_ic,
        regime_min_pair_count=regime_min_pair_count,
        regime_short_max_market_mom_24h=regime_short_max_market_mom_24h,
        regime_short_max_market_mom_72h=regime_short_max_market_mom_72h,
        regime_max_market_atr_pct=regime_max_market_atr_pct,
        short_max_mom_24h=short_max_mom_24h,
        short_max_mom_72h=short_max_mom_72h,
        long_min_mom_24h=long_min_mom_24h,
        max_entry_atr_pct=max_entry_atr_pct,
        short_max_market_mom_24h=short_max_market_mom_24h,
        short_max_market_mom_72h=short_max_market_mom_72h,
        short_max_market_ma_gap=short_max_market_ma_gap,
        short_exit_mom_24h=short_exit_mom_24h,
        short_exit_mom_72h=short_exit_mom_72h,
        short_exit_market_mom_24h=short_exit_market_mom_24h,
        short_exit_market_ma_gap=short_exit_market_ma_gap,
        exclude_pairs=exclude_pairs,
        candidate_state=candidate_state,
        recompute_corr=recompute_corr,
    )
    signals_path = Path(export_summary["signals"]["all"])
    signals = pd.read_feather(signals_path)
    risk_cfg = RiskConfig.from_profile(
        risk_profile,
        gross_cap=gross_cap,
        net_cap=net_cap,
        top_k=top_k,
        single_pair_cap=single_pair_cap,
        side_mode=side_mode,
        min_abs_score_z=min_abs_score_z,
        hold_score_threshold=hold_score_threshold,
        hold_buffer_k=hold_buffer_k,
        stop_mode=stop_mode,
        rebalance_hours=rebalance_hours,
        rebalance_minutes=rebalance_minutes,
        timeframe=tf,
        risk_per_trade=risk_per_trade,
        leverage_cap=leverage_cap,
        edge_mode=edge_mode,
        edge_lookback_hours=edge_lookback_hours,
        edge_min_periods=edge_min_periods,
        edge_deadband=edge_deadband,
        pair_edge_leverage=pair_edge_leverage,
        pair_edge_deadband=pair_edge_deadband,
        pair_edge_strong_ic=pair_edge_strong_ic,
        pair_edge_very_strong_ic=pair_edge_very_strong_ic,
        pair_edge_weak_cap=pair_edge_weak_cap,
        pair_edge_min_entry_ic=pair_edge_min_entry_ic,
        pair_edge_min_hold_ic=pair_edge_min_hold_ic,
        regime_mode=regime_mode,
        regime_min_edge_ic=regime_min_edge_ic,
        regime_min_pair_edge_ic=regime_min_pair_edge_ic,
        regime_min_pair_count=regime_min_pair_count,
        regime_short_max_market_mom_24h=regime_short_max_market_mom_24h,
        regime_short_max_market_mom_72h=regime_short_max_market_mom_72h,
        regime_max_market_atr_pct=regime_max_market_atr_pct,
        short_max_mom_24h=short_max_mom_24h,
        short_max_mom_72h=short_max_mom_72h,
        long_min_mom_24h=long_min_mom_24h,
        max_entry_atr_pct=max_entry_atr_pct,
        short_max_market_mom_24h=short_max_market_mom_24h,
        short_max_market_mom_72h=short_max_market_mom_72h,
        short_max_market_ma_gap=short_max_market_ma_gap,
        short_exit_mom_24h=short_exit_mom_24h,
        short_exit_mom_72h=short_exit_mom_72h,
        short_exit_market_mom_24h=short_exit_market_mom_24h,
        short_exit_market_ma_gap=short_exit_market_ma_gap,
        exclude_pairs=exclude_pairs,
    )
    result = run_research_backtest(signals, risk_cfg)
    result.update({
        "tag": tag,
        "venue": venue,
        "timeframe": tf,
        "data_venue": export_summary.get("data_venue"),
        "pair_count": export_summary.get("pair_count"),
        "pair_universe": export_summary.get("pair_universe"),
        "top_k": int(top_k),
        "gross_cap": float(gross_cap),
        "net_cap": float(risk_cfg.net_cap),
        "single_pair_cap": float(risk_cfg.single_pair_cap),
        "side_mode": risk_cfg.side_mode,
        "min_abs_score_z": float(risk_cfg.min_abs_score_z),
        "hold_score_threshold": risk_cfg.hold_score_threshold,
        "hold_buffer_k": int(risk_cfg.hold_buffer_k),
        "stop_mode": str(risk_cfg.stop_mode),
        "risk_config": asdict(risk_cfg),
        "rebalance_hours": int(risk_cfg.rebalance_hours),
        "rebalance_minutes": int(risk_cfg.rebalance_minutes),
        "risk_per_trade": float(risk_cfg.risk_per_trade),
        "leverage_cap": float(risk_cfg.leverage_cap),
        "edge_mode": risk_cfg.edge_mode,
        "edge_lookback_hours": int(risk_cfg.edge_lookback_hours),
        "edge_min_periods": int(risk_cfg.edge_min_periods),
        "edge_deadband": float(risk_cfg.edge_deadband),
        "pair_edge_leverage": bool(risk_cfg.pair_edge_leverage),
        "pair_edge_deadband": float(risk_cfg.pair_edge_deadband),
        "pair_edge_strong_ic": float(risk_cfg.pair_edge_strong_ic),
        "pair_edge_very_strong_ic": float(risk_cfg.pair_edge_very_strong_ic),
        "pair_edge_weak_cap": float(risk_cfg.pair_edge_weak_cap),
        "pair_edge_min_entry_ic": float(risk_cfg.pair_edge_min_entry_ic),
        "pair_edge_min_hold_ic": float(risk_cfg.pair_edge_min_hold_ic),
        "regime_mode": risk_cfg.regime_mode,
        "regime_min_edge_ic": float(risk_cfg.regime_min_edge_ic),
        "regime_min_pair_edge_ic": float(risk_cfg.regime_min_pair_edge_ic),
        "regime_min_pair_count": int(risk_cfg.regime_min_pair_count),
        "regime_short_max_market_mom_24h": risk_cfg.regime_short_max_market_mom_24h,
        "regime_short_max_market_mom_72h": risk_cfg.regime_short_max_market_mom_72h,
        "regime_max_market_atr_pct": risk_cfg.regime_max_market_atr_pct,
        "short_max_mom_24h": risk_cfg.short_max_mom_24h,
        "short_max_mom_72h": risk_cfg.short_max_mom_72h,
        "long_min_mom_24h": risk_cfg.long_min_mom_24h,
        "max_entry_atr_pct": risk_cfg.max_entry_atr_pct,
        "short_max_market_mom_24h": risk_cfg.short_max_market_mom_24h,
        "short_max_market_mom_72h": risk_cfg.short_max_market_mom_72h,
        "short_max_market_ma_gap": risk_cfg.short_max_market_ma_gap,
        "short_exit_mom_24h": risk_cfg.short_exit_mom_24h,
        "short_exit_mom_72h": risk_cfg.short_exit_mom_72h,
        "short_exit_market_mom_24h": risk_cfg.short_exit_market_mom_24h,
        "short_exit_market_ma_gap": risk_cfg.short_exit_market_ma_gap,
        "exclude_pairs": list(risk_cfg.exclude_pairs),
        "start": start,
        "end": end,
        "signals": str(signals_path),
        "selected_factors": export_summary["selected_factors"],
        "candidate_source": export_summary.get("selection", {}).get("candidate_source"),
    })
    out = _artifact_dir(tag) / "backtest.json"
    out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def rank_sweep(
    *,
    tag: str = DEFAULT_TAG,
    venue: str = "okx",
    timeframe: str = "1h",
    data_venue: str = "auto",
    pairs: Optional[Sequence[str] | str] = None,
    risk_profile: str = RISK_PROFILE_AGGRESSIVE,
    n: int = 50,
    start: Optional[str] = None,
    end: Optional[str] = None,
    gross_caps: Sequence[float] = (1.0, 2.0, 3.0),
    top_ks: Sequence[int] = (1, 2, 3),
    side_modes: Sequence[str] = ("short",),
    score_thresholds: Sequence[float] = (1.5, 2.0),
    rebalance_hours_values: Sequence[int] = (8, 12, 24),
    rebalance_minutes_values: Optional[Sequence[int]] = None,
    risk_per_trade: Optional[float] = 0.08,
    leverage_cap: Optional[float] = None,
    single_pair_cap: Optional[float] = None,
    net_cap: Optional[float] = None,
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
    candidate_state: Optional[str | Path] = None,
    recompute_corr: bool = True,
    window_role: str = "window",
) -> Dict[str, Any]:
    _require_explicit_window(start, end, "rank_sweep")
    tf = normalize_timeframe(timeframe)
    from . import holdout_audit

    if holdout_audit._should_record_look():  # noqa: SLF001
        holdout_audit.record_window_look(
            tag,
            start,
            end,
            source="rank_portfolio.rank_sweep",
            fingerprint_payload={
                "venue": venue,
                "timeframe": tf,
                "n": int(n),
                "risk_profile": risk_profile,
                "candidate_state": str(candidate_state) if candidate_state else None,
                "expressions": _candidate_expressions_for_audit(tag, candidate_state=candidate_state, n=n),
            },
            window_role=window_role,
            top_level=True,
        )
    feature_venue = str(data_venue or "auto").strip().lower()
    if feature_venue == "auto":
        venue_s = str(venue or "okx").strip().lower()
        feature_venue = "kucoin" if tf == "1h" and venue_s == "okx" else venue_s
    candidates, source = load_candidates(tag, candidate_state=candidate_state)
    state_manifest = _candidate_state_manifest(candidate_state)
    if str(data_venue or "auto").strip().lower() == "auto" and state_manifest.get("data_venue"):
        feature_venue = str(state_manifest.get("data_venue") or feature_venue).strip().lower()
    ok, reason = manifest_matches_profile(state_manifest, {"timeframe": tf})
    if not ok:
        raise ValueError(reason)
    selection_cfg = SelectionConfig(n=int(n))
    rank_cache: Dict[str, np.ndarray] = {}
    rank_cache_report: Dict[str, Any] = {"ranked": 0, "skipped": True}
    if recompute_corr:
        rank_cache, rank_cache_report = build_rank_cache_for_selection(
            tag,
            candidates,
            config=selection_cfg,
            candidate_state=candidate_state,
        )
    selected, selection_report = select_factor_records(candidates, config=selection_cfg, rank_cache=rank_cache)
    selection_report["candidate_source"] = source
    selection_report["rank_cache"] = rank_cache_report
    selection_report["timeframe"] = tf
    selection_report["data_venue"] = feature_venue
    selection_report["candidate_state_manifest"] = state_manifest
    pairs, pair_report = _resolve_rank_pair_universe(
        tag=tag,
        candidate_state=candidate_state,
        timeframe=tf,
        feature_venue=feature_venue,
        pairs=pairs,
    )
    selection_report["pair_universe"] = pair_report

    warmup_cfg = RiskConfig.from_profile(
        risk_profile,
        timeframe=tf,
        edge_mode=edge_mode,
        edge_lookback_hours=edge_lookback_hours,
        edge_min_periods=edge_min_periods,
    )
    load_start, warmup_report = _warmup_start_for_rank_signals(start, warmup_cfg, [f.expression for f in selected])
    feature_panel = load_feature_panel(pairs=pairs, timeframe=tf, data_venue=feature_venue, start=load_start, end=end)
    warmup_report = panel_warmup_report(warmup_report, load_start, feature_panel["date"])
    venue_panel = load_venue_ohlcv(venue=venue, timeframe=tf, pairs=pairs, start=load_start, end=end)
    scores, score_report = compute_ensemble_scores(
        feature_panel,
        selected,
        strict_failclosed=bool(getattr(warmup_cfg, "strict_sidecar_failclosed", True)),
        trading_start=start,
    )
    if int(score_report.get("used_factor_count", 0) or 0) <= 0:
        raise ValueError(f"rank ensemble could not evaluate any selected factors: {score_report.get('errors', [])[:5]}")

    out_dir = _artifact_dir(tag)
    selected_path = out_dir / "selected_factors.json"
    write_selected_factors(selected, selected_path, selection_report)

    rows: List[Dict[str, Any]] = []
    for gross_cap in gross_caps:
        for top_k in top_ks:
            for side_mode in side_modes:
                for threshold in score_thresholds:
                    minutes_iter = list(rebalance_minutes_values or [])
                    if not minutes_iter:
                        minutes_iter = [int(v) * 60 for v in rebalance_hours_values]
                    for rebalance_minutes in minutes_iter:
                        risk_cfg = RiskConfig.from_profile(
                            risk_profile,
                            gross_cap=float(gross_cap),
                            net_cap=net_cap,
                            top_k=int(top_k),
                            single_pair_cap=single_pair_cap,
                            side_mode=side_mode,
                            min_abs_score_z=float(threshold),
                            rebalance_minutes=int(rebalance_minutes),
                            timeframe=tf,
                            risk_per_trade=risk_per_trade,
                            leverage_cap=leverage_cap,
                            edge_mode=edge_mode,
                            edge_lookback_hours=edge_lookback_hours,
                            edge_min_periods=edge_min_periods,
                            edge_deadband=edge_deadband,
                            pair_edge_leverage=pair_edge_leverage,
                            pair_edge_deadband=pair_edge_deadband,
                            pair_edge_strong_ic=pair_edge_strong_ic,
                            pair_edge_very_strong_ic=pair_edge_very_strong_ic,
                            pair_edge_weak_cap=pair_edge_weak_cap,
                            pair_edge_min_entry_ic=pair_edge_min_entry_ic,
                            pair_edge_min_hold_ic=pair_edge_min_hold_ic,
                            regime_mode=regime_mode,
                            regime_min_edge_ic=regime_min_edge_ic,
                            regime_min_pair_edge_ic=regime_min_pair_edge_ic,
                            regime_min_pair_count=regime_min_pair_count,
                            regime_short_max_market_mom_24h=regime_short_max_market_mom_24h,
                            regime_short_max_market_mom_72h=regime_short_max_market_mom_72h,
                            regime_max_market_atr_pct=regime_max_market_atr_pct,
                            short_max_mom_24h=short_max_mom_24h,
                            short_max_mom_72h=short_max_mom_72h,
                            long_min_mom_24h=long_min_mom_24h,
                            max_entry_atr_pct=max_entry_atr_pct,
                            short_max_market_mom_24h=short_max_market_mom_24h,
                            short_max_market_mom_72h=short_max_market_mom_72h,
                            short_max_market_ma_gap=short_max_market_ma_gap,
                            short_exit_mom_24h=short_exit_mom_24h,
                            short_exit_mom_72h=short_exit_mom_72h,
                            short_exit_market_mom_24h=short_exit_market_mom_24h,
                            short_exit_market_ma_gap=short_exit_market_ma_gap,
                            exclude_pairs=exclude_pairs,
                        )
                        signals, signal_report = build_rank_signals(scores, venue_panel, risk_cfg, trading_start=start)
                        result = run_research_backtest(signals, risk_cfg)
                        result.update({
                            "tag": tag,
                            "venue": venue,
                            "timeframe": tf,
                            "data_venue": feature_venue,
                            "top_k": int(top_k),
                            "gross_cap": float(gross_cap),
                            "net_cap": float(risk_cfg.net_cap),
                            "single_pair_cap": float(risk_cfg.single_pair_cap),
                            "side_mode": risk_cfg.side_mode,
                            "min_abs_score_z": float(risk_cfg.min_abs_score_z),
                            "rebalance_hours": int(risk_cfg.rebalance_hours),
                            "rebalance_minutes": int(risk_cfg.rebalance_minutes),
                            "risk_per_trade": float(risk_cfg.risk_per_trade),
                            "leverage_cap": float(risk_cfg.leverage_cap),
                            "edge_mode": risk_cfg.edge_mode,
                            "edge_lookback_hours": int(risk_cfg.edge_lookback_hours),
                            "edge_min_periods": int(risk_cfg.edge_min_periods),
                            "edge_deadband": float(risk_cfg.edge_deadband),
                            "pair_edge_leverage": bool(risk_cfg.pair_edge_leverage),
                            "pair_edge_deadband": float(risk_cfg.pair_edge_deadband),
                            "pair_edge_strong_ic": float(risk_cfg.pair_edge_strong_ic),
                            "pair_edge_very_strong_ic": float(risk_cfg.pair_edge_very_strong_ic),
                            "pair_edge_weak_cap": float(risk_cfg.pair_edge_weak_cap),
                            "pair_edge_min_entry_ic": float(risk_cfg.pair_edge_min_entry_ic),
                            "pair_edge_min_hold_ic": float(risk_cfg.pair_edge_min_hold_ic),
                            "regime_mode": risk_cfg.regime_mode,
                            "regime_min_edge_ic": float(risk_cfg.regime_min_edge_ic),
                            "regime_min_pair_edge_ic": float(risk_cfg.regime_min_pair_edge_ic),
                            "regime_min_pair_count": int(risk_cfg.regime_min_pair_count),
                            "regime_short_max_market_mom_24h": risk_cfg.regime_short_max_market_mom_24h,
                            "regime_short_max_market_mom_72h": risk_cfg.regime_short_max_market_mom_72h,
                            "regime_max_market_atr_pct": risk_cfg.regime_max_market_atr_pct,
                            "short_max_mom_24h": risk_cfg.short_max_mom_24h,
                            "short_max_mom_72h": risk_cfg.short_max_mom_72h,
                            "long_min_mom_24h": risk_cfg.long_min_mom_24h,
                            "max_entry_atr_pct": risk_cfg.max_entry_atr_pct,
                            "short_max_market_mom_24h": risk_cfg.short_max_market_mom_24h,
                            "short_max_market_mom_72h": risk_cfg.short_max_market_mom_72h,
                            "short_max_market_ma_gap": risk_cfg.short_max_market_ma_gap,
                            "short_exit_mom_24h": risk_cfg.short_exit_mom_24h,
                            "short_exit_mom_72h": risk_cfg.short_exit_mom_72h,
                            "short_exit_market_mom_24h": risk_cfg.short_exit_market_mom_24h,
                            "short_exit_market_ma_gap": risk_cfg.short_exit_market_ma_gap,
                            "exclude_pairs": list(risk_cfg.exclude_pairs),
                            "start": start,
                            "end": end,
                            "selected_factors": str(selected_path),
                            "candidate_source": source,
                            "signal_report": signal_report,
                            "signal_warmup": warmup_report,
                        })
                        rows.append(result)
    summary = {
        "tag": tag,
        "venue": venue,
        "timeframe": tf,
        "data_venue": feature_venue,
        "pair_count": len(pairs),
        "pair_universe": pair_report,
        "candidate_state_manifest": state_manifest,
        "start": start,
        "end": end,
        "selected_factors": str(selected_path),
        "selection": selection_report,
        "scores": score_report,
        "signal_warmup": warmup_report,
        "results": rows,
        "best_by_profit_over_dd": max(rows, key=lambda r: r.get("profit_over_max_drawdown", -1e9)) if rows else None,
    }
    out = out_dir / "sweep.json"
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary

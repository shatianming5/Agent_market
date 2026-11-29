"""Equity-curve stability, search/validation gate repair hints, signal behavior fingerprints and the rank profile repair queue.

Split out of the former strategy_loop.py; the strategy_loop package re-exports every name here.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from agent_market import paths as repo_paths
from .config import (
    BEHAVIOR_DUPLICATE_STATUSES, CANDIDATE_RANK_PROFILE, NUMERIC_LIMITS, SIGNAL_WEIGHT_EPSILON,
    STRUCTURAL_RANK_KEYS, StrategyLoopConfig, _as_repo_meta, _coerce_finite_float, _coerce_int,
    _normalize_pair_token, normalize_rank_profile, rank_profile_signature, scaled_gate_values,
)


def _row_candidate(row: Mapping[str, Any]) -> Mapping[str, Any]:
    candidate = row.get("candidate")
    return candidate if isinstance(candidate, Mapping) else {}


def _row_rank_profile(row: Mapping[str, Any]) -> Mapping[str, Any]:
    candidate = _row_candidate(row)
    profile = candidate.get("rank_profile")
    if isinstance(profile, Mapping):
        return profile
    params = row.get("parameters")
    return params if isinstance(params, Mapping) else {}


def _parse_curve_datetime(value: Any) -> Optional[datetime]:
    if hasattr(value, "to_pydatetime"):
        try:
            value = value.to_pydatetime()
        except Exception:
            pass
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        dt = datetime(value.year, value.month, value.day)
    else:
        text = str(value or "").strip()
        if not text:
            return None
        text = text.replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _equity_curve_points(raw_curve: Any) -> list[tuple[datetime, float]]:
    if not isinstance(raw_curve, Sequence) or isinstance(raw_curve, (str, bytes)):
        return []
    points: list[tuple[datetime, float]] = []
    for raw in raw_curve:
        if not isinstance(raw, Mapping):
            continue
        dt = _parse_curve_datetime(raw.get("date"))
        if dt is None:
            continue
        equity = _coerce_finite_float(raw.get("equity"), float("nan"))
        if not math.isfinite(equity) or equity <= 0.0:
            continue
        points.append((dt, float(equity)))
    points.sort(key=lambda item: item[0])
    return points


def _equity_period_summary(period: str, points: Sequence[tuple[datetime, float]]) -> Optional[dict[str, Any]]:
    if len(points) < 2:
        return None
    start_equity = float(points[0][1])
    end_equity = float(points[-1][1])
    profit_pct = (end_equity / max(start_equity, 1e-12) - 1.0) * 100.0
    high = start_equity
    max_dd_pct = 0.0
    for _, equity in points:
        high = max(high, float(equity))
        if high > 0.0:
            max_dd_pct = max(max_dd_pct, (high - float(equity)) / high * 100.0)
    if max_dd_pct <= 1e-9:
        profit_over_dd = 100.0 if profit_pct > 0.0 else -100.0 if profit_pct < 0.0 else 0.0
    else:
        profit_over_dd = profit_pct / max_dd_pct
    return {
        "period": period,
        "start": points[0][0].date().isoformat(),
        "end": points[-1][0].date().isoformat(),
        "points": len(points),
        "profit_pct": round(float(profit_pct), 6),
        "max_drawdown_pct": round(float(max_dd_pct), 6),
        "profit_over_max_drawdown": round(float(profit_over_dd), 6),
    }


def _curve_period_summaries(
    points: Sequence[tuple[datetime, float]],
    *,
    mode: str,
    days: int = 7,
) -> list[dict[str, Any]]:
    if len(points) < 2:
        return []
    grouped: dict[str, list[tuple[datetime, float]]] = {}
    if mode == "month":
        for dt, equity in points:
            key = f"{dt.year:04d}-{dt.month:02d}"
            grouped.setdefault(key, []).append((dt, equity))
    else:
        first_day = points[0][0].date()
        last_day = points[-1][0].date()
        span_days = max(1, int(days))
        for dt, equity in points:
            idx = max(0, (dt.date() - first_day).days // span_days)
            period_start = first_day + timedelta(days=idx * span_days)
            period_end = min(period_start + timedelta(days=span_days - 1), last_day)
            key = f"{period_start.isoformat()}..{period_end.isoformat()}"
            grouped.setdefault(key, []).append((dt, equity))
    summaries: list[dict[str, Any]] = []
    for key, group in grouped.items():
        summary = _equity_period_summary(key, group)
        if summary is not None:
            summaries.append(summary)
    return summaries


def _period_profit_std(periods: Sequence[Mapping[str, Any]]) -> float:
    profits = [_coerce_finite_float(period.get("profit_pct"), 0.0) for period in periods]
    if len(profits) <= 1:
        return 0.0
    mean = sum(profits) / len(profits)
    variance = sum((value - mean) ** 2 for value in profits) / len(profits)
    return math.sqrt(max(0.0, variance))


def _curve_regime_stability(stage_result: Mapping[str, Any]) -> dict[str, Any]:
    points = _equity_curve_points(stage_result.get("curve"))
    if len(points) < 2:
        return {}
    subwindows = _curve_period_summaries(points, mode="fixed_days", days=7)
    if not subwindows:
        return {}
    months = _curve_period_summaries(points, mode="month")
    positive_subwindows = sum(1 for period in subwindows if _coerce_finite_float(period.get("profit_pct"), 0.0) > 0.0)
    positive_months = sum(1 for period in months if _coerce_finite_float(period.get("profit_pct"), 0.0) > 0.0)
    worst_subwindow = min(subwindows, key=lambda period: _coerce_finite_float(period.get("profit_pct"), 0.0))
    best_subwindow = max(subwindows, key=lambda period: _coerce_finite_float(period.get("profit_pct"), 0.0))
    worst_month = min(months, key=lambda period: _coerce_finite_float(period.get("profit_pct"), 0.0)) if months else {}
    best_month = max(months, key=lambda period: _coerce_finite_float(period.get("profit_pct"), 0.0)) if months else {}
    profit_std = _period_profit_std(subwindows)
    worst_profit = _coerce_finite_float(worst_subwindow.get("profit_pct"), 0.0)
    positive_ratio = positive_subwindows / max(len(subwindows), 1)
    score = positive_ratio * 100.0 + worst_profit - profit_std
    return {
        "version": "equity-curve-regime-stability-v1",
        "source": "rank_equity_curve",
        "subwindow_days": 7,
        "subwindow_count": len(subwindows),
        "positive_subwindows": positive_subwindows,
        "positive_subwindow_ratio": round(float(positive_ratio), 6),
        "worst_subwindow_profit_pct": round(float(worst_profit), 6),
        "best_subwindow_profit_pct": best_subwindow.get("profit_pct"),
        "profit_std": round(float(profit_std), 6),
        "max_subwindow_drawdown_pct": round(
            max(_coerce_finite_float(period.get("max_drawdown_pct"), 0.0) for period in subwindows),
            6,
        ),
        "worst_subwindow_profit_over_max_drawdown": worst_subwindow.get("profit_over_max_drawdown"),
        "worst_subwindow": worst_subwindow,
        "best_subwindow": best_subwindow,
        "subwindows": subwindows,
        "month_count": len(months),
        "positive_months": positive_months,
        "positive_month_ratio": round(float(positive_months / max(len(months), 1)), 6) if months else None,
        "worst_month": worst_month,
        "best_month": best_month,
        "months": months,
        "score": round(float(score), 6),
    }


def _clamp_numeric(key: str, value: Any) -> Any:
    if key not in NUMERIC_LIMITS:
        return value
    lo, hi = NUMERIC_LIMITS[key]
    if isinstance(lo, int) and isinstance(hi, int):
        return int(max(lo, min(hi, int(round(float(value))))))
    return float(max(float(lo), min(float(hi), float(value))))


def _stage_metrics_from_row(row: Mapping[str, Any], stage: str = "search") -> dict[str, Any]:
    windows = row.get("window_metrics") if isinstance(row.get("window_metrics"), Mapping) else {}
    payload = windows.get(stage) if isinstance(windows.get(stage), Mapping) else {}
    for key in ("research_metrics", "metrics"):
        metrics = payload.get(key) if isinstance(payload.get(key), Mapping) else {}
        if metrics:
            return dict(metrics)
    for key in ("research_metrics", "metrics"):
        metrics = row.get(key) if isinstance(row.get(key), Mapping) else {}
        if metrics:
            return dict(metrics)
    return {}


def _search_gate_repair_hints(rows: Sequence[Mapping[str, Any]], config: StrategyLoopConfig) -> dict[str, Any]:
    gates = scaled_gate_values(config, config.search_timerange)
    min_trades = int(gates["min_trades"])
    min_pdd = float(gates["min_profit_over_dd"])
    near_misses: list[dict[str, Any]] = []
    near_pdd_misses: list[dict[str, Any]] = []
    high_trade_low_quality: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        profile = _row_rank_profile(row)
        metrics = _stage_metrics_from_row(row, "search")
        if not profile or not metrics:
            continue
        trades = _coerce_int(metrics.get("trades"), 0)
        pdd = _coerce_finite_float(metrics.get("profit_over_max_drawdown"), 0.0)
        profit = _coerce_finite_float(metrics.get("profit_pct"), 0.0)
        drawdown = _coerce_finite_float(metrics.get("max_drawdown_pct"), 0.0)
        compact = {
            "iteration": row.get("iteration"),
            "name": (_row_candidate(row) or {}).get("name"),
            "trades": trades,
            "trades_gap": max(0, min_trades - trades),
            "profit_over_max_drawdown": pdd,
            "profit_pct": profit,
            "max_drawdown_pct": drawdown,
            "search_signal_dir": (
                (row.get("window_metrics") or {}).get("search", {}).get("signal_dir")
                if isinstance(row.get("window_metrics"), Mapping)
                and isinstance((row.get("window_metrics") or {}).get("search"), Mapping)
                else None
            ),
            "rank_profile": dict(profile),
        }
        if trades < min_trades and pdd >= min_pdd and profit > 0:
            near_misses.append(compact)
        if trades >= min_trades and profit > 0 and pdd < min_pdd and pdd >= min_pdd * 0.75:
            compact["profit_over_max_drawdown_gap"] = min_pdd - pdd
            near_pdd_misses.append(compact)
        if trades >= min_trades and pdd < min_pdd:
            high_trade_low_quality.append(compact)
    near_misses.sort(key=lambda item: (int(item["trades_gap"]), -float(item["profit_over_max_drawdown"])))
    near_pdd_misses.sort(key=lambda item: (float(item["profit_over_max_drawdown_gap"]), -float(item["profit_pct"])))
    high_trade_low_quality.sort(
        key=lambda item: (
            float(item["profit_over_max_drawdown"]),
            float(item["profit_pct"]),
            int(item["trades"]),
        ),
        reverse=True,
    )
    hints: list[str] = []
    if near_misses:
        hints.append(
            "Best search near-misses are profitable with adequate profit/drawdown but too few trades; prefer tiny participation increases."
        )
    if high_trade_low_quality:
        hints.append(
            "High-trade attempts cleared trade count but damaged profit/drawdown; combine participation repairs with quality controls instead of broad cadence cuts."
        )
    if near_pdd_misses:
        hints.append(
            "Best search near-misses cleared trade count and profit but missed profit/drawdown; prefer tiny quality repairs around those anchors."
        )
    return {
        "search_gates": gates,
        "near_miss_trade_gate": near_misses[:5],
        "near_miss_profit_drawdown_gate": near_pdd_misses[:5],
        "high_trade_low_quality": high_trade_low_quality[:5],
        "recommended_repair_order": [
            "lower min_abs_score_z by 0.01-0.03 from a high-P/DD anchor",
            "try top_k+1 with a conservative z threshold before cutting rebalance_hours",
            "loosen short momentum entry filters by only 0.002-0.006 when trades are just below gate",
            "avoid repeating pure rebalance_hours=4 if it already cleared trades but failed profit/drawdown",
        ],
        "notes": hints,
    }


def _validation_gate_repair_hints(rows: Sequence[Mapping[str, Any]], config: StrategyLoopConfig) -> dict[str, Any]:
    gates = scaled_gate_values(config, config.validation_timerange)
    min_trades = int(gates["min_trades"])
    min_pdd = float(gates["min_profit_over_dd"])
    validation_pdd_failures: list[dict[str, Any]] = []
    validation_losses: list[dict[str, Any]] = []
    validation_passed: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        profile = _row_rank_profile(row)
        if not profile:
            continue
        windows = row.get("window_metrics") if isinstance(row.get("window_metrics"), Mapping) else {}
        search_window = windows.get("search") if isinstance(windows.get("search"), Mapping) else {}
        validation_window = windows.get("validation") if isinstance(windows.get("validation"), Mapping) else {}
        if search_window.get("constraints_ok") is not True or not validation_window:
            continue
        validation_metrics = _stage_metrics_from_row(row, "validation")
        search_metrics = _stage_metrics_from_row(row, "search")
        if not validation_metrics:
            continue
        trades = _coerce_int(validation_metrics.get("trades"), 0)
        pdd = _coerce_finite_float(validation_metrics.get("profit_over_max_drawdown"), 0.0)
        profit = _coerce_finite_float(validation_metrics.get("profit_pct"), 0.0)
        drawdown = _coerce_finite_float(validation_metrics.get("max_drawdown_pct"), 0.0)
        search_pdd = _coerce_finite_float(search_metrics.get("profit_over_max_drawdown"), 0.0)
        stability = validation_window.get("regime_stability") if isinstance(validation_window.get("regime_stability"), Mapping) else {}
        stability_summary = {
            key: stability.get(key)
            for key in (
                "score",
                "subwindow_count",
                "positive_subwindows",
                "positive_subwindow_ratio",
                "worst_subwindow_profit_pct",
                "best_subwindow_profit_pct",
                "profit_std",
                "max_subwindow_drawdown_pct",
                "worst_subwindow_profit_over_max_drawdown",
                "worst_subwindow",
                "best_subwindow",
                "month_count",
                "positive_month_ratio",
                "worst_month",
                "best_month",
            )
            if stability.get(key) not in (None, {}, [])
        }
        compact = {
            "iteration": row.get("iteration"),
            "name": (_row_candidate(row) or {}).get("name"),
            "validation_trades": trades,
            "validation_trades_gap": max(0, min_trades - trades),
            "validation_profit_over_max_drawdown": pdd,
            "validation_profit_over_max_drawdown_gap": min_pdd - pdd,
            "validation_profit_pct": profit,
            "validation_max_drawdown_pct": drawdown,
            "search_signal_dir": search_window.get("signal_dir"),
            "validation_signal_dir": validation_window.get("signal_dir"),
            "search_profit_over_max_drawdown": search_pdd,
            "search_profit_pct": _coerce_finite_float(search_metrics.get("profit_pct"), 0.0),
            "violations": validation_window.get("violations") or row.get("violations") or [],
            "rank_profile": dict(profile),
        }
        if stability_summary:
            compact["validation_regime_stability"] = stability_summary
        if validation_window.get("constraints_ok") is True:
            validation_passed.append(compact)
            continue
        if trades < min_trades or pdd < min_pdd:
            validation_pdd_failures.append(compact)
        if profit <= 0.0:
            validation_losses.append(compact)

    validation_pdd_failures.sort(
        key=lambda item: (
            float(item["validation_profit_over_max_drawdown"]),
            float(item["validation_profit_pct"]),
            float(item["search_profit_over_max_drawdown"]),
        ),
        reverse=True,
    )
    validation_losses.sort(
        key=lambda item: (
            float(item["search_profit_over_max_drawdown"]),
            float(item["validation_profit_pct"]),
        ),
        reverse=True,
    )
    validation_passed.sort(
        key=lambda item: (
            float(item["validation_profit_over_max_drawdown"]),
            float(item["validation_profit_pct"]),
            int(item["validation_trades"]),
        ),
        reverse=True,
    )
    notes: list[str] = []
    if validation_pdd_failures:
        notes.append(
            "At least one candidate cleared search gates but failed validation P/DD; prioritize out-of-time robustness before more search tuning."
        )
    if validation_losses:
        notes.append(
            "At least one search-pass candidate lost money in validation; prefer regime, market-momentum, ATR, and breadth controls."
        )
    return {
        "validation_gates": gates,
        "validation_passed": validation_passed[:5],
        "validation_profit_drawdown_fail": validation_pdd_failures[:5],
        "validation_loss_after_search_pass": validation_losses[:5],
        "recommended_repair_order": [
            "enable hq regime filters with minimum edge and market-momentum caps",
            "if the best validation-fail repair is close but below min_trades, recover trades with top_k+1 or z-0.01 around that anchor",
            "tighten min_abs_score_z by 0.02-0.05 around the search-pass validation-fail anchor",
            "reduce top_k or market/ATR exposure before reducing risk sizing alone",
            "do not keep optimizing search P/DD while validation P/DD is negative",
        ],
        "notes": notes,
    }


def _resolve_signal_file(raw_signal_dir: Any) -> Optional[Path]:
    raw = str(raw_signal_dir or "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = repo_paths.resolve_repo_path(raw)
    if path.is_dir():
        path = path / "all.feather"
    return path if path.exists() else None


def _pair_pnl_order_from_signal_dir(raw_signal_dir: Any, anchor_profile: Mapping[str, Any]) -> list[tuple[str, float]]:
    signal_path = _resolve_signal_file(raw_signal_dir)
    if signal_path is None:
        return []
    try:
        import numpy as np
        import pandas as pd
    except Exception:
        return []
    try:
        df = pd.read_feather(signal_path)
    except Exception:
        return []
    required = {"date", "pair", "open", "high", "low", "close", "rp_target_weight", "rp_stop_pct"}
    if not required.issubset(set(df.columns)):
        return []
    try:
        df = df.copy().sort_values(["pair", "date"]).reset_index(drop=True)
        df["date"] = pd.to_datetime(df["date"], utc=True)
    except Exception:
        return []

    pieces = []
    for _, sub in df.groupby("pair", sort=False):
        sub = sub.copy()
        sub["next_open"] = sub["open"].shift(-1)
        sub["next_high"] = sub["high"].shift(-1)
        sub["next_low"] = sub["low"].shift(-1)
        sub["next_next_open"] = sub["open"].shift(-2)
        sub["ret_next"] = (sub["next_next_open"] / sub["next_open"].clip(lower=1e-12)) - 1.0
        pieces.append(sub)
    if not pieces:
        return []

    scored: list[tuple[str, float]] = []
    prev_weights: dict[str, float] = {}
    fee_rate = _coerce_finite_float(anchor_profile.get("fee_rate"), 0.0004)
    slippage = _coerce_finite_float(anchor_profile.get("slippage"), 0.0003)
    for _, group in pd.concat(pieces, ignore_index=True).sort_values(["date", "pair"]).groupby("date", sort=True):
        weights_now: dict[str, float] = {}
        for _, row in group.iterrows():
            pair = str(row["pair"])
            weight = float(row.get("rp_target_weight", 0.0) or 0.0)
            weights_now[pair] = weight
            pnl = 0.0
            ret_next = row.get("ret_next")
            if abs(weight) > 0.0 and np.isfinite(ret_next):
                entry = float(row.get("next_open") or row.get("close") or 0.0)
                if entry <= 0.0:
                    entry = float(row.get("close") or 0.0)
                side = 1.0 if weight > 0.0 else -1.0
                if side > 0.0:
                    adverse = (entry - float(row.get("next_low", entry))) / max(entry, 1e-12)
                    side_ret = float(ret_next)
                else:
                    adverse = (float(row.get("next_high", entry)) - entry) / max(entry, 1e-12)
                    side_ret = -float(ret_next)
                stop = float(row.get("rp_stop_pct") or 0.02)
                if adverse >= stop:
                    side_ret = -stop
                pnl = abs(weight) * side_ret
            cost = abs(weight - prev_weights.get(pair, 0.0)) * (fee_rate + slippage)
            if abs(weight) > 0.0 or cost > 0.0:
                scored.append((pair, pnl - cost))
        prev_weights = weights_now
    if not scored:
        return []

    pair_pnl: dict[str, float] = {}
    for pair, pnl in scored:
        norm = _normalize_pair_token(pair)
        if norm:
            pair_pnl[norm] = pair_pnl.get(norm, 0.0) + float(pnl)
    return sorted(pair_pnl.items(), key=lambda item: item[1])


def _pair_loss_order_from_signal_dir(raw_signal_dir: Any, anchor_profile: Mapping[str, Any]) -> list[str]:
    return [pair for pair, pnl in _pair_pnl_order_from_signal_dir(raw_signal_dir, anchor_profile) if pnl < 0.0]


def _search_pair_focus_repairs(
    anchor: Mapping[str, Any],
    anchor_profile: Mapping[str, Any],
    config: StrategyLoopConfig,
) -> list[tuple[str, str, dict[str, Any], str, dict[str, Any]]]:
    pair_pnl = _pair_pnl_order_from_signal_dir(anchor.get("search_signal_dir"), anchor_profile)
    if not pair_pnl:
        return []
    existing_pairs = set(_merged_excluded_pairs(anchor_profile, []))
    profitable_pairs = [pair for pair, pnl in sorted(pair_pnl, key=lambda item: item[1], reverse=True) if pnl > 0.0]
    loss_pairs = [pair for pair, pnl in pair_pnl if pnl < 0.0 and pair not in existing_pairs]
    focus_pairs = [pair for pair in profitable_pairs if pair not in existing_pairs][:3]
    if len(focus_pairs) < 2 or not loss_pairs:
        return []

    anchor_top_k = _coerce_int(anchor_profile.get("top_k"), 2)
    focus_top_k = max(1, min(anchor_top_k, len(focus_pairs)))
    anchor_z = _coerce_finite_float(anchor_profile.get("min_abs_score_z"), 1.5)
    lowered_z = max(0.5, min(anchor_z - 0.05, 1.2))
    excluded = _merged_excluded_pairs(anchor_profile, loss_pairs)
    pnl_summary = {
        "profitable_pairs": focus_pairs,
        "loss_pairs": loss_pairs,
        "pair_pnl": {pair: round(float(pnl), 8) for pair, pnl in pair_pnl},
    }
    specs: list[tuple[str, str, dict[str, Any], str, dict[str, Any]]] = [
        (
            f"search_pair_focus_top{focus_top_k}",
            "search_pair_focus_exclude_loss_pairs",
            {"exclude_pairs": excluded, "top_k": focus_top_k},
            f"focus search exposure on profitable pair path(s) {', '.join(focus_pairs)} and exclude search loss pair(s)",
            pnl_summary,
        )
    ]
    if lowered_z < anchor_z:
        specs.append(
            (
                f"search_pair_focus_top{focus_top_k}_z{int(round(lowered_z * 100)):03d}",
                "search_pair_focus_threshold_repair",
                {"exclude_pairs": excluded, "top_k": focus_top_k, "min_abs_score_z": lowered_z},
                "pair the search pair-focus repair with a lower z threshold to recover trade count after narrowing the pair path",
                pnl_summary,
            )
        )
    return specs


def _signal_activity_summary_from_signal_dir(raw_signal_dir: Any) -> dict[str, Any]:
    signal_path = _resolve_signal_file(raw_signal_dir)
    if signal_path is None:
        return {}
    try:
        import pandas as pd
    except Exception:
        return {}
    try:
        df = pd.read_feather(signal_path)
    except Exception:
        return {}
    required = {"date", "pair", "rp_target_weight"}
    if not required.issubset(set(df.columns)):
        return {}
    try:
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"], utc=True)
        weights = pd.to_numeric(df["rp_target_weight"], errors="coerce").fillna(0.0).abs()
    except Exception:
        return {}
    if df.empty:
        return {}

    active = df[weights > 0.0]
    days = df["date"].dt.floor("D")
    total_days = int(days.nunique())
    active_days = int(active["date"].dt.floor("D").nunique()) if not active.empty else 0
    active_rows = int(len(active))
    active_pairs = int(active["pair"].astype(str).nunique()) if not active.empty else 0
    pair_counts = active["pair"].astype(str).value_counts() if not active.empty else None
    top_pair_share = (
        float(pair_counts.iloc[0] / active_rows) if pair_counts is not None and active_rows > 0 else 0.0
    )
    return {
        "total_days": total_days,
        "active_days": active_days,
        "active_day_ratio": float(active_days / total_days) if total_days > 0 else 0.0,
        "active_rows": active_rows,
        "active_pairs": active_pairs,
        "top_pair_active_share": top_pair_share,
    }


def _stable_hash_payload(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _count_overlap(first: Mapping[str, Any], second: Mapping[str, Any]) -> float:
    a = {str(k): _coerce_int(v, 0) for k, v in first.items()}
    b = {str(k): _coerce_int(v, 0) for k, v in second.items()}
    denom = max(sum(a.values()), sum(b.values()), 1)
    overlap = sum(min(a.get(key, 0), b.get(key, 0)) for key in set(a) | set(b))
    return float(overlap / denom)


def _ratio_close(first: Any, second: Any) -> float:
    a = abs(_coerce_finite_float(first, 0.0))
    b = abs(_coerce_finite_float(second, 0.0))
    denom = max(a, b, 1.0)
    return float(min(a, b) / denom)


def _signal_behavior_fingerprint_from_signal_dir(raw_signal_dir: Any) -> dict[str, Any]:
    signal_path = _resolve_signal_file(raw_signal_dir)
    if signal_path is None:
        return {}
    try:
        import pandas as pd
    except Exception:
        return {}
    try:
        df = pd.read_feather(signal_path)
    except Exception:
        return {}
    required = {"date", "pair", "rp_target_weight"}
    if not required.issubset(set(df.columns)):
        return {}
    try:
        df = df[["date", "pair", "rp_target_weight"]].copy()
        df["date"] = pd.to_datetime(df["date"], utc=True)
        df["pair"] = df["pair"].map(_normalize_pair_token)
        df["rp_target_weight"] = pd.to_numeric(df["rp_target_weight"], errors="coerce").fillna(0.0)
        df = df.dropna(subset=["date"])
        df = df[df["pair"].astype(str) != ""]
        if df.empty:
            return {}
        df = df.sort_values(["pair", "date"]).reset_index(drop=True)
        df["weight_q"] = df["rp_target_weight"].round(8)
        df["active"] = df["weight_q"].abs() > SIGNAL_WEIGHT_EPSILON
        df["date_key"] = df["date"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        df["day_key"] = df["date"].dt.floor("D").dt.strftime("%Y-%m-%d")
        previous = df.groupby("pair", sort=False)["weight_q"].shift().fillna(0.0)
        df["weight_changed"] = (df["weight_q"] - previous).abs() > SIGNAL_WEIGHT_EPSILON
    except Exception:
        return {}

    active = df[df["active"]]
    total_rows = int(len(df))
    total_days = int(df["day_key"].nunique())
    active_rows = int(len(active))
    active_days = int(active["day_key"].nunique()) if active_rows else 0
    active_pairs = int(active["pair"].nunique()) if active_rows else 0
    changed_rows = int(df["weight_changed"].sum())
    active_changed_rows = int((df["weight_changed"] & df["active"]).sum())
    pair_counts = (
        {str(k): int(v) for k, v in active["pair"].value_counts(sort=False).sort_index().items()}
        if active_rows
        else {}
    )
    daily_active_counts = (
        {str(k): int(v) for k, v in active["day_key"].value_counts(sort=False).sort_index().items()}
        if active_rows
        else {}
    )
    daily_change_counts = (
        {str(k): int(v) for k, v in df[df["weight_changed"]]["day_key"].value_counts(sort=False).sort_index().items()}
        if changed_rows
        else {}
    )

    action_records: list[tuple[str, str, float]] = []
    path_records: list[tuple[str, str, int]] = []
    if active_rows:
        for row in active[["date_key", "pair", "weight_q"]].itertuples(index=False):
            weight = float(row.weight_q)
            action_records.append((str(row.date_key), str(row.pair), round(weight, 8)))
            path_records.append((str(row.date_key), str(row.pair), 1 if weight > 0.0 else -1))

    distribution_payload = {
        "active_rows": active_rows,
        "active_days": active_days,
        "active_pairs": active_pairs,
        "target_weight_changed_rows": changed_rows,
        "active_target_weight_changed_rows": active_changed_rows,
        "pair_counts": pair_counts,
        "daily_active_counts": daily_active_counts,
        "daily_change_counts": daily_change_counts,
    }
    return {
        "version": "signal-behavior-fingerprint-v1",
        "signal_file": _as_repo_meta(signal_path),
        "total_rows": total_rows,
        "total_days": total_days,
        "active_rows": active_rows,
        "active_days": active_days,
        "active_day_ratio": float(active_days / total_days) if total_days > 0 else 0.0,
        "active_pairs": active_pairs,
        "target_weight_changed_rows": changed_rows,
        "active_target_weight_changed_rows": active_changed_rows,
        "pair_counts": pair_counts,
        "daily_active_counts": daily_active_counts,
        "daily_change_counts": daily_change_counts,
        "action_signature": _stable_hash_payload(action_records),
        "path_signature": _stable_hash_payload(path_records),
        "distribution_signature": _stable_hash_payload(distribution_payload),
    }


def _signal_behavior_duplicate(
    current: Mapping[str, Any],
    prior: Mapping[str, Any],
    *,
    min_similarity: float = 0.95,
) -> Optional[dict[str, Any]]:
    if not current or not prior:
        return None
    active_rows = _coerce_int(current.get("active_rows"), 0)
    prior_active_rows = _coerce_int(prior.get("active_rows"), 0)
    if active_rows <= 0 or prior_active_rows <= 0:
        return None
    if str(current.get("action_signature") or "") and current.get("action_signature") == prior.get("action_signature"):
        return {"status": "duplicate", "reason": "exact target-weight action signature match", "similarity": 1.0}
    if str(current.get("path_signature") or "") and current.get("path_signature") == prior.get("path_signature"):
        return {"status": "no_op", "reason": "same active date/pair/side signal path", "similarity": 1.0}
    if str(current.get("distribution_signature") or "") and current.get("distribution_signature") == prior.get("distribution_signature"):
        return {"status": "near_duplicate", "reason": "same aggregate signal distribution", "similarity": 1.0}

    row_ratio = _ratio_close(active_rows, prior_active_rows)
    day_ratio = _ratio_close(current.get("active_days"), prior.get("active_days"))
    pair_ratio = _ratio_close(current.get("active_pairs"), prior.get("active_pairs"))
    change_ratio = _ratio_close(current.get("target_weight_changed_rows"), prior.get("target_weight_changed_rows"))
    pair_overlap = _count_overlap(
        current.get("pair_counts") if isinstance(current.get("pair_counts"), Mapping) else {},
        prior.get("pair_counts") if isinstance(prior.get("pair_counts"), Mapping) else {},
    )
    daily_overlap = _count_overlap(
        current.get("daily_active_counts") if isinstance(current.get("daily_active_counts"), Mapping) else {},
        prior.get("daily_active_counts") if isinstance(prior.get("daily_active_counts"), Mapping) else {},
    )
    similarity = min(row_ratio, day_ratio, max(0.0, pair_ratio), change_ratio, pair_overlap, daily_overlap)
    if (
        similarity >= float(min_similarity)
        and pair_overlap >= float(min_similarity)
        and daily_overlap >= float(min_similarity)
        and row_ratio >= float(min_similarity)
    ):
        return {
            "status": "near_duplicate",
            "reason": "near-identical active rows, active days, pair counts, and daily activity",
            "similarity": float(similarity),
            "components": {
                "active_rows_ratio": row_ratio,
                "active_days_ratio": day_ratio,
                "active_pairs_ratio": pair_ratio,
                "target_weight_changed_rows_ratio": change_ratio,
                "pair_count_overlap": pair_overlap,
                "daily_active_overlap": daily_overlap,
            },
        }
    return None


def _stage_signal_fingerprint_from_window(window: Mapping[str, Any]) -> dict[str, Any]:
    existing = window.get("signal_fingerprint")
    if isinstance(existing, Mapping) and existing:
        return dict(existing)
    return _signal_behavior_fingerprint_from_signal_dir(window.get("signal_dir"))


def _row_stage_signal_fingerprint(row: Mapping[str, Any], stage: str = "validation") -> dict[str, Any]:
    stored = row.get("signal_fingerprints") if isinstance(row.get("signal_fingerprints"), Mapping) else {}
    if isinstance(stored.get(stage), Mapping) and stored.get(stage):
        return dict(stored[stage])
    windows = row.get("window_metrics") if isinstance(row.get("window_metrics"), Mapping) else {}
    window = windows.get(stage) if isinstance(windows.get(stage), Mapping) else {}
    if not window:
        return {}
    return _stage_signal_fingerprint_from_window(window)


def _compact_signal_fingerprint(fp: Mapping[str, Any]) -> dict[str, Any]:
    if not fp:
        return {}
    return {
        key: fp.get(key)
        for key in (
            "version",
            "signal_file",
            "active_rows",
            "active_days",
            "active_day_ratio",
            "active_pairs",
            "target_weight_changed_rows",
            "active_target_weight_changed_rows",
            "pair_counts",
            "daily_active_counts",
            "action_signature",
            "path_signature",
            "distribution_signature",
        )
        if key in fp
    }


def _validation_activity_coverage_repairs(
    anchor: Mapping[str, Any],
    anchor_profile: Mapping[str, Any],
) -> list[tuple[str, str, dict[str, Any], str, dict[str, Any]]]:
    summary = _signal_activity_summary_from_signal_dir(anchor.get("validation_signal_dir"))
    total_days = _coerce_int(summary.get("total_days") if summary else None, 0)
    active_days = _coerce_int(summary.get("active_days") if summary else None, 0)
    if total_days < 14:
        return []
    min_active_days = max(10, int(math.ceil(total_days * 0.5)))
    if active_days >= min_active_days:
        return []

    anchor_top_k = _coerce_int(anchor_profile.get("top_k"), 2)
    anchor_rebalance = _coerce_int(anchor_profile.get("rebalance_hours"), 6)
    regime_pair_count = _coerce_int(anchor_profile.get("regime_min_pair_count"), 0)
    regime_edge = _coerce_finite_float(anchor_profile.get("regime_min_edge_ic"), 0.0)
    regime_pair_edge = _coerce_finite_float(anchor_profile.get("regime_min_pair_edge_ic"), 0.0)
    regime_market_mom = _coerce_finite_float(anchor_profile.get("regime_short_max_market_mom_24h"), 0.03)
    regime_atr = _coerce_finite_float(anchor_profile.get("regime_max_market_atr_pct"), 0.04)

    specs: list[tuple[str, str, dict[str, Any], str, dict[str, Any]]] = []
    if regime_pair_count > 1:
        specs.append(
            (
                "validation_activity_regime_pair_count_minus_1",
                "validation_activity_regime_coverage_repair",
                {"regime_min_pair_count": regime_pair_count - 1},
                "broaden eligible regimes after validation passed but active-day coverage was narrow",
                summary,
            )
        )
    if regime_edge > 0.0 or regime_pair_edge > 0.0:
        specs.append(
            (
                "validation_activity_regime_edge_minus_005",
                "validation_activity_regime_coverage_repair",
                {
                    "regime_min_edge_ic": max(0.0, regime_edge - 0.005),
                    "regime_min_pair_edge_ic": max(0.0, regime_pair_edge - 0.005),
                },
                "lower regime edge floors slightly to test whether the validation pass is over-filtered",
                summary,
            )
        )
    specs.extend(
        [
            (
                "validation_activity_regime_market_mom_plus_005",
                "validation_activity_market_coverage_repair",
                {"regime_short_max_market_mom_24h": regime_market_mom + 0.005},
                "allow marginally stronger broad-market momentum when validation activity is sparse",
                summary,
            ),
            (
                "validation_activity_regime_atr_plus_005",
                "validation_activity_market_coverage_repair",
                {"regime_max_market_atr_pct": regime_atr + 0.005},
                "allow a slightly wider market ATR regime before changing pair exclusions",
                summary,
            ),
            (
                "validation_activity_topk_plus_1",
                "validation_activity_breadth_repair",
                {"top_k": min(10, anchor_top_k + 1)},
                "add one rank slot to improve temporal coverage from a validation-passed anchor",
                summary,
            ),
            (
                "validation_activity_rebalance_minus_1",
                "validation_activity_cadence_repair",
                {"rebalance_hours": max(1, anchor_rebalance - 1)},
                "increase cadence by one hour step to test whether narrow validation coverage is a cadence artifact",
                summary,
            ),
        ]
    )
    return specs


def _validation_stability_repairs(
    anchor: Mapping[str, Any],
    anchor_profile: Mapping[str, Any],
) -> list[tuple[str, str, dict[str, Any], str, dict[str, Any]]]:
    stability = anchor.get("validation_regime_stability")
    if not isinstance(stability, Mapping):
        return []
    subwindow_count = _coerce_int(stability.get("subwindow_count"), 0)
    if subwindow_count < 2:
        return []
    positive_ratio = _coerce_finite_float(stability.get("positive_subwindow_ratio"), 1.0)
    worst_profit = _coerce_finite_float(stability.get("worst_subwindow_profit_pct"), 0.0)
    profit_std = _coerce_finite_float(stability.get("profit_std"), 0.0)
    max_subwindow_dd = _coerce_finite_float(stability.get("max_subwindow_drawdown_pct"), 0.0)
    if positive_ratio >= 0.75 and worst_profit >= 0.0 and max_subwindow_dd <= 8.0:
        return []

    anchor_z = _coerce_finite_float(anchor_profile.get("min_abs_score_z"), 1.5)
    anchor_atr = _coerce_finite_float(anchor_profile.get("max_entry_atr_pct"), 0.05)
    anchor_pair_hold = _coerce_finite_float(anchor_profile.get("pair_edge_min_hold_ic"), 0.0)
    anchor_regime_pair_count = _coerce_int(anchor_profile.get("regime_min_pair_count"), 0)
    anchor_side = str(anchor_profile.get("side_mode") or "short").strip().lower()
    regime_mode = str(anchor_profile.get("regime_mode") or "").strip().lower()
    summary = dict(stability)
    specs: list[tuple[str, str, dict[str, Any], str, dict[str, Any]]] = []
    if anchor_side in {"short", "both"}:
        current_exit_mom = anchor_profile.get("short_exit_mom_24h")
        if current_exit_mom is None or _coerce_finite_float(current_exit_mom, 1.0) > 0.0:
            specs.append(
                (
                    "validation_stability_exit_mom_000",
                    "validation_subwindow_tail_exit_repair",
                    {"short_exit_mom_24h": 0.0},
                    "exit short exposure when pair momentum turns positive after validation passed but subwindow stability was weak",
                    summary,
                )
            )
        current_market_exit = anchor_profile.get("short_exit_market_mom_24h")
        if current_market_exit is None or _coerce_finite_float(current_market_exit, 1.0) > 0.0:
            specs.append(
                (
                    "validation_stability_market_exit_000",
                    "validation_subwindow_tail_exit_repair",
                    {"short_exit_market_mom_24h": 0.0},
                    "exit shorts when broad-market momentum turns positive after validation passed with weak subwindow stability",
                    summary,
                )
            )
    if anchor_atr > 0.005 and (worst_profit < 0.0 or max_subwindow_dd > 5.0):
        specs.append(
            (
                "validation_stability_atr_minus_005",
                "validation_subwindow_tail_filter_repair",
                {"max_entry_atr_pct": max(0.0, anchor_atr - 0.005)},
                "tighten ATR entry exposure after validation passed but a subwindow carried tail drawdown",
                summary,
            )
        )
    if profit_std > 3.0 or worst_profit < 0.0:
        specs.append(
            (
                "validation_stability_z_plus_001",
                "validation_subwindow_entry_quality_repair",
                {"min_abs_score_z": anchor_z + 0.01},
                "require a slightly stronger rank score after validation passed with unstable subwindow returns",
                summary,
            )
        )
    if anchor_pair_hold < 0.02 and (worst_profit < 0.0 or positive_ratio < 0.75):
        specs.append(
            (
                "validation_stability_pair_hold_plus_005",
                "validation_subwindow_pair_edge_hold_repair",
                {"pair_edge_min_hold_ic": anchor_pair_hold + 0.005},
                "drop held positions sooner when pair edge decays after validation subwindow instability",
                summary,
            )
        )
    if regime_mode == "hq" and anchor_regime_pair_count > 0 and anchor_regime_pair_count < 8:
        specs.append(
            (
                "validation_stability_regime_pair_count_plus_1",
                "validation_subwindow_regime_confirmation_repair",
                {"regime_min_pair_count": anchor_regime_pair_count + 1},
                "require broader regime confirmation after validation passed but only some subwindows were profitable",
                summary,
            )
        )
    return specs


def _merged_excluded_pairs(anchor_profile: Mapping[str, Any], extra: Sequence[str]) -> list[str]:
    existing = anchor_profile.get("exclude_pairs") or []
    if isinstance(existing, str):
        existing_pairs = [_normalize_pair_token(p) for p in existing.split(",")]
    elif isinstance(existing, Sequence):
        existing_pairs = [_normalize_pair_token(p) for p in existing]
    else:
        existing_pairs = []
    existing_pairs = [p for p in existing_pairs if p]
    merged: list[str] = []
    for pair in [*existing_pairs, *extra]:
        norm = _normalize_pair_token(pair)
        if norm and norm not in merged:
            merged.append(norm)
    return merged


def _validation_pair_loss_repairs(
    anchor: Mapping[str, Any],
    anchor_profile: Mapping[str, Any],
    config: StrategyLoopConfig,
) -> list[tuple[str, str, dict[str, Any], str]]:
    loss_pairs = _pair_loss_order_from_signal_dir(anchor.get("validation_signal_dir"), anchor_profile)
    if not loss_pairs:
        return []

    existing_pairs = _merged_excluded_pairs(anchor_profile, [])

    top_k = _coerce_int(anchor_profile.get("top_k"), 2)
    specs: list[tuple[str, str, dict[str, Any], str]] = []
    for count, topk_bump in ((1, 1), (2, 1), (3, 2)):
        pairs = [p for p in loss_pairs[:count] if p not in existing_pairs]
        if len(pairs) != count:
            continue
        label = "worst" if count == 1 else f"worst{count}"
        specs.append(
            (
                f"validation_exclude_{label}_topk_plus_{topk_bump}",
                "validation_pair_exclusion_repair",
                {"exclude_pairs": _merged_excluded_pairs(anchor_profile, pairs), "top_k": min(10, top_k + topk_bump)},
                f"exclude validation loser pair(s) {', '.join(pairs)} and add rank breadth to backfill trade count",
            )
        )
    return specs


def _repair_key(source: Any, family: Any, changes: Mapping[str, Any] | Sequence[str] | None) -> tuple[str, str, tuple[str, ...]]:
    if isinstance(changes, Mapping):
        changed_keys = tuple(sorted(str(key) for key in changes))
    elif isinstance(changes, Sequence) and not isinstance(changes, (str, bytes)):
        changed_keys = tuple(sorted(str(key) for key in changes))
    else:
        changed_keys = ()
    return (str(source or ""), str(family or ""), changed_keys)


def _behavior_duplicate_repair_keys(rows: Sequence[Mapping[str, Any]]) -> set[tuple[str, str, tuple[str, ...]]]:
    blocked: set[tuple[str, str, tuple[str, ...]]] = set()
    prior_fingerprints: dict[str, list[dict[str, Any]]] = {"search": [], "validation": []}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        candidate = _row_candidate(row)
        metadata = candidate.get("metadata") if isinstance(candidate.get("metadata"), Mapping) else {}
        source = str(metadata.get("source") or "")
        family = str(metadata.get("hypothesis_family") or "")
        changed_keys = metadata.get("changed_keys") if isinstance(metadata, Mapping) else []
        has_repair_key = bool(source and family and changed_keys)
        repair_key = _repair_key(source, family, changed_keys) if has_repair_key else None
        novelty = row.get("behavior_novelty") if isinstance(row.get("behavior_novelty"), Mapping) else {}
        if repair_key is not None and str(novelty.get("status") or "").strip().lower() in BEHAVIOR_DUPLICATE_STATUSES:
            blocked.add(repair_key)

        for stage in ("validation", "search"):
            fp = _row_stage_signal_fingerprint(row, stage)
            if not fp:
                continue
            if repair_key is not None and any(
                _signal_behavior_duplicate(fp, prior_fp) for prior_fp in prior_fingerprints[stage]
            ):
                blocked.add(repair_key)
            prior_fingerprints[stage].append(fp)
    return blocked


def _candidate_name(raw: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_]+", "_", raw).strip("_").lower()
    return safe[:72] or "rank_profile_repair"


def _profile_with_changes(base: Mapping[str, Any], changes: Mapping[str, Any], *, default_n: int) -> dict[str, Any]:
    profile = dict(base)
    for key, value in changes.items():
        if value is None:
            continue
        profile[key] = _clamp_numeric(key, value)
    return normalize_rank_profile(profile, default_n=default_n)


def build_rank_profile_repair_queue(
    baseline_profile: Mapping[str, Any],
    config: StrategyLoopConfig,
    *,
    rows: Sequence[Mapping[str, Any]] = (),
    structured: bool = False,
) -> list[dict[str, Any]]:
    """Build deterministic rank-profile repairs for common near-gate failures."""
    has_baseline = bool(baseline_profile)
    base = normalize_rank_profile(baseline_profile, default_n=config.n) if has_baseline else {}
    z = _coerce_finite_float(base.get("min_abs_score_z"), 1.5)
    top_k = _coerce_int(base.get("top_k"), 2)
    rebalance = _coerce_int(base.get("rebalance_hours"), 8)
    short_max_24h = _coerce_finite_float(base.get("short_max_mom_24h"), 0.04)
    short_market_24h = _coerce_finite_float(base.get("short_max_market_mom_24h"), 0.05)
    exit_mom_24h = _coerce_finite_float(base.get("short_exit_mom_24h"), 0.04)
    exit_market_24h = _coerce_finite_float(base.get("short_exit_market_mom_24h"), 0.04)

    search_mode = "structured_explore" if structured else "local_exploit"
    queue_specs: list[tuple[str, str, dict[str, Any], str]] = []
    if has_baseline:
        queue_specs = [
            ("z150_micro_trade_repair", "entry_threshold_trade_count_repair", {"min_abs_score_z": z - 0.01}, "tiny participation increase near the baseline threshold"),
            ("z149_trade_repair", "entry_threshold_trade_count_repair", {"min_abs_score_z": z - 0.02}, "small participation increase intended to clear a 1-5 trade deficit"),
            ("z148_trade_repair", "entry_threshold_trade_count_repair", {"min_abs_score_z": z - 0.03}, "moderate z-threshold repair before changing cadence or leverage"),
            ("z147_trade_repair", "entry_threshold_trade_count_repair", {"min_abs_score_z": z - 0.04}, "stronger z-threshold repair while preserving all other baseline filters"),
            ("top3_z149_quality_repair", "topk_diversification_trade_gate", {"top_k": top_k + 1, "min_abs_score_z": z - 0.02}, "add one rank slot while keeping entry quality close to baseline"),
            ("top3_z148_quality_repair", "topk_diversification_trade_gate", {"top_k": top_k + 1, "min_abs_score_z": z - 0.03}, "combine mild diversification with a modest z repair"),
            ("rebalance5_z149_balanced_repair", "cadence_threshold_balance", {"rebalance_hours": max(1, rebalance - 1), "min_abs_score_z": z - 0.02}, "use a slight cadence increase plus conservative z repair instead of a 4h turnover jump"),
            ("top3_rebalance5_trade_repair", "topk_cadence_balance", {"top_k": top_k + 1, "rebalance_hours": max(1, rebalance - 1)}, "combine the safer top_k and 5h cadence variants"),
            ("short_mom040_entry_repair", "entry_momentum_filter_repair", {"short_max_mom_24h": short_max_24h + 0.002}, "loosen pair momentum entry filter minimally to add borderline shorts"),
            ("short_mom042_entry_repair", "entry_momentum_filter_repair", {"short_max_mom_24h": short_max_24h + 0.004}, "loosen pair momentum entry filter while preserving ATR and z controls"),
            ("market_mom055_entry_repair", "market_momentum_filter_repair", {"short_max_market_mom_24h": short_market_24h + 0.005}, "allow slightly more market momentum when pair-level score is strong"),
            ("exit_mom035_market035_repair", "exit_filter_tightening", {"short_exit_mom_24h": exit_mom_24h - 0.005, "short_exit_market_mom_24h": exit_market_24h - 0.005}, "close adverse short exposure sooner to create trades without loosening entry quality"),
        ]

    hints = _search_gate_repair_hints(rows, config) if rows else {}
    high_trade_low_quality = hints.get("high_trade_low_quality") if isinstance(hints, Mapping) else []
    if has_baseline and high_trade_low_quality:
        queue_specs.extend(
            [
                ("quality_z152_after_churn", "quality_repair_after_churn", {"min_abs_score_z": z + 0.01, "top_k": top_k + 1}, "restore quality after high-trade low-P/DD attempts"),
                ("rebalance5_quality_z150", "quality_cadence_balance", {"rebalance_hours": max(1, rebalance - 1), "min_abs_score_z": z - 0.01}, "avoid the 4h churn failure while nudging trades upward"),
            ]
        )

    candidates: list[dict[str, Any]] = []
    seen_profiles: set[str] = set()
    tried_profiles = {str(row.get("parameter_signature")) for row in rows if isinstance(row, Mapping) and row.get("parameter_signature")}
    behavior_blocked_repairs = _behavior_duplicate_repair_keys(rows)
    has_behavior_duplicate_feedback = bool(behavior_blocked_repairs)

    validation_hints = _validation_gate_repair_hints(rows, config) if rows else {}
    validation_passed = validation_hints.get("validation_passed") if isinstance(validation_hints, Mapping) else []
    validation_failures = validation_hints.get("validation_profit_drawdown_fail") if isinstance(validation_hints, Mapping) else []
    validation_losses = validation_hints.get("validation_loss_after_search_pass") if isinstance(validation_hints, Mapping) else []
    persistent_validation_loss = isinstance(validation_losses, Sequence) and len(validation_losses) >= 3
    validation_trade_recovery_ready = False
    if isinstance(validation_failures, Sequence):
        validation_gates = validation_hints.get("validation_gates") if isinstance(validation_hints, Mapping) else {}
        min_validation_pdd = _coerce_finite_float(
            validation_gates.get("min_profit_over_dd") if isinstance(validation_gates, Mapping) else None,
            config.min_profit_over_dd,
        )
        validation_trade_recovery_ready = any(
            isinstance(anchor, Mapping)
            and _coerce_int(anchor.get("validation_trades_gap"), 0) > 0
            and _coerce_finite_float(anchor.get("validation_profit_pct"), 0.0) > 0.0
            and _coerce_finite_float(anchor.get("validation_profit_over_max_drawdown"), 0.0) >= min_validation_pdd
            for anchor in validation_failures
        )
    defer_search_trade_repairs = bool(
        persistent_validation_loss and isinstance(validation_failures, Sequence) and validation_failures
    )

    if isinstance(validation_passed, Sequence):
        for anchor in validation_passed[:2]:
            if not isinstance(anchor, Mapping) or not isinstance(anchor.get("rank_profile"), Mapping):
                continue
            try:
                anchor_profile = normalize_rank_profile(anchor["rank_profile"], default_n=config.n)
            except Exception:
                continue
            anchor_iter = anchor.get("iteration")
            stability_specs = _validation_stability_repairs(anchor, anchor_profile)
            for raw_name, family, changes, tradeoff, stability_summary in stability_specs[:4]:
                source = "controller_rank_profile_validation_pass_stability_repair"
                if _repair_key(source, family, changes) in behavior_blocked_repairs:
                    continue
                try:
                    profile = _profile_with_changes(anchor_profile, changes, default_n=config.n)
                    signature = rank_profile_signature(profile, default_n=config.n)
                except Exception:
                    continue
                if signature in seen_profiles or signature in tried_profiles or profile == anchor_profile:
                    continue
                seen_profiles.add(signature)
                candidates.append(
                    {
                        "candidate_type": CANDIDATE_RANK_PROFILE,
                        "name": _candidate_name(f"validation_pass_{raw_name}_iter_{anchor_iter}"),
                        "description": f"Controller-generated validation-passed stability repair from iteration {anchor_iter}: {tradeoff}.",
                        "metadata": {
                            "source": source,
                            "search_mode": "structured_explore",
                            "parent_anchor": f"iteration_{anchor_iter}",
                            "hypothesis_family": family,
                            "expected_tradeoff": tradeoff,
                            "changed_keys": sorted(changes),
                            "validation_regime_stability": stability_summary,
                            "anchor_validation_profit_over_max_drawdown": anchor.get("validation_profit_over_max_drawdown"),
                            "anchor_validation_profit_pct": anchor.get("validation_profit_pct"),
                            "anchor_validation_trades": anchor.get("validation_trades"),
                            "anchor_search_profit_over_max_drawdown": anchor.get("search_profit_over_max_drawdown"),
                        },
                        "rank_profile": profile,
                    }
                )
            activity_specs = _validation_activity_coverage_repairs(anchor, anchor_profile)
            for raw_name, family, changes, tradeoff, activity_summary in activity_specs[:4]:
                source = "controller_rank_profile_validation_pass_activity_repair"
                if _repair_key(source, family, changes) in behavior_blocked_repairs:
                    continue
                try:
                    profile = _profile_with_changes(anchor_profile, changes, default_n=config.n)
                    signature = rank_profile_signature(profile, default_n=config.n)
                except Exception:
                    continue
                if signature in seen_profiles or signature in tried_profiles or profile == anchor_profile:
                    continue
                seen_profiles.add(signature)
                candidates.append(
                    {
                        "candidate_type": CANDIDATE_RANK_PROFILE,
                        "name": _candidate_name(f"validation_pass_{raw_name}_iter_{anchor_iter}"),
                        "description": f"Controller-generated validation-passed activity repair from iteration {anchor_iter}: {tradeoff}.",
                        "metadata": {
                            "source": source,
                            "search_mode": "structured_explore",
                            "parent_anchor": f"iteration_{anchor_iter}",
                            "hypothesis_family": family,
                            "expected_tradeoff": tradeoff,
                            "changed_keys": sorted(changes),
                            "validation_activity_summary": activity_summary,
                            "anchor_validation_profit_over_max_drawdown": anchor.get("validation_profit_over_max_drawdown"),
                            "anchor_validation_profit_pct": anchor.get("validation_profit_pct"),
                            "anchor_validation_trades": anchor.get("validation_trades"),
                            "anchor_search_profit_over_max_drawdown": anchor.get("search_profit_over_max_drawdown"),
                        },
                        "rank_profile": profile,
                    }
                )
            for raw_name, family, changes, tradeoff in _validation_pair_loss_repairs(anchor, anchor_profile, config)[:2]:
                source = "controller_rank_profile_validation_pass_robustness_repair"
                if _repair_key(source, family, changes) in behavior_blocked_repairs:
                    continue
                try:
                    profile = _profile_with_changes(anchor_profile, changes, default_n=config.n)
                    signature = rank_profile_signature(profile, default_n=config.n)
                except Exception:
                    continue
                if signature in seen_profiles or signature in tried_profiles or profile == anchor_profile:
                    continue
                seen_profiles.add(signature)
                candidates.append(
                    {
                        "candidate_type": CANDIDATE_RANK_PROFILE,
                        "name": _candidate_name(f"validation_pass_{raw_name}_iter_{anchor_iter}"),
                        "description": f"Controller-generated validation-passed robustness repair from iteration {anchor_iter}: {tradeoff}.",
                        "metadata": {
                            "source": source,
                            "search_mode": "structured_explore",
                            "parent_anchor": f"iteration_{anchor_iter}",
                            "hypothesis_family": family,
                            "expected_tradeoff": tradeoff,
                            "changed_keys": sorted(changes),
                            "anchor_validation_profit_over_max_drawdown": anchor.get("validation_profit_over_max_drawdown"),
                            "anchor_validation_profit_pct": anchor.get("validation_profit_pct"),
                            "anchor_validation_trades": anchor.get("validation_trades"),
                            "anchor_search_profit_over_max_drawdown": anchor.get("search_profit_over_max_drawdown"),
                        },
                        "rank_profile": profile,
                    }
                )

    if isinstance(high_trade_low_quality, Sequence):
        for anchor in high_trade_low_quality[:3]:
            if not isinstance(anchor, Mapping) or not isinstance(anchor.get("rank_profile"), Mapping):
                continue
            try:
                anchor_profile = normalize_rank_profile(anchor["rank_profile"], default_n=config.n)
            except Exception:
                continue
            anchor_iter = anchor.get("iteration")
            for raw_name, family, changes, tradeoff, pnl_summary in _search_pair_focus_repairs(anchor, anchor_profile, config)[:2]:
                source = "controller_rank_profile_search_pair_focus_repair"
                if _repair_key(source, family, changes) in behavior_blocked_repairs:
                    continue
                try:
                    profile = _profile_with_changes(anchor_profile, changes, default_n=config.n)
                    signature = rank_profile_signature(profile, default_n=config.n)
                except Exception:
                    continue
                if signature in seen_profiles or signature in tried_profiles or profile == anchor_profile:
                    continue
                seen_profiles.add(signature)
                candidates.append(
                    {
                        "candidate_type": CANDIDATE_RANK_PROFILE,
                        "name": _candidate_name(f"{raw_name}_iter_{anchor_iter}"),
                        "description": f"Controller-generated search pair-focus repair from iteration {anchor_iter}: {tradeoff}.",
                        "metadata": {
                            "source": source,
                            "search_mode": "structured_explore",
                            "parent_anchor": f"iteration_{anchor_iter}",
                            "hypothesis_family": family,
                            "expected_tradeoff": tradeoff,
                            "changed_keys": sorted(changes),
                            "anchor_profit_over_max_drawdown": anchor.get("profit_over_max_drawdown"),
                            "anchor_profit_pct": anchor.get("profit_pct"),
                            "anchor_trades": anchor.get("trades"),
                            "search_pair_pnl_summary": pnl_summary,
                        },
                        "rank_profile": profile,
                    }
                )

    if has_behavior_duplicate_feedback and isinstance(high_trade_low_quality, Sequence) and not validation_trade_recovery_ready:
        for anchor in high_trade_low_quality[:3]:
            if not isinstance(anchor, Mapping) or not isinstance(anchor.get("rank_profile"), Mapping):
                continue
            try:
                anchor_profile = normalize_rank_profile(anchor["rank_profile"], default_n=config.n)
            except Exception:
                continue
            anchor_z = _coerce_finite_float(anchor_profile.get("min_abs_score_z"), z)
            anchor_top_k = _coerce_int(anchor_profile.get("top_k"), top_k)
            anchor_short_mom = _coerce_finite_float(anchor_profile.get("short_max_mom_24h"), short_max_24h)
            anchor_regime_pair_count = _coerce_int(anchor_profile.get("regime_min_pair_count"), 0)
            anchor_iter = anchor.get("iteration")
            anchor_specs: list[tuple[str, str, dict[str, Any], str]] = [
                (
                    "search_quality_z_plus_002_after_duplicate_paths",
                    "search_quality_entry_repair_after_duplicate_paths",
                    {"min_abs_score_z": anchor_z + 0.02},
                    "tighten entry quality around a search-active candidate after validation-pass repairs proved no-op",
                ),
                (
                    "search_quality_topk_minus_1_z_plus_001_after_duplicate_paths",
                    "search_quality_breadth_repair_after_duplicate_paths",
                    {"top_k": max(1, anchor_top_k - 1), "min_abs_score_z": anchor_z + 0.01},
                    "trim breadth while preserving the newly changed search signal path",
                ),
                (
                    "search_quality_short_mom_minus_004_after_duplicate_paths",
                    "search_quality_pair_momentum_repair_after_duplicate_paths",
                    {"short_max_mom_24h": anchor_short_mom - 0.004},
                    "avoid the highest-momentum shorts from the search-active failed path",
                ),
            ]
            if str(anchor_profile.get("regime_mode") or "").strip().lower() == "hq":
                anchor_specs.append(
                    (
                        "search_quality_regime_pair_count_plus_1_after_duplicate_paths",
                        "search_quality_regime_breadth_repair_after_duplicate_paths",
                        {"regime_min_pair_count": anchor_regime_pair_count + 1},
                        "require broader pair confirmation after active search paths failed quality gates",
                    )
                )
            for raw_name, family, changes, tradeoff in anchor_specs:
                source = "controller_rank_profile_search_quality_repair"
                if _repair_key(source, family, changes) in behavior_blocked_repairs:
                    continue
                try:
                    profile = _profile_with_changes(anchor_profile, changes, default_n=config.n)
                    signature = rank_profile_signature(profile, default_n=config.n)
                except Exception:
                    continue
                if signature in seen_profiles or signature in tried_profiles or profile == anchor_profile:
                    continue
                seen_profiles.add(signature)
                structural_change = any(
                    key in STRUCTURAL_RANK_KEYS and profile.get(key) != anchor_profile.get(key)
                    for key in profile
                )
                candidates.append(
                    {
                        "candidate_type": CANDIDATE_RANK_PROFILE,
                        "name": _candidate_name(f"{raw_name}_iter_{anchor_iter}"),
                        "description": f"Controller-generated search quality repair from iteration {anchor_iter}: {tradeoff}.",
                        "metadata": {
                            "source": source,
                            "search_mode": "structured_explore" if structured or structural_change else search_mode,
                            "parent_anchor": f"iteration_{anchor_iter}",
                            "hypothesis_family": family,
                            "expected_tradeoff": tradeoff,
                            "changed_keys": sorted(changes),
                            "anchor_profit_over_max_drawdown": anchor.get("profit_over_max_drawdown"),
                            "anchor_profit_pct": anchor.get("profit_pct"),
                            "anchor_trades": anchor.get("trades"),
                            "behavior_feedback": "validation-pass repairs produced duplicate signal paths; repair active search near-misses instead",
                        },
                        "rank_profile": profile,
                    }
                )

    if isinstance(validation_failures, Sequence):
        for anchor in validation_failures[:3]:
            if not isinstance(anchor, Mapping) or not isinstance(anchor.get("rank_profile"), Mapping):
                continue
            validation_trade_gap = _coerce_int(anchor.get("validation_trades_gap"), 0)
            validation_profit = _coerce_finite_float(anchor.get("validation_profit_pct"), 0.0)
            validation_pdd = _coerce_finite_float(anchor.get("validation_profit_over_max_drawdown"), 0.0)
            validation_gates = validation_hints.get("validation_gates") if isinstance(validation_hints, Mapping) else {}
            min_validation_pdd = _coerce_finite_float(
                validation_gates.get("min_profit_over_dd") if isinstance(validation_gates, Mapping) else None,
                config.min_profit_over_dd,
            )
            if validation_trade_gap <= 0 or validation_profit <= 0.0:
                continue
            try:
                anchor_profile = normalize_rank_profile(anchor["rank_profile"], default_n=config.n)
            except Exception:
                continue
            anchor_z = _coerce_finite_float(anchor_profile.get("min_abs_score_z"), z)
            anchor_top_k = _coerce_int(anchor_profile.get("top_k"), top_k)
            anchor_min_pairs_for_top_k = _coerce_int(anchor_profile.get("min_pairs_for_top_k"), 8)
            anchor_low_pair_top_k = _coerce_int(anchor_profile.get("low_pair_top_k"), 1)
            anchor_rebalance = _coerce_int(anchor_profile.get("rebalance_hours"), rebalance)
            anchor_short_mom = _coerce_finite_float(anchor_profile.get("short_max_mom_24h"), short_max_24h)
            anchor_regime_pair_count = _coerce_int(anchor_profile.get("regime_min_pair_count"), 0)
            anchor_regime_edge = _coerce_finite_float(anchor_profile.get("regime_min_edge_ic"), 0.0)
            anchor_regime_pair_edge = _coerce_finite_float(anchor_profile.get("regime_min_pair_edge_ic"), 0.0)
            anchor_regime_market_mom = _coerce_finite_float(anchor_profile.get("regime_short_max_market_mom_24h"), 0.03)
            anchor_regime_atr = _coerce_finite_float(anchor_profile.get("regime_max_market_atr_pct"), 0.04)
            anchor_iter = anchor.get("iteration")
            anchor_specs = []
            current_exit_mom = anchor_profile.get("short_exit_mom_24h")
            if validation_pdd < min_validation_pdd and (
                current_exit_mom is None or _coerce_finite_float(current_exit_mom, 1.0) > 0.0
            ):
                anchor_specs.append(
                    (
                        "validation_exit_mom_000",
                        "validation_exit_filter_repair_after_positive_validation",
                        {"short_exit_mom_24h": 0.0},
                        "exit shorts as soon as pair momentum turns positive after validation profit is positive but P/DD is still below gate",
                    )
                )
            if validation_pdd >= min_validation_pdd and _coerce_finite_float(current_exit_mom, 1.0) <= 0.0:
                search_loss_pairs = _pair_loss_order_from_signal_dir(anchor.get("search_signal_dir"), anchor_profile)
                existing_pairs = _merged_excluded_pairs(anchor_profile, [])
                backfill_pairs = [pair for pair in search_loss_pairs if pair not in existing_pairs]
                if backfill_pairs:
                    backfill_pair = backfill_pairs[0]
                    anchor_specs.append(
                        (
                            "validation_trade_exit_mom_minus_002_search_loser_z145",
                            "validation_trade_search_loss_exclusion_repair",
                            {
                                "short_exit_mom_24h": -0.02,
                                "min_abs_score_z": min(anchor_z, 1.45),
                                "exclude_pairs": _merged_excluded_pairs(anchor_profile, [backfill_pair]),
                            },
                            f"add validation trades from a profitable exit-filter anchor while excluding search loser pair {backfill_pair}",
                        )
                    )
            anchor_specs.extend(
                [
                    (
                        "validation_trade_regime_pair_count_minus_1",
                        "validation_trade_regime_coverage_repair",
                        {"regime_min_pair_count": max(1, anchor_regime_pair_count - 1)},
                        "broaden eligible validation regimes without loosening entry z after a search-passed under-traded anchor",
                    ),
                    (
                        "validation_trade_regime_edge_minus_005",
                        "validation_trade_regime_coverage_repair",
                        {
                            "regime_min_edge_ic": max(0.0, anchor_regime_edge - 0.005),
                            "regime_min_pair_edge_ic": max(0.0, anchor_regime_pair_edge - 0.005),
                        },
                        "lower regime edge floors slightly to recover validation activity while preserving pair exclusions",
                    ),
                    (
                        "validation_trade_regime_market_mom_plus_003",
                        "validation_trade_regime_market_coverage_repair",
                        {"regime_short_max_market_mom_24h": anchor_regime_market_mom + 0.003},
                        "allow slightly stronger broad-market momentum in validation while staying closer to the search gate",
                    ),
                    (
                        "validation_trade_regime_market_mom_plus_005",
                        "validation_trade_regime_market_coverage_repair",
                        {"regime_short_max_market_mom_24h": anchor_regime_market_mom + 0.005},
                        "allow marginally stronger broad-market momentum in validation before lowering entry quality",
                    ),
                    (
                        "validation_trade_regime_market_mom_plus_005_z_plus_001",
                        "validation_trade_regime_market_quality_combo_repair",
                        {
                            "regime_short_max_market_mom_24h": anchor_regime_market_mom + 0.005,
                            "min_abs_score_z": anchor_z + 0.01,
                        },
                        "pair the near-passing market-regime coverage repair with a tiny entry-quality offset",
                    ),
                    (
                        "validation_trade_regime_atr_plus_005",
                        "validation_trade_regime_market_coverage_repair",
                        {"regime_max_market_atr_pct": anchor_regime_atr + 0.005},
                        "allow a wider market ATR regime to recover validation trades without changing rank threshold",
                    ),
                    (
                        "validation_trade_low_pair_topk_plus_1",
                        "validation_trade_low_pair_breadth_repair",
                        {"low_pair_top_k": min(anchor_top_k, max(1, anchor_low_pair_top_k) + 1)},
                        "add one slot only on sparse valid-pair bars after validation is profitable but under-traded",
                    ),
                    (
                        "validation_trade_min_pairs_for_topk_minus_2",
                        "validation_trade_low_pair_breadth_repair",
                        {"min_pairs_for_top_k": max(1, anchor_min_pairs_for_top_k - 2)},
                        "apply full top_k on moderately sparse valid-pair bars without lowering rank z",
                    ),
                    (
                        "validation_trade_sparse_topk_combo",
                        "validation_trade_low_pair_breadth_combo_repair",
                        {
                            "low_pair_top_k": min(anchor_top_k, max(1, anchor_low_pair_top_k) + 1),
                            "min_pairs_for_top_k": max(1, anchor_min_pairs_for_top_k - 2),
                        },
                        "combine sparse-bar breadth repairs to change validation activity without broad cadence changes",
                    ),
                    (
                        "validation_trade_topk_plus_1",
                        "validation_trade_repair_after_regime",
                        {"top_k": min(10, anchor_top_k + 1)},
                        "recover validation trade count from a profitable validation-fail anchor before more search-only tuning",
                    ),
                    (
                        "validation_trade_z_minus_001",
                        "validation_trade_repair_after_regime",
                        {"min_abs_score_z": anchor_z - 0.01},
                        "recover a small validation trade deficit after the anchor already turned validation profit positive",
                    ),
                    (
                        "validation_trade_z_minus_002",
                        "validation_trade_repair_after_regime",
                        {"min_abs_score_z": anchor_z - 0.02},
                        "recover a larger validation trade deficit while staying close to the search-passed anchor",
                    ),
                    (
                        "validation_trade_topk_plus_1_z_minus_001",
                        "validation_trade_combo_repair_after_positive_validation",
                        {"top_k": min(10, anchor_top_k + 1), "min_abs_score_z": anchor_z - 0.01},
                        "combine one extra slot with a tiny threshold repair when validation is profitable but materially under-traded",
                    ),
                    (
                        "validation_trade_topk_plus_1_z_minus_002",
                        "validation_trade_combo_repair_after_positive_validation",
                        {"top_k": min(10, anchor_top_k + 1), "min_abs_score_z": anchor_z - 0.02},
                        "combine one extra slot with a moderate threshold repair when validation trade gap remains large",
                    ),
                    (
                        "validation_trade_short_mom_plus_002",
                        "validation_trade_repair_after_positive_validation",
                        {"short_max_mom_24h": anchor_short_mom + 0.002},
                        "add marginal validation trades after the repaired anchor is profitable but below the trade gate",
                    ),
                    (
                        "validation_trade_rebalance_minus_1",
                        "validation_trade_repair_after_positive_validation",
                        {"rebalance_hours": max(1, anchor_rebalance - 1)},
                        "increase cadence slightly after validation is positive but still under-traded",
                    ),
                ]
            )
            for raw_name, family, changes, tradeoff in anchor_specs:
                source = "controller_rank_profile_positive_validation_trade_repair"
                if _repair_key(source, family, changes) in behavior_blocked_repairs:
                    continue
                try:
                    profile = _profile_with_changes(anchor_profile, changes, default_n=config.n)
                    signature = rank_profile_signature(profile, default_n=config.n)
                except Exception:
                    continue
                if signature in seen_profiles or signature in tried_profiles or profile == anchor_profile:
                    continue
                seen_profiles.add(signature)
                structural_change = any(
                    key in STRUCTURAL_RANK_KEYS and profile.get(key) != anchor_profile.get(key)
                    for key in profile
                )
                candidates.append(
                    {
                        "candidate_type": CANDIDATE_RANK_PROFILE,
                        "name": _candidate_name(f"{raw_name}_iter_{anchor_iter}"),
                        "description": f"Controller-generated validation trade-count repair from iteration {anchor_iter}: {tradeoff}.",
                        "metadata": {
                            "source": source,
                            "search_mode": "structured_explore" if structured or structural_change else search_mode,
                            "parent_anchor": f"iteration_{anchor_iter}",
                            "hypothesis_family": family,
                            "expected_tradeoff": tradeoff,
                            "changed_keys": sorted(changes),
                            "anchor_validation_profit_over_max_drawdown": anchor.get("validation_profit_over_max_drawdown"),
                            "anchor_validation_profit_pct": anchor.get("validation_profit_pct"),
                            "anchor_validation_trades": anchor.get("validation_trades"),
                            "anchor_validation_trades_gap": anchor.get("validation_trades_gap"),
                            "anchor_search_profit_over_max_drawdown": anchor.get("search_profit_over_max_drawdown"),
                        },
                        "rank_profile": profile,
                    }
                )

    near_trade_misses = hints.get("near_miss_trade_gate") if isinstance(hints, Mapping) else []
    eligible_near_trade_misses = near_trade_misses
    if defer_search_trade_repairs and isinstance(near_trade_misses, Sequence):
        eligible_near_trade_misses = [
            anchor
            for anchor in near_trade_misses
            if isinstance(anchor, Mapping)
            and isinstance(anchor.get("rank_profile"), Mapping)
            and bool(anchor["rank_profile"].get("exclude_pairs"))
        ]
    if not has_baseline and isinstance(eligible_near_trade_misses, Sequence):
        for anchor in eligible_near_trade_misses[:2]:
            if not isinstance(anchor, Mapping) or not isinstance(anchor.get("rank_profile"), Mapping):
                continue
            try:
                anchor_profile = normalize_rank_profile(anchor["rank_profile"], default_n=config.n)
            except Exception:
                continue
            anchor_z = _coerce_finite_float(anchor_profile.get("min_abs_score_z"), z)
            anchor_top_k = _coerce_int(anchor_profile.get("top_k"), top_k)
            anchor_rebalance = _coerce_int(anchor_profile.get("rebalance_hours"), rebalance)
            anchor_short_mom = _coerce_finite_float(anchor_profile.get("short_max_mom_24h"), short_max_24h)
            anchor_iter = anchor.get("iteration")
            anchor_specs = [
                (
                    "search_trade_topk_plus_1",
                    "search_trade_topk_repair",
                    {"top_k": min(10, anchor_top_k + 1)},
                    "add one rank slot around a high-P/DD search near-miss that only lacks trade count",
                ),
                (
                    "search_trade_z_minus_001",
                    "search_trade_threshold_repair",
                    {"min_abs_score_z": anchor_z - 0.01},
                    "lower entry z by 0.01 around a high-P/DD search near-miss",
                ),
                (
                    "search_trade_z_minus_002",
                    "search_trade_threshold_repair",
                    {"min_abs_score_z": anchor_z - 0.02},
                    "lower entry z by 0.02 only after the near-miss preserved profit/drawdown quality",
                ),
                (
                    "search_trade_short_mom_plus_002",
                    "search_trade_momentum_filter_repair",
                    {"short_max_mom_24h": anchor_short_mom + 0.002},
                    "loosen pair momentum entry filter minimally from the high-P/DD near-miss",
                ),
                (
                    "search_trade_rebalance_minus_1",
                    "search_trade_cadence_repair",
                    {"rebalance_hours": max(1, anchor_rebalance - 1)},
                    "increase cadence by one hour step only after threshold repairs are queued",
                ),
            ]
            for raw_name, family, changes, tradeoff in anchor_specs:
                source = "controller_rank_profile_search_trade_repair"
                if _repair_key(source, family, changes) in behavior_blocked_repairs:
                    continue
                try:
                    profile = _profile_with_changes(anchor_profile, changes, default_n=config.n)
                    signature = rank_profile_signature(profile, default_n=config.n)
                except Exception:
                    continue
                if signature in seen_profiles or signature in tried_profiles or profile == anchor_profile:
                    continue
                seen_profiles.add(signature)
                structural_change = any(
                    key in STRUCTURAL_RANK_KEYS and profile.get(key) != anchor_profile.get(key)
                    for key in profile
                )
                candidates.append(
                    {
                        "candidate_type": CANDIDATE_RANK_PROFILE,
                        "name": _candidate_name(f"{raw_name}_iter_{anchor_iter}"),
                        "description": f"Controller-generated search trade-count repair from iteration {anchor_iter}: {tradeoff}.",
                        "metadata": {
                            "source": source,
                            "search_mode": "structured_explore" if structured or structural_change else search_mode,
                            "parent_anchor": f"iteration_{anchor_iter}",
                            "hypothesis_family": family,
                            "expected_tradeoff": tradeoff,
                            "changed_keys": sorted(changes),
                            "anchor_trades": anchor.get("trades"),
                            "anchor_trades_gap": anchor.get("trades_gap"),
                            "anchor_profit_over_max_drawdown": anchor.get("profit_over_max_drawdown"),
                            "anchor_profit_pct": anchor.get("profit_pct"),
                        },
                        "rank_profile": profile,
                    }
                )

    if isinstance(validation_failures, Sequence):
        for anchor in validation_failures[:2]:
            if not isinstance(anchor, Mapping) or not isinstance(anchor.get("rank_profile"), Mapping):
                continue
            try:
                anchor_profile = normalize_rank_profile(anchor["rank_profile"], default_n=config.n)
            except Exception:
                continue
            anchor_z = _coerce_finite_float(anchor_profile.get("min_abs_score_z"), z)
            anchor_risk = _coerce_finite_float(anchor_profile.get("risk_per_trade"), _coerce_finite_float(base.get("risk_per_trade"), 0.015))
            anchor_n = _coerce_int(anchor_profile.get("n"), config.n)
            anchor_top_k = _coerce_int(anchor_profile.get("top_k"), top_k)
            anchor_rebalance = _coerce_int(anchor_profile.get("rebalance_hours"), rebalance)
            anchor_atr = _coerce_finite_float(anchor_profile.get("max_entry_atr_pct"), _coerce_finite_float(base.get("max_entry_atr_pct"), 0.05))
            anchor_short_mom = _coerce_finite_float(anchor_profile.get("short_max_mom_24h"), short_max_24h)
            anchor_side = str(anchor_profile.get("side_mode") or "short").strip().lower()
            current_market_mom = anchor_profile.get("short_max_market_mom_24h")
            market_mom_cap = min(_coerce_finite_float(current_market_mom, 0.03), 0.03)
            current_regime_mom = anchor_profile.get("regime_short_max_market_mom_24h")
            regime_market_cap = min(_coerce_finite_float(current_regime_mom, 0.03), 0.03)
            current_regime_atr = anchor_profile.get("regime_max_market_atr_pct")
            regime_atr_cap = min(_coerce_finite_float(current_regime_atr, 0.04), 0.04)
            validation_trade_gap = _coerce_int(anchor.get("validation_trades_gap"), 0)
            validation_profit = _coerce_finite_float(anchor.get("validation_profit_pct"), 0.0)
            anchor_iter = anchor.get("iteration")
            anchor_specs = [
                (
                    "validation_regime_hq",
                    "validation_regime_filter_repair",
                    {
                        "regime_mode": "hq",
                        "regime_min_edge_ic": max(_coerce_finite_float(anchor_profile.get("regime_min_edge_ic"), 0.0), 0.01),
                        "regime_min_pair_edge_ic": max(_coerce_finite_float(anchor_profile.get("regime_min_pair_edge_ic"), 0.0), 0.01),
                        "regime_min_pair_count": max(_coerce_int(anchor_profile.get("regime_min_pair_count"), 0), 3),
                        "regime_short_max_market_mom_24h": regime_market_cap,
                        "regime_max_market_atr_pct": regime_atr_cap,
                    },
                    "filter entries to higher-quality cross-sectional and market regimes after validation loss",
                ),
            ]
            validation_trade_specs = []
            if validation_trade_gap > 0:
                validation_trade_specs = [
                    (
                        "validation_trade_topk_plus_1",
                        "validation_trade_repair_after_regime",
                        {"top_k": min(10, anchor_top_k + 1)},
                        "recover validation trade count from the best validation-fail anchor without changing side or risk",
                    ),
                    (
                        "validation_trade_z_minus_001",
                        "validation_trade_repair_after_regime",
                        {"min_abs_score_z": anchor_z - 0.01},
                        "recover a small validation trade deficit after robust filters reduced participation",
                    ),
                ]
                if validation_profit > 0.0:
                    validation_trade_specs.extend(
                        [
                            (
                                "validation_trade_short_mom_plus_002",
                                "validation_trade_repair_after_positive_validation",
                                {"short_max_mom_24h": anchor_short_mom + 0.002},
                                "add marginal validation trades after the repaired anchor is profitable but below the trade gate",
                            ),
                            (
                                "validation_trade_rebalance_minus_1",
                                "validation_trade_repair_after_positive_validation",
                                {"rebalance_hours": max(1, anchor_rebalance - 1)},
                                "increase cadence slightly after validation is positive but still under-traded",
                            ),
                        ]
                    )
            if validation_profit > 0.0 and validation_trade_specs:
                anchor_specs.extend(validation_trade_specs)
            anchor_specs.extend(_validation_pair_loss_repairs(anchor, anchor_profile, config))
            factor_n_specs = [
                (
                    "validation_factor_n_half",
                    "validation_factor_subset_repair",
                    {"n": max(5, anchor_n // 2)},
                    "test a narrower alpha subset after validation loss suggests state-level factor overfit",
                ),
                (
                    "validation_factor_n_plus_50",
                    "validation_factor_subset_repair",
                    {"n": min(200, anchor_n + 50)},
                    "test a broader alpha subset to reduce idiosyncratic factor overfit across windows",
                ),
                (
                    "validation_factor_n_100",
                    "validation_factor_subset_repair",
                    {"n": 100},
                    "test a fixed mid-breadth alpha subset for out-of-time stability",
                ),
            ]
            if persistent_validation_loss:
                anchor_specs.extend(factor_n_specs)
            if validation_trade_specs and validation_profit <= 0.0:
                anchor_specs.extend(validation_trade_specs)
            if anchor_side == "short":
                anchor_specs.extend(
                    [
                        (
                            "validation_side_both",
                            "validation_side_structure_repair",
                            {"side_mode": "both", "long_min_mom_24h": 0.0},
                            "test whether validation loss is a short-only regime failure while preserving short eligibility",
                        ),
                        (
                            "validation_side_long",
                            "validation_side_structure_repair",
                            {"side_mode": "long", "long_min_mom_24h": 0.0},
                            "test a structural direction flip after repeated short-only validation losses",
                        ),
                    ]
                )
            elif anchor_side == "both":
                anchor_specs.append(
                    (
                        "validation_side_long",
                        "validation_side_structure_repair",
                        {"side_mode": "long", "long_min_mom_24h": 0.0},
                        "test long-only exposure after mixed-side validation loss",
                    )
                )
            if not persistent_validation_loss:
                anchor_specs.extend(factor_n_specs)
            anchor_specs.extend(
                [
                    ("validation_z_plus_002", "validation_entry_quality_repair", {"min_abs_score_z": anchor_z + 0.02}, "tighten entry z after search passed but validation P/DD failed"),
                    ("validation_topk_minus_1", "validation_breadth_repair", {"top_k": max(1, anchor_top_k - 1)}, "reduce breadth after validation loss while preserving the anchor structure"),
                    ("validation_market_mom_030", "validation_market_momentum_filter_repair", {"short_max_market_mom_24h": market_mom_cap}, "avoid new shorts when broad market momentum is too strong"),
                    ("validation_atr_minus_010", "validation_tail_filter_repair", {"max_entry_atr_pct": anchor_atr - 0.01}, "tighten ATR exposure after validation drawdown failed"),
                    ("validation_risk_minus_20pct", "validation_risk_repair", {"risk_per_trade": anchor_risk * 0.8}, "reduce sizing only after adding robustness-oriented validation repairs"),
                    ("validation_short_mom_minus_004", "validation_pair_momentum_filter_repair", {"short_max_mom_24h": anchor_short_mom - 0.004}, "avoid shorting high-momentum pairs in the validation window"),
                ]
            )
            for raw_name, family, changes, tradeoff in anchor_specs:
                source = "controller_rank_profile_validation_repair"
                if _repair_key(source, family, changes) in behavior_blocked_repairs:
                    continue
                try:
                    profile = _profile_with_changes(anchor_profile, changes, default_n=config.n)
                    signature = rank_profile_signature(profile, default_n=config.n)
                except Exception:
                    continue
                if signature in seen_profiles or signature in tried_profiles or profile == anchor_profile:
                    continue
                seen_profiles.add(signature)
                structural_change = any(
                    key in STRUCTURAL_RANK_KEYS and profile.get(key) != anchor_profile.get(key)
                    for key in profile
                )
                candidates.append(
                    {
                        "candidate_type": CANDIDATE_RANK_PROFILE,
                        "name": _candidate_name(f"{raw_name}_iter_{anchor_iter}"),
                        "description": f"Controller-generated validation repair from iteration {anchor_iter}: {tradeoff}.",
                        "metadata": {
                            "source": source,
                            "search_mode": "structured_explore" if structured or structural_change else search_mode,
                            "parent_anchor": f"iteration_{anchor_iter}",
                            "hypothesis_family": family,
                            "expected_tradeoff": tradeoff,
                            "changed_keys": sorted(changes),
                            "anchor_validation_profit_over_max_drawdown": anchor.get("validation_profit_over_max_drawdown"),
                            "anchor_validation_profit_pct": anchor.get("validation_profit_pct"),
                            "anchor_search_profit_over_max_drawdown": anchor.get("search_profit_over_max_drawdown"),
                        },
                        "rank_profile": profile,
                    }
                )

    near_pdd_misses = hints.get("near_miss_profit_drawdown_gate") if isinstance(hints, Mapping) else []
    if isinstance(near_pdd_misses, Sequence):
        for anchor in near_pdd_misses[:2]:
            if not isinstance(anchor, Mapping) or not isinstance(anchor.get("rank_profile"), Mapping):
                continue
            try:
                anchor_profile = normalize_rank_profile(anchor["rank_profile"], default_n=config.n)
            except Exception:
                continue
            anchor_z = _coerce_finite_float(anchor_profile.get("min_abs_score_z"), z)
            anchor_risk = _coerce_finite_float(anchor_profile.get("risk_per_trade"), _coerce_finite_float(base.get("risk_per_trade"), 0.015))
            anchor_leverage = _coerce_finite_float(anchor_profile.get("leverage_cap"), _coerce_finite_float(base.get("leverage_cap"), 3.0))
            anchor_atr = _coerce_finite_float(anchor_profile.get("max_entry_atr_pct"), _coerce_finite_float(base.get("max_entry_atr_pct"), 0.05))
            anchor_short_mom = _coerce_finite_float(anchor_profile.get("short_max_mom_24h"), short_max_24h)
            anchor_iter = anchor.get("iteration")
            anchor_specs = [
                ("near_pdd_z_plus_001", "profit_drawdown_quality_repair", {"min_abs_score_z": anchor_z + 0.01}, "tighten entry z slightly around the best P/DD near-miss"),
                ("near_pdd_risk_minus_10pct", "profit_drawdown_risk_repair", {"risk_per_trade": anchor_risk * 0.9}, "reduce risk around the best P/DD near-miss to lower drawdown"),
                ("near_pdd_atr_minus_005", "profit_drawdown_tail_filter_repair", {"max_entry_atr_pct": anchor_atr - 0.005}, "tighten ATR entry filter around the best P/DD near-miss"),
                ("near_pdd_short_mom_minus_002", "profit_drawdown_momentum_filter_repair", {"short_max_mom_24h": anchor_short_mom - 0.002}, "avoid shorting the strongest momentum names while preserving the near-miss structure"),
                ("near_pdd_leverage_minus_05", "profit_drawdown_leverage_repair", {"leverage_cap": anchor_leverage - 0.5}, "reduce leverage around the best P/DD near-miss"),
            ]
            for raw_name, family, changes, tradeoff in anchor_specs:
                source = "controller_rank_profile_near_pdd_repair"
                if _repair_key(source, family, changes) in behavior_blocked_repairs:
                    continue
                try:
                    profile = _profile_with_changes(anchor_profile, changes, default_n=config.n)
                    signature = rank_profile_signature(profile, default_n=config.n)
                except Exception:
                    continue
                if signature in seen_profiles or signature in tried_profiles or profile == anchor_profile:
                    continue
                seen_profiles.add(signature)
                candidates.append(
                    {
                        "candidate_type": CANDIDATE_RANK_PROFILE,
                        "name": _candidate_name(f"{raw_name}_iter_{anchor_iter}"),
                        "description": f"Controller-generated near-PDD repair from iteration {anchor_iter}: {tradeoff}.",
                        "metadata": {
                            "source": source,
                            "search_mode": search_mode,
                            "parent_anchor": f"iteration_{anchor_iter}",
                            "hypothesis_family": family,
                            "expected_tradeoff": tradeoff,
                            "changed_keys": sorted(changes),
                            "anchor_profit_over_max_drawdown": anchor.get("profit_over_max_drawdown"),
                            "anchor_profit_over_max_drawdown_gap": anchor.get("profit_over_max_drawdown_gap"),
                        },
                        "rank_profile": profile,
                    }
                )

    for raw_name, family, changes, tradeoff in queue_specs:
        try:
            profile = _profile_with_changes(base, changes, default_n=config.n)
            signature = rank_profile_signature(profile, default_n=config.n)
        except Exception:
            continue
        if signature in seen_profiles or signature in tried_profiles or profile == base:
            continue
        seen_profiles.add(signature)
        structural_change = any(key in STRUCTURAL_RANK_KEYS and profile.get(key) != base.get(key) for key in profile)
        candidates.append(
            {
                "candidate_type": CANDIDATE_RANK_PROFILE,
                "name": _candidate_name(raw_name),
                "description": f"Controller-generated repair from optimized baseline: {tradeoff}.",
                "metadata": {
                    "source": "controller_rank_profile_repair_queue",
                    "search_mode": "structured_explore" if structured or structural_change and raw_name.startswith("top3_") else search_mode,
                    "parent_anchor": "optimized_baseline",
                    "hypothesis_family": family,
                    "expected_tradeoff": tradeoff,
                    "changed_keys": sorted(changes),
                },
                "rank_profile": profile,
            }
        )
    return candidates

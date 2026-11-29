"""Leaderboard rows, Pareto pool, candidate validation, backtest scoring, verification parsing and the Lean gate report.

Split out of the former strategy_loop.py; the strategy_loop package re-exports every name here.
"""
from __future__ import annotations

import ast
import csv
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from agent_market import paths as repo_paths
from .config import (
    BANNED_STRATEGY_IMPORTS, BEHAVIOR_DUPLICATE_STATUSES, CANDIDATE_FREQTRADE_STRATEGY,
    CANDIDATE_RANK_PROFILE, CANDIDATE_TYPES, DEFAULT_END, DEFAULT_START, FAILED_ITERATION_SCORE,
    FIXED_FREQTRADE_STRATEGY, LEAN_GATE_OFF, PARETO_AXES, PARETO_MAX_TOTAL, RANK_PROFILE_KEYS,
    SCORE_COMPOSITE, SCORE_FREQTRADE, SCORE_RESEARCH, StrategyLoopConfig, VALIDATION_TRIPLE_HOLDOUT,
    VERIFICATION_FAILED, VERIFICATION_INCONCLUSIVE, VERIFICATION_PASSED, VERIFICATION_PENDING,
    VERIFICATION_STATUSES, _as_repo_meta, _coerce_finite_float, _coerce_int, _date_from_iso,
    _validate_candidate_state_matches_profile, load_json, normalize_rank_profile, parse_timerange,
    rank_profile_signature, scaled_gate_values,
)
from .repair import (
    _curve_regime_stability, _row_rank_profile, _row_stage_signal_fingerprint,
    _signal_behavior_duplicate,
)


def _compact_leaderboard_row(row: Mapping[str, Any]) -> dict[str, Any]:
    candidate = row.get("candidate") if isinstance(row.get("candidate"), Mapping) else {}
    metrics = row.get("metrics") if isinstance(row.get("metrics"), Mapping) else {}
    research_metrics = row.get("research_metrics") if isinstance(row.get("research_metrics"), Mapping) else metrics
    freqtrade_metrics = row.get("freqtrade_metrics") if isinstance(row.get("freqtrade_metrics"), Mapping) else {}
    lean_metrics = row.get("lean_metrics") if isinstance(row.get("lean_metrics"), Mapping) else {}
    score_components = row.get("score_components") if isinstance(row.get("score_components"), Mapping) else {}
    return {
        "iteration": row.get("iteration"),
        "name": candidate.get("name") if isinstance(candidate, Mapping) else None,
        "candidate_type": candidate.get("candidate_type") if isinstance(candidate, Mapping) else None,
        "candidate_path": row.get("candidate_path"),
        "rank_profile": candidate.get("rank_profile") if isinstance(candidate, Mapping) else row.get("parameters"),
        "parameter_signature": row.get("parameter_signature"),
        "score": row.get("score"),
        "score_components": {
            key: score_components.get(key)
            for key in (
                "score_mode",
                "research_score",
                "freqtrade_score",
                "composite_score",
                "selection_reason",
                "lean_score",
                "blended_score",
                "score_lean_weight",
                "regime_stability_score",
            )
            if key in score_components
        },
        "constraints_ok": row.get("constraints_ok"),
        "metrics": {
            key: metrics.get(key)
            for key in (
                "profit_pct",
                "max_drawdown_pct",
                "trades",
                "profit_over_max_drawdown",
                "simulated_liquidations",
                "liquidation_rejects",
                "avg_turnover",
                "kill_mode_count",
            )
            if key in metrics
        },
        "research_metrics": {
            key: research_metrics.get(key)
            for key in ("profit_pct", "max_drawdown_pct", "trades", "profit_over_max_drawdown")
            if key in research_metrics
        },
        "freqtrade_metrics": {
            key: freqtrade_metrics.get(key)
            for key in ("ok", "profit_pct", "max_drawdown_pct", "trades", "profit_over_max_drawdown", "backtest_zip")
            if key in freqtrade_metrics
        },
        "lean_gate_status": row.get("lean_gate_status"),
        "lean_comparison_status": row.get("lean_comparison_status"),
        "lean_metrics": {
            key: lean_metrics.get(key)
            for key in ("final_equity", "max_drawdown", "trades", "orders", "turnover", "max_gross", "fee_cost", "ending_open_positions")
            if key in lean_metrics
        },
        "lean_score": row.get("lean_score"),
        "lean_analysis_summary": row.get("lean_analysis_summary") or {},
        "violations": row.get("violations") or [],
        "window_metrics": {
            key: value
            for key, value in (row.get("window_metrics") or {}).items()
            if key != "blind"
        } if isinstance(row.get("window_metrics"), Mapping) else {},
        "verification_status": row.get("verification_status"),
        "promotion_eligible": row.get("promotion_eligible"),
        "pareto_eligible": row.get("pareto_eligible"),
        "behavior_novelty": row.get("behavior_novelty") or {},
        "signal_fingerprints": row.get("signal_fingerprints") or {},
        "pareto_axes": row.get("pareto_axes") or [],
        "artifact_refs": row.get("artifact_refs") or {},
        "diagnostics": row.get("diagnostics") or (row.get("promotion") or {}).get("reason"),
    }


def _row_signature(row: Mapping[str, Any]) -> str:
    existing = str(row.get("parameter_signature") or "").strip()
    if existing:
        return existing
    profile = _row_rank_profile(row)
    if not profile:
        return ""
    try:
        return rank_profile_signature(profile)
    except Exception:
        return ""


def _score_component(row: Mapping[str, Any], key: str) -> Optional[float]:
    components = row.get("score_components") if isinstance(row.get("score_components"), Mapping) else {}
    value = components.get(key)
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    return score if math.isfinite(score) else None


def _metric_value(row: Mapping[str, Any], stage: str, key: str) -> Optional[float]:
    metrics = row.get(f"{stage}_metrics") if isinstance(row.get(f"{stage}_metrics"), Mapping) else {}
    value = metrics.get(key)
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _best_compact(rows: Sequence[Mapping[str, Any]], key_fn: Any) -> Optional[dict[str, Any]]:
    best_row: Optional[Mapping[str, Any]] = None
    best_value = float("-inf")
    for row in rows:
        value = key_fn(row)
        if value is None:
            continue
        if float(value) > best_value:
            best_value = float(value)
            best_row = row
    return _compact_leaderboard_row(best_row) if best_row is not None else None


def _row_identity(row: Mapping[str, Any]) -> str:
    signature = _row_signature(row)
    if signature:
        return f"sig:{signature}"
    path = str(row.get("candidate_path") or "").strip()
    if path:
        return f"path:{path}"
    return f"iter:{row.get('run_id')}:{row.get('iteration')}"


def _research_robustness_score(row: Mapping[str, Any]) -> Optional[float]:
    explicit = _score_component(row, "research_robustness_score")
    if explicit is not None:
        return explicit
    research_pdd = _metric_value(row, "research", "profit_over_max_drawdown")
    research_profit = _metric_value(row, "research", "profit_pct")
    freqtrade_profit = _metric_value(row, "freqtrade", "profit_pct")
    metrics = row.get("metrics") if isinstance(row.get("metrics"), Mapping) else {}
    turnover = metrics.get("avg_turnover")
    try:
        turnover_f = float(turnover or 0.0)
    except (TypeError, ValueError):
        turnover_f = 0.0
    if research_pdd is None:
        return None
    profit_gap = abs(float(research_profit or 0.0) - float(freqtrade_profit or 0.0))
    return float(research_pdd) * 100.0 - profit_gap - max(0.0, turnover_f - 2.0) * 10.0


def _regime_stability_score(row: Mapping[str, Any]) -> Optional[float]:
    explicit = _score_component(row, "regime_stability_score")
    if explicit is not None:
        return explicit
    window_metrics = row.get("window_metrics") if isinstance(row.get("window_metrics"), Mapping) else {}
    validation = window_metrics.get("validation") if isinstance(window_metrics.get("validation"), Mapping) else {}
    stability = validation.get("regime_stability") if isinstance(validation.get("regime_stability"), Mapping) else {}
    if stability.get("score") is not None:
        try:
            return float(stability["score"])
        except (TypeError, ValueError):
            return None
    positive_ratio = stability.get("positive_subwindow_ratio")
    worst_profit = stability.get("worst_subwindow_profit_pct")
    profit_std = stability.get("profit_std")
    if positive_ratio is None and worst_profit is None and profit_std is None:
        return None
    return float(positive_ratio or 0.0) * 100.0 + float(worst_profit or 0.0) - float(profit_std or 0.0)


def _axis_value(axis: str, row: Mapping[str, Any]) -> Optional[float]:
    if not _pareto_row_eligible(row):
        return None
    if axis == "best_validation_composite":
        return _score_component(row, "composite_score")
    if axis == "best_validation_freqtrade_profit":
        return _metric_value(row, "freqtrade", "profit_pct")
    if axis == "best_validation_freqtrade_profit_over_drawdown":
        return _metric_value(row, "freqtrade", "profit_over_max_drawdown")
    if axis == "lowest_validation_drawdown_positive_profit":
        profit = _metric_value(row, "freqtrade", "profit_pct")
        if profit is None:
            profit = _metric_value(row, "research", "profit_pct")
        trades = _metric_value(row, "freqtrade", "trades")
        if trades is None:
            trades = _metric_value(row, "research", "trades")
        drawdown = _metric_value(row, "freqtrade", "max_drawdown_pct")
        if drawdown is None:
            drawdown = _metric_value(row, "research", "max_drawdown_pct")
        if profit is None or drawdown is None or profit <= 0:
            return None
        if row.get("constraints_ok") is False and (trades is None or trades < 1):
            return None
        return -float(drawdown)
    if axis == "best_research_robustness":
        return _research_robustness_score(row)
    if axis == "best_regime_stability":
        return _regime_stability_score(row)
    return None


def _pareto_row_eligible(row: Mapping[str, Any]) -> bool:
    if row.get("pareto_eligible") is False:
        return False
    if row.get("constraints_ok") is not True:
        return False
    behavior = row.get("behavior_novelty") if isinstance(row.get("behavior_novelty"), Mapping) else {}
    if str(behavior.get("status") or "").strip().lower() in BEHAVIOR_DUPLICATE_STATUSES:
        return False
    status = str(row.get("verification_status") or "").strip().lower()
    if status == VERIFICATION_FAILED:
        return False
    raw_score = row.get("score")
    if raw_score is not None:
        try:
            if float(raw_score) <= FAILED_ITERATION_SCORE:
                return False
        except (TypeError, ValueError):
            return False
    return True


def build_pareto_pool(
    rows: Sequence[Mapping[str, Any]],
    *,
    size_per_axis: int = 3,
    max_total: int = PARETO_MAX_TOTAL,
    excluded_signal_fingerprints: Optional[Sequence[Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    axis_rows: dict[str, list[dict[str, Any]]] = {}
    finalist_rows: dict[str, dict[str, Any]] = {}
    finalist_axes: dict[str, list[str]] = {}
    selected_signal_fingerprints: list[dict[str, Any]] = [
        dict(fp)
        for fp in (excluded_signal_fingerprints or [])
        if isinstance(fp, Mapping) and _coerce_int(fp.get("active_rows"), 0) > 0
    ]
    selected_signal_identities: set[str] = set()
    for axis in PARETO_AXES:
        scored: list[tuple[float, Mapping[str, Any]]] = []
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            value = _axis_value(axis, row)
            if value is None or not math.isfinite(float(value)):
                continue
            scored.append((float(value), row))
        scored.sort(key=lambda item: item[0], reverse=True)
        selected: list[dict[str, Any]] = []
        axis_seen: set[str] = set()
        for value, row in scored:
            ident = _row_identity(row)
            if ident in axis_seen:
                continue
            current_fp = _row_stage_signal_fingerprint(row, "validation")
            if (
                current_fp
                and ident not in selected_signal_identities
                and any(_signal_behavior_duplicate(current_fp, prior_fp) for prior_fp in selected_signal_fingerprints)
            ):
                continue
            axis_seen.add(ident)
            compact = _compact_leaderboard_row(row)
            compact["axis_value"] = value
            selected.append(compact)
            if current_fp and ident not in selected_signal_identities:
                selected_signal_fingerprints.append(current_fp)
                selected_signal_identities.add(ident)
            if len(selected) >= int(size_per_axis):
                break
        axis_rows[axis] = selected
        for compact in selected:
            ident = str(compact.get("parameter_signature") or compact.get("candidate_path") or compact.get("iteration"))
            if ident not in finalist_rows and len(finalist_rows) >= int(max_total):
                continue
            finalist_rows.setdefault(ident, compact)
            finalist_axes.setdefault(ident, [])
            if axis not in finalist_axes[ident]:
                finalist_axes[ident].append(axis)

    finalists: list[dict[str, Any]] = []
    for ident, compact in finalist_rows.items():
        item = dict(compact)
        item["pareto_axes"] = finalist_axes.get(ident, [])
        finalists.append(item)
    return {
        "version": "factor-strategy-loop-pareto-pool-v1",
        "updated_at": time.time(),
        "axes": axis_rows,
        "finalists": finalists[: int(max_total)],
        "size_per_axis": int(size_per_axis),
        "max_total": int(max_total),
    }


def _safe_relative_path(base: Path, raw: str | Path) -> Path:
    candidate = Path(raw)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (base / candidate).resolve()
    try:
        resolved.relative_to(base.resolve())
    except ValueError as exc:
        raise ValueError(f"path escapes iteration workspace: {raw}") from exc
    return resolved


def validate_strategy_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ValueError(f"strategy file does not exist: {path}")
    if path.suffix != ".py":
        raise ValueError(f"strategy file must be .py: {path}")
    source = path.read_text(encoding="utf-8")
    repo_root_s = str(repo_paths.REPO_ROOT)
    if repo_root_s in source:
        raise ValueError("strategy must not hard-code absolute repository paths")
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        raise ValueError(f"strategy syntax error: {exc}") from exc

    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module.split(".", 1)[0])
    banned = sorted(set(imports) & BANNED_STRATEGY_IMPORTS)
    if banned:
        raise ValueError(f"strategy imports banned modules: {banned}")

    class_names: list[str] = []
    istrategy_classes: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        class_names.append(node.name)
        for base in node.bases:
            if isinstance(base, ast.Name) and base.id == "IStrategy":
                istrategy_classes.append(node.name)
            elif isinstance(base, ast.Attribute) and base.attr == "IStrategy":
                istrategy_classes.append(node.name)
    if not istrategy_classes:
        raise ValueError("strategy must define a class inheriting from IStrategy")
    if "freqtrade" not in imports:
        raise ValueError("strategy must import freqtrade.strategy.IStrategy")
    if "read_feather" not in source:
        raise ValueError("strategy must read exported rank signal feather files")
    required_signal_cols = ("rp_target_weight", "rp_side")
    missing_cols = [col for col in required_signal_cols if col not in source]
    if missing_cols:
        raise ValueError(f"strategy must consume exported rank columns: {missing_cols}")
    if "RP_SIGNAL_DIR" not in source and "RP_TAG" not in source:
        raise ValueError("strategy must support RP_SIGNAL_DIR or RP_TAG signal discovery")
    return {
        "path": str(path),
        "class_names": class_names,
        "istrategy_classes": istrategy_classes,
        "imports": sorted(set(imports)),
    }


def validate_candidate(candidate_path: str | Path, *, default_n: int = 50) -> dict[str, Any]:
    path = Path(candidate_path).resolve()
    if not path.exists():
        raise ValueError(f"candidate.json does not exist: {path}")
    workspace = path.parent.resolve()
    payload = load_json(path, {})
    if not isinstance(payload, dict):
        raise ValueError("candidate.json must contain an object")

    ctype = str(payload.get("candidate_type") or payload.get("type") or "").strip().lower()
    if ctype not in CANDIDATE_TYPES:
        raise ValueError(f"candidate_type must be one of {sorted(CANDIDATE_TYPES)}, got {ctype!r}")
    name = str(payload.get("name") or path.parent.name).strip() or path.parent.name

    rank_profile_raw = payload.get("rank_profile") or payload.get("profile") or payload.get("params") or {}
    if not rank_profile_raw:
        rank_profile_raw = {k: v for k, v in payload.items() if k in RANK_PROFILE_KEYS}
    if ctype == CANDIDATE_RANK_PROFILE and not isinstance(rank_profile_raw, Mapping):
        raise ValueError("rank_profile candidate requires an object rank_profile")
    if rank_profile_raw and not isinstance(rank_profile_raw, Mapping):
        raise ValueError("rank_profile must be an object")
    rank_profile = normalize_rank_profile(rank_profile_raw, default_n=default_n) if rank_profile_raw or ctype == CANDIDATE_RANK_PROFILE else {}
    if ctype == CANDIDATE_RANK_PROFILE:
        _validate_candidate_state_matches_profile(rank_profile)

    strategy_info: Optional[dict[str, Any]] = None
    strategy_path_raw = payload.get("strategy_path") or ("strategy.py" if ctype == CANDIDATE_FREQTRADE_STRATEGY else "")
    if ctype == CANDIDATE_FREQTRADE_STRATEGY:
        strategy_path = _safe_relative_path(workspace, strategy_path_raw)
        strategy_info = validate_strategy_file(strategy_path)
    elif strategy_path_raw:
        raise ValueError("rank_profile candidates must not include strategy_path or write strategy.py")

    normalized = {
        "candidate_type": ctype,
        "name": name,
        "description": str(payload.get("description") or ""),
        "rank_profile": rank_profile,
        "strategy_path": strategy_path_raw if strategy_path_raw else None,
        "metadata": payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {},
        "path": str(path),
        "workspace": str(workspace),
        "strategy_validation": strategy_info,
    }
    return normalized


def _candidate_state_should_use_fallback(raw: str, fallback: Optional[Path]) -> bool:
    if fallback is None:
        return False
    raw_path = Path(raw)
    if not raw_path.parts:
        return True
    if len(raw_path.parts) == 1:
        return True
    return raw_path.name == fallback.name


def _resolve_candidate_state_value(value: Any, fallback: Optional[Path]) -> Optional[str]:
    raw = str(value or "").strip()
    if raw:
        resolved = repo_paths.resolve_repo_path(raw)
        if not resolved.exists() and _candidate_state_should_use_fallback(raw, fallback):
            return str(fallback) if fallback else str(resolved)
        return str(resolved)
    return str(fallback) if fallback else None


def _candidate_state_selection_window(candidate_state: Any) -> Optional[tuple[str, str, str]]:
    raw = str(candidate_state or "").strip()
    if not raw:
        return None
    path = repo_paths.resolve_repo_path(raw)
    if not path.exists():
        return None
    try:
        payload = load_json(path, {})
    except Exception:
        return None
    cfg = payload.get("config") if isinstance(payload, Mapping) else {}
    if not isinstance(cfg, Mapping):
        return None
    mode = str(cfg.get("eval_mode") or "legacy").strip().lower()
    if mode in {"portfolio", "composite"}:
        window = cfg.get("val3") or cfg.get("oos")
    else:
        window = cfg.get("oos") or cfg.get("val3")
    if not isinstance(window, Sequence) or isinstance(window, (str, bytes)) or len(window) < 2:
        return None
    start = str(window[0] or "").strip()
    end = str(window[1] or "").strip()
    if not start or not end:
        return None
    return mode, start, end


def _assert_candidate_state_pre_search(candidate_state: Any, config: StrategyLoopConfig) -> None:
    if str(config.validation_protocol or "").strip().lower() != VALIDATION_TRIPLE_HOLDOUT:
        return
    selection = _candidate_state_selection_window(candidate_state)
    if selection is None:
        return
    mode, selection_start, selection_end = selection
    search_start, _ = parse_timerange(config.search_timerange)
    try:
        selection_end_date = _date_from_iso(selection_end)
        search_start_date = _date_from_iso(search_start)
    except Exception:
        return
    if selection_end_date <= search_start_date:
        return
    raise ValueError(
        "candidate_state mining selection window overlaps formal search/validation/blind: "
        f"eval_mode={mode} selection={selection_start}:{selection_end} "
        f"search_start={search_start}. Re-mine with selection ending on or before search_start."
    )


def score_backtest_result(
    metrics: Mapping[str, Any],
    *,
    min_trades: int = 80,
    max_drawdown_pct: float = 25.0,
    min_profit_over_dd: float = 1.2,
    target_profit_pct: float = 25.0,
) -> dict[str, Any]:
    profit_pct = float(metrics.get("total_return_pct") or metrics.get("profit_total_pct") or metrics.get("profit_pct") or 0.0)
    max_dd_pct = float(metrics.get("max_drawdown_pct") or 0.0)
    trades = int(metrics.get("trades") or metrics.get("total_trades") or 0)
    profit_over_dd = float(
        metrics.get("profit_over_max_drawdown")
        if metrics.get("profit_over_max_drawdown") is not None
        else profit_pct / max(max_dd_pct, 1e-9)
    )
    simulated_liquidations = int(metrics.get("simulated_liquidations") or 0)
    liquidation_rejects = int(metrics.get("liquidation_rejects") or 0)
    avg_turnover = float(metrics.get("avg_turnover") or 0.0)
    risk_mode_counts = metrics.get("risk_mode_counts") or {}
    kill_count = 0
    if isinstance(risk_mode_counts, Mapping):
        kill_count = sum(int(v or 0) for k, v in risk_mode_counts.items() if str(k) not in {"normal", "None", ""})
    concentration = float(metrics.get("dominant_pair_profit_share") or metrics.get("max_pair_profit_share") or 0.0)

    violations: list[str] = []
    if simulated_liquidations > 0:
        violations.append(f"simulated_liquidations={simulated_liquidations} > 0")
    if liquidation_rejects > 0:
        violations.append(f"liquidation_rejects={liquidation_rejects} > 0")
    if max_dd_pct > float(max_drawdown_pct):
        violations.append(f"max_drawdown_pct={max_dd_pct:.4g} > {max_drawdown_pct:.4g}")
    if trades < int(min_trades):
        violations.append(f"trades={trades} < {int(min_trades)}")
    if profit_over_dd < float(min_profit_over_dd):
        violations.append(f"profit_over_max_drawdown={profit_over_dd:.4g} < {min_profit_over_dd:.4g}")

    constraints_ok = not violations
    score = 1_000_000.0 if constraints_ok else 0.0
    score += profit_over_dd * 1000.0
    score += profit_pct * 10.0
    score += min(trades, 1000) * 0.05
    score -= max_dd_pct * 5.0
    score -= simulated_liquidations * 500.0
    score -= liquidation_rejects * 10.0
    score -= kill_count * 0.5
    score -= max(0.0, avg_turnover - 2.0) * 20.0
    score -= max(0.0, concentration - 0.5) * 200.0
    if profit_pct > 0:
        score += 1000.0
    elif profit_pct < 0:
        score -= 1000.0
    if profit_pct >= target_profit_pct:
        score += 25.0
    if violations:
        score -= len(violations) * 100.0

    return {
        "score": float(score),
        "constraints_ok": constraints_ok,
        "violations": violations,
        "metrics": {
            "profit_pct": profit_pct,
            "max_drawdown_pct": max_dd_pct,
            "trades": trades,
            "profit_over_max_drawdown": profit_over_dd,
            "simulated_liquidations": simulated_liquidations,
            "liquidation_rejects": liquidation_rejects,
            "avg_turnover": avg_turnover,
            "kill_mode_count": kill_count,
            "dominant_pair_profit_share": concentration,
        },
        "promotion_reason": "passes hard gates" if constraints_ok else "; ".join(violations),
    }


def _score_quality(scored: Mapping[str, Any]) -> float:
    score = float(scored.get("score") or 0.0)
    return score - (1_000_000.0 if bool(scored.get("constraints_ok")) else 0.0)


def _freqtrade_metrics_from_backtest(backtest: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    freqtrade = backtest.get("freqtrade_backtest") if isinstance(backtest.get("freqtrade_backtest"), Mapping) else {}
    if not isinstance(freqtrade, Mapping):
        return {}, {}
    raw_metrics = freqtrade.get("metrics") if isinstance(freqtrade.get("metrics"), Mapping) else {}
    metrics = dict(raw_metrics)
    summary = freqtrade.get("summary") if isinstance(freqtrade.get("summary"), Mapping) else {}
    if summary:
        metrics.setdefault("profit_pct", summary.get("profit_total_pct"))
        metrics.setdefault("max_drawdown_pct", summary.get("max_drawdown_pct") or summary.get("max_drawdown_account"))
        metrics.setdefault("trades", summary.get("trades") or summary.get("total_trades"))
        profit = metrics.get("profit_pct")
        drawdown = metrics.get("max_drawdown_pct")
        if metrics.get("profit_over_max_drawdown") is None and profit is not None and drawdown is not None:
            metrics["profit_over_max_drawdown"] = float(profit) / max(float(drawdown), 1e-9)
    if freqtrade.get("ok") is not None:
        metrics["ok"] = bool(freqtrade.get("ok"))
    return metrics, dict(freqtrade)


def _score_freqtrade_stage(
    backtest: Mapping[str, Any],
    *,
    min_trades: int,
    max_drawdown_pct: float,
    min_profit_over_dd: float,
    target_profit_pct: float,
) -> dict[str, Any]:
    metrics, freqtrade = _freqtrade_metrics_from_backtest(backtest)
    if freqtrade and freqtrade.get("skipped"):
        reason = str(freqtrade.get("reason") or "freqtrade_backtest skipped")
        return {
            "score": FAILED_ITERATION_SCORE,
            "constraints_ok": False,
            "violations": [reason],
            "metrics": {},
            "promotion_reason": reason,
        }
    scored = score_backtest_result(
        metrics,
        min_trades=min_trades,
        max_drawdown_pct=max_drawdown_pct,
        min_profit_over_dd=min_profit_over_dd,
        target_profit_pct=target_profit_pct,
    )
    if not freqtrade:
        scored["constraints_ok"] = False
        scored["violations"] = ["freqtrade_backtest missing", *list(scored.get("violations") or [])]
        scored["score"] = _score_quality(scored) - 1_000_000.0
        scored["promotion_reason"] = "; ".join(scored["violations"])
        return scored
    if not bool(freqtrade.get("ok")):
        reason = str(freqtrade.get("reason") or freqtrade.get("error") or "freqtrade_backtest failed")
        scored["constraints_ok"] = False
        scored["violations"] = [reason, *list(scored.get("violations") or [])]
        scored["score"] = _score_quality(scored) - 1_000_000.0
        scored["promotion_reason"] = "; ".join(scored["violations"])
    return scored


def score_strategy_loop_backtest(
    backtest: Mapping[str, Any],
    config: StrategyLoopConfig,
    *,
    gates: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    gate_values = gates or {}
    min_trades = int(gate_values.get("min_trades", config.min_trades))
    max_drawdown_pct = float(gate_values.get("max_drawdown_pct", config.max_drawdown_pct))
    min_profit_over_dd = float(gate_values.get("min_profit_over_dd", config.min_profit_over_dd))
    target_profit_pct = float(gate_values.get("target_profit_pct", config.target_profit_pct))
    research = score_backtest_result(
        backtest,
        min_trades=min_trades,
        max_drawdown_pct=max_drawdown_pct,
        min_profit_over_dd=min_profit_over_dd,
        target_profit_pct=target_profit_pct,
    )
    freqtrade = _score_freqtrade_stage(
        backtest,
        min_trades=min_trades,
        max_drawdown_pct=max_drawdown_pct,
        min_profit_over_dd=min_profit_over_dd,
        target_profit_pct=target_profit_pct,
    )

    research_ok = bool(research.get("constraints_ok"))
    freqtrade_ok = bool(freqtrade.get("constraints_ok"))
    research_score = float(research.get("score") or 0.0)
    freqtrade_score = float(freqtrade.get("score") or 0.0)
    composite_violations = [f"research: {v}" for v in research.get("violations") or []]
    composite_violations.extend(f"freqtrade: {v}" for v in freqtrade.get("violations") or [])
    composite_ok = research_ok and freqtrade_ok
    composite_score = (
        2_000_000.0 + _score_quality(freqtrade) + _score_quality(research) * 0.001
        if composite_ok
        else -1_000_000.0
        + _score_quality(freqtrade)
        + _score_quality(research) * 0.001
        - len(composite_violations) * 1000.0
    )

    if config.score_mode == SCORE_FREQTRADE:
        selected_score = freqtrade_score
        selected_ok = freqtrade_ok
        selected_violations = list(freqtrade.get("violations") or [])
        selection_reason = "score_mode=freqtrade selected fixed Freqtrade metrics"
        selected_metrics = dict(freqtrade.get("metrics") or {})
    elif config.score_mode == SCORE_COMPOSITE:
        selected_score = composite_score
        selected_ok = composite_ok
        selected_violations = composite_violations
        selection_reason = "score_mode=composite requires research and fixed Freqtrade gates; Freqtrade quality is primary"
        selected_metrics = dict(freqtrade.get("metrics") or {})
    else:
        selected_score = research_score
        selected_ok = research_ok
        selected_violations = list(research.get("violations") or [])
        selection_reason = "score_mode=research selected research rank-backtest metrics"
        selected_metrics = dict(research.get("metrics") or {})

    return {
        "score": float(selected_score),
        "constraints_ok": bool(selected_ok),
        "violations": selected_violations,
        "metrics": dict(research.get("metrics") or {}),
        "selected_metrics": selected_metrics,
        "research_metrics": dict(research.get("metrics") or {}),
        "freqtrade_metrics": dict(freqtrade.get("metrics") or {}),
        "research_evaluation": research,
        "freqtrade_evaluation": freqtrade,
        "score_components": {
            "score_mode": config.score_mode,
            "gate_min_trades": min_trades,
            "gate_target_profit_pct": target_profit_pct,
            "gate_window_days": gate_values.get("window_days"),
            "gate_full_days": gate_values.get("full_days"),
            "research_score": research_score,
            "freqtrade_score": freqtrade_score,
            "composite_score": float(composite_score),
            "research_constraints_ok": research_ok,
            "freqtrade_constraints_ok": freqtrade_ok,
            "composite_constraints_ok": composite_ok,
            "selection_reason": selection_reason,
        },
        "promotion_reason": "passes selected hard gates" if selected_ok else "; ".join(selected_violations),
    }


def _score_lean_result(
    lean_metrics: Mapping[str, Any],
    lean_analysis: Optional[Mapping[str, Any]],
    config: "StrategyLoopConfig",
) -> float:
    """Compute a score from LEAN backtest metrics and time-period analysis."""
    total_return = float(lean_metrics.get("total_return") or 0.0)
    profit_pct = total_return * 100.0
    max_dd = float(lean_metrics.get("max_drawdown") or 0.0)
    max_dd_pct = max_dd * 100.0
    profit_over_dd = float(lean_metrics.get("profit_over_max_drawdown") or 0.0)
    trades = float(lean_metrics.get("trades") or 0.0)

    score = 0.0
    score += profit_pct * 10.0
    score -= max_dd_pct * 5.0
    score += profit_over_dd * 1000.0
    score += min(trades, 1000) * 0.05
    if profit_pct > 0:
        score += 1000.0
    elif profit_pct < 0:
        score -= 1000.0
    if profit_pct >= float(getattr(config, "target_profit_pct", 25.0)):
        score += 25.0

    # Time-period adjustments from lean_analysis
    if isinstance(lean_analysis, Mapping):
        regime = lean_analysis.get("regime_segments") if isinstance(lean_analysis.get("regime_segments"), Mapping) else {}
        dd_episodes = lean_analysis.get("drawdown_episodes") if isinstance(lean_analysis.get("drawdown_episodes"), list) else []
        pair_contrib = lean_analysis.get("pair_contribution") if isinstance(lean_analysis.get("pair_contribution"), Mapping) else {}

        consecutive_loss = int(regime.get("consecutive_loss_months") or 0)
        if consecutive_loss >= 3:
            score -= 500.0
        worst_month_ret = float((regime.get("worst_month") or {}).get("return_pct") or 0.0)
        if worst_month_ret < -20.0:
            score -= 300.0
        pos_pct = float(regime.get("positive_month_pct") or 0.0)
        if pos_pct >= 60.0:
            score += 500.0

        herfindahl = pair_contrib.get("herfindahl_index")
        if herfindahl is not None and float(herfindahl) > 0.5:
            score -= 200.0

        total_dd_depth = sum(abs(float(ep.get("depth_pct") or 0.0)) for ep in dd_episodes)
        if total_dd_depth > 50.0:
            score -= 500.0

    return float(score)


def apply_lean_score_blend(
    evaluation: dict[str, Any],
    config: "StrategyLoopConfig",
) -> None:
    """Blend LEAN score into evaluation in-place. Must be called after lean_gate is loaded."""
    lean_gate = evaluation.get("lean_gate")
    if not isinstance(lean_gate, Mapping):
        # No LEAN data: penalize rank score to discourage LEAN-free candidates in leaderboard
        rank_score = float(evaluation.get("score") or float("-inf"))
        if math.isfinite(rank_score) and _lean_gate_active(config):
            evaluation["score"] = rank_score * 0.5
            (evaluation.setdefault("score_components", {}))["lean_penalty"] = "no_lean_data_0.5x"
        return

    lean_metrics = lean_gate.get("lean_metrics")
    if not isinstance(lean_metrics, Mapping):
        return

    lean_analysis = evaluation.get("lean_analysis")
    lean_score = _score_lean_result(lean_metrics, lean_analysis, config)
    rank_score = float(evaluation.get("score") or 0.0)
    w = float(getattr(config, "score_lean_weight", 0.7))
    w = max(0.0, min(1.0, w))
    blended = (1.0 - w) * rank_score + w * lean_score
    evaluation["score"] = float(blended)
    sc = evaluation.setdefault("score_components", {})
    sc["lean_score"] = float(lean_score)
    sc["rank_score_pre_blend"] = float(rank_score)
    sc["blended_score"] = float(blended)
    sc["score_lean_weight"] = float(w)


def _lean_analysis_summary(lean_analysis: Optional[Any]) -> dict[str, Any]:
    """Extract compact summary from lean_analysis dict for leaderboard rows."""
    if not isinstance(lean_analysis, Mapping):
        return {}
    regime = lean_analysis.get("regime_segments") if isinstance(lean_analysis.get("regime_segments"), Mapping) else {}
    dd_episodes = lean_analysis.get("drawdown_episodes") if isinstance(lean_analysis.get("drawdown_episodes"), list) else []
    pair_contrib = lean_analysis.get("pair_contribution") if isinstance(lean_analysis.get("pair_contribution"), Mapping) else {}
    worst_month = regime.get("worst_month") or {}
    best_month = regime.get("best_month") or {}
    top_dd = dd_episodes[0] if dd_episodes else {}
    return {
        "worst_month": {"period": worst_month.get("period"), "return_pct": worst_month.get("return_pct")},
        "best_month": {"period": best_month.get("period"), "return_pct": best_month.get("return_pct")},
        "consecutive_loss_months": regime.get("consecutive_loss_months"),
        "positive_month_pct": regime.get("positive_month_pct"),
        "max_drawdown_episode_pct": top_dd.get("depth_pct"),
        "max_drawdown_recovery_days": top_dd.get("recovery_days"),
        "herfindahl_index": pair_contrib.get("herfindahl_index"),
        "top_winners": (pair_contrib.get("top_winners") or [])[:3],
        "top_losers": (pair_contrib.get("top_losers") or [])[:3],
    }


def _leaderboard_row_from_evaluation(
    evaluation: Mapping[str, Any],
    run_id: str,
    *,
    iteration: Any = None,
) -> dict[str, Any]:
    """Project an iteration evaluation into the canonical leaderboard row shape."""
    candidate = evaluation.get("candidate") if isinstance(evaluation.get("candidate"), Mapping) else {}
    lean_gate = evaluation.get("lean_gate") if isinstance(evaluation.get("lean_gate"), Mapping) else {}
    score_components = evaluation.get("score_components") if isinstance(evaluation.get("score_components"), Mapping) else {}
    return {
        "run_id": str(run_id),
        "iteration": evaluation.get("iteration") if iteration is None else iteration,
        "candidate_path": evaluation.get("candidate_path"),
        "candidate": candidate or evaluation.get("candidate"),
        "parameters": candidate.get("rank_profile") if isinstance(candidate, Mapping) else {},
        "strategy_path": candidate.get("strategy_path") if isinstance(candidate, Mapping) else None,
        "score": evaluation.get("score"),
        "score_components": evaluation.get("score_components") or {},
        "constraints_ok": evaluation.get("constraints_ok"),
        "metrics": evaluation.get("metrics"),
        "selected_metrics": evaluation.get("selected_metrics") or {},
        "research_metrics": evaluation.get("research_metrics") or evaluation.get("metrics"),
        "freqtrade_metrics": evaluation.get("freqtrade_metrics") or {},
        "lean_gate_status": lean_gate.get("status") if isinstance(lean_gate, Mapping) else None,
        "lean_comparison_status": lean_gate.get("comparison_status") if isinstance(lean_gate, Mapping) else None,
        "lean_metrics": lean_gate.get("lean_metrics") if isinstance(lean_gate, Mapping) else {},
        "lean_gate": evaluation.get("lean_gate"),
        "lean_score": score_components.get("lean_score") if isinstance(score_components, Mapping) else None,
        "lean_analysis_summary": _lean_analysis_summary(evaluation.get("lean_analysis")),
        "window_metrics": evaluation.get("window_metrics") or {},
        "verification_status": evaluation.get("verification_status") or VERIFICATION_PENDING,
        "promotion_eligible": evaluation.get("promotion_eligible"),
        "pareto_eligible": evaluation.get("pareto_eligible", True),
        "behavior_novelty": evaluation.get("behavior_novelty") or {},
        "signal_fingerprints": evaluation.get("signal_fingerprints") or {},
        "artifact_refs": evaluation.get("artifact_refs") or {},
        "parameter_signature": evaluation.get("parameter_signature"),
        "violations": evaluation.get("violations"),
        "diagnostics": evaluation.get("promotion_reason"),
        "promotion": evaluation.get("promotion"),
    }


def score_research_only_window(
    backtest: Mapping[str, Any],
    config: StrategyLoopConfig,
    *,
    gates: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Score a research-only discovery window without inventing Freqtrade failures."""
    gate_values = gates or {}
    min_trades = int(gate_values.get("min_trades", config.min_trades))
    max_drawdown_pct = float(gate_values.get("max_drawdown_pct", config.max_drawdown_pct))
    min_profit_over_dd = float(gate_values.get("min_profit_over_dd", config.min_profit_over_dd))
    target_profit_pct = float(gate_values.get("target_profit_pct", config.target_profit_pct))
    research = score_backtest_result(
        backtest,
        min_trades=min_trades,
        max_drawdown_pct=max_drawdown_pct,
        min_profit_over_dd=min_profit_over_dd,
        target_profit_pct=target_profit_pct,
    )
    research_score = float(research.get("score") or 0.0)
    research_ok = bool(research.get("constraints_ok"))
    return {
        "score": research_score,
        "constraints_ok": research_ok,
        "violations": list(research.get("violations") or []),
        "metrics": dict(research.get("metrics") or {}),
        "selected_metrics": dict(research.get("metrics") or {}),
        "research_metrics": dict(research.get("metrics") or {}),
        "freqtrade_metrics": {},
        "research_evaluation": research,
        "freqtrade_evaluation": {"skipped": True, "reason": "research-only search window"},
        "score_components": {
            "score_mode": SCORE_RESEARCH,
            "gate_min_trades": min_trades,
            "gate_target_profit_pct": target_profit_pct,
            "gate_window_days": gate_values.get("window_days"),
            "gate_full_days": gate_values.get("full_days"),
            "research_score": research_score,
            "freqtrade_score": None,
            "composite_score": research_score,
            "research_constraints_ok": research_ok,
            "freqtrade_constraints_ok": None,
            "composite_constraints_ok": research_ok,
            "selection_reason": "research-only discovery/search window; fixed Freqtrade is evaluated on validation/blind only",
        },
        "promotion_reason": "passes research search gates" if research_ok else "; ".join(research.get("violations") or []),
    }


def _stage_window_metrics(stage_result: Mapping[str, Any], evaluation: Mapping[str, Any]) -> dict[str, Any]:
    signals = stage_result.get("signals")
    signal_dir = ""
    if isinstance(signals, str):
        signal_dir = _as_repo_meta(Path(signals).parent) if signals else ""
    elif isinstance(signals, Mapping):
        all_path = signals.get("all")
        signal_dir = _as_repo_meta(Path(str(all_path)).parent) if all_path else ""
    metrics = {
        "timerange": stage_result.get("timerange"),
        "start": stage_result.get("start"),
        "end": stage_result.get("end"),
        "constraints_ok": evaluation.get("constraints_ok"),
        "score": evaluation.get("score"),
        "metrics": evaluation.get("selected_metrics") or evaluation.get("metrics") or {},
        "research_metrics": evaluation.get("research_metrics") or evaluation.get("metrics") or {},
        "freqtrade_metrics": evaluation.get("freqtrade_metrics") or {},
        "violations": evaluation.get("violations") or [],
        "signal_dir": signal_dir,
    }
    stability = _curve_regime_stability(stage_result)
    if stability:
        metrics["regime_stability"] = stability
    return metrics


def score_triple_holdout_backtest(backtest: Mapping[str, Any], config: StrategyLoopConfig) -> dict[str, Any]:
    stages = backtest.get("stages") if isinstance(backtest.get("stages"), Mapping) else {}
    search = stages.get("search") if isinstance(stages.get("search"), Mapping) else {}
    validation = stages.get("validation") if isinstance(stages.get("validation"), Mapping) else {}

    search_gates = scaled_gate_values(config, config.search_timerange)
    search_eval = score_research_only_window(search, config, gates=search_gates) if search else {
        "score": FAILED_ITERATION_SCORE,
        "constraints_ok": False,
        "violations": ["search window did not run"],
        "metrics": {},
        "selected_metrics": {},
        "research_metrics": {},
        "freqtrade_metrics": {},
        "score_components": {"score_mode": config.score_mode, "composite_score": FAILED_ITERATION_SCORE},
        "promotion_reason": "search window did not run",
    }

    if not validation:
        try:
            search_near_miss_score = float(search_eval.get("score") or 0.0)
        except (TypeError, ValueError):
            search_near_miss_score = 0.0
        if not math.isfinite(search_near_miss_score):
            search_near_miss_score = 0.0
        search_near_miss_score = min(search_near_miss_score, abs(FAILED_ITERATION_SCORE) - 1_000.0)
        near_miss_score = FAILED_ITERATION_SCORE + search_near_miss_score
        result = {
            "score": near_miss_score,
            "constraints_ok": False,
            "violations": ["validation window skipped because search gates failed"],
            "metrics": dict(search_eval.get("metrics") or {}),
            "selected_metrics": dict(search_eval.get("selected_metrics") or search_eval.get("metrics") or {}),
            "research_metrics": dict(search_eval.get("research_metrics") or search_eval.get("metrics") or {}),
            "freqtrade_metrics": {},
            "research_evaluation": {},
            "freqtrade_evaluation": {},
            "score_components": {
                "score_mode": config.score_mode,
                "research_score": search_eval.get("score"),
                "freqtrade_score": FAILED_ITERATION_SCORE,
                "composite_score": near_miss_score,
                "search_constraints_ok": search_eval.get("constraints_ok"),
                "selection_reason": "triple_holdout uses validation for promotion; validation was skipped, so leaderboard keeps the search near-miss score below any validation pass",
            },
            "promotion_reason": "validation window skipped because search gates failed",
            "window_metrics": {"search": _stage_window_metrics(search, search_eval) if search else {}},
            "selected_window": "validation",
        }
        return result

    validation_gates = scaled_gate_values(config, config.validation_timerange)
    validation_eval = score_strategy_loop_backtest(validation, config, gates=validation_gates)
    validation_eval["window_metrics"] = {
        "search": _stage_window_metrics(search, search_eval) if search else {},
        "validation": _stage_window_metrics(validation, validation_eval),
    }
    validation_stability = validation_eval["window_metrics"]["validation"].get("regime_stability")
    if isinstance(validation_stability, Mapping) and validation_stability.get("score") is not None:
        components = validation_eval.setdefault("score_components", {})
        if isinstance(components, dict):
            components["regime_stability_score"] = _coerce_finite_float(validation_stability.get("score"), 0.0)
    validation_eval["selected_window"] = "validation"
    validation_eval["promotion_reason"] = (
        "validation window passed selected hard gates"
        if validation_eval.get("constraints_ok")
        else str(validation_eval.get("promotion_reason") or "validation window failed")
    )
    return validation_eval


def _lower_key_map(row: Mapping[str, Any]) -> dict[str, Any]:
    return {str(k).strip().lower().replace(" ", "_"): v for k, v in row.items()}


def _boolish_false(value: Any) -> bool:
    return str(value or "").strip().lower() in {"", "0", "false", "no", "none", "nan"}


def _numeric_zero(value: Any) -> bool:
    try:
        return abs(float(value or 0.0)) <= 1e-12
    except (TypeError, ValueError):
        return _boolish_false(value)


def _lookahead_rows_from_log(path: str | Path, *, strategy: str) -> list[dict[str, Any]]:
    log_path = Path(path)
    if not log_path.exists():
        return []
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        if strategy not in line or "\u2502" not in line:
            continue
        cells = [cell.strip() for cell in line.split("\u2502") if cell.strip()]
        try:
            strategy_idx = next(idx for idx, cell in enumerate(cells) if cell == strategy)
        except StopIteration:
            continue
        tail = cells[strategy_idx:]
        if len(tail) < 5:
            continue
        rows.append(
            _lower_key_map(
                {
                    "strategy": tail[0],
                    "has_bias": tail[1],
                    "total_signals": tail[2],
                    "biased_entry_signals": tail[3],
                    "biased_exit_signals": tail[4],
                    "biased_indicators": tail[5] if len(tail) > 5 else "",
                }
            )
        )
    if rows:
        return rows
    if re.search(rf"{re.escape(strategy)}\s*:\s*no bias detected", text, flags=re.I):
        return [_lower_key_map({"strategy": strategy, "has_bias": "no", "total_signals": 0})]
    return []


def parse_lookahead_csv(
    path: str | Path,
    *,
    strategy: str = FIXED_FREQTRADE_STRATEGY,
    min_trades: int = 0,
    log_path: str | Path | None = None,
) -> dict[str, Any]:
    csv_path = Path(path)
    if not csv_path.exists():
        return {"status": VERIFICATION_INCONCLUSIVE, "violations": [f"lookahead csv missing: {csv_path}"], "rows": []}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = [_lower_key_map(row) for row in csv.DictReader(fh)]
    if not rows and log_path is not None:
        rows = _lookahead_rows_from_log(log_path, strategy=strategy)
    if not rows:
        return {"status": VERIFICATION_INCONCLUSIVE, "violations": ["lookahead csv has no rows"], "rows": []}

    strategy_l = str(strategy or "").strip().lower()
    target: Optional[dict[str, Any]] = None
    for row in rows:
        row_strategy = str(row.get("strategy") or row.get("strategy_name") or row.get("name") or "").strip().lower()
        if not strategy_l or row_strategy == strategy_l:
            target = row
            break
    if target is None:
        return {
            "status": VERIFICATION_FAILED,
            "violations": [f"lookahead csv has no target strategy row for {strategy}"],
            "rows": rows,
        }

    violations: list[str] = []
    has_bias = target.get("has_bias")
    if not _boolish_false(has_bias):
        violations.append(f"has_bias={has_bias}")
    for key in ("biased_entry_signals", "entry_biased_signals", "biased_entries"):
        if key in target and not _numeric_zero(target.get(key)):
            violations.append(f"{key}={target.get(key)}")
            break
    for key in ("biased_exit_signals", "exit_biased_signals", "biased_exits"):
        if key in target and not _numeric_zero(target.get(key)):
            violations.append(f"{key}={target.get(key)}")
            break
    indicators = target.get("biased_indicators") or target.get("biased_indicator") or ""
    if not _boolish_false(indicators):
        violations.append(f"biased_indicators={indicators}")
    if min_trades > 0:
        count_value = (
            target.get("total_signals")
            or target.get("signals")
            or target.get("trades")
            or target.get("total_trades")
            or target.get("entry_signal_count")
            or target.get("entries")
        )
        try:
            count = int(float(count_value or 0))
        except (TypeError, ValueError):
            count = 0
        if count < int(min_trades):
            violations.append(f"signals={count} < min_trades={int(min_trades)}")
    return {
        "status": VERIFICATION_FAILED if violations else VERIFICATION_PASSED,
        "violations": violations,
        "target_row": target,
        "rows": rows,
    }


def parse_recursive_output(path: str | Path) -> dict[str, Any]:
    raw_path = Path(path)
    if not raw_path.exists():
        return {"status": VERIFICATION_INCONCLUSIVE, "violations": [f"recursive artifact missing: {raw_path}"], "rows": []}
    text = raw_path.read_text(encoding="utf-8", errors="ignore")
    if raw_path.suffix.lower() == ".json":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            return {"status": VERIFICATION_INCONCLUSIVE, "violations": [f"recursive json parse failed: {exc}"], "rows": []}
        if isinstance(payload, Mapping):
            rows = payload.get("rows") or payload.get("analysis") or payload.get("results") or []
        else:
            rows = payload
        if not isinstance(rows, list):
            rows = [rows]
        normalized = [_lower_key_map(row) for row in rows if isinstance(row, Mapping)]
    elif raw_path.suffix.lower() == ".csv":
        with raw_path.open("r", encoding="utf-8-sig", newline="") as fh:
            normalized = [_lower_key_map(row) for row in csv.DictReader(fh)]
    else:
        if re.search(r"(not enough|insufficient|too few|sample)", text, flags=re.I):
            return {"status": VERIFICATION_INCONCLUSIVE, "violations": ["recursive log reports insufficient sample"], "rows": []}
        no_recursive = re.search(r"no variance on indicator\(s\) found due to recursive formula", text, flags=re.I)
        no_lookahead = re.search(r"no lookahead bias on indicators found", text, flags=re.I)
        if no_recursive and no_lookahead:
            return {"status": VERIFICATION_PASSED, "violations": [], "rows": []}
        if re.search(r"(recursive|indicator).{0,80}(bias|difference|diff|drift)", text, flags=re.I):
            if re.search(r"(?<![A-Za-z])([1-9]\d*|0\.\d*[1-9]\d*)(?![A-Za-z])", text):
                return {"status": VERIFICATION_FAILED, "violations": ["recursive log reports non-zero differences"], "rows": []}
        return {"status": VERIFICATION_PASSED, "violations": [], "rows": []}

    violations: list[str] = []
    for idx, row in enumerate(normalized):
        for key, value in row.items():
            key_s = str(key).lower()
            if not any(token in key_s for token in ("diff", "difference", "variance", "drift")):
                continue
            if not _numeric_zero(value):
                violations.append(f"row {idx} {key}={value}")
    return {
        "status": VERIFICATION_FAILED if violations else VERIFICATION_PASSED,
        "violations": violations,
        "rows": normalized,
    }


def combine_verification_status(results: Mapping[str, Any]) -> str:
    statuses = []
    for value in results.values():
        if isinstance(value, Mapping):
            status = str(value.get("status") or VERIFICATION_PENDING).lower()
            if status in VERIFICATION_STATUSES:
                statuses.append(status)
    if not statuses:
        return VERIFICATION_PENDING
    if VERIFICATION_FAILED in statuses:
        return VERIFICATION_FAILED
    if VERIFICATION_INCONCLUSIVE in statuses:
        return VERIFICATION_INCONCLUSIVE
    if all(status == VERIFICATION_PASSED for status in statuses):
        return VERIFICATION_PASSED
    return VERIFICATION_PENDING


def _is_full_holdout(config: StrategyLoopConfig) -> bool:
    return config.start <= DEFAULT_START and config.end >= DEFAULT_END


def _lean_gate_active(config: StrategyLoopConfig) -> bool:
    return str(config.lean_gate_mode or LEAN_GATE_OFF).lower() != LEAN_GATE_OFF


def _lean_required_statuses(config: StrategyLoopConfig) -> set[str]:
    raw = str(config.lean_required_status or "ok").strip().lower()
    if raw in {"*", "any", "all"}:
        return {"ok", "partial", "drift"}
    statuses = {item.strip().lower() for item in raw.split(",") if item.strip()}
    result = statuses or {"ok"}
    # Historical LEAN comparisons may be partial when order-level research
    # stats are unavailable; treat partial as equivalent to ok unless caller
    # explicitly excluded it.
    if "ok" in result:
        result = result | {"partial"}
    return result


def _lean_gate_status(evaluation: Mapping[str, Any]) -> str:
    gate = evaluation.get("lean_gate") if isinstance(evaluation.get("lean_gate"), Mapping) else {}
    return str(gate.get("status") or "").strip().lower()


def _lean_gate_passed(evaluation: Mapping[str, Any]) -> bool:
    return _lean_gate_status(evaluation) == VERIFICATION_PASSED


def _optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _expected_ending_open_positions(lean_project: Path) -> dict[str, Any]:
    signals_path = lean_project / "data" / "signals.csv"
    if not signals_path.exists():
        return {
            "expected": None,
            "reason": f"signals.csv missing: {_as_repo_meta(signals_path)}",
        }
    with signals_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {"expected": 0, "latest_time": None, "nonzero_symbols": [], "terminal_time": None}
    times = sorted({str(row.get("time") or "") for row in rows if str(row.get("time") or "")})
    if len(times) < 2:
        return {"expected": 0, "latest_time": None, "nonzero_symbols": [], "terminal_time": times[-1] if times else None}
    terminal_time = times[-1]
    latest_time = times[-2]
    latest_rows = [row for row in rows if str(row.get("time") or "") == latest_time]
    symbols = [
        str(row.get("symbol") or row.get("pair") or "")
        for row in latest_rows
        if abs(_optional_float(row.get("lean_target_weight")) or 0.0) > 1e-12
    ]
    return {
        "expected": len(symbols),
        "latest_time": latest_time,
        "terminal_time": terminal_time,
        "nonzero_symbols": sorted(symbols),
    }


def _evaluate_lean_gate_report(
    report: Mapping[str, Any],
    config: StrategyLoopConfig,
    *,
    gates: Mapping[str, Any],
    expected_positions: Mapping[str, Any],
) -> dict[str, Any]:
    violations: list[str] = []
    checks: dict[str, Any] = {}
    allowed_statuses = _lean_required_statuses(config)
    comparison_status = str(report.get("status") or "").strip().lower()
    if not comparison_status:
        violations.append("LEAN comparison status missing")
    elif comparison_status not in allowed_statuses:
        violations.append(
            f"LEAN comparison status={comparison_status!r} not in required statuses {sorted(allowed_statuses)}"
        )

    metrics = report.get("metrics") if isinstance(report.get("metrics"), Mapping) else {}
    for field in ("trades",):
        item = metrics.get(field) if isinstance(metrics.get(field), Mapping) else {}
        status = str(item.get("status") or "").strip().lower()
        checks[f"{field}_comparison"] = dict(item) if isinstance(item, Mapping) else {}
        if not item or status == "missing":
            violations.append(f"LEAN comparison metric missing: {field}")
        elif status == "drift" and "drift" not in allowed_statuses:
            violations.append(f"LEAN comparison metric drift: {field}")
    for field in ("orders", "turnover", "final_equity", "max_drawdown"):
        item = metrics.get(field) if isinstance(metrics.get(field), Mapping) else {}
        checks[f"{field}_comparison"] = dict(item) if isinstance(item, Mapping) else {}

    lean = report.get("lean") if isinstance(report.get("lean"), Mapping) else {}
    research = report.get("research") if isinstance(report.get("research"), Mapping) else {}
    final_equity = _optional_float(lean.get("final_equity"))
    max_drawdown_limit = float(config.max_drawdown_pct) / 100.0
    checks["final_equity"] = {"value": final_equity, "informational": True}
    checks["max_drawdown"] = {"value": _optional_float(lean.get("max_drawdown")), "max": max_drawdown_limit, "informational": True}
    if final_equity is None:
        violations.append("LEAN final_equity missing")

    trades = _optional_float(lean.get("trades"))
    min_trades = int(gates.get("min_trades", config.min_trades))
    checks["trades"] = {"value": trades, "min": min_trades}
    if trades is None:
        violations.append("LEAN trades missing")
    elif trades < min_trades:
        violations.append(f"LEAN trades={trades:.6g} < {min_trades}")

    orders = _optional_float(lean.get("orders"))
    turnover = _optional_float(lean.get("turnover"))
    max_gross = _optional_float(lean.get("max_gross"))
    fee_cost = _optional_float(lean.get("fee_cost"))
    research_max_gross = _optional_float(research.get("max_gross"))
    orders_comparison = metrics.get("orders") if isinstance(metrics.get("orders"), Mapping) else {}
    turnover_comparison = metrics.get("turnover") if isinstance(metrics.get("turnover"), Mapping) else {}
    checks["orders"] = {"value": orders, "comparison_threshold": orders_comparison.get("threshold")}
    checks["turnover"] = {"value": turnover, "comparison_threshold": turnover_comparison.get("threshold")}
    checks["max_gross"] = {"value": max_gross, "research": research_max_gross, "max_rel_drift": 0.10}
    checks["fee_cost"] = {"value": fee_cost, "min": 0.0}
    if orders is None:
        violations.append("LEAN orders missing")
    if turnover is None:
        violations.append("LEAN turnover missing")
    if max_gross is None:
        violations.append("LEAN max_gross missing")
    elif research_max_gross is not None and max_gross > research_max_gross * 1.10 + 1e-12:
        violations.append(
            f"LEAN max_gross={max_gross:.6g} > research max_gross {research_max_gross:.6g} by more than 10%"
        )
    if fee_cost is None:
        violations.append("LEAN fee_cost missing")
    elif fee_cost < 0.0:
        violations.append(f"LEAN fee_cost={fee_cost:.6g} < 0")

    expected_open = expected_positions.get("expected")
    actual_open = _optional_float(lean.get("ending_open_positions"))
    checks["ending_open_positions"] = {
        "value": actual_open,
        "expected": expected_open,
        "latest_time": expected_positions.get("latest_time"),
        "terminal_time": expected_positions.get("terminal_time"),
        "nonzero_symbols": expected_positions.get("nonzero_symbols") or [],
    }
    if expected_open is None:
        violations.append(str(expected_positions.get("reason") or "expected ending open positions unavailable"))
    elif actual_open is None:
        violations.append("LEAN ending_open_positions missing")
    elif actual_open > float(expected_open) + 1e-9:
        violations.append(f"LEAN ending_open_positions={actual_open:.6g} > expected {expected_open}")

    return {
        "status": VERIFICATION_FAILED if violations else VERIFICATION_PASSED,
        "comparison_status": comparison_status,
        "required_statuses": sorted(allowed_statuses),
        "violations": violations,
        "checks": checks,
    }

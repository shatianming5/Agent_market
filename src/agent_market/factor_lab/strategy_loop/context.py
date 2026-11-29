"""Loop memory and compact agent context builders.

Split out of the former strategy_loop.py; the strategy_loop package re-exports every name here.
"""
from __future__ import annotations

import json
from typing import Any, Mapping, Sequence
from .config import (
    PARETO_AXES, STAGNATION_EXPLORE_AFTER, STAGNATION_STOP_AFTER, iteration_dir, load_checkpoint,
    load_json,
)
from .repair import (
    _search_gate_repair_hints, _validation_gate_repair_hints,
)
from .scoring import (
    _best_compact, _compact_leaderboard_row, _metric_value, _row_signature, _score_component,
    build_pareto_pool,
)


def _loop_memory(run_id: str, iteration: int, *, recent_limit: int = 8) -> dict[str, Any]:
    memory: dict[str, Any] = {
        "best_candidate": None,
        "best_research_result": None,
        "best_freqtrade_result": None,
        "best_composite_candidate": None,
        "best_freqtrade_profit": None,
        "best_freqtrade_profit_over_drawdown": None,
        "best_research_profit_over_drawdown": None,
        "best_lean_candidate": None,
        "lean_metrics_history": [],
        "pareto_memory": {},
        "recent_score_history": [],
        "previous_failure": None,
        "avoid_repeating_rank_profiles": [],
        "avoid_repeating_rank_profile_signatures": [],
        "negative_feedback": [],
        "stagnation": {},
        "gate_repair_hints": {},
        "validation_gate_repair_hints": {},
    }
    try:
        loaded_config, state = load_checkpoint(run_id)
    except Exception:
        loaded_config = None
        state = None

    if state is not None:
        if isinstance(state.best_candidate, Mapping):
            memory["best_candidate"] = _compact_leaderboard_row(state.best_candidate)
            memory["best_research_result"] = memory["best_candidate"].get("research_metrics")
            memory["best_freqtrade_result"] = memory["best_candidate"].get("freqtrade_metrics")
        recent = state.score_history[-recent_limit:]
        memory["recent_score_history"] = [_compact_leaderboard_row(row) for row in recent if isinstance(row, Mapping)]
        history = [row for row in state.score_history if isinstance(row, Mapping)]
        memory["best_composite_candidate"] = _best_compact(history, lambda r: _score_component(r, "composite_score"))
        memory["best_freqtrade_profit"] = _best_compact(history, lambda r: _metric_value(r, "freqtrade", "profit_pct"))
        memory["best_freqtrade_profit_over_drawdown"] = _best_compact(history, lambda r: _metric_value(r, "freqtrade", "profit_over_max_drawdown"))
        memory["best_research_profit_over_drawdown"] = _best_compact(history, lambda r: _metric_value(r, "research", "profit_over_max_drawdown"))
        memory["best_lean_candidate"] = _best_compact(history, lambda r: r.get("lean_score") if r.get("lean_score") is not None else float("-inf"))
        lean_history: list[dict[str, Any]] = []
        for row in state.score_history[-recent_limit:]:
            if not isinstance(row, Mapping):
                continue
            compact = _compact_leaderboard_row(row)
            la_summary = compact.get("lean_analysis_summary") or {}
            lm = compact.get("lean_metrics") or {}
            if lm or la_summary or compact.get("lean_score") is not None:
                lean_history.append({
                    "iteration": compact.get("iteration"),
                    "lean_score": compact.get("lean_score"),
                    "lean_gate_status": compact.get("lean_gate_status"),
                    "lean_metrics": {k: lm.get(k) for k in ("final_equity", "max_drawdown", "trades") if lm.get(k) is not None},
                    "monthly_worst": la_summary.get("monthly_worst"),
                    "monthly_best": la_summary.get("monthly_best"),
                    "drawdown_worst": la_summary.get("drawdown_worst"),
                    "consecutive_loss_months": la_summary.get("consecutive_loss_months"),
                })
        memory["lean_metrics_history"] = lean_history
        pareto_payload = state.pareto_pool if isinstance(state.pareto_pool, Mapping) and state.pareto_pool else build_pareto_pool(history)
        axes = pareto_payload.get("axes") if isinstance(pareto_payload.get("axes"), Mapping) else {}
        memory["pareto_memory"] = {
            axis: rows[:3] if isinstance(rows, list) else []
            for axis, rows in axes.items()
            if axis in PARETO_AXES
        }
        memory["pareto_memory"].setdefault("best_composite", memory["best_composite_candidate"])
        memory["pareto_memory"].setdefault("best_freqtrade_profit", memory["best_freqtrade_profit"])
        memory["pareto_memory"].setdefault("best_freqtrade_profit_over_drawdown", memory["best_freqtrade_profit_over_drawdown"])
        memory["pareto_memory"].setdefault("best_research_profit_over_drawdown", memory["best_research_profit_over_drawdown"])
        memory["stagnation"] = {
            "valid_candidate_count": state.valid_candidate_count,
            "no_composite_improvement_count": state.no_composite_improvement_count,
            "exploration_mode": state.exploration_mode,
            "switch_to_structured_after": STAGNATION_EXPLORE_AFTER,
            "stop_after": STAGNATION_STOP_AFTER,
            "status": state.status,
            "stopped_reason": state.stopped_reason,
        }
        seen_profiles: list[dict[str, Any]] = []
        seen_signatures: list[str] = []
        feedback: list[str] = []
        for row in state.score_history:
            if not isinstance(row, Mapping):
                continue
            compact = _compact_leaderboard_row(row)
            profile = compact.get("rank_profile")
            if not isinstance(profile, Mapping):
                continue
            signature = _row_signature(row)
            if signature and signature not in seen_signatures:
                seen_signatures.append(signature)
            normalized = dict(profile)
            if normalized not in seen_profiles:
                seen_profiles.append(normalized)
            metrics = compact.get("metrics") if isinstance(compact.get("metrics"), Mapping) else {}
            if float(metrics.get("profit_pct") or 0.0) < 0.0:
                feedback.append(f"Iteration {compact.get('iteration')} lost money; avoid broad rewrites of {normalized}.")
            if compact.get("constraints_ok") is False and compact.get("violations"):
                feedback.append(f"Iteration {compact.get('iteration')} failed gates: {compact.get('violations')}.")
        memory["avoid_repeating_rank_profiles"] = seen_profiles[-recent_limit:]
        memory["avoid_repeating_rank_profile_signatures"] = seen_signatures
        memory["negative_feedback"] = feedback[-recent_limit:]
        if loaded_config is not None:
            memory["gate_repair_hints"] = _search_gate_repair_hints(history, loaded_config)
            memory["validation_gate_repair_hints"] = _validation_gate_repair_hints(history, loaded_config)
    previous_iter = iteration_dir(run_id, iteration - 1) if iteration > 1 else None
    if previous_iter is not None and (previous_iter / "error.json").exists():
        error = load_json(previous_iter / "error.json", {})
        memory["previous_failure"] = {
            "iteration": iteration - 1,
            "phase": error.get("phase"),
            "error_type": error.get("error_type"),
            "message": error.get("message"),
        }
    return memory


def _metric_subset(metrics: Any) -> dict[str, Any]:
    if not isinstance(metrics, Mapping):
        return {}
    keys = (
        "profit_pct",
        "total_return_pct",
        "profit_total_pct",
        "max_drawdown_pct",
        "max_account_underwater_pct",
        "trades",
        "total_trades",
        "profit_over_max_drawdown",
        "simulated_liquidations",
        "liquidation_rejects",
        "avg_turnover",
        "kill_mode_count",
    )
    return {key: metrics.get(key) for key in keys if metrics.get(key) is not None}


def _compact_behavior_novelty_for_prompt(value: Any) -> Any:
    if not isinstance(value, Mapping):
        return value

    def _fingerprint(raw: Any) -> dict[str, Any]:
        if not isinstance(raw, Mapping):
            return {}
        keys = (
            "active_rows",
            "active_days",
            "active_day_ratio",
            "active_pairs",
            "target_weight_changed_rows",
            "active_target_weight_changed_rows",
            "pair_counts",
            "action_signature",
            "path_signature",
            "distribution_signature",
        )
        return {key: raw.get(key) for key in keys if raw.get(key) is not None}

    out = {
        key: value.get(key)
        for key in ("status", "stage", "reason", "gate_status")
        if value.get(key) is not None
    }
    fingerprint = _fingerprint(value.get("fingerprint"))
    if fingerprint:
        out["fingerprint"] = fingerprint
    nearest = value.get("nearest")
    if isinstance(nearest, Mapping):
        out["nearest"] = {
            key: nearest.get(key)
            for key in (
                "iteration",
                "status",
                "reason",
                "similarity",
                "active_rows",
                "active_days",
                "active_pairs",
                "action_signature",
                "path_signature",
            )
            if nearest.get(key) is not None
        }
    return out


def _compact_window_metrics_for_prompt(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    out: dict[str, Any] = {}
    for stage, raw in value.items():
        if not isinstance(raw, Mapping):
            continue
        freqtrade = raw.get("freqtrade_backtest") if isinstance(raw.get("freqtrade_backtest"), Mapping) else {}
        violations = raw.get("violations")
        stability = raw.get("regime_stability") if isinstance(raw.get("regime_stability"), Mapping) else {}
        compact_stability = {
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
                "month_count",
                "positive_month_ratio",
                "worst_subwindow",
                "best_subwindow",
                "worst_month",
                "best_month",
            )
            if stability.get(key) not in (None, {}, [])
        }
        out[str(stage)] = {
            key: val
            for key, val in {
                "score": raw.get("score"),
                "constraints_ok": raw.get("constraints_ok"),
                "violations": list(violations)[:6] if isinstance(violations, Sequence) and not isinstance(violations, str) else violations,
                "research_metrics": _metric_subset(raw.get("research_metrics") or raw.get("research_backtest") or raw),
                "freqtrade_metrics": _metric_subset(raw.get("freqtrade_metrics") or freqtrade.get("metrics")),
                "regime_stability": compact_stability,
            }.items()
            if val not in (None, {}, [])
        }
    return out


def _compact_candidate_row_for_prompt(row: Any) -> Any:
    if not isinstance(row, Mapping):
        return row
    candidate = row.get("candidate") if isinstance(row.get("candidate"), Mapping) else {}
    profile = (
        candidate.get("rank_profile")
        if isinstance(candidate.get("rank_profile"), Mapping)
        else row.get("rank_profile") if isinstance(row.get("rank_profile"), Mapping)
        else row.get("parameters") if isinstance(row.get("parameters"), Mapping)
        else {}
    )
    metadata = candidate.get("metadata") if isinstance(candidate.get("metadata"), Mapping) else row.get("metadata")
    violations = row.get("violations")
    out = {
        "iteration": row.get("iteration"),
        "name": candidate.get("name") or row.get("name"),
        "candidate_type": candidate.get("candidate_type") or row.get("candidate_type"),
        "rank_profile": profile,
        "metadata": metadata if isinstance(metadata, Mapping) else None,
        "score": row.get("score"),
        "score_components": row.get("score_components") if isinstance(row.get("score_components"), Mapping) else None,
        "constraints_ok": row.get("constraints_ok"),
        "violations": list(violations)[:6] if isinstance(violations, Sequence) and not isinstance(violations, str) else violations,
        "research_metrics": _metric_subset(row.get("research_metrics") or row.get("metrics")),
        "freqtrade_metrics": _metric_subset(row.get("freqtrade_metrics")),
        "window_metrics": _compact_window_metrics_for_prompt(row.get("window_metrics")),
        "behavior_novelty": _compact_behavior_novelty_for_prompt(row.get("behavior_novelty")),
        "verification_status": row.get("verification_status"),
        "pareto_eligible": row.get("pareto_eligible"),
    }
    return {key: val for key, val in out.items() if val not in (None, {}, [])}


def _json_char_len(value: Any) -> int:
    try:
        return len(json.dumps(value, sort_keys=True, default=str))
    except Exception:
        return len(str(value))


def _bounded_prompt_value(value: Any, *, max_chars: int = 8_000) -> Any:
    size = _json_char_len(value)
    if size <= max_chars:
        return value
    text = json.dumps(value, sort_keys=True, default=str)
    return {"truncated": True, "chars": size, "preview": text[:max_chars]}


def _compact_direct_agent_context(context: Mapping[str, Any]) -> dict[str, Any]:
    direct_keys = (
        "version",
        "run_id",
        "iteration",
        "objective",
        "config",
        "optimized_baseline",
        "baseline_search_policy",
        "factor_source",
        "factor_summary",
        "futures_coverage",
        "okx_coverage",
        "previous_iteration",
        "allowed_candidate_files",
        "allowed_rank_profile_keys",
        "allowed_rank_profile_enum_values",
    )
    compact = {key: context.get(key) for key in direct_keys if key in context}
    previous = compact.get("previous_iteration")
    if isinstance(previous, Mapping):
        compact["previous_iteration"] = {
            key: _bounded_prompt_value(value, max_chars=6_000)
            for key, value in previous.items()
            if key in {"candidate.json", "evaluation.json", "error.json", "analysis.md", "lean_analysis.json", "lean_analysis.md"}
        }

    memory = context.get("loop_memory") if isinstance(context.get("loop_memory"), Mapping) else {}
    if memory:
        compact_memory: dict[str, Any] = {}
        for key in (
            "best_candidate",
            "best_composite_candidate",
            "best_freqtrade_profit",
            "best_freqtrade_profit_over_drawdown",
            "best_research_profit_over_drawdown",
            "best_lean_candidate",
        ):
            if key in memory:
                compact_memory[key] = _compact_candidate_row_for_prompt(memory.get(key))
        for key in (
            "best_research_result",
            "best_freqtrade_result",
            "lean_metrics_history",
            "stagnation",
            "previous_failure",
            "negative_feedback",
        ):
            if key in memory:
                compact_memory[key] = _bounded_prompt_value(memory.get(key), max_chars=8_000)
        for key in ("gate_repair_hints", "validation_gate_repair_hints"):
            if key in memory:
                compact_memory[key] = _bounded_prompt_value(memory.get(key), max_chars=3_000)
        recent = memory.get("recent_score_history")
        if isinstance(recent, Sequence) and not isinstance(recent, (str, bytes)):
            compact_memory["recent_score_history"] = [
                _compact_candidate_row_for_prompt(row)
                for row in list(recent)[-6:]
            ]
        profiles = memory.get("avoid_repeating_rank_profiles")
        if isinstance(profiles, Sequence) and not isinstance(profiles, (str, bytes)):
            compact_memory["avoid_repeating_rank_profiles"] = list(profiles)[-6:]
        signatures = memory.get("avoid_repeating_rank_profile_signatures")
        if isinstance(signatures, Sequence) and not isinstance(signatures, (str, bytes)):
            compact_memory["avoid_repeating_rank_profile_signatures"] = {
                "count": len(signatures),
                "recent": list(signatures)[-6:],
            }
        pareto = memory.get("pareto_memory")
        if isinstance(pareto, Mapping):
            compact_memory["pareto_memory"] = {
                key: [_compact_candidate_row_for_prompt(row) for row in list(value)[:1]]
                if isinstance(value, Sequence) and not isinstance(value, (str, bytes))
                else _compact_candidate_row_for_prompt(value)
                for key, value in pareto.items()
                if key in PARETO_AXES
            }
        compact["loop_memory"] = compact_memory

    for key, value in context.items():
        if key in compact or key in {"rank_artifacts", "loop_memory"}:
            continue
        if _json_char_len(value) <= 2_000:
            compact[key] = value
    compact["context_compaction"] = {
        "source_chars": _json_char_len(context),
        "compact_chars": _json_char_len(compact),
        "note": "direct OpenAI-compatible agent receives compact context to avoid context-window failures",
    }
    return compact

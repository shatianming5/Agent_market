"""Loop memory, compact agent context builders, prepare_context and rank_export kwargs helpers.

Split out of the former strategy_loop.py; the strategy_loop package re-exports every name here.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from agent_market import paths as repo_paths
from . import config as config_mod
from .config import (
    CANDIDATE_FREQTRADE_STRATEGY, CANDIDATE_RANK_PROFILE, ENUM_LIMITS, PARETO_AXES,
    RANK_PROFILE_KEYS, STAGNATION_EXPLORE_AFTER, STAGNATION_STOP_AFTER, StrategyLoopConfig,
    _as_repo_meta, _coerce_bool, _summarize_json, iteration_dir, load_checkpoint, load_json,
    validation_protocol_summary,
)
from .repair import (
    _search_gate_repair_hints, _validation_gate_repair_hints,
)
from .artifacts import (
    _baseline_rank_profile, _diff_values, _load_optimized_baseline,
)
from .scoring import (
    _assert_candidate_state_pre_search, _best_compact, _candidate_state_should_use_fallback,
    _compact_leaderboard_row, _lean_gate_active, _metric_value, _resolve_candidate_state_value,
    _row_signature, _score_component, build_pareto_pool,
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


def prepare_context(config: StrategyLoopConfig, run_id: str, iteration: int) -> dict[str, Any]:
    factor_state, factor_source = config_mod._resolve_factor_state(config.tag)
    rank_dir = repo_paths.artifacts_root() / "rank_portfolio" / config.tag
    fixed_rank_dir = repo_paths.REPO_ROOT / "artifacts" / "rank_portfolio" / config.tag
    if not rank_dir.exists() and fixed_rank_dir.exists():
        rank_dir = fixed_rank_dir

    previous_iter = iteration_dir(run_id, iteration - 1) if iteration > 1 else None
    previous: dict[str, Any] = {}
    if previous_iter is not None:
        for name in ("analysis.md", "backtest.json", "candidate.json", "evaluation.json", "error.json", "lean_analysis.json"):
            path = previous_iter / name
            if path.exists():
                if path.suffix == ".json":
                    previous[name] = load_json(path, {})
                else:
                    previous[name] = path.read_text(encoding="utf-8")[:12_000]
        lean_md_path = previous_iter / "lean_analysis.md"
        if lean_md_path.exists():
            previous["lean_analysis.md"] = lean_md_path.read_text(encoding="utf-8")[:12_000]

    venue_dir = repo_paths.user_data_root() / "data" / config.venue / "futures"
    if config.venue == "okx" and not venue_dir.exists():
        venue_dir = repo_paths.REPO_ROOT / "user_data" / "data" / "okx" / "futures"
    futures_files = sorted(venue_dir.glob(f"*-{config.timeframe}-futures.feather")) if venue_dir.exists() else []
    coverage = {
        "venue": config.venue,
        "path": _as_repo_meta(venue_dir) if venue_dir.exists() else str(venue_dir),
        "timeframe": config.timeframe,
        "data_venue": config.data_venue,
        "evaluation_lane": config.evaluation_lane,
        "futures_files": len(futures_files),
        "sample_files": [p.name for p in futures_files[:10]],
    }

    rank_artifacts: dict[str, Any] = {"path": _as_repo_meta(rank_dir)}
    for name in ("rank_export.json", "backtest.json", "selected_factors.json", "optimized_profile.json"):
        path = rank_dir / name
        if path.exists():
            if name.endswith(".json"):
                rank_artifacts[name] = load_json(path, {})
            else:
                rank_artifacts[name] = _as_repo_meta(path)
    optimized_baseline = _load_optimized_baseline(config)
    if optimized_baseline.get("available"):
        latest_backtest = rank_artifacts.get("backtest.json") if isinstance(rank_artifacts.get("backtest.json"), Mapping) else {}
        latest_profile = {
            key: latest_backtest.get(key)
            for key in sorted(RANK_PROFILE_KEYS)
            if isinstance(latest_backtest, Mapping) and latest_backtest.get(key) is not None
        }
        latest_profile["candidate_state"] = latest_backtest.get("candidate_source") if isinstance(latest_backtest, Mapping) else None
        optimized_baseline["latest_delta"] = {
            "profile": _diff_values(
                optimized_baseline.get("rank_profile") if isinstance(optimized_baseline.get("rank_profile"), Mapping) else {},
                latest_profile,
                sorted(RANK_PROFILE_KEYS),
            ),
            "research_metrics": _diff_values(
                optimized_baseline.get("expected_research") if isinstance(optimized_baseline.get("expected_research"), Mapping) else {},
                latest_backtest if isinstance(latest_backtest, Mapping) else {},
                ("total_return_pct", "max_drawdown_pct", "profit_over_max_drawdown", "trades", "simulated_liquidations", "liquidation_rejects"),
            ),
        }

    return {
        "version": "factor-strategy-loop-context-v1",
        "run_id": run_id,
        "iteration": int(iteration),
        "objective": {
            "mode": "profit_first_with_drawdown_controls",
            "candidate_type": config.candidate_type,
            "eval_mode": config.eval_mode,
            "score_mode": config.score_mode,
            "validation_protocol": validation_protocol_summary(config),
            "lean_gate": {
                "mode": config.lean_gate_mode,
                "required_status": config.lean_required_status,
                "fail_closed": _lean_gate_active(config),
            },
            "hard_gates": {
                "max_drawdown_pct": config.max_drawdown_pct,
                "min_trades": config.min_trades,
                "min_profit_over_dd": config.min_profit_over_dd,
                "simulated_liquidations": 0,
                "liquidation_rejects": 0,
            },
            "target_profit_pct": config.target_profit_pct,
        },
        "config": asdict(config),
        "optimized_baseline": optimized_baseline,
        "baseline_search_policy": {
            "default_candidate_type": CANDIDATE_RANK_PROFILE,
            "first_iteration": "reproduce optimized_baseline.rank_profile before any ablation",
            "step_size": "change one factor/risk/filter knob at a time near the baseline",
            "dedup_signature": "risk_per_trade quantized to 1e-5; momentum/ATR/z thresholds quantized to 1e-3; pair lists sorted and normalized",
            "stagnation_policy": {
                "structured_exploration_after_valid_non_improving_candidates": STAGNATION_EXPLORE_AFTER,
                "stop_after_valid_non_improving_candidates": STAGNATION_STOP_AFTER,
            },
            "search_modes": {
                "local_exploit": "small parameter changes around an existing anchor",
                "structured_explore": "must change at least one structural dimension: pair universe, side mode, cadence, edge/regime mode, factor state, top_k, or core risk structure",
            },
            "do_not_rewrite_freqtrade_strategy": config.candidate_type != CANDIDATE_FREQTRADE_STRATEGY,
        },
        "factor_source": factor_source,
        "factor_summary": _summarize_json(factor_state) if factor_state else {"missing": True, "tag": config.tag},
        "rank_artifacts": rank_artifacts,
        "loop_memory": _loop_memory(run_id, iteration),
        "futures_coverage": coverage,
        "okx_coverage": coverage if config.venue == "okx" else None,
        "previous_iteration": previous,
        "allowed_candidate_files": (
            ["candidate.json", "strategy.py", "analysis.md"]
            if config.candidate_type == CANDIDATE_FREQTRADE_STRATEGY
            else ["candidate.json", "analysis.md"]
        ),
        "allowed_rank_profile_keys": sorted(RANK_PROFILE_KEYS),
        "allowed_rank_profile_enum_values": {
            key: sorted(values)
            for key, values in ENUM_LIMITS.items()
            if key in RANK_PROFILE_KEYS
        },
    }


def _existing_candidate_state_fallback(config: StrategyLoopConfig, baseline_params: Optional[Mapping[str, Any]] = None) -> Optional[Path]:
    params = baseline_params if baseline_params is not None else _baseline_rank_profile(config)
    for raw in (
        str(config.candidate_state or "").strip(),
        str(params.get("candidate_state") or "").strip() if isinstance(params, Mapping) else "",
    ):
        if not raw:
            continue
        path = repo_paths.resolve_repo_path(raw)
        if path.exists():
            return path
    factor_state, _ = config_mod._resolve_factor_state(config.tag)
    if factor_state is not None and factor_state.exists():
        return factor_state
    return None


def _postprocess_agent_rank_profile_payload(
    payload: Mapping[str, Any],
    config: StrategyLoopConfig,
    *,
    structured: bool = False,
) -> dict[str, Any]:
    out = dict(payload)
    if config.candidate_type == CANDIDATE_RANK_PROFILE and not out.get("candidate_type"):
        out["candidate_type"] = CANDIDATE_RANK_PROFILE
    if str(out.get("candidate_type") or "").strip().lower() != CANDIDATE_RANK_PROFILE:
        return out

    metadata = dict(out.get("metadata")) if isinstance(out.get("metadata"), Mapping) else {}
    if structured:
        metadata["search_mode"] = "structured_explore"
    elif not str(metadata.get("search_mode") or "").strip():
        metadata["search_mode"] = "local_exploit"
    metadata.setdefault("source", "openai_compatible_agent")

    raw_profile = out.get("rank_profile") or out.get("profile") or out.get("params") or {}
    if isinstance(raw_profile, Mapping):
        profile = dict(raw_profile)
        fallback = _existing_candidate_state_fallback(config)
        raw_state = str(profile.get("candidate_state") or "").strip()
        if fallback is not None:
            if not raw_state:
                profile["candidate_state"] = _as_repo_meta(fallback)
                metadata.setdefault("candidate_state_repair", "filled_from_loop_config")
            else:
                resolved = repo_paths.resolve_repo_path(raw_state)
                if not resolved.exists() and _candidate_state_should_use_fallback(raw_state, fallback):
                    profile["candidate_state"] = _as_repo_meta(fallback)
                    metadata.setdefault("candidate_state_repair", "expanded_short_state_path")
        out["rank_profile"] = profile
    out["metadata"] = metadata
    return out


def _rank_kwargs(
    profile: Mapping[str, Any],
    config: StrategyLoopConfig,
    *,
    candidate_state: Optional[Path],
    tag: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> dict[str, Any]:
    candidate_params = dict(profile)
    baseline_params = _baseline_rank_profile(config)
    params = dict(baseline_params)
    params.update(candidate_params)

    candidate_state_raw = (
        candidate_params.get("candidate_state")
        or str(config.candidate_state or "").strip()
        or baseline_params.get("candidate_state")
    )
    candidate_state_fallback = candidate_state
    if candidate_state_fallback is None or not candidate_state_fallback.exists():
        candidate_state_fallback = _existing_candidate_state_fallback(config, baseline_params)
    if "recompute_corr" in candidate_params:
        recompute_corr = _coerce_bool(candidate_params.get("recompute_corr"))
    elif config.recompute_corr is not None:
        recompute_corr = bool(config.recompute_corr)
    elif "recompute_corr" in baseline_params:
        recompute_corr = _coerce_bool(baseline_params.get("recompute_corr"))
    else:
        recompute_corr = True

    resolved_candidate_state = _resolve_candidate_state_value(candidate_state_raw, candidate_state_fallback)
    _assert_candidate_state_pre_search(resolved_candidate_state, config)

    params.pop("candidate_state", None)
    params.pop("recompute_corr", None)
    n = int(params.pop("n", config.n))
    min_abs_score_z = params.pop("score_threshold", params.pop("min_abs_score_z", 1.5))
    return {
        "tag": tag,
        "venue": config.venue,
        "risk_profile": config.risk_profile,
        "n": n,
        "start": start or config.start,
        "end": end or config.end,
        "timeframe": params.pop("timeframe", config.timeframe),
        "data_venue": params.pop("data_venue", config.data_venue),
        "top_k": params.pop("top_k", 2),
        "min_pairs_for_top_k": params.pop("min_pairs_for_top_k", None),
        "low_pair_top_k": params.pop("low_pair_top_k", None),
        "gross_cap": params.pop("gross_cap", 2.0),
        "net_cap": params.pop("net_cap", None),
        "single_pair_cap": params.pop("single_pair_cap", None),
        "side_mode": params.pop("side_mode", "short"),
        "min_abs_score_z": min_abs_score_z,
        "rebalance_hours": params.pop("rebalance_hours", 8),
        "rebalance_minutes": params.pop("rebalance_minutes", None),
        "risk_per_trade": params.pop("risk_per_trade", 0.08),
        "leverage_cap": params.pop("leverage_cap", 5.0),
        "edge_mode": params.pop("edge_mode", "rolling_ic"),
        "edge_lookback_hours": params.pop("edge_lookback_hours", 336),
        "edge_min_periods": params.pop("edge_min_periods", 168),
        "edge_deadband": params.pop("edge_deadband", 0.005),
        "pair_edge_leverage": params.pop("pair_edge_leverage", None),
        "pair_edge_deadband": params.pop("pair_edge_deadband", None),
        "pair_edge_strong_ic": params.pop("pair_edge_strong_ic", None),
        "pair_edge_very_strong_ic": params.pop("pair_edge_very_strong_ic", None),
        "pair_edge_weak_cap": params.pop("pair_edge_weak_cap", None),
        "pair_edge_min_entry_ic": params.pop("pair_edge_min_entry_ic", None),
        "pair_edge_min_hold_ic": params.pop("pair_edge_min_hold_ic", None),
        "regime_mode": params.pop("regime_mode", None),
        "regime_min_edge_ic": params.pop("regime_min_edge_ic", None),
        "regime_min_pair_edge_ic": params.pop("regime_min_pair_edge_ic", None),
        "regime_min_pair_count": params.pop("regime_min_pair_count", None),
        "regime_short_max_market_mom_24h": params.pop("regime_short_max_market_mom_24h", None),
        "regime_short_max_market_mom_72h": params.pop("regime_short_max_market_mom_72h", None),
        "regime_max_market_atr_pct": params.pop("regime_max_market_atr_pct", None),
        "short_max_mom_24h": params.pop("short_max_mom_24h", None),
        "short_max_mom_72h": params.pop("short_max_mom_72h", None),
        "long_min_mom_24h": params.pop("long_min_mom_24h", None),
        "max_entry_atr_pct": params.pop("max_entry_atr_pct", None),
        "short_max_market_mom_24h": params.pop("short_max_market_mom_24h", None),
        "short_max_market_mom_72h": params.pop("short_max_market_mom_72h", None),
        "short_max_market_ma_gap": params.pop("short_max_market_ma_gap", None),
        "short_exit_mom_24h": params.pop("short_exit_mom_24h", None),
        "short_exit_mom_72h": params.pop("short_exit_mom_72h", None),
        "short_exit_market_mom_24h": params.pop("short_exit_market_mom_24h", None),
        "short_exit_market_ma_gap": params.pop("short_exit_market_ma_gap", None),
        "exclude_pairs": params.pop("exclude_pairs", None),
        "candidate_state": resolved_candidate_state,
        "recompute_corr": bool(recompute_corr),
    }

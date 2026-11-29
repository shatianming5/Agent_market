"""Agent-driven factor strategy loop orchestration.

The loop keeps the candidate-writing agent confined to an iteration workspace.
Expensive and stateful actions such as signal export, research backtest,
scoring, and promotion stay in this Python controller so candidate artifacts
are auditable and resumable.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from agent_market import paths as repo_paths
from agent_market.backtest_results import build_backtest_summary
from agent_market.factor_lab import lean_bridge, rank_portfolio
from agent_market.factor_lab.lean_analysis import compute_lean_analysis
from agent_market.factor_lab.timeframes import manifest_matches_profile, normalize_lane, normalize_timeframe

# Split-out modules; the strategy_loop package re-exports every name they define.
from .config import (  # noqa: F401
    PHASE_PREPARE, PHASE_CODE_GEN, PHASE_SIGNAL_EXPORT, PHASE_BACKTEST, PHASE_LEAN_ANALYSIS,
    PHASE_EVALUATION, PHASE_ANALYSIS, PHASE_COMPLETE, PHASES, CANDIDATE_RANK_PROFILE,
    CANDIDATE_FREQTRADE_STRATEGY, CANDIDATE_TYPES, AGENT_HERMES, AGENT_OPENAI, AGENT_OPENCODE,
    AGENT_TYPES, HERMES_REASONING_EFFORTS, EVAL_RESEARCH, EVAL_TWO_STAGE, EVAL_FREQTRADE,
    EVAL_MODES, SCORE_RESEARCH, SCORE_FREQTRADE, SCORE_COMPOSITE, SCORE_MODES, PROMOTE_IMMEDIATE,
    PROMOTE_FINAL, PROMOTE_NONE, PROMOTE_POLICIES, VALIDATION_SINGLE, VALIDATION_TRIPLE_HOLDOUT,
    VALIDATION_WALKFORWARD, VALIDATION_PROTOCOLS, VERIFY_PARETO, VERIFY_BEST, VERIFY_ALL,
    VERIFY_NONE, VERIFY_POLICIES, LEAN_GATE_OFF, LEAN_GATE_FINAL, LEAN_GATE_PARETO, LEAN_GATE_ALL,
    LEAN_GATE_MODES, VERIFICATION_PASSED, VERIFICATION_FAILED, VERIFICATION_INCONCLUSIVE,
    VERIFICATION_PENDING, VERIFICATION_STATUSES, LOOP_RUNNING, LOOP_COMPLETED,
    LOOP_STOPPED_STAGNATED, STAGNATION_EXPLORE_AFTER, STAGNATION_STOP_AFTER,
    STAGNATION_RECOVERY_GRACE_CANDIDATES, DEFAULT_START, DEFAULT_END, DEFAULT_SEARCH_TIMERANGE,
    DEFAULT_VALIDATION_TIMERANGE, DEFAULT_BLIND_TIMERANGE, FAILED_ITERATION_SCORE,
    FIXED_FREQTRADE_STRATEGY, FIXED_FREQTRADE_CONFIG, RECURSIVE_ANALYSIS_STARTUP_CANDLES,
    _stagnation_grace_count, _is_stagnation_recovery_candidate, _VENUE_EXCHANGE, _VENUE_DATADIR,
    PARETO_MAX_TOTAL, _fixed_freqtrade_timeframe, _fixed_freqtrade_override_payload,
    _write_fixed_freqtrade_override, PARETO_AXES, BEHAVIOR_DUPLICATE_STATUSES,
    SIGNAL_WEIGHT_EPSILON, STRUCTURAL_RANK_KEYS, RANK_PROFILE_KEYS, NUMERIC_LIMITS, ENUM_LIMITS,
    ENUM_ALIASES, BANNED_STRATEGY_IMPORTS, StrategyLoopConfig, StrategyLoopState,
    _pairs_from_signal_dir, parse_timerange, _date_from_iso, _timerange_days, _format_timerange,
    _full_gate_days, scaled_gate_values, validation_protocol_summary, make_run_id, loop_root,
    shadow_root, append_shadow_event, write_shadow_reconciliation, checkpoint_path,
    leaderboard_path, strategy_loop_registry_path, iteration_dir, load_json, write_json,
    load_checkpoint, save_checkpoint, _next_phase, _as_repo_meta, _resolve_factor_state,
    _MTF_INCOMPATIBLE_PREFIXES, _filter_state_for_timeframe, _summarize_json, _coerce_bool,
    _load_dotenv_into, _append_csv_unique, _opencode_cli_env, _hermes_cli_env,
    _openai_compatible_env, _openai_compatible_model, _temporary_environ, _json_object_from_text,
    _prepare_hermes_run_home, _hermes_model, normalize_rank_profile, _normalize_pair_token,
    _signature_number, rank_profile_signature, _validate_candidate_state_matches_profile,
    _coerce_finite_float, _coerce_int,
)
from .repair import (  # noqa: F401
    _row_candidate, _row_rank_profile, _parse_curve_datetime, _equity_curve_points,
    _equity_period_summary, _curve_period_summaries, _period_profit_std, _curve_regime_stability,
    _clamp_numeric, _stage_metrics_from_row, _search_gate_repair_hints,
    _validation_gate_repair_hints, _resolve_signal_file, _pair_pnl_order_from_signal_dir,
    _pair_loss_order_from_signal_dir, _search_pair_focus_repairs,
    _signal_activity_summary_from_signal_dir, _stable_hash_payload, _count_overlap, _ratio_close,
    _signal_behavior_fingerprint_from_signal_dir, _signal_behavior_duplicate,
    _stage_signal_fingerprint_from_window, _row_stage_signal_fingerprint,
    _compact_signal_fingerprint, _validation_activity_coverage_repairs,
    _validation_stability_repairs, _merged_excluded_pairs, _validation_pair_loss_repairs,
    _repair_key, _behavior_duplicate_repair_keys, _candidate_name, _profile_with_changes,
    build_rank_profile_repair_queue,
)
from .artifacts import (  # noqa: F401
    _default_baseline_profile_path, _resolve_baseline_profile_path, _extract_optimized_rank_profile,
    _load_optimized_baseline, _diff_values, _baseline_rank_profile, _copytree_replace,
    _rebase_repo_path_value, _rebase_repo_paths, _sha256_file, _cached_sha256, _artifact_ref,
    _ITERATION_CORE_ARTIFACTS, _ITERATION_AUDIT_ARTIFACTS, _ITERATION_CONTEXT_ARTIFACTS,
    _BEST_LOCAL_ARTIFACT_REF_KEYS, _CANDIDATE_INPUT_ARTIFACT_REF_KEYS,
    _RANK_PORTFOLIO_SIDECAR_ARTIFACTS, _maybe_artifact_ref_for_existing_file, _artifact_key_token,
    _rank_sidecar_key_name, _rank_payload_signal_paths, _rank_payload_roots,
    _add_rank_payload_artifact_refs, _is_rank_portfolio_artifact_ref_key,
    _rank_stage_sources_from_backtest, _rank_audit_expected_artifact_refs,
    _add_lean_project_artifact_refs, _add_lean_result_artifact_refs,
    _is_lean_project_artifact_ref_key, _artifact_refs_for_iteration, _run_capture, _git_provenance,
    _pair_universe_from_config, _data_files_for_pairs, build_run_manifest, build_iteration_manifest,
    refresh_iteration_manifest_artifact_refs, strategy_loop_retention_tier,
    write_strategy_loop_registry_entry,
)
from .scoring import (  # noqa: F401
    _compact_leaderboard_row, _row_signature, _score_component, _metric_value, _best_compact,
    _row_identity, _research_robustness_score, _regime_stability_score, _axis_value,
    _pareto_row_eligible, build_pareto_pool, _safe_relative_path, validate_strategy_file,
    validate_candidate, _candidate_state_should_use_fallback, _resolve_candidate_state_value,
    _candidate_state_selection_window, _assert_candidate_state_pre_search, score_backtest_result,
    _score_quality, _freqtrade_metrics_from_backtest, _score_freqtrade_stage,
    score_strategy_loop_backtest, _score_lean_result, apply_lean_score_blend,
    _lean_analysis_summary, _leaderboard_row_from_evaluation, score_research_only_window,
    _stage_window_metrics, score_triple_holdout_backtest, _lower_key_map, _boolish_false,
    _numeric_zero, _lookahead_rows_from_log, parse_lookahead_csv, parse_recursive_output,
    combine_verification_status, _is_full_holdout, _lean_gate_active, _lean_required_statuses,
    _lean_gate_status, _lean_gate_passed, _optional_float, _expected_ending_open_positions,
    _evaluate_lean_gate_report,
)
from .context import (  # noqa: F401
    _loop_memory, _metric_subset, _compact_behavior_novelty_for_prompt,
    _compact_window_metrics_for_prompt, _compact_candidate_row_for_prompt, _json_char_len,
    _bounded_prompt_value, _compact_direct_agent_context, prepare_context,
    _existing_candidate_state_fallback, _postprocess_agent_rank_profile_payload, _rank_kwargs,
)
from .doctor import (  # noqa: F401
    _doctor_finding, _is_strict_formal_config, _stale_run_manifest_git_detail,
    _LOW_IMPACT_UNTRACKED_PREFIXES, _RUNTIME_UNTRACKED_PREFIXES, _RUNTIME_UNTRACKED_SUFFIXES,
    _impactful_git_dirty_files, _doctor_config_from_payloads, _doctor_window_order,
    _doctor_artifact_refs_hash_status, _doctor_run_manifest_artifact_refs,
    _doctor_manifest_hash_status, _lean_audit_expected_artifact_refs, doctor_strategy_loop_run,
)
from .prompts import (  # noqa: F401
    promote_candidate, render_agent_prompt, _truncate_text, _failure_message,
)
from .runner import (  # noqa: F401
    StrategyLoopRunner, run_strategy_loop, evaluate_candidate, replay_optimized_profile,
)

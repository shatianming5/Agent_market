"""Strategy loop constants, StrategyLoopConfig/StrategyLoopState, timerange/path/checkpoint helpers, agent CLI env helpers and rank profile normalization.

Split out of the former strategy_loop.py; the strategy_loop package re-exports every name here.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
import re
import shutil
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from agent_market import paths as repo_paths
from agent_market.factor_lab import rank_portfolio
from agent_market.factor_lab.timeframes import manifest_matches_profile, normalize_lane, normalize_timeframe


PHASE_PREPARE = "PREPARE"
PHASE_CODE_GEN = "CODE_GEN"
PHASE_SIGNAL_EXPORT = "SIGNAL_EXPORT"
PHASE_BACKTEST = "BACKTEST"
PHASE_LEAN_ANALYSIS = "LEAN_ANALYSIS"
PHASE_EVALUATION = "EVALUATION"
PHASE_ANALYSIS = "ANALYSIS"
PHASE_COMPLETE = "COMPLETE"

PHASES = (
    PHASE_PREPARE,
    PHASE_CODE_GEN,
    PHASE_SIGNAL_EXPORT,
    PHASE_BACKTEST,
    PHASE_LEAN_ANALYSIS,
    PHASE_EVALUATION,
    PHASE_ANALYSIS,
    PHASE_COMPLETE,
)

CANDIDATE_RANK_PROFILE = "rank_profile"
CANDIDATE_FREQTRADE_STRATEGY = "freqtrade_strategy"
CANDIDATE_TYPES = {CANDIDATE_RANK_PROFILE, CANDIDATE_FREQTRADE_STRATEGY}

AGENT_HERMES = "hermes"
AGENT_OPENAI = "openai"
AGENT_OPENCODE = "opencode"
AGENT_TYPES = {AGENT_HERMES, AGENT_OPENAI, AGENT_OPENCODE}
HERMES_REASONING_EFFORTS = {"", "none", "minimal", "low", "medium", "high", "xhigh"}

EVAL_RESEARCH = "research"
EVAL_TWO_STAGE = "two_stage"
EVAL_FREQTRADE = "freqtrade"
EVAL_MODES = {EVAL_RESEARCH, EVAL_TWO_STAGE, EVAL_FREQTRADE}

SCORE_RESEARCH = "research"
SCORE_FREQTRADE = "freqtrade"
SCORE_COMPOSITE = "composite"
SCORE_MODES = {SCORE_RESEARCH, SCORE_FREQTRADE, SCORE_COMPOSITE}

PROMOTE_IMMEDIATE = "immediate"
PROMOTE_FINAL = "final"
PROMOTE_NONE = "none"
PROMOTE_POLICIES = {PROMOTE_IMMEDIATE, PROMOTE_FINAL, PROMOTE_NONE}

VALIDATION_SINGLE = "single"
VALIDATION_TRIPLE_HOLDOUT = "triple_holdout"
VALIDATION_WALKFORWARD = "walkforward"
VALIDATION_PROTOCOLS = {VALIDATION_SINGLE, VALIDATION_TRIPLE_HOLDOUT, VALIDATION_WALKFORWARD}

VERIFY_PARETO = "pareto"
VERIFY_BEST = "best"
VERIFY_ALL = "all"
VERIFY_NONE = "none"
VERIFY_POLICIES = {VERIFY_PARETO, VERIFY_BEST, VERIFY_ALL, VERIFY_NONE}

LEAN_GATE_OFF = "off"
LEAN_GATE_FINAL = "final"
LEAN_GATE_PARETO = "pareto"
LEAN_GATE_ALL = "all"
LEAN_GATE_MODES = {LEAN_GATE_OFF, LEAN_GATE_FINAL, LEAN_GATE_PARETO, LEAN_GATE_ALL}

VERIFICATION_PASSED = "passed"
VERIFICATION_FAILED = "failed"
VERIFICATION_INCONCLUSIVE = "inconclusive"
VERIFICATION_PENDING = "pending"
VERIFICATION_STATUSES = {
    VERIFICATION_PASSED,
    VERIFICATION_FAILED,
    VERIFICATION_INCONCLUSIVE,
    VERIFICATION_PENDING,
}

LOOP_RUNNING = "RUNNING"
LOOP_COMPLETED = "COMPLETED"
LOOP_STOPPED_STAGNATED = "STOPPED_STAGNATED"
STAGNATION_EXPLORE_AFTER = 15
STAGNATION_STOP_AFTER = 30
STAGNATION_RECOVERY_GRACE_CANDIDATES = 8

DEFAULT_START = "2025-12-01"
DEFAULT_END = "2026-04-12"
DEFAULT_SEARCH_TIMERANGE = "20251201-20260228"
DEFAULT_VALIDATION_TIMERANGE = "20260301-20260331"
DEFAULT_BLIND_TIMERANGE = "20260401-20260412"
FAILED_ITERATION_SCORE = -1_000_000.0
FIXED_FREQTRADE_STRATEGY = "ELRankPortfolioLeverageStrategy"
FIXED_FREQTRADE_CONFIG = "user_data/config_okx_futures_rank_backtest.json"
RECURSIVE_ANALYSIS_STARTUP_CANDLES = ("199", "499", "999")


def _stagnation_grace_count() -> int:
    return max(STAGNATION_EXPLORE_AFTER, STAGNATION_STOP_AFTER - STAGNATION_RECOVERY_GRACE_CANDIDATES)


def _is_stagnation_recovery_candidate(evaluation: Mapping[str, Any]) -> bool:
    candidate = evaluation.get("candidate")
    if not isinstance(candidate, Mapping):
        return False
    metadata = candidate.get("metadata")
    if not isinstance(metadata, Mapping):
        return False
    source = str(metadata.get("source") or "")
    family = str(metadata.get("hypothesis_family") or "")
    if source == "controller_rank_profile_search_quality_repair" and "after_duplicate_paths" in family:
        return True
    if source == "controller_rank_profile_positive_validation_trade_repair":
        return True
    return source == "controller_rank_profile_search_quality_repair" and bool(metadata.get("behavior_feedback"))

_VENUE_EXCHANGE: dict[str, str] = {
    "okx": "okx",
    "binance": "binance",
    "bybit": "bybit",
    "kucoin": "kucoin",
}
_VENUE_DATADIR: dict[str, str] = {
    "okx": "user_data/data/okx",
    "binance": "user_data/data/binance",
    "bybit": "user_data/data/bybit",
    "kucoin": "user_data/data/kucoin",
}
PARETO_MAX_TOTAL = 12


def _fixed_freqtrade_timeframe(config: "StrategyLoopConfig") -> str:
    timeframe = str(getattr(config, "timeframe", "") or "1h").strip().lower()
    return timeframe or "1h"


def _fixed_freqtrade_override_payload(
    config: "StrategyLoopConfig",
    signal_dir: Path,
) -> dict[str, Any]:
    venue = str(getattr(config, "venue", "") or "okx").strip().lower()
    exchange_name = _VENUE_EXCHANGE.get(venue, "okx")
    override: dict[str, Any] = {
        "timeframe": _fixed_freqtrade_timeframe(config),
    }
    venue_datadir = _VENUE_DATADIR.get(venue)
    if venue_datadir is not None:
        override["datadir"] = venue_datadir
    exchange: dict[str, Any] = {"name": exchange_name}
    pairs = _pairs_from_signal_dir(signal_dir, exchange_name=exchange_name)
    if pairs:
        exchange["pair_whitelist"] = pairs
    override["exchange"] = exchange
    return override


def _write_fixed_freqtrade_override(
    path: Path,
    config: "StrategyLoopConfig",
    signal_dir: Path,
) -> Path:
    payload = _fixed_freqtrade_override_payload(config, signal_dir)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
PARETO_AXES = (
    "best_validation_composite",
    "best_validation_freqtrade_profit",
    "best_validation_freqtrade_profit_over_drawdown",
    "lowest_validation_drawdown_positive_profit",
    "best_research_robustness",
    "best_regime_stability",
)
BEHAVIOR_DUPLICATE_STATUSES = {"duplicate", "no_op", "near_duplicate"}
SIGNAL_WEIGHT_EPSILON = 1e-10
STRUCTURAL_RANK_KEYS = {
    "n",
    "candidate_state",
    "timeframe",
    "data_venue",
    "evaluation_lane",
    "rebalance_minutes",
    "side_mode",
    "rebalance_hours",
    "min_abs_score_z",
    "score_threshold",
    "edge_mode",
    "regime_mode",
    "pair_edge_min_entry_ic",
    "pair_edge_min_hold_ic",
    "regime_min_edge_ic",
    "regime_min_pair_edge_ic",
    "regime_min_pair_count",
    "regime_short_max_market_mom_24h",
    "regime_short_max_market_mom_72h",
    "regime_max_market_atr_pct",
    "top_k",
    "min_pairs_for_top_k",
    "low_pair_top_k",
    "gross_cap",
    "net_cap",
    "single_pair_cap",
    "short_max_mom_24h",
    "short_max_mom_72h",
    "long_min_mom_24h",
    "max_entry_atr_pct",
    "short_max_market_mom_24h",
    "short_max_market_mom_72h",
    "short_max_market_ma_gap",
    "short_exit_mom_24h",
    "short_exit_mom_72h",
    "short_exit_market_mom_24h",
    "short_exit_market_ma_gap",
    "exclude_pairs",
}

RANK_PROFILE_KEYS = {
    "n",
    "top_k",
    "min_pairs_for_top_k",
    "low_pair_top_k",
    "gross_cap",
    "net_cap",
    "single_pair_cap",
    "side_mode",
    "min_abs_score_z",
    "score_threshold",
    "rebalance_hours",
    "risk_per_trade",
    "leverage_cap",
    "edge_mode",
    "edge_lookback_hours",
    "edge_min_periods",
    "edge_deadband",
    "pair_edge_leverage",
    "pair_edge_deadband",
    "pair_edge_strong_ic",
    "pair_edge_very_strong_ic",
    "pair_edge_weak_cap",
    "pair_edge_min_entry_ic",
    "pair_edge_min_hold_ic",
    "regime_mode",
    "regime_min_edge_ic",
    "regime_min_pair_edge_ic",
    "regime_min_pair_count",
    "regime_short_max_market_mom_24h",
    "regime_short_max_market_mom_72h",
    "regime_max_market_atr_pct",
    "short_max_mom_24h",
    "short_max_mom_72h",
    "long_min_mom_24h",
    "max_entry_atr_pct",
    "candidate_state",
    "recompute_corr",
    "timeframe",
    "data_venue",
    "evaluation_lane",
    "rebalance_minutes",
    "short_max_market_mom_24h",
    "short_max_market_mom_72h",
    "short_max_market_ma_gap",
    "short_exit_mom_24h",
    "short_exit_mom_72h",
    "short_exit_market_mom_24h",
    "short_exit_market_ma_gap",
    "exclude_pairs",
}

NUMERIC_LIMITS = {
    "n": (1, 200),
    "top_k": (1, 10),
    "min_pairs_for_top_k": (1, 50),
    "low_pair_top_k": (1, 10),
    "gross_cap": (0.0, 10.0),
    "net_cap": (0.0, 5.0),
    "single_pair_cap": (0.0, 2.0),
    "min_abs_score_z": (0.0, 5.0),
    "score_threshold": (0.0, 5.0),
    "rebalance_hours": (1, 168),
    "rebalance_minutes": (1, 7 * 24 * 60),
    "risk_per_trade": (0.0, 0.25),
    "leverage_cap": (1.0, 10.0),
    "edge_lookback_hours": (24, 24 * 90),
    "edge_min_periods": (1, 24 * 90),
    "edge_deadband": (0.0, 0.25),
    "pair_edge_deadband": (0.0, 0.25),
    "pair_edge_strong_ic": (0.0, 1.0),
    "pair_edge_very_strong_ic": (0.0, 1.0),
    "pair_edge_weak_cap": (1.0, 10.0),
    "pair_edge_min_entry_ic": (0.0, 1.0),
    "pair_edge_min_hold_ic": (0.0, 1.0),
    "regime_min_edge_ic": (0.0, 1.0),
    "regime_min_pair_edge_ic": (0.0, 1.0),
    "regime_min_pair_count": (0, 50),
    "regime_short_max_market_mom_24h": (-1.0, 1.0),
    "regime_short_max_market_mom_72h": (-1.0, 1.0),
    "regime_max_market_atr_pct": (0.0, 1.0),
    "short_max_mom_24h": (-1.0, 1.0),
    "short_max_mom_72h": (-1.0, 1.0),
    "long_min_mom_24h": (-1.0, 1.0),
    "max_entry_atr_pct": (0.0, 1.0),
    "short_max_market_mom_24h": (-1.0, 1.0),
    "short_max_market_mom_72h": (-1.0, 1.0),
    "short_max_market_ma_gap": (-1.0, 1.0),
    "short_exit_mom_24h": (-1.0, 1.0),
    "short_exit_mom_72h": (-1.0, 1.0),
    "short_exit_market_mom_24h": (-1.0, 1.0),
    "short_exit_market_ma_gap": (-1.0, 1.0),
}

ENUM_LIMITS = {
    "side_mode": {"both", "long", "short"},
    "edge_mode": {"off", "rolling_ic"},
    "regime_mode": {"off", "hq"},
    "timeframe": {"1m", "5m", "15m", "1h"},
    "data_venue": {"auto", "kucoin", "okx", "bybit", "binance"},
}

ENUM_ALIASES = {
    "edge_mode": {
        "on": "rolling_ic",
        "enabled": "rolling_ic",
        "true": "rolling_ic",
        "1": "rolling_ic",
        "disabled": "off",
        "false": "off",
        "0": "off",
    },
    "regime_mode": {
        "on": "hq",
        "enabled": "hq",
        "true": "hq",
        "1": "hq",
        "disabled": "off",
        "false": "off",
        "0": "off",
    },
}

BANNED_STRATEGY_IMPORTS = {
    "asyncio",
    "httpx",
    "requests",
    "socket",
    "subprocess",
    "urllib",
}


@dataclass
class StrategyLoopConfig:
    tag: str
    venue: str = "okx"
    agent: str = AGENT_HERMES
    model: str = ""
    risk_profile: str = "aggressive"
    timeframe: str = "1h"
    data_venue: str = "auto"
    evaluation_lane: str = "1h"
    max_iterations: int = 30
    timerange: str = f"{DEFAULT_START.replace('-', '')}-{DEFAULT_END.replace('-', '')}"
    n: int = 50
    run_id: str = ""
    resume: bool = False
    start: str = DEFAULT_START
    end: str = DEFAULT_END
    min_trades: int = 80
    max_drawdown_pct: float = 25.0
    min_profit_over_dd: float = 1.2
    target_profit_pct: float = 25.0
    promote: bool = True
    max_turns: int = 30
    stale_timeout: float = 180.0
    max_retries: int = 2
    candidate_type: str = CANDIDATE_RANK_PROFILE
    opencode_mode: str = "cli"
    hermes_provider: str = ""
    hermes_toolsets: str = "terminal,file"
    hermes_reasoning_effort: str = ""
    hermes_yolo: bool = False
    candidate_state: str = ""
    recompute_corr: Optional[bool] = None
    baseline_profile_path: str = ""
    eval_mode: str = EVAL_TWO_STAGE
    score_mode: str = SCORE_RESEARCH
    promote_policy: str = PROMOTE_IMMEDIATE
    validation_protocol: str = VALIDATION_SINGLE
    search_timerange: str = DEFAULT_SEARCH_TIMERANGE
    validation_timerange: str = DEFAULT_VALIDATION_TIMERANGE
    blind_timerange: str = DEFAULT_BLIND_TIMERANGE
    verify_policy: str = VERIFY_NONE
    pareto_size_per_axis: int = 3
    benchmark_suite: str = ""
    lean_gate_mode: str = LEAN_GATE_OFF
    lean_bin: str = "lean"
    lean_timeout: Optional[int] = None
    lean_required_status: str = "ok"
    lean_data_root: str = ""
    score_lean_weight: float = 0.7

    @classmethod
    def from_args(
        cls,
        *,
        tag: str = rank_portfolio.DEFAULT_TAG,
        venue: str = "okx",
        agent: str = AGENT_HERMES,
        model: str = "",
        risk_profile: str = "aggressive",
        timeframe: str = "1h",
        data_venue: str = "auto",
        evaluation_lane: str = "auto",
        max_iterations: int = 30,
        timerange: Optional[str] = None,
        run_id: Optional[str] = None,
        resume: bool = False,
        n: int = 50,
        max_turns: int = 30,
        stale_timeout: float = 180.0,
        max_retries: int = 2,
        promote: bool = True,
        candidate_type: str = CANDIDATE_RANK_PROFILE,
        opencode_mode: str = "cli",
        hermes_provider: Optional[str] = None,
        hermes_toolsets: Optional[str] = None,
        hermes_reasoning_effort: Optional[str] = None,
        hermes_yolo: bool = False,
        candidate_state: Optional[str] = None,
        recompute_corr: Optional[bool] = None,
        baseline_profile: Optional[str] = None,
        eval_mode: str = EVAL_TWO_STAGE,
        score_mode: str = SCORE_RESEARCH,
        promote_policy: str = PROMOTE_IMMEDIATE,
        validation_protocol: str = VALIDATION_SINGLE,
        search_timerange: Optional[str] = None,
        validation_timerange: Optional[str] = None,
        blind_timerange: Optional[str] = None,
        verify_policy: Optional[str] = None,
        pareto_size_per_axis: int = 3,
        benchmark_suite: str = "",
        lean_gate_mode: str = LEAN_GATE_OFF,
        lean_bin: str = "lean",
        lean_timeout: Optional[int] = None,
        lean_required_status: str = "ok",
        lean_data_root: Optional[str] = None,
        score_lean_weight: float = 0.7,
    ) -> "StrategyLoopConfig":
        protocol = str(validation_protocol or VALIDATION_SINGLE).strip().lower()
        if protocol not in VALIDATION_PROTOCOLS:
            raise ValueError(f"validation_protocol must be one of {sorted(VALIDATION_PROTOCOLS)}, got {validation_protocol!r}")
        search_range = str(search_timerange or DEFAULT_SEARCH_TIMERANGE)
        validation_range = str(validation_timerange or DEFAULT_VALIDATION_TIMERANGE)
        blind_range = str(blind_timerange or DEFAULT_BLIND_TIMERANGE)
        if protocol == VALIDATION_SINGLE:
            start, end = parse_timerange(timerange or f"{DEFAULT_START.replace('-', '')}-{DEFAULT_END.replace('-', '')}")
            effective_timerange = timerange or f"{start.replace('-', '')}-{end.replace('-', '')}"
        else:
            search_start, _ = parse_timerange(search_range)
            _, blind_end = parse_timerange(blind_range)
            start, end = search_start, blind_end
            effective_timerange = f"{search_start.replace('-', '')}-{blind_end.replace('-', '')}"
            parse_timerange(validation_range)
        ctype = str(candidate_type or CANDIDATE_RANK_PROFILE).strip().lower()
        if ctype not in {"auto", CANDIDATE_RANK_PROFILE, CANDIDATE_FREQTRADE_STRATEGY}:
            raise ValueError(f"candidate_type must be auto, {CANDIDATE_RANK_PROFILE}, or {CANDIDATE_FREQTRADE_STRATEGY}")
        agent_s = str(agent or AGENT_HERMES).strip().lower()
        if agent_s not in AGENT_TYPES:
            raise ValueError(f"agent must be one of {sorted(AGENT_TYPES)}, got {agent!r}")
        mode = str(opencode_mode or "cli").strip().lower()
        if mode not in {"server", "cli", "auto"}:
            raise ValueError("opencode_mode must be server, cli, or auto")
        effort = str(hermes_reasoning_effort or "").strip().lower()
        if effort not in HERMES_REASONING_EFFORTS:
            raise ValueError(f"hermes_reasoning_effort must be one of {sorted(HERMES_REASONING_EFFORTS)}, got {hermes_reasoning_effort!r}")
        emode = str(eval_mode or EVAL_TWO_STAGE).strip().lower()
        if emode not in EVAL_MODES:
            raise ValueError(f"eval_mode must be one of {sorted(EVAL_MODES)}, got {eval_mode!r}")
        smode = str(score_mode or SCORE_RESEARCH).strip().lower()
        if smode not in SCORE_MODES:
            raise ValueError(f"score_mode must be one of {sorted(SCORE_MODES)}, got {score_mode!r}")
        policy = str(promote_policy or PROMOTE_IMMEDIATE).strip().lower()
        if policy not in PROMOTE_POLICIES:
            raise ValueError(f"promote_policy must be one of {sorted(PROMOTE_POLICIES)}, got {promote_policy!r}")
        verify = str(verify_policy if verify_policy is not None else VERIFY_NONE).strip().lower()
        if verify not in VERIFY_POLICIES:
            raise ValueError(f"verify_policy must be one of {sorted(VERIFY_POLICIES)}, got {verify_policy!r}")
        venue_s = str(venue or "okx").strip().lower()
        futures_venues = set(getattr(rank_portfolio, "FUTURES_VENUES", {"okx"}))
        if venue_s not in futures_venues:
            raise ValueError(f"venue must be one of {sorted(futures_venues)}, got {venue!r}")
        lean_mode = str(lean_gate_mode or LEAN_GATE_OFF).strip().lower()
        if lean_mode not in LEAN_GATE_MODES:
            raise ValueError(f"lean_gate_mode must be one of {sorted(LEAN_GATE_MODES)}, got {lean_gate_mode!r}")
        lean_status = str(lean_required_status or "ok").strip().lower()
        if not lean_status:
            lean_status = "ok"
        lane_raw = str(evaluation_lane or "auto").strip().lower()
        if lane_raw not in {"", "auto", "1h"} and str(timeframe or "1h").strip().lower() == "1h":
            lane = normalize_lane(lane_raw)
            tf = lane.timeframe
        else:
            tf = normalize_timeframe(timeframe)
            lane = normalize_lane(evaluation_lane, timeframe=tf)
        data_venue_s = str(data_venue or "auto").strip().lower()
        if data_venue_s not in {"auto", "kucoin", "okx", "bybit", "binance"}:
            raise ValueError("data_venue must be auto, kucoin, okx, bybit, or binance")
        # Freqtrade now supports all venues via per-run venue override config.
        promote_enabled = bool(promote) and policy != PROMOTE_NONE
        return cls(
            tag=tag,
            venue=venue_s,
            agent=agent_s,
            model=model,
            risk_profile=risk_profile,
            timeframe=tf,
            data_venue=data_venue_s,
            evaluation_lane=lane.lane,
            max_iterations=int(max_iterations),
            timerange=effective_timerange,
            run_id=str(run_id or ""),
            resume=bool(resume),
            n=int(n),
            start=start,
            end=end,
            max_turns=int(max_turns),
            stale_timeout=float(stale_timeout),
            max_retries=int(max_retries),
            promote=promote_enabled,
            candidate_type=ctype,
            opencode_mode=mode,
            hermes_provider=str(hermes_provider or ""),
            hermes_toolsets=str(hermes_toolsets or "terminal,file"),
            hermes_reasoning_effort=effort,
            hermes_yolo=bool(hermes_yolo),
            candidate_state=str(candidate_state or ""),
            recompute_corr=recompute_corr if recompute_corr is None else bool(recompute_corr),
            baseline_profile_path=str(baseline_profile or ""),
            eval_mode=emode,
            score_mode=smode,
            promote_policy=policy if promote_enabled else PROMOTE_NONE,
            validation_protocol=protocol,
            search_timerange=search_range,
            validation_timerange=validation_range,
            blind_timerange=blind_range,
            verify_policy=verify,
            pareto_size_per_axis=max(1, int(pareto_size_per_axis)),
            benchmark_suite=str(benchmark_suite or "").strip(),
            lean_gate_mode=lean_mode,
            lean_bin=str(lean_bin or "lean"),
            lean_timeout=None if lean_timeout is None else int(lean_timeout),
            lean_required_status=lean_status,
            lean_data_root=str(lean_data_root or ""),
            score_lean_weight=float(score_lean_weight) if score_lean_weight is not None else 0.7,
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "StrategyLoopConfig":
        data = dict(payload)
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class StrategyLoopState:
    run_id: str
    iteration: int = 1
    phase: str = PHASE_PREPARE
    best_candidate: Optional[dict[str, Any]] = None
    best_score: float = float("-inf")
    score_history: list[dict[str, Any]] = field(default_factory=list)
    candidate_paths: list[str] = field(default_factory=list)
    token_cost: dict[str, Any] = field(default_factory=dict)
    status: str = LOOP_RUNNING
    stopped_reason: str = ""
    best_composite_score: float = float("-inf")
    no_composite_improvement_count: int = 0
    valid_candidate_count: int = 0
    exploration_mode: str = "local"
    pareto_pool: dict[str, Any] = field(default_factory=dict)
    final_blind_status: Optional[dict[str, Any]] = None
    final_promotion: Optional[dict[str, Any]] = None

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "StrategyLoopState":
        return cls(
            run_id=str(payload.get("run_id") or ""),
            iteration=int(payload.get("iteration") or 1),
            phase=str(payload.get("phase") or PHASE_PREPARE),
            best_candidate=payload.get("best_candidate"),
            best_score=float(payload.get("best_score", float("-inf"))),
            score_history=list(payload.get("score_history") or []),
            candidate_paths=list(payload.get("candidate_paths") or []),
            token_cost=dict(payload.get("token_cost") or {}),
            status=str(payload.get("status") or LOOP_RUNNING),
            stopped_reason=str(payload.get("stopped_reason") or ""),
            best_composite_score=float(payload.get("best_composite_score", float("-inf"))),
            no_composite_improvement_count=int(payload.get("no_composite_improvement_count") or 0),
            valid_candidate_count=int(payload.get("valid_candidate_count") or 0),
            exploration_mode=str(payload.get("exploration_mode") or "local"),
            pareto_pool=dict(payload.get("pareto_pool") or {}),
            final_blind_status=payload.get("final_blind_status") if isinstance(payload.get("final_blind_status"), dict) else None,
            final_promotion=payload.get("final_promotion") if isinstance(payload.get("final_promotion"), dict) else None,
        )


def _pairs_from_signal_dir(signal_dir: Path, *, exchange_name: str = "binance") -> list[str]:
    """Return futures pair_whitelist for freqtrade from signal directory.

    Reads all.feather to get unique pairs, converts 'BTC/USDT' -> 'BTC/USDT:USDT'.
    Falls back to scanning data files if feather unreadable.
    """
    try:
        import pandas as pd  # lazy import – only needed when freqtrade runs
        # Try all.feather first (consolidated signals)
        all_file = signal_dir / "all.feather"
        if all_file.exists():
            df = pd.read_feather(all_file)
            if "pair" in df.columns:
                raw_pairs: list[str] = sorted(df["pair"].dropna().unique().tolist())
                result = []
                for p in raw_pairs:
                    p = str(p)
                    if ":" not in p and "/" in p:
                        p = p + ":USDT"
                    result.append(p)
                if result:
                    return result
        # Fallback: derive pairs from individual BASE_USDT_USDT.feather files
        result = []
        import re as _re
        for f in sorted(signal_dir.glob("*_USDT_USDT.feather")):
            stem = f.stem  # e.g. "BTC_USDT_USDT"
            base = _re.sub(r"_USDT_USDT$", "", stem)
            if base:
                result.append(f"{base}/USDT:USDT")
        if result:
            return result
    except Exception:
        pass
    # Fallback: return empty → freqtrade uses base config whitelist
    return []


def parse_timerange(timerange: str | None) -> tuple[str, str]:
    raw = str(timerange or "").strip()
    if not raw:
        return DEFAULT_START, DEFAULT_END
    match = re.fullmatch(r"(\d{8})-(\d{8})", raw)
    if not match:
        raise ValueError(f"timerange must be YYYYMMDD-YYYYMMDD, got {timerange!r}")

    def fmt(s: str) -> str:
        return f"{s[0:4]}-{s[4:6]}-{s[6:8]}"

    return fmt(match.group(1)), fmt(match.group(2))


def _date_from_iso(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def _timerange_days(timerange: str) -> int:
    start, end = parse_timerange(timerange)
    return max(1, (_date_from_iso(end) - _date_from_iso(start)).days)


def _format_timerange(start: str, end: str) -> str:
    return f"{start.replace('-', '')}-{end.replace('-', '')}"


def _full_gate_days(config: Optional[StrategyLoopConfig] = None) -> int:
    if config is not None and config.validation_protocol != VALIDATION_SINGLE:
        start, _ = parse_timerange(config.search_timerange)
        _, end = parse_timerange(config.blind_timerange)
        return max(1, (_date_from_iso(end) - _date_from_iso(start)).days)
    return max(1, (_date_from_iso(DEFAULT_END) - _date_from_iso(DEFAULT_START)).days)


def scaled_gate_values(config: StrategyLoopConfig, timerange: str) -> dict[str, Any]:
    """Scale count/return gates for a sub-window while keeping risk gates fixed."""
    if config.validation_protocol == VALIDATION_SINGLE:
        return {
            "min_trades": int(config.min_trades),
            "max_drawdown_pct": float(config.max_drawdown_pct),
            "min_profit_over_dd": float(config.min_profit_over_dd),
            "target_profit_pct": float(config.target_profit_pct),
            "window_days": _timerange_days(timerange),
            "full_days": _full_gate_days(config),
        }
    window_days = _timerange_days(timerange)
    full_days = _full_gate_days(config)
    return {
        "min_trades": max(5, int(math.ceil(float(config.min_trades) * window_days / max(full_days, 1)))),
        "max_drawdown_pct": float(config.max_drawdown_pct),
        "min_profit_over_dd": float(config.min_profit_over_dd),
        "target_profit_pct": float(config.target_profit_pct) * window_days / max(full_days, 1),
        "window_days": window_days,
        "full_days": full_days,
    }


def validation_protocol_summary(config: StrategyLoopConfig) -> dict[str, Any]:
    if config.validation_protocol == VALIDATION_SINGLE:
        return {
            "protocol": VALIDATION_SINGLE,
            "windows": {
                "single": {
                    "timerange": config.timerange,
                    "start": config.start,
                    "end": config.end,
                    "gates": scaled_gate_values(config, config.timerange),
                }
            },
            "promotion_basis": "single_window",
        }
    windows: dict[str, Any] = {}
    for stage, timerange in (
        ("search", config.search_timerange),
        ("validation", config.validation_timerange),
        ("blind", config.blind_timerange),
    ):
        start, end = parse_timerange(timerange)
        windows[stage] = {
            "timerange": timerange,
            "start": start,
            "end": end,
            "gates": scaled_gate_values(config, timerange),
        }
    return {
        "protocol": config.validation_protocol,
        "windows": windows,
        "promotion_basis": "blind_only_after_validation_and_verification",
        "verify_policy": config.verify_policy,
    }


def make_run_id(tag: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag).strip("._") or "strategy_loop"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return f"{safe}_{stamp}_{uuid.uuid4().hex[:8]}"


def loop_root(run_id: str) -> Path:
    return repo_paths.artifacts_root() / "factor_strategy_loop" / str(run_id)


def shadow_root(profile_id: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(profile_id)).strip("._") or "profile"
    return repo_paths.artifacts_root() / "strategy_shadow" / safe


def append_shadow_event(profile_id: str, event: Mapping[str, Any], *, timestamp: Optional[float] = None) -> Path:
    ts = datetime.utcfromtimestamp(timestamp or time.time())
    root = shadow_root(profile_id)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{ts:%Y%m%d_%H}.jsonl"
    payload = {
        "ts": ts.isoformat(timespec="seconds") + "Z",
        "input_data_timestamp": event.get("input_data_timestamp"),
        "rank_signal": event.get("rank_signal"),
        "target_position": event.get("target_position"),
        "freqtrade_dataframe_status": event.get("freqtrade_dataframe_status"),
        "expected_entry_exit": event.get("expected_entry_exit"),
        "paper_event": event.get("paper_event"),
        "slippage": event.get("slippage"),
        "missing_data": event.get("missing_data"),
        "exchange_restrictions": event.get("exchange_restrictions"),
        "raw": dict(event),
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, default=str, sort_keys=True) + "\n")
    return path


def write_shadow_reconciliation(profile_id: str, payload: Mapping[str, Any], *, day: Optional[str] = None) -> Path:
    root = shadow_root(profile_id)
    root.mkdir(parents=True, exist_ok=True)
    name = f"shadow_reconciliation_{day or time.strftime('%Y%m%d')}.json"
    signal_match = float(payload.get("signal_match_rate", 0.0) or 0.0)
    blockers = list(payload.get("blockers") or [])
    if signal_match < 1.0:
        blockers.append("signal_match_rate < 100%")
    for key in ("signal_mismatch_count", "dataframe_drift_count", "missing_candle_count"):
        if int(payload.get(key) or 0) > 0:
            blockers.append(f"{key}={payload.get(key)}")
    report = {
        "version": "strategy-shadow-reconciliation-v1",
        "profile_id": profile_id,
        "day": day or time.strftime("%Y-%m-%d"),
        "live_blocked": bool(blockers),
        "blockers": blockers,
        "payload": dict(payload),
    }
    path = root / name
    write_json(path, report)
    return path


def checkpoint_path(run_id: str) -> Path:
    return loop_root(run_id) / "checkpoint.json"


def leaderboard_path(run_id: str) -> Path:
    return loop_root(run_id) / "leaderboard.json"


def strategy_loop_registry_path() -> Path:
    return repo_paths.artifacts_root() / "factor_strategy_loop" / "run_registry.jsonl"


def iteration_dir(run_id: str, iteration: int) -> Path:
    return loop_root(run_id) / f"iter_{int(iteration):02d}"


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def load_checkpoint(run_id: str) -> tuple[StrategyLoopConfig, StrategyLoopState]:
    path = checkpoint_path(run_id)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found for run_id={run_id}: {path}")
    payload = load_json(path, {})
    return StrategyLoopConfig.from_dict(payload.get("config") or {}), StrategyLoopState.from_dict(payload.get("state") or {})


def save_checkpoint(config: StrategyLoopConfig, state: StrategyLoopState) -> Path:
    payload = {
        "version": "factor-strategy-loop-v1",
        "updated_at": time.time(),
        "run_id": state.run_id,
        "config": asdict(config),
        "state": asdict(state),
        "validation_protocol": validation_protocol_summary(config),
        "pareto_pool": state.pareto_pool,
        "final_blind_status": state.final_blind_status,
    }
    path = checkpoint_path(state.run_id)
    write_json(path, payload)
    return path


def _next_phase(phase: str) -> str:
    idx = PHASES.index(phase) if phase in PHASES else 0
    return PHASES[min(idx + 1, len(PHASES) - 1)]


def _as_repo_meta(path: Path) -> str:
    return repo_paths.relpath_for_meta(path)


def _resolve_factor_state(tag: str) -> tuple[Optional[Path], str]:
    candidates = [
        repo_paths.artifacts_root() / "factor_lab" / "mining" / tag / "latest.json",
        repo_paths.REPO_ROOT / "artifacts" / "factor_lab" / "mining" / tag / "latest.json",
        repo_paths.user_data_root() / f"freqai_expressions_{tag}.json",
        repo_paths.REPO_ROOT / "user_data" / f"freqai_expressions_{tag}.json",
    ]
    for path in candidates:
        if path.exists():
            return path.resolve(), _as_repo_meta(path)
    return None, ""


# Features that only exist in 4h-mined states; unavailable in shorter timeframes.
_MTF_INCOMPATIBLE_PREFIXES = ("mtf4h_", "funding_z_", "amihud_")


def _filter_state_for_timeframe(state_path: Optional[Path], timeframe: str, idir: Path) -> Optional[Path]:
    """Return a timeframe-compatible copy of the factor state.

    Removes survivors whose expressions reference features only available
    in 4h-mined data (mtf4h_*, funding_z_*, amihud_*) when running in
    sub-4h timeframes. Writes a filtered copy to idir/filtered_state.json
    so the original state is preserved.
    """
    if state_path is None or not state_path.exists():
        return state_path
    tf = str(timeframe or "").strip().lower()
    if tf in ("4h", "1d", ""):
        return state_path
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        survivors = state.get("survivors") or []
        if not survivors:
            return state_path
        filtered = [
            s for s in survivors
            if not any(pfx in str(s.get("expression", "")) for pfx in _MTF_INCOMPATIBLE_PREFIXES)
        ]
        if len(filtered) == len(survivors):
            return state_path
        filtered_state = dict(state)
        filtered_state["survivors"] = filtered
        filtered_path = idir / "filtered_state.json"
        write_json(filtered_path, filtered_state)
        return filtered_path
    except Exception:
        return state_path


def _summarize_json(path: Path, max_items: int = 8) -> dict[str, Any]:
    try:
        payload = load_json(path, {})
    except Exception as exc:
        return {"path": _as_repo_meta(path), "error": str(exc)}
    if isinstance(payload, list):
        return {"path": _as_repo_meta(path), "kind": "list", "count": len(payload), "sample": payload[:max_items]}
    if not isinstance(payload, dict):
        return {"path": _as_repo_meta(path), "kind": type(payload).__name__}
    summary: dict[str, Any] = {"path": _as_repo_meta(path), "keys": sorted(payload.keys())[:30]}
    if "survivors" in payload and isinstance(payload["survivors"], list):
        summary["survivor_count"] = len(payload["survivors"])
        summary["sample_factors"] = [
            {
                "expression": x.get("expression"),
                "origin": x.get("origin"),
                "oos_ic": x.get("oos_ic"),
                "neutralized_ic": x.get("neutralized_ic"),
                "fitness": x.get("fitness"),
            }
            for x in payload["survivors"][:max_items]
            if isinstance(x, dict)
        ]
    if "factors" in payload and isinstance(payload["factors"], list):
        summary["factor_count"] = len(payload["factors"])
        summary["sample_factors"] = [
            {
                "expression": x.get("expression"),
                "origin": x.get("origin"),
                "oos_ic": x.get("oos_ic"),
                "neutralized_ic": x.get("neutralized_ic"),
                "fitness": x.get("fitness"),
            }
            for x in payload["factors"][:max_items]
            if isinstance(x, dict)
        ]
    return summary


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() not in {"0", "false", "no", "off", ""}


def _load_dotenv_into(env: dict[str, str], path: Optional[Path] = None) -> None:
    env_path = path or repo_paths.REPO_ROOT / ".env"
    if not env_path.exists():
        return
    try:
        raw = env_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return
    for line in raw.splitlines():
        item = line.strip()
        if not item or item.startswith("#"):
            continue
        if item.lower().startswith("export "):
            item = item[7:].strip()
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and ((value[0] == value[-1] == "'") or (value[0] == value[-1] == '"')):
            value = value[1:-1]
        env.setdefault(key, value)


def _append_csv_unique(raw: str, values: Sequence[str]) -> str:
    items: list[str] = []
    seen: set[str] = set()
    for item in [*str(raw or "").split(","), *values]:
        cleaned = item.strip()
        if not cleaned or cleaned in seen:
            continue
        items.append(cleaned)
        seen.add(cleaned)
    return ",".join(items)


def _opencode_cli_env(base_env: Optional[Mapping[str, str]] = None, *, load_dotenv: bool = True) -> dict[str, str]:
    env = dict(base_env or os.environ)
    if load_dotenv:
        _load_dotenv_into(env)
    if not str(env.get("OPENAI_BASE_URL") or "").strip():
        api_base = str(env.get("OPENAI_API_BASE") or env.get("LLM_BASE_URL") or "").strip().rstrip("/")
        if api_base:
            env["OPENAI_BASE_URL"] = api_base if api_base.endswith("/v1") else f"{api_base}/v1"
    if not str(env.get("OPENAI_API_KEY") or "").strip() and str(env.get("LLM_API_KEY") or "").strip():
        env["OPENAI_API_KEY"] = str(env.get("LLM_API_KEY") or "")
    if not str(env.get("LLM_BASE_URL") or "").strip() and str(env.get("OPENAI_BASE_URL") or "").strip():
        env["LLM_BASE_URL"] = str(env.get("OPENAI_BASE_URL") or "")
    if not str(env.get("LLM_API_KEY") or "").strip() and str(env.get("OPENAI_API_KEY") or "").strip():
        env["LLM_API_KEY"] = str(env.get("OPENAI_API_KEY") or "")
    project_config = repo_paths.REPO_ROOT / ".opencode.json"
    if project_config.exists():
        env.setdefault("OPENCODE_CONFIG", str(project_config))
    no_proxy = _append_csv_unique(env.get("NO_PROXY") or env.get("no_proxy") or "", ("127.0.0.1", "localhost", "::1"))
    env["NO_PROXY"] = no_proxy
    env["no_proxy"] = no_proxy
    return env


def _hermes_cli_env(base_env: Optional[Mapping[str, str]] = None, *, load_dotenv: bool = True) -> dict[str, str]:
    env = dict(base_env or os.environ)
    if load_dotenv:
        _load_dotenv_into(env)
    if not str(env.get("OPENAI_BASE_URL") or "").strip():
        api_base = str(env.get("OPENAI_API_BASE") or env.get("LLM_BASE_URL") or "").strip().rstrip("/")
        if api_base:
            env["OPENAI_BASE_URL"] = api_base if api_base.endswith("/v1") else f"{api_base}/v1"
    if not str(env.get("OPENAI_API_KEY") or "").strip() and str(env.get("LLM_API_KEY") or "").strip():
        env["OPENAI_API_KEY"] = str(env.get("LLM_API_KEY") or "")
    if not str(env.get("LLM_BASE_URL") or "").strip() and str(env.get("OPENAI_BASE_URL") or "").strip():
        env["LLM_BASE_URL"] = str(env.get("OPENAI_BASE_URL") or "")
    if not str(env.get("LLM_API_KEY") or "").strip() and str(env.get("OPENAI_API_KEY") or "").strip():
        env["LLM_API_KEY"] = str(env.get("OPENAI_API_KEY") or "")
    no_proxy = _append_csv_unique(env.get("NO_PROXY") or env.get("no_proxy") or "", ("127.0.0.1", "localhost", "::1"))
    env["NO_PROXY"] = no_proxy
    env["no_proxy"] = no_proxy
    return env


def _openai_compatible_env(base_env: Optional[Mapping[str, str]] = None, *, load_dotenv: bool = True) -> dict[str, str]:
    return _hermes_cli_env(base_env, load_dotenv=load_dotenv)


def _openai_compatible_model(config_model: str, env: Mapping[str, str]) -> str:
    for value in (
        config_model,
        env.get("LLM_MODEL", ""),
        env.get("OPENAI_MODEL", ""),
        env.get("HERMES_MODEL", ""),
        env.get("OPENCODE_MODEL", ""),
    ):
        raw = str(value or "").strip()
        if raw:
            return raw.split("/", 1)[1] if raw.startswith("custom/") else raw
    return ""


@contextmanager
def _temporary_environ(overrides: Mapping[str, str]):
    previous: dict[str, Optional[str]] = {}
    for key, value in overrides.items():
        previous[key] = os.environ.get(key)
        os.environ[key] = str(value)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _json_object_from_text(text: str) -> Optional[dict[str, Any]]:
    raw = str(text or "").strip()
    if not raw:
        return None
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    for match in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", raw, flags=re.IGNORECASE):
        try:
            obj = json.loads(match.group(1).strip())
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    match = re.search(r"\{[\s\S]*\}", raw)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _prepare_hermes_run_home(run_id: str, env: dict[str, str]) -> Path:
    source_home = Path(str(env.get("HERMES_HOME") or Path.home() / ".hermes")).expanduser()
    hermes_home = loop_root(run_id) / "hermes_home"
    hermes_home.mkdir(parents=True, exist_ok=True)

    source_config = source_home / "config.yaml"
    target_config = hermes_home / "config.yaml"
    if source_config.exists() and not target_config.exists():
        shutil.copy2(source_config, target_config)

    source_auth = source_home / "auth.json"
    target_auth = hermes_home / "auth.json"
    if source_auth.exists() and not target_auth.exists():
        shutil.copy2(source_auth, target_auth)
        try:
            target_auth.chmod(0o600)
        except OSError:
            pass

    source_env = source_home / ".env"
    if source_env.exists() and source_home != hermes_home:
        _load_dotenv_into(env, source_env)

    env["HERMES_HOME"] = str(hermes_home)
    return hermes_home


def _hermes_model(config_model: str, env: Mapping[str, str]) -> str:
    for value in (
        config_model,
        env.get("HERMES_MODEL", ""),
        env.get("LLM_MODEL", ""),
        env.get("OPENAI_MODEL", ""),
    ):
        raw = str(value or "").strip()
        if raw:
            return raw.split("/", 1)[1] if raw.startswith("custom/") else raw
    return ""


def normalize_rank_profile(profile: Mapping[str, Any], *, default_n: int = 50) -> dict[str, Any]:
    out: dict[str, Any] = {"n": int(default_n)}
    for key, value in dict(profile).items():
        key = "min_abs_score_z" if key == "score_threshold" else key
        if key not in RANK_PROFILE_KEYS:
            raise ValueError(f"rank_profile contains unsupported key: {key}")
        if value is None:
            continue
        if key == "candidate_state":
            raw = str(value).strip()
            if not raw:
                continue
            if ".." in Path(raw).parts:
                raise ValueError("candidate_state must not contain '..' traversal")
            out[key] = raw
            continue
        if key == "recompute_corr":
            out[key] = _coerce_bool(value)
            continue
        if key == "timeframe":
            out[key] = normalize_timeframe(value)
            continue
        if key == "evaluation_lane":
            out[key] = normalize_lane(value, timeframe=out.get("timeframe")).lane
            continue
        if key in {"exclude_pairs"}:
            if isinstance(value, str):
                out[key] = [p.strip() for p in value.split(",") if p.strip()]
            elif isinstance(value, Sequence):
                out[key] = [str(p).strip() for p in value if str(p).strip()]
            else:
                raise ValueError("exclude_pairs must be a string or list")
            continue
        if key in ENUM_LIMITS:
            lowered = "true" if value is True else "false" if value is False else str(value).strip().lower()
            lowered = ENUM_ALIASES.get(key, {}).get(lowered, lowered)
            if lowered not in ENUM_LIMITS[key]:
                raise ValueError(f"{key} must be one of {sorted(ENUM_LIMITS[key])}, got {value!r}")
            out[key] = lowered
            continue
        if key == "pair_edge_leverage":
            out[key] = _coerce_bool(value)
            continue
        if key in NUMERIC_LIMITS:
            lo, hi = NUMERIC_LIMITS[key]
            if isinstance(lo, int) and isinstance(hi, int):
                num: Any = int(value)
            else:
                num = float(value)
            if num < lo or num > hi:
                raise ValueError(f"{key}={num!r} outside allowed range [{lo}, {hi}]")
            out[key] = num
            continue
        out[key] = value
    return out


def _normalize_pair_token(value: Any) -> str:
    raw = str(value or "").strip().upper()
    if not raw:
        return ""
    if ":" in raw:
        raw = raw.split(":", 1)[0]
    raw = raw.replace("-", "/")
    if "/" not in raw and raw.endswith("USDT"):
        raw = f"{raw[:-4]}/USDT"
    return raw


def _signature_number(key: str, value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and key in NUMERIC_LIMITS and isinstance(NUMERIC_LIMITS[key][0], int):
        return int(value)
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return value
    if not math.isfinite(numeric):
        return value
    if key == "risk_per_trade":
        return round(numeric, 5)
    if (
        "mom" in key
        or "atr" in key
        or "score_z" in key
        or key in {"min_abs_score_z", "score_threshold"}
    ):
        return round(numeric, 3)
    return round(numeric, 6)


def rank_profile_signature(profile: Mapping[str, Any], *, default_n: int = 50) -> str:
    """Canonical near-duplicate signature for rank-profile search knobs."""
    normalized = normalize_rank_profile(profile, default_n=default_n)
    canonical: dict[str, Any] = {}
    for key in sorted(normalized):
        value = normalized[key]
        if key.endswith("pairs") or key in {"exclude_pairs"}:
            if isinstance(value, str):
                pairs = [_normalize_pair_token(p) for p in value.split(",")]
            elif isinstance(value, Sequence):
                pairs = [_normalize_pair_token(p) for p in value]
            else:
                pairs = [_normalize_pair_token(value)]
            canonical[key] = sorted({p for p in pairs if p})
        elif isinstance(value, float) or key in NUMERIC_LIMITS:
            canonical[key] = _signature_number(key, value)
        else:
            canonical[key] = value
    return json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str)


def _validate_candidate_state_matches_profile(profile: Mapping[str, Any]) -> None:
    raw_state = str(profile.get("candidate_state") or "").strip()
    if not raw_state:
        return
    path = repo_paths.resolve_repo_path(raw_state)
    if not path.exists():
        return
    try:
        payload = load_json(path, {})
    except Exception:
        return
    if not isinstance(payload, Mapping):
        return
    manifest = {
        "timeframe": payload.get("timeframe"),
        "evaluation_lane": payload.get("evaluation_lane") or payload.get("lane"),
    }
    if isinstance(payload.get("intraday"), Mapping):
        intraday = payload["intraday"]
        manifest["timeframe"] = manifest.get("timeframe") or intraday.get("timeframe")
        manifest["evaluation_lane"] = manifest.get("evaluation_lane") or intraday.get("evaluation_lane")
    ok, reason = manifest_matches_profile(manifest, profile)
    if not ok:
        raise ValueError(reason)


def _coerce_finite_float(value: Any, default: float) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if math.isfinite(numeric) else default


def _coerce_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default

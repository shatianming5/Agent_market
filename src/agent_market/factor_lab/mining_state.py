"""Mining config/record dataclasses, Factor Hub helpers, LEAN loop-gate config and rejection stats.

Split out of mining.py; mining re-exports every name here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

from .paths import (DEFAULT_TRAIN, DEFAULT_OOS,
                    DEFAULT_TRAIN3, DEFAULT_VAL3, DEFAULT_REAL_TEST3,
                    DEFAULT_VAL_WINDOWS, DEFAULT_LABEL_PERIOD,
                    DEFAULT_CLASS_THRESHOLD)
from .cache import DEFAULT_CACHE_DIR
from .purification import DEFAULT_EXPOSURE_GROUPS


# ============================================================
# Factor Hub integration (optional — failures are non-fatal)
# ============================================================

def _open_hub_client(tag: str):
    """Return a Factor Hub Client, or None if initialization fails."""
    try:
        from agent_market.factor_hub import Client
        c = Client()
        c.init_db()
        return c
    except Exception as exc:
        print(f"[mining] factor-hub unavailable ({exc!s:.120}), continuing without logging")
        return None


def _hub_event(hub, event_type: str, **payload) -> None:
    if hub is None: return
    try:
        hub.log(event_type, payload=payload or None)
    except Exception:
        pass


@dataclass
class MiningConfig:
    rounds: int = 100
    top_k: int = 40
    llm_per_loop: int = 6
    py_per_loop: int = 10
    ic_gate: float = 0.025
    sign_gate: int = 7
    checkpoint_every: int = 10
    lgb_rerank_every: int = 0  # 0 = disabled
    novelty_gate: float = 0.85  # legacy alias; reject if corr > threshold to survivors
    hard_corr_gate: float = 0.85
    soft_corr_penalty_start: float = 0.55
    max_same_family_in_top40: int = 8
    max_same_signature: int = 2
    label_period: int = DEFAULT_LABEL_PERIOD
    # Legacy two-section windows (kept for backward compat when eval_mode="legacy")
    train: Tuple[str, str] = DEFAULT_TRAIN
    oos: Tuple[str, str] = DEFAULT_OOS
    # Three-section windows for composite fitness path
    train3: Tuple[str, str] = DEFAULT_TRAIN3
    val3: Tuple[str, str] = DEFAULT_VAL3
    real_test3: Tuple[str, str] = DEFAULT_REAL_TEST3
    val_windows: Tuple = DEFAULT_VAL_WINDOWS
    timeframe: str = "1h"
    evaluation_lane: str = "auto"
    data_venue: str = "kucoin"
    label_horizons: Tuple[int, ...] = ()
    embargo_bars: int = 0
    micro_data_quality: str = "unknown"
    class_threshold: float = DEFAULT_CLASS_THRESHOLD
    use_llm: bool = False
    llm_required: bool = False
    seed_file: Optional[str] = None   # override default load_seeds() — multi-researcher isolation
    llm_retries: int = 3
    llm_timeout: float = 120.0
    llm_max_tokens: int = 0
    llm_reasoning_effort: str = ""
    # Composite-fitness knobs
    eval_mode: str = "legacy"          # "legacy" | "composite"
    xs_weight: float = 0.0             # 0 = pure TS; 1.0 = pure XS
    turnover_weight: float = 1.0       # 0 = disable cost penalty
    stability_mode: str = "min_abs"    # "min_abs" | "mean" | "median"
    fee_rate: float = 0.0008           # taker fee for composite fitness
    slippage: float = 0.0003
    # Label target mode
    label_mode: str = "forward_return"  # forward_return | pair_spread_btc | pair_beta_resid_btc
    pair_reference: str = "BTC/USDT"
    data_dir: Optional[str] = None
    pairs: str = "auto"
    # Optional cross-sectional purification. Defaults keep legacy behavior.
    purify_mode: str = "off"  # off | clean | neutralized | blend
    purify_winsor: str = "mad"  # mad | quantile | iqr | none
    purify_standardize: str = "zscore"  # zscore | rank | rank_gaussianize | none
    purify_neutralize: str = "ridge"  # none | ols | ridge
    purify_exposures: str = ",".join(DEFAULT_EXPOSURE_GROUPS)
    purify_ridge_alpha: float = 1e-3
    alpha_objective: str = "blend"  # blend | pure_residual
    prompt_profile: str = "default"  # default | residual_alpha_v2
    llm_filter_low_coverage: bool = True
    llm_min_feature_coverage: float = 0.60
    llm_min_feature_rows: int = 300
    pure_residual_ic_gate: float = 0.008
    pure_residual_sign_gate: int = 6
    pure_residual_ratio_gate: float = 0.15
    pure_residual_exposure_r2_gate: float = 0.90
    pure_residual_max_exposure_corr_gate: float = 0.50
    cache_dir: str = str(DEFAULT_CACHE_DIR)
    no_cache: bool = False
    # Optional post-loop LEAN gate. Disabled by default because each trigger runs
    # a full rank portfolio backtest, LEAN export, LEAN backtest, and comparison.
    lean_gate_every: int = 0
    lean_gate_fail_fast: bool = False
    lean_gate_force: bool = True
    lean_gate_n: int = 30
    lean_gate_venue: str = "auto"
    lean_gate_data_venue: str = "auto"
    lean_gate_start: str = "2025-12-01"
    lean_gate_end: str = "2026-04-12"
    lean_gate_bin: str = "lean"
    lean_gate_timeout: int = 0
    lean_gate_data_root: str = ""
    lean_gate_required_status: str = "ok"
    lean_gate_min_final_equity: float = 1.0
    lean_gate_max_drawdown_pct: float = 25.0
    lean_gate_min_trades: int = 80
    lean_gate_rank_top_k: int = 2
    lean_gate_gross_cap: float = 2.0
    lean_gate_net_cap: float = 2.0
    lean_gate_single_pair_cap: float = 2.0
    lean_gate_side_mode: str = "short"
    lean_gate_score_threshold: float = 1.5
    lean_gate_hold_score_threshold: Optional[float] = None
    lean_gate_hold_buffer_k: int = 0
    lean_gate_stop_mode: str = "stateful"
    lean_gate_rebalance_hours: int = 8
    lean_gate_rebalance_minutes: int = 0
    lean_gate_risk_per_trade: float = 0.08
    lean_gate_leverage_cap: float = 5.0
    lean_gate_recompute_corr: bool = False
    # Agentic factor workflow (workflow.py). Off for direct MiningConfig() use;
    # the `mine` CLI turns it on unless --legacy-loop is passed.
    workflow_mode: bool = False
    agent: str = "auto"
    agent_model: str = ""
    opencode_mode: str = "cli"
    hermes_provider: str = ""
    hermes_reasoning_effort: str = ""
    hermes_toolsets: str = "terminal,file"
    hermes_yolo: bool = False
    max_turns: int = 16
    stale_timeout: float = 300.0
    portfolio_gate: str = "both"
    export_n: int = 30
    export_corr_gate: float = 0.65
    holdout_min_lift: float = 1.5
    holdout_min_pass_rate: float = 0.7  # share of the frozen selection that must pass the audit
    capital_usd: float = 10000.0  # dollar ledger (factor_pnl) account size
    min_notional_usd: float = 10.0  # orders below this notional are skipped in the ledger
    prune_vampire_factors: bool = True  # drop VAL3 fee_vampire / loser factors before freezing
    factor_kind: str = "dsl"  # "dsl" | "tensor" (restricted-Python (T, N) functions, agentic workflow only)
    stop_before_holdout: bool = False  # stop after VAL3 pruning: no REAL_TEST3 audit, bill or export


@dataclass
class CandidateRecord:
    expression: str
    origin: str
    train_ic: float = 0.0
    oos_ic: float = 0.0
    sign_agree: int = 0
    combined: float = 0.0
    lgb_gain: float = 0.0
    loop_found: int = 0
    # Composite-fitness fields (filled when eval_mode="composite")
    xs_ic: float = 0.0
    turnover: float = 0.0
    cost_mult: float = 1.0
    stability_ic: float = 0.0       # min-over-window (or whichever agg)
    fitness: float = 0.0            # composite score — supersedes `combined`
    # Diversity metadata
    primary_family: str = "trend"
    family_tags: Tuple[str, ...] = ()
    canonical_signature: str = ""
    max_corr_to_kept: float = 0.0
    cluster_id: int = -1
    # Purification diagnostics (filled only when purify_mode != off).
    raw_ic: float = 0.0
    clean_ic: float = 0.0
    neutralized_ic: float = 0.0
    residual_ic_ratio: float = 0.0
    exposure_r2: float = 0.0
    max_exposure_corr: float = 0.0
    exposure_count: int = 0
    purify_mode: str = "off"
    eval_cache_key: str = ""
    # Agentic workflow metadata (empty/zero for legacy-loop candidates).
    hypothesis: str = ""
    orthogonality_claim: str = ""
    holdout_ic: float = 0.0


FUTURES_LEAN_VENUES = {"okx", "bybit", "binance"}


def _lean_gate_enabled(cfg: MiningConfig) -> bool:
    try:
        return int(getattr(cfg, "lean_gate_every", 0) or 0) > 0
    except (TypeError, ValueError):
        return False


def _should_run_loop_lean_gate(cfg: MiningConfig, loop: int) -> bool:
    if not _lean_gate_enabled(cfg):
        return False
    every = max(1, int(getattr(cfg, "lean_gate_every", 0) or 0))
    return loop % every == 0 or loop == int(cfg.rounds)


def _effective_lean_gate_venue(cfg: MiningConfig) -> str:
    raw = str(getattr(cfg, "lean_gate_venue", "auto") or "auto").strip().lower()
    if raw != "auto":
        return raw
    data_venue = str(getattr(cfg, "data_venue", "") or "").strip().lower()
    return data_venue if data_venue in FUTURES_LEAN_VENUES else "okx"


def _effective_lean_gate_data_venue(cfg: MiningConfig) -> str:
    raw = str(getattr(cfg, "lean_gate_data_venue", "auto") or "auto").strip().lower()
    if raw != "auto":
        return raw
    data_venue = str(getattr(cfg, "data_venue", "") or "").strip().lower()
    return data_venue if data_venue else "auto"


def _lean_gate_rank_kwargs(cfg: MiningConfig) -> Dict[str, Any]:
    return {
        "top_k": int(getattr(cfg, "lean_gate_rank_top_k", 2) or 2),
        "gross_cap": float(getattr(cfg, "lean_gate_gross_cap", 2.0) or 2.0),
        "net_cap": float(getattr(cfg, "lean_gate_net_cap", 2.0) or 2.0),
        "single_pair_cap": float(getattr(cfg, "lean_gate_single_pair_cap", 2.0) or 2.0),
        "side_mode": str(getattr(cfg, "lean_gate_side_mode", "short") or "short"),
        "min_abs_score_z": float(getattr(cfg, "lean_gate_score_threshold", 1.5) or 0.0),
        "hold_score_threshold": getattr(cfg, "lean_gate_hold_score_threshold", None),
        "hold_buffer_k": int(getattr(cfg, "lean_gate_hold_buffer_k", 0) or 0),
        "stop_mode": str(getattr(cfg, "lean_gate_stop_mode", "stateful") or "stateful"),
        "rebalance_hours": int(getattr(cfg, "lean_gate_rebalance_hours", 8) or 8),
        "rebalance_minutes": (
            int(getattr(cfg, "lean_gate_rebalance_minutes", 0))
            if int(getattr(cfg, "lean_gate_rebalance_minutes", 0) or 0) > 0
            else None
        ),
        "risk_per_trade": float(getattr(cfg, "lean_gate_risk_per_trade", 0.08) or 0.08),
        "leverage_cap": float(getattr(cfg, "lean_gate_leverage_cap", 5.0) or 5.0),
        "recompute_corr": bool(getattr(cfg, "lean_gate_recompute_corr", False)),
    }


def _cfg_float(cfg: MiningConfig, name: str, default: float) -> float:
    raw = getattr(cfg, name, default)
    if raw is None or raw == "":
        return float(default)
    return float(raw)


def _cfg_int(cfg: MiningConfig, name: str, default: int) -> int:
    raw = getattr(cfg, name, default)
    if raw is None or raw == "":
        return int(default)
    return int(raw)


def _lean_gate_summary(result: Mapping[str, Any], loop: int) -> Dict[str, Any]:
    artifacts = result.get("artifacts") if isinstance(result.get("artifacts"), dict) else {}
    return {
        "loop": int(loop),
        "status": result.get("status"),
        "reason": result.get("reason"),
        "comparison_status": result.get("comparison_status"),
        "violations": result.get("violations") if isinstance(result.get("violations"), list) else [],
        "duration_sec": result.get("duration_sec"),
        "summary": artifacts.get("summary"),
        "comparison_json": artifacts.get("comparison_json"),
        "lean_project": artifacts.get("lean_project"),
        "lean_result": artifacts.get("lean_result"),
    }


REJECTION_REASON_ORDER = (
    "low_neutralized_ic",
    "low_residual_ratio",
    "high_exposure_r2",
    "sign_instability",
    "low_feature_coverage",
    "duplicate_corr",
    "invalid_expr",
)


def _new_rejection_summary() -> Dict[str, Any]:
    return {
        "total": {reason: 0 for reason in REJECTION_REASON_ORDER},
        "recent": [],
        "last_loop": {},
    }


def _normalize_rejection_reason(reason: str) -> str:
    if reason in {"corr_gate", "signature_quota", "duplicate", "already_evaluated"}:
        return "duplicate_corr"
    if reason in {"family_quota", "not_selected", "ranked_below_cut"}:
        return "duplicate_corr"
    if reason in {"error", "insufficient", "status_error", "status_insufficient"}:
        return "invalid_expr"
    if reason in REJECTION_REASON_ORDER:
        return reason
    return "invalid_expr"


def _record_rejection(
    summary: Dict[str, Any],
    loop_counts: Dict[str, int],
    reason: str,
    *,
    expression: str = "",
    detail: str = "",
) -> None:
    normalized = _normalize_rejection_reason(reason)
    summary.setdefault("total", {})
    summary["total"][normalized] = int(summary["total"].get(normalized, 0)) + 1
    loop_counts[normalized] = int(loop_counts.get(normalized, 0)) + 1
    recent = summary.setdefault("recent", [])
    if expression or detail:
        recent.append({
            "reason": normalized,
            "expression": str(expression or "")[:160],
            "detail": str(detail or "")[:180],
        })
        del recent[:-20]


def _summarize_rejections_for_prompt(summary: Dict[str, Any]) -> Dict[str, Any]:
    total = summary.get("total", {}) if isinstance(summary, dict) else {}
    recent = summary.get("recent", []) if isinstance(summary, dict) else []
    return {
        "counts": {reason: int(total.get(reason, 0)) for reason in REJECTION_REASON_ORDER},
        "recent": list(recent[-8:]),
    }

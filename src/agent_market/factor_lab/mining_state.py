"""Mining config/record dataclasses, Factor Hub helpers, portfolio-gate config and rejection stats.

Split out of mining.py; mining re-exports every name here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple

from .paths import (DEFAULT_TRAIN, DEFAULT_OOS,
                    DEFAULT_TRAIN3, DEFAULT_VAL3, DEFAULT_REAL_TEST3,
                    DEFAULT_VAL_WINDOWS, DEFAULT_LABEL_PERIOD,
                    DEFAULT_CLASS_THRESHOLD)
from .cache import DEFAULT_CACHE_DIR
from .fitness import ProductionPromotionGateDefaults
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
    purify_basis: str = "lean_k2"  # lean_k2 | lean_k1 | lean_k3 | raw | k0 | n8
    purify_winsor: str = "mad"  # mad | quantile | iqr | none
    purify_standardize: str = "zscore"  # zscore | rank | rank_gaussianize | none
    purify_neutralize: str = "ridge"  # none | ols | ridge
    purify_exposures: str = ",".join(DEFAULT_EXPOSURE_GROUPS)
    purify_ridge_alpha: float = 1e-3
    max_warmup_bars: int = 360
    nw_maxlags: int = 12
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
    # FMZ portfolio gate thresholds and the rank-portfolio risk settings behind it (fmz_gate.py, factor_pnl.py).
    # Saved configs may still call them lean_gate_*: see current_config_keys.
    portfolio_gate_venue: str = "auto"
    portfolio_gate_min_final_equity: float = 1.0
    portfolio_gate_max_drawdown_pct: float = 25.0
    portfolio_gate_min_trades: int = 80
    portfolio_gate_rank_top_k: int = 2
    portfolio_gate_gross_cap: float = 2.0
    portfolio_gate_net_cap: float = 2.0
    portfolio_gate_single_pair_cap: float = 2.0
    portfolio_gate_side_mode: str = "short"
    portfolio_gate_score_threshold: float = 1.5
    portfolio_gate_hold_score_threshold: Optional[float] = None
    portfolio_gate_hold_buffer_k: int = 0
    portfolio_gate_stop_mode: str = "stateful"
    portfolio_gate_rebalance_hours: int = 8
    portfolio_gate_rebalance_minutes: int = 0
    portfolio_gate_risk_per_trade: float = 0.08
    portfolio_gate_leverage_cap: float = 5.0
    # Agentic factor workflow (workflow.py). Off for direct MiningConfig() use;
    # the `mine` CLI turns it on unconditionally.
    workflow_mode: bool = False
    agent: str = "auto"
    agent_model: str = ""
    max_turns: int = 16
    stale_timeout: float = 300.0
    export_n: int = 30
    export_corr_gate: float = 0.65
    holdout_min_lift: float = 1.5
    holdout_min_pass_rate: float = 0.7  # share of the frozen selection that must pass the audit
    capital_usd: float = 10000.0  # dollar ledger (factor_pnl) account size
    min_notional_usd: float = 10.0  # orders below this notional are skipped in the ledger
    prune_vampire_factors: bool = True  # drop VAL3 fee_vampire / loser factors before freezing
    factor_kind: str = "dsl"  # "dsl" | "tensor" (restricted-Python (T, N) functions, agentic workflow only)
    stop_before_holdout: bool = True  # B2: default stop after VAL3 pruning; no REAL_TEST3 audit, bill or export
    promotion_gates: ProductionPromotionGateDefaults = field(default_factory=ProductionPromotionGateDefaults)


# The portfolio_gate_* fields were lean_gate_* until the LEAN backtest gate was removed. Without this map a loader
# would drop the old keys of a saved config as unknown and quietly run the gate on default thresholds.
_OLD_CONFIG_KEYS = {f"lean_gate_{name}": f"portfolio_gate_{name}" for name in (
    "venue", "min_final_equity", "max_drawdown_pct", "min_trades", "rank_top_k", "gross_cap", "net_cap",
    "single_pair_cap", "side_mode", "score_threshold", "hold_score_threshold", "hold_buffer_k", "stop_mode",
    "rebalance_hours", "rebalance_minutes", "risk_per_trade", "leverage_cap")}


def current_config_keys(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """A saved MiningConfig dict (checkpoint, prepare.json, candidate state) under today's field names. Every
    loader that builds a MiningConfig reads through this; a key saved under both names keeps the new name's value."""
    return {**{_OLD_CONFIG_KEYS[k]: v for k, v in raw.items() if k in _OLD_CONFIG_KEYS},
            **{k: v for k, v in raw.items() if k not in _OLD_CONFIG_KEYS}}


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
    # Agentic workflow metadata (empty/zero for non-workflow candidates).
    hypothesis: str = ""
    orthogonality_claim: str = ""
    holdout_ic: float = 0.0
    frozen_direction: float = 0.0  # +1 / -1 once the selection is frozen (holdout_audit.freeze_directions); 0 = not set


FUTURES_PORTFOLIO_GATE_VENUES = {"okx", "bybit", "binance"}


def _effective_portfolio_gate_venue(cfg: MiningConfig) -> str:
    raw = str(getattr(cfg, "portfolio_gate_venue", "auto") or "auto").strip().lower()
    if raw != "auto":
        return raw
    data_venue = str(getattr(cfg, "data_venue", "") or "").strip().lower()
    return data_venue if data_venue in FUTURES_PORTFOLIO_GATE_VENUES else "okx"


def _portfolio_gate_rank_kwargs(cfg: MiningConfig) -> Dict[str, Any]:
    return {
        "top_k": int(getattr(cfg, "portfolio_gate_rank_top_k", 2) or 2),
        "gross_cap": float(getattr(cfg, "portfolio_gate_gross_cap", 2.0) or 2.0),
        "net_cap": float(getattr(cfg, "portfolio_gate_net_cap", 2.0) or 2.0),
        "single_pair_cap": float(getattr(cfg, "portfolio_gate_single_pair_cap", 2.0) or 2.0),
        "side_mode": str(getattr(cfg, "portfolio_gate_side_mode", "short") or "short"),
        "min_abs_score_z": float(getattr(cfg, "portfolio_gate_score_threshold", 1.5) or 0.0),
        "hold_score_threshold": getattr(cfg, "portfolio_gate_hold_score_threshold", None),
        "hold_buffer_k": int(getattr(cfg, "portfolio_gate_hold_buffer_k", 0) or 0),
        "stop_mode": str(getattr(cfg, "portfolio_gate_stop_mode", "stateful") or "stateful"),
        "rebalance_hours": int(getattr(cfg, "portfolio_gate_rebalance_hours", 8) or 8),
        "rebalance_minutes": (
            int(getattr(cfg, "portfolio_gate_rebalance_minutes", 0))
            if int(getattr(cfg, "portfolio_gate_rebalance_minutes", 0) or 0) > 0
            else None
        ),
        "risk_per_trade": float(getattr(cfg, "portfolio_gate_risk_per_trade", 0.08) or 0.08),
        "leverage_cap": float(getattr(cfg, "portfolio_gate_leverage_cap", 5.0) or 5.0),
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
    if reason in {"corr_gate", "signature_quota", "duplicate", "already_evaluated", "duplicate_ast"}:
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

"""Candidate promotion and agent prompt rendering.

Split out of the former strategy_loop.py; the strategy_loop package re-exports every name here.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping
from agent_market import paths as repo_paths
from .config import (
    CANDIDATE_FREQTRADE_STRATEGY, CANDIDATE_RANK_PROFILE, ENUM_LIMITS, FIXED_FREQTRADE_STRATEGY,
    PROMOTE_FINAL, PROMOTE_NONE, RANK_PROFILE_KEYS, StrategyLoopConfig, VALIDATION_SINGLE,
    VERIFICATION_PASSED, _as_repo_meta, load_json, write_json,
)
from .artifacts import (
    _artifact_ref,
)
from .scoring import (
    _is_full_holdout, _lean_gate_active, _lean_gate_passed, _lean_gate_status, _safe_relative_path,
)


def promote_candidate(
    candidate: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    config: StrategyLoopConfig,
    *,
    iter_dir: Path,
    final: bool = False,
) -> dict[str, Any]:
    promoted = False
    artifacts: dict[str, str] = {}
    artifact_refs: dict[str, Any] = {}
    reason = str(evaluation.get("promotion_reason") or "")
    if not config.promote or config.promote_policy == PROMOTE_NONE:
        reason = "promotion disabled"
    elif not bool(evaluation.get("constraints_ok")):
        reason = str(evaluation.get("promotion_reason") or "constraints failed")
    elif config.validation_protocol != VALIDATION_SINGLE and not bool(evaluation.get("blind_final")):
        reason = f"{config.validation_protocol} promotion requires final blind evaluation"
    elif str(evaluation.get("verification_status") or VERIFICATION_PASSED).lower() != VERIFICATION_PASSED:
        reason = f"verification_status={evaluation.get('verification_status')} blocks promotion"
    elif evaluation.get("promotion_eligible") is False and _lean_gate_active(config) and not _lean_gate_passed(evaluation):
        status = _lean_gate_status(evaluation) or "missing"
        reason = f"lean_gate_status={status} blocks promotion"
    elif evaluation.get("promotion_eligible") is False:
        reason = "promotion_eligible=false"
    elif not _is_full_holdout(config):
        reason = f"not full holdout ({config.start} to {config.end}); formal promotion skipped"
    elif config.promote_policy == PROMOTE_FINAL and not final:
        reason = "promotion deferred until run completion by promote_policy=final"
    elif _lean_gate_active(config) and not _lean_gate_passed(evaluation):
        status = _lean_gate_status(evaluation) or "missing"
        reason = f"lean_gate_status={status} blocks promotion"
    elif config.validation_protocol != VALIDATION_SINGLE and not (
        config.benchmark_suite
        and isinstance(evaluation.get("benchmark"), Mapping)
        and evaluation["benchmark"].get("passed") is True
        and load_json(iter_dir / "benchmark_verdict.json", {}) == evaluation["benchmark"]
    ):
        from agent_market.strategy_miner._benchmark import benchmark_unavailable

        verdict = evaluation.get("benchmark")
        if not isinstance(verdict, Mapping) or verdict.get("passed") is True:
            verdict = benchmark_unavailable(config.benchmark_suite, "formal promotion requires executed frozen benchmark evidence")
            write_json(iter_dir / "benchmark_verdict.json", verdict)
        reason = f"benchmark_status={verdict.get('status', 'insufficient_evidence')} blocks promotion"
    else:
        ctype = str(candidate.get("candidate_type"))
        if ctype == CANDIDATE_RANK_PROFILE:
            out = repo_paths.artifacts_root() / "rank_portfolio" / config.tag / "optimized_profile.json"
            try:
                iteration = int(evaluation.get("iteration") or iter_dir.name.rsplit("_", 1)[-1])
            except Exception:
                iteration = 0
            payload = {
                "version": "factor-strategy-loop-optimized-profile-v1",
                "created_at": time.time(),
                "run_id": config.run_id,
                "iteration": iteration,
                "promotion_policy": config.promote_policy,
                "final_promotion": bool(final),
                "candidate": dict(candidate),
                "evaluation": dict(evaluation),
                "rank_profile": dict(candidate.get("rank_profile") or {}),
            }
            write_json(out, payload)
            artifacts["optimized_profile"] = _as_repo_meta(out)
            artifact_refs["optimized_profile"] = _artifact_ref(out)
            promoted = True
            reason = "rank profile passed full holdout and was written as optimized_profile.json"
        elif ctype == CANDIDATE_FREQTRADE_STRATEGY:
            strategy_raw = candidate.get("strategy_path") or "strategy.py"
            src = _safe_relative_path(iter_dir, strategy_raw)
            strategies_dir = repo_paths.user_data_root() / "strategies"
            strategies_dir.mkdir(parents=True, exist_ok=True)
            base = src.name
            dst = strategies_dir / base
            if dst.exists():
                dst = strategies_dir / f"{src.stem}_{config.run_id}_{iter_dir.name}{src.suffix}"
            shutil.copy2(src, dst)
            artifacts["strategy"] = _as_repo_meta(dst)
            artifact_refs["strategy"] = _artifact_ref(dst)
            promoted = True
            reason = "strategy passed full holdout and was copied to user_data/strategies"

    result = {"promoted": promoted, "artifacts": artifacts, "reason": reason}
    if artifact_refs:
        result["artifact_refs"] = artifact_refs
    return result


def render_agent_prompt(context_path: Path, *, candidate_type: str = "auto") -> str:
    forced = str(candidate_type or "auto").strip().lower()
    baseline_example: dict[str, Any] = {
        "top_k": 2,
        "gross_cap": 2.0,
        "net_cap": 2.0,
        "single_pair_cap": 2.0,
        "side_mode": "short",
        "min_abs_score_z": 1.51,
        "rebalance_hours": 6,
        "risk_per_trade": 0.01785,
        "leverage_cap": 5.0,
        "edge_mode": "rolling_ic",
        "candidate_state": "artifacts/factor_lab/mining/gpt54_purealpha_v2_full1000_fix1/state_0149.json",
        "recompute_corr": False,
        "short_max_mom_24h": 0.038,
        "short_max_mom_72h": 0.10,
        "max_entry_atr_pct": 0.05,
    }
    try:
        context_payload = load_json(context_path, {})
        optimized = context_payload.get("optimized_baseline") if isinstance(context_payload, Mapping) else {}
        profile = optimized.get("rank_profile") if isinstance(optimized, Mapping) and isinstance(optimized.get("rank_profile"), Mapping) else {}
        if profile:
            baseline_example = {
                key: profile[key]
                for key in sorted(profile)
                if key in RANK_PROFILE_KEYS
            }
        # When no optimized baseline exists, resolve candidate_state to an
        # available file so the LLM doesn't copy a non-existent hardcoded path.
        if not profile:
            hardcoded = baseline_example.get("candidate_state", "")
            hardcoded_path = repo_paths.REPO_ROOT / hardcoded if hardcoded else None
            if hardcoded_path is None or not hardcoded_path.exists():
                factor_source = context_payload.get("factor_source", "") if isinstance(context_payload, Mapping) else ""
                if factor_source:
                    src_path = repo_paths.REPO_ROOT / factor_source
                    if src_path.exists():
                        baseline_example = dict(baseline_example)
                        baseline_example["candidate_state"] = factor_source
                else:
                    # Find any available candidate_state.json under artifacts/factor_lab
                    lab_root = repo_paths.artifacts_root() / "factor_lab"
                    found = sorted(lab_root.rglob("candidate_state.json")) if lab_root.exists() else []
                    if found:
                        rel = found[0].relative_to(repo_paths.REPO_ROOT)
                        baseline_example = dict(baseline_example)
                        baseline_example["candidate_state"] = str(rel)
    except Exception:
        pass
    schema_example = {
        "candidate_type": "rank_profile",
        "name": "short_descriptive_name",
        "description": "what changed and why",
        "metadata": {
            "search_mode": "local_exploit",
            "parent_anchor": "optimized_baseline",
            "hypothesis_family": "risk_filter_ablation",
            "expected_tradeoff": "lower turnover and drawdown at the cost of fewer trades",
        },
        "rank_profile": baseline_example,
    }
    if forced == "auto":
        type_instruction = (
            "Default to a `rank_profile` candidate. Choose `freqtrade_strategy` only if the controller "
            "explicitly asks for execution-layer code validation."
        )
    elif forced == CANDIDATE_RANK_PROFILE:
        type_instruction = (
            "You must create a `rank_profile` candidate. Do not write `strategy.py`; the controller "
            f"validates execution with the fixed `{FIXED_FREQTRADE_STRATEGY}` loader after research backtests pass."
        )
    else:
        type_instruction = f"You must create a `{forced}` candidate. Do not choose any other candidate_type."
    return f"""You are modifying one candidate inside an isolated factor-strategy-loop workspace.

Read `context/prepare.json` first. Use these sections before proposing changes:

**LEAN P&L is the primary signal. Always read these LEAN sections FIRST:**
- `previous_iteration["lean_analysis.md"]`: LLM-generated analysis of the previous LEAN backtest —
  headline P&L, monthly stability, drawdown episodes, pair contributions, and rank vs LEAN divergence.
  This is the most important context for your next candidate.
- `previous_iteration["lean_analysis.json"]`: structured LEAN time-period metrics — monthly_returns,
  drawdown_episodes (top-3), pair_contribution (per-symbol P&L and herfindahl index), regime_segments.
- `loop_memory.lean_metrics_history`: last 8 iterations' LEAN scores, worst/best month, deepest
  drawdown, and consecutive-loss-month count. Identify patterns before proposing changes.
- `loop_memory.best_lean_candidate`: the iteration with the highest LEAN score so far.
- `previous_iteration["evaluation.json"].score_components.lean_score`: LEAN's contribution to the blended score.
- `previous_iteration["evaluation.json"].score_components.blended_score`: final score (0.7 LEAN + 0.3 rank).

**Score formula (DO NOT optimize for rank alone):**
The score is a weighted blend: `0.7 × lean_score + 0.3 × rank_score`.
LEAN score bonuses/penalties: monthly win rate ≥60% → +500; consecutive loss months ≥3 → -500;
worst monthly return < -20% → -300; pair concentration (herfindahl) > 0.5 → -200;
top-3 drawdown total depth > 50% → -500. Focus on monthly stability and balanced pair exposure.

**Then read these for search discipline:**
- `objective`: hard gates and target metric.
- `optimized_baseline`: expected reference, frozen candidate state,
  no-correlation-recompute setting, and the filters that must be preserved unless you are ablating one.
- `baseline_search_policy`: how close to the optimized baseline this iteration should stay.
- `loop_memory.best_candidate`: current best result to beat.
- `loop_memory.best_research_result` and `loop_memory.best_freqtrade_result`: best saved metrics by stage.
- `loop_memory.pareto_memory`: best composite, Freqtrade profit, Freqtrade profit/drawdown, and research profit/drawdown anchors.
- `loop_memory.stagnation`: whether local search has switched into structured exploration.
- `loop_memory.gate_repair_hints`: search-window near misses and targeted repairs for trade-count/PDD gates.
- `loop_memory.validation_gate_repair_hints`: search-pass candidates that failed validation/out-of-time gates.
- `loop_memory.recent_score_history`: recent attempts, metrics, and violations.
- `loop_memory.previous_failure`: exact validation/runtime failure to fix first.
- `loop_memory.avoid_repeating_rank_profiles`: parameter sets that should not be repeated.
- `loop_memory.avoid_repeating_rank_profile_signatures`: full-run quantized signatures already tried.
- `loop_memory.negative_feedback`: parameter choices that recently lost money or failed gates.
- `previous_iteration`: full previous candidate, evaluation, backtest, analysis, and error details.

Write only these files in the current workspace root:
- `candidate.json`
- `strategy.py` only when `candidate_type` is explicitly `freqtrade_strategy`
- `analysis.md`

{type_instruction}

Do not write outside this workspace. Do not edit repository files. Do not run long backtests.
Do not use future data, do not tune from blind holdout results, and do not weaken risk controls just to increase headline return.

Search discipline:
- On iteration 1, reproduce `optimized_baseline.rank_profile` exactly before proposing new ablations.
- After the baseline is reproduced, change only one factor/risk/filter setting at a time near that baseline.
- If `loop_memory.stagnation.exploration_mode` is `structured`, leave tiny local tweaks behind and test one
  deliberate structural ablation such as a factor-state, side/filter, or regime/risk-control change.
- Always set `metadata.search_mode` to `local_exploit` or `structured_explore`, `metadata.parent_anchor`
  to the anchor you changed, `metadata.hypothesis_family` to the idea family, and
  `metadata.expected_tradeoff` to the risk/return tradeoff you expect.
- In structured exploration, `metadata.search_mode` must be `structured_explore` and at least one
  structural rank dimension must change: factor state, pair universe/exclusions, side mode, rebalance
  cadence, edge/regime mode, top_k, gross/net/single cap, or another core risk structure.
- Preserve `candidate_state`, `recompute_corr=false`, `short_max_mom_24h`, `short_max_mom_72h`,
  and `max_entry_atr_pct` unless your `analysis.md` clearly labels that one-field ablation.
- Copy `candidate_state` as the exact path shown in `optimized_baseline` or the schema example; never
  shorten it to only a filename such as `state_0149.json`.
- If `previous_failure` exists, fix that contract failure first and mention the fix in `analysis.md`.
- Treat the blind holdout as final promotion evidence only. Do not infer parameter changes from blind
  failures; use search and validation diagnostics for candidate generation.
- If `validation_gate_repair_hints` has search-pass validation failures, repair validation first with
  regime, market-momentum, ATR, breadth, or z-threshold controls before adding more search-only tweaks.
- If recent valid candidates are unprofitable, make one to three targeted changes; do not randomly rewrite
  every knob at once.
- Do not repeat any rank profile listed in `avoid_repeating_rank_profiles`.
- Do not repeat any profile whose quantized signature is in `avoid_repeating_rank_profile_signatures`.
  The controller rounds `risk_per_trade` to 1e-5 and momentum/ATR/z thresholds to 1e-3 before deduping,
  so ultra-precise parameter nudges will be rejected as near-duplicates.
- Prefer changes that reduce negative expectancy, turnover, kill-mode exposure, or signal alignment errors
  before increasing leverage or widening risk.
- In composite scoring, research is the Stage A risk gate and fixed Freqtrade metrics are the primary
  ranking target. The hard goal is to improve fixed Freqtrade profit/drawdown while preserving research
  and Freqtrade `min_trades`, zero research liquidations, and max drawdown limits.
- **LEAN-guided changes**: if `lean_analysis.md` shows consecutive loss months, reduce leverage or tighten
  entry filters. If it shows high pair concentration (herfindahl > 0.5), expand top_k or diversify
  universe. If rank vs LEAN divergence is high, reduce rank-only signals that don't hold in execution.
  If the worst monthly return < -20%, add ATR/momentum filters to reduce tail exposure.

Candidate schema:
```json
{json.dumps(schema_example, indent=2, sort_keys=True)}
```

Allowed rank-profile enum values:
```json
{json.dumps({key: sorted(values) for key, values in ENUM_LIMITS.items() if key in RANK_PROFILE_KEYS}, indent=2, sort_keys=True)}
```

For a Freqtrade candidate, use `"candidate_type": "freqtrade_strategy"` and write
`strategy.py`. The strategy must inherit `freqtrade.strategy.IStrategy` and read
pre-generated rank signal files; do not reinvent cross-coin ranking inside Freqtrade.
It must support `RP_SIGNAL_DIR` and/or `RP_TAG` for signal discovery, must handle
Freqtrade futures pair names such as `ETH/USDT:USDT`, and must not hard-code
absolute repository paths. Prefer the signal-loading conventions from
`user_data/strategies/ELRankPortfolioLeverageStrategy.py` if you need a reference.
The strategy source must explicitly consume the exported rank columns
`rp_target_weight` and `rp_side`; use `rp_target_weight` for stake/position sizing
and `rp_side` for long/short/flat direction decisions.
It will be rejected unless `strategy.py` contains these exact implementation hooks:
- `pd.read_feather` or `.read_feather(` for loading exported signals.
- `rp_target_weight` used in stake/position sizing logic, not only listed in metadata.
- `rp_side` used in entry/exit direction logic.
- `RP_SIGNAL_DIR` or `RP_TAG` for signal discovery.
- pair normalization for futures names like `ETH/USDT:USDT`.
Its `rank_profile` must be either omitted or use only the same allowed numeric/risk
keys shown above, for example `top_k`, `gross_cap`, `net_cap`, `single_pair_cap`,
`side_mode`, `min_abs_score_z`, `rebalance_hours`, `risk_per_trade`, `leverage_cap`,
and `edge_mode`. Do not put signal-column mappings, version fields, or arbitrary
metadata inside `rank_profile`; use `metadata` for free-form notes.

Before finishing:
- Run only fast local checks if needed, such as `python3 -m py_compile strategy.py`.
- Re-open your own `candidate.json` and ensure it is valid JSON with no unsupported rank keys.
- If and only if you were forced to write `strategy.py`, re-open it and confirm the required hooks above are present.
- In `analysis.md`, list the previous best score/metrics, what changed, and why the change should
  improve the next evaluation.

The controller will validate schema, export rank signals, run backtests, score risk, and
handle promotion. Your job is to create the next candidate and concise reasoning.

Context path: {context_path.as_posix()}
"""


def _truncate_text(value: Any, *, limit: int = 1000) -> str:
    text = str(value or "")
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + " ...[truncated]"


def _failure_message(phase: str, exc: Exception) -> str:
    if isinstance(exc, subprocess.TimeoutExpired):
        return f"{phase}: TimeoutExpired after {exc.timeout}s"
    text = _truncate_text(str(exc), limit=500)
    return f"{phase}: {exc.__class__.__name__}: {text}"

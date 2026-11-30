"""factor_lab CLI subparsers from rank-export through shadow-step/shadow-reconcile (rank portfolio, LEAN, strategy loop, rank-sweep, rl, combo, deploy, hub, shadow)."""
from __future__ import annotations

import os

from .commands_data import (
    cmd_deploy,
    cmd_rl,
    cmd_combo,
    cmd_hub,
)
from .commands_mining import (
    cmd_rank_export,
    cmd_rank_backtest,
    cmd_lean_export,
    cmd_lean_backtest,
    cmd_lean_compare,
    cmd_rank_sweep,
    cmd_factor_pnl,
)
from .commands_strategy import (
    cmd_strategy_loop,
    cmd_strategy_loop_eval,
    cmd_strategy_loop_replay,
    cmd_strategy_loop_doctor,
)
from .commands_shadow import add_shadow_parsers
from .common import FUTURES_VENUE_CHOICES, DATA_VENUE_CHOICES, _default_lean_bin


def add_strategy_parsers(sub):
    # rank portfolio — cross-pair rank ensemble + dynamic leverage
    rx = sub.add_parser("rank-export", help="export rank-portfolio factors and per-pair feather signals")
    rx.add_argument("--tag", default="gpt54_purealpha_v2_full1000_fix1")
    rx.add_argument("--n", type=int, default=50)
    rx.add_argument("--risk-profile", default="aggressive", choices=["aggressive"])
    rx.add_argument("--venue", default="okx", choices=FUTURES_VENUE_CHOICES)
    rx.add_argument("--timeframe", default="1h", choices=["1m", "5m", "15m", "1h", "4h"])
    rx.add_argument("--data-venue", default="auto", choices=DATA_VENUE_CHOICES,
                    help="feature panel venue; auto inherits lane defaults")
    rx.add_argument("--pairs", default=None,
                    help="pair universe: default, auto/all, or comma-separated pairs; default inherits mining tag config")
    rx.add_argument("--top-k", type=int, default=None)
    rx.add_argument("--gross-cap", type=float, default=None)
    rx.add_argument("--net-cap", type=float, default=None)
    rx.add_argument("--single-pair-cap", type=float, default=None)
    rx.add_argument("--side-mode", default=None, choices=["both", "long", "short"])
    rx.add_argument("--score-threshold", type=float, default=None,
                    help="minimum abs(rp_score_z) required for new entries")
    rx.add_argument("--hold-score-threshold", type=float, default=None,
                    help="minimum aligned rp_sort_score_z required to retain an already-held pair")
    rx.add_argument("--hold-buffer-k", type=int, default=None,
                    help="extra rank slots beyond --top-k within which already-held pairs stay retained")
    rx.add_argument("--stop-mode", default=None, choices=["stateful", "none"],
                    help="intra-bar stop handling: stateful (exit to 0 until next rebalance) or none (FMZ rebalance-only)")
    rx.add_argument("--rebalance-hours", type=int, default=None)
    rx.add_argument("--rebalance-minutes", type=int, default=None,
                    help="rebalance cadence in wall-clock minutes; overrides --rebalance-hours")
    rx.add_argument("--risk-per-trade", type=float, default=None)
    rx.add_argument("--leverage-cap", type=float, default=None)
    rx.add_argument("--edge-mode", default=None, choices=["off", "rolling_ic"],
                    help="causal score-direction adapter; rolling_ic uses past cross-sectional IC only")
    rx.add_argument("--edge-lookback-hours", type=int, default=None)
    rx.add_argument("--edge-min-periods", type=int, default=None)
    rx.add_argument("--edge-deadband", type=float, default=None)
    rx.add_argument("--pair-edge-deadband", type=float, default=None,
                    help="per-pair rolling IC deadband for leverage alignment in rolling_ic mode")
    rx.add_argument("--pair-edge-strong-ic", type=float, default=None,
                    help="per-pair IC threshold to permit leverage above 3x")
    rx.add_argument("--pair-edge-very-strong-ic", type=float, default=None,
                    help="per-pair IC threshold to permit leverage above 5x")
    rx.add_argument("--pair-edge-weak-cap", type=float, default=None,
                    help="max leverage when per-pair IC is weak or misaligned")
    rx.add_argument("--pair-edge-min-entry-ic", type=float, default=None,
                    help="minimum aligned per-pair rolling IC required for new entries")
    rx.add_argument("--pair-edge-min-hold-ic", type=float, default=None,
                    help="minimum aligned per-pair rolling IC required to keep held positions")
    rx.add_argument("--pair-edge-leverage", dest="pair_edge_leverage", action="store_true",
                    help="enable per-pair rolling-IC dynamic leverage gating")
    rx.add_argument("--no-pair-edge-leverage", dest="pair_edge_leverage", action="store_false",
                    help="disable per-pair rolling-IC dynamic leverage gating")
    rx.add_argument("--regime-mode", default=None, choices=["off", "hq"],
                    help="date-level regime gate; hq blocks entries outside high-quality windows")
    rx.add_argument("--regime-min-edge-ic", type=float, default=None,
                    help="minimum abs(global rolling rank IC) to allow entries in hq mode")
    rx.add_argument("--regime-min-pair-edge-ic", type=float, default=None,
                    help="minimum abs(pair rolling IC) for aligned pairs in hq mode")
    rx.add_argument("--regime-min-pair-count", type=int, default=None,
                    help="minimum count of pair-edge aligned pairs to allow entries in hq mode")
    rx.add_argument("--regime-short-max-market-mom-24h", type=float, default=None,
                    help="hq mode: block short entries when market 24h momentum exceeds this cap")
    rx.add_argument("--regime-short-max-market-mom-72h", type=float, default=None,
                    help="hq mode: block short entries when market 72h momentum exceeds this cap")
    rx.add_argument("--regime-max-market-atr-pct", type=float, default=None,
                    help="hq mode: block entries when market ATR percent exceeds this cap")
    rx.add_argument("--short-max-mom-24h", type=float, default=None)
    rx.add_argument("--short-max-mom-72h", type=float, default=None)
    rx.add_argument("--long-min-mom-24h", type=float, default=None)
    rx.add_argument("--max-entry-atr-pct", type=float, default=None)
    rx.add_argument("--short-max-market-mom-24h", type=float, default=None)
    rx.add_argument("--short-max-market-mom-72h", type=float, default=None)
    rx.add_argument("--short-max-market-ma-gap", type=float, default=None)
    rx.add_argument("--short-exit-mom-24h", type=float, default=None)
    rx.add_argument("--short-exit-mom-72h", type=float, default=None)
    rx.add_argument("--short-exit-market-mom-24h", type=float, default=None)
    rx.add_argument("--short-exit-market-ma-gap", type=float, default=None)
    rx.add_argument("--exclude-pairs", default=None,
                    help="comma-separated normalized pairs to block, e.g. SOL/USDT,BTC/USDT")
    rx.add_argument("--candidate-state", default=None,
                    help="freeze factor candidates to a specific mining state JSON instead of latest checkpoint")
    rx.add_argument("--start", default=None, help="optional signal start YYYY-MM-DD")
    rx.add_argument("--end", default=None, help="optional signal end YYYY-MM-DD")
    rx.add_argument("--no-corr-recompute", action="store_true",
                    help="skip rank-series recomputation for fast diagnostics")
    rx.set_defaults(pair_edge_leverage=None)
    rx.set_defaults(func=cmd_rank_export)

    rb = sub.add_parser("rank-backtest", help="research backtest for rank-portfolio futures signals")
    rb.add_argument("--tag", default="gpt54_purealpha_v2_full1000_fix1")
    rb.add_argument("--venue", default="okx", choices=FUTURES_VENUE_CHOICES)
    rb.add_argument("--timeframe", default="1h", choices=["1m", "5m", "15m", "1h", "4h"])
    rb.add_argument("--data-venue", default="auto", choices=DATA_VENUE_CHOICES,
                    help="feature panel venue; auto inherits lane defaults")
    rb.add_argument("--pairs", default=None,
                    help="pair universe: default, auto/all, or comma-separated pairs; default inherits mining tag config")
    rb.add_argument("--top-k", type=int, default=2)
    rb.add_argument("--gross-cap", type=float, default=2.0)
    rb.add_argument("--net-cap", type=float, default=2.0)
    rb.add_argument("--single-pair-cap", type=float, default=2.0)
    rb.add_argument("--risk-profile", default="aggressive", choices=["aggressive"])
    rb.add_argument("--n", type=int, default=50)
    rb.add_argument("--start", default="2025-12-01")
    rb.add_argument("--end", default="2026-04-12")
    rb.add_argument("--side-mode", default="short", choices=["both", "long", "short"])
    rb.add_argument("--score-threshold", type=float, default=1.5,
                    help="minimum abs(rp_score_z) required for new entries")
    rb.add_argument("--hold-score-threshold", type=float, default=None,
                    help="minimum aligned rp_sort_score_z required to retain an already-held pair")
    rb.add_argument("--hold-buffer-k", type=int, default=None,
                    help="extra rank slots beyond --top-k within which already-held pairs stay retained")
    rb.add_argument("--stop-mode", default=None, choices=["stateful", "none"],
                    help="intra-bar stop handling: stateful (exit to 0 until next rebalance) or none (FMZ rebalance-only)")
    rb.add_argument("--rebalance-hours", type=int, default=8)
    rb.add_argument("--rebalance-minutes", type=int, default=None,
                    help="rebalance cadence in wall-clock minutes; overrides --rebalance-hours")
    rb.add_argument("--risk-per-trade", type=float, default=0.08)
    rb.add_argument("--leverage-cap", type=float, default=5.0)
    rb.add_argument("--edge-mode", default="rolling_ic", choices=["off", "rolling_ic"],
                    help="causal score-direction adapter; rolling_ic uses past cross-sectional IC only")
    rb.add_argument("--edge-lookback-hours", type=int, default=336)
    rb.add_argument("--edge-min-periods", type=int, default=168)
    rb.add_argument("--edge-deadband", type=float, default=0.005)
    rb.add_argument("--pair-edge-deadband", type=float, default=None,
                    help="per-pair rolling IC deadband for leverage alignment in rolling_ic mode")
    rb.add_argument("--pair-edge-strong-ic", type=float, default=None,
                    help="per-pair IC threshold to permit leverage above 3x")
    rb.add_argument("--pair-edge-very-strong-ic", type=float, default=None,
                    help="per-pair IC threshold to permit leverage above 5x")
    rb.add_argument("--pair-edge-weak-cap", type=float, default=None,
                    help="max leverage when per-pair IC is weak or misaligned")
    rb.add_argument("--pair-edge-min-entry-ic", type=float, default=None,
                    help="minimum aligned per-pair rolling IC required for new entries")
    rb.add_argument("--pair-edge-min-hold-ic", type=float, default=None,
                    help="minimum aligned per-pair rolling IC required to keep held positions")
    rb.add_argument("--pair-edge-leverage", dest="pair_edge_leverage", action="store_true",
                    help="enable per-pair rolling-IC dynamic leverage gating")
    rb.add_argument("--no-pair-edge-leverage", dest="pair_edge_leverage", action="store_false",
                    help="disable per-pair rolling-IC dynamic leverage gating")
    rb.add_argument("--regime-mode", default=None, choices=["off", "hq"],
                    help="date-level regime gate; hq blocks entries outside high-quality windows")
    rb.add_argument("--regime-min-edge-ic", type=float, default=None,
                    help="minimum abs(global rolling rank IC) to allow entries in hq mode")
    rb.add_argument("--regime-min-pair-edge-ic", type=float, default=None,
                    help="minimum abs(pair rolling IC) for aligned pairs in hq mode")
    rb.add_argument("--regime-min-pair-count", type=int, default=None,
                    help="minimum count of pair-edge aligned pairs to allow entries in hq mode")
    rb.add_argument("--regime-short-max-market-mom-24h", type=float, default=None,
                    help="hq mode: block short entries when market 24h momentum exceeds this cap")
    rb.add_argument("--regime-short-max-market-mom-72h", type=float, default=None,
                    help="hq mode: block short entries when market 72h momentum exceeds this cap")
    rb.add_argument("--regime-max-market-atr-pct", type=float, default=None,
                    help="hq mode: block entries when market ATR percent exceeds this cap")
    rb.add_argument("--short-max-mom-24h", type=float, default=None)
    rb.add_argument("--short-max-mom-72h", type=float, default=None)
    rb.add_argument("--long-min-mom-24h", type=float, default=None)
    rb.add_argument("--max-entry-atr-pct", type=float, default=None)
    rb.add_argument("--short-max-market-mom-24h", type=float, default=None)
    rb.add_argument("--short-max-market-mom-72h", type=float, default=None)
    rb.add_argument("--short-max-market-ma-gap", type=float, default=None)
    rb.add_argument("--short-exit-mom-24h", type=float, default=None)
    rb.add_argument("--short-exit-mom-72h", type=float, default=None)
    rb.add_argument("--short-exit-market-mom-24h", type=float, default=None)
    rb.add_argument("--short-exit-market-ma-gap", type=float, default=None)
    rb.add_argument("--exclude-pairs", default=None,
                    help="comma-separated normalized pairs to block, e.g. SOL/USDT,BTC/USDT")
    rb.add_argument("--candidate-state", default=None,
                    help="freeze factor candidates to a specific mining state JSON instead of latest checkpoint")
    rb.add_argument("--no-corr-recompute", action="store_true",
                    help="skip rank-series recomputation for fast diagnostics")
    rb.set_defaults(pair_edge_leverage=None)
    rb.set_defaults(func=cmd_rank_backtest)

    fp = sub.add_parser("factor-pnl", help="dollar P&L bill of a factor portfolio: fees, funding, standalone and "
                                          "leave-one-out contribution per factor")
    fp.add_argument("--tag", default="gpt54_purealpha_v2_full1000_fix1")
    fp.add_argument("--expressions-file", default=None, help="freqai_expressions_<tag>.json (or any 'expressions' JSON)")
    fp.add_argument("--candidate-state", default=None, help="mining checkpoint / holdout_candidates.json")
    fp.add_argument("--capital-usd", type=float, default=10000.0)
    fp.add_argument("--min-notional-usd", type=float, default=10.0,
                    help="orders below this notional are skipped; 0 disables the rule")
    fp.add_argument("--venue", default="okx", choices=FUTURES_VENUE_CHOICES)
    fp.add_argument("--timeframe", default="1h", choices=["1m", "5m", "15m", "1h", "4h", "1d"])
    fp.add_argument("--data-venue", default="auto", choices=DATA_VENUE_CHOICES,
                    help="feature panel venue; auto inherits lane defaults")
    fp.add_argument("--pairs", default=None,
                    help="pair universe: default, auto/all, or comma-separated pairs; default inherits mining tag config")
    fp.add_argument("--n", type=int, default=30, help="first N factors of the file, in file order (no selection gates)")
    fp.add_argument("--risk-profile", default="aggressive", choices=["aggressive"])
    fp.add_argument("--start", default="2025-12-01")
    fp.add_argument("--end", default="2026-04-12")
    fp.add_argument("--top-k", type=int, default=None)
    fp.add_argument("--gross-cap", type=float, default=None)
    fp.add_argument("--net-cap", type=float, default=None)
    fp.add_argument("--single-pair-cap", type=float, default=None)
    fp.add_argument("--side-mode", default=None, choices=["both", "long", "short"])
    fp.add_argument("--score-threshold", type=float, default=None)
    fp.add_argument("--hold-score-threshold", type=float, default=None)
    fp.add_argument("--hold-buffer-k", type=int, default=None)
    fp.add_argument("--stop-mode", default=None, choices=["stateful", "none"])
    fp.add_argument("--rebalance-hours", type=int, default=None)
    fp.add_argument("--rebalance-minutes", type=int, default=None)
    fp.add_argument("--leverage-cap", type=float, default=None)
    fp.add_argument("--fee-rate", type=float, default=None, help="per-side fee rate; default RiskConfig 0.0004")
    fp.add_argument("--slippage", type=float, default=None, help="per-side slippage rate; default RiskConfig 0.0003")
    fp.add_argument("--out-dir", default=None, help="default artifacts/factor_lab/factor_pnl/<tag>")
    fp.set_defaults(func=cmd_factor_pnl)

    le = sub.add_parser("lean-export", help="export a local LEAN validation project from rank signals")
    le.add_argument("--rank-artifact", required=True,
                    help="rank_export.json or backtest.json produced by rank-export/rank-backtest")
    le.add_argument("--output", required=True,
                    help="output LEAN project directory, e.g. artifacts/lean/<run_id>")
    le.add_argument("--timeframe", default=None, choices=["1m", "5m", "15m", "1h", "4h"],
                    help="optional guard; must match the artifact timeframe")
    le.add_argument("--data-root", default=None,
                    help="override futures feather root for the artifact venue")
    le.set_defaults(func=cmd_lean_export)

    lb = sub.add_parser("lean-backtest", help="run local LEAN backtest for an exported bridge project")
    lb.add_argument("--lean-project", required=True,
                    help="exported LEAN project directory")
    lb.add_argument("--lean-bin", default=_default_lean_bin(),
                    help="LEAN CLI binary/path (default: lean)")
    lb.add_argument("--timeout", type=int, default=None,
                    help="optional subprocess timeout in seconds")
    lb.set_defaults(func=cmd_lean_backtest)

    lc = sub.add_parser("lean-compare", help="compare rank research metrics with a LEAN result JSON")
    lc.add_argument("--rank-artifact", required=True,
                    help="rank_export.json or backtest.json used for the LEAN export")
    lc.add_argument("--lean-result", required=True,
                    help="LEAN result JSON or exported LEAN project directory")
    lc.add_argument("--output", default=None,
                    help="comparison JSON path (default: <lean-project>/comparison.json when discoverable)")
    lc.add_argument("--timeframe", default=None, choices=["1m", "5m", "15m", "1h", "4h"],
                    help="optional guard; must match the artifact timeframe")
    lc.set_defaults(func=cmd_lean_compare)

    sl = sub.add_parser("strategy-loop", help="agentic rank/factor strategy loop with checkpoint/resume")
    sl.add_argument("--tag", default="gpt54_purealpha_v2_full1000_fix1")
    sl.add_argument("--venue", default="okx", choices=FUTURES_VENUE_CHOICES)
    sl.add_argument("--timeframe", default="1h", choices=["1m", "5m", "15m", "1h", "4h"])
    sl.add_argument("--lane", default="auto", choices=["auto", "1h", "4h", "15m_intraday", "5m_micro", "1m_micro"])
    sl.add_argument("--data-venue", default="auto", choices=DATA_VENUE_CHOICES)
    sl.add_argument("--agent", default="hermes", choices=["hermes", "openai", "opencode"],
                    help="candidate-generation agent; openai uses direct OpenAI-compatible chat, OpenCode is legacy")
    sl.add_argument("--model", default=(os.environ.get("HERMES_MODEL") or os.environ.get("LLM_MODEL") or os.environ.get("OPENAI_MODEL") or os.environ.get("OPENCODE_MODEL") or ""))
    sl.add_argument("--risk-profile", default="aggressive", choices=["aggressive"])
    sl.add_argument("--max-iterations", type=int, default=30)
    sl.add_argument("--timerange", default="20251201-20260412",
                    help="holdout window as YYYYMMDD-YYYYMMDD")
    sl.add_argument("--run-id", default=None, help="existing run id for --resume, or explicit id for a new run")
    sl.add_argument("--resume", action="store_true", help="resume from checkpoint.json without repeating completed phases")
    sl.add_argument("--n", type=int, default=50, help="factor count for rank-profile candidates")
    sl.add_argument("--max-turns", type=int, default=30)
    sl.add_argument("--stale-timeout", type=float, default=180.0)
    sl.add_argument("--max-retries", type=int, default=2)
    sl.add_argument("--candidate-type", default="rank_profile",
                    choices=["auto", "rank_profile", "freqtrade_strategy"],
                    help="force the agent to generate rank params or a Freqtrade strategy")
    sl.add_argument("--opencode-mode", default="cli", choices=["server", "cli", "auto"],
                    help="legacy OpenCode only: server uses runner_fsm OpenCode server; cli uses direct `opencode run`; auto falls back to cli")
    sl.add_argument("--hermes-provider", default=os.environ.get("HERMES_PROVIDER", ""),
                    help="Hermes provider override, e.g. openai-codex/openrouter/nous; default lets Hermes auto-select")
    sl.add_argument("--hermes-toolsets", default=os.environ.get("HERMES_TOOLSETS", "terminal,file"),
                    help="comma-separated Hermes toolsets for candidate generation")
    sl.add_argument("--hermes-reasoning-effort", default=os.environ.get("HERMES_REASONING_EFFORT", ""),
                    choices=["", "none", "minimal", "low", "medium", "high", "xhigh"],
                    help="Hermes agent.reasoning_effort override for compatible models")
    sl.add_argument("--hermes-yolo", action="store_true",
                    help="pass --yolo to Hermes for fully non-interactive tool execution")
    sl.add_argument("--candidate-state", default=None,
                    help="freeze factor candidates to a specific mining state JSON instead of latest checkpoint")
    sl.add_argument("--no-corr-recompute", action="store_true",
                    help="skip rank-series recomputation; default inherits optimized_profile.json when available")
    sl.add_argument("--baseline-profile", default=None,
                    help="optimized_profile.json to use as the baseline/default rank profile")
    sl.add_argument("--formal", action="store_true",
                    help="private-fund-grade preset: two-stage eval, composite score, final promotion, triple holdout, at least Pareto verification, at least LEAN final gate")
    sl.add_argument("--eval-mode", default="two_stage", choices=["research", "two_stage", "freqtrade"],
                    help="research only, two-stage research->fixed Freqtrade validation, or force Freqtrade stage")
    sl.add_argument("--score-mode", default="composite", choices=["research", "freqtrade", "composite"],
                    help="promotion/leaderboard score source; composite uses research gates and Freqtrade ranking")
    sl.add_argument("--promote-policy", default="immediate", choices=["immediate", "final", "none"],
                    help="immediate writes global winners as they appear; final writes only the run-local best at completion")
    sl.add_argument("--validation-protocol", default="single", choices=["single", "triple_holdout", "walkforward"],
                    help="single preserves legacy behavior; triple_holdout separates search/validation/blind windows")
    sl.add_argument("--search-timerange", default="20251201-20260228",
                    help="triple_holdout search window as YYYYMMDD-YYYYMMDD")
    sl.add_argument("--validation-timerange", default="20260301-20260331",
                    help="triple_holdout validation leaderboard window as YYYYMMDD-YYYYMMDD")
    sl.add_argument("--blind-timerange", default="20260401-20260412",
                    help="triple_holdout final blind window as YYYYMMDD-YYYYMMDD")
    sl.add_argument("--verify-policy", default="none", choices=["pareto", "best", "all", "none"],
                    help="which candidates get lookahead/recursive verification; triple_holdout promotion requires passed gates")
    sl.add_argument("--pareto-size-per-axis", type=int, default=3,
                    help="number of deduped candidates retained per Pareto axis")
    sl.add_argument("--benchmark-suite", default="",
                    help="existing frozen benchmark manifest/directory; required for formal promotion")
    sl.add_argument("--lean-gate-mode", default="off", choices=["off", "final", "pareto", "all"],
                    help="run local LEAN validation as a promotion gate; enabled modes fail closed")
    sl.add_argument("--lean-bin", default=_default_lean_bin(),
                    help="LEAN CLI binary/path for --lean-gate-mode")
    sl.add_argument("--lean-timeout", type=int, default=None,
                    help="optional LEAN backtest timeout in seconds")
    sl.add_argument("--lean-required-status", default="ok",
                    help="required lean-compare status, or comma-separated statuses such as ok,partial")
    sl.add_argument("--lean-data-root", default=None,
                    help="override futures feather root for LEAN export")
    sl.add_argument("--score-lean-weight", type=float, default=0.7,
                    help="weight of LEAN score in blended score (0.0=rank-only, 1.0=lean-only, default 0.7)")
    sl.add_argument("--no-promote", action="store_true",
                    help="score candidates but do not write optimized_profile.json or strategy files")
    sl.set_defaults(func=cmd_strategy_loop)

    sle = sub.add_parser("strategy-loop-eval", help="validate/backtest/score one strategy-loop candidate")
    sle.add_argument("--candidate", required=True, help="path to candidate.json")
    sle.add_argument("--tag", default="gpt54_purealpha_v2_full1000_fix1")
    sle.add_argument("--venue", default="okx", choices=FUTURES_VENUE_CHOICES)
    sle.add_argument("--timeframe", default="1h", choices=["1m", "5m", "15m", "1h", "4h"])
    sle.add_argument("--lane", default="auto", choices=["auto", "1h", "4h", "15m_intraday", "5m_micro", "1m_micro"])
    sle.add_argument("--data-venue", default="auto", choices=DATA_VENUE_CHOICES)
    sle.add_argument("--risk-profile", default="aggressive", choices=["aggressive"])
    sle.add_argument("--timerange", default="20251201-20260412",
                     help="holdout window as YYYYMMDD-YYYYMMDD")
    sle.add_argument("--n", type=int, default=50, help="factor count for rank-profile candidates")
    sle.add_argument("--run-id", default=None)
    sle.add_argument("--candidate-state", default=None,
                     help="freeze factor candidates to a specific mining state JSON instead of latest checkpoint")
    sle.add_argument("--no-corr-recompute", action="store_true",
                     help="skip rank-series recomputation; default inherits optimized_profile.json when available")
    sle.add_argument("--baseline-profile", default=None,
                     help="optimized_profile.json to use as the baseline/default rank profile")
    sle.add_argument("--eval-mode", default="research", choices=["research", "two_stage", "freqtrade"])
    sle.add_argument("--score-mode", default="research", choices=["research", "freqtrade", "composite"])
    sle.add_argument("--promote-policy", default="immediate", choices=["immediate", "final", "none"])
    sle.add_argument("--validation-protocol", default="single", choices=["single", "triple_holdout", "walkforward"])
    sle.add_argument("--search-timerange", default="20251201-20260228")
    sle.add_argument("--validation-timerange", default="20260301-20260331")
    sle.add_argument("--blind-timerange", default="20260401-20260412")
    sle.add_argument("--verify-policy", default="none", choices=["pareto", "best", "all", "none"])
    sle.add_argument("--pareto-size-per-axis", type=int, default=3)
    sle.add_argument("--benchmark-suite", default="",
                     help="existing frozen benchmark manifest/directory; required for formal promotion")
    sle.add_argument("--lean-gate-mode", default="off", choices=["off", "final", "pareto", "all"])
    sle.add_argument("--lean-bin", default=_default_lean_bin())
    sle.add_argument("--lean-timeout", type=int, default=None)
    sle.add_argument("--lean-required-status", default="ok")
    sle.add_argument("--lean-data-root", default=None)
    sle.add_argument("--promote", action="store_true",
                     help="allow formal promotion if the candidate passes full holdout gates")
    sle.set_defaults(func=cmd_strategy_loop_eval)

    slr = sub.add_parser("strategy-loop-replay", help="replay optimized_profile.json research and fixed Freqtrade baselines")
    slr.add_argument("--tag", default="gpt54_purealpha_v2_full1000_fix1")
    slr.add_argument("--venue", default="okx", choices=FUTURES_VENUE_CHOICES)
    slr.add_argument("--risk-profile", default="aggressive", choices=["aggressive"])
    slr.add_argument("--timerange", default="20251201-20260412",
                     help="holdout window as YYYYMMDD-YYYYMMDD")
    slr.add_argument("--baseline-profile", default=None,
                     help="optimized_profile.json to replay; defaults to artifacts/rank_portfolio/<tag>/optimized_profile.json")
    slr.add_argument("--skip-freqtrade", action="store_true",
                     help="only replay the research rank_backtest stage")
    slr.set_defaults(func=cmd_strategy_loop_replay)

    sld = sub.add_parser("strategy-loop-doctor", help="audit a strategy-loop run for formal promotion readiness")
    sld.add_argument("--run-id", required=True, help="factor_strategy_loop run id")
    sld.add_argument("--no-strict-formal", action="store_true",
                     help="do not require triple_holdout + verify_policy=pareto + promote_policy=final")
    sld.add_argument("--no-write", action="store_true",
                     help="do not write doctor_latest.json into the run directory")
    sld.add_argument("--no-fail", action="store_true",
                     help="always exit 0 even when the doctor finds blockers")
    sld.set_defaults(func=cmd_strategy_loop_doctor)

    rs = sub.add_parser("rank-sweep", help="sweep rank-portfolio top-k and gross-cap settings")
    rs.add_argument("--tag", default="gpt54_purealpha_v2_full1000_fix1")
    rs.add_argument("--venue", default="okx", choices=FUTURES_VENUE_CHOICES)
    rs.add_argument("--timeframe", default="1h", choices=["1m", "5m", "15m", "1h", "4h"])
    rs.add_argument("--data-venue", default="auto", choices=DATA_VENUE_CHOICES,
                    help="feature panel venue; auto inherits lane defaults")
    rs.add_argument("--pairs", default=None,
                    help="pair universe: default, auto/all, or comma-separated pairs; default inherits mining tag config")
    rs.add_argument("--risk-profile", default="aggressive", choices=["aggressive"])
    rs.add_argument("--n", type=int, default=50)
    rs.add_argument("--start", default="2025-12-01")
    rs.add_argument("--end", default="2026-04-12")
    rs.add_argument("--gross-caps", default="1,2,3")
    rs.add_argument("--top-ks", default="1,2,3")
    rs.add_argument("--side-modes", default="short")
    rs.add_argument("--score-thresholds", default="1.5,2.0")
    rs.add_argument("--rebalance-hours-values", default="8,12,24")
    rs.add_argument("--rebalance-minutes-values", default=None,
                    help="comma-separated rebalance cadences in wall-clock minutes; overrides hours grid")
    rs.add_argument("--risk-per-trade", type=float, default=0.08)
    rs.add_argument("--leverage-cap", type=float, default=5.0)
    rs.add_argument("--single-pair-cap", type=float, default=None)
    rs.add_argument("--net-cap", type=float, default=None)
    rs.add_argument("--edge-mode", default="rolling_ic", choices=["off", "rolling_ic"])
    rs.add_argument("--edge-lookback-hours", type=int, default=336)
    rs.add_argument("--edge-min-periods", type=int, default=168)
    rs.add_argument("--edge-deadband", type=float, default=0.005)
    rs.add_argument("--pair-edge-deadband", type=float, default=None,
                    help="per-pair rolling IC deadband for leverage alignment in rolling_ic mode")
    rs.add_argument("--pair-edge-strong-ic", type=float, default=None,
                    help="per-pair IC threshold to permit leverage above 3x")
    rs.add_argument("--pair-edge-very-strong-ic", type=float, default=None,
                    help="per-pair IC threshold to permit leverage above 5x")
    rs.add_argument("--pair-edge-weak-cap", type=float, default=None,
                    help="max leverage when per-pair IC is weak or misaligned")
    rs.add_argument("--pair-edge-min-entry-ic", type=float, default=None,
                    help="minimum aligned per-pair rolling IC required for new entries")
    rs.add_argument("--pair-edge-min-hold-ic", type=float, default=None,
                    help="minimum aligned per-pair rolling IC required to keep held positions")
    rs.add_argument("--pair-edge-leverage", dest="pair_edge_leverage", action="store_true",
                    help="enable per-pair rolling-IC dynamic leverage gating")
    rs.add_argument("--no-pair-edge-leverage", dest="pair_edge_leverage", action="store_false",
                    help="disable per-pair rolling-IC dynamic leverage gating")
    rs.add_argument("--regime-mode", default=None, choices=["off", "hq"],
                    help="date-level regime gate; hq blocks entries outside high-quality windows")
    rs.add_argument("--regime-min-edge-ic", type=float, default=None,
                    help="minimum abs(global rolling rank IC) to allow entries in hq mode")
    rs.add_argument("--regime-min-pair-edge-ic", type=float, default=None,
                    help="minimum abs(pair rolling IC) for aligned pairs in hq mode")
    rs.add_argument("--regime-min-pair-count", type=int, default=None,
                    help="minimum count of pair-edge aligned pairs to allow entries in hq mode")
    rs.add_argument("--regime-short-max-market-mom-24h", type=float, default=None,
                    help="hq mode: block short entries when market 24h momentum exceeds this cap")
    rs.add_argument("--regime-short-max-market-mom-72h", type=float, default=None,
                    help="hq mode: block short entries when market 72h momentum exceeds this cap")
    rs.add_argument("--regime-max-market-atr-pct", type=float, default=None,
                    help="hq mode: block entries when market ATR percent exceeds this cap")
    rs.add_argument("--short-max-mom-24h", type=float, default=None)
    rs.add_argument("--short-max-mom-72h", type=float, default=None)
    rs.add_argument("--long-min-mom-24h", type=float, default=None)
    rs.add_argument("--max-entry-atr-pct", type=float, default=None)
    rs.add_argument("--short-max-market-mom-24h", type=float, default=None)
    rs.add_argument("--short-max-market-mom-72h", type=float, default=None)
    rs.add_argument("--short-max-market-ma-gap", type=float, default=None)
    rs.add_argument("--short-exit-mom-24h", type=float, default=None)
    rs.add_argument("--short-exit-mom-72h", type=float, default=None)
    rs.add_argument("--short-exit-market-mom-24h", type=float, default=None)
    rs.add_argument("--short-exit-market-ma-gap", type=float, default=None)
    rs.add_argument("--exclude-pairs", default=None,
                    help="comma-separated normalized pairs to block, e.g. SOL/USDT,BTC/USDT")
    rs.add_argument("--candidate-state", default=None,
                    help="freeze factor candidates to a specific mining state JSON instead of latest checkpoint")
    rs.add_argument("--no-corr-recompute", action="store_true",
                    help="skip rank-series recomputation for fast diagnostics")
    rs.set_defaults(pair_edge_leverage=None)
    rs.set_defaults(func=cmd_rank_sweep)

    # rl — PPO training + OOS rollout evaluation
    r = sub.add_parser("rl", help="train PPO agent / rollout OOS evaluation")
    r.add_argument("action", choices=["train", "eval", "bc-pretrain", "bc-eval"],
                    help="train PPO / eval PPO / pretrain BC / eval BC policy")
    r.add_argument("--tag", default="ppo_gfactors")
    r.add_argument("--expressions", default="user_data/freqai_expressions.json",
                    help="factor library to use as state features")
    r.add_argument("--timeframe", default="1h", choices=["1m", "5m", "15m", "1h", "4h", "1d"])
    r.add_argument("--timesteps", type=int, default=50_000,
                    help="[train only] total PPO timesteps")
    r.add_argument("--window-size", type=int, default=0,
                    help=">0 appends OHLCV window (activates CNN feature extractor)")
    r.add_argument("--timerange-start", default=None, help="[eval only] YYYY-MM-DD")
    r.add_argument("--timerange-end", default=None, help="[eval only] YYYY-MM-DD")
    r.add_argument("--reward-profile", default="default",
                    choices=["default", "strict"],
                    help="reward preset; strict raises fees, lowers hold penalty")
    r.add_argument("--env-class", default="trading",
                    choices=["trading", "target_position", "threshold", "trade"],
                    help="trading=buy/sell/hold; target_position={-1,0,+1}; threshold=阈值选择; trade=trade-level 自动止盈止损")
    r.add_argument("--algo-class", default="ppo", choices=["ppo", "recurrent_ppo"],
                    help="recurrent_ppo = sb3-contrib RecurrentPPO with LSTM policy")
    r.add_argument("--policy", default="MlpPolicy",
                    help="MlpPolicy / MlpLstmPolicy (auto-set for recurrent_ppo)")
    r.add_argument("--pairs", default=None,
                    help="comma-separated pair restriction for curriculum (e.g. 'BTC/USDT')")
    r.add_argument("--bc-epochs", type=int, default=5,
                    help="[bc-pretrain] supervised CE epochs on teacher labels")
    r.set_defaults(func=cmd_rl)

    # combo — GA-based combinatorial discovery
    cb = sub.add_parser("combo",
                        help="GA搜索最优因子组合（Ridge-fit linear combo, walk-forward-lite IC fitness）")
    cb.add_argument("--tag", default="combo_ga")
    cb.add_argument("--combo-size", type=int, default=13,
                    help="factors per combo (match g-factors-13)")
    cb.add_argument("--pool-size", type=int, default=300,
                    help="max candidate factors pulled from Hub")
    cb.add_argument("--min-abs-ic", type=float, default=0.08,
                    help="minimum |IC| to include a factor in the pool")
    cb.add_argument("--population", type=int, default=30)
    cb.add_argument("--generations", type=int, default=50)
    cb.add_argument("--jaccard-gate", type=float, default=0.7,
                    help="reject offspring that share >= this fraction of members with an existing combo")
    cb.add_argument("--dedupe-gate", type=float, default=0.9,
                    help="drop candidates whose |Spearman rank corr| vs a kept one >= gate (BTC ref)")
    cb.add_argument("--timeframe", default="1h", choices=["1m", "5m", "15m", "1h", "4h", "1d"])
    cb.add_argument("--include-snooped", action="store_true",
                    help="legacy mode: include factors whose selection used OOS (snoop_level != clean)")
    cb.add_argument("--seed", type=int, default=42)
    cb.add_argument("--top-n", type=int, default=3,
                    help="export this many top combos as freqai_expressions_<tag>_topN.json")
    cb.set_defaults(func=cmd_combo)

    # deploy
    dp = sub.add_parser("deploy", help="manage factor library deployment")
    dp.add_argument("action", choices=["list", "current", "switch", "describe"])
    dp.add_argument("name", nargs="?", default=None)
    dp.set_defaults(func=cmd_deploy)

    # hub — Factor Hub registry / API / dashboard
    h = sub.add_parser("hub", help="Factor Hub registry / API / dashboard")
    h.add_argument("action",
                   choices=["init", "migrate", "stats", "serve", "ui",
                            "query", "sync", "deploy-from-json"])
    h.add_argument("paths", nargs="*",
                   help="files or dirs (for migrate / sync / deploy-from-json)")
    h.add_argument("--db", default=None, help="override FACTOR_HUB_DB path")
    h.add_argument("--migrate", action="store_true",
                   help="auto-migrate known JSON libraries after init")
    h.add_argument("--host", default="127.0.0.1")
    h.add_argument("--port", type=int, default=8765)
    # query filters
    h.add_argument("--status", default="active")
    h.add_argument("--category", default=None)
    h.add_argument("--origin", default=None)
    h.add_argument("--metric", default="oos_ic")
    h.add_argument("--ic-gt", dest="ic_gt", type=float, default=None)
    h.add_argument("--limit", type=int, default=50)
    # sync / deploy-from-json
    h.add_argument("--deployment-name", default="production")
    h.add_argument("--notes", default="")
    h.add_argument("--no-activate", action="store_true",
                   help="register deployment but don't activate it")
    h.set_defaults(func=cmd_hub)

    add_shadow_parsers(sub)

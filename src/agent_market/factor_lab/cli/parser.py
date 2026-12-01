"""Factor Lab — unified CLI for factor mining / validation / backtest / deployment.

Subcommands:
  data      download raw OHLCV / funding data
  features  merge engineered features (mtf4h / xs / pair / funding / micro)
  mine      run iterative factor mining (IC + composition + optional LLM)
  validate  sub-period stability + random baseline audit
  backtest  walk-forward (training + freqtrade backtesting)
  deploy    list / switch / describe factor libraries

Examples:
  # Full data bootstrap (one-time, ~2-4 hours)
  python scripts/factor_lab.py data kucoin --timeframe 1h --years 3
  python scripts/factor_lab.py data kucoin --timeframe 4h --years 3
  python scripts/factor_lab.py data funding
  python scripts/factor_lab.py data okx-futures

  # Merge all feature types into 1h feathers
  python scripts/factor_lab.py features all

  # Run 50-round mining (no LLM, Python-only — fast)
  python scripts/factor_lab.py mine --tag exp1 --rounds 50 --legacy-loop

  # Run 200-round mining with GPT-5.4 (via cli-proxy)
  python scripts/factor_lab.py mine --tag exp2 --rounds 200 --llm --legacy-loop

  # Export top-30 from a legacy-loop mining run (an agentic run writes its own gated export)
  python scripts/factor_lab.py mine-export --tag exp1 --n 30

  # Validate a factor library
  python scripts/factor_lab.py validate user_data/freqai_expressions_exp1.json

  # Walk-forward with a specific factor library
  python scripts/factor_lab.py deploy switch freqai_expressions_exp1.json
  python scripts/factor_lab.py backtest --tag exp1 --train-months 6

  # Deploy management
  python scripts/factor_lab.py deploy list
  python scripts/factor_lab.py deploy describe
"""
from __future__ import annotations

import argparse
import os

from agent_market.factor_lab import mine_lean_gate
from agent_market.factor_lab.cache import DEFAULT_CACHE_DIR

from .commands_data import (
    cmd_data,
    cmd_features,
    cmd_features_restore,
    cmd_validate,
    cmd_factor_report,
    cmd_exposure_report,
    cmd_cache,
    cmd_memory_audit,
    cmd_backtest,
)
from .commands_mining import (
    cmd_mine,
    cmd_mine_export,
    cmd_mine_lean_gate,
)
from .common import FUTURES_VENUE_CHOICES, DATA_VENUE_CHOICES, MINING_DATA_VENUE_CHOICES, _default_lean_bin
from .commands_coinglass import add_coinglass_parsers
from .commands_fmz_basket import add_fmz_basket_parsers
from .parser_strategy import add_strategy_parsers


# ============================================================
# Argument parser
# ============================================================

def _pass_rate(value: str) -> float:
    rate = float(value)
    if not 0.0 < rate <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {value}")
    return rate


def build_parser():
    p = argparse.ArgumentParser(
        prog="factor_lab", description="Unified factor mining / backtest framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # data
    d = sub.add_parser("data", help="download raw data")
    d.add_argument("source", choices=["kucoin", "okx-futures", "bybit-futures", "binance-futures", "okx-universe", "funding", "coinglass"])
    d.add_argument("--timeframe", choices=["1m", "5m", "15m", "1h", "4h", "1d"], default="1h")
    d.add_argument("--exchange", default="Binance", help="[coinglass] futures exchange name (default: Binance)")
    d.add_argument("--pairs", default=None,
                   help="comma-separated pair list, e.g. BTC/USDT,ETH/USDT; use 'all' for all discoverable futures symbols")
    d.add_argument("--universe", default=None,
                   help="[okx-futures/okx-universe] universe name or manifest path: core_160, top200_dynamic, all_raw")
    d.add_argument("--full-history-start", default="2025-04-12",
                   help="[okx-universe] required listing cutoff for full-history core universe")
    d.add_argument("--top-n", type=int, default=None,
                   help="[okx-universe] optional override for selected instrument count")
    d.add_argument("--sleep", type=float, default=0.15,
                   help="[futures/kucoin] sleep seconds between API calls")
    d.add_argument("--data-dir", default=None,
                   help="[futures] override destination feather directory")
    d.add_argument("--start", default=None)
    d.add_argument("--end", default=None)
    d.add_argument("--years", type=int, default=None)
    d.add_argument("--aux-only", action="store_true",
                   help="[okx-futures] only create local mark/funding proxy files for Freqtrade backtests")
    d.set_defaults(func=cmd_data)

    # features
    f = sub.add_parser("features", help="merge engineered features")
    f.add_argument("kinds", nargs="+", choices=["all", "mtf4h", "xs", "pair", "funding", "micro", "ohlcv_micro", "microstructure", "cg", "lsr"])
    f.add_argument("--data-dir", default=None,
                   help="directory containing OHLCV feathers (default: user_data/data/kucoin)")
    f.add_argument("--timeframe", default="1h", choices=["1m", "5m", "15m", "1h", "4h", "1d"],
                   help="[cg/lsr] target OHLCV timeframe (default: 1h)")
    f.add_argument("--cg-dir", default=None, help="[cg] override Coinglass feather directory")
    f.add_argument("--no-cg-mtf4h", action="store_true", help="[cg] skip 4h Coinglass MTF merge on 1h panel")
    f.add_argument("--lsr-dir", default=None, help="[lsr] override LSR snapshot feather directory")
    f.add_argument("--lsr-max-staleness-hours", type=float, default=12.0, help="[lsr] max backward merge_asof staleness hours")
    f.add_argument("--pairs", default="auto",
                   help="comma-separated pairs, 'auto' to discover from data-dir, or 'default'")
    f.add_argument("--pair-reference", default="BTC/USDT",
                   help="comma-separated reference pairs used by kind=pair (default: BTC/USDT)")
    f.add_argument("--pair-beta-window", type=int, default=72,
                   help="rolling beta window used by kind=pair")
    f.add_argument("--microstructure-parquet", default=None,
                   help="microstructure features.parquet from scripts/micro_features.py (LOB+trades mode)")
    f.add_argument("--microstructure-target", default=None,
                   help="target OHLCV feather (e.g. user_data/data/kucoin/BTC_USDT-1h.feather)")
    f.add_argument("--microstructure-symbol", default=None,
                   help="optional symbol filter (e.g. BTC-USDT) if parquet contains multiple symbols")
    f.add_argument("--microstructure-agg", choices=["mean", "median"], default="mean")
    f.add_argument("--microstructure-prefix", default="",
                   help="optional prefix for merged columns (default: none)")
    f.set_defaults(func=cmd_features)

    fr = sub.add_parser("features-restore", help="restore feather backups")
    fr.add_argument("kind", choices=["mtf", "xs", "pair", "funding", "micro", "ohlcv_micro", "microstructure", "cg", "lsr"])
    fr.add_argument("--timeframe", default="1h", choices=["1m", "5m", "15m", "1h", "4h", "1d"])
    fr.add_argument("--data-dir", default=None,
                    help="directory containing spot OHLCV feathers (default: user_data/data/kucoin)")
    fr.add_argument("--pairs", default="auto",
                    help="comma-separated pairs, 'auto' to discover from data-dir, or 'default'")
    fr.set_defaults(func=cmd_features_restore)

    # mine
    m = sub.add_parser("mine", help="iterative factor mining")
    m.add_argument("--tag", default="default", help="run identifier for checkpointing")
    m.add_argument("--rounds", type=int, default=50)
    m.add_argument("--top-k", type=int, default=40)
    m.add_argument("--llm-per-loop", type=int, default=6)
    m.add_argument("--py-per-loop", type=int, default=10)
    m.add_argument("--ic-gate", type=float, default=0.025)
    m.add_argument("--sign-gate", type=int, default=7)
    m.add_argument("--novelty-gate", type=float, default=0.85,
                    help="reject candidates with |Spearman rank corr| >= this "
                         "against any current survivor (1.0 disables)")
    m.add_argument("--hard-corr-gate", type=float, default=0.85,
                    help="hard diversity gate on |Spearman rank corr| to kept survivors")
    m.add_argument("--soft-corr-penalty-start", type=float, default=0.55,
                    help="start penalizing candidates above this |Spearman rank corr|")
    m.add_argument("--max-same-family-in-top40", type=int, default=8,
                    help="family quota normalized to top-40 survivor selection")
    m.add_argument("--max-same-signature", type=int, default=2,
                    help="maximum survivors with the same canonical source signature")
    m.add_argument("--checkpoint-every", type=int, default=10)
    m.add_argument("--lane", default="auto", choices=["auto", "1h", "4h", "15m_intraday", "5m_micro", "1m_micro"],
                    help="factor evaluation lane; auto follows --timeframe")
    m.add_argument("--timeframe", default="1h", choices=["1m", "5m", "15m", "1h", "4h", "1d"],
                    help="feather timeframe to load (must have data at that freq)")
    m.add_argument("--data-venue", default="kucoin", choices=MINING_DATA_VENUE_CHOICES,
                    help="data file convention for mining; futures venues read user_data/data/<venue>/futures/*-futures.feather")
    m.add_argument("--label-horizons", default=None,
                    help="comma-separated forward label horizons in bars; defaults from --lane")
    m.add_argument("--embargo-bars", type=int, default=0,
                    help="purged split embargo bars recorded in artifacts; 0 uses lane default")
    m.add_argument("--train", default=None,
                    help="[split] legacy train window as START:END, e.g. 2023-05-15:2025-10-01")
    m.add_argument("--oos", default=None,
                    help="[split] legacy OOS window as START:END")
    m.add_argument("--train3", default=None,
                    help="[split] composite train window as START:END")
    m.add_argument("--val3", default=None,
                    help="[split] composite selection/validation window as START:END")
    m.add_argument("--real-test3", dest="real_test3", default=None,
                    help="[split] composite real-test holdout window recorded in state as START:END")
    m.add_argument("--val-windows", default=None,
                    help="[split] semicolon-separated validation subwindows, e.g. START:END;START:END")
    m.add_argument("--micro-data-quality", default="unknown",
                    choices=["unknown", "ohlcv_only", "spread_orderflow"],
                    help="data quality marker for micro lanes; 1m OHLCV-only is not promotion eligible")
    m.add_argument("--data-dir", default=None,
                   help="directory containing spot OHLCV feathers (default: user_data/data/kucoin)")
    m.add_argument("--pairs", default="auto",
                   help="comma-separated pairs, 'auto' to discover from data-dir, or 'default'")
    m.add_argument("--eval-mode", default="legacy", choices=["legacy", "composite", "portfolio"],
                    help="legacy=train/OOS IC; composite/portfolio=turnover+multi-window+XS")
    m.add_argument("--xs-weight", type=float, default=0.0,
                    help="[composite] weight of cross-sectional IC (0=pure TS, 1=pure XS)")
    m.add_argument("--turnover-weight", type=float, default=1.0,
                    help="[composite] cost penalty weight; 0 disables")
    m.add_argument("--stability-mode", default="min_abs",
                    choices=["min_abs", "mean", "median"],
                    help="[composite] how to aggregate multi-period IC")
    m.add_argument("--fee-rate", type=float, default=0.0008,
                    help="[composite] taker fee, default 0.08%% KuCoin")
    m.add_argument("--fee-bps", type=float, default=None,
                    help="[composite] taker fee in bps; overrides --fee-rate")
    m.add_argument("--slippage", type=float, default=0.0003,
                    help="[composite] slippage rate, default 3bps")
    m.add_argument("--slippage-bps", type=float, default=None,
                    help="[composite] slippage in bps; overrides --slippage")
    m.add_argument("--label-mode", default="forward_return",
                    choices=["forward_return", "pair_spread_btc", "pair_beta_resid_btc"],
                    help="target mode: raw forward return or pair-relative forward return")
    m.add_argument("--pair-reference", default="BTC/USDT",
                    help="[label-mode=pair_*] reference pair, default BTC/USDT")
    m.add_argument("--llm", action="store_true", help="enable LLM generation")
    m.add_argument("--llm-required", action="store_true",
                    help="[llm] fail the mining loop if a round produces no usable LLM candidate")
    m.add_argument("--llm-timeout", type=float, default=120.0)
    m.add_argument("--llm-retries", type=int, default=3)
    m.add_argument("--llm-max-tokens", type=int, default=0,
                   help="[llm] max completion tokens; 0 uses LLM_MAX_TOKENS or the reasoning-effort default")
    m.add_argument("--llm-reasoning-effort", default=None,
                    choices=["minimal", "low", "medium", "high", "xhigh", "max"],
                    help="[llm] optional reasoning effort for compatible models/gateways")
    m.add_argument("--seed-file", default=None,
                    help="override default seed pool with single JSON file (for persona mining)")
    m.add_argument("--purify-mode", default="off", choices=["off", "clean", "neutralized", "blend"],
                    help="optional purification score mode; off preserves legacy behavior")
    m.add_argument("--purify-winsor", default="mad", choices=["mad", "quantile", "iqr", "none"],
                    help="[purify] cross-sectional winsorization method")
    m.add_argument("--purify-standardize", default="zscore",
                    choices=["zscore", "rank", "rank_gaussianize", "none"],
                    help="[purify] cross-sectional factor normalization")
    m.add_argument("--purify-neutralize", default="ridge", choices=["none", "ols", "ridge"],
                    help="[purify] residualize clean factor against exposure columns")
    m.add_argument("--purify-exposures", default="market,pair,volatility,liquidity,funding,mtf,micro",
                    help="[purify] comma-separated exposure groups to neutralize")
    m.add_argument("--alpha-objective", default="blend", choices=["blend", "pure_residual"],
                    help="ranking/gate objective; pure_residual gates on neutralized residual alpha")
    m.add_argument("--prompt-profile", default="default", choices=["default", "residual_alpha_v2"],
                    help="[llm] prompt profile; residual_alpha_v2 asks for orthogonal residual alpha")
    m.add_argument("--llm-min-feature-coverage", type=float, default=0.60,
                    help="[llm] minimum finite data coverage for a feature to be shown/accepted")
    m.add_argument("--llm-min-feature-rows", type=int, default=300,
                    help="[llm] minimum finite rows for a feature to be shown/accepted")
    m.add_argument("--llm-no-feature-filter", action="store_true",
                    help="[llm] disable low-coverage feature filtering")
    m.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR),
                    help="persistent FactorLab cache directory")
    m.add_argument("--no-cache", action="store_true",
                    help="disable persistent panel/exposure/eval cache")
    m.add_argument("--lean-gate-every", type=int, default=0,
                    help="run post-loop LEAN gate every N mining loops; 1 means every loop, 0 disables")
    m.add_argument("--lean-gate-fail-fast", action="store_true",
                    help="stop mining immediately if a scheduled LEAN gate fails")
    m.add_argument("--lean-gate-no-force", action="store_true",
                    help="reuse an existing per-loop LEAN gate summary when present")
    m.add_argument("--lean-gate-n", type=int, default=30,
                    help="[lean gate] number of mined factors selected for rank portfolio")
    m.add_argument("--lean-gate-venue", default="auto", choices=["auto", *FUTURES_VENUE_CHOICES],
                    help="[lean/FMZ gate] execution venue; auto follows futures --data-venue; the agentic FMZ gate "
                         "runs on okx or binance only")
    m.add_argument("--lean-gate-data-venue", default="auto", choices=DATA_VENUE_CHOICES,
                    help="[lean gate] feature data venue; auto follows mining --data-venue")
    m.add_argument("--lean-gate-start", default="2025-12-01",
                    help="[lean gate] rank/LEAN backtest start date")
    m.add_argument("--lean-gate-end", default="2026-04-12",
                    help="[lean gate] rank/LEAN backtest end date")
    m.add_argument("--lean-gate-bin", default=os.environ.get("LEAN_BIN", "lean"),
                    help="[lean gate] LEAN CLI binary")
    m.add_argument("--lean-gate-timeout", type=int, default=0,
                    help="[lean gate] LEAN backtest timeout seconds; 0 disables timeout")
    m.add_argument("--lean-gate-data-root", default="",
                    help="[lean gate] override futures feather root for LEAN export")
    m.add_argument("--lean-gate-required-status", default="ok",
                    help="[lean gate] required lean-compare status")
    m.add_argument("--lean-gate-min-final-equity", type=float, default=mine_lean_gate.DEFAULT_MIN_FINAL_EQUITY,
                    help="[lean/FMZ gate] final equity / initial equity must be above this")
    m.add_argument("--lean-gate-max-drawdown-pct", type=float, default=mine_lean_gate.DEFAULT_MAX_DRAWDOWN_PCT,
                    help="[lean/FMZ gate] maximum drawdown percent")
    m.add_argument("--lean-gate-min-trades", type=int, default=mine_lean_gate.DEFAULT_MIN_TRADES,
                    help="[lean/FMZ gate] minimum trade count; the agentic FMZ gate counts entries from flat")
    m.add_argument("--lean-gate-rank-top-k", type=int, default=2,
                    help="[lean gate] rank portfolio active factor count")
    m.add_argument("--lean-gate-gross-cap", type=float, default=2.0)
    m.add_argument("--lean-gate-net-cap", type=float, default=2.0)
    m.add_argument("--lean-gate-single-pair-cap", type=float, default=2.0)
    m.add_argument("--lean-gate-side-mode", default="short", choices=["both", "long", "short"])
    m.add_argument("--lean-gate-score-threshold", type=float, default=1.5)
    m.add_argument("--lean-gate-hold-score-threshold", type=float, default=None,
                    help="[lean/FMZ gate] minimum same-side score z to retain an already-held pair")
    m.add_argument("--lean-gate-hold-buffer-k", type=int, default=0,
                    help="[lean/FMZ gate] rank buffer beyond top-k within which held pairs are retained")
    m.add_argument("--lean-gate-stop-mode", default="stateful", choices=["stateful", "none"],
                    help="[lean/FMZ gate] stateful (flat until next rebalance after stop) or none (rebalance-only)")
    m.add_argument("--lean-gate-rebalance-hours", type=int, default=8)
    m.add_argument("--lean-gate-rebalance-minutes", type=int, default=0,
                    help="[lean gate] wall-clock rebalance minutes; 0 uses hours")
    m.add_argument("--lean-gate-risk-per-trade", type=float, default=0.08)
    m.add_argument("--lean-gate-leverage-cap", type=float, default=5.0)
    m.add_argument("--lean-gate-recompute-corr", action="store_true",
                    help="[lean gate] recompute rank-series correlations inside rank portfolio")
    m.add_argument("--no-resume", dest="resume", action="store_false", default=True)
    # Agentic workflow (default). --legacy-loop restores the previous batch miner.
    m.add_argument("--legacy-loop", action="store_true",
                    help="run the legacy seed/py/LLM batch loop instead of the 5-stage agentic workflow")
    m.add_argument("--agent", choices=["auto", "opencode", "hermes", "claude", "openai"], default="auto",
                    help="[agentic] external agent; auto is the `claude` CLI and fails closed without it. "
                         "opencode and hermes run without a sandbox and need --allow-unsandboxed-agent")
    m.add_argument("--allow-unsandboxed-agent", action="store_true",
                    help="[agentic] let --agent opencode / hermes run although nothing stops their terminal and file "
                         "tools from reading REAL_TEST3 data; the run is recorded with agent_sandboxed: false")
    m.add_argument("--model", default="", help="[agentic] agent model (opencode provider/model, Hermes or Claude model)")
    m.add_argument("--opencode-mode", choices=["auto", "cli", "sdk"], default="cli")
    m.add_argument("--hermes-provider", default="")
    m.add_argument("--hermes-reasoning-effort", default="")
    m.add_argument("--hermes-toolsets", default="terminal,file")
    m.add_argument("--hermes-yolo", action="store_true")
    m.add_argument("--max-turns", type=int, default=16)
    m.add_argument("--stale-timeout", type=float, default=300.0)
    m.add_argument("--export-n", type=int, default=30, help="[agentic] max factors sent to the holdout audit/export")
    m.add_argument("--export-corr-gate", type=float, default=0.65,
                    help="[agentic] |rank corr| clustering gate for the diverse export")
    m.add_argument("--holdout-min-pass-rate", type=_pass_rate, default=0.7,
                    help="[agentic] share in (0, 1] of the frozen selection that must pass the REAL_TEST3 factor audit")
    m.add_argument("--capital-usd", type=float, default=10000.0,
                    help="[agentic] dollar ledger account size for val/holdout_factor_pnl")
    m.add_argument("--min-notional-usd", type=float, default=10.0,
                    help="[agentic] ledger skips orders below this notional; 0 disables")
    m.add_argument("--no-prune-vampires", action="store_true",
                    help="[agentic] keep VAL3 fee_vampire / loser factors in the frozen selection")
    m.set_defaults(func=cmd_mine)

    me = sub.add_parser("mine-export", help="export top-N from a mining checkpoint; never writes the gated "
                                                   "freqai_expressions_<tag>.json of an agentic tag")
    me.add_argument("--tag", required=True)
    me.add_argument("--n", type=int, default=30)
    me.add_argument("--diverse", action="store_true",
                    help="cluster by OOS rank correlation and export a low-correlation library")
    me.add_argument("--corr-gate", type=float, default=0.65,
                    help="[--diverse] abs Spearman rank-correlation cluster/selection gate")
    me.add_argument("--score-mode", default="combined", choices=["combined", "fitness", "portfolio"],
                    help="[--diverse] ranking mode; portfolio uses combined/stability/sign_agree")
    me.add_argument("--family-max", type=int, default=6,
                    help="[--diverse] maximum factors from one primary family")
    me.add_argument("--timeframe", default="1h", choices=["1m", "5m", "15m", "1h", "4h", "1d"],
                    help="[--diverse] timeframe used to recompute OOS rank series")
    me.add_argument("--lane", default="auto", choices=["auto", "1h", "4h", "15m_intraday", "5m_micro", "1m_micro"],
                    help="[--diverse] factor evaluation lane")
    me.add_argument("--data-venue", default="auto", choices=DATA_VENUE_CHOICES,
                    help="[--diverse] data file convention; auto inherits checkpoint config")
    me.add_argument("--label-horizons", default=None,
                    help="[--diverse] comma-separated label horizons in bars; auto inherits lane/checkpoint")
    me.add_argument("--data-dir", default=None,
                    help="[--diverse] directory containing spot OHLCV feathers")
    me.add_argument("--pairs", default="auto",
                    help="[--diverse] comma-separated pairs, 'auto' to discover from data-dir, or 'default'")
    me.add_argument("--eval-mode", default="legacy", choices=["legacy", "composite", "portfolio"],
                    help="[--diverse] eval window mode used to recompute OOS rank series")
    me.add_argument("--label-mode", default="forward_return",
                    choices=["forward_return", "pair_spread_btc", "pair_beta_resid_btc"],
                    help="[--diverse] target mode used to recompute OOS rank series")
    me.add_argument("--pair-reference", default="BTC/USDT",
                    help="[--diverse] reference pair for pair_* target modes")
    me.add_argument("--purify-mode", default="off", choices=["off", "clean", "neutralized", "blend"],
                    help="[--diverse] purification mode used to recompute rank series")
    me.add_argument("--purify-winsor", default="mad", choices=["mad", "quantile", "iqr", "none"])
    me.add_argument("--purify-standardize", default="zscore",
                    choices=["zscore", "rank", "rank_gaussianize", "none"])
    me.add_argument("--purify-neutralize", default="ridge", choices=["none", "ols", "ridge"])
    me.add_argument("--purify-exposures", default="market,pair,volatility,liquidity,funding,mtf,micro")
    me.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR),
                    help="persistent FactorLab cache directory")
    me.add_argument("--no-cache", action="store_true",
                    help="disable persistent panel/exposure/eval cache")
    me.set_defaults(func=cmd_mine_export)

    mlg = sub.add_parser("mine-lean-gate", help="post-mining LEAN gate for a mined factor candidate pool")
    mlg.add_argument("--tag", required=True,
                     help="mining tag/checkpoint to validate")
    mlg.add_argument("--n", type=int, default=30,
                     help="number of factors to select for the rank portfolio stage")
    mlg.add_argument("--candidate-state", default=None,
                     help="freeze factor candidates from a specific mining state/export JSON instead of latest checkpoint")
    mlg.add_argument("--run-id", default=None,
                     help="stable run id for artifact paths; default uses tag + UTC timestamp")
    mlg.add_argument("--output", default=None,
                     help="output directory for candidate_state, LEAN project, comparison, and summary")
    mlg.add_argument("--rank-tag", default=None,
                     help="rank_portfolio artifact tag; default derives from tag + run-id")
    mlg.add_argument("--venue", default="okx", choices=FUTURES_VENUE_CHOICES)
    mlg.add_argument("--timeframe", default="1h", choices=["1m", "5m", "15m", "1h", "4h"])
    mlg.add_argument("--data-venue", default="auto", choices=DATA_VENUE_CHOICES,
                     help="feature panel venue; auto inherits candidate/rank defaults")
    mlg.add_argument("--pairs", default=None,
                     help="pair universe: default, auto/all, or comma-separated pairs")
    mlg.add_argument("--start", default="2025-12-01")
    mlg.add_argument("--end", default="2026-04-12")
    mlg.add_argument("--top-k", type=int, default=2)
    mlg.add_argument("--gross-cap", type=float, default=2.0)
    mlg.add_argument("--net-cap", type=float, default=2.0)
    mlg.add_argument("--single-pair-cap", type=float, default=2.0)
    mlg.add_argument("--risk-profile", default="aggressive", choices=["aggressive"])
    mlg.add_argument("--side-mode", default="short", choices=["both", "long", "short"])
    mlg.add_argument("--score-threshold", type=float, default=1.5,
                     help="minimum abs(rp_score_z) required for new entries")
    mlg.add_argument("--hold-score-threshold", type=float, default=None,
                     help="minimum same-side score z required to retain an already-held pair")
    mlg.add_argument("--hold-buffer-k", type=int, default=0,
                     help="rank buffer beyond top-k within which held pairs are retained")
    mlg.add_argument("--stop-mode", default="stateful", choices=["stateful", "none"],
                     help="stateful (flat until next rebalance after stop) or none (rebalance-only)")
    mlg.add_argument("--rebalance-hours", type=int, default=8)
    mlg.add_argument("--rebalance-minutes", type=int, default=None,
                     help="rebalance cadence in wall-clock minutes; overrides --rebalance-hours")
    mlg.add_argument("--risk-per-trade", type=float, default=0.08)
    mlg.add_argument("--leverage-cap", type=float, default=5.0)
    mlg.add_argument("--edge-mode", default="rolling_ic", choices=["off", "rolling_ic"])
    mlg.add_argument("--edge-lookback-hours", type=int, default=336)
    mlg.add_argument("--edge-min-periods", type=int, default=168)
    mlg.add_argument("--edge-deadband", type=float, default=0.005)
    mlg.add_argument("--pair-edge-deadband", type=float, default=None)
    mlg.add_argument("--pair-edge-strong-ic", type=float, default=None)
    mlg.add_argument("--pair-edge-very-strong-ic", type=float, default=None)
    mlg.add_argument("--pair-edge-weak-cap", type=float, default=None)
    mlg.add_argument("--pair-edge-min-entry-ic", type=float, default=None,
                     help="minimum aligned per-pair rolling IC required for new entries")
    mlg.add_argument("--pair-edge-min-hold-ic", type=float, default=None,
                     help="minimum aligned per-pair rolling IC required to keep held positions")
    mlg.add_argument("--pair-edge-leverage", dest="pair_edge_leverage", action="store_true")
    mlg.add_argument("--no-pair-edge-leverage", dest="pair_edge_leverage", action="store_false")
    mlg.add_argument("--regime-mode", default=None, choices=["off", "hq"])
    mlg.add_argument("--regime-min-edge-ic", type=float, default=None)
    mlg.add_argument("--regime-min-pair-edge-ic", type=float, default=None)
    mlg.add_argument("--regime-min-pair-count", type=int, default=None)
    mlg.add_argument("--regime-short-max-market-mom-24h", type=float, default=None)
    mlg.add_argument("--regime-short-max-market-mom-72h", type=float, default=None)
    mlg.add_argument("--regime-max-market-atr-pct", type=float, default=None)
    mlg.add_argument("--short-max-mom-24h", type=float, default=None)
    mlg.add_argument("--short-max-mom-72h", type=float, default=None)
    mlg.add_argument("--long-min-mom-24h", type=float, default=None)
    mlg.add_argument("--max-entry-atr-pct", type=float, default=None)
    mlg.add_argument("--short-max-market-mom-24h", type=float, default=None)
    mlg.add_argument("--short-max-market-mom-72h", type=float, default=None)
    mlg.add_argument("--short-max-market-ma-gap", type=float, default=None)
    mlg.add_argument("--short-exit-mom-24h", type=float, default=None)
    mlg.add_argument("--short-exit-mom-72h", type=float, default=None)
    mlg.add_argument("--short-exit-market-mom-24h", type=float, default=None)
    mlg.add_argument("--short-exit-market-ma-gap", type=float, default=None)
    mlg.add_argument("--exclude-pairs", default=None,
                     help="comma-separated normalized pairs to block, e.g. SOL/USDT,BTC/USDT")
    mlg.add_argument("--no-corr-recompute", action="store_true",
                     help="skip rank-series recomputation for fast diagnostics")
    mlg.add_argument("--lean-bin", default=_default_lean_bin())
    mlg.add_argument("--lean-timeout", type=int, default=None)
    mlg.add_argument("--lean-data-root", default=None,
                     help="override futures feather root for LEAN export")
    mlg.add_argument("--lean-required-status", default="ok",
                     help="required lean-compare status, or comma-separated statuses such as ok,partial")
    mlg.add_argument("--min-final-equity", type=float, default=mine_lean_gate.DEFAULT_MIN_FINAL_EQUITY)
    mlg.add_argument("--max-drawdown-pct", type=float, default=mine_lean_gate.DEFAULT_MAX_DRAWDOWN_PCT)
    mlg.add_argument("--min-trades", type=int, default=mine_lean_gate.DEFAULT_MIN_TRADES)
    mlg.add_argument("--force", action="store_true",
                     help="rerun even if the output summary already exists")
    mlg.add_argument("--no-fail-on-reject", action="store_true",
                     help="return exit code 0 even when the LEAN gate fails")
    mlg.set_defaults(pair_edge_leverage=None)
    mlg.set_defaults(func=cmd_mine_lean_gate)

    # factor-report
    frep = sub.add_parser("factor-report", help="generate IC/turnover/decay diagnostics for mined factors")
    frep.add_argument("--tag", required=True)
    frep.add_argument("--n", type=int, default=200)
    frep.add_argument("--score-mode", default="portfolio", choices=["combined", "fitness", "portfolio"])
    frep.add_argument("--timeframe", default="1h", choices=["1m", "5m", "15m", "1h", "4h", "1d"])
    frep.add_argument("--label-bars", type=int, default=None,
                      help="forward-return label horizon in bars; default inherits mining tag config")
    frep.add_argument("--data-dir", default=None)
    frep.add_argument("--data-venue", default="auto", choices=MINING_DATA_VENUE_CHOICES + ["auto"])
    frep.add_argument("--pairs", default="auto")
    frep.add_argument("--label-mode", default="forward_return",
                      choices=["forward_return", "pair_spread_btc", "pair_beta_resid_btc"])
    frep.add_argument("--pair-reference", default="BTC/USDT")
    frep.add_argument("--purify-mode", default="off", choices=["off", "clean", "neutralized", "blend"])
    frep.add_argument("--purify-winsor", default="mad", choices=["mad", "quantile", "iqr", "none"])
    frep.add_argument("--purify-standardize", default="zscore",
                      choices=["zscore", "rank", "rank_gaussianize", "none"])
    frep.add_argument("--purify-neutralize", default="ridge", choices=["none", "ols", "ridge"])
    frep.add_argument("--purify-exposures", default="market,pair,volatility,liquidity,funding,mtf,micro")
    frep.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR),
                      help="persistent FactorLab cache directory")
    frep.add_argument("--no-cache", action="store_true",
                      help="disable persistent panel/exposure/factor cache")
    frep.set_defaults(func=cmd_factor_report)

    erep = sub.add_parser("exposure-report", help="attribute long-short factor returns to exposure groups")
    erep.add_argument("--tag", required=True)
    erep.add_argument("--n", type=int, default=200)
    erep.add_argument("--score-mode", default="portfolio", choices=["combined", "fitness", "portfolio"])
    erep.add_argument("--timeframe", default="1h", choices=["1m", "5m", "15m", "1h", "4h", "1d"])
    erep.add_argument("--label-bars", type=int, default=None,
                      help="forward-return label horizon in bars; default inherits mining tag config")
    erep.add_argument("--data-dir", default=None)
    erep.add_argument("--data-venue", default="auto", choices=MINING_DATA_VENUE_CHOICES + ["auto"])
    erep.add_argument("--pairs", default="auto")
    erep.add_argument("--label-mode", default="forward_return",
                      choices=["forward_return", "pair_spread_btc", "pair_beta_resid_btc"])
    erep.add_argument("--pair-reference", default="BTC/USDT")
    erep.add_argument("--purify-mode", default="blend", choices=["off", "clean", "neutralized", "blend"])
    erep.add_argument("--purify-winsor", default="mad", choices=["mad", "quantile", "iqr", "none"])
    erep.add_argument("--purify-standardize", default="zscore",
                      choices=["zscore", "rank", "rank_gaussianize", "none"])
    erep.add_argument("--purify-neutralize", default="ridge", choices=["none", "ols", "ridge"])
    erep.add_argument("--purify-exposures", default="market,pair,volatility,liquidity,funding,mtf,micro")
    erep.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR),
                      help="persistent FactorLab cache directory")
    erep.add_argument("--no-cache", action="store_true",
                      help="disable persistent panel/exposure/factor cache")
    erep.add_argument("--attribution-mode", default="fast", choices=["fast", "exact"],
                      help="fast samples dates/exposures; exact runs the full attribution loop")
    erep.add_argument("--attribution-max-dates", type=int, default=128,
                      help="[fast] deterministic maximum sampled dates")
    erep.add_argument("--attribution-max-exposures", type=int, default=12,
                      help="[fast] maximum exposure columns used per factor")
    erep.set_defaults(func=cmd_exposure_report)

    cch = sub.add_parser("cache", help="inspect or clear persistent FactorLab cache")
    cch.add_argument("action", choices=["stats", "clear"])
    cch.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    cch.set_defaults(func=cmd_cache)

    ma = sub.add_parser("memory-audit", help="audit factor memory coverage, snoop labels, duplicates, and tradeability")
    ma.add_argument("--path", default=None,
                    help="factor_memory.json path (default: global factor memory)")
    ma.add_argument("--write-tags", action="store_true",
                    help="write memory_status/audit_missing_fields/quality_gate labels back to the memory store")
    ma.set_defaults(func=cmd_memory_audit)

    # validate
    v = sub.add_parser("validate", help="validate a factor library")
    v.add_argument("factors", help="path to freqai_expressions_*.json")
    v.set_defaults(func=cmd_validate)

    # backtest
    b = sub.add_parser("backtest", help="walk-forward backtest")
    b.add_argument("--tag", default="default")
    b.add_argument("--train-months", type=int, default=6)
    b.add_argument("--strategy", default="ELExitATRLSCls")
    b.add_argument("--ft-config", default="user_data/config_okx_futures_backtest.json")
    b.add_argument("--model", default="lightgbm",
                    choices=["lightgbm", "xgboost", "catboost", "stacked", "ridge_classifier"],
                    help="model adapter name (must be registered in ModelRegistry)")
    b.add_argument("--anchor", default=None,
                    help="test_start anchor date YYYY-MM-DD (default = 2025-10-09)")
    b.add_argument("--num-windows", type=int, default=0,
                    help="limit walk-forward to first N windows (0 = no limit)")
    b.add_argument("--data-start", default=None,
                    help="override feasible data_start YYYY-MM-DD")
    b.add_argument("--data-end", default=None,
                    help="override feasible data_end YYYY-MM-DD")
    b.add_argument("--expressions-file", default=None,
                    help="override expressions library (default: user_data/freqai_expressions.json)")
    b.add_argument("--exit-label-period", type=int, default=0,
                    help="if >0, also train a short-horizon exit model (e.g. 6 bars); "
                         "strategy uses it for exit decisions via AGENT_EXIT_MODEL_DIR")
    b.add_argument("--datadir", default=None,
                    help="override freqtrade --datadir (useful when feathers have extra cols)")
    b.add_argument("--n-estimators", type=int, default=0,
                    help="override model n_estimators / num_boost_round (0 = default)")
    b.set_defaults(func=cmd_backtest)

    add_strategy_parsers(sub)
    add_coinglass_parsers(sub)
    add_fmz_basket_parsers(sub)

    return p

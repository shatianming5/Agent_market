"""Factor Lab — unified CLI for factor mining / validation / portfolio / deployment.

Subcommands:
  data        download raw OHLCV / funding data
  features    merge engineered features (mtf4h / xs / pair / funding / micro)
  mine        run 5-stage agentic factor mining (Lean_K2 purification + optional tensor factors)
  validate    sub-period stability + random baseline audit (explicit --start / --end required)
  factor-pnl  dollar P&L bill and per-factor contribution
  deploy      list / switch / describe factor libraries

Examples:
  # Full data bootstrap
  python scripts/factor_lab.py data okx-futures --timeframe 4h --years 3
  python scripts/factor_lab.py data funding

  # Merge Coinglass / LSR sidecar features onto 4h futures feathers
  python scripts/factor_lab.py features cg lsr --data-dir user_data/data/okx/futures --timeframe 4h

  # Run agentic mining (stops before REAL_TEST3 holdout by default)
  python scripts/factor_lab.py mine --tag exp1 --rounds 5 --factor-kind tensor

  # Validate a factor library over an explicit window
  python scripts/factor_lab.py validate user_data/freqai_expressions_exp1.json --start 2025-11-02 --end 2026-02-27

  # Deploy management
  python scripts/factor_lab.py deploy list
  python scripts/factor_lab.py deploy describe
"""
from __future__ import annotations

import argparse

from agent_market.factor_lab.cache import DEFAULT_CACHE_DIR

from .commands_data import (
    cmd_data,
    cmd_features,
    cmd_validate,
)
from .commands_mining import (
    cmd_mine,
)
from .common import FUTURES_VENUE_CHOICES, MINING_DATA_VENUE_CHOICES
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
        prog="factor_lab", description="Unified factor mining / validation / portfolio framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # data
    d = sub.add_parser("data", help="download raw data")
    d.add_argument("source", choices=["kucoin", "okx-futures", "bybit-futures", "binance-futures", "okx-universe", "funding", "coinglass", "coinglass-pro"])
    d.add_argument("--timeframe", choices=["1m", "5m", "15m", "1h", "4h", "1d"], default="4h")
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
    f.add_argument("--timeframe", default="4h", choices=["1m", "5m", "15m", "1h", "4h", "1d"],
                   help="[cg/lsr] target OHLCV timeframe (default: 4h)")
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

    # mine
    m = sub.add_parser("mine", help="iterative factor mining", allow_abbrev=False)
    m.add_argument("--tag", default="default", help="run identifier for checkpointing")
    m.add_argument("--rounds", type=int, default=50)
    m.add_argument("--top-k", type=int, default=40)
    m.add_argument("--llm-per-loop", type=int, default=6)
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
    m.add_argument("--lane", default="auto", choices=["auto", "1h", "4h", "15m_intraday", "5m_micro", "1m_micro"],
                    help="factor evaluation lane; auto follows --timeframe")
    m.add_argument("--timeframe", default="4h", choices=["1m", "5m", "15m", "1h", "4h", "1d"],
                    help="feather timeframe to load (must have data at that freq)")
    m.add_argument("--data-venue", default="okx", choices=MINING_DATA_VENUE_CHOICES,
                    help="data file convention for mining; futures venues read user_data/data/<venue>/futures/*-futures.feather")
    m.add_argument("--label-horizons", default=None,
                    help="comma-separated forward label horizons in bars; defaults from --lane")
    m.add_argument("--embargo-bars", type=int, default=0,
                    help="purged split embargo bars recorded in artifacts; 0 uses lane default")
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
                   help="directory containing OHLCV feathers")
    m.add_argument("--pairs", default="auto",
                   help="comma-separated pairs, 'auto' to discover from data-dir, or 'default'")
    m.add_argument("--eval-mode", default="composite", choices=["composite", "portfolio"],
                    help="composite/portfolio=turnover+multi-window+XS")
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
    m.add_argument("--llm-timeout", type=float, default=120.0)
    m.add_argument("--llm-retries", type=int, default=3)
    m.add_argument("--llm-max-tokens", type=int, default=0,
                   help="[llm] max completion tokens; 0 uses LLM_MAX_TOKENS or the reasoning-effort default")
    m.add_argument("--llm-reasoning-effort", default=None,
                    choices=["minimal", "low", "medium", "high", "xhigh", "max"],
                    help="[llm] optional reasoning effort for compatible models/gateways")
    m.add_argument("--purify-mode", default="off", choices=["off", "clean", "neutralized", "blend"],
                    help="optional purification score mode; off skips purification")
    m.add_argument("--purify-basis", default="lean_k2",
                    choices=["lean_k2", "lean_k1", "lean_k3", "raw"],
                    help="[purify] cross-sectional neutralization basis (default: lean_k2)")
    m.add_argument("--purify-winsor", default="mad", choices=["mad", "quantile", "iqr", "none"],
                    help="[purify] cross-sectional winsorization method")
    m.add_argument("--purify-standardize", default="zscore",
                    choices=["zscore", "rank", "rank_gaussianize", "none"],
                    help="[purify] cross-sectional factor normalization")
    m.add_argument("--purify-neutralize", default="ridge", choices=["none", "ols", "ridge"],
                    help="[purify] residualize clean factor against exposure columns")
    m.add_argument("--alpha-objective", default="blend", choices=["blend", "pure_residual"],
                    help="ranking/gate objective; pure_residual gates on neutralized residual alpha")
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
    m.add_argument("--portfolio-gate-venue", default="auto", choices=["auto", *FUTURES_VENUE_CHOICES],
                    help="[FMZ gate] execution venue; auto follows futures --data-venue; the agentic FMZ gate "
                         "runs on okx or binance only")
    m.add_argument("--portfolio-gate-min-final-equity", type=float, default=1.0,
                    help="[FMZ gate] final equity / initial equity must be above this")
    m.add_argument("--portfolio-gate-max-drawdown-pct", type=float, default=10.0,
                    help="[FMZ gate] maximum drawdown percent")
    m.add_argument("--portfolio-gate-min-trades", type=int, default=80,
                    help="[FMZ gate] minimum trade count; the agentic FMZ gate counts entries from flat")
    m.add_argument("--portfolio-gate-gross-cap", type=float, default=1.0)
    m.add_argument("--portfolio-gate-net-cap", type=float, default=1.0)
    m.add_argument("--portfolio-gate-single-pair-cap", type=float, default=1.0)
    m.add_argument("--portfolio-gate-rebalance-hours", type=int, default=48)
    m.add_argument("--portfolio-gate-rebalance-minutes", type=int, default=0,
                    help="[FMZ gate] wall-clock rebalance minutes; 0 uses hours")
    m.add_argument("--portfolio-gate-leverage-cap", type=float, default=1.0)
    m.add_argument("--no-resume", dest="resume", action="store_false", default=True)
    m.add_argument("--agent", choices=["auto", "claude", "openai"], default="auto",
                    help="[agentic] external agent; auto is the `claude` CLI and fails closed without it. claude is "
                         "confined by tool permissions to its loop directory and the probe command; openai has no tools")
    m.add_argument("--model", default="", help="[agentic] agent model (Claude model, or the OpenAI-compatible model)")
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
    m.add_argument("--factor-kind", choices=["dsl", "tensor"], default="dsl",
                    help="[agentic] tensor: the agent writes candidates.py with restricted-Python (T, N) functions "
                         "probed in batch (AST whitelist, prefix-invariance gate, batch kernel)")
    m.add_argument("--stop-before-holdout", dest="stop_before_holdout", action="store_true", default=True,
                    help="[agentic] stop after VAL3 pruning and write the frozen selection (default: True)")
    m.add_argument("--run-holdout", "--no-stop-before-holdout", dest="stop_before_holdout", action="store_false",
                    help="[agentic] also run REAL_TEST3 factor audit, dollar bill and FMZ portfolio gate")
    m.set_defaults(func=cmd_mine)

    # validate
    v = sub.add_parser("validate", help="validate a factor library")
    v.add_argument("factors", help="path to freqai_expressions_*.json")
    v.add_argument("--start", required=True, help="explicit validation window start (YYYY-MM-DD)")
    v.add_argument("--end", required=True, help="explicit validation window end (YYYY-MM-DD)")
    v.set_defaults(func=cmd_validate)

    add_strategy_parsers(sub)
    add_coinglass_parsers(sub)
    add_fmz_basket_parsers(sub)

    return p

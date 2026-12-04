"""factor_lab CLI handlers for zero-key dry_run=true shadow trading and backtest reconciliation."""
from __future__ import annotations

import json

from agent_market.factor_lab.shadow_trading import (
    DEFAULT_SHADOW_CONFIG,
    reconcile_shadow_vs_backtest,
    run_shadow_step,
)


def cmd_shadow_step(args) -> None:
    result = run_shadow_step(
        shadow_id=args.shadow_id,
        ft_config=args.ft_config,
        expressions_file=args.expressions_file,
        selected_factors_file=args.selected_factors_file,
        tag=args.tag,
        max_factors=args.max_factors,
        timeframe=args.timeframe,
        pairs=args.pairs,
        data_dir=args.data_dir,
        cg_dir=args.cg_dir,
        cg_pro_dir=args.cg_pro_dir,
        lsr_dir=args.lsr_dir,
        funding_dir=args.funding_dir,
        trading_start=args.trading_start,
        as_of=args.as_of,
        max_new_bars=args.max_new_bars,
        reset=args.reset,
        refresh_ohlcv=args.refresh_ohlcv,
        refresh_funding=args.refresh_funding,
        refresh_cg=args.refresh_cg,
        refresh_cg_pro=args.refresh_cg_pro,
        refresh_lsr=args.refresh_lsr,
        refresh_consensus_brake=args.refresh_consensus_brake,
        consensus_symbols=args.consensus_symbols,
        consensus_anchor_symbol=args.consensus_anchor_symbol,
        consensus_brake_file=args.consensus_brake_file,
        capital_usd=args.capital_usd,
        min_notional_usd=args.min_notional_usd,
        risk_profile=args.risk_profile,
        rebalance_hours=args.rebalance_hours,
        side_mode=args.side_mode,
        top_k=args.top_k,
        gross_cap=args.gross_cap,
        net_cap=args.net_cap,
        single_pair_cap=args.single_pair_cap,
        edge_mode=args.edge_mode,
        score_threshold=args.score_threshold,
        hold_score_threshold=args.hold_score_threshold,
        hold_buffer_k=args.hold_buffer_k,
        stop_mode=args.stop_mode,
        risk_per_trade=args.risk_per_trade,
        leverage_cap=args.leverage_cap,
        tau_cg_cgpro_hours=args.tau_cg_cgpro_hours,
        tau_funding_hours=args.tau_funding_hours,
        failclosed_policy=args.failclosed_policy,
        strict_sidecar_failclosed=args.strict_sidecar_failclosed,
        basis=args.basis,
        weighting=args.weighting,
        ewma_lambda=args.ewma_lambda,
        horizon_mode=args.horizon_mode,
    )
    print(json.dumps(result, indent=2, default=str))


def cmd_shadow_reconcile(args) -> None:
    result = reconcile_shadow_vs_backtest(
        args.shadow_id,
        tolerance_usd=args.tolerance_usd,
    )
    print(json.dumps(result, indent=2, default=str))
    if args.fail_on_drift and not result.get("reconciled"):
        raise SystemExit(1)


def add_shadow_parsers(sub) -> None:
    ss = sub.add_parser(
        "shadow-step",
        help="advance zero-key dry_run=true shadow trading book candle-by-candle via ELRankPortfolioLeverageStrategy",
    )
    ss.add_argument("--shadow-id", default="okx_4h_shadow")
    ss.add_argument("--ft-config", default=DEFAULT_SHADOW_CONFIG)
    ss.add_argument("--expressions-file", default=None)
    ss.add_argument("--selected-factors-file", default=None)
    ss.add_argument("--tag", default=None)
    ss.add_argument("--max-factors", type=int, default=30)
    ss.add_argument("--timeframe", default=None, choices=["1m", "5m", "15m", "1h", "4h", "1d"])
    ss.add_argument("--pairs", default=None, help="comma-separated pairs; defaults to ft-config whitelist")
    ss.add_argument("--data-dir", default=None)
    ss.add_argument("--cg-dir", default=None)
    ss.add_argument("--cg-pro-dir", default=None)
    ss.add_argument("--lsr-dir", default=None)
    ss.add_argument("--funding-dir", default=None)
    ss.add_argument("--trading-start", default=None, help="UTC start timestamp/date for shadow tracking")
    ss.add_argument("--as-of", default=None, help="optional UTC cutoff timestamp for deterministic replay/step")
    ss.add_argument("--max-new-bars", type=int, default=None)
    ss.add_argument("--reset", action="store_true", help="reset persisted shadow state/signals/orders before running")
    ss.add_argument("--refresh-ohlcv", action="store_true", help="fetch latest closed public OKX futures candles first")
    ss.add_argument("--refresh-funding", action="store_true", help="incrementally refresh OKX perpetual funding sidecar")
    ss.add_argument("--refresh-cg", action="store_true", help="incrementally refresh Coinglass sidecar when COINGLASS_API_KEY is set")
    ss.add_argument("--refresh-cg-pro", action="store_true", help="incrementally refresh Coinglass Pro sidecar when COINGLASS_API_KEY is set")
    ss.add_argument("--refresh-lsr", action="store_true", help="collect fresh LSR batch snapshot when COINGLASS_API_KEY is set")
    ss.add_argument("--refresh-consensus-brake", action="store_true", help="fetch & append causal Layer 3 KOL consensus brake snapshot")
    ss.add_argument("--consensus-symbols", default=None, help="comma-separated symbols for consensus-brake refresh")
    ss.add_argument("--consensus-anchor-symbol", default=None, help="anchor symbol for macro risk brake (default: BTC)")
    ss.add_argument("--consensus-brake-file", default=None, help="optional Layer 3 consensus brake JSON path")
    ss.add_argument("--capital-usd", type=float, default=None)
    ss.add_argument("--min-notional-usd", type=float, default=10.0)
    ss.add_argument("--risk-profile", default="unified", choices=["aggressive", "unified"])
    ss.add_argument("--rebalance-hours", type=int, default=None)
    ss.add_argument("--side-mode", default=None, choices=["both", "long", "short"])
    ss.add_argument("--top-k", type=int, default=None)
    ss.add_argument("--gross-cap", type=float, default=None)
    ss.add_argument("--net-cap", type=float, default=None)
    ss.add_argument("--single-pair-cap", type=float, default=None)
    ss.add_argument("--edge-mode", default=None, choices=["off", "rolling_ic"])
    ss.add_argument("--score-threshold", type=float, default=None)
    ss.add_argument("--hold-score-threshold", type=float, default=None)
    ss.add_argument("--hold-buffer-k", type=int, default=None)
    ss.add_argument("--stop-mode", default=None, choices=["stateful", "none"])
    ss.add_argument("--risk-per-trade", type=float, default=None)
    ss.add_argument("--leverage-cap", type=float, default=None)
    ss.add_argument("--tau-cg-cgpro-hours", type=float, default=None)
    ss.add_argument("--tau-funding-hours", type=float, default=None)
    ss.add_argument("--failclosed-policy", default=None, choices=["hold_freeze", "flatten_zero"])
    ss.add_argument("--strict-sidecar-failclosed", action="store_true", default=None)
    ss.add_argument("--basis", default=None, choices=["lean_k2", "raw", "k0", "lean_k1", "lean_k3", "n8"])
    ss.add_argument("--weighting", default=None, choices=["top_k_2", "top_k_5", "full_universe", "legacy"])
    ss.add_argument("--ewma-lambda", type=float, default=None)
    ss.add_argument("--horizon-mode", default=None, choices=["mh_decay_roll_4h_12h_24h", "mh_equal_roll_4h_12h_24h", "single_4h"])
    ss.set_defaults(func=cmd_shadow_step)

    sr = sub.add_parser(
        "shadow-reconcile",
        help="reconcile virtual shadow dollar ledger against independent batch factor-pnl backtest",
    )
    sr.add_argument("--shadow-id", default="okx_4h_shadow")
    sr.add_argument("--tolerance-usd", type=float, default=0.05)
    sr.add_argument("--fail-on-drift", action="store_true")
    sr.set_defaults(func=cmd_shadow_reconcile)

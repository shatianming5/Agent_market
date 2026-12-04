"""factor_lab CLI subparsers from rank-export through shadow-step/shadow-reconcile (rank portfolio, rank-sweep, deploy, hub, shadow)."""
from __future__ import annotations

import os

from .commands_data import (
    cmd_deploy,
    cmd_hub,
)
from .commands_mining import (
    cmd_rank_export,
    cmd_rank_backtest,
    cmd_rank_sweep,
    cmd_factor_pnl,
)
from .commands_shadow import add_shadow_parsers
from .common import FUTURES_VENUE_CHOICES, DATA_VENUE_CHOICES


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
    rb.add_argument("--start", required=True, help="explicit evaluation start date YYYY-MM-DD")
    rb.add_argument("--end", required=True, help="explicit evaluation end date YYYY-MM-DD")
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
    fp.add_argument("--start", required=True, help="explicit evaluation start date YYYY-MM-DD")
    fp.add_argument("--end", required=True, help="explicit evaluation end date YYYY-MM-DD")
    fp.add_argument("--basis", default="lean_k2", choices=["lean_k2", "lean_k1", "lean_k3", "raw", "k0", "n8"])
    fp.add_argument("--weighting", default="top_k_2", choices=["top_k_2", "full_universe", "legacy"])
    fp.add_argument("--ewma-lambda", type=float, default=0.0)
    fp.add_argument("--horizon-mode", default="mh_decay_roll_4h_12h_24h",
                    choices=["mh_decay_roll_4h_12h_24h", "single_4h"])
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
    rs.add_argument("--start", required=True, help="explicit evaluation start date YYYY-MM-DD")
    rs.add_argument("--end", required=True, help="explicit evaluation end date YYYY-MM-DD")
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

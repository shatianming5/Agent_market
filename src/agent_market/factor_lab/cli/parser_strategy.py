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
    # rank portfolio — cross-pair rank ensemble
    rx = sub.add_parser("rank-export", help="export rank-portfolio factors and per-pair feather signals")
    rx.add_argument("--tag", default="gpt54_purealpha_v2_full1000_fix1")
    rx.add_argument("--n", type=int, default=50)
    rx.add_argument("--risk-profile", default="unified", choices=["unified"])
    rx.add_argument("--venue", default="okx", choices=FUTURES_VENUE_CHOICES)
    rx.add_argument("--timeframe", default="4h", choices=["1m", "5m", "15m", "1h", "4h"])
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
                    help="minimum same-side rp_score_z required to retain an already-held pair")
    rx.add_argument("--hold-buffer-k", type=int, default=None,
                    help="extra rank slots beyond --top-k within which already-held pairs stay retained")
    rx.add_argument("--rebalance-hours", type=int, default=None)
    rx.add_argument("--rebalance-minutes", type=int, default=None,
                    help="rebalance cadence in wall-clock minutes; overrides --rebalance-hours")
    rx.add_argument("--leverage-cap", type=float, default=None)
    rx.add_argument("--exclude-pairs", default=None,
                    help="comma-separated normalized pairs to block, e.g. SOL/USDT,BTC/USDT")
    rx.add_argument("--candidate-state", default=None,
                    help="freeze factor candidates to a specific mining state JSON instead of latest checkpoint")
    rx.add_argument("--start", default=None, help="optional signal start YYYY-MM-DD")
    rx.add_argument("--end", default=None, help="optional signal end YYYY-MM-DD")
    rx.add_argument("--no-corr-recompute", action="store_true",
                    help="skip rank-series recomputation for fast diagnostics")
    rx.set_defaults(func=cmd_rank_export)

    rb = sub.add_parser("rank-backtest", help="research backtest for rank-portfolio futures signals")
    rb.add_argument("--tag", default="gpt54_purealpha_v2_full1000_fix1")
    rb.add_argument("--venue", default="okx", choices=FUTURES_VENUE_CHOICES)
    rb.add_argument("--timeframe", default="4h", choices=["1m", "5m", "15m", "1h", "4h"])
    rb.add_argument("--data-venue", default="auto", choices=DATA_VENUE_CHOICES,
                    help="feature panel venue; auto inherits lane defaults")
    rb.add_argument("--pairs", default=None,
                    help="pair universe: default, auto/all, or comma-separated pairs; default inherits mining tag config")
    rb.add_argument("--top-k", type=int, default=2)
    rb.add_argument("--gross-cap", type=float, default=1.0)
    rb.add_argument("--net-cap", type=float, default=1.0)
    rb.add_argument("--single-pair-cap", type=float, default=1.0)
    rb.add_argument("--risk-profile", default="unified", choices=["unified"])
    rb.add_argument("--n", type=int, default=50)
    rb.add_argument("--start", required=True, help="explicit evaluation start date YYYY-MM-DD")
    rb.add_argument("--end", required=True, help="explicit evaluation end date YYYY-MM-DD")
    rb.add_argument("--side-mode", default="both", choices=["both", "long", "short"])
    rb.add_argument("--score-threshold", type=float, default=0.0,
                    help="minimum abs(rp_score_z) required for new entries")
    rb.add_argument("--hold-score-threshold", type=float, default=None,
                    help="minimum same-side rp_score_z required to retain an already-held pair")
    rb.add_argument("--hold-buffer-k", type=int, default=None,
                    help="extra rank slots beyond --top-k within which already-held pairs stay retained")
    rb.add_argument("--rebalance-hours", type=int, default=48)
    rb.add_argument("--rebalance-minutes", type=int, default=None,
                    help="rebalance cadence in wall-clock minutes; overrides --rebalance-hours")
    rb.add_argument("--leverage-cap", type=float, default=1.0)
    rb.add_argument("--exclude-pairs", default=None,
                    help="comma-separated normalized pairs to block, e.g. SOL/USDT,BTC/USDT")
    rb.add_argument("--candidate-state", default=None,
                    help="freeze factor candidates to a specific mining state JSON instead of latest checkpoint")
    rb.add_argument("--no-corr-recompute", action="store_true",
                    help="skip rank-series recomputation for fast diagnostics")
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
    fp.add_argument("--timeframe", default="4h", choices=["1m", "5m", "15m", "1h", "4h", "1d"])
    fp.add_argument("--data-venue", default="auto", choices=DATA_VENUE_CHOICES,
                    help="feature panel venue; auto inherits lane defaults")
    fp.add_argument("--pairs", default=None,
                    help="pair universe: default, auto/all, or comma-separated pairs; default inherits mining tag config")
    fp.add_argument("--n", type=int, default=30, help="first N factors of the file, in file order (no selection gates)")
    fp.add_argument("--risk-profile", default="unified", choices=["unified"])
    fp.add_argument("--start", required=True, help="explicit evaluation start date YYYY-MM-DD")
    fp.add_argument("--end", required=True, help="explicit evaluation end date YYYY-MM-DD")
    fp.add_argument("--basis", default="lean_k2", choices=["lean_k2", "lean_k1", "lean_k3", "raw", "k0", "n8"])
    fp.add_argument("--weighting", default="top_k_2", choices=["top_k_2", "full_universe"])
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
    rs.add_argument("--timeframe", default="4h", choices=["1m", "5m", "15m", "1h", "4h"])
    rs.add_argument("--data-venue", default="auto", choices=DATA_VENUE_CHOICES,
                    help="feature panel venue; auto inherits lane defaults")
    rs.add_argument("--pairs", default=None,
                    help="pair universe: default, auto/all, or comma-separated pairs; default inherits mining tag config")
    rs.add_argument("--risk-profile", default="unified", choices=["unified"])
    rs.add_argument("--n", type=int, default=50)
    rs.add_argument("--start", required=True, help="explicit evaluation start date YYYY-MM-DD")
    rs.add_argument("--end", required=True, help="explicit evaluation end date YYYY-MM-DD")
    rs.add_argument("--gross-caps", default="1")
    rs.add_argument("--top-ks", default="2")
    rs.add_argument("--side-modes", default="both")
    rs.add_argument("--score-thresholds", default="0.0")
    rs.add_argument("--rebalance-hours-values", default="48")
    rs.add_argument("--rebalance-minutes-values", default=None,
                    help="comma-separated rebalance cadences in wall-clock minutes; overrides hours grid")
    rs.add_argument("--leverage-cap", type=float, default=1.0)
    rs.add_argument("--single-pair-cap", type=float, default=None)
    rs.add_argument("--net-cap", type=float, default=None)
    rs.add_argument("--exclude-pairs", default=None,
                    help="comma-separated normalized pairs to block, e.g. SOL/USDT,BTC/USDT")
    rs.add_argument("--candidate-state", default=None,
                    help="freeze factor candidates to a specific mining state JSON instead of latest checkpoint")
    rs.add_argument("--no-corr-recompute", action="store_true",
                    help="skip rank-series recomputation for fast diagnostics")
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

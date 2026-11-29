"""CLI handlers and subparsers for Coinglass / LSR / KOL consensus modules."""
from __future__ import annotations

import json
from pathlib import Path

from agent_market.factor_lab import consensus_overlay, lsr_collector
from agent_market.factor_lab.paths import DEFAULT_PAIRS


def cmd_lsr_collect(args) -> None:
    pairs = args.pairs or ",".join(DEFAULT_PAIRS)
    out = lsr_collector.collect_lsr_batch_snapshot(
        pairs=pairs,
        mode=args.mode,
        lsr_dir=Path(args.lsr_dir) if args.lsr_dir else None,
        chunk_size=args.chunk_size,
    )
    print(json.dumps(out, indent=2, default=str))


def cmd_lsr_ranking(args) -> None:
    out = lsr_collector.fetch_filtered_lsr_ranking(
        mode=args.mode,
        sort=args.sort,
        order=args.order,
        limit=args.limit,
        max_pages=args.max_pages,
        min_total_notional_usd=args.min_total_notional_usd,
        min_side_notional_usd=args.min_side_notional_usd,
        min_traders=args.min_traders,
        require_positive_oi_mcap=not args.allow_zero_oi_mcap,
    )
    print(json.dumps(out, indent=2, default=str))


def cmd_consensus_brake(args) -> None:
    fetched = consensus_overlay.fetch_consensus_signals(symbols=args.symbols)
    brake = consensus_overlay.compute_macro_risk_brake(
        fetched,
        anchor_symbol=args.anchor_symbol,
        max_age_hours=args.max_age_hours,
        max_cut=args.max_cut,
        min_scale=args.min_scale,
    )
    result = {
        "brake": brake.to_dict(),
        "requested_symbols": fetched.get("requested_symbols", []),
        "missing_symbols": fetched.get("missing_symbols", []),
        "signals": fetched.get("signals", {}),
    }
    if args.with_funding_arb:
        arb = consensus_overlay.fetch_funding_arbitrage_candidates(
            allowed_exchanges=args.allowed_exchanges,
            min_leg_oi_usd=args.min_leg_oi_usd,
        )
        result["funding_arbitrage"] = {
            "source": arb["source"],
            "unit_verified": arb["unit_verified"],
            "total_raw": arb["total_raw"],
            "top_candidates": arb["candidates"][: int(args.arb_top_n)],
        }
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


def add_coinglass_parsers(sub) -> None:
    lc = sub.add_parser("lsr-collect", help="collect batch LSR smart-money/whale snapshots into local feathers")
    lc.add_argument("--pairs", default=None, help="comma-separated pairs (default: DEFAULT_PAIRS)")
    lc.add_argument("--mode", default="trader", choices=["trader", "whale"])
    lc.add_argument("--lsr-dir", default=None, help="override destination feather directory (default: user_data/data/lsr)")
    lc.add_argument("--chunk-size", type=int, default=10, help="symbols per /api/lsr/signals batch (1..10)")
    lc.set_defaults(func=cmd_lsr_collect)

    lr = sub.add_parser("lsr-ranking", help="fetch denoised LSR anomaly ranking (filtering small-denominator & equity-perp noise)")
    lr.add_argument("--mode", default="trader", choices=["trader", "whale"])
    lr.add_argument("--sort", default="delta_30m_abs")
    lr.add_argument("--order", default="desc", choices=["desc", "asc"])
    lr.add_argument("--limit", type=int, default=50, help="per-page size 1..50")
    lr.add_argument("--max-pages", type=int, default=2)
    lr.add_argument("--min-total-notional-usd", type=float, default=5_000_000.0)
    lr.add_argument("--min-side-notional-usd", type=float, default=250_000.0)
    lr.add_argument("--min-traders", type=int, default=80)
    lr.add_argument("--allow-zero-oi-mcap", action="store_true", help="include non-crypto/equity perps with oi_mcap_ratio == 0")
    lr.set_defaults(func=cmd_lsr_ranking)

    cb = sub.add_parser("consensus-brake", help="evaluate KOL macro consensus net-exposure risk brake (+ optional funding arb scan)")
    cb.add_argument("--symbols", default="BTC,ETH,SOL,DOGE,BNB")
    cb.add_argument("--anchor-symbol", default="BTC")
    cb.add_argument("--max-age-hours", type=float, default=26.0)
    cb.add_argument("--max-cut", type=float, default=0.6)
    cb.add_argument("--min-scale", type=float, default=0.30)
    cb.add_argument("--with-funding-arb", action="store_true")
    cb.add_argument("--allowed-exchanges", default="OKX,Binance,Bybit")
    cb.add_argument("--min-leg-oi-usd", type=float, default=1_000_000.0)
    cb.add_argument("--arb-top-n", type=int, default=10)
    cb.set_defaults(func=cmd_consensus_brake)

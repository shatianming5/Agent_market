"""CLI handlers and subparsers for the FMZ altcoin basket strategy (FMZ 554997)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from agent_market.factor_lab.fmz_basket import backtest, pack, raw_pull
from agent_market.factor_lab.paths import LAB_STATE

OUT_DIR = LAB_STATE / "fmz_basket"  # under artifacts/, which git ignores: packs and built sources must not be committed
EXINFO_NAME = "bn_www_exinfo.json"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _window_sec(args) -> tuple[int, int]:
    begin, end = backtest.iso_to_sec(args.begin), backtest.iso_to_sec(args.end)
    if end <= begin:
        raise SystemExit(f"--end {args.end} must be after --begin {args.begin}")
    return begin, end


def cmd_fmz_basket_pull(args) -> None:
    begin, end = _window_sec(args)
    out = raw_pull.pull_raw(Path(args.like), Path(args.out), begin * 1000, end * 1000, dry_run=args.dry_run)
    print(json.dumps(out, indent=2))


def cmd_fmz_basket_build(args) -> None:
    raw_root = Path(args.raw_root)
    exinfo = Path(args.exinfo) if args.exinfo else raw_root / EXINFO_NAME
    pack_b64, counts = pack.build_pack(raw_root, exinfo, backtest.iso_to_sec(args.begin))
    source = pack.build_source(pack_b64)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pack.b64").write_text(pack_b64, encoding="ascii")
    (out_dir / "strategy_with_pack.py").write_bytes(source.encode("utf-8"))
    print(json.dumps({**counts, "pack": str(out_dir / "pack.b64"), "pack_chars": len(pack_b64), "pack_sha256": _sha256(pack_b64),
                      "source": str(out_dir / "strategy_with_pack.py"), "source_bytes": len(source.encode("utf-8")),
                      "source_sha256": _sha256(source)}, indent=2))


def cmd_fmz_basket_backtest(args) -> None:
    _window_sec(args)
    pack_b64 = Path(args.pack).read_text(encoding="ascii").strip()
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    unknown = sorted(set(groups) - set(backtest.GROUPS))
    if unknown:
        raise SystemExit(f"unknown groups {unknown}; choose from {list(backtest.GROUPS)}")
    out = Path(args.out) if args.out else OUT_DIR / f"backtest_{args.begin[:10]}_{args.end[:10]}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    for group in groups:
        rec = backtest.run_group(pack_b64, group, args.begin, args.end)
        results[group] = rec
        out.write_text(json.dumps(results, ensure_ascii=False))  # after every group: a later failure keeps the earlier runs
        sm, ds = rec["smoothness"], rec["daily_spread"]
        print(json.dumps({"group": group, "valid": rec["integrity"]["valid"], "profit": rec["profit"],
                          "max_drawdown": rec["max_drawdown"], "orders": rec["orders"], "errors": rec["errors"],
                          "sharpe_ann": sm.get("sharpe_ann"), "r2_log_equity": sm.get("r2_log_equity"),
                          "top3_days_share_pct": ds.get("top3_days_share_pct"), "days_up": ds.get("days_up"),
                          "days_down": ds.get("days_down"), "days_flat": ds.get("days_flat"),
                          "first_half_net": ds.get("first_half_net"), "second_half_net": ds.get("second_half_net"),
                          "wall_sec": rec["wall_sec"]}), flush=True)
    print(f"results: {out}")
    bad = [g for g, r in results.items() if not r["integrity"]["valid"]]
    if bad:
        raise SystemExit(f"integrity check failed for {bad}: these runs stopped early and their numbers do not count")


def add_fmz_basket_parsers(sub) -> None:
    fb = sub.add_parser("fmz-basket", help="FMZ strategy 554997 (altcoin perpetual basket): raw data, data pack, FMZ backtests",
                        description="FMZ strategy 554997: pull raw data, build the data pack and the FMZ source, run the 4-group "
                                    "FMZ backtest. Results on 2026-09-01..2026-11-29 are in-sample.")
    fsub = fb.add_subparsers(dest="fmz_basket_cmd", required=True)

    pl = fsub.add_parser("pull", help="pull raw Coinglass / Binance files for a time window",
                         description="Fetch again, for [begin, end), every {kind}_{sym}.json found under a reference raw root. "
                                     "Needs COINGLASS_API_KEY in .env; paced at 10 requests per 60 s; skips files already there.")
    pl.add_argument("--like", required=True, help="reference raw root whose file list is mirrored (sub-folders "
                                                  + ", ".join(pack.RAW_FOLDERS) + ")")
    pl.add_argument("--out", required=True, help="raw root to write (same sub-folders); keep it outside git")
    pl.add_argument("--begin", required=True, help="window start, UTC, e.g. 2026-02-20T00:00:00Z")
    pl.add_argument("--end", required=True, help="window end (exclusive), UTC, e.g. 2026-09-01T00:00:00Z")
    pl.add_argument("--dry-run", action="store_true", help="only count the files to pull; no request is sent")
    pl.set_defaults(func=cmd_fmz_basket_pull)

    bd = fsub.add_parser("build", help="build the data pack and the FMZ source from a raw root",
                         description="Raw root -> pack.b64 and strategy_with_pack.py (the source to save on FMZ). "
                                     "Both carry paid data: do not commit them.")
    bd.add_argument("--raw-root", required=True, help="raw root with sub-folders " + ", ".join(pack.RAW_FOLDERS))
    bd.add_argument("--exinfo", default=None, help=f"Binance futures exchangeInfo JSON (default: <raw-root>/{EXINFO_NAME})")
    bd.add_argument("--begin", default=backtest.IN_SAMPLE_BEGIN,
                    help="backtest window start, UTC: a coin delisted before it is left out (default: %(default)s)")
    bd.add_argument("--out-dir", default=str(OUT_DIR), help="where to write pack.b64 and strategy_with_pack.py (default: %(default)s)")
    bd.set_defaults(func=cmd_fmz_basket_build)

    bt = fsub.add_parser("backtest", help="run the 4-group FMZ backtest and compute its metrics",
                         description="Run each group on FMZ's cloud backtester (one at a time; waits while the account's single "
                                     "slot is busy), check that the run reached the window end, and write curve and metrics to JSON. "
                                     "Needs ~/.config/fmz/mcp.json. Groups: std, stress (3x slippage, higher taker fee), "
                                     "strict / loose (entry score lines +-0.03, risk per trade x0.85 / x1.15).")
    bt.add_argument("--pack", default=str(OUT_DIR / "pack.b64"), help="pack file written by `fmz-basket build` (default: %(default)s)")
    bt.add_argument("--begin", default=backtest.IN_SAMPLE_BEGIN, help="window start, UTC (default: %(default)s, in-sample)")
    bt.add_argument("--end", default=backtest.IN_SAMPLE_END, help="window end, UTC (default: %(default)s, in-sample)")
    bt.add_argument("--groups", default=",".join(backtest.GROUPS), help="comma-separated groups to run (default: %(default)s)")
    bt.add_argument("--out", default=None, help="results JSON (default: <artifacts>/factor_lab/fmz_basket/backtest_<begin>_<end>.json)")
    bt.set_defaults(func=cmd_fmz_basket_backtest)

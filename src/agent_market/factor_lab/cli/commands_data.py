"""factor_lab CLI handlers: data, features, validate, reports, cache, memory audit, backtest, deploy, rl, combo, hub."""
from __future__ import annotations

import json
import os
from pathlib import Path

from agent_market import paths as repo_paths
from agent_market.factor_lab import data, features, validation, backtest, deploy, combo_ga, rl, reporting, okx_universe
from agent_market.factor_lab.cache import cache_inventory, clear_cache
from agent_market.factor_memory import audit_factor_memory_path

ROOT = repo_paths.REPO_ROOT  # same repo root scripts/factor_lab.py computes from its own path


# ============================================================
# Subcommand handlers
# ============================================================

def cmd_data(args):
    if args.source == "kucoin":
        end = args.end or "2026-04-18"
        start = args.start
        if not start and args.years:
            from datetime import datetime, timedelta
            start = (datetime.strptime(end, "%Y-%m-%d") - timedelta(days=args.years * 365)).strftime("%Y-%m-%d")
        start = start or "2023-04-12"
        data.download_kucoin(timeframe=args.timeframe, start=start, end=end, pairs=args.pairs, sleep_s=args.sleep)
    elif args.source == "okx-futures":
        pairs = args.pairs
        pair_start_dates = None
        if args.universe:
            universe_pairs, universe_starts = okx_universe.manifest_pairs_and_starts(args.universe)
            if pairs:
                selected = [part.strip() for part in str(pairs).replace(";", ",").split(",") if part.strip()]
                pairs = selected
                pair_start_dates = {pair: universe_starts[pair] for pair in selected if pair in universe_starts}
            else:
                pairs = universe_pairs
                pair_start_dates = universe_starts
        if args.aux_only:
            print(json.dumps(data.prepare_okx_futures_auxiliary(data_dir=Path(args.data_dir) if args.data_dir else data.OKX_FUTURES_DIR, timeframe=args.timeframe), indent=2))
        else:
            data.download_okx_futures(
                start=args.start or "2025-04-12",
                end=args.end or "2026-04-12",
                timeframe=args.timeframe,
                pairs=pairs,
                sleep_s=args.sleep,
                data_dir=Path(args.data_dir) if args.data_dir else data.OKX_FUTURES_DIR,
                pair_start_dates=pair_start_dates,
            )
    elif args.source == "bybit-futures":
        if args.aux_only:
            raise SystemExit("--aux-only only applies to okx-futures")
        data.download_bybit_futures(
            start=args.start or "2025-04-12",
            end=args.end or "2026-04-12",
            timeframe=args.timeframe,
            pairs=args.pairs,
            sleep_s=args.sleep,
            data_dir=Path(args.data_dir) if args.data_dir else data.BYBIT_FUTURES_DIR,
        )
    elif args.source == "binance-futures":
        if args.aux_only:
            raise SystemExit("--aux-only only applies to okx-futures")
        data.download_binance_futures(
            start=args.start or "2025-04-12",
            end=args.end or "2026-04-12",
            timeframe=args.timeframe,
            pairs=args.pairs,
            sleep_s=args.sleep,
            data_dir=Path(args.data_dir) if args.data_dir else data.BINANCE_FUTURES_DIR,
        )
    elif args.source == "okx-universe":
        if args.universe:
            path = okx_universe.write_okx_universe_manifest(
                args.universe,
                full_history_start=args.full_history_start,
                top_n=args.top_n,
            )
            payload = okx_universe.load_okx_universe_manifest(path)
            print(json.dumps({
                "path": str(path),
                "name": payload.get("name"),
                "pair_count": payload.get("pair_count"),
                "spot_matched_count": payload.get("spot_matched_count"),
                "min_list_date": payload.get("min_list_date"),
                "max_list_date": payload.get("max_list_date"),
            }, indent=2))
        else:
            paths = okx_universe.build_default_okx_universe_manifests(full_history_start=args.full_history_start)
            print(json.dumps([str(path) for path in paths], indent=2))
    elif args.source == "funding":
        data.download_funding(start=args.start or "2023-04-12", end=args.end or "2026-04-18")
    elif args.source == "coinglass":
        from agent_market.factor_lab import coinglass_history
        res = coinglass_history.download_coinglass_history(
            pairs=args.pairs,
            timeframe=args.timeframe,
            exchange=args.exchange,
            start=args.start,
            end=args.end,
            cg_dir=Path(args.data_dir) if args.data_dir else None,
            sleep_s=args.sleep,
        )
        print(json.dumps(res, indent=2))
    elif args.source == "coinglass-pro":
        from agent_market.factor_lab import coinglass_history
        res = coinglass_history.download_coinglass_pro_history(
            pairs=args.pairs,
            timeframe=args.timeframe,
            start=args.start,
            end=args.end,
            out_dir=Path(args.data_dir) if args.data_dir else None,
        )
        print(json.dumps(res, indent=2))


def cmd_features(args):
    kinds = args.kinds
    if "all" in kinds: kinds = ["mtf4h", "xs", "pair", "funding", "micro", "ohlcv_micro"]
    feature_kwargs = {"pairs": args.pairs, "data_dir": args.data_dir}
    if "mtf4h" in kinds:
        print("=== merge mtf4h ==="); r = features.merge_mtf4h(**feature_kwargs)
        for k, v in r.items(): print(f"  {k}: {v}")
    if "xs" in kinds:
        print("\n=== merge cross-sectional ==="); r = features.merge_cross_sectional(**feature_kwargs)
        for k, v in r.items(): print(f"  {k}: {v}")
    if "pair" in kinds:
        print("\n=== merge pair-relative ===")
        r = features.merge_pair_relative(
            reference_pairs=args.pair_reference,
            beta_window=args.pair_beta_window,
            **feature_kwargs,
        )
        for k, v in r.items(): print(f"  {k}: {v}")
    if "funding" in kinds:
        print("\n=== merge funding ==="); r = features.merge_funding(**feature_kwargs)
        for k, v in r.items(): print(f"  {k}: {v}")
    if "micro" in kinds:
        print("\n=== merge micro ==="); r = features.merge_micro(**feature_kwargs)
        for k, v in r.items(): print(f"  {k}: {v}")
    if "ohlcv_micro" in kinds:
        print("\n=== merge ohlcv_micro ==="); r = features.merge_ohlcv_micro(**feature_kwargs)
        for k, v in r.items(): print(f"  {k}: {v}")
    if "cg" in kinds:
        from agent_market.factor_lab import coinglass_history
        print("\n=== merge coinglass (OI / funding / liquidation) ===")
        r = coinglass_history.merge_coinglass_features(
            pairs=args.pairs,
            data_dir=args.data_dir,
            cg_dir=getattr(args, "cg_dir", None),
            timeframe=getattr(args, "timeframe", "1h") or "1h",
            include_mtf4h=not getattr(args, "no_cg_mtf4h", False),
        )
        for k, v in r.items(): print(f"  {k}: {v}")
    if "lsr" in kinds:
        from agent_market.factor_lab import lsr_collector
        print("\n=== merge lsr snapshots ===")
        r = lsr_collector.merge_lsr_features(
            pairs=args.pairs,
            data_dir=args.data_dir,
            lsr_dir=getattr(args, "lsr_dir", None),
            timeframe=getattr(args, "timeframe", "1h") or "1h",
            max_staleness_hours=getattr(args, "lsr_max_staleness_hours", 12.0),
        )
        for k, v in r.items(): print(f"  {k}: {v}")
    if "microstructure" in kinds:
        if not args.microstructure_parquet or not args.microstructure_target:
            raise SystemExit("--microstructure-parquet and --microstructure-target are required for kind=microstructure")
        print("\n=== merge microstructure parquet → 1h feather ===")
        out = features.merge_microstructure_parquet(
            features_parquet=Path(args.microstructure_parquet),
            target_feather=Path(args.microstructure_target),
            symbol=str(args.microstructure_symbol) if args.microstructure_symbol else None,
            agg=str(args.microstructure_agg),
            prefix=str(args.microstructure_prefix or ""),
        )
        print(out)


def cmd_features_restore(args):
    tf = getattr(args, "timeframe", "1h") or "1h"
    if args.kind == "cg":
        from agent_market.factor_lab import coinglass_history
        print(json.dumps(coinglass_history.restore_coinglass_backup(pairs=args.pairs, data_dir=args.data_dir, timeframe=tf), indent=2))
        return
    if args.kind == "lsr":
        from agent_market.factor_lab import lsr_collector
        print(json.dumps(lsr_collector.restore_lsr_backup(pairs=args.pairs, data_dir=args.data_dir, timeframe=tf), indent=2))
        return
    features.restore_backups(kind=args.kind, pairs=args.pairs, data_dir=args.data_dir)


def cmd_validate(args):
    r = validation.validate(Path(args.factors))
    print(f"\nValidation JSON: {json.dumps(r, indent=2)}")


def cmd_factor_report(args):
    result = reporting.factor_report(
        tag=args.tag,
        n=args.n,
        purify_mode=args.purify_mode,
        purify_winsor=args.purify_winsor,
        purify_standardize=args.purify_standardize,
        purify_neutralize=args.purify_neutralize,
        purify_exposures=args.purify_exposures,
        timeframe=args.timeframe,
        label_bars=args.label_bars,
        label_mode=args.label_mode,
        pair_reference=args.pair_reference,
        data_dir=args.data_dir,
        data_venue=args.data_venue,
        pairs=args.pairs,
        score_mode=args.score_mode,
        cache_dir=args.cache_dir,
        no_cache=args.no_cache,
    )
    print(json.dumps(result, indent=2))


def cmd_exposure_report(args):
    result = reporting.exposure_report(
        tag=args.tag,
        n=args.n,
        purify_mode=args.purify_mode,
        purify_winsor=args.purify_winsor,
        purify_standardize=args.purify_standardize,
        purify_neutralize=args.purify_neutralize,
        purify_exposures=args.purify_exposures,
        timeframe=args.timeframe,
        label_bars=args.label_bars,
        label_mode=args.label_mode,
        pair_reference=args.pair_reference,
        data_dir=args.data_dir,
        data_venue=args.data_venue,
        pairs=args.pairs,
        score_mode=args.score_mode,
        cache_dir=args.cache_dir,
        no_cache=args.no_cache,
        attribution_mode=args.attribution_mode,
        attribution_max_dates=args.attribution_max_dates,
        attribution_max_exposures=args.attribution_max_exposures,
    )
    print(json.dumps(result, indent=2))


def cmd_cache(args):
    if args.action == "stats":
        print(json.dumps(cache_inventory(args.cache_dir), indent=2))
    elif args.action == "clear":
        print(json.dumps(clear_cache(args.cache_dir), indent=2))


def cmd_memory_audit(args):
    path = repo_paths.resolve_repo_path(args.path) if args.path else repo_paths.global_factor_memory_path()
    result = audit_factor_memory_path(path, write_tags=bool(args.write_tags))
    print(json.dumps(result, indent=2, default=str))


def cmd_backtest(args):
    from datetime import datetime as _dt
    anchor = _dt.strptime(args.anchor, "%Y-%m-%d") if args.anchor else None
    data_start = _dt.strptime(args.data_start, "%Y-%m-%d") if args.data_start else None
    data_end = _dt.strptime(args.data_end, "%Y-%m-%d") if args.data_end else None
    kwargs = {}
    if data_start is not None: kwargs["data_start"] = data_start
    if data_end is not None: kwargs["data_end"] = data_end
    model_params = None
    if args.n_estimators > 0:
        # Use default LGB params but override the tree count knobs
        base = json.loads(json.dumps(backtest.DEFAULT_BASE_CFG))
        model_params = dict(base['model']['params'])
        model_params['n_estimators'] = args.n_estimators
        model_params['num_boost_round'] = args.n_estimators
    results = backtest.run_walkforward(
        tag=args.tag, train_months=args.train_months,
        strategy=args.strategy, ft_config=args.ft_config,
        model_name=args.model,
        model_params=model_params,
        test_start_anchor=anchor,
        num_windows=args.num_windows if args.num_windows > 0 else None,
        expressions_file=args.expressions_file,
        exit_label_period=(args.exit_label_period if args.exit_label_period > 0 else None),
        datadir=args.datadir,
        **kwargs,
    )
    out = ROOT / "artifacts" / f"walkforward_{args.tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nResults saved: {out}")


def cmd_deploy(args):
    if args.action == "list":
        for lib in deploy.list_factor_libs():
            marker = "⭐" if lib.get("is_current") else "  "
            print(f"{marker} {lib['name']:<50} factors={lib.get('factors','?'):>4}  "
                  f"v={lib.get('version','?'):<15}  {lib.get('meta','')[:40]}")
    elif args.action == "current":
        print(json.dumps(deploy.current_deployment(), indent=2))
    elif args.action == "switch":
        r = deploy.switch_to(args.name)
        print(f"Deployed {r['n_factors']} factors from {r['deployed_from']}")
    elif args.action == "describe":
        print(json.dumps(deploy.describe(args.name), indent=2, default=str))


def cmd_rl(args):
    pairs = args.pairs.split(",") if args.pairs else None
    if args.action == "bc-pretrain":
        from agent_market.factor_lab import rl_bc
        summary = rl_bc.pretrain(
            tag=args.tag, expressions_file=args.expressions,
            timeframe=args.timeframe, epochs=args.bc_epochs,
        )
        print(json.dumps(summary, indent=2, default=str))
        return
    if args.action == "bc-eval":
        from agent_market.factor_lab import rl_bc
        summary = rl_bc.evaluate_bc(
            tag=args.tag, timerange_start=args.timerange_start,
            timerange_end=args.timerange_end,
            expressions_file=args.expressions, timeframe=args.timeframe,
        )
        print(json.dumps(summary, indent=2, default=str))
        return
    if args.action == "train":
        summary = rl.train(
            tag=args.tag,
            expressions_file=args.expressions,
            timeframe=args.timeframe,
            total_timesteps=args.timesteps,
            window_size=args.window_size,
            reward_profile=args.reward_profile,
            env_class=args.env_class,
            algo_class=args.algo_class,
            pairs=pairs,
            policy=args.policy,
        )
    else:
        summary = rl.evaluate(
            tag=args.tag,
            timerange_start=args.timerange_start,
            timerange_end=args.timerange_end,
            expressions_file=args.expressions,
            timeframe=args.timeframe,
            window_size=args.window_size,
            reward_profile=args.reward_profile,
            env_class=args.env_class,
        )
    print()
    print(json.dumps(summary, indent=2, default=str))


def cmd_combo(args):
    summary = combo_ga.run(
        combo_size=args.combo_size, pool_size=args.pool_size,
        min_abs_ic=args.min_abs_ic,
        population=args.population, generations=args.generations,
        novelty_gate=args.jaccard_gate, dedupe_gate=args.dedupe_gate,
        timeframe=args.timeframe,
        seed=args.seed,
        tag=args.tag, export_top_n=args.top_n,
        require_clean=not args.include_snooped,
    )
    print()
    print(json.dumps(summary, indent=2, default=str)[:800])


def cmd_hub(args):
    from agent_market.factor_hub import Client
    from agent_market.factor_hub import migrate as _migrate

    client = Client(db_path=args.db)

    if args.action == "init":
        path = client.init_db()
        print(f"Factor Hub DB initialized at {path}")
        if args.migrate:
            summary = _migrate.migrate_all(client, status="active")
            print(json.dumps(summary, indent=2, default=str))

    elif args.action == "migrate":
        client.init_db()
        if args.paths:
            summary = {"files": 0, "inserted": 0, "skipped": 0, "errors": 0, "per_file": []}
            for raw in args.paths:
                p = Path(raw)
                files = _migrate.discover_libraries([p]) if p.is_dir() else ([p] if p.is_file() else [])
                for f in files:
                    r = _migrate.migrate_file(client, f, status="active")
                    summary["files"] += 1
                    summary["inserted"] += r["inserted"]
                    summary["skipped"] += r["skipped"]
                    summary["errors"] += r["errors"]
                    summary["per_file"].append({"file": str(f),
                                                 **{k: r[k] for k in ("inserted", "skipped", "errors")}})
        else:
            summary = _migrate.migrate_all(client, status="active")
        print(json.dumps(summary, indent=2, default=str))

    elif args.action == "stats":
        client.init_db()
        print(json.dumps(client.stats(), indent=2))

    elif args.action == "serve":
        if args.db: os.environ["FACTOR_HUB_DB"] = args.db
        import uvicorn
        from agent_market.factor_hub.server import create_app
        app = create_app(db_path=args.db)
        uvicorn.run(app, host=args.host, port=args.port)

    elif args.action == "ui":
        import subprocess
        ui_module = ROOT / "src" / "agent_market" / "factor_hub" / "ui.py"
        env = os.environ.copy()
        if args.db: env["FACTOR_HUB_DB"] = args.db
        subprocess.run(
            ["streamlit", "run", str(ui_module),
             "--server.port", str(args.port), "--server.headless", "true"],
            env=env, check=False,
        )

    elif args.action == "query":
        client.init_db()
        rows = client.query(
            status=args.status or None, category=args.category, origin=args.origin,
            ic_gt=args.ic_gt, metric_name=args.metric, limit=args.limit,
        )
        for r in rows:
            metric_val = r.get("latest_metric")
            if metric_val is None:
                metric_val = client.latest_metric(int(r["id"]), args.metric)
            metric_str = f"{metric_val:+.3f}" if isinstance(metric_val, (int, float)) else "   -  "
            print(f"#{r['id']:>4}  {args.metric}={metric_str}  {r['status']:<10} "
                  f"{r['origin']:<32}  {r['name'][:30]:<30}  {r['expression'][:60]}")

    elif args.action in ("sync", "deploy-from-json"):
        client.init_db()
        target = args.paths[0] if args.paths else None
        r = deploy.sync_to_hub(
            name=target, activate=not args.no_activate,
            deployment_name=args.deployment_name,
            notes=args.notes,
        )
        print(json.dumps(r, indent=2, default=str))

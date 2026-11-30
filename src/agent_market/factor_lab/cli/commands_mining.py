"""factor_lab CLI handlers: mine, mine-export, mine-lean-gate, rank-export/backtest/sweep, lean-*."""
from __future__ import annotations

import json

from agent_market.factor_lab import mining, rank_portfolio, lean_bridge, mine_lean_gate
from agent_market.factor_lab.timeframes import bps_to_rate, normalize_lane, parse_label_horizons, primary_label_horizon


def _parse_date_range_arg(raw: str | None, *, name: str) -> tuple[str, str] | None:
    if raw in (None, ""):
        return None
    text = str(raw).strip()
    if ":" in text:
        start, end = text.split(":", 1)
    elif "," in text:
        start, end = text.split(",", 1)
    else:
        raise SystemExit(f"{name} must use START:END or START,END")
    start = start.strip()
    end = end.strip()
    if not start or not end:
        raise SystemExit(f"{name} must include both START and END")
    if start >= end:
        raise SystemExit(f"{name} start must be before end")
    return start, end


def _parse_val_windows_arg(raw: str | None) -> tuple[tuple[str, str], ...] | None:
    if raw in (None, ""):
        return None
    windows: list[tuple[str, str]] = []
    for i, part in enumerate(str(raw).split(";"), start=1):
        part = part.strip()
        if not part:
            continue
        parsed = _parse_date_range_arg(part, name=f"--val-windows item {i}")
        if parsed is not None:
            windows.append(parsed)
    if not windows:
        raise SystemExit("--val-windows must include at least one START:END window")
    return tuple(windows)


def cmd_mine(args):
    lane_tf = args.timeframe
    if str(args.lane or "auto") not in {"auto", "1h"} and str(args.timeframe or "1h") == "1h":
        lane_tf = None
    lane = normalize_lane(args.lane, timeframe=lane_tf)
    label_horizons = parse_label_horizons(args.label_horizons, default=lane.label_horizons)
    fee_rate = bps_to_rate(args.fee_bps) if args.fee_bps is not None else float(args.fee_rate)
    slippage = bps_to_rate(args.slippage_bps) if args.slippage_bps is not None else float(args.slippage)
    label_period = primary_label_horizon(label_horizons, default=lane.label_horizons)
    train = _parse_date_range_arg(args.train, name="--train")
    oos = _parse_date_range_arg(args.oos, name="--oos")
    train3 = _parse_date_range_arg(args.train3, name="--train3")
    val3 = _parse_date_range_arg(args.val3, name="--val3")
    real_test3 = _parse_date_range_arg(args.real_test3, name="--real-test3")
    val_windows = _parse_val_windows_arg(args.val_windows)
    if val_windows is None and val3 is not None:
        val_windows = (val3,)
    cfg = mining.MiningConfig(
        rounds=args.rounds, top_k=args.top_k,
        llm_per_loop=args.llm_per_loop, py_per_loop=args.py_per_loop,
        ic_gate=args.ic_gate, sign_gate=args.sign_gate,
        novelty_gate=args.novelty_gate,
        hard_corr_gate=args.hard_corr_gate,
        soft_corr_penalty_start=args.soft_corr_penalty_start,
        max_same_family_in_top40=args.max_same_family_in_top40,
        max_same_signature=args.max_same_signature,
        checkpoint_every=args.checkpoint_every,
        **({"train": train} if train is not None else {}),
        **({"oos": oos} if oos is not None else {}),
        **({"train3": train3} if train3 is not None else {}),
        **({"val3": val3} if val3 is not None else {}),
        **({"real_test3": real_test3} if real_test3 is not None else {}),
        **({"val_windows": val_windows} if val_windows is not None else {}),
        use_llm=args.llm, llm_required=args.llm_required,
        llm_timeout=args.llm_timeout, llm_retries=args.llm_retries,
        llm_max_tokens=args.llm_max_tokens,
        llm_reasoning_effort=args.llm_reasoning_effort,
        timeframe=lane.timeframe,
        evaluation_lane=lane.lane,
        data_venue=args.data_venue,
        label_horizons=label_horizons,
        label_period=label_period,
        embargo_bars=args.embargo_bars or lane.embargo_bars,
        micro_data_quality=args.micro_data_quality,
        eval_mode=args.eval_mode,
        xs_weight=args.xs_weight,
        turnover_weight=args.turnover_weight,
        stability_mode=args.stability_mode,
        fee_rate=fee_rate,
        slippage=slippage,
        label_mode=args.label_mode,
        pair_reference=args.pair_reference,
        data_dir=args.data_dir,
        pairs=args.pairs,
        seed_file=args.seed_file,
        purify_mode=args.purify_mode,
        purify_winsor=args.purify_winsor,
        purify_standardize=args.purify_standardize,
        purify_neutralize=args.purify_neutralize,
        purify_exposures=args.purify_exposures,
        alpha_objective=args.alpha_objective,
        prompt_profile=args.prompt_profile,
        llm_filter_low_coverage=not args.llm_no_feature_filter,
        llm_min_feature_coverage=args.llm_min_feature_coverage,
        llm_min_feature_rows=args.llm_min_feature_rows,
        cache_dir=args.cache_dir,
        no_cache=args.no_cache,
        lean_gate_every=args.lean_gate_every,
        lean_gate_fail_fast=args.lean_gate_fail_fast,
        lean_gate_force=not args.lean_gate_no_force,
        lean_gate_n=args.lean_gate_n,
        lean_gate_venue=args.lean_gate_venue,
        lean_gate_data_venue=args.lean_gate_data_venue,
        lean_gate_start=args.lean_gate_start,
        lean_gate_end=args.lean_gate_end,
        lean_gate_bin=args.lean_gate_bin,
        lean_gate_timeout=args.lean_gate_timeout,
        lean_gate_data_root=args.lean_gate_data_root,
        lean_gate_required_status=args.lean_gate_required_status,
        lean_gate_min_final_equity=args.lean_gate_min_final_equity,
        lean_gate_max_drawdown_pct=args.lean_gate_max_drawdown_pct,
        lean_gate_min_trades=args.lean_gate_min_trades,
        lean_gate_rank_top_k=args.lean_gate_rank_top_k,
        lean_gate_gross_cap=args.lean_gate_gross_cap,
        lean_gate_net_cap=args.lean_gate_net_cap,
        lean_gate_single_pair_cap=args.lean_gate_single_pair_cap,
        lean_gate_side_mode=args.lean_gate_side_mode,
        lean_gate_score_threshold=args.lean_gate_score_threshold,
        lean_gate_hold_score_threshold=args.lean_gate_hold_score_threshold,
        lean_gate_hold_buffer_k=args.lean_gate_hold_buffer_k,
        lean_gate_stop_mode=args.lean_gate_stop_mode,
        lean_gate_rebalance_hours=args.lean_gate_rebalance_hours,
        lean_gate_rebalance_minutes=args.lean_gate_rebalance_minutes,
        lean_gate_risk_per_trade=args.lean_gate_risk_per_trade,
        lean_gate_leverage_cap=args.lean_gate_leverage_cap,
        lean_gate_recompute_corr=args.lean_gate_recompute_corr,
        workflow_mode=not args.legacy_loop,
        agent=args.agent,
        agent_model=args.model,
        opencode_mode=args.opencode_mode,
        hermes_provider=args.hermes_provider,
        hermes_reasoning_effort=args.hermes_reasoning_effort,
        hermes_toolsets=args.hermes_toolsets,
        hermes_yolo=args.hermes_yolo,
        max_turns=args.max_turns,
        stale_timeout=args.stale_timeout,
        portfolio_gate=args.portfolio_gate,
        export_n=args.export_n,
        export_corr_gate=args.export_corr_gate,
        holdout_min_pass_rate=args.holdout_min_pass_rate,
        capital_usd=args.capital_usd,
        min_notional_usd=args.min_notional_usd,
        prune_vampire_factors=not args.no_prune_vampires,
        factor_kind=args.factor_kind,
        stop_before_holdout=args.stop_before_holdout,
    )
    survivors = mining.mine(cfg, tag=args.tag, resume=args.resume)
    print(f"\n[mining] final: {len(survivors)} survivors")
    for i, s in enumerate(sorted(survivors, key=lambda x: mining._portfolio_key(x, "portfolio"), reverse=True)[:10]):  # noqa: SLF001
        if args.alpha_objective == "pure_residual":
            print(
                f"  #{i+1} neutral_ic={s.neutralized_ic:+.4f} residual={s.residual_ic_ratio:.2f} "
                f"r2={s.exposure_r2:.2f} sig={s.sign_agree} [{s.origin}]  {s.expression[:80]}"
            )
        else:
            print(f"  #{i+1} ic={s.oos_ic:+.3f} sig={s.sign_agree}/10 [{s.origin}]  {s.expression[:80]}")


def cmd_mine_export(args):
    out = mining.export_top(
        tag=args.tag,
        n=args.n,
        diverse=args.diverse,
        corr_gate=args.corr_gate,
        score_mode=args.score_mode,
        family_max=args.family_max,
        timeframe=args.timeframe,
        evaluation_lane=args.lane,
        data_venue=args.data_venue,
        label_horizons=args.label_horizons,
        eval_mode=args.eval_mode,
        label_mode=args.label_mode,
        pair_reference=args.pair_reference,
        data_dir=args.data_dir,
        pairs=args.pairs,
        purify_mode=args.purify_mode,
        purify_winsor=args.purify_winsor,
        purify_standardize=args.purify_standardize,
        purify_neutralize=args.purify_neutralize,
        purify_exposures=args.purify_exposures,
        cache_dir=args.cache_dir,
        no_cache=args.no_cache,
    )
    print(f"Wrote {out}")
    if args.diverse:
        from agent_market.factor_lab.paths import USER_DATA
        print(f"Wrote {USER_DATA / f'factor_diversity_report_{args.tag}.json'}")


def _rank_gate_kwargs_from_args(args):
    return {
        "top_k": args.top_k,
        "gross_cap": args.gross_cap,
        "net_cap": args.net_cap,
        "single_pair_cap": args.single_pair_cap,
        "risk_profile": args.risk_profile,
        "side_mode": args.side_mode,
        "min_abs_score_z": args.score_threshold,
        "hold_score_threshold": args.hold_score_threshold,
        "hold_buffer_k": args.hold_buffer_k,
        "stop_mode": args.stop_mode,
        "rebalance_hours": args.rebalance_hours,
        "rebalance_minutes": args.rebalance_minutes,
        "risk_per_trade": args.risk_per_trade,
        "leverage_cap": args.leverage_cap,
        "edge_mode": args.edge_mode,
        "edge_lookback_hours": args.edge_lookback_hours,
        "edge_min_periods": args.edge_min_periods,
        "edge_deadband": args.edge_deadband,
        "pair_edge_leverage": args.pair_edge_leverage,
        "pair_edge_deadband": args.pair_edge_deadband,
        "pair_edge_strong_ic": args.pair_edge_strong_ic,
        "pair_edge_very_strong_ic": args.pair_edge_very_strong_ic,
        "pair_edge_weak_cap": args.pair_edge_weak_cap,
        "pair_edge_min_entry_ic": args.pair_edge_min_entry_ic,
        "pair_edge_min_hold_ic": args.pair_edge_min_hold_ic,
        "regime_mode": args.regime_mode,
        "regime_min_edge_ic": args.regime_min_edge_ic,
        "regime_min_pair_edge_ic": args.regime_min_pair_edge_ic,
        "regime_min_pair_count": args.regime_min_pair_count,
        "regime_short_max_market_mom_24h": args.regime_short_max_market_mom_24h,
        "regime_short_max_market_mom_72h": args.regime_short_max_market_mom_72h,
        "regime_max_market_atr_pct": args.regime_max_market_atr_pct,
        "short_max_mom_24h": args.short_max_mom_24h,
        "short_max_mom_72h": args.short_max_mom_72h,
        "long_min_mom_24h": args.long_min_mom_24h,
        "max_entry_atr_pct": args.max_entry_atr_pct,
        "short_max_market_mom_24h": args.short_max_market_mom_24h,
        "short_max_market_mom_72h": args.short_max_market_mom_72h,
        "short_max_market_ma_gap": args.short_max_market_ma_gap,
        "short_exit_mom_24h": args.short_exit_mom_24h,
        "short_exit_mom_72h": args.short_exit_mom_72h,
        "short_exit_market_mom_24h": args.short_exit_market_mom_24h,
        "short_exit_market_ma_gap": args.short_exit_market_ma_gap,
        "exclude_pairs": args.exclude_pairs,
        "recompute_corr": not args.no_corr_recompute,
    }


def cmd_mine_lean_gate(args):
    result = mine_lean_gate.run_mine_lean_gate(
        tag=args.tag,
        n=args.n,
        candidate_state=args.candidate_state,
        run_id=args.run_id,
        output=args.output,
        rank_tag=args.rank_tag,
        venue=args.venue,
        timeframe=args.timeframe,
        data_venue=args.data_venue,
        pairs=args.pairs,
        start=args.start,
        end=args.end,
        lean_bin=args.lean_bin,
        lean_timeout=args.lean_timeout,
        lean_data_root=args.lean_data_root,
        lean_required_status=args.lean_required_status,
        min_final_equity=args.min_final_equity,
        max_drawdown_pct=args.max_drawdown_pct,
        min_trades=args.min_trades,
        force=args.force,
        rank_kwargs=_rank_gate_kwargs_from_args(args),
    )
    print(json.dumps(result, indent=2, default=str))
    if result.get("status") != mine_lean_gate.STATUS_PASSED and not args.no_fail_on_reject:
        raise SystemExit(2)


def cmd_rank_export(args):
    summary = rank_portfolio.rank_export(
        tag=args.tag,
        n=args.n,
        risk_profile=args.risk_profile,
        venue=args.venue,
        timeframe=args.timeframe,
        data_venue=args.data_venue,
        start=args.start,
        end=args.end,
        top_k=args.top_k,
        gross_cap=args.gross_cap,
        net_cap=args.net_cap,
        single_pair_cap=args.single_pair_cap,
        side_mode=args.side_mode,
        min_abs_score_z=args.score_threshold,
        hold_score_threshold=args.hold_score_threshold,
        hold_buffer_k=args.hold_buffer_k,
        stop_mode=args.stop_mode,
        rebalance_hours=args.rebalance_hours,
        rebalance_minutes=args.rebalance_minutes,
        risk_per_trade=args.risk_per_trade,
        leverage_cap=args.leverage_cap,
        edge_mode=args.edge_mode,
        edge_lookback_hours=args.edge_lookback_hours,
        edge_min_periods=args.edge_min_periods,
        edge_deadband=args.edge_deadband,
        pair_edge_leverage=args.pair_edge_leverage,
        pair_edge_deadband=args.pair_edge_deadband,
        pair_edge_strong_ic=args.pair_edge_strong_ic,
        pair_edge_very_strong_ic=args.pair_edge_very_strong_ic,
        pair_edge_weak_cap=args.pair_edge_weak_cap,
        pair_edge_min_entry_ic=args.pair_edge_min_entry_ic,
        pair_edge_min_hold_ic=args.pair_edge_min_hold_ic,
        regime_mode=args.regime_mode,
        regime_min_edge_ic=args.regime_min_edge_ic,
        regime_min_pair_edge_ic=args.regime_min_pair_edge_ic,
        regime_min_pair_count=args.regime_min_pair_count,
        regime_short_max_market_mom_24h=args.regime_short_max_market_mom_24h,
        regime_short_max_market_mom_72h=args.regime_short_max_market_mom_72h,
        regime_max_market_atr_pct=args.regime_max_market_atr_pct,
        short_max_mom_24h=args.short_max_mom_24h,
        short_max_mom_72h=args.short_max_mom_72h,
        long_min_mom_24h=args.long_min_mom_24h,
        max_entry_atr_pct=args.max_entry_atr_pct,
        short_max_market_mom_24h=args.short_max_market_mom_24h,
        short_max_market_mom_72h=args.short_max_market_mom_72h,
        short_max_market_ma_gap=args.short_max_market_ma_gap,
        short_exit_mom_24h=args.short_exit_mom_24h,
        short_exit_mom_72h=args.short_exit_mom_72h,
        short_exit_market_mom_24h=args.short_exit_market_mom_24h,
        short_exit_market_ma_gap=args.short_exit_market_ma_gap,
        exclude_pairs=args.exclude_pairs,
        candidate_state=args.candidate_state,
        recompute_corr=not args.no_corr_recompute,
    )
    print(json.dumps(summary, indent=2, default=str))


def cmd_rank_backtest(args):
    result = rank_portfolio.rank_backtest(
        tag=args.tag,
        venue=args.venue,
        timeframe=args.timeframe,
        data_venue=args.data_venue,
        pairs=args.pairs,
        top_k=args.top_k,
        gross_cap=args.gross_cap,
        net_cap=args.net_cap,
        single_pair_cap=args.single_pair_cap,
        risk_profile=args.risk_profile,
        n=args.n,
        start=args.start,
        end=args.end,
        side_mode=args.side_mode,
        min_abs_score_z=args.score_threshold,
        hold_score_threshold=args.hold_score_threshold,
        hold_buffer_k=args.hold_buffer_k,
        stop_mode=args.stop_mode,
        rebalance_hours=args.rebalance_hours,
        rebalance_minutes=args.rebalance_minutes,
        risk_per_trade=args.risk_per_trade,
        leverage_cap=args.leverage_cap,
        edge_mode=args.edge_mode,
        edge_lookback_hours=args.edge_lookback_hours,
        edge_min_periods=args.edge_min_periods,
        edge_deadband=args.edge_deadband,
        pair_edge_leverage=args.pair_edge_leverage,
        pair_edge_deadband=args.pair_edge_deadband,
        pair_edge_strong_ic=args.pair_edge_strong_ic,
        pair_edge_very_strong_ic=args.pair_edge_very_strong_ic,
        pair_edge_weak_cap=args.pair_edge_weak_cap,
        pair_edge_min_entry_ic=args.pair_edge_min_entry_ic,
        pair_edge_min_hold_ic=args.pair_edge_min_hold_ic,
        regime_mode=args.regime_mode,
        regime_min_edge_ic=args.regime_min_edge_ic,
        regime_min_pair_edge_ic=args.regime_min_pair_edge_ic,
        regime_min_pair_count=args.regime_min_pair_count,
        regime_short_max_market_mom_24h=args.regime_short_max_market_mom_24h,
        regime_short_max_market_mom_72h=args.regime_short_max_market_mom_72h,
        regime_max_market_atr_pct=args.regime_max_market_atr_pct,
        short_max_mom_24h=args.short_max_mom_24h,
        short_max_mom_72h=args.short_max_mom_72h,
        long_min_mom_24h=args.long_min_mom_24h,
        max_entry_atr_pct=args.max_entry_atr_pct,
        short_max_market_mom_24h=args.short_max_market_mom_24h,
        short_max_market_mom_72h=args.short_max_market_mom_72h,
        short_max_market_ma_gap=args.short_max_market_ma_gap,
        short_exit_mom_24h=args.short_exit_mom_24h,
        short_exit_mom_72h=args.short_exit_mom_72h,
        short_exit_market_mom_24h=args.short_exit_market_mom_24h,
        short_exit_market_ma_gap=args.short_exit_market_ma_gap,
        exclude_pairs=args.exclude_pairs,
        candidate_state=args.candidate_state,
        recompute_corr=not args.no_corr_recompute,
    )
    print(json.dumps(result, indent=2, default=str))


def cmd_factor_pnl(args):
    from agent_market.factor_lab.factor_pnl import run_factor_pnl

    report = run_factor_pnl(
        tag=args.tag, expressions_file=args.expressions_file, candidate_state=args.candidate_state,
        capital_usd=args.capital_usd, min_notional_usd=args.min_notional_usd, venue=args.venue,
        timeframe=args.timeframe, data_venue=args.data_venue, pairs=args.pairs, n=args.n,
        risk_profile=args.risk_profile, start=args.start, end=args.end, fee_rate=args.fee_rate,
        slippage=args.slippage, out_dir=args.out_dir, top_k=args.top_k, gross_cap=args.gross_cap,
        net_cap=args.net_cap, single_pair_cap=args.single_pair_cap, side_mode=args.side_mode,
        min_abs_score_z=args.score_threshold, hold_score_threshold=args.hold_score_threshold,
        hold_buffer_k=args.hold_buffer_k, stop_mode=args.stop_mode,
        rebalance_hours=args.rebalance_hours, rebalance_minutes=args.rebalance_minutes,
        leverage_cap=args.leverage_cap,
    )
    p = report["portfolio"]
    print(f"portfolio net ${p['net_pnl_usd']:,.2f} = gross ${p['gross_pnl_usd']:,.2f} - fee ${p['fee_usd']:,.2f} "
          f"- slippage ${p['slippage_usd']:,.2f} - funding ${p['funding_cost_usd']:,.2f}; "
          f"max dd ${p['max_drawdown_usd']:,.2f}")
    print(f"{'name':<6} {'standalone_net':>15} {'marginal_net':>13}  pnl_verdict  expression")
    for r in report["factors"]:
        print(f"{r['name']:<6} {r['standalone_net_pnl_usd']:>15,.2f} {r['marginal_net_usd']:>13,.2f}  "
              f"{r['pnl_verdict']:<11}  {r['expression'][:60]}")
    print(f"-> {report['output']}")

def cmd_lean_export(args):
    manifest = lean_bridge.export_project(
        rank_artifact=args.rank_artifact,
        output=args.output,
        timeframe=args.timeframe,
        data_root=args.data_root,
    )
    print(json.dumps(manifest, indent=2, default=str))


def cmd_lean_backtest(args):
    result = lean_bridge.run_lean_backtest(
        lean_project=args.lean_project,
        lean_bin=args.lean_bin,
        timeout=args.timeout,
    )
    print(json.dumps(result, indent=2, default=str))


def cmd_lean_compare(args):
    report = lean_bridge.compare_results(
        rank_artifact=args.rank_artifact,
        lean_result=args.lean_result,
        output=args.output,
        timeframe=args.timeframe,
    )
    print(json.dumps(report, indent=2, default=str))


def cmd_rank_sweep(args):
    gross_caps = [float(x) for x in str(args.gross_caps).split(",") if str(x).strip()]
    top_ks = [int(x) for x in str(args.top_ks).split(",") if str(x).strip()]
    side_modes = [str(x).strip() for x in str(args.side_modes).split(",") if str(x).strip()]
    score_thresholds = [float(x) for x in str(args.score_thresholds).split(",") if str(x).strip()]
    rebalance_hours_values = [int(x) for x in str(args.rebalance_hours_values).split(",") if str(x).strip()]
    rebalance_minutes_values = [int(x) for x in str(args.rebalance_minutes_values).split(",") if str(x).strip()] if args.rebalance_minutes_values else None
    result = rank_portfolio.rank_sweep(
        tag=args.tag,
        venue=args.venue,
        timeframe=args.timeframe,
        data_venue=args.data_venue,
        pairs=args.pairs,
        risk_profile=args.risk_profile,
        n=args.n,
        start=args.start,
        end=args.end,
        gross_caps=gross_caps,
        top_ks=top_ks,
        net_cap=args.net_cap,
        side_modes=side_modes,
        score_thresholds=score_thresholds,
        rebalance_hours_values=rebalance_hours_values,
        rebalance_minutes_values=rebalance_minutes_values,
        risk_per_trade=args.risk_per_trade,
        leverage_cap=args.leverage_cap,
        single_pair_cap=args.single_pair_cap,
        edge_mode=args.edge_mode,
        edge_lookback_hours=args.edge_lookback_hours,
        edge_min_periods=args.edge_min_periods,
        edge_deadband=args.edge_deadband,
        pair_edge_leverage=args.pair_edge_leverage,
        pair_edge_deadband=args.pair_edge_deadband,
        pair_edge_strong_ic=args.pair_edge_strong_ic,
        pair_edge_very_strong_ic=args.pair_edge_very_strong_ic,
        pair_edge_weak_cap=args.pair_edge_weak_cap,
        pair_edge_min_entry_ic=args.pair_edge_min_entry_ic,
        pair_edge_min_hold_ic=args.pair_edge_min_hold_ic,
        regime_mode=args.regime_mode,
        regime_min_edge_ic=args.regime_min_edge_ic,
        regime_min_pair_edge_ic=args.regime_min_pair_edge_ic,
        regime_min_pair_count=args.regime_min_pair_count,
        regime_short_max_market_mom_24h=args.regime_short_max_market_mom_24h,
        regime_short_max_market_mom_72h=args.regime_short_max_market_mom_72h,
        regime_max_market_atr_pct=args.regime_max_market_atr_pct,
        short_max_mom_24h=args.short_max_mom_24h,
        short_max_mom_72h=args.short_max_mom_72h,
        long_min_mom_24h=args.long_min_mom_24h,
        max_entry_atr_pct=args.max_entry_atr_pct,
        short_max_market_mom_24h=args.short_max_market_mom_24h,
        short_max_market_mom_72h=args.short_max_market_mom_72h,
        short_max_market_ma_gap=args.short_max_market_ma_gap,
        short_exit_mom_24h=args.short_exit_mom_24h,
        short_exit_mom_72h=args.short_exit_mom_72h,
        short_exit_market_mom_24h=args.short_exit_market_mom_24h,
        short_exit_market_ma_gap=args.short_exit_market_ma_gap,
        exclude_pairs=args.exclude_pairs,
        candidate_state=args.candidate_state,
        recompute_corr=not args.no_corr_recompute,
    )
    print(json.dumps(result, indent=2, default=str))

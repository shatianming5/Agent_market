"""Five-stage agentic factor-mining workflow (default for ``factor_lab.py mine``).

1. prepare   - lane/window checks, agent resolution, pre-holdout panel (REAL_TEST3 cut off) and its search
               view (``agent_probe.search_view``: rows before val3[0] minus the embargo, TRAIN3 only).
2. generate  - per loop, an external agent reads prepare.json/prompt.md, probes, writes candidates.json.
3. evaluate  - candidates are re-probed in-process on the search view (agent claims are ignored); near-misses get
               one directed repair; rejections become FactorMemory failure cards for the next loop.
4. holdout   - one in-process VAL3 look: survivors re-scored on TRAIN3 + VAL3 must pass the same gates with the
               same IC sign on both; diverse export and VAL3 dollar-ledger pruning of fee_vampire / loser
               factors freeze ``selected``, which is emptied unless what is kept nets positive USD on VAL3
               (gate val3_net_pnl); a non-empty selection then passes or fails the REAL_TEST3 factor audit and portfolio gate (FMZ backtest). A REAL_TEST3
               dollar bill (holdout_factor_pnl) is exported for reading only.
5. publish   - only when every gate passes, all of ``selected``: freqai_expressions_<tag>.json and
               FactorHub. Otherwise run-local diagnostics, status gate_failed, RuntimeError.

FactorMemory only ever receives search-period (TRAIN3) numbers: Stage 3 failure cards, and the factor cards of
the frozen ``selected`` (dated at the pre-holdout cut, since being selected is a VAL3 outcome), written before
REAL_TEST3 is read and the same whether the holdout then passes or fails. The knowledge page (``knowledge``) is
filed in Stage 3 and holds only what the agent wrote there.
"""
from __future__ import annotations

import json
import shutil
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from agent_market import paths as repo_paths
from agent_market.factor_memory import FactorMemoryStore, _factor_signature

from . import agent_miner, agent_probe, factor_pnl, holdout_audit, knowledge, mining, tensor_factor
from .cache import stable_hash
from .mining_state import CandidateRecord, MiningConfig
from .paths import USER_DATA

TARGET_COL = "__fwd_ret__"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _prepare_config(cfg: MiningConfig) -> None:
    lane = mining._effective_lane(cfg)  # noqa: SLF001
    cfg.evaluation_lane = lane.lane
    cfg.timeframe = lane.timeframe
    cfg.label_horizons = mining._effective_label_horizons(cfg)  # noqa: SLF001
    cfg.embargo_bars = mining._effective_embargo_bars(cfg)  # noqa: SLF001
    cfg.label_period = mining.primary_label_horizon(cfg.label_horizons, default=lane.label_horizons)
    # The workflow is locked to TRAIN3 + VAL3 composite evaluation with exposure diagnostics.
    cfg.eval_mode = "composite"
    cfg.workflow_mode = True  # recorded in its checkpoints: tells them apart from the legacy loop's on a resume
    if str(cfg.purify_mode or "off") == "off":
        cfg.purify_mode = "neutralized"


def _record(row: Mapping[str, str], res: Mapping[str, Any], origin: str, loop: int) -> CandidateRecord:
    cand = CandidateRecord(
        expression=str(res["expression"]), origin=origin, loop_found=loop,
        train_ic=float(res["train_ic"]), oos_ic=float(res["oos_ic"]), sign_agree=int(res["sign_agree"]),
        combined=float(res["fitness"]), xs_ic=float(res["xs_ic"]), turnover=float(res["turnover"]),
        cost_mult=float(res["cost_mult"]), stability_ic=float(res["oos_ic"]), fitness=float(res["fitness"]),
        raw_ic=float(res["raw_ic"]), clean_ic=float(res["clean_ic"]), neutralized_ic=float(res["neutralized_ic"]),
        residual_ic_ratio=float(res["residual_ic_ratio"]), exposure_r2=float(res["exposure_r2"]),
        max_exposure_corr=float(res["max_exposure_corr"]), exposure_count=int(res["exposure_count"]),
        hypothesis=str(row.get("hypothesis") or ""), orthogonality_claim=str(row.get("orthogonality_claim") or ""),
    )
    return mining.annotate_diversity(cand)


def _failure_card(tag: str, cfg: MiningConfig, pairs: Sequence[str], *, expression: str, reasons: Sequence[str],
                  stage: str, loop: int, metrics: Mapping[str, Any], name: str = "") -> Dict[str, Any]:
    sig = _factor_signature(expression=expression, timeframe=cfg.timeframe, universe=list(pairs), target_col=TARGET_COL)
    return {
        "failure_id": f"{stage}:{sig[:24]}",
        "run_id": tag,
        "name": name or expression[:60],
        "signature": sig,
        "category": "factor_mining",
        "subcategory": ",".join(reasons),
        "timeframe": cfg.timeframe,
        "universe": list(pairs),
        "detail": {"expression": expression, "loop": loop, "stage": stage, "reasons": list(reasons),
                   "timeframe": cfg.timeframe,
                   "metrics": {k: metrics.get(k) for k in ("oos_ic", "raw_ic", "neutralized_ic", "exposure_r2",
                                                           "residual_ic_ratio", "sign_agree", "max_corr_to_pool")
                                if k in metrics}},
        "repair_recipe": dict(metrics.get("repair_hints") or agent_probe.repair_hints(reasons, metrics)),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "search_cut": str(holdout_audit.search_cut(cfg)),  # the search saw no data from this instant on
    }


def _run_loop(loop: int, *, root: Path, agent: str, tag: str, cfg: MiningConfig, search_cfg: MiningConfig, panel,
              prepared: Dict[str, Any], pairs: Sequence[str], survivors: List[CandidateRecord], evaluated: set,
              store: FactorMemoryStore, rejection_stats: Mapping[str, int]) -> Counter:
    """One agent round on the search view (``panel`` and ``search_cfg`` from ``agent_probe.search_view``): every
    number the agent, the repair prompt, the pool and FactorMemory get from here is TRAIN3-only."""
    ldir = agent_miner.loop_dir(root, loop)
    tensor = cfg.factor_kind == "tensor"
    cpath = ldir / ("candidates.py" if tensor else "candidates.json")
    kpath = ldir / "knowledge.md"
    seed = knowledge.seed(agent_miner.loop_dir(root, loop - 1) / "knowledge.md", cfg)
    ctx = agent_miner.write_context(
        ldir, tag=tag, loop=loop, cfg=search_cfg, survivors=survivors,
        memory=agent_miner.memory_examples(store, cfg), rejection_stats=rejection_stats, knowledge=seed, **prepared,
    )
    resumed = cpath.exists()  # the agent's turn is not run again: keep the page it left
    if not resumed:
        kpath.write_text(seed, encoding="utf-8")
    text = "" if resumed else agent_miner.run_agent(agent, ldir, (ldir / "prompt.md").read_text(encoding="utf-8"), cfg)
    try:
        rows = (tensor_factor.load_candidates(cpath) if tensor
                else agent_miner.read_candidates(cpath, response_text=text))
    except (RuntimeError, ValueError, json.JSONDecodeError, OSError, SyntaxError):
        if "Reached max turns" not in text:
            raise
        cpath.unlink(missing_ok=True)
        print(f"[workflow] loop {loop}: hit max_turns before writing valid candidates.json; continuing with 0 candidates",
              flush=True)
        rows = []
    prober = agent_probe.Prober(ctx, panel=panel, cfg=search_cfg)
    fresh = [row for row in rows if row["expression"] not in evaluated]
    if tensor:  # one batch: AST + prefix gate per variant, then the kernel; no directed repair (near_miss is False)
        pending = list(zip(fresh, prober.probe_tensor(fresh)))
    else:
        pending = [(row, prober.probe(row["expression"])) for row in fresh]
    evaluated.update(r["expression"] for r, _ in pending)
    near = [p for p in pending if p[1].get("near_miss")]
    if near:
        row, res = max(near, key=lambda p: abs(float(p[1].get("raw_ic", 0.0))))
        repaired = agent_miner.repair_near_miss(agent, ldir, res, row, ctx, cfg)
        if repaired and repaired["expression"] not in evaluated:
            evaluated.add(repaired["expression"])
            pending.append((repaired, prober.probe(repaired["expression"])))
    # The only write into the knowledge store, and it copies what the agent wrote: this run has read no REAL_TEST3
    # row yet, and nothing from the holdout stage is ever added to a page. It relies on every agent `mine` can
    # start being confined to its loop directory or having no tools (agent_miner.run_agent): the page of an agent
    # that can read the disk must not be filed.
    # shortcut: the `openai` agent has no tools, so it reads the page in prompt.md but cannot update it, upgrade
    # (take the page from its reply) if that channel becomes the main one
    knowledge.file_page(kpath, seed, cfg, tag=tag, loop=loop, resumed=resumed)

    origin = f"agent:{agent}:loop{loop}"
    stats: Counter = Counter()
    failures, report = [], []
    for row, res in pending:
        if res["passes"]:
            ranks = agent_probe.pool_rank_cache(panel, [res["expression"]], search_cfg)
            dup = any(abs(mining._rank_corr(r, o)) >= float(cfg.hard_corr_gate)  # noqa: SLF001
                      for r in ranks.values() for o in prober.pool_ranks.values() if len(o) == len(r))
            if not dup:
                survivors.append(_record(row, res, origin, loop))
                prober.pool_ranks.update(ranks)
                report.append({**row, "status": "accepted", "probe": res})
                continue
            res = {**res, "passes": False, "rejection_reasons": ["duplicate_corr"]}
        stats.update(res["rejection_reasons"])
        failures.append(_failure_card(tag, cfg, pairs, expression=res["expression"], name=row.get("name", ""),
                                      reasons=res["rejection_reasons"], stage="mining", loop=loop, metrics=res))
        report.append({**row, "status": "rejected", "probe": res})
    survivors.sort(key=lambda c: mining._portfolio_key(c, "portfolio"), reverse=True)  # noqa: SLF001
    del survivors[int(cfg.top_k):]
    store.merge_payload({"failure_cards": failures})
    store.save()
    _write_json(ldir / "evaluation.json", {"loop": loop, "candidates": report, "rejection_stats": dict(stats)})
    mining.save_state(tag, loop, survivors, evaluated, cfg, rejection_summary={"last_loop": dict(stats)})
    print(f"[workflow] loop {loop}: {len(rows)} proposed, {sum(r['status'] == 'accepted' for r in report)} accepted, "
          f"{len(survivors)} survivors", flush=True)
    return stats


BILL_KEYS = ("net_pnl_usd", "gross_pnl_usd", "fee_usd", "slippage_usd", "funding_cost_usd", "max_drawdown_usd",
             "trades")


def _holdout_dollars(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {"holdout_standalone_net_usd": row["standalone_net_pnl_usd"],
            "holdout_marginal_net_usd": row["marginal_net_usd"], "holdout_gross_usd": row["standalone_gross_pnl_usd"],
            "holdout_friction_usd": row["standalone_total_friction_usd"],
            "holdout_max_dd_usd": row["standalone_max_drawdown_usd"], "pnl_verdict": row["pnl_verdict"]}


def _bill(report: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: (report.get("kept_portfolio") or report["portfolio"])[k] for k in BILL_KEYS} if report else {}


def _prune_vampires(panel: Any, selected: List[CandidateRecord], cfg: MiningConfig, wdir: Path, tag: str
                    ) -> tuple[List[CandidateRecord], Dict[str, Any]]:
    """Drop VAL3 fee_vampire / loser factors, then keep the rest only if their ensemble nets positive USD on VAL3.

    ``panel`` is the pre-holdout panel (rows < pre_holdout_cut), so no REAL_TEST3 row is ever read.
    """
    report = factor_pnl.mining_window_dollars(panel, selected, cfg, start=cfg.val3[0], end=cfg.val3[1])
    verdict = {r["expression"]: r["pnl_verdict"] for r in report["factors"]}
    kept = [c for c in selected if verdict[c.expression] not in factor_pnl.VAMPIRE_VERDICTS]
    kept_portfolio = report["portfolio"]
    if kept and kept != selected:
        signals, _, risk_cfg, _ = factor_pnl.mining_window_signals(panel, kept, cfg, start=cfg.val3[0],
                                                                   end=cfg.val3[1])
        kept_portfolio = factor_pnl.simulate_dollar_ledger(signals, risk_cfg, capital_usd=float(cfg.capital_usd),
                                                           min_notional_usd=float(cfg.min_notional_usd))
        report["kept_portfolio"] = kept_portfolio
    if not kept or float(kept_portfolio["net_pnl_usd"]) <= 0.0:
        kept = []
        report["val_net_pnl_failed"] = True
    report["pruned"] = [c.expression for c in selected if c not in kept]
    factor_pnl.write_factor_pnl(report, wdir, stem="val_factor_pnl", title=f"{tag} VAL3")
    return kept, report


# The MiningConfig fields that decide the REAL_TEST3 verdict: the data, the audit's thresholds, the purification
# behind its exposure_r2, the feature filter behind its random baseline, and the FMZ gate's venue, account and
# thresholds. The fingerprint adds the frozen selection, the panel's pairs and the gate's own factor weights and
# risk settings. Paths and timeouts change no verdict, so a run elsewhere is not a new look.
LOOK_FIELDS = (
    "timeframe", "data_venue", "label_period", "label_mode", "pair_reference",
    "holdout_min_lift", "holdout_min_pass_rate", "pure_residual_exposure_r2_gate",
    "purify_winsor", "purify_standardize", "purify_neutralize", "purify_exposures", "purify_ridge_alpha",
    "llm_filter_low_coverage", "llm_min_feature_coverage", "llm_min_feature_rows",
    "portfolio_gate_venue", "portfolio_gate_min_final_equity", "portfolio_gate_max_drawdown_pct", "portfolio_gate_min_trades",
    "capital_usd", "min_notional_usd",
)


def _record_holdout_look(tag: str, cfg: MiningConfig, selected: Sequence[CandidateRecord], pairs: Sequence[str]
                         ) -> Dict[str, Any]:
    """Append this run's look at REAL_TEST3 to the cross-tag ledger. Call it before any REAL_TEST3 row is read.

    ``look`` is how many distinct selection + settings fingerprints are recorded for this window, this run
    included; ``rows`` is every recorded holdout run on it. It only counts: nothing is refused.
    """
    def sign(x: float) -> int:
        return (x > 0) - (x < 0)

    path = repo_paths.artifacts_root() / "factor_lab" / "holdout_looks.jsonl"
    row = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tag": tag,
        "real_test3": [holdout_audit._ts(x).isoformat() for x in cfg.real_test3],  # noqa: SLF001
        "fingerprint": stable_hash({
            # The three search-period IC signs fix every direction rule the audit applies.
            "selection": [[c.expression, sign(c.raw_ic), sign(c.neutralized_ic), sign(c.oos_ic)] for c in selected],
            # What the gate replays: its factors' directions and weights (from |IC|, sign_agree, residual ratio and
            # fitness) under its risk settings, which are the portfolio_gate_* risk fields plus the RP_* variables
            # those fields do not override.
            "gate_factors": [[f.expression, f.direction, round(f.weight, 12)]
                             for f in factor_pnl.factors_from_candidates(selected)],
            "config": {**{k: getattr(cfg, k) for k in LOOK_FIELDS}, "pairs": sorted(pairs),
                       "gate_risk": asdict(factor_pnl.mining_risk_config(cfg))},
        }),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    seen = [r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())
            if r["real_test3"] == row["real_test3"]]
    return {"look": len({r["fingerprint"] for r in seen}), "rows": len(seen), "fingerprint": row["fingerprint"],
            "ledger": str(path)}


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


def _val3_filter(survivors: Sequence[CandidateRecord], *, panel, cfg: MiningConfig, prepared: Mapping[str, Any],
                 wdir: Path) -> List[CandidateRecord]:
    """Re-score the search survivors once on TRAIN3 + VAL3; keep those that pass the composite gates with the same
    IC sign on both. The records it returns carry TRAIN3 + VAL3 metrics and stay in this process (and in
    ``workflow/val3_filter.json``, outside every agent directory)."""
    if not survivors:
        return []
    prober = agent_probe.Prober({"allowed_columns": prepared["allowed_columns"], "pool": [],
                                 "feature_stats": prepared["feature_stats"]}, panel=panel, cfg=cfg)
    rows = [{"expression": c.expression, "name": f"survivor_{i}", "hypothesis": c.hypothesis,
             "orthogonality_claim": c.orthogonality_claim} for i, c in enumerate(survivors)]
    results = (prober.probe_tensor(rows) if cfg.factor_kind == "tensor"
               else [prober.probe(r["expression"]) for r in rows])
    kept, report = [], []
    for cand, row, res in zip(survivors, rows, results):
        reasons = list(res.get("rejection_reasons") or [])
        train_ic, val_ic = float(res.get("train_ic", 0.0) or 0.0), float(res.get("oos_ic", 0.0) or 0.0)
        if res.get("passes") and _sign(train_ic) * _sign(val_ic) != 1:
            reasons.append("val3_sign_flip")
        if res.get("passes") and not reasons:
            kept.append(_record(row, res, cand.origin, cand.loop_found))
        report.append({"expression": cand.expression, "kept": bool(res.get("passes")) and not reasons,
                       "reasons": reasons, "train_ic": train_ic, "val3_ic": val_ic})
    _write_json(wdir / "val3_filter.json", {"n_survivors": len(survivors), "n_kept": len(kept), "factors": report})
    print(f"[workflow] VAL3 filter: {len(kept)}/{len(survivors)} survivors kept", flush=True)
    return kept


# Loops and checkpoints written before the search moved to the TRAIN3-only view carry VAL3 numbers.
SEARCH_VIEW = "train3_only_v1"


# What decides which rows the search sees and how they are scored: a resume reuses loops and survivors only
# when they were produced under the same values. `workflow_mode`: a --legacy-loop checkpoint was scored by another
# miner, by default on an OOS window that covers REAL_TEST3. `factor_kind`: DSL and tensor loops write different candidates.
RESUME_FIELDS = ("train3", "val3", "val_windows", "real_test3", "embargo_bars", "label_period", "timeframe", "pairs",
                 "data_venue", "workflow_mode", "factor_kind")


def _check_resume(tag: str, root: Path, cfg: MiningConfig) -> None:
    """Refuse to resume a checkpoint or loops written under other windows or data than this run's, by the legacy
    loop, or unrecorded.

    Their survivors were scored on another panel, which may reach into this run's REAL_TEST3.
    """
    stored = [mining.load_state_config(tag)] if (root / "latest.json").exists() else []
    if (root / "iterations").exists():  # the loops were written by the run that last wrote prepare.json
        prepare = root / "workflow" / "prepare.json"
        stored.append(json.loads(prepare.read_text(encoding="utf-8")).get("config") or {} if prepare.exists() else {})
    now = json.loads(json.dumps(asdict(cfg), default=str))
    changed = sorted({k for old in stored for k in RESUME_FIELDS if old.get(k) != now[k]})
    prepare = root / "workflow" / "prepare.json"
    if stored and (not prepare.exists()
                   or json.loads(prepare.read_text(encoding="utf-8")).get("search_view") != SEARCH_VIEW):
        changed.append("search_view")
    if changed:
        raise ValueError(
            f"cannot resume `{tag}`: its checkpoint or loops in {root} were written with other or unrecorded "
            f"{', '.join(changed)} than this run. Pass --no-resume (they move to {root / 'superseded'}) or use a new "
            "--tag.")


def _retire_previous_result(tag: str, root: Path, *, resume: bool) -> None:
    """Once a re-run starts, the earlier run's export, summary and Hub deployment stop being the tag's result,
    and on --no-resume also its checkpoint and loops, so that no later resume picks them up.

    Nothing is deleted: the files move to ``<root>/superseded/<UTC>/`` (out of user_data, where
    ``freqai_expressions*.json`` globs would still list them, and out of ``<root>/iterations``, where the probe
    would serve them the live panel) and the Hub rows are renamed. ``workflow/`` stays: its prepare.json carries the
    tag's ``agent_sandboxed`` mark.
    """
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    # Both places the live loader looks for a tag's export: the user_data root can differ between two runs.
    paths = [repo_paths.user_data_root() / f"freqai_expressions_{tag}.json",
             USER_DATA / f"freqai_expressions_{tag}.json", root / "workflow_summary.json", root / "workflow_summary.md"]
    if not resume:
        paths += [root / "latest.json", *sorted(root.glob("state_*.json")), root / "iterations"]
    for path in paths:
        if path.exists():
            dest = root / "superseded" / stamp
            if (dest / path.name).exists():  # both user_data roots held an export of the tag: keep both
                dest = dest / "repo_user_data"
            dest.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(dest / path.name))
            print(f"[workflow] re-run of `{tag}`: moved {path} to {dest}", flush=True)
    from agent_market.factor_hub import db as hub_db

    if hub_db.DEFAULT_DB_PATH.exists():  # never create a Hub database just to retire nothing
        hub_db.init_schema()
        with hub_db.connect() as conn:
            hub_db.retire_deployments(conn, f"mine_{tag}", f".superseded_{stamp}")


def _summary_md(summary: Mapping[str, Any]) -> str:
    lines = [f"# Agentic factor workflow `{summary['tag']}`", "", f"- status: **{summary['status']}**",
             f"- agent: {summary['agent']} (agent_sandboxed: {str(summary['agent_sandboxed']).lower()})",
             f"- holdout (REAL_TEST3): {summary['real_test3']}",
             f"- pre-holdout cut: {summary['pre_holdout_cut']}", f"- survivors: {summary['n_survivors']}",
             f"- selected for audit: {summary['n_selected']}, passed factor audit: {summary['n_audit_passed']}",
             f"- portfolio gate ({summary['portfolio_gate_mode']}): {summary['portfolio_gate_status']}"]
    if summary.get("holdout_look"):
        look = summary["holdout_look"]
        lines.append(f"- REAL_TEST3 look: selection + settings set #{look['look']} tried on this window, "
                     f"{look['rows']} holdout run(s) recorded in `{look['ledger']}`")
    if summary.get("failed_gates"):
        lines.append(f"- failed gates: {', '.join(summary['failed_gates'])}")
    if summary.get("expressions_file"):
        lines.append(f"- expressions: `{summary['expressions_file']}`")
    for key, why in (("resume_dropped_lookahead", "look-ahead"),
                     ("resume_dropped_ic_sign_flip", "IC sign flip (raw against neutralized)")):
        if summary.get(key):
            lines.append(f"- dropped from the checkpoint as {why}: {', '.join(f'`{e}`' for e in summary[key])}")
    if summary.get("val_pruned"):
        lines.append(f"- VAL3 pruned (fee_vampire / loser): {', '.join(f'`{e}`' for e in summary['val_pruned'])}")
    for key, label in (("val_factor_pnl", "VAL3"), ("holdout_factor_pnl", "REAL_TEST3")):
        if summary.get(key):
            b = summary[key]
            lines.append(f"- {label} dollar bill: net ${b['net_pnl_usd']:,.2f} = gross ${b['gross_pnl_usd']:,.2f} "
                         f"- fee ${b['fee_usd']:,.2f} - slippage ${b['slippage_usd']:,.2f} "
                         f"- funding ${b['funding_cost_usd']:,.2f}; max dd ${b['max_drawdown_usd']:,.2f}")
    return "\n".join(lines) + "\n"


def run_agentic_factor_workflow(cfg: MiningConfig, *, tag: str = "default", resume: bool = True) -> List[CandidateRecord]:
    # Stage 1: prepare. Window and agent checks fail before any data is loaded.
    _prepare_config(cfg)
    holdout_audit.check_windows(cfg)
    if not 0.0 < float(cfg.holdout_min_pass_rate) <= 1.0:
        raise ValueError(f"holdout_min_pass_rate must be in (0, 1], got {cfg.holdout_min_pass_rate}")
    agent = agent_miner.resolve_agent(cfg)
    root = mining.state_dir(tag)
    if resume:
        _check_resume(tag, root, cfg)
    # Before any work: a failed or interrupted run must not leave the earlier result in place.
    _retire_previous_result(tag, root, resume=resume)
    wdir = root / "workflow"
    wdir.mkdir(parents=True, exist_ok=True)
    big, base_cols = mining.build_big(
        timeframe=cfg.timeframe, label_bars=int(cfg.label_period), label_mode=cfg.label_mode,
        pair_reference=cfg.pair_reference, data_dir=cfg.data_dir, data_venue=cfg.data_venue, pairs=cfg.pairs,
        cache_dir=cfg.cache_dir, no_cache=cfg.no_cache,
    )
    panel_path = agent_probe.run_panel_path(root)
    holdout_audit.pre_holdout_panel(big, cfg).to_feather(panel_path)
    panel = agent_probe.load_panel(panel_path)  # identical bytes to what the agent's probe reads
    # Search (agent loops, repair, pool, memory, context) sees only this view: rows before val3[0] minus the
    # embargo, validated on the last third of TRAIN3. VAL3 is scored once, in-process, after the last loop.
    search_panel, search_cfg = agent_probe.search_view(panel, cfg)
    feature_stats = mining._feature_quality_stats(search_panel, base_cols)  # noqa: SLF001
    usable = mining._llm_usable_feature_cols(base_cols, feature_stats, cfg)  # noqa: SLF001
    pairs = sorted(str(p) for p in big["__pair__"].unique())
    cut = str(holdout_audit.pre_holdout_cut(cfg))
    prepared = {
        "panel_path": panel_path, "panel_max_date": str(search_panel["date"].max()),
        "cut": str(holdout_audit.search_cut(cfg)),
        "allowed_columns": sorted(set(base_cols) | {"open", "high", "low", "close", "volume"}),
        "feature_stats": feature_stats, "usable_features": usable,
    }
    # Loops an earlier agent wrote stay in the run directory and a later resume reuses them. The mark is kept per tag,
    # --no-resume included. Every agent `mine` starts now is confined, so only an earlier run can have left `false`
    # (an agent channel without confinement, removed since), and it stays. A prepare.json written before the mark
    # existed names only the last agent, not every one that wrote loops: also `false`.
    earlier = json.loads((wdir / "prepare.json").read_text(encoding="utf-8")) if (wdir / "prepare.json").exists() else {}
    sandboxed = earlier.get("agent_sandboxed", not earlier)
    # `config` is the run's own (the probe reads it from here, outside the agent's loop directory); every other
    # field is the search view's.
    _write_json(wdir / "prepare.json", {"tag": tag, "agent": agent, "agent_sandboxed": sandboxed, "pairs": pairs,
                                        "rows": int(len(search_panel)), "search_view": SEARCH_VIEW,
                                        "config": asdict(cfg), **prepared})
    store = FactorMemoryStore(repo_paths.global_factor_memory_path())

    # Stages 2-3: agent generation + deterministic re-evaluation, checkpointed per loop.
    survivors: List[CandidateRecord] = []
    evaluated: set = set()
    start = 1
    resume_dropped: List[str] = []
    resume_flipped: List[str] = []
    state = mining.load_state(tag) if resume else None
    if state:
        start, evaluated = state[0] + 1, state[2]
        # A checkpoint from an older run can hold survivors the probe now rejects: as look-ahead, or because their
        # raw and neutralized IC, both stored in the checkpoint, have opposite signs.
        survivors = [c for c in state[1] if not agent_probe.lookahead_detail(c.expression)]
        resume_dropped = [c.expression for c in state[1] if c not in survivors]
        resume_flipped = [c.expression for c in survivors if agent_probe.ic_sign_flip(c.raw_ic, c.neutralized_ic)]
        survivors = [c for c in survivors if c.expression not in resume_flipped]
        print(f"[workflow] resumed after loop {start - 1}: {len(survivors)} survivors, "
              f"{len(resume_dropped)} dropped as look-ahead, {len(resume_flipped)} as IC sign flip", flush=True)
    stats: Mapping[str, int] = {}
    for loop in range(start, int(cfg.rounds) + 1):
        stats = _run_loop(loop, root=root, agent=agent, tag=tag, cfg=cfg, search_cfg=search_cfg, panel=search_panel,
                          prepared=prepared, pairs=pairs, survivors=survivors, evaluated=evaluated,
                          store=store, rejection_stats=stats)

    # Stage 4a: the one VAL3 look, in-process. Each search survivor is re-scored on the pre-holdout panel (TRAIN3 +
    # VAL3) and kept only if it passes the same composite gates there with the same IC sign on TRAIN3 and VAL3.
    # Nothing from it reaches a prompt, the checkpoint or FactorMemory.
    validated = _val3_filter(survivors, panel=panel, cfg=cfg, prepared=prepared, wdir=wdir)

    # Stage 4b: diverse selection on VAL3, then frozen: REAL_TEST3 results never filter
    # or reorder `selected`, they only pass or fail it as a whole.
    selected: List[CandidateRecord] = []
    if validated:
        rank_cache = agent_probe.pool_rank_cache(panel, [c.expression for c in validated], cfg)
        selected, _ = mining._select_diverse_export(  # noqa: SLF001
            validated, rank_cache, n=int(cfg.export_n), corr_gate=float(cfg.export_corr_gate), score_mode="portfolio",
            family_max=mining._family_limit_for_top_n(int(cfg.max_same_family_in_top40), int(cfg.export_n)),  # noqa: SLF001
        )
        holdout_audit.freeze_directions(selected)  # the VAL3 pruning ledger below already trades it
    val_pnl: Dict[str, Any] = {}
    if cfg.prune_vampire_factors and selected:
        selected, val_pnl = _prune_vampires(panel, selected, cfg, wdir, tag)
    if cfg.stop_before_holdout:
        _write_json(wdir / "frozen_selection.json", {
            "tag": tag, "stopped_before_holdout": True, "pre_holdout_cut": cut, "n_survivors": len(survivors),
            "n_val3_passed": len(validated),
            "selected": [asdict(c) for c in selected], "val_pruned": val_pnl.get("pruned", []),
            "val_factor_pnl": _bill(val_pnl),
        })
        print(f"[workflow] stopped before holdout: {len(selected)} frozen -> {wdir / 'frozen_selection.json'}",
              flush=True)
        return selected
    failed_gates: List[str] = []
    audit: Dict[str, Any] = {"status": holdout_audit.STATUS_FAILED, "n_passed": 0, "factors": []}
    holdout_pnl: Dict[str, Any] = {}
    look: Dict[str, Any] = {}
    if selected:
        # The frozen selection goes to memory before REAL_TEST3 is read, whatever the holdout then says: a card
        # that existed only after a pass would carry the REAL_TEST3 verdict into the next run's prompt. Its metrics
        # are the search-period (TRAIN3) ones; being selected is a VAL3 outcome, so the card is dated at the
        # pre-holdout cut and only runs whose search ends after it see it.
        search_rec = {c.expression: c for c in survivors}
        store.merge_payload({"factor_cards": [
            {"card_id": f"{tag}:{row['name']}", "name": row["name"], "expression": cand.expression,
             "hypothesis": cand.hypothesis, "timeframe": cfg.timeframe, "universe": pairs, "target_col": TARGET_COL,
             "metrics": {"weighted_score": row["fitness"], "oos_ic": row["oos_ic"],
                         "neutralized_ic": row["neutralized_ic"], "exposure_r2": row["exposure_r2"]},
             "run_id": tag, "category_tags": list(row["family_tags"]), "search_cut": cut}
            for cand, row in ((c, mining._candidate_export_row(search_rec[c.expression], i))  # noqa: SLF001
                              for i, c in enumerate(selected))
        ]})
        store.save()
        look = _record_holdout_look(tag, cfg, selected, pairs)
        audit = holdout_audit.audit_factors(big, selected, cfg, out_dir=wdir, base_feats=usable or base_cols)
        # Read-only REAL_TEST3 bill: exported, never used to filter or reorder `selected`, never sent to memory.
        holdout_pnl = factor_pnl.mining_window_dollars(big, selected, cfg, start=cfg.real_test3[0],
                                                       end=cfg.real_test3[1])
        factor_pnl.write_factor_pnl(holdout_pnl, wdir, stem="holdout_factor_pnl", title=f"{tag} REAL_TEST3")
    if not survivors:
        failed_gates.append("mining_no_survivors")
    elif not validated:
        failed_gates.append("val3_filter")
    elif not selected:
        failed_gates.append("val3_net_pnl")
    elif audit["status"] != holdout_audit.STATUS_PASSED:
        failed_gates.append("factor_audit")
    gate: Dict[str, Any] = {"mode": "fmz", "status": "skipped", "failed_gates": []}
    if not failed_gates:
        cand_state = wdir / "holdout_candidates.json"
        _write_json(cand_state, {"config": asdict(cfg), "survivors": [asdict(c) for c in selected]})
        gate = holdout_audit.run_portfolio_gate(cfg, big, selected, candidate_state=cand_state, out_dir=wdir)
        failed_gates += [f"portfolio_{g}" for g in gate["failed_gates"]]
    else:
        _write_json(wdir / "portfolio_gate.json", {**gate, "reason": f"skipped after {', '.join(failed_gates)}"})

    # Stage 5: publish or fail closed.
    summary: Dict[str, Any] = {
        "tag": tag, "agent": agent, "agent_sandboxed": sandboxed,
        "status": "passed" if not failed_gates else "gate_failed",
        "real_test3": list(cfg.real_test3), "pre_holdout_cut": cut, "loops": int(cfg.rounds),
        "n_survivors": len(survivors), "n_val3_passed": len(validated), "resume_dropped_lookahead": resume_dropped, "n_selected": len(selected), "n_audit_passed": audit["n_passed"],
        "resume_dropped_ic_sign_flip": resume_flipped,
        "portfolio_gate_mode": gate["mode"], "portfolio_gate_status": gate["status"],
        "failed_gates": failed_gates, "workflow_dir": str(wdir), "expressions_file": "",
        "val_pruned": val_pnl.get("pruned", []), "val_factor_pnl": _bill(val_pnl),
        "holdout_factor_pnl": _bill(holdout_pnl), "holdout_look": look,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if failed_gates:
        _write_json(root / "workflow_summary.json", summary)
        (root / "workflow_summary.md").write_text(_summary_md(summary), encoding="utf-8")
        raise RuntimeError(f"agentic mining `{tag}` failed closed on gates: {', '.join(failed_gates)}; "
                           f"diagnostics in {wdir}")

    audit_by_expr = {row["expression"]: row for row in audit["factors"]}
    pnl_by_expr = {row["expression"]: row for row in holdout_pnl["factors"]}
    rows = []
    for i, cand in enumerate(selected):
        audit_row = audit_by_expr[cand.expression]
        rows.append({
            **mining._candidate_export_row(cand, i),  # noqa: SLF001
            "hypothesis": cand.hypothesis, "orthogonality_claim": cand.orthogonality_claim,
            "val_ic": cand.oos_ic, "holdout_ic": cand.holdout_ic, "turnover": cand.turnover,
            "frozen_direction": cand.frozen_direction,
            "holdout_turnover": audit_row["turnover"], "holdout_exposure_r2": audit_row["exposure_r2"],
            **_holdout_dollars(pnl_by_expr[cand.expression]),
        })
    out = repo_paths.user_data_root() / f"freqai_expressions_{tag}.json"
    manifest = mining.mining_lane_manifest(cfg)
    _write_json(out, {"version": f"lab-{tag}-agentic", "workflow": "agentic", "portfolio_gate": gate["mode"],
                      "agent_sandboxed": sandboxed, "real_test3": list(cfg.real_test3), "holdout_look": look,
                      **manifest, "intraday": manifest,
                      "expressions": rows})
    from .deploy import sync_to_hub

    hub = sync_to_hub(name=str(out), activate=False, deployment_name=f"mine_{tag}",
                      notes=f"agentic workflow {tag} ({gate['mode']} gate passed on REAL_TEST3)")
    summary.update(expressions_file=str(out), n_exported=len(rows), factor_hub=hub)
    _write_json(root / "workflow_summary.json", summary)
    (root / "workflow_summary.md").write_text(_summary_md(summary), encoding="utf-8")
    print(f"[workflow] passed: exported {len(rows)} factors -> {out}", flush=True)
    return selected

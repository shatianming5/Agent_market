"""Experiment 2: two Opus tensor mining rounds, then single-track vs dual-track admission on VAL3.

    PYTHONPATH=src python scripts/experiments/exp2_dual_track.py mine <factor_lab mine args...>
    PYTHONPATH=src python scripts/experiments/exp2_dual_track.py compare <run workflow dir> [--out DIR]

``mine`` is the normal ``factor_lab.py mine`` CLI with one extra section appended to the tensor prompt
(production ``render_tensor_prompt`` is unchanged).

``compare`` reads only the saved pre-holdout panel and the run's own JSON (frozen_selection.json and
iterations/loop_*/evaluation.json); it never reads REAL_TEST3 rows, which the pre-holdout panel does not contain.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from agent_market.factor_lab import agent_miner, agent_probe, factor_pnl
from agent_market.factor_lab.agent_probe import config_from_dict
from agent_market.factor_lab.mining_state import CandidateRecord, _portfolio_gate_rank_kwargs
from agent_market.factor_lab.rank_portfolio import (
    RISK_PROFILE_AGGRESSIVE, RiskConfig, SelectedFactor, _coerce_utc_timestamp, _warmup_start_for_rank_signals)

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "artifacts/tensor_proto/exp2"
EVENT_ACTIVE_MAX = 0.35
HARD_GATE_REASONS = frozenset({"unsafe_code", "lookahead_violation", "runtime_error", "timeout"})
EXTRA_PROMPT = """
## Experiment-2 additions: mechanism breadth and sparse event factors
- Prefer about 8-12 distinct mechanisms this round, each with a small parameter grid (3-6 variants), rather than one variant per idea. Stay within the variant limit stated in the deliverable.
- Up to about a third of the variants may be sparse event factors: zero on most (date, pair) cells and non-zero only after a discrete event, such as a liquidation cascade, a funding or long/short-ratio crowding extreme, an open-interest flush, an order-book imbalance spike, or a Coinbase premium shock. Build them with comparisons, `np.where` and `ops.event_ewm`, and aim for active_frac < 0.35.
- Orient every event factor so that a higher value means a higher expected forward return.
- Event factors will usually fail the IC gates in the probe table and may later appear under "Avoid these". That is expected. Keep them and judge them by the net dollars they add to the always-on book; do not delete them for failing IC gates, and do not let them crowd out always-on candidates.
"""


def run_mine(argv: list[str]) -> None:
    from agent_market.factor_lab.cli import main

    base = agent_miner.render_tensor_prompt
    agent_miner.render_tensor_prompt = lambda ctx, knowledge="": base(ctx, knowledge) + EXTRA_PROMPT
    sys.argv = ["factor_lab.py", *argv]
    main()


# ---------------------------------------------------------------- compare

def event_pool(evaluations: list[dict], track1_exprs: set[str]) -> list[dict]:
    """Sparse, not-in-track-1 variants with no hard-gate failure; one per function (largest |train_ic|)."""
    best: dict[str, dict] = {}
    for row in evaluations:
        probe = row.get("probe") or {}
        if "active_frac" not in probe or float(probe["active_frac"]) >= EVENT_ACTIVE_MAX:
            continue
        if row["expression"] in track1_exprs:
            continue
        if HARD_GATE_REASONS & set(probe.get("rejection_reasons") or []):
            continue
        fn = str(row.get("function") or row.get("name"))
        if fn not in best or abs(float(probe.get("train_ic", 0.0))) > abs(float(best[fn]["probe"].get("train_ic", 0.0))):
            best[fn] = row
    return list(best.values())


def selftest() -> None:
    """Pool filter and dedupe on synthetic rows (no panel)."""
    rows = [
        {"expression": "A", "function": "f", "probe": {"active_frac": 0.2, "train_ic": 0.01, "rejection_reasons": []}},
        {"expression": "B", "function": "f", "probe": {"active_frac": 0.1, "train_ic": -0.03, "rejection_reasons": ["low_neutralized_ic"]}},
        {"expression": "C", "function": "g", "probe": {"active_frac": 0.5, "train_ic": 0.09, "rejection_reasons": []}},
        {"expression": "D", "function": "g", "probe": {"active_frac": 0.3, "train_ic": 0.09, "rejection_reasons": ["lookahead_violation"]}},
        {"expression": "E", "function": "h", "probe": {"active_frac": 0.3, "train_ic": 0.02, "rejection_reasons": ["low_neutralized_ic"]}},
        {"expression": "T", "function": "k", "probe": {"active_frac": 0.1, "train_ic": 0.5, "rejection_reasons": []}},
        {"expression": "N", "function": "m", "probe": {"train_ic": 0.5, "rejection_reasons": []}},
    ]
    pool = event_pool(rows, {"T"})
    assert sorted(r["expression"] for r in pool) == ["B", "E"], pool  # f: B has larger |train_ic| than A; C: sparse fails; D: hard gate; T: track1; N: no active_frac


def window_ledger(panel: pd.DataFrame, factors: list[SelectedFactor], cfg, start: str, end: str) -> dict:
    """Same ledger as ``factor_pnl.mining_window_dollars``, for an explicit factor list (weights kept as given)."""
    kwargs = {k: v for k, v in _portfolio_gate_rank_kwargs(cfg).items() if k != "recompute_corr"}
    risk_cfg = RiskConfig.from_profile(RISK_PROFILE_AGGRESSIVE, timeframe=cfg.timeframe, **kwargs)
    load_start, _ = _warmup_start_for_rank_signals(str(start), risk_cfg, [f.expression for f in factors])
    dates = pd.to_datetime(panel["date"], utc=True)
    sub = panel.loc[(dates >= _coerce_utc_timestamp(load_start)) & (dates < _coerce_utc_timestamp(end))]
    venue = sub[["date", "__pair__", "open", "high", "low", "close", "volume"]]
    return factor_pnl.evaluate_factor_dollars(sub, venue, factors, risk_cfg, capital_usd=float(cfg.capital_usd),
                                              min_notional_usd=float(cfg.min_notional_usd), trading_start=start)


def _select(track1_recs: list[CandidateRecord]) -> list[SelectedFactor]:
    return factor_pnl.factors_from_candidates(track1_recs) if track1_recs else []


def _event_factors(pool: list[dict], weight: float, start_idx: int) -> list[SelectedFactor]:
    return [SelectedFactor(name=f"e{start_idx + i:03d}", expression=row["expression"], direction=1.0, weight=weight,
                           ensemble_score=0.0, neutralized_ic=0.0, oos_ic=0.0, residual_ic_ratio=0.0, sign_agree=0,
                           primary_family=str(row.get("family") or ""), origin="event_pool", selection_mode="as_given")
            for i, row in enumerate(pool)]


def admit(panel, cfg, track1: list[SelectedFactor], events: list[SelectedFactor],
          start: str, end: str) -> tuple[dict, set[str]]:
    """Union ledger on one window; event factors with leave-one-out marginal_net_usd > 0 are admitted."""
    union = window_ledger(panel, track1 + events, cfg, start, end)
    marg = {r["name"]: r for r in union["factors"]}
    admitted = {f.expression for f in events if marg[f.name]["marginal_net_usd"] > 0}
    return union, admitted


def book(panel, cfg, factors: list[SelectedFactor], start: str, end: str) -> dict:
    p = window_ledger(panel, factors, cfg, start, end)["portfolio"]
    return {k: p[k] for k in ("net_pnl_usd", "gross_pnl_usd", "fee_usd", "slippage_usd", "funding_cost_usd",
                              "max_drawdown_usd", "trades")} | {"n_factors": len(factors)}


def self_check(panel, cfg, frozen: dict, wdir: Path) -> dict:
    """Reproduce workflow val_factor_pnl (VAL3 bill on the kept selection, or the rejected bill when empty)."""
    bill = frozen.get("val_factor_pnl") or {}
    if not bill:
        return {"ran": False, "reason": "frozen_selection.json has no val_factor_pnl bill"}
    if not frozen.get("selected"):
        val_file = wdir / "val_factor_pnl.json"
        if not val_file.exists():
            return {"ran": False, "reason": "empty selected without val_factor_pnl.json"}
        saved = json.loads(val_file.read_text(encoding="utf-8"))
        got = float((saved.get("kept_portfolio") or saved["portfolio"])["net_pnl_usd"])
        want = float(bill["net_pnl_usd"])
        assert abs(got - want) < 1e-6, f"self-check failed: saved {got} vs bill {want}"
        return {"ran": True, "reproduced_net_usd": got, "bill_net_usd": want, "n_selected": 0}
    recs = [CandidateRecord(**{k: v for k, v in c.items() if k in CandidateRecord.__dataclass_fields__})
            for c in frozen["selected"]]
    val = factor_pnl.mining_window_dollars(panel, recs, cfg, start=cfg.val3[0], end=cfg.val3[1])
    got, want = float(val["portfolio"]["net_pnl_usd"]), float(bill["net_pnl_usd"])
    assert abs(got - want) < 1e-6, f"self-check failed: reproduced {got} vs bill {want}"
    return {"ran": True, "reproduced_net_usd": got, "bill_net_usd": want, "n_selected": len(recs)}


def run_compare(wdir: Path, out_dir: Path) -> None:
    frozen = json.loads((wdir / "frozen_selection.json").read_text(encoding="utf-8"))
    cfg = config_from_dict(json.loads((wdir / "prepare.json").read_text(encoding="utf-8"))["config"])
    panel = agent_probe.load_panel(wdir / "pre_holdout_panel.feather")
    check = self_check(panel, cfg, frozen, wdir)

    track1_recs = [CandidateRecord(**{k: v for k, v in c.items() if k in CandidateRecord.__dataclass_fields__})
                   for c in frozen["selected"]]
    track1 = _select(track1_recs)
    exprs1 = {f.expression for f in track1}
    evals = [r for p in sorted((wdir.parent / "iterations").glob("loop_*/evaluation.json"))
             for r in json.loads(p.read_text(encoding="utf-8"))["candidates"]]
    pool = event_pool(evals, exprs1)
    w1 = float(np.mean([f.weight for f in track1])) if track1 else 1.0
    events = _event_factors(pool, w1, 1)

    v3 = (str(cfg.val3[0]), str(cfg.val3[1]))
    a_union, a_adm = admit(panel, cfg, track1, events, *v3)
    b_union, b_adm = admit(panel, cfg, track1, events, v3[0], "2026-05-06")
    track2a = track1 + [f for f in events if f.expression in a_adm]
    track2b = track1 + [f for f in events if f.expression in b_adm]
    res = {
        "tag": frozen["tag"], "weights": "track1 = factors_from_candidates(frozen selected); event weight = mean track1 weight; direction +1",
        "dedupe": "per function name, largest |train_ic|; excludes track1 expressions and hard-gate rejections",
        "self_check": check, "panel_max_date": str(panel["date"].max()), "pre_holdout_cut": str(frozen["pre_holdout_cut"]),
        "n_event_pool": len(pool), "track1_n": len(track1),
        "A": {"window": list(v3), "track1": book(panel, cfg, track1, *v3) if track1 else None,
              "track2": book(panel, cfg, track2a, *v3) if track2a else None, "admitted": sorted(a_adm)},
        "B": {"admit_window": [v3[0], "2026-05-06"], "score_window": ["2026-05-06", v3[1]],
              "track1": book(panel, cfg, track1, "2026-05-06", v3[1]) if track1 else None,
              "track2": book(panel, cfg, track2b, "2026-05-06", v3[1]) if track2b else None, "admitted": sorted(b_adm)},
    }
    b_marg = window_ledger(panel, track1 + events, cfg, v3[0], "2026-05-06")
    b_by = {r["name"]: r for r in b_marg["factors"]}
    a_by = {r["name"]: r for r in a_union["factors"]}
    res["event_pool"] = [{
        "function": row.get("function"), "params": row.get("params"), "hypothesis": row.get("hypothesis"),
        "active_frac": row["probe"]["active_frac"], "train_ic": row["probe"]["train_ic"],
        "A_standalone_net_usd": a_by[f.name]["standalone_net_pnl_usd"], "A_marginal_net_usd": a_by[f.name]["marginal_net_usd"],
        "A_admitted": f.expression in a_adm,
        "B_standalone_net_usd": b_by[f.name]["standalone_net_pnl_usd"], "B_marginal_net_usd": b_by[f.name]["marginal_net_usd"],
        "B_admitted": f.expression in b_adm, "expression": f.expression,
    } for row, f in zip(pool, events)]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "exp2_dual_track.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    (out_dir / "exp2_dual_track.md").write_text(_md(res), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("n_event_pool", "track1_n", "self_check")}, default=str))


def _md(res: dict) -> str:
    def row(name, b):
        if b is None:
            return f"| {name} | 空 | - | - | - | - | - | - |"
        return (f"| {name} | {b['net_pnl_usd']:,.2f} | {b['gross_pnl_usd']:,.2f} | {b['fee_usd']:,.2f} | "
                f"{b['slippage_usd']:,.2f} | {b['funding_cost_usd']:,.2f} | {b['max_drawdown_usd']:,.2f} | "
                f"{b['trades']} | {b['n_factors']} |")

    head = "| 书 | 净 USD | 毛 USD | 手续费 | 滑点 | 资金费 | 最大回撤 USD | 开仓数 | 因子数 |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [f"# exp2 双轨对比 `{res['tag']}`", "", f"- 自检: {res['self_check']}", f"- 面板最大日期 {res['panel_max_date']}，截止 {res['pre_holdout_cut']}",
             f"- 规则: {res['weights']}；去重: {res['dedupe']}", "",
             "## A（VAL3 准入与评分）", "", head,
             row("轨道1", res["A"]["track1"]), row("轨道2A", res["A"]["track2"]), "",
             "## B（准入 2026-02-15→05-06，评分 05-06→06-15）", "", head,
             row("轨道1", res["B"]["track1"]), row("轨道2B", res["B"]["track2"]), "",
             "## 事件池", "", "| 函数 | 参数 | active_frac | train_IC | A 单独净 | A 边际净 | A 准入 | B 单独净 | B 边际净 | B 准入 |",
             "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |"]
    for e in res["event_pool"]:
        lines.append(f"| {e['function']} | `{json.dumps(e['params'])}` | {e['active_frac']:.3f} | {e['train_ic']:+.4f} | "
                     f"{e['A_standalone_net_usd']:,.2f} | {e['A_marginal_net_usd']:,.2f} | {'是' if e['A_admitted'] else '否'} | "
                     f"{e['B_standalone_net_usd']:,.2f} | {e['B_marginal_net_usd']:,.2f} | {'是' if e['B_admitted'] else '否'} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    sub.add_parser("mine", add_help=False)
    c = sub.add_parser("compare")
    c.add_argument("wdir", type=Path)
    c.add_argument("--out", type=Path, default=None)
    if len(sys.argv) > 1 and sys.argv[1] == "mine":
        run_mine(sys.argv[1:])
        return
    args = ap.parse_args()
    selftest()
    run_compare(args.wdir, args.out or DEFAULT_OUT)


if __name__ == "__main__":
    main()

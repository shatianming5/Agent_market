"""Tensor mode in the agentic workflow and the batch probe, plus the stop-before-holdout flag (fake agents)."""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pytest

from agent_market.factor_lab import agent_miner, agent_probe, factor_pnl, holdout_audit, mining, workflow
from test_agentic_factor_workflow import (  # noqa: F401 - fixtures
    GOOD, REPAIR, WINDOWS, _cfg, _memory_path, _probe_run, env, market,
)

CHURN = "alpha_sig + 8 * noise_a"
TENSOR_FILE = '''"""fake agent candidates"""
def sig(raw, ops, k):
    return raw["alpha_sig"] * k

def peek(raw, ops):
    return np.roll(raw["alpha_sig"], -1, axis=0)

CANDIDATES = [
    {"fn": sig, "name": "sig", "family": "flow", "hypothesis": "lead-lag", "orthogonality_claim": "o",
     "params": [{"k": 1.0}, {"k": -1.0}]},
    {"fn": peek, "name": "peek", "family": "flow", "hypothesis": "h", "orthogonality_claim": "o"},
]
'''
FAKE_TENSOR_AGENT = """#!{python}
import json, os, subprocess, sys
from pathlib import Path

cwd = Path.cwd()
with open(os.environ["AGENT_MARKET_FAKE_AGENT_LOG"], "a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"agent": Path(sys.argv[0]).name, "cwd": str(cwd)}}) + "\\n")
(cwd / "candidates.py").write_text(os.environ["AGENT_MARKET_FAKE_TENSOR_FILE"], encoding="utf-8")
(cwd / "knowledge.md").write_text("tensor lesson: alpha_sig leads\\n", encoding="utf-8")
ctx = json.loads((cwd / "context" / "prepare.json").read_text(encoding="utf-8"))
out = subprocess.run(ctx["probe_command"].split(), capture_output=True, text=True, check=True).stdout
(cwd / "probe_output.json").write_text(out, encoding="utf-8")
"""


def _install_tensor_agent(env: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    path = env["bin"] / "claude"
    path.write_text(FAKE_TENSOR_AGENT.format(python=sys.executable), encoding="utf-8")
    path.chmod(0o755)
    monkeypatch.setenv("AGENT_MARKET_FAKE_TENSOR_FILE", TENSOR_FILE)


def _no_holdout(monkeypatch: pytest.MonkeyPatch) -> list:
    calls: list = []
    monkeypatch.setattr(holdout_audit, "audit_factors", lambda *a, **k: pytest.fail("REAL_TEST3 audit called"))
    monkeypatch.setattr(holdout_audit, "run_portfolio_gate", lambda *a, **k: pytest.fail("portfolio gate called"))
    real = factor_pnl.mining_window_dollars

    def spy(panel, selected, cfg, *, start, end):
        calls.append((start, end, panel["date"].max()))
        assert start == cfg.val3[0] and end == cfg.val3[1]
        return real(panel, selected, cfg, start=start, end=end)

    monkeypatch.setattr(factor_pnl, "mining_window_dollars", spy)
    return calls


def _assert_stopped(env: dict) -> dict:
    wdir = env["state"] / "workflow"
    names = {p.name for p in wdir.iterdir()}
    assert not any(n.startswith("holdout_") for n in names) and "portfolio_gate.json" not in names, names
    assert not env["expressions"].exists() and not (env["state"] / "workflow_summary.json").exists()
    return json.loads((wdir / "frozen_selection.json").read_text())


def test_stop_before_holdout_freezes_after_val_pruning(env: dict, market: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_MARKET_FAKE_AGENT_PLAN", json.dumps({"1": [GOOD, CHURN], "repair": REPAIR}))
    calls = _no_holdout(monkeypatch)

    selected = workflow.run_agentic_factor_workflow(_cfg(market, stop_before_holdout=True), tag="unit", resume=False)

    assert [c.expression for c in selected] == [GOOD]
    assert len(calls) == 1 and (env["state"] / "workflow" / "val_factor_pnl.json").exists()
    frozen = _assert_stopped(env)
    assert frozen["val_pruned"] == [CHURN] and [r["expression"] for r in frozen["selected"]] == [GOOD]
    # The kept selection is re-billed on VAL3 (positive), and that bill is the one frozen_selection reports.
    report = json.loads((env["state"] / "workflow" / "val_factor_pnl.json").read_text())
    kept_net = report["kept_portfolio"]["net_pnl_usd"]
    assert kept_net > 0 and frozen["val_factor_pnl"]["net_pnl_usd"] == kept_net and "val_net_pnl_failed" not in report
    panel = agent_probe.load_panel(agent_probe.run_panel_path(env["state"]))
    direct = factor_pnl.mining_window_dollars(panel, selected, _cfg(market), start=WINDOWS["val3"][0],
                                              end=WINDOWS["val3"][1])
    assert direct["portfolio"]["net_pnl_usd"] == pytest.approx(kept_net)
    from scripts.experiments import exp2_dual_track

    check = exp2_dual_track.self_check(panel, _cfg(market), frozen, env["state"] / "workflow")
    assert check["ran"] is True and check["reproduced_net_usd"] == pytest.approx(kept_net)


def _no_look(env: dict, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(workflow, "_record_holdout_look", lambda *a, **k: pytest.fail("holdout look recorded"))
    return env["tmp"] / "artifacts" / "factor_lab" / "holdout_looks.jsonl"


@pytest.mark.parametrize("stop", [True, False])
def test_solo_val3_vampire_is_pruned_to_nothing_before_any_holdout_read(
    env: dict, market: dict, monkeypatch: pytest.MonkeyPatch, stop: bool,
) -> None:
    monkeypatch.setenv("AGENT_MARKET_FAKE_AGENT_PLAN", json.dumps({"1": [CHURN], "repair": REPAIR}))
    calls, looks = _no_holdout(monkeypatch), _no_look(env, monkeypatch)
    cfg = _cfg(market, stop_before_holdout=stop)
    wdir = env["state"] / "workflow"

    if stop:
        assert workflow.run_agentic_factor_workflow(cfg, tag="unit", resume=False) == []
        out = _assert_stopped(env)
        assert out["selected"] == []
    else:
        with pytest.raises(RuntimeError, match="val3_net_pnl"):
            workflow.run_agentic_factor_workflow(cfg, tag="unit", resume=False)
        out = json.loads((env["state"] / "workflow_summary.json").read_text())
        assert out["failed_gates"] == ["val3_net_pnl"] and out["n_selected"] == 0 and out["holdout_factor_pnl"] == {}
        assert not any(p.name.startswith("holdout_") for p in wdir.iterdir()) and not env["expressions"].exists()

    assert len(calls) == 1 and not looks.exists()  # the one VAL3 ledger; no REAL_TEST3 bill, audit, FMZ or look
    report = json.loads((wdir / "val_factor_pnl.json").read_text())
    assert report["factors"][0]["pnl_verdict"] in factor_pnl.VAMPIRE_VERDICTS and report["val_net_pnl_failed"]
    assert out["val_pruned"] == [CHURN] and out["val_factor_pnl"]["net_pnl_usd"] == report["portfolio"]["net_pnl_usd"]
    memory = _memory_path(env)
    assert not memory.exists() or not json.loads(memory.read_text()).get("factor_cards")


def test_kept_ensemble_with_non_positive_val3_net_is_emptied(
    env: dict, market: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGENT_MARKET_FAKE_AGENT_PLAN", json.dumps({"1": [GOOD, CHURN], "repair": REPAIR}))
    calls, looks = _no_holdout(monkeypatch), _no_look(env, monkeypatch)
    rebilled: list = []
    real_signals, real_ledger = factor_pnl.mining_window_signals, factor_pnl.simulate_dollar_ledger

    def signals(*a, **k):
        rebilled.append(1)
        return real_signals(*a, **k)

    def ledger(*a, **k):  # only the kept-selection re-bill loses; the pruning ledger is untouched
        out = real_ledger(*a, **k)
        return {**out, "net_pnl_usd": 0.0} if rebilled else out

    monkeypatch.setattr(factor_pnl, "mining_window_signals", signals)
    monkeypatch.setattr(factor_pnl, "simulate_dollar_ledger", ledger)

    assert workflow.run_agentic_factor_workflow(_cfg(market, stop_before_holdout=True), tag="unit", resume=False) == []

    assert len(calls) == 1 and len(rebilled) == 1 and not looks.exists()
    frozen = _assert_stopped(env)
    report = json.loads((env["state"] / "workflow" / "val_factor_pnl.json").read_text())
    assert report["val_net_pnl_failed"] and report["kept_portfolio"]["net_pnl_usd"] == 0.0
    assert frozen["selected"] == [] and sorted(frozen["val_pruned"]) == sorted([GOOD, CHURN])
    assert frozen["val_factor_pnl"]["net_pnl_usd"] == 0.0
    panel = agent_probe.load_panel(agent_probe.run_panel_path(env["state"]))
    from scripts.experiments import exp2_dual_track

    check = exp2_dual_track.self_check(panel, _cfg(market), frozen, env["state"] / "workflow")
    assert check == {"ran": True, "reproduced_net_usd": 0.0, "bill_net_usd": 0.0, "n_selected": 0}


def test_val3_filter_clearing_all_survivors_fails_closed_without_holdout_look(
    env: dict, market: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGENT_MARKET_FAKE_AGENT_PLAN", json.dumps({"1": [GOOD], "repair": REPAIR}))
    calls, looks = _no_holdout(monkeypatch), _no_look(env, monkeypatch)
    monkeypatch.setattr(workflow, "_val3_filter", lambda *a, **k: [])

    with pytest.raises(RuntimeError, match="val3_filter"):
        workflow.run_agentic_factor_workflow(_cfg(market), tag="unit", resume=False)

    summary = json.loads((env["state"] / "workflow_summary.json").read_text())
    assert summary["failed_gates"] == ["val3_filter"] and summary["n_survivors"] == 1 and summary["n_val3_passed"] == 0
    assert not calls and not looks.exists() and not env["expressions"].exists()


def test_tensor_mode_loop_gates_variants_and_stops_before_holdout(
    env: dict, market: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_tensor_agent(env, monkeypatch)
    _no_holdout(monkeypatch)

    selected = workflow.run_agentic_factor_workflow(
        _cfg(market, factor_kind="tensor", stop_before_holdout=True), tag="unit", resume=False)

    loop = env["state"] / "iterations" / "loop_0001"
    prompt = (loop / "prompt.md").read_text()
    ctx = json.loads((loop / "context" / "prepare.json").read_text())
    assert "--tensor-file candidates.py" in ctx["probe_command"] and "ops.xs_rank(x)" in prompt
    assert "lookahead_violation" in prompt and "--expr" not in prompt
    assert "at most 360 bars" in prompt and "feat_kama_pct_*, feat_psar_ratio and" in prompt
    # The agent-side batch probe printed one compact row per variant.
    table = json.loads((loop / "probe_output.json").read_text())["results"]
    assert [r["name"] for r in table] == ["sig_0", "sig_1", "peek"]
    by_name = {r["name"]: r for r in table}
    assert by_name["sig_0"]["passes"] and by_name["sig_0"]["val_ic"] > 0.1 and 0 < by_name["sig_0"]["active_frac"] <= 1
    assert by_name["peek"]["rejection_reasons"] == ["lookahead_violation"]
    # The workflow re-ran the same gates in-process and kept the causal variant as a survivor.
    evaluation = json.loads((loop / "evaluation.json").read_text())
    status = {r["name"]: r["status"] for r in evaluation["candidates"]}
    assert status == {"sig_0": "accepted", "sig_1": "rejected", "peek": "rejected"}
    assert len(selected) == 1 and selected[0].expression.startswith("tensor:")
    assert evaluation["rejection_stats"]["lookahead_violation"] == 1
    _assert_stopped(env)
    state = mining.load_state("unit")
    assert state and state[1][0].expression == selected[0].expression


LATE_FILE = '''"""signal only from bar k on"""
def late(raw, ops, k, s):
    w = np.where(np.arange(len(raw["dates"])) < k, s, 1.0)
    return raw["alpha_sig"] * w[:, None]

CANDIDATES = [
    {"fn": late, "name": "late", "family": "flow", "hypothesis": "h", "orthogonality_claim": "o",
     "params": [{"k": K, "s": 1.0}, {"k": K, "s": 0.0}, {"k": K, "s": -1.0}]},
]
'''


def test_tensor_probe_rejects_a_signal_only_the_last_third_of_train3_shows(env: dict, market: dict) -> None:
    from agent_market.factor_lab import tensor_factor

    cfg, _, _, context = _probe_run(env, market)
    panel, view = agent_probe.search_view(agent_probe.load_panel(agent_probe.run_panel_path(env["tmp"] / "run")), cfg)
    dates = panel["date"].drop_duplicates().sort_values()
    k = int((dates < pd.Timestamp(view.val3[0], tz="UTC")).sum())  # first bar of the inner validation window
    path = env["tmp"] / "late.py"
    path.write_text(LATE_FILE.replace("K", str(k)), encoding="utf-8")

    res = agent_probe.Prober(context, panel=panel, cfg=view).probe_tensor(tensor_factor.load_candidates(path))

    full, silent, flipped = res
    assert full["passes"] and full["val_ic"] > 0.1
    assert silent["rejection_reasons"] == ["low_train_ic"] and silent["val_ic"] > 0.1
    assert flipped["rejection_reasons"] == ["train_oos_sign_flip"] and flipped["train_ic"] < 0 < flipped["val_ic"]


def test_tensor_run_goes_through_holdout_audit_fmz_gate_look_ledger_and_knowledge(
    env: dict, market: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage 4 on synthetic data with the fake FMZ: a tensor selection is audited, gated, logged and exported."""
    _install_tensor_agent(env, monkeypatch)

    selected = workflow.run_agentic_factor_workflow(_cfg(market, factor_kind="tensor"), tag="unit", resume=False)

    assert len(selected) == 1 and selected[0].expression.startswith("tensor:")
    wdir = env["state"] / "workflow"
    report = json.loads((wdir / "holdout_factor_report.json").read_text())["factors"][0]
    assert report["expression"] == selected[0].expression and report["passes"]
    gate = json.loads((wdir / "portfolio_gate.json").read_text())
    assert gate["mode"] == "fmz" and gate["status"] == "passed"
    assert {"final_equity_ratio", "trades"} <= set(gate["gates"]["fmz"]["result"])
    looks = (env["tmp"] / "artifacts" / "factor_lab" / "holdout_looks.jsonl").read_text().splitlines()
    assert len(looks) == 1 and json.loads(looks[0])["tag"] == "unit"
    exported = json.loads(env["expressions"].read_text())["expressions"]
    assert [r["expression"] for r in exported] == [selected[0].expression]
    pages = [p.read_text() for p in (env["tmp"] / "artifacts").rglob("*") if p.is_file() and "knowledge" in str(p)]
    assert any("tensor lesson" in t for t in pages)


def test_dsl_prompt_and_context_unchanged_by_default(tmp_path: Path, market: dict) -> None:
    cfg = _cfg(market)
    workflow._prepare_config(cfg)  # noqa: SLF001
    ctx = agent_miner.write_context(
        tmp_path, tag="t", loop=1, cfg=cfg, panel_path=tmp_path / "p.feather", panel_max_date="x", cut="y",
        allowed_columns=["close"], feature_stats={}, usable_features=["close"], survivors=[],
        memory={}, rejection_stats={},
    )
    assert "factor_kind" not in ctx and "kernel_cache_dir" not in ctx and ctx["candidates_path"].endswith(".json")
    assert "--expr=" in (tmp_path / "prompt.md").read_text()
    assert asdict(cfg)["factor_kind"] == "dsl" and asdict(cfg)["stop_before_holdout"] is False


def test_batch_probe_cli_rejects_unsafe_file(tmp_path: Path) -> None:
    bad = tmp_path / "candidates.py"
    bad.write_text("import os\nCANDIDATES = []\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "agent_market.factor_lab.agent_probe", "--context", str(tmp_path / "unused.json"),
         "--tensor-file", str(bad)], capture_output=True, text=True,
    )
    assert proc.returncode == 2 and "UnsafeCode" in json.loads(proc.stdout)["error"]


def test_tensor_resume_reuses_survivors_and_a_dsl_resume_is_refused(
    env: dict, market: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_tensor_agent(env, monkeypatch)
    _no_holdout(monkeypatch)
    cfg = dict(factor_kind="tensor", stop_before_holdout=True)
    first = workflow.run_agentic_factor_workflow(_cfg(market, **cfg), tag="unit", resume=False)
    calls = (env["log"]).read_text().count("\n")
    assert len(first) == 1

    again = workflow.run_agentic_factor_workflow(_cfg(market, **cfg), tag="unit", resume=True)

    assert [c.expression for c in again] == [c.expression for c in first]  # tensor survivors re-probed and kept
    assert env["log"].read_text().count("\n") == calls  # checkpointed: no new agent turn
    with pytest.raises(ValueError, match=r"factor_kind.*--no-resume"):
        workflow.run_agentic_factor_workflow(_cfg(market, stop_before_holdout=True), tag="unit", resume=True)

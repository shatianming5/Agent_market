"""Tensor mode in the agentic workflow and the batch probe, plus the stop-before-holdout flag (fake agents)."""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from agent_market.factor_lab import agent_miner, factor_pnl, holdout_audit, mining, workflow
from test_agentic_factor_workflow import GOOD, REPAIR, WINDOWS, _cfg, env, market  # noqa: F401 - fixtures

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

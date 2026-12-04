"""Agentic factor-mining workflow: leakage cut, probe CLI, fake agents, fail-closed gates, memory."""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import textwrap
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fmz_fake import FakeFmz, bars_from_panel

from agent_market.factor_hub import db as hub_db
from agent_market.factor_lab import agent_miner, agent_probe, factor_pnl, holdout_audit, live_evaluator, mining, workflow
from agent_market.factor_lab.fmz_basket import backtest as fmz_backtest
from agent_market.factor_lab.rank_portfolio import _candidate_from_row, select_factor_records

# 24 pairs: the per-date exposure regression has 11 regressors, so 12 pairs would leave ~1 dof and
# strip most of any factor's IC (residual_ic_ratio < the rank portfolio's 0.8 selection gate).
TOKENS = ["BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "LINK", "AVAX", "DOT", "LTC", "BCH", "TRX",
          "ATOM", "NEAR", "APT", "ARB", "OP", "FIL", "ETC", "UNI", "AAVE", "SUI", "INJ", "TIA"]
GOOD = "alpha_sig"
# Momentum-dominated mix: exposure_r2 ~0.99 > 0.90 gate, so it is rejected; its residual edge makes it a
# near-miss, which triggers exactly one directed repair turn.
BAD = "alpha_sig + 1000 * pct_change(close, 24)"
REPAIR = "noise_a"  # the fake agent's "repair": honest noise, must be rejected too
FLIP = "flip_sig"  # weaker edge than GOOD before real_test3[0], sign-flipped inside REAL_TEST3
# 4h lane (horizon 3 bars, embargo 2) keeps the suite fast; every window holds >= 200 bars per pair.
WINDOWS = {
    "train3": ("2023-09-01", "2024-02-10"),
    "val3": ("2024-02-10", "2024-03-25"),
    "val_windows": (("2024-02-10", "2024-03-25"),),
    "real_test3": ("2024-03-25", "2024-05-20"),  # each 3-slice needs >= 100 bars per pair
}

# MiningConfig fields until the opencode / hermes channels were removed: configs saved earlier still carry them.
REMOVED_AGENT_FIELDS = {"opencode_mode": "cli", "hermes_provider": "", "hermes_reasoning_effort": "",
                        "hermes_toolsets": "terminal,file", "hermes_yolo": False, "allow_unsandboxed_agent": True}

# MiningConfig's portfolio_gate_* fields by suffix, none at its default. Until the rename the prefix was lean_gate_.
GATE_SETTINGS = {"venue": "binance", "min_final_equity": 1.2, "max_drawdown_pct": 11.0, "min_trades": 7, "rank_top_k": 3,
                 "gross_cap": 1.5, "net_cap": 1.25, "single_pair_cap": 0.75, "side_mode": "both", "score_threshold": 0.5,
                 "hold_score_threshold": 0.25, "hold_buffer_k": 2, "stop_mode": "none", "rebalance_hours": 4,
                 "rebalance_minutes": 30, "risk_per_trade": 0.05, "leverage_cap": 3.0}

# Installed as `claude`: that channel passes an allowlisted environment, hence the AGENT_MARKET_ names.
FAKE_AGENT = """#!{python}
import json, os, subprocess, sys
from pathlib import Path

cwd = Path.cwd()
with open(os.environ["AGENT_MARKET_FAKE_AGENT_LOG"], "a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"agent": Path(sys.argv[0]).name, "argv": sys.argv[1:2], "cwd": str(cwd)}}) + "\\n")
plan = json.loads(os.environ["AGENT_MARKET_FAKE_AGENT_PLAN"])
if cwd.name == "repair":  # directed near-miss repair turn
    (cwd / "repair.json").write_text(json.dumps({{"name": "rep", "expression": plan["repair"],
                                                 "rationale": "drop the momentum exposure"}}), encoding="utf-8")
    sys.exit(0)
ctx_path = cwd / "context" / "prepare.json"
exprs = plan[str(json.loads(ctx_path.read_text(encoding="utf-8"))["loop"])]
cmd = [sys.executable, "-m", "agent_market.factor_lab.agent_probe", "--context", str(ctx_path)]
for expr in exprs:
    cmd += ["--expr", expr]
out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
(cwd / "probe_output.json").write_text(out, encoding="utf-8")
rows = [
    {{"name": f"c{{i}}", "expression": r["expression"], "hypothesis": "synthetic lead-lag",
      "orthogonality_claim": f"max_corr_to_pool={{r['max_corr_to_pool']:.2f}}", "family": r["family"]}}
    for i, r in enumerate(json.loads(out)["results"])
]
(cwd / "candidates.json").write_text(json.dumps({{"candidates": rows}}), encoding="utf-8")
print("wrote", len(rows), "candidates")
"""

def _write_market(root: Path) -> Path:
    rng = np.random.default_rng(7)
    # Sep-Nov history (own generators) in front of the Dec-May series, whose values stay what they were: the
    # agent's probe scores on TRAIN3 alone, and the evaluators skip pairs with < 500 rows.
    dates = pd.date_range("2023-09-01", "2024-05-22", freq="4h", tz="UTC", inclusive="left")
    n = int((dates >= "2023-12-01").sum())
    out = root / "data" / "okx" / "futures"
    out.mkdir(parents=True)
    for i, token in enumerate(TOKENS):
        pre = np.random.default_rng(1000 + i)
        draw = lambda f, *a: np.concatenate([f(pre)(*a, len(dates) - n), f(rng)(*a, n)])  # noqa: E731
        steps = draw(lambda g: g.normal, 0, 0.004)
        close = 100 * (1 + i * 0.1) * np.exp(np.cumsum(steps) - steps[:len(dates) - n].sum())
        fwd = pd.Series(close).shift(-3).to_numpy() / close - 1.0
        pd.DataFrame({
            "date": dates, "open": close, "high": close * 1.001, "low": close * 0.999, "close": close,
            "volume": draw(lambda g: g.uniform, 1e3, 2e3),
            # Synthetic genuine edge: noisy view of the 3-bar forward return (the label horizon).
            "alpha_sig": np.nan_to_num(fwd / 0.007) + draw(lambda g: g.normal, 0, 2.0),
            **{f"noise_{c}": draw(lambda g: g.normal, 0, 1) for c in "abcdefgh"},
            # Own generator so the columns above keep their values.
            FLIP: np.nan_to_num(fwd / 0.007) * np.where(dates >= WINDOWS["real_test3"][0], -1.0, 1.0)
            + np.concatenate([pre.normal(0, 3.0, len(dates) - n), np.random.default_rng(100 + i).normal(0, 3.0, n)]),
        }).to_feather(out / f"{token}_USDT_USDT-4h-futures.feather")
    return out


@pytest.fixture(scope="module")
def market(tmp_path_factory: pytest.TempPathFactory) -> dict:
    root = tmp_path_factory.mktemp("agentic_market")
    feature_file = root / "features.json"
    feature_file.write_text('{"features": []}', encoding="utf-8")
    data_dir = _write_market(root / "user_data")
    ohlc = pd.concat([pd.read_feather(data_dir / f"{t}_USDT_USDT-4h-futures.feather").assign(__pair__=f"{t}/USDT")
                      for t in TOKENS])
    return {"user_data": root / "user_data", "data_dir": data_dir, "cache": root / "cache", "features": feature_file,
            "fmz_bars": bars_from_panel(ohlc)}  # what the fake FMZ backtester trades on


@pytest.fixture
def env(market: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "claude").write_text(FAKE_AGENT.format(python=sys.executable), encoding="utf-8")
    (bin_dir / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("AGENT_MARKET_ARTIFACTS_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(market["user_data"]))
    monkeypatch.setenv("FACTOR_HUB_DB", str(tmp_path / "hub.db"))
    monkeypatch.setenv("AGENT_MARKET_FAKE_AGENT_LOG", str(tmp_path / "agent_calls.jsonl"))
    monkeypatch.setenv("AGENT_MARKET_FAKE_AGENT_PLAN", json.dumps({"1": [BAD, GOOD], "2": ["zscore(noise_a)"], "repair": REPAIR}))
    monkeypatch.setattr(hub_db, "DEFAULT_DB_PATH", tmp_path / "hub.db")
    monkeypatch.setattr(mining, "LAB_STATE", tmp_path / "lab_state")
    monkeypatch.setattr(mining, "FEATURE_FILE", market["features"])
    for module in (workflow, live_evaluator):  # the repository's own user_data/, never the real one in tests
        monkeypatch.setattr(module, "USER_DATA", tmp_path / "repo_user_data")
    monkeypatch.setattr(holdout_audit, "RANDOM_BASELINE_N", 4)  # production uses 20; keeps the suite fast
    fmz = FakeFmz(market["fmz_bars"])  # the portfolio gate's FMZ account: no network, no key file
    monkeypatch.setattr(fmz_backtest, "call_tool", fmz)
    out_file = market["user_data"] / "freqai_expressions_unit.json"
    out_file.unlink(missing_ok=True)
    return {"tmp": tmp_path, "bin": bin_dir, "log": tmp_path / "agent_calls.jsonl", "expressions": out_file,
            "state": tmp_path / "lab_state" / "mining" / "unit", "hub": tmp_path / "hub.db", "fmz": fmz}


def _cfg(market: dict, **overrides) -> mining.MiningConfig:
    base = dict(
        timeframe="4h", data_venue="okx", data_dir=str(market["data_dir"]), pairs=",".join(f"{t}/USDT" for t in TOKENS),
        cache_dir=str(market["cache"]), rounds=1, workflow_mode=True, agent="claude",
        **WINDOWS,  # default portfolio thresholds: equity > 1.0, drawdown <= 25%, trades >= 80
    )
    base.update(overrides)
    return mining.MiningConfig(**base)


def _memory_path(env: dict) -> Path:
    return env["tmp"] / "artifacts" / "control_plane" / "factor_memory" / "factor_memory.json"


def _memory(env: dict) -> dict:
    return json.loads(_memory_path(env).read_text())


def _calls(path: Path) -> list:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


# B1 --------------------------------------------------------------------------------------------

def test_pre_holdout_panel_cuts_rows_and_masks_labels_that_reach_real_test3() -> None:
    cfg = mining.MiningConfig(real_test3=("2024-01-05", "2024-01-10"), label_period=12, embargo_bars=6, timeframe="1h")
    dates = pd.date_range("2024-01-01", "2024-01-08", freq="1h", tz="UTC")
    big = pd.concat([pd.DataFrame({"date": dates, "__pair__": p, "x": 1.0, "__fwd_ret__": 0.5, "__fwd_raw__": 0.5})
                     for p in ("A/USDT", "B/USDT")], ignore_index=True)
    cut = holdout_audit.pre_holdout_cut(cfg)
    assert cut == pd.Timestamp("2024-01-04 18:00", tz="UTC")  # rt0 - embargo_bars * 1h

    panel = holdout_audit.pre_holdout_panel(big, cfg)

    assert panel["date"].max() < cut
    # The label at t looks to t + 12 bars; any label whose window reaches the cut is masked, which is
    # stricter than the 6-bar embargo alone (embargo < label horizon on the 1h lane).
    leaky = panel["date"] + pd.Timedelta(hours=12) >= cut
    assert panel.loc[leaky, "__fwd_ret__"].isna().all() and panel.loc[leaky, "__fwd_raw__"].isna().all()
    assert (panel.loc[~leaky, "__fwd_ret__"] == 0.5).all()
    assert leaky.sum() == 2 * 12


def test_window_overlap_and_missing_agent_fail_before_any_data_work(
    env: dict, market: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mining, "build_big", lambda **_: pytest.fail("data must not be loaded"))
    with pytest.raises(ValueError, match="real_test3"):
        workflow.run_agentic_factor_workflow(_cfg(market, val3=("2024-02-10", "2024-04-01")), tag="unit")
    for agent in ("opencode", "hermes"):  # removed channels
        with pytest.raises(ValueError, match="unsupported --agent"):
            workflow.run_agentic_factor_workflow(_cfg(market, agent=agent), tag="unit")
    monkeypatch.setenv("PATH", str(env["tmp"] / "empty"))
    with pytest.raises(RuntimeError, match=r"--agent openai"):
        workflow.run_agentic_factor_workflow(_cfg(market, agent="auto"), tag="unit")
    assert not env["state"].exists()  # refused before the run directory, the data or an agent was touched


# B2 --------------------------------------------------------------------------------------------

def _probe_run(env: dict, market: dict, **overrides) -> tuple:
    """A run directory as the prepare stage leaves it: the pre-holdout panel and one loop context."""
    from dataclasses import asdict

    cfg = _cfg(market, **overrides)
    workflow._prepare_config(cfg)  # noqa: SLF001
    big, base_cols = mining.build_big(timeframe="4h", label_bars=3, data_dir=cfg.data_dir, data_venue="okx",
                                      pairs=cfg.pairs, cache_dir=cfg.cache_dir)
    panel_path = env["tmp"] / "run" / "workflow" / "pre_holdout_panel.feather"
    panel_path.parent.mkdir(parents=True)
    holdout_audit.pre_holdout_panel(big, cfg).to_feather(panel_path)
    (panel_path.parent / "prepare.json").write_text(json.dumps({"config": asdict(cfg)}), encoding="utf-8")
    context = {"config": asdict(cfg), "panel_path": str(panel_path), "pool": [],
               "allowed_columns": base_cols + ["close"],
               "feature_stats": mining._feature_quality_stats(big, base_cols)}  # noqa: SLF001
    ctx = env["tmp"] / "run" / "iterations" / "loop_0001" / "context" / "prepare.json"
    ctx.parent.mkdir(parents=True)
    ctx.write_text(json.dumps(context), encoding="utf-8")
    return cfg, big, ctx, context


def test_agent_probe_refuses_a_panel_the_prepare_stage_did_not_write(env: dict, market: dict) -> None:
    cfg, big, ctx, context = _probe_run(env, market)
    full = env["tmp"] / "full_panel.feather"  # what a forged context would point at: REAL_TEST3 included
    big.reset_index(drop=True).to_feather(full)
    forged = ctx.with_name("forged.json")  # written next to the real context, as an agent could
    forged.write_text(json.dumps({**context, "panel_path": str(full)}), encoding="utf-8")
    elsewhere = env["tmp"] / "elsewhere" / "prepare.json"  # a context that belongs to no run
    elsewhere.parent.mkdir()
    elsewhere.write_text(forged.read_text(encoding="utf-8"), encoding="utf-8")

    loop = ctx.parent.parent  # where the workflow starts the agent
    (loop / "repair").mkdir()
    other = env["tmp"] / "other_run" / "iterations" / "loop_0001"  # an agent of another run, whose REAL_TEST3
    other.mkdir(parents=True)                                      # this run's pre-holdout panel may cover

    def probe(path: Path, cwd: Path = loop) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-m", "agent_market.factor_lab.agent_probe", "--context", str(path),
                               "--expr", GOOD], capture_output=True, text=True, cwd=cwd)

    for path, cwd in ((forged, loop), (elsewhere, loop), (ctx, other), (ctx, env["tmp"])):
        proc = probe(path, cwd)
        assert proc.returncode == 2 and "refusing" in proc.stderr and not proc.stdout, (path, cwd)
    for cwd in (loop, loop / "repair"):
        ok = probe(ctx, cwd)
        assert ok.returncode == 0, ok.stderr
        assert pd.Timestamp(json.loads(ok.stdout)["panel_max_date"]) < pd.Timestamp(cfg.real_test3[0], tz="UTC")


def test_agent_probe_cli_scores_on_pre_holdout_panel_only(env: dict, market: dict) -> None:
    cfg, _, ctx, _ = _probe_run(env, market, purify_basis="n8")
    proc = subprocess.run(
        [sys.executable, "-m", "agent_market.factor_lab.agent_probe", "--context", str(ctx),
         "--expr", GOOD, "--expr", BAD, "--expr", "missing_col + 1"],
        capture_output=True, text=True, check=True, cwd=ctx.parent.parent,
    )
    payload = json.loads(proc.stdout)
    good, bad, missing = payload["results"]

    # search on TRAIN3 only: the agent never sees a VAL3 bar or a label that reaches into VAL3
    assert pd.Timestamp(payload["panel_max_date"]) < pd.Timestamp(cfg.val3[0], tz="UTC")
    assert pd.Timestamp(payload["validation"][1], tz="UTC") <= pd.Timestamp(cfg.val3[0], tz="UTC")
    assert good["passes"] and good["oos_ic"] > 0.1 and good["exposure_r2"] < 0.9
    assert not bad["passes"] and "high_exposure_r2" in bad["rejection_reasons"]
    assert bad["repair_hints"]["mutation_hints"]
    assert missing["rejection_reasons"] == ["invalid_expr"]


@pytest.mark.parametrize("expr", ["z(x)", "close - zscore(x)", "roll_mean(winsorize(x, 0.05), 5)",
                                  "pct_change(close, -3)", "pct_change(close, 0 - 3)", "zscore_xs(x, 1)",
                                  "rank_xs(x, 1)", "x * corr_xs(x, shift(close, 0), 1)", "zscore_xs(x, close > 0)",
                                  "neutralize(x, close)"])
def test_probe_rejects_lookahead_functions_without_scoring_them(expr: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mining, "eval_ic", lambda *a, **k: pytest.fail("a look-ahead candidate must not be scored"))

    res = agent_probe.probe_expression(pd.DataFrame(), expr, mining.MiningConfig(), allowed_columns={"x", "close"},
                                       feature_stats={}, pool_ranks={})

    assert not res["passes"] and res["rejection_reasons"] == ["lookahead"]
    assert res["detail"] in res["repair_hints"]["mutation_hints"]  # the failure card carries the fix
    assert "pct_change" in expr or "ts_z(x, window)" in res["detail"]


def test_causal_forms_pass_the_lookahead_check() -> None:
    assert agent_probe.lookahead_detail("zscore(x, 20) + ts_z(x, 20) - pct_change(close, 3) + clip(x, -3, 3)") == ""
    assert agent_probe.lookahead_detail("pct_change(close, 3.0)") == ""  # the engine reads a whole float as int
    assert agent_probe.lookahead_detail("pct_change(close, 2.5)")


def _probe_with_metrics(monkeypatch: pytest.MonkeyPatch, **measured) -> dict:
    """The probe's verdict on a candidate that passes every other gate, given what the evaluation measured."""
    metrics = {"status": "ok", "oos_ic": 0.05, "sign_agree": 10, "fitness": 0.1, "residual_ic_ratio": 1.0,
               "exposure_r2": 0.1, "max_exposure_corr": 0.1, **measured}
    monkeypatch.setattr(mining, "eval_ic", lambda *a, **k: dict(metrics))
    return agent_probe.probe_expression(pd.DataFrame({"__pair__": ["A/USDT"]}), "x", mining.MiningConfig(),
                                        allowed_columns={"x"}, feature_stats={}, pool_ranks={})


@pytest.mark.parametrize("raw_ic, neutralized_ic", [(0.05, -0.03), (-0.05, 0.03), (1e-9, -0.03)])
def test_probe_rejects_a_candidate_whose_raw_and_neutralized_ic_have_opposite_signs(
    raw_ic: float, neutralized_ic: float, monkeypatch: pytest.MonkeyPatch,
) -> None:
    res = _probe_with_metrics(monkeypatch, raw_ic=raw_ic, neutralized_ic=neutralized_ic)

    assert not res["passes"] and res["rejection_reasons"] == ["ic_sign_flip"]
    hint = res["repair_hints"]["mutation_hints"][-1]  # what the failure card and the repair turn carry
    assert f"raw_ic={raw_ic:+.4f} and neutralized_ic={neutralized_ic:+.4f} have opposite signs" in hint
    assert res["near_miss"]  # no other gate failed: worth the one repair turn, which gets the hint


@pytest.mark.parametrize("measured", [
    {"raw_ic": 0.05, "neutralized_ic": 0.03}, {"raw_ic": -0.05, "neutralized_ic": -0.03},  # same sign
    {"raw_ic": 0.05, "neutralized_ic": 0.0}, {"raw_ic": 0.0, "neutralized_ic": -0.03},  # zero on one side
    {"raw_ic": -0.05}, {"neutralized_ic": -0.03}, {},  # not measured (no purification): not a flip either
])
def test_probe_does_not_call_same_sign_zero_or_unmeasured_ic_a_flip(
    measured: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    res = _probe_with_metrics(monkeypatch, **measured)

    assert res["passes"] and res["rejection_reasons"] == []


@pytest.mark.parametrize("train_ic, oos_ic, reasons", [
    (0.03, 0.05, []), (-0.03, -0.05, []),  # same sign, strong enough on both sides
    (-0.03, 0.05, ["train_oos_sign_flip"]), (0.03, -0.05, ["train_oos_sign_flip"]),
    (0.01, 0.05, ["low_train_ic"]), (0.0, 0.05, ["low_train_ic"]),  # |train_ic| < 0.6 * ic_gate, or zero
    (float("nan"), 0.05, ["low_train_ic"]), (None, 0.05, ["low_train_ic"]),
    (0.03, float("nan"), ["low_neutralized_ic"]), (0.03, 0.0, ["low_neutralized_ic"]), (0.03, None, ["low_neutralized_ic"]),
])
def test_probe_requires_a_train_ic_of_the_validation_sign(
    train_ic, oos_ic, reasons: list, monkeypatch: pytest.MonkeyPatch,
) -> None:
    res = _probe_with_metrics(monkeypatch, train_ic=train_ic, oos_ic=oos_ic)

    assert res["passes"] == (not reasons) and res["rejection_reasons"] == reasons
    assert res["near_miss"] is False  # an edge only the validation window shows is not worth a repair turn
    json.dumps(res, allow_nan=False)  # NaN never reaches the JSON
    if reasons in (["train_oos_sign_flip"], ["low_train_ic"]):
        assert f"train_ic={res['train_ic']:+.4f}" in res["repair_hints"]["mutation_hints"][-1]


def test_probe_sanitizes_nan_metrics_for_json_and_near_miss(monkeypatch: pytest.MonkeyPatch) -> None:
    near = _probe_with_metrics(monkeypatch, raw_ic=float("nan"), oos_ic=0.05, fitness=float("nan"))

    assert near["rejection_reasons"] == ["nonpositive_fitness"] and near["near_miss"] is True
    json.dumps(near, allow_nan=False)


def test_val3_filter_drops_a_survivor_whose_train3_and_val3_ic_disagree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = {"status": "ok", "train_ic": -0.03, "oos_ic": 0.05, "sign_agree": 10, "fitness": 0.1,
               "residual_ic_ratio": 1.0, "exposure_r2": 0.1, "max_exposure_corr": 0.1}
    monkeypatch.setattr(mining, "eval_ic", lambda *a, **k: dict(metrics))

    kept = workflow._val3_filter(  # noqa: SLF001
        [mining.CandidateRecord(expression="x", origin="t")], panel=pd.DataFrame({"__pair__": ["A/USDT"]}),
        cfg=mining.MiningConfig(), prepared={"allowed_columns": ["x"], "feature_stats": {}}, wdir=tmp_path)

    report = json.loads((tmp_path / "val3_filter.json").read_text())["factors"]
    assert kept == [] and report == [{"expression": "x", "kept": False, "reasons": ["train_oos_sign_flip"],
                                      "train_ic": -0.03, "val3_ic": 0.05}]


def test_near_miss_repair_prompt_tells_the_agent_about_the_sign_flip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The longest hint list a near-miss can have: the flip on top of both exposure gates.
    res = _probe_with_metrics(monkeypatch, raw_ic=0.05, neutralized_ic=-0.03, exposure_r2=0.95, residual_ic_ratio=0.1)
    assert res["near_miss"] and res["rejection_reasons"] == ["low_residual_ratio", "high_exposure_r2", "ic_sign_flip"]
    prompts = []

    def agent(agent, workdir, prompt, cfg):
        workdir.mkdir(parents=True)
        prompts.append(prompt)
        return ""

    monkeypatch.setattr(agent_miner, "run_agent", agent)
    agent_miner.repair_near_miss("claude", tmp_path, res, {"name": "c0"}, {"feature_dictionary": [], "probe_command": "probe"},
                                 mining.MiningConfig())

    assert "have opposite signs" in prompts[0] and "ic_sign_flip" in prompts[0]


# B3 --------------------------------------------------------------------------------------------

def _assert_published(env: dict) -> None:
    loop = env["state"] / "iterations" / "loop_0001"
    for rel in ("context/prepare.json", "prompt.md", "agent_response.txt", "candidates.json", "probe_output.json",
                "evaluation.json"):
        assert (loop / rel).exists(), rel
    ctx = json.loads((loop / "context" / "prepare.json").read_text())
    assert pd.Timestamp(ctx["panel_max_date"]) < pd.Timestamp(WINDOWS["real_test3"][0], tz="UTC")
    assert set(ctx["family_quota_gaps"]) == set(mining.DEFAULT_FAMILIES) and ctx["feature_dictionary"]
    assert "agent_probe" in (loop / "prompt.md").read_text()
    evaluation = json.loads((loop / "evaluation.json").read_text())
    status = {row["expression"]: row["status"] for row in evaluation["candidates"]}
    # BAD has |raw_ic| >= ic_gate but fails only on exposure: one directed repair turn ran in loop/repair.
    assert status == {GOOD: "accepted", BAD: "rejected", REPAIR: "rejected"}
    assert "residual" in (loop / "repair" / "refinement_prompt.md").read_text().lower()

    wdir = env["state"] / "workflow"
    for name in ("prepare.json", "pre_holdout_panel.feather", "holdout_validation.json", "holdout_factor_report.json",
                 "holdout_exposure_report.json", "holdout_candidates.json"):
        assert (wdir / name).exists(), name
    factor_report = json.loads((wdir / "holdout_factor_report.json").read_text())
    row = factor_report["factors"][0]
    assert row["passes"] and row["holdout_ic"] > 0.1 and row["long_short_mean"] > 0
    assert {"turnover", "autocorr_lag_1", "autocorr_lag_24", "exposure_r2", "ic_lift_vs_random"} <= set(row)
    gate = json.loads((wdir / "portfolio_gate.json").read_text())
    assert gate["mode"] == "fmz" and gate["status"] == "passed" and set(gate["gates"]) == {"fmz"}
    result = gate["gates"]["fmz"]["result"]
    assert result["exchange"] == "Futures_OKX" and result["trades"] >= 80 and result["final_equity_ratio"] > 1.0
    assert json.loads(Path(result["curve"]).read_text())["final_stats"]["missed_targets"] == 0
    assert env["fmz"].names() == ["list_backtests", "run_backtest", "get_backtest", "get_backtest", "stop_backtest"]

    summary = json.loads((env["state"] / "workflow_summary.json").read_text())
    assert summary["status"] == "passed"
    export = json.loads(env["expressions"].read_text())
    # A new tag: no agent `mine` can start runs unconfined, and everything the run publishes says so.
    assert summary["agent_sandboxed"] is True and export["agent_sandboxed"] is True
    assert "agent_sandboxed: true" in (env["state"] / "workflow_summary.md").read_text()
    exported = export["expressions"]
    assert export["portfolio_gate"] == "fmz" and [r["expression"] for r in exported] == [GOOD]
    assert {"hypothesis", "orthogonality_claim", "train_ic", "oos_ic", "val_ic", "holdout_ic", "neutralized_ic",
            "exposure_r2", "turnover", "primary_family", "sign_agree", "origin"} <= set(exported[0])
    assert exported[0]["origin"].startswith("agent:") and exported[0]["holdout_ic"] > 0.1
    frozen = json.loads((wdir / "holdout_candidates.json").read_text())["survivors"][0]["frozen_direction"]
    assert exported[0]["frozen_direction"] == row["direction"] == frozen == 1.0

    memory = _memory(env)
    assert [c["expression"] for c in memory["factor_cards"]] == [GOOD] and "gate_pass" not in memory["factor_cards"][0]
    assert set(memory["factor_cards"][0]["metrics"]) == {"weighted_score", "oos_ic", "neutralized_ic", "exposure_r2"}
    assert BAD in [c["detail"]["expression"] for c in memory["failure_cards"]]
    with sqlite3.connect(env["hub"]) as conn:
        assert [r[0] for r in conn.execute("SELECT expression FROM factors")] == [GOOD]
        assert conn.execute("SELECT count(*) FROM deployments WHERE name = 'mine_unit'").fetchone()[0] == 1


# B4 --------------------------------------------------------------------------------------------

def test_workflow_fails_closed_without_export(env: dict, market: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(name, arguments):
        raise RuntimeError(f"HTTP 503 on {name}")

    # One agent round, then resume=True re-runs only the holdout stages for each way the FMZ gate fails.
    cases = [
        ({"portfolio_gate_min_final_equity": 10.0}, env["fmz"], "final_equity_ratio="),  # 10x in eight weeks: unreachable
        ({}, refuse, "HTTP 503 on list_backtests"),  # FMZ cannot be reached
        ({}, FakeFmz(market["fmz_bars"], edit=lambda r: {**r, "errors": 1, "error_lines": ["boom"]}), "1 error(s)"),
    ]
    for i, (overrides, call, reason) in enumerate(cases):
        monkeypatch.setattr(fmz_backtest, "call_tool", call)
        with pytest.raises(RuntimeError, match="portfolio_fmz"):
            workflow.run_agentic_factor_workflow(_cfg(market, purify_basis="n8", stop_before_holdout=False, **overrides), tag="unit", resume=i > 0)

        summary = json.loads((env["state"] / "workflow_summary.json").read_text())
        assert summary["status"] == "gate_failed" and summary["failed_gates"] == ["portfolio_fmz"]
        assert summary["agent_sandboxed"] is True
        gate = json.loads((env["state"] / "workflow" / "portfolio_gate.json").read_text())
        assert gate["mode"] == "fmz" and gate["status"] == "failed" and gate["failed_gates"] == ["fmz"]
        assert reason in gate["gates"]["fmz"]["reason"]
        assert not env["expressions"].exists()
        assert not env["hub"].exists() or sqlite3.connect(env["hub"]).execute(
            "SELECT count(*) FROM sqlite_master WHERE name = 'factors'").fetchone()[0] == 0
    assert len(_calls(env["log"])) == 2  # loop 1 + repair, only in the first run
    # Holdout and tool (FMZ) failures stay in the run directory; memory keeps only Stage 2/3 rejections.
    cards = _memory(env)["failure_cards"]
    assert {c["detail"]["stage"] for c in cards} == {"mining"} and GOOD not in [c["detail"]["expression"] for c in cards]


# B5 --------------------------------------------------------------------------------------------

def test_workflow_publishes_and_failure_memory_reaches_next_round_and_resume_skips_agent(
    env: dict, market: dict,
) -> None:
    passed = workflow.run_agentic_factor_workflow(_cfg(market, rounds=2, purify_basis="n8", stop_before_holdout=False), tag="unit", resume=False)

    assert [c.expression for c in passed] == [GOOD]
    _assert_published(env)
    it = env["state"] / "iterations"
    assert [(c["agent"], c["argv"], c["cwd"]) for c in _calls(env["log"])] == [
        ("claude", ["-p"], str(it / "loop_0001")), ("claude", ["-p"], str(it / "loop_0001" / "repair")),
        ("claude", ["-p"], str(it / "loop_0002"))]  # loop 1 + its repair turn + loop 2

    ctx2 = json.loads((env["state"] / "iterations" / "loop_0002" / "context" / "prepare.json").read_text())
    assert BAD in [a["expression"] for a in ctx2["avoid_examples"]]
    assert GOOD in [p["expression"] for p in ctx2["pool"]]
    assert BAD in (env["state"] / "iterations" / "loop_0002" / "prompt.md").read_text()
    # loop 2's `zscore(noise_a)` is the full-sample form: the workflow's own re-evaluation rejects it too
    loop2 = json.loads((it / "loop_0002" / "evaluation.json").read_text())["candidates"]
    assert [(r["expression"], r["status"], r["probe"]["rejection_reasons"]) for r in loop2] == [
        ("zscore(noise_a)", "rejected", ["lookahead"])]

    passed = workflow.run_agentic_factor_workflow(_cfg(market, rounds=2, purify_basis="n8", stop_before_holdout=False), tag="unit", resume=True)

    assert [c.expression for c in passed] == [GOOD]
    assert len(_calls(env["log"])) == 3  # both loops were checkpointed; no new agent turns
    # The re-run moved the first export aside and, having passed, wrote its own export and Hub deployment.
    assert env["expressions"].exists() and len(list((env["state"] / "superseded").glob("*/freqai_expressions_unit.json"))) == 1
    with sqlite3.connect(env["hub"]) as conn:
        assert conn.execute("SELECT count(*) FROM deployments WHERE name = 'mine_unit'").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM deployments").fetchone()[0] == 2


def test_rerun_retires_the_earlier_export_and_hub_deployment_before_any_work(
    env: dict, market: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_market.factor_lab.live_evaluator import load_live_selected_factors

    workflow.run_agentic_factor_workflow(_cfg(market, stop_before_holdout=False), tag="unit", resume=False)
    first = env["expressions"].read_text()
    with sqlite3.connect(env["hub"]) as conn:
        conn.execute("UPDATE deployments SET is_active = 1")  # as if someone activated it in the Hub UI
    # What `rank-export --tag unit` leaves behind: a selection drawn from the ungated checkpoint survivors.
    ungated = env["tmp"] / "artifacts" / "rank_portfolio" / "unit" / "selected_factors.json"
    ungated.parent.mkdir(parents=True)
    ungated.write_text(json.dumps({"factors": [{"expression": BAD, "oos_ic": 0.1}]}), encoding="utf-8")
    assert load_live_selected_factors(tag="unit")[1]["source"] == str(env["expressions"])

    def interrupted(**_):
        raise KeyboardInterrupt

    monkeypatch.setattr(mining, "build_big", interrupted)  # the re-run dies before it reaches any gate
    with pytest.raises(KeyboardInterrupt):
        workflow.run_agentic_factor_workflow(_cfg(market, stop_before_holdout=False), tag="unit", resume=True)

    assert not env["expressions"].exists() and not (env["state"] / "workflow_summary.json").exists()
    kept = list((env["state"] / "superseded").glob("*/freqai_expressions_unit.json"))
    assert len(kept) == 1 and kept[0].read_text() == first  # moved aside, not deleted
    assert (kept[0].parent / "workflow_summary.json").exists()
    with sqlite3.connect(env["hub"]) as conn:
        rows = conn.execute("SELECT name, is_active FROM deployments").fetchall()
    assert len(rows) == 1 and rows[0][0].startswith("mine_unit.superseded_") and rows[0][1] == 0
    with pytest.raises(FileNotFoundError, match="no gated export"):  # not the checkpoint survivors,
        load_live_selected_factors(tag="unit")  # nor the rank-export selection drawn from them


def test_rerun_retires_the_export_in_the_repository_user_data_too(
    env: dict, market: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_market.factor_lab.live_evaluator import load_live_selected_factors

    # An export a run with another AGENT_MARKET_USER_DATA_ROOT left in the repository's user_data/.
    old = env["tmp"] / "repo_user_data" / "freqai_expressions_unit.json"
    old.parent.mkdir()
    old.write_text(json.dumps({"expressions": [{"name": "f1", "expression": GOOD, "direction": 1.0}]}), encoding="utf-8")
    assert load_live_selected_factors(tag="unit")[1]["source"] == str(old)

    def interrupted(**_):
        raise KeyboardInterrupt

    monkeypatch.setattr(mining, "build_big", interrupted)  # the re-run dies before it reaches any gate
    with pytest.raises(KeyboardInterrupt):
        workflow.run_agentic_factor_workflow(_cfg(market, stop_before_holdout=False), tag="unit")

    assert not old.exists() and len(list((env["state"] / "superseded").glob("*/freqai_expressions_unit.json"))) == 1
    with pytest.raises(FileNotFoundError, match="no gated export"):
        load_live_selected_factors(tag="unit")


def test_rerun_keeps_both_exports_when_each_user_data_root_holds_one(
    env: dict, market: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = env["tmp"] / "repo_user_data" / "freqai_expressions_unit.json"
    repo.parent.mkdir()
    for path, name in ((env["expressions"], "from_root"), (repo, "from_repo")):
        path.write_text(json.dumps({"expressions": [{"name": name, "expression": GOOD, "direction": 1.0}]}),
                        encoding="utf-8")

    def interrupted(**_):
        raise KeyboardInterrupt

    monkeypatch.setattr(mining, "build_big", interrupted)
    with pytest.raises(KeyboardInterrupt):
        workflow.run_agentic_factor_workflow(_cfg(market, stop_before_holdout=False), tag="unit")

    kept = (env["state"] / "superseded").rglob("freqai_expressions_unit.json")
    assert sorted(json.loads(p.read_text())["expressions"][0]["name"] for p in kept) == ["from_repo", "from_root"]
    assert not repo.exists() and not env["expressions"].exists()


def test_legacy_checkpoint_without_new_fields_still_loads(env: dict) -> None:
    env["state"].mkdir(parents=True)
    (env["state"] / "latest.json").write_text(json.dumps({
        "loop": 3, "survivors": [{"expression": "close", "origin": "seed", "train_ic": 0.1}], "all_evaluated": ["close"],
    }), encoding="utf-8")
    loop, survivors, evaluated = mining.load_state("unit")
    assert loop == 3 and survivors[0].holdout_ic == 0.0 and survivors[0].hypothesis == "" and evaluated == {"close"}



def test_resume_drops_checkpoint_survivors_the_probe_now_rejects(
    env: dict, market: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    monkeypatch.setenv("AGENT_MARKET_FAKE_AGENT_PLAN", json.dumps({"1": [GOOD], "repair": REPAIR}))
    workflow.run_agentic_factor_workflow(_cfg(market, stop_before_holdout=False), tag="unit", resume=False)
    loop, survivors, evaluated = mining.load_state("unit")
    leaky = f"z({GOOD})"  # a survivor of an older run, saved before the probe rejected z() as look-ahead
    # ... and one saved before the probe rejected a raw IC and a neutralized IC of opposite signs
    flipped = replace(survivors[0], expression="noise_b", neutralized_ic=-survivors[0].neutralized_ic)
    assert survivors[0].raw_ic * flipped.neutralized_ic < 0
    saved = _cfg(market)
    workflow._prepare_config(saved)  # noqa: SLF001 - resume refuses a checkpoint that records no windows
    mining.save_state("unit", loop, [survivors[0], replace(survivors[0], expression=leaky), flipped], evaluated, saved)

    # Pruning off: nothing but the resume filter stands between the flipped survivor and the frozen selection.
    selected = workflow.run_agentic_factor_workflow(_cfg(market, prune_vampire_factors=False, stop_before_holdout=False), tag="unit", resume=True)

    assert [c.expression for c in selected] == [GOOD]
    summary = json.loads((env["state"] / "workflow_summary.json").read_text())
    assert summary["n_survivors"] == 1 and summary["resume_dropped_lookahead"] == [leaky]
    assert summary["resume_dropped_ic_sign_flip"] == ["noise_b"]
    report = (env["state"] / "workflow_summary.md").read_text()
    assert f"`{leaky}`" in report and "IC sign flip (raw against neutralized): `noise_b`" in report

# Review fixes: frozen selection (B1), search-period-only memory (B2), N1-N3 ---------------------

def test_frozen_selection_passes_or_fails_as_a_whole_and_memory_keeps_search_period_only(
    env: dict, market: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_market.factor_memory import FactorMemoryStore

    store = FactorMemoryStore(_memory_path(env))  # a REAL_TEST3 failure card left by an older run
    store.merge_payload({"failure_cards": [{"failure_id": "holdout:legacy", "timeframe": "4h",
                                            "detail": {"expression": "legacy_holdout_leak", "stage": "holdout",
                                                       "timeframe": "4h", "reasons": ["random_lift"]}}]})
    store.save()
    monkeypatch.setenv("AGENT_MARKET_FAKE_AGENT_PLAN", json.dumps({"1": [GOOD, FLIP], "repair": REPAIR}))
    wdir = env["state"] / "workflow"
    ledger = env["tmp"] / "artifacts" / "factor_lab" / "holdout_looks.jsonl"
    real_audit, rows_at_audit = holdout_audit.audit_factors, []

    def audit(*args, **kwargs):  # the look is on record before the first REAL_TEST3 row is read
        rows_at_audit.append(len(ledger.read_text().splitlines()))
        return real_audit(*args, **kwargs)

    monkeypatch.setattr(holdout_audit, "audit_factors", audit)

    with pytest.raises(RuntimeError, match="factor_audit"):
        workflow.run_agentic_factor_workflow(_cfg(market, stop_before_holdout=False), tag="unit", resume=False)
    failed_look = json.loads((env["state"] / "workflow_summary.json").read_text())["holdout_look"]
    assert failed_look["look"] == 1 and failed_look["rows"] == 1

    ctx = json.loads((env["state"] / "iterations" / "loop_0001" / "context" / "prepare.json").read_text())
    assert "legacy_holdout_leak" not in [a["expression"] for a in ctx["avoid_examples"]]
    report = json.loads((wdir / "holdout_factor_report.json").read_text())
    assert {r["expression"]: r["passes"] for r in report["factors"]} == {GOOD: True, FLIP: False}
    assert "sign_matches_validation" in next(r for r in report["factors"] if r["expression"] == FLIP)["failed_checks"]
    assert report["pass_rate"] == 0.5 and report["status"] == "failed"  # 1/2 < 0.7: the whole batch is rejected
    assert not (wdir / "holdout_candidates.json").exists() and not env["expressions"].exists()
    assert [c["detail"]["expression"] for c in _memory(env)["failure_cards"]] == ["legacy_holdout_leak"]
    # The frozen selection is in memory although REAL_TEST3 rejected it: a card never says what the holdout said.
    assert sorted(c["expression"] for c in _memory(env)["factor_cards"]) == sorted([GOOD, FLIP])
    examples_after_failure = agent_miner.memory_examples(FactorMemoryStore(_memory_path(env)), _cfg(market))

    # The tag as a run before the opencode / hermes channels were removed left it: their fields in both saved
    # configs, the gate fields under the lean_gate_* names they had then, and the mark of an agent that ran without
    # confinement.
    for path, mark in ((env["state"] / "latest.json", {}), (wdir / "prepare.json", {"agent_sandboxed": False})):
        saved = json.loads(path.read_text())
        saved["config"] = {k.replace("portfolio_gate_", "lean_gate_"): v for k, v in saved["config"].items()}
        assert sum(k.startswith("lean_gate_") for k in saved["config"]) == len(GATE_SETTINGS)
        saved["config"].update(REMOVED_AGENT_FIELDS)
        path.write_text(json.dumps({**saved, **mark}), encoding="utf-8")

    # Resumed with an agent that has no tools: the old configs load, and the loops it keeps keep their mark.
    selected = workflow.run_agentic_factor_workflow(
        _cfg(market, holdout_min_pass_rate=0.5, portfolio_gate_min_final_equity=0.85, agent="openai", stop_before_holdout=False),
        tag="unit",
        resume=True,
    )

    order = [c.expression for c in selected]
    assert sorted(order) == sorted([GOOD, FLIP])  # FLIP failed on its own and is still kept
    assert [c["expression"] for c in json.loads((wdir / "holdout_candidates.json").read_text())["survivors"]] == order
    export = json.loads(env["expressions"].read_text())
    assert [r["expression"] for r in export["expressions"]] == order
    # Same window, same frozen selection, a looser pass rate: a second distinct look, and it is on the record.
    summary = json.loads((env["state"] / "workflow_summary.json").read_text())
    assert rows_at_audit == [1, 2]
    assert summary["holdout_look"]["look"] == 2 and summary["holdout_look"]["rows"] == 2
    assert (summary["agent"], summary["agent_sandboxed"], export["agent_sandboxed"]) == ("openai", False, False)
    assert export["holdout_look"] == summary["holdout_look"] != failed_look
    assert "set #2 tried on this window, 2 holdout run(s)" in (env["state"] / "workflow_summary.md").read_text()
    assert json.loads((wdir / "prepare.json").read_text())["config"]["purify_basis"] == "lean_k2"
    memory = _memory(env)
    assert sorted(c["expression"] for c in memory["factor_cards"]) == sorted(order)
    assert {c["search_cut"] for c in memory["factor_cards"]} == {summary["pre_holdout_cut"]}
    assert all("gate_pass" not in c and "holdout_ic" not in c["metrics"] for c in memory["factor_cards"])
    assert agent_miner.memory_examples(FactorMemoryStore(_memory_path(env)), _cfg(market)) == examples_after_failure
    assert [c["detail"]["expression"] for c in memory["failure_cards"]] == ["legacy_holdout_leak"]


def test_no_resume_moves_older_loops_aside_and_the_unsandboxed_mark_outlives_it(
    env: dict, market: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    workflow.run_agentic_factor_workflow(_cfg(market, rounds=2, stop_before_holdout=False), tag="unit", resume=False)  # loops 1-2
    prepare = env["state"] / "workflow" / "prepare.json"  # as an agent without confinement left it, before the removal
    prepare.write_text(json.dumps({**json.loads(prepare.read_text()), "agent_sandboxed": False}), encoding="utf-8")
    (env["bin"] / "claude").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")  # the agent now dies at once
    with pytest.raises(RuntimeError, match="claude CLI failed"):  # --no-resume, stopped before loop 1 is saved
        workflow.run_agentic_factor_workflow(_cfg(market, rounds=2, stop_before_holdout=False), tag="unit", resume=False)

    # The earlier checkpoint and loops were moved aside, not deleted, so no later resume can pick them up.
    old = env["state"] / "superseded"
    assert len(list(old.glob("*/latest.json"))) == 1 and len(list(old.glob("*/iterations/loop_0002/candidates.json"))) == 1
    assert not (env["state"] / "latest.json").exists()
    turns = []

    def claude_turn(agent, ldir, prompt, cfg):
        turns.append(ldir.name)
        return json.dumps({"candidates": [{"name": "g", "expression": GOOD}]})

    monkeypatch.setattr(agent_miner, "run_agent", claude_turn)
    workflow.run_agentic_factor_workflow(_cfg(market, rounds=2, stop_before_holdout=False), tag="unit", resume=True)

    assert turns == ["loop_0001", "loop_0002"]  # both loops ran again: nothing of the earlier run was reused
    # The mark is per tag, --no-resume included: this result is still not recorded as a sandboxed one.
    summary = json.loads((env["state"] / "workflow_summary.json").read_text())
    assert (summary["agent"], summary["agent_sandboxed"]) == ("claude", False)
    assert json.loads(env["expressions"].read_text())["agent_sandboxed"] is False


def test_resume_refuses_a_checkpoint_with_other_workflow_mode(env: dict, market: dict) -> None:
    # A prior non-workflow checkpoint of the same tag, windows and data: must be refused on resume.
    prior = _cfg(market)
    workflow._prepare_config(prior)  # noqa: SLF001
    prior.workflow_mode, prior.eval_mode = False, "prior"
    mining.save_state("unit", 1, [mining.CandidateRecord(expression=GOOD, origin="dsl", oos_ic=0.5)], {GOOD}, prior)

    with pytest.raises(ValueError, match=r"other or unrecorded workflow_mode(, search_view)? than this run.*--no-resume"):
        workflow.run_agentic_factor_workflow(_cfg(market), tag="unit", resume=True)

    assert not _calls(env["log"]) and (env["state"] / "latest.json").exists()  # refused before any work


def test_resume_refuses_a_checkpoint_written_under_other_windows(env: dict, market: dict) -> None:
    workflow.run_agentic_factor_workflow(_cfg(market, stop_before_holdout=False), tag="unit", resume=False)
    calls = len(_calls(env["log"]))
    # Every window moved earlier: the first run's VAL3 now lies inside this run's REAL_TEST3.
    earlier = {"train3": ("2023-12-01", "2024-01-10"), "val3": ("2024-01-10", "2024-02-20"),
               "val_windows": (("2024-01-10", "2024-02-20"),), "real_test3": ("2024-02-20", "2024-05-20")}

    with pytest.raises(ValueError, match=r"real_test3, train3, val3, val_windows .*--no-resume"):
        workflow.run_agentic_factor_workflow(_cfg(market, rounds=2, stop_before_holdout=False, **earlier), tag="unit", resume=True)

    assert len(_calls(env["log"])) == calls and env["expressions"].exists()  # refused before any work


def test_prepare_json_from_before_the_mark_counts_as_unsandboxed(
    env: dict, market: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    wdir = env["state"] / "workflow"
    wdir.mkdir(parents=True)
    # Written before `agent_sandboxed` existed: it names the last agent only, not the ones that wrote earlier loops.
    (wdir / "prepare.json").write_text(json.dumps({"tag": "unit", "agent": "claude"}), encoding="utf-8")

    def interrupted(*_, **__):
        raise KeyboardInterrupt

    monkeypatch.setattr(agent_miner, "run_agent", interrupted)  # stop once prepare.json is written
    with pytest.raises(KeyboardInterrupt):
        workflow.run_agentic_factor_workflow(_cfg(market, agent="openai"), tag="unit")

    assert json.loads((wdir / "prepare.json").read_text())["agent_sandboxed"] is False


def test_holdout_look_ledger_counts_distinct_fingerprints_per_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGENT_MARKET_ARTIFACTS_ROOT", str(tmp_path))
    up = mining.CandidateRecord(expression="close", origin="t", raw_ic=0.1, neutralized_ic=0.1, oos_ic=0.1)
    down = mining.CandidateRecord(expression="close", origin="t", raw_ic=-0.1, neutralized_ic=-0.1, oos_ic=-0.1)
    cfg = mining.MiningConfig(real_test3=("2024-03-25", "2024-05-20"))

    def look(tag, cfg, selected, pairs=("BTC/USDT", "ETH/USDT")):
        out = workflow._record_holdout_look(tag, cfg, selected, pairs)  # noqa: SLF001
        return out["look"], out["rows"]

    assert look("a", cfg, [up]) == (1, 1)
    assert look("a", cfg, [up]) == (1, 2)  # the same look again: one more row, no new fingerprint
    assert look("b", cfg, [up]) == (1, 3)  # a new tag does not reset the count for the window
    assert look("b", cfg, [down]) == (2, 4)  # same expression, opposite direction
    loose = mining.MiningConfig(real_test3=("2024-03-25 00:00", "2024-05-20"), portfolio_gate_min_trades=1)
    assert look("b", loose, [down]) == (3, 5)  # a changed gate threshold; the window is the same instant
    changes = ({"portfolio_gate_rank_top_k": 7}, {"timeframe": "4h"}, {"purify_exposures": "market"},
               {"pair_reference": "ETH/USDT"}, {"llm_min_feature_coverage": 0.9})
    for n, other in enumerate(changes, start=1):
        changed = mining.MiningConfig(real_test3=("2024-03-25", "2024-05-20"), portfolio_gate_min_trades=1, **other)
        assert look("b", changed, [down]) == (3 + n, 5 + n), other  # another portfolio, data or audit: a new look
    assert look("b", loose, [down], pairs=("BTC/USDT",)) == (9, 11)  # other pairs read
    # The same verdict inputs from another machine or with the pairs listed in another order: not a new look.
    elsewhere = mining.MiningConfig(real_test3=("2024-03-25", "2024-05-20"), portfolio_gate_min_trades=1,
                                    cache_dir="/x/cache", llm_timeout=600, stale_timeout=600)
    assert look("b", elsewhere, [down], pairs=("ETH/USDT", "BTC/USDT")) == (9, 12)

    def two(agree: int) -> list:
        return [replace(down, sign_agree=agree), replace(down, expression="open", sign_agree=5)]

    assert look("b", loose, two(5)) == (10, 13)
    assert look("b", loose, two(9)) == (11, 14)  # same expressions and IC signs, other weights in the gate
    monkeypatch.setenv("RP_DAILY_LOSS_LIMIT", "0.01")
    assert look("b", loose, two(9)) == (12, 15)  # an RP_* variable changes the gate's risk settings
    assert look("c", mining.MiningConfig(real_test3=("2024-06-01", "2024-07-01")), [up]) == (1, 1)  # another window

    rows = [json.loads(line) for line in (tmp_path / "factor_lab" / "holdout_looks.jsonl").read_text().splitlines()]
    assert [r["tag"] for r in rows] == ["a", "a"] + ["b"] * 13 + ["c"]  # append-only, in order
    assert all(
        {"at", "tag", "real_test3", "fingerprint"}.issubset(r) and r["at"].endswith("Z") for r in rows
    )
    assert rows[0]["real_test3"] == rows[4]["real_test3"] == ["2024-03-25T00:00:00+00:00", "2024-05-20T00:00:00+00:00"]


EARLY_CUT = "2024-01-01 00:00:00+00:00"  # before the default REAL_TEST3, so the cards below may reach the prompt


def test_prompt_uses_only_cards_whose_data_ends_by_this_runs_cut(tmp_path: Path) -> None:
    from agent_market.factor_memory import FactorMemoryStore

    cfg = mining.MiningConfig(timeframe="4h", real_test3=("2024-03-25", "2024-05-20"))
    cut = holdout_audit.search_cut(cfg)  # val3[0] minus the embargo: a card made after VAL3 was seen stays out
    cuts = {"earlier": EARLY_CUT, "equal": str(cut), "later": str(cut + pd.Timedelta(hours=4)), "unrecorded": None}
    store = FactorMemoryStore(tmp_path / "memory.json")
    store.merge_payload({
        "factor_cards": [{"card_id": f"t:{k}", "name": k, "expression": f"f_{k}", "timeframe": "4h",
                          "universe": ["BTC/USDT"], "target_col": "y", "metrics": {"weighted_score": 0.1},
                          **({"search_cut": c} if c else {})} for k, c in cuts.items()],
        "failure_cards": [{"failure_id": f"mining:{k}", "timeframe": "4h", **({"search_cut": c} if c else {}),
                           "detail": {"expression": f"x_{k}", "stage": "mining", "timeframe": "4h",
                                      "reasons": ["low_neutralized_ic"]}} for k, c in cuts.items()],
    })

    memory = agent_miner.memory_examples(store, cfg)

    assert sorted(c["expression"] for c in memory["factor_cards"]) == ["f_earlier", "f_equal"]
    assert sorted(a["expression"] for a in memory["avoid_examples"]) == ["x_earlier", "x_equal"]
    assert len(store.factor_cards) == len(store.failure_cards) == 4  # left out of the prompt, kept in the store


def test_avoid_examples_are_the_most_recent_failures(tmp_path: Path) -> None:
    from agent_market.factor_memory import FactorMemoryStore

    def card(i: int, at: str) -> dict:
        return {"failure_id": f"mining:{i}", "timeframe": "4h", "generated_at": at, "search_cut": EARLY_CUT,
                "detail": {"expression": f"e{i}", "stage": "mining", "timeframe": "4h", "reasons": ["low_neutralized_ic"]}}

    store = FactorMemoryStore(tmp_path / "memory.json")
    store.merge_payload({"failure_cards": [card(i, f"2026-01-{i + 1:02d}T00:00:00Z") for i in range(12)]})
    store.merge_payload({"failure_cards": [card(0, "2026-02-01T00:00:00Z")]})  # rejected again: same slot, new date

    avoid = agent_miner.memory_examples(store, mining.MiningConfig(timeframe="4h"))["avoid_examples"]

    assert [a["expression"] for a in avoid] == ["e0", *(f"e{i}" for i in range(11, 2, -1))]  # e1 and e2 are the oldest


def test_prompt_is_the_same_whatever_real_test3_wrote_on_the_cards(tmp_path: Path) -> None:
    from agent_market.factor_memory import FactorMemoryStore

    cfg = mining.MiningConfig(timeframe="4h")

    def prompt(holdout: dict) -> tuple:
        """Three 4h cards with TRAIN3 + VAL3 scores 0.3 / 0.2 / 0.1, plus whatever REAL_TEST3 left on each."""
        store = FactorMemoryStore(tmp_path / "memory.json")  # never saved: each call starts empty
        store.merge_payload({"factor_cards": [
            {"card_id": f"t:{i}", "name": f"f{i}", "expression": f"e{i}", "hypothesis": "h", "timeframe": tf,
             "universe": ["BTC/USDT:USDT"], "target_col": "y", "run_id": "t", "category_tags": ["momentum"],
             "search_cut": EARLY_CUT, **holdout.get(i, {}), "metrics": {"weighted_score": 0.3 - i / 10, "oos_ic": 0.03, "neutralized_ic": 0.02,
                                               "exposure_r2": 0.1, **holdout.get(i, {}).get("metrics", {})}}
            for i, tf in enumerate(["4h", "4h", "4h", "1h"])]})
        ctx = agent_miner.write_context(
            tmp_path / "loop", tag="t", loop=1, cfg=cfg, panel_path=tmp_path / "panel.feather", panel_max_date="2024-03-01",
            cut="2024-03-20", allowed_columns=[], feature_stats={}, usable_features=[], survivors=[],
            memory=agent_miner.memory_examples(store, cfg), rejection_stats={})
        return (ctx["factor_cards"], (tmp_path / "loop" / "prompt.md").read_text(),
                (tmp_path / "loop" / "context" / "prepare.json").read_text())

    passed_first = prompt({0: {"gate_pass": True, "pareto": True, "metrics": {"holdout_ic": 0.4, "blind_ic": 0.4}}})
    passed_last = prompt({1: {"gate_pass": True, "holdout_turnover": 0.2},
                          2: {"gate_pass": True, "metrics": {"holdout_ic": 0.9, "holdout_exposure_r2": 0.0}}})

    assert passed_first == passed_last == prompt({})
    cards = passed_first[0]
    assert [c["expression"] for c in cards] == ["e0", "e1", "e2"]  # best TRAIN3 + VAL3 score first; the 1h card is out
    assert {k for c in cards for k in [*c, *c["metrics"]]} == {
        "card_id", "name", "expression", "hypothesis", "timeframe", "universe", "category_tags", "metrics",
        "weighted_score", "oos_ic", "neutralized_ic", "exposure_r2"}


def test_openai_reply_json_skips_prose_braces(tmp_path: Path) -> None:
    payload = {"candidates": [{"expression": GOOD}]}
    fenced = f'Use {{x}} braces.\n```json\n{json.dumps(payload)}\n```\nthen {{"a": 1}}'
    bare = f"Plan {{step}}: {json.dumps(payload)} -- done {{ok}}"
    assert agent_miner._json_object(fenced) == payload  # noqa: SLF001
    rows = agent_miner.read_candidates(tmp_path / "candidates.json", response_text=bare)
    assert [r["expression"] for r in rows] == [GOOD]


def test_removed_agent_channels_are_refused_and_auto_means_claude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def resolve(agent: str) -> str:
        return agent_miner.resolve_agent(mining.MiningConfig(agent=agent))

    def install(name: str) -> None:
        (tmp_path / name).write_text("#!/bin/sh\n", encoding="utf-8")
        (tmp_path / name).chmod(0o755)

    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(agent_miner.subprocess, "run", lambda *_, **__: pytest.fail("no agent may be started"))
    for name in ("opencode", "hermes"):
        install(name)  # on PATH or not: the channel is gone
        with pytest.raises(ValueError, match="unsupported --agent"):
            resolve(name)
        with pytest.raises(ValueError, match="unsupported agent"):  # no default branch to fall through to
            agent_miner.run_agent(name, tmp_path / "loop", "PROMPT", mining.MiningConfig())
    with pytest.raises(RuntimeError, match=r"--agent openai"):
        resolve("auto")
    with pytest.raises(RuntimeError, match="`claude` on PATH"):
        resolve("claude")
    assert resolve("openai") == "openai"
    install("claude")
    assert resolve("claude") == resolve("auto") == "claude"


def test_configs_saved_with_the_removed_agent_fields_still_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import asdict

    from agent_market.factor_lab import rank_portfolio_selection

    plain = json.loads(json.dumps(asdict(mining.MiningConfig(timeframe="4h", **WINDOWS))))
    old = {**plain, **REMOVED_AGENT_FIELDS}
    assert agent_probe.config_from_dict(old) == agent_probe.config_from_dict(plain)  # a loop's context/prepare.json
    monkeypatch.setattr(mining, "LAB_STATE", tmp_path)
    (tmp_path / "mining" / "old").mkdir(parents=True)
    (tmp_path / "mining" / "old" / "latest.json").write_text(json.dumps({"config": old}), encoding="utf-8")
    loaded = rank_portfolio_selection._mining_config_from_tag("old")  # noqa: SLF001 - a checkpoint
    assert loaded == mining.MiningConfig(**plain) and not set(REMOVED_AGENT_FIELDS) & set(asdict(loaded))


def test_configs_saved_under_the_old_gate_names_load_with_their_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import asdict

    from agent_market.factor_lab import rank_portfolio_selection

    def gate(cfg: mining.MiningConfig) -> dict:
        return {k: getattr(cfg, f"portfolio_gate_{k}") for k in GATE_SETTINGS}

    assert all(gate(mining.MiningConfig())[k] != v for k, v in GATE_SETTINGS.items())  # a dropped key would show
    plain = json.loads(json.dumps(asdict(mining.MiningConfig(timeframe="4h", **WINDOWS))))
    new = {f"portfolio_gate_{k}": v for k, v in GATE_SETTINGS.items()}
    # As a build before the rename saved it: every gate field under its old name, none under the new one.
    old = {**{k: v for k, v in plain.items() if k not in new}, **{f"lean_gate_{k}": v for k, v in GATE_SETTINGS.items()}}
    monkeypatch.setattr(mining, "LAB_STATE", tmp_path)
    checkpoint = tmp_path / "mining" / "old" / "latest.json"
    checkpoint.parent.mkdir(parents=True)
    candidate_state = tmp_path / "holdout_candidates.json"

    def from_checkpoint(saved: dict) -> mining.MiningConfig:
        checkpoint.write_text(json.dumps({"config": saved}), encoding="utf-8")
        return rank_portfolio_selection._mining_config_from_tag("old")  # noqa: SLF001

    def from_candidate_state(saved: dict) -> mining.MiningConfig:
        candidate_state.write_text(json.dumps({"config": saved, "survivors": []}), encoding="utf-8")
        return rank_portfolio_selection._mining_config_from_candidate_state(candidate_state, tag="absent")  # noqa: SLF001

    # config_from_dict reads a loop's context/prepare.json.
    for load in (agent_probe.config_from_dict, from_checkpoint, from_candidate_state):
        assert gate(load(old)) == GATE_SETTINGS, load
        # Saved under both names, the new key first so that a last-key-wins loader would fail here: the new one counts.
        assert gate(load({"portfolio_gate_min_trades": 3, **old})) == {**GATE_SETTINGS, "min_trades": 3}, load
    checkpoint.write_text(json.dumps({"config": old}), encoding="utf-8")
    assert mining.load_state_config("old") == {**plain, **new}  # what the export and the resume check read


def test_claude_agent_command_is_least_privilege(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, len(calls) - 1, stdout=f"turn {len(calls)}")

    monkeypatch.setattr(agent_miner.subprocess, "run", fake_run)
    monkeypatch.setenv("ORCA_TOKEN", "x")
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(tmp_path))
    cfg = mining.MiningConfig(agent="claude", max_turns=7)
    assert agent_miner.run_agent("claude", tmp_path, "PROMPT", cfg) == "turn 1"
    cmd, kwargs = calls[0]
    assert cmd[:3] == ["claude", "-p", "PROMPT"] and kwargs["cwd"] == str(tmp_path)
    assert "HOME" in kwargs["env"] and kwargs["env"]["AGENT_MARKET_USER_DATA_ROOT"] == str(tmp_path)
    assert not {"ORCA_TOKEN", "OPENAI_API_KEY"} & set(kwargs["env"])  # allowlisted env only
    assert cmd[cmd.index("--max-turns") + 1] == "7" and "--model" not in cmd
    assert {"--restricted", "--safe-mode", "--strict-mcp-config"} <= set(cmd) and "--mcp-config" not in cmd
    assert cmd[cmd.index("--permission-mode") + 1] == "dontAsk"
    assert not any("dangerously" in a or "bypass" in a.lower() for a in cmd)
    assert cmd[cmd.index("--tools") + 1] == "Read,Write,Edit,Glob,Grep,Bash"
    allowed = cmd[cmd.index("--allowedTools") + 1:]
    assert allowed == ["Read", "Write", "Edit", "Glob", "Grep",
                       f"Bash({sys.executable} -m agent_market.factor_lab.agent_probe:*)"]
    assert agent_miner.probe_command(tmp_path / "p.json").startswith(allowed[-1][5:-3] + " ")
    assert (tmp_path / "agent_response.txt").read_text(encoding="utf-8") == "turn 1"

    with pytest.raises(RuntimeError, match="exit code 1"):
        agent_miner.run_agent("claude", tmp_path, "PROMPT", mining.MiningConfig(agent_model="sonnet"))
    cmd = calls[1][0]
    assert cmd[cmd.index("--model") + 1] == "sonnet"
    assert (tmp_path / "agent_response.txt").read_text(encoding="utf-8") == "turn 2"

    # Reached max turns returns stdout instead of crashing, and _run_loop records 0 candidates cleanly
    monkeypatch.setattr(
        agent_miner.subprocess,
        "run",
        lambda c, **kw: subprocess.CompletedProcess(
            c, 1, stdout='{"results": [{"passes": false}]}\nError: Reached max turns (20)\n'
        ),
    )
    max_out = agent_miner.run_agent("claude", tmp_path, "PROMPT", cfg)
    assert "Reached max turns" in max_out
    monkeypatch.setattr(mining, "LAB_STATE", tmp_path / "lab_state_max")
    p_df = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=4, freq="4h", tz="UTC"),
        "__pair__": "BTC/USDT", "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0,
        "__fwd_ret__": 0.01, "__fwd_raw__": 0.01,
    })
    p_file = tmp_path / "p.feather"
    p_df.to_feather(p_file)
    from agent_market.factor_memory import FactorMemoryStore
    survivors_demo: list = []
    stats_out = workflow._run_loop(  # noqa: SLF001
        1,
        root=tmp_path / "run_max",
        agent="claude",
        tag="tmax",
        cfg=cfg,
        search_cfg=cfg,
        panel=p_df,
        prepared={
            "panel_path": p_file,
            "panel_max_date": "2026-01-01",
            "cut": "2026-01-02",
            "allowed_columns": ["close"],
            "feature_stats": {},
            "usable_features": [],
        },
        pairs=["BTC/USDT"],
        survivors=survivors_demo,
        evaluated=set(),
        store=FactorMemoryStore(tmp_path / "mem.json"),
        rejection_stats={},
    )
    assert dict(stats_out) == {} and survivors_demo == []
    eval_demo = json.loads((tmp_path / "run_max" / "iterations" / "loop_0001" / "evaluation.json").read_text(encoding="utf-8"))
    assert eval_demo["candidates"] == []
    ctx_demo = json.loads((tmp_path / "run_max" / "iterations" / "loop_0001" / "context" / "prepare.json").read_text(encoding="utf-8"))
    assert "roll_mean" in ctx_demo["allowed_functions"]
    assert not ({"rank_xs", "zscore_xs", "corr_xs", "neutralize", "z", "winsorize"} & set(ctx_demo["allowed_functions"]))
    rendered = (tmp_path / "run_max" / "iterations" / "loop_0001" / "prompt.md").read_text(encoding="utf-8")
    assert "`roll_mean(x, w)`" in rendered and '--expr="<EXPR>"' in rendered
    assert "`winsorize(x, p)`" not in rendered and "`z(x)`" not in rendered  # full-sample forms are not offered


def test_panel_builders_merge_side_features_causally_like_live(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agent_market.factor_lab import live_evaluator, rank_portfolio_signals

    data = tmp_path / "data"
    fut, cg, fund = data / "okx" / "futures", data / "coinglass", data / "funding"
    for d in (fut, cg, fund):
        d.mkdir(parents=True)
    rng = np.random.default_rng(3)
    dates = pd.date_range("2026-10-01", periods=60, freq="4h", tz="UTC")
    for sym in ("BTC", "ETH"):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        pd.DataFrame({"date": dates, "open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                      "volume": 1e3}).to_feather(fut / f"{sym}_USDT_USDT-4h-futures.feather")
        pd.DataFrame({"date": dates, "cg_oi_close": 1e8 + rng.normal(0, 1e6, len(dates)), "cg_funding_close": 0.001,
                      "cg_liq_long_usd": 5e4, "cg_liq_short_usd": 2e4}).to_feather(cg / f"{sym}_USDT-4h-cg.feather")
        pd.DataFrame({"date": pd.date_range("2026-09-28", periods=40, freq="8h", tz="UTC"),
                      "funding_rate": rng.normal(0, 1e-4, 40)}).to_feather(fund / f"{sym}_USDT-funding.feather")
    feat_file = tmp_path / "features.json"
    feat_file.write_text('{"features": []}', encoding="utf-8")
    monkeypatch.setattr(mining, "FEATURE_FILE", feat_file)
    monkeypatch.setattr(rank_portfolio_signals, "FEATURE_FILE", feat_file)
    side = ["funding_rate", "funding_z_200", "cg_oi_usd", "cg_oi_chg_4"]

    def build() -> pd.DataFrame:
        big, base_cols = mining.build_big(timeframe="4h", label_bars=3, data_dir=fut, data_venue="okx", pairs="auto",
                                          cache_dir=tmp_path / "cache")
        assert set(side) <= set(base_cols)
        return big.set_index(["__pair__", "date"])[side].sort_index()

    big = build()
    assert big.notna().any().all()
    feat = rank_portfolio_signals.load_feature_panel(pairs=["BTC/USDT", "ETH/USDT"], timeframe="4h",
                                                     data_venue="okx", data_dir=fut)
    pd.testing.assert_frame_equal(feat.set_index(["__pair__", "date"])[side].sort_index(), big, check_dtype=False)
    live = live_evaluator.enrich_pair_ohlcv_in_memory(pd.read_feather(fut / "BTC_USDT_USDT-4h-futures.feather"),
                                                      "BTC/USDT", timeframe="4h", feature_cfg={"features": []},
                                                      **live_evaluator.side_feature_dirs(fut))
    np.testing.assert_allclose(live[side].to_numpy(), big.loc["BTC/USDT"].to_numpy())

    t = dates[30]  # rewrite every side row after t: no column at or before t may move
    for path, col in [*((p, "cg_oi_close") for p in cg.glob("*.feather")),
                      *((p, "funding_rate") for p in fund.glob("*.feather"))]:
        df = pd.read_feather(path)
        df.loc[df["date"] > t, col] *= 3.0
        df.to_feather(path)
    altered = build()  # new side-file fingerprint: the cached panel is not reused
    before = big.index.get_level_values("date") <= t
    pd.testing.assert_frame_equal(altered[before], big[before])
    assert not np.allclose(altered[~before].to_numpy(), big[~before].to_numpy(), equal_nan=True)

    # Clean checkout fallback: when FEATURE_FILE (freqai_features_real.json) is absent, tracked freqai_features.json
    # in AGENT_MARKET_USER_DATA_ROOT must be resolved identically by build_big, load_feature_panel, and live_evaluator.
    ud_clean = tmp_path / "clean_ud"
    ud_clean.mkdir()
    (ud_clean / "freqai_features.json").write_text(
        json.dumps({"features": [{"name": "feat_custom_mom", "type": "momentum", "period": 6}]}),
        encoding="utf-8",
    )
    missing_real = ud_clean / "freqai_features_real.json"
    monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(ud_clean))
    monkeypatch.setattr(mining, "FEATURE_FILE", missing_real)
    monkeypatch.setattr(rank_portfolio_signals, "FEATURE_FILE", missing_real)
    monkeypatch.setattr(live_evaluator, "FEATURE_FILE", missing_real)
    big_clean, cols_clean = mining.build_big(timeframe="4h", label_bars=3, data_dir=fut, data_venue="okx",
                                             pairs="auto", no_cache=True)
    feat_clean = rank_portfolio_signals.load_feature_panel(pairs=["BTC/USDT", "ETH/USDT"], timeframe="4h",
                                                           data_venue="okx", data_dir=fut)
    live_clean = live_evaluator.enrich_pair_ohlcv_in_memory(
        pd.read_feather(fut / "BTC_USDT_USDT-4h-futures.feather"),
        "BTC/USDT", timeframe="4h", **live_evaluator.side_feature_dirs(fut),
    )
    assert "feat_custom_mom" in cols_clean
    assert "feat_custom_mom" in feat_clean.columns
    assert "feat_custom_mom" in live_clean.columns
    np.testing.assert_allclose(
        pd.to_numeric(feat_clean.loc[feat_clean["__pair__"] == "BTC/USDT", "feat_custom_mom"], errors="coerce").to_numpy(),
        pd.to_numeric(live_clean["feat_custom_mom"], errors="coerce").to_numpy(),
        equal_nan=True,
    )


def test_holdout_audit_drops_rows_and_masks_labels_at_or_after_real_test3_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = mining.MiningConfig(real_test3=("2024-01-05", "2024-01-07"), label_period=12, timeframe="1h")
    dates = pd.date_range("2024-01-01", "2024-01-08", freq="1h", tz="UTC")
    big = pd.concat([pd.DataFrame({"date": dates, "__pair__": p, "x": 1.0, "__fwd_ret__": 0.5, "__fwd_raw__": 0.5})
                     for p in ("A/USDT", "B/USDT")], ignore_index=True)
    seen = []

    class Stop(Exception):
        pass

    def capture(panel, *_, **__):
        seen.append(panel)
        raise Stop

    monkeypatch.setattr(holdout_audit.validation, "validate_panel", capture)
    with pytest.raises(Stop):
        holdout_audit.audit_factors(big, [], cfg, out_dir=tmp_path, base_feats=["x"])

    panel, rt1 = seen[0], pd.Timestamp(cfg.real_test3[1], tz="UTC")
    assert panel["date"].max() < rt1
    leaky = panel["date"] + pd.Timedelta(hours=12) >= rt1
    assert panel.loc[leaky, "__fwd_ret__"].isna().all() and panel.loc[leaky, "__fwd_raw__"].isna().all()
    assert (panel.loc[~leaky, "__fwd_ret__"] == 0.5).all() and leaky.sum() == 2 * 12


# Dollar ledger (factor_pnl): VAL3 pruning on pre-holdout rows, read-only REAL_TEST3 bill ---------------

CHURN = "alpha_sig + 6 * noise_a"  # positive VAL3 gross that fees and slippage turn negative: a fee vampire


def test_val3_dollar_ledger_prunes_fee_vampire_before_freeze_and_holdout_bill_is_export_only(
    env: dict, market: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_market.factor_lab import factor_pnl

    monkeypatch.setenv("AGENT_MARKET_FAKE_AGENT_PLAN", json.dumps({"1": [GOOD, CHURN], "repair": REPAIR}))
    seen, real = [], factor_pnl.evaluate_factor_dollars

    def spy(feature_panel, venue_panel, factors, cfg, **kw):
        seen.append({"start": kw["trading_start"], "feature_max": feature_panel["date"].max(),
                     "venue_max": venue_panel["date"].max(), "exprs": [f.expression for f in factors]})
        return real(feature_panel, venue_panel, factors, cfg, **kw)

    monkeypatch.setattr(factor_pnl, "evaluate_factor_dollars", spy)
    wdir = env["state"] / "workflow"

    selected = workflow.run_agentic_factor_workflow(_cfg(market, stop_before_holdout=False), tag="unit", resume=False)

    assert [c.expression for c in selected] == [GOOD]
    cut = holdout_audit.pre_holdout_cut(_cfg(market))
    assert pd.Timestamp(json.loads((wdir / "prepare.json").read_text())["cut"]) < cut  # the agent's view: search cut
    val, holdout = seen
    # VAL3 pruning only ever touched rows before the pre-holdout cut (features and prices alike).
    assert val["start"] == WINDOWS["val3"][0] and sorted(val["exprs"]) == sorted([GOOD, CHURN])
    assert val["feature_max"] < cut and val["venue_max"] < cut
    report = json.loads((wdir / "val_factor_pnl.json").read_text())
    churn = next(r for r in report["factors"] if r["expression"] == CHURN)
    assert churn["standalone_gross_pnl_usd"] > 0 > churn["standalone_net_pnl_usd"] and churn["marginal_net_usd"] < 0
    assert churn["pnl_verdict"] == "fee_vampire" and report["pruned"] == [CHURN]
    assert (wdir / "val_factor_pnl.md").exists()
    # REAL_TEST3 bill runs on the frozen selection, strictly before real_test3[1].
    assert holdout["start"] == WINDOWS["real_test3"][0] and holdout["exprs"] == [GOOD]
    assert holdout["feature_max"] < pd.Timestamp(WINDOWS["real_test3"][1], tz="UTC")
    assert (wdir / "holdout_factor_pnl.json").exists() and (wdir / "holdout_factor_pnl.md").exists()
    for stem in ("val_factor_pnl", "holdout_factor_pnl"):  # each ledger says whether the panel covers its warm-up
        warmup = json.loads((wdir / f"{stem}.json").read_text())["signal_warmup"]
        assert warmup["panel_covers_warmup"] is True and warmup["warmup_bars"] > 0
    exported = json.loads(env["expressions"].read_text())["expressions"]
    assert [r["expression"] for r in exported] == [GOOD]
    assert {"holdout_standalone_net_usd", "holdout_marginal_net_usd", "holdout_gross_usd", "holdout_friction_usd",
            "holdout_max_dd_usd", "pnl_verdict"} <= set(exported[0])
    summary = json.loads((env["state"] / "workflow_summary.json").read_text())
    assert summary["val_pruned"] == [CHURN]
    bills = set(summary["holdout_factor_pnl"]) & set(summary["val_factor_pnl"])
    assert {"net_pnl_usd", "fee_usd", "funding_cost_usd"} <= bills
    assert "REAL_TEST3 dollar bill" in (env["state"] / "workflow_summary.md").read_text()
    memory = json.dumps(_memory(env))
    assert "_usd" not in memory and "pnl_verdict" not in memory and "holdout_" not in memory

    # With pruning off, REAL_TEST3 dollars still never filter or reorder the frozen selection.
    seen.clear()
    selected = workflow.run_agentic_factor_workflow(
        _cfg(market, prune_vampire_factors=False, holdout_min_pass_rate=0.5, stop_before_holdout=False), tag="unit", resume=True)

    order = [c.expression for c in selected]
    assert sorted(order) == sorted([GOOD, CHURN]) and [s["exprs"] for s in seen] == [order]
    bill = {r["expression"]: r["pnl_verdict"]
            for r in json.loads((wdir / "holdout_factor_pnl.json").read_text())["factors"]}
    assert bill[CHURN] in (factor_pnl.VAMPIRE_VERDICTS | {"redundant"})  # non-core factor on REAL_TEST3, exported anyway
    exported = json.loads(env["expressions"].read_text())["expressions"]
    assert [r["expression"] for r in exported] == order
    assert [r["pnl_verdict"] for r in exported] == [bill[e] for e in order]
    assert "_usd" not in json.dumps(_memory(env))


# Gate fixes: mine-export on an agentic tag, empty random baseline ------------------------------------

def test_mine_export_refuses_the_gated_path_for_an_agentic_tag(
    env: dict, market: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_market.factor_lab import paths as factor_paths

    class Stop(Exception):
        pass

    def stop(**_):
        raise Stop

    monkeypatch.setattr(factor_paths, "USER_DATA", env["tmp"])
    survivors = [mining.CandidateRecord(expression="close", origin="seed", oos_ic=0.1)]
    mining.save_state("legacy", 1, survivors, set())
    assert mining.export_top("legacy") == env["tmp"] / "freqai_expressions_legacy.json"  # legacy-loop tag: as before

    # A real stage-1 start that stops before any gate: from here on the tag is an agentic one.
    monkeypatch.setattr(mining, "build_big", stop)
    with pytest.raises(Stop):
        workflow.run_agentic_factor_workflow(_cfg(market, stop_before_holdout=False), tag="unit", resume=False)
    mining.save_state("unit", 1, survivors, set())
    for status in ("unfinished", "gate_failed", "passed"):
        if status != "unfinished":
            (env["state"] / "workflow_summary.json").write_text(json.dumps({"status": status}), encoding="utf-8")
        with pytest.raises(RuntimeError, match=f"status: {status}.*written only by `mine`"):
            mining.export_top("unit")
    assert not (env["tmp"] / "freqai_expressions_unit.json").exists()
    with pytest.raises(Stop):  # --diverse writes another file: not refused, it goes on to load data
        mining.export_top("unit", diverse=True)
    # ... unless that other file is the gated export of an agentic tag named `unit_diverse`.
    (mining.state_dir("unit_diverse") / "workflow").mkdir()
    with pytest.raises(RuntimeError, match="tag `unit_diverse` was mined by the agentic workflow.*tag `unit` collides"):
        mining.export_top("unit", diverse=True)


def test_audit_ledger_gate_and_export_read_the_one_frozen_direction(env: dict, market: dict) -> None:
    cfg = _cfg(market)
    workflow._prepare_config(cfg)  # noqa: SLF001
    big, _ = mining.build_big(timeframe="4h", label_bars=3, data_dir=cfg.data_dir, data_venue="okx",
                              pairs=cfg.pairs, cache_dir=cfg.cache_dir)

    def split() -> mining.CandidateRecord:  # the raw and the neutralized validation IC disagree on the sign
        return mining.CandidateRecord(expression=GOOD, origin="unit", raw_ic=0.3, neutralized_ic=-0.02, oos_ic=-0.02,
                                      residual_ic_ratio=1.0, sign_agree=10)

    def directions(cand: mining.CandidateRecord) -> list:
        audit = holdout_audit.audit_factors(big, [cand], cfg, out_dir=env["tmp"], base_feats=["noise_a"])
        return [audit["factors"][0]["direction"],
                factor_pnl.factors_from_candidates([cand])[0].direction,  # the dollar ledger and the FMZ gate
                select_factor_records([cand])[0][0].direction]  # rank-export

    cand = split()
    holdout_audit.freeze_directions([cand])
    assert cand.frozen_direction == 1.0  # the series every consumer trades is the raw expression
    assert directions(cand) == [1.0, 1.0, 1.0]
    row = {**mining._candidate_export_row(cand, 0), "frozen_direction": cand.frozen_direction}  # noqa: SLF001
    assert directions(_candidate_from_row(row)) == [1.0, 1.0, 1.0]  # and survives the export file
    # a survivor saved before the selection froze a direction, as the checkpoint holds it: every reader still
    # takes the gate's sign
    unfrozen = split()
    unfrozen.origin = "agent:hermes:loop1"
    assert directions(unfrozen) == [1.0, 1.0, 1.0]


def test_holdout_lift_check_fails_when_no_random_expression_evaluates(env: dict, market: dict) -> None:
    cfg = _cfg(market)
    workflow._prepare_config(cfg)  # noqa: SLF001
    big, _ = mining.build_big(timeframe="4h", label_bars=3, data_dir=cfg.data_dir, data_venue="okx",
                              pairs=cfg.pairs, cache_dir=cfg.cache_dir)
    good = mining.CandidateRecord(expression=GOOD, origin="unit", raw_ic=0.3, oos_ic=0.3)

    # Every random expression uses an unknown column, so none evaluates and there is no baseline to beat.
    report = holdout_audit.audit_factors(big, [good], cfg, out_dir=env["tmp"], base_feats=["missing_col"])

    row = report["factors"][0]
    assert row["holdout_ic"] > 0.1 and row["ic_lift_vs_random"] == 0.0
    assert row["failed_checks"] == ["random_lift"] and report["status"] == "failed"
    assert json.loads((env["tmp"] / "holdout_validation.json").read_text())["n_random_valid"] == 0


def test_search_rounds_and_near_miss_repair_never_see_val3(env: dict, market: dict) -> None:
    """Two rounds plus a near-miss repair: every file the agent or FactorMemory gets ends at the search cut."""
    import re

    cfg = _cfg(market, rounds=2, purify_basis="n8", stop_before_holdout=True)
    workflow.run_agentic_factor_workflow(cfg, tag="unit", resume=False)

    cut = holdout_audit.search_cut(cfg)
    it = env["state"] / "iterations"
    texts = {p: p.read_text() for p in [*it.glob("loop_*/context/prepare.json"), *it.glob("loop_*/prompt.md"),
                                        *it.glob("loop_*/repair/refinement_prompt.md")]}
    assert any("refinement_prompt" in str(p) for p in texts) and len([p for p in texts if "prompt.md" == p.name]) == 2
    for path, text in texts.items():
        for day in re.findall(r"20\d\d-\d\d-\d\d(?:[ T]\d\d:\d\d(?::\d\d)?)?", text):
            assert pd.Timestamp(day, tz="UTC") <= cut, (path, day)
    for ctx in it.glob("loop_*/context/prepare.json"):
        data = json.loads(ctx.read_text())
        assert pd.Timestamp(data["panel_max_date"], tz="UTC") < cut and data["search_cut"] == str(cut)
    # The pool and the cards carry search-view metrics: the same numbers as the agent's own loop evaluation.
    search = {r["expression"]: r for p in it.glob("loop_*/evaluation.json")
              for r in json.loads(p.read_text())["candidates"] if r["status"] == "accepted"}
    memory = _memory(env)
    # factor_cards are selected on VAL3 so their recorded cut <= pre_holdout_cut; failure_cards come directly from search <= search_cut.
    for card in memory["factor_cards"]:
        assert pd.Timestamp(card["search_cut"]) <= holdout_audit.pre_holdout_cut(cfg)
        if card["expression"] in search:
            assert card["metrics"]["oos_ic"] == pytest.approx(search[card["expression"]]["probe"]["oos_ic"])
    for card in memory["failure_cards"]:
        assert pd.Timestamp(card["search_cut"]) <= cut
    assert json.loads((env["state"] / "workflow" / "val3_filter.json").read_text())["n_survivors"] >= 1


def test_holdout_audit_auto_tags_sealed_real_test3_overlap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_MARKET_ARTIFACTS_ROOT", str(tmp_path / "artifacts"))
    # Non-overlapping pre-holdout window retains requested role
    pre = holdout_audit.record_window_look(
        "unit_pre", "2026-01-01", "2026-06-15", source="unit.pre", window_role="window",
    )
    assert pre["window_role"] == "window"
    logged_pre = json.loads(Path(pre["ledger"]).read_text(encoding="utf-8").splitlines()[-1])
    assert logged_pre["window_role"] == "window"
    assert "real_test3" not in logged_pre

    # Any overlap with SEALED_REAL_TEST3 (2026-06-15..2026-10-23) is auto-tagged window_role="real_test3"
    for ws, we in (
        ("2026-06-10", "2026-06-20"),
        ("2026-06-15", "2026-10-23"),
        ("2026-10-20", "2026-11-01"),
    ):
        row = holdout_audit.record_window_look(
            "unit_overlap", ws, we, source="unit.overlap", window_role="window",
        )
        assert row["window_role"] == "real_test3"
        logged_row = json.loads(Path(row["ledger"]).read_text(encoding="utf-8").splitlines()[-1])
        assert logged_row["window_role"] == "real_test3"
        assert "real_test3" in logged_row

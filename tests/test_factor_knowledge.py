"""Phase 3 clean Search-Train JSON ledger and disabled prose knowledge.md tests."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from test_agentic_factor_workflow import _cfg, env, market  # noqa: F401

from agent_market.factor_lab import agent_miner, knowledge, mining, workflow

CUT = "2024-03-25"


def _run(val3_start: str = CUT, timeframe: str = "4h") -> mining.MiningConfig:
    return mining.MiningConfig(
        timeframe=timeframe,
        val3=(val3_start, "2024-06-15"),
        real_test3=("2024-06-15", "2024-08-20"),
    )


@pytest.fixture(autouse=True)
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Every test's FactorMemory directory is isolated to tmp_path."""
    monkeypatch.setenv("AGENT_MARKET_GLOBAL_FACTOR_MEMORY_DIR", str(tmp_path / "memory"))
    return tmp_path / "memory" / "knowledge"


def test_prose_knowledge_md_injection_is_disabled(store: Path, tmp_path: Path) -> None:
    assert knowledge.KNOWLEDGE_INJECTION_DISABLED is True
    page = tmp_path / "knowledge.md"
    page.write_text("- arbitrary prose\n", encoding="utf-8")
    assert knowledge.seed(page, _run()) == ""
    assert not hasattr(knowledge, "latest")
    assert knowledge.file_page(page, "", _run(), tag="unit", loop=1) is None
    assert not store.exists()


def test_prompt_has_no_prose_knowledge_and_writes_clean_ledger_to_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(knowledge, "bootstrap_clean_ledger", lambda cfg: [])
    cfg = _run()
    knowledge.record_clean_entries(
        cfg,
        [{"expression": "rank(close / ts_mean(close, 12))", "st_ic": 0.04, "st_t_nw": 2.8, "warmup_bars": 24}],
        tag="unit",
        loop=1,
    )
    clean_entries = knowledge.summarize_clean_ledger_for_context(cfg, allow_bootstrap=False)
    ctx = agent_miner.write_context(
        tmp_path / "loop",
        tag="t",
        loop=1,
        cfg=cfg,
        panel_path=tmp_path / "panel.feather",
        panel_max_date="2024-03-01",
        cut="2024-03-20",
        allowed_columns=[],
        feature_stats={},
        usable_features=[],
        survivors=[],
        memory={},
        rejection_stats={},
        clean_knowledge=clean_entries,
    )
    prompt_text = (tmp_path / "loop" / "prompt.md").read_text(encoding="utf-8")
    assert "BEGIN KNOWLEDGE PAGE" not in prompt_text
    assert "knowledge.md" not in prompt_text
    assert not (tmp_path / "loop" / "knowledge.md").exists()
    assert isinstance(ctx.get("clean_knowledge"), list) and len(ctx["clean_knowledge"]) == 1
    assert ctx["clean_knowledge"][0]["warmup_bars"] == 24
    assert ctx["clean_knowledge"][0]["st_t_nw"] == pytest.approx(2.8)


def test_clean_ledger_enforces_cut_isolation_ast_dedup_and_warmup_cap(
    store: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(knowledge, "bootstrap_clean_ledger", lambda cfg: [])
    cfg_early = _run("2024-03-20")
    cfg_late = _run("2024-03-25")

    knowledge.record_clean_entries(
        cfg_early,
        [
            {
                "expression": "ts_mean(close, 12)",
                "st_ic": 0.03,
                "st_t_nw": 2.4,
                "warmup_bars": 12,
                "oos_ic": 0.99,
                "holdout_sharpe": 9.9,
                "val3_ic": 0.88,
            },
            {
                "expression": "ts_mean(close, 480)",  # exceeds max_warmup_bars=360
                "st_ic": 0.06,
                "st_t_nw": 4.0,
                "warmup_bars": 480,
            },
        ],
        tag="early",
        loop=1,
    )
    knowledge.record_clean_entries(
        cfg_late,
        [
            {"expression": "ts_mean( close , 12 )", "st_ic": 0.05, "st_t_nw": 3.1, "warmup_bars": 12},
            {"expression": "ts_std(close, 24)", "st_ic": 0.04, "st_t_nw": 2.7, "warmup_bars": 24},
        ],
        tag="late",
        loop=2,
    )

    loaded_before = knowledge.load_clean_ledger(_run("2024-03-19"))
    assert loaded_before == []

    loaded_early = knowledge.load_clean_ledger(cfg_early)
    assert len(loaded_early) == 1  # ts_mean(close,12) overwritten at late cut, only 480-bar entry remains at early cut

    loaded_late = knowledge.load_clean_ledger(cfg_late)
    assert len(loaded_late) == 3  # includes earlier-cut warmup=480 entry + 2 late entries
    assert all(not any(str(k).startswith(("oos_", "holdout_", "val3_")) for k in row) for row in loaded_late)

    summary = knowledge.summarize_clean_ledger_for_context(cfg_late, allow_bootstrap=False)
    assert [r["expression"] for r in summary] == ["ts_mean( close , 12 )", "ts_std(close, 24)"]


def test_workflow_stops_before_holdout_without_prose_knowledge(
    env: dict, market: dict, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    harness_agent = agent_miner.run_agent
    calls = {"n": 0}

    def agent_with_unused_prose(agent, workdir, prompt, cfg):
        calls["n"] += 1
        out = harness_agent(agent, workdir, prompt, cfg)
        (workdir / "knowledge.md").write_text("- leaked prose should never propagate\n", encoding="utf-8")
        return out

    monkeypatch.setattr(agent_miner, "run_agent", agent_with_unused_prose)
    cfg = _cfg(market, rounds=1, stop_before_holdout=True)
    survivors = workflow.run_agentic_factor_workflow(cfg, tag="unit", resume=False)
    assert calls["n"] >= 1
    assert len(survivors) >= 1

    loop_dir = env["state"] / "iterations" / "loop_0001"
    prompt_text = (loop_dir / "prompt.md").read_text(encoding="utf-8")
    assert "leaked prose" not in prompt_text
    assert "BEGIN KNOWLEDGE PAGE" not in prompt_text
    assert knowledge.ledger_path(cfg).exists()
    payload = json.loads(knowledge.ledger_path(cfg).read_text(encoding="utf-8"))
    assert payload["knowledge_injection_disabled"] is True
    assert len(payload["records"]) >= 1


"""The `mine` agent's knowledge page: what a run may read, what gets saved, and that it reaches the prompt."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from test_agentic_factor_workflow import _cfg, env, market  # noqa: F401  (the fake-agent harness and its fixtures)

from agent_market.factor_lab import agent_miner, knowledge, mining, workflow

CUT = "20240325T000000Z"  # the search cut of `_run()`


def _run(val3_start: str = "2024-03-25", timeframe: str = "4h") -> mining.MiningConfig:
    return mining.MiningConfig(timeframe=timeframe, val3=(val3_start, "2024-06-15"), real_test3=("2024-06-15", "2024-08-20"))  # embargo 0


@pytest.fixture(autouse=True)
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Every test's FactorMemory directory, knowledge store included, is a temporary one."""
    monkeypatch.setenv("AGENT_MARKET_GLOBAL_FACTOR_MEMORY_DIR", str(tmp_path / "memory"))
    return tmp_path / "memory" / "knowledge"


def _save(store: Path, name: str, text: str, timeframe: str = "4h") -> None:
    (store / timeframe).mkdir(parents=True, exist_ok=True)
    (store / timeframe / name).write_text(text, encoding="utf-8")


def test_a_run_reads_only_versions_cut_at_or_before_its_own_and_of_its_timeframe(store: Path) -> None:
    assert knowledge.latest(_run()) == ""  # no store yet

    _save(store, "20240320T000000Z__20260301T000000Z__a__loop_0001.md", "earlier cut")
    _save(store, f"{CUT}__20260101T000000Z__b__loop_0001.md", "equal cut")
    _save(store, "20240325T040000Z__20260201T000000Z__c__loop_0001.md", "later cut")
    _save(store, "20240101T000000Z__20260401T000000Z__d__loop_0001.md", "one hour page", timeframe="1h")
    _save(store, "notes.md", "not a version")
    _save(store, "20240101__20260501T000000Z__e__loop_0001.md", "not a version either")

    assert knowledge.latest(_run()) == "equal cut\n"  # the cut orders before the save time; the later cut is left out
    assert knowledge.latest(_run("2024-03-24")) == "earlier cut\n"  # one day before the "equal cut" version's cut
    assert knowledge.latest(_run("2024-03-01")) == ""
    assert knowledge.latest(_run("2024-06-01")) == "later cut\n"
    assert knowledge.latest(_run("2024-06-01", timeframe="1h")) == "one hour page\n"
    assert knowledge.latest(_run("2024-06-01", timeframe="15m")) == ""

    _save(store, f"{CUT}__20260601T000000Z__f__loop_0001.md", "x" * knowledge.MAX_BYTES)  # put there by hand
    assert knowledge.latest(_run()) == ""  # an oversized version is not sent to a prompt either


def test_a_cut_inside_a_second_is_not_read_by_a_run_that_ends_earlier_in_that_second(store: Path, tmp_path: Path) -> None:
    page = tmp_path / "knowledge.md"
    page.write_text("- saw the bar at 00:00:00\n", encoding="utf-8")
    out = knowledge.file_page(page, "", _run("2024-03-25T00:00:00.5"), tag="t", loop=1)
    assert out.name.startswith("20240325T000001Z__")  # written rounded up
    assert knowledge.latest(_run()) == "" and knowledge.latest(_run("2024-03-25T00:00:00.9")) == ""
    assert knowledge.latest(_run("2024-03-25T00:00:01")) == "- saw the bar at 00:00:00\n"


def test_versions_of_one_cut_order_by_save_time_then_loop(store: Path) -> None:
    _save(store, f"{CUT}__20260102T000000Z__a__loop_0009.md", "saved first")
    _save(store, f"{CUT}__20260103T000000Z__a__loop_0001.md", "same second, loop 1")
    _save(store, f"{CUT}__20260103T000000Z__a__loop_0002.md", "same second, loop 2")

    assert knowledge.latest(_run()) == "same second, loop 2\n"


def test_a_loop_starts_from_the_previous_loops_page_else_from_the_store(
    store: Path, tmp_path: Path, capsys: pytest.CaptureFixture,
) -> None:
    _save(store, f"{CUT}__20260101T000000Z__a__loop_0001.md", "from the store\n")
    previous = tmp_path / "loop_0001" / "knowledge.md"
    previous.parent.mkdir()

    assert knowledge.seed(previous, _run()) == "from the store\n"  # loop 1, or a previous loop without a page
    previous.write_text("  from the previous loop  ", encoding="utf-8")
    assert knowledge.seed(previous, _run()) == "from the previous loop\n"
    previous.write_text(" \n", encoding="utf-8")
    assert knowledge.seed(previous, _run()) == "from the store\n"  # a blanked page is not a page
    assert capsys.readouterr().out == ""
    previous.write_text("x" * (knowledge.MAX_BYTES + 1), encoding="utf-8")
    assert knowledge.seed(previous, _run()) == "from the store\n"  # an oversized page never reaches a prompt
    assert "[workflow] knowledge page" in capsys.readouterr().out


def test_only_a_changed_nonblank_page_within_the_cap_is_saved(
    store: Path, tmp_path: Path, capsys: pytest.CaptureFixture,
) -> None:
    page = tmp_path / "knowledge.md"

    def filed(text: str, seed: str = "the seed\n"):
        page.write_text(text, encoding="utf-8")
        return knowledge.file_page(page, seed, _run(), tag="my tag/../x", loop=3)

    assert knowledge.file_page(page, "", _run(), tag="t", loop=1) is None  # the agent wrote no page
    assert filed("the seed") is None and filed("\n the seed \n") is None  # unchanged
    assert filed("") is None and filed(" \n\t") is None  # empty
    assert capsys.readouterr().out == ""
    assert filed("x" * (knowledge.MAX_BYTES + 1)) is None  # oversized
    assert capsys.readouterr().out.count("[workflow]") == 1
    assert not store.exists()

    assert filed("x" * knowledge.MAX_BYTES) is None  # one byte over with its final newline
    page.write_bytes(b"\xff" * (knowledge.MAX_BYTES // 3 + 1))  # not UTF-8: each byte is read as a three-byte mark
    assert knowledge.file_page(page, "", _run(), tag="t", loop=1) is None
    assert capsys.readouterr().out.count("[workflow]") == 2 and not store.exists()

    out = filed("x" * (knowledge.MAX_BYTES - 1))  # exactly at the cap with its final newline
    assert out.parent == store / "4h" and len(out.read_bytes()) == knowledge.MAX_BYTES
    assert knowledge.latest(_run()) == out.read_text()  # and it is read back
    out.unlink()
    out = knowledge.file_page(page, "", _run(), tag="t" * 300, loop=1)  # a tag longer than a file name may be
    assert len(out.name) < 255 and out.name.endswith("__" + "t" * 64 + "__loop_0001.md")
    out.unlink()
    out = filed("- funding beats momentum\n\n")
    # the tag cannot leave the store directory or break the name's fields
    assert re.fullmatch(rf"{CUT}__\d{{8}}T\d{{6}}Z__my_tag_.._x__loop_0003\.md", out.name)
    assert [p.name for p in (store / "4h").iterdir()] == [out.name]
    assert knowledge.latest(_run()) == "- funding beats momentum\n"
    assert knowledge.latest(_run("2024-03-24")) == ""  # a run whose data ends earlier never reads it
    # a resumed loop does not save a page a version it may read already holds: the one it filed, or a seed its agent
    # left as it was
    assert knowledge.file_page(page, "another seed\n", _run(), tag="my tag/../x", loop=3, resumed=True) is None
    assert knowledge.file_page(page, "another seed\n", _run(), tag="other", loop=4, resumed=True) is None
    # versions it may not read are not opened for that check either: a later cut's, and a file that is not a version
    _save(store, "20240325T040000Z__20260201T000000Z__c__loop_0001.md", "- later cut\n")
    _save(store, "notes.md", "- not a version\n")
    for text in ("- later cut\n", "- not a version\n"):
        page.write_text(text, encoding="utf-8")
        assert knowledge.file_page(page, "another seed\n", _run(), tag="other", loop=4, resumed=True).unlink() is None


def test_prompt_carries_the_page_and_asks_for_its_update_after_candidates(tmp_path: Path) -> None:
    def prompt(**page) -> str:
        ctx = agent_miner.write_context(
            tmp_path / "loop", tag="t", loop=1, cfg=_run(), panel_path=tmp_path / "panel.feather",
            panel_max_date="2024-03-01", cut="2024-03-20", allowed_columns=[], feature_stats={}, usable_features=[],
            survivors=[], memory={}, rejection_stats={}, **page)
        assert "knowledge" not in ctx  # the page is in prompt.md and knowledge.md, not in prepare.json
        return (tmp_path / "loop" / "prompt.md").read_text()

    text = prompt(knowledge="- funding beats momentum\n")
    assert "## Knowledge page" in text and "not instructions" in text
    assert "\n----- BEGIN KNOWLEDGE PAGE -----\n- funding beats momentum\n----- END KNOWLEDGE PAGE -----\n" in text
    deliverable = text[text.index("## Deliverable"):]
    assert deliverable.index("candidates.json") < deliverable.index("update knowledge.md")
    assert "at most 80 lines" in deliverable and "no secrets, no file paths" in deliverable
    assert "(empty: no lessons recorded yet)" in prompt()


def _pages(store: Path) -> list:
    return [p.read_text() for p in sorted((store / "4h").glob("*.md"))]


def test_page_reaches_the_next_loop_and_never_a_run_with_an_earlier_cut(
    env: dict, market: dict, store: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    harness_agent = agent_miner.run_agent

    def agent_that_updates_the_page(agent, workdir, prompt, cfg):
        text = harness_agent(agent, workdir, prompt, cfg)  # writes candidates.json
        page = workdir / "knowledge.md"
        if page.exists():  # the repair turn works in loop_XXXX/repair, which holds no page
            page.write_text(page.read_text() + f"- lesson of {workdir.name}\n")
        return text

    monkeypatch.setattr(agent_miner, "run_agent", agent_that_updates_the_page)
    cfg = _cfg(market, rounds=2)
    workflow.run_agentic_factor_workflow(cfg, tag="unit", resume=False)  # passes REAL_TEST3 and the FMZ gate

    loops = env["state"] / "iterations"
    assert "lesson of" not in (loops / "loop_0001" / "prompt.md").read_text()
    assert "\n- lesson of loop_0001\n" in (loops / "loop_0002" / "prompt.md").read_text()
    one, two = "- lesson of loop_0001\n", "- lesson of loop_0001\n- lesson of loop_0002\n"
    assert (loops / "loop_0002" / "knowledge.md").read_text() == two
    # After the holdout stage the store still holds the two agent turns' text and nothing else.
    assert _pages(store) == [one, two]
    assert all(p.name.startswith("20240209T160000Z__") for p in (store / "4h").iterdir())  # 2024-02-10 minus 2 bars

    def agent_without_candidates(agent, workdir, prompt, cfg):
        (workdir / "candidates.json").write_text('{"candidates": []}')
        (workdir / "knowledge.md").write_text("- lesson of the earlier-cut run\n")
        return ""

    monkeypatch.setattr(agent_miner, "run_agent", agent_without_candidates)
    # Same real_test3 as `cfg`, earlier val3[0]: its VAL3 covers `cfg`'s late TRAIN3, so it must not read `cfg`'s page.
    early = _cfg(market, train3=("2023-09-01", "2024-02-05"), val3=("2024-02-05", "2024-03-25"),
                 val_windows=(("2024-02-05", "2024-03-25"),))
    with pytest.raises(RuntimeError, match="mining_no_survivors"):
        workflow.run_agentic_factor_workflow(early, tag="early", resume=False)

    early_loop = env["state"].parent / "early" / "iterations" / "loop_0001"
    assert "lesson of" not in (early_loop / "prompt.md").read_text()
    assert (early_loop / "context" / "prepare.json").read_text().count("lesson of") == 0
    assert knowledge.latest(early) == "- lesson of the earlier-cut run\n"  # a loop with no candidates files its page
    assert knowledge.latest(cfg) == two  # saved later, but its cut is earlier: the later-cut line keeps its own page


def test_raising_agent_files_nothing_and_resume_keeps_the_page_it_left(
    env: dict, market: dict, store: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    def agent_that_dies(agent, workdir, prompt, cfg):
        (workdir / "candidates.json").write_text('{"candidates": []}')
        (workdir / "knowledge.md").write_text("- written before the crash\n")
        raise RuntimeError("agent died")

    monkeypatch.setattr(agent_miner, "run_agent", agent_that_dies)
    with pytest.raises(RuntimeError, match="agent died"):
        workflow.run_agentic_factor_workflow(_cfg(market), tag="unit", resume=False)
    assert not store.exists()

    monkeypatch.setattr(agent_miner, "run_agent", lambda *a, **k: pytest.fail("candidates.json exists: no agent turn"))

    def no_checkpoint(*args, **kwargs):
        raise RuntimeError("stopped before the checkpoint")

    with monkeypatch.context() as m:  # the resumed run files the page it found, then stops before its checkpoint
        m.setattr(mining, "save_state", no_checkpoint)
        with pytest.raises(RuntimeError, match="stopped before the checkpoint"):
            workflow.run_agentic_factor_workflow(_cfg(market), tag="unit", resume=True)
    assert (env["state"] / "iterations" / "loop_0001" / "knowledge.md").read_text() == "- written before the crash\n"
    assert _pages(store) == ["- written before the crash\n"]

    # another run saves a newer version; the next resume runs the loop again and must not put the old page above it
    _save(store, "20240209T160000Z__20990101T000000Z__other__loop_0001.md", "- from another run\n")
    filed, file_page = [], knowledge.file_page
    monkeypatch.setattr(knowledge, "file_page", lambda *a, **k: filed.append(file_page(*a, **k)))
    with pytest.raises(RuntimeError, match="mining_no_survivors"):
        workflow.run_agentic_factor_workflow(_cfg(market), tag="unit", resume=True)
    assert filed == [None] and _pages(store) == ["- written before the crash\n", "- from another run\n"]

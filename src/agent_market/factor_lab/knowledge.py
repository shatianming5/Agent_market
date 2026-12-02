"""One knowledge page per timeframe that the ``mine`` agent keeps up to date, and its saved versions.

Each loop the agent gets the page as ``knowledge.md`` in its loop directory (and in ``prompt.md``) and may rewrite
it; a changed page is saved as a new version under ``global_factor_memory_dir()/knowledge/<timeframe>/`` named
``<cut>__<saved>__<tag>__loop_<NNNN>.md``. ``<cut>`` is the writing run's search cut (``val3[0]`` minus embargo): a
run reads only versions whose cut is not after its own, because a later-cut run's search period can cover this run's
VAL3 or REAL_TEST3. Only the agent writes a page's text, and it does so before its run reads any VAL3 or REAL_TEST3 row.
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Optional

from agent_market import paths as repo_paths

from . import holdout_audit
from .mining_state import MiningConfig

MAX_BYTES = 16 * 1024
STAMP = "%Y%m%dT%H%M%SZ"  # UTC, fixed width: file names sort by (cut, save time)
_VERSION = re.compile(r"(\d{8}T\d{6}Z)__\d{8}T\d{6}Z__.+__loop_\d+\.md")  # the group is the cut


def _dir(cfg: MiningConfig) -> Path:
    return repo_paths.global_factor_memory_dir() / "knowledge" / str(cfg.timeframe).strip()


def _cut(cfg: MiningConfig, *, writing: bool) -> str:
    # names carry whole seconds: a writer rounds its cut up and a reader down, so a cut inside a second is never
    # read by a run that ends earlier in that second (such a run does not read its own cut's versions back, so its
    # resumed loops can save a page twice)
    cut = holdout_audit.search_cut(cfg)
    return (cut.ceil("s") if writing else cut.floor("s")).strftime(STAMP)


def _readable(cfg: MiningConfig) -> list:
    """The saved versions this run may open, oldest first: same timeframe, cut at or before this run's."""
    cut = _cut(cfg, writing=False)
    return sorted(p for p in _dir(cfg).glob("*.md") if (m := _VERSION.fullmatch(p.name)) and m.group(1) <= cut)


def latest(cfg: MiningConfig) -> str:
    """Text of the last saved version this run may read."""
    # shortcut: versions form one line ordered by (cut, save time), so lessons an earlier-cut run saves after a
    # later-cut run has saved are not merged into later-cut pages, upgrade when runs with different cuts interleave
    # regularly
    versions = _readable(cfg)
    return read_page(versions[-1]) if versions else ""


def read_page(path: Path) -> str:
    """Text of a page, ending in one newline and at most ``MAX_BYTES``; "" when it is missing, blank or larger."""
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace").strip() if path.stat().st_size <= MAX_BYTES else None
    # a byte that is not UTF-8 is replaced by a three-byte mark, so the text can outgrow its file
    if text is None or len(text.encode("utf-8")) >= MAX_BYTES:
        print(f"[workflow] knowledge page {path} is over {MAX_BYTES} bytes: ignored", flush=True)
        return ""
    return text + "\n" if text else ""


def seed(previous: Path, cfg: MiningConfig) -> str:
    """What a loop starts from: the previous loop's page of the same run, else the store's latest."""
    return read_page(previous) or latest(cfg)


def file_page(path: Path, seed_text: str, cfg: MiningConfig, *, tag: str, loop: int,
              resumed: bool = False) -> Optional[Path]:
    """Save the loop's page as a new version when the agent changed it; returns the version's path.

    ``resumed``: the agent's turn was not run again, and ``seed_text`` was worked out again, so it need not be the
    page that agent got. A page whose text a version this run may read already holds (this loop filed it, or the
    agent left its seed as it was) is then not saved: saved again it would sort above versions other runs have
    saved since."""
    text = read_page(path)
    if not text or text.strip() == seed_text.strip():
        return None
    if resumed and any(read_page(p) == text for p in _readable(cfg)):
        return None
    safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag)[:64]  # the whole name has to fit a 255-byte file name
    out = (_dir(cfg) / f"{_cut(cfg, writing=True)}__{time.strftime(STAMP, time.gmtime())}__{safe_tag}"
                       f"__loop_{loop:04d}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out

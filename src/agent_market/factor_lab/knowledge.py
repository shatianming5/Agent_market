"""One knowledge page per timeframe that the ``mine`` agent keeps up to date, and its saved versions.

Each loop the agent gets the page as ``knowledge.md`` in its loop directory (and in ``prompt.md``) and may rewrite
it; a changed page is saved as a new version under ``global_factor_memory_dir()/knowledge/<timeframe>/`` named
``<cut>__<saved>__<tag>__loop_<NNNN>.md``. ``<cut>`` is the writing run's pre-holdout cut: a run reads only
versions whose cut is not after its own, because a later-cut run's search period can cover this run's REAL_TEST3.
Only the agent writes a page's text, and it does so before its run reads any REAL_TEST3 row.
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
_VERSION = re.compile(r"(\d{8}T\d{6}Z)__\d{8}T\d{6}Z__.+\.md")


def _dir(cfg: MiningConfig) -> Path:
    return repo_paths.global_factor_memory_dir() / "knowledge" / str(cfg.timeframe).strip()


def _cut(cfg: MiningConfig) -> str:
    return holdout_audit.pre_holdout_cut(cfg).strftime(STAMP)


def latest(cfg: MiningConfig) -> str:
    """Text of the last saved version this run may read: same timeframe, cut at or before this run's."""
    # shortcut: versions form one line ordered by (cut, save time), so lessons an earlier-cut run saves after a
    # later-cut run has saved are not merged into later-cut pages, upgrade when runs with different cuts interleave
    # regularly
    cut = _cut(cfg)
    names = sorted(p.name for p in _dir(cfg).glob("*.md")
                   if (m := _VERSION.fullmatch(p.name)) and m.group(1) <= cut)
    return (_dir(cfg) / names[-1]).read_text(encoding="utf-8") if names else ""


def read_page(path: Path) -> str:
    """Text of a page an agent wrote, ending in one newline; "" when it is missing, blank or over ``MAX_BYTES``."""
    if not path.exists():
        return ""
    if path.stat().st_size > MAX_BYTES:
        print(f"[workflow] knowledge page {path} is over {MAX_BYTES} bytes: ignored", flush=True)
        return ""
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    return text + "\n" if text else ""


def seed(previous: Path, cfg: MiningConfig) -> str:
    """What a loop starts from: the previous loop's page of the same run, else the store's latest."""
    return read_page(previous) or latest(cfg)


def file_page(path: Path, seed_text: str, cfg: MiningConfig, *, tag: str, loop: int) -> Optional[Path]:
    """Save the loop's page as a new version when the agent changed it; returns the version's path."""
    text = read_page(path)
    if not text or text.strip() == seed_text.strip():
        return None
    safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag)
    out = _dir(cfg) / f"{_cut(cfg)}__{time.strftime(STAMP, time.gmtime())}__{safe_tag}__loop_{loop:04d}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out

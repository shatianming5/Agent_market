#!/usr/bin/env python3
"""Factor Lab — unified CLI entry point (`--help` lists subcommands and examples).

Implementation lives in src/agent_market/factor_lab/cli/.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure src is in path
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path: sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

# Load .env
env_file = ROOT / ".env"
if env_file.exists():
    import os
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line: continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())

from agent_market.factor_lab import mining  # noqa: F401  (tests patch factor_lab.mining.mine)
from agent_market.factor_lab.cli import build_parser, main  # noqa: F401
from agent_market.factor_lab.cli.commands_strategy import (  # noqa: F401  (imported by tests)
    _apply_strategy_loop_formal_preset,
    cmd_strategy_loop_doctor,
)
from agent_market.factor_lab.cli.common import _default_lean_bin  # noqa: F401  (imported by tests)


if __name__ == "__main__":
    main()

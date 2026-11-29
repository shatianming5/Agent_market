"""Factor Lab CLI implementation; scripts/factor_lab.py is the entry point."""
from __future__ import annotations

from .parser import build_parser


def main():
    p = build_parser()
    args = p.parse_args()
    args.func(args)

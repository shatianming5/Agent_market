"""Clean Search-Train-gated structured JSON knowledge ledger for factor mining.

Replaces the N8-contaminated prose ``knowledge.md`` page injection:
- ``KNOWLEDGE_INJECTION_DISABLED = True``: free-form markdown ``knowledge.md`` pages are
  never read, written, or injected into prompts.
- Structured records live in ``global_factor_memory_dir()/knowledge/clean_knowledge_<timeframe>.json``,
  gated strictly by ``search_cut <= holdout_audit.search_cut(cfg)`` so no future VAL3 or
  REAL_TEST3 information can leak across runs.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import pandas as pd

from agent_market import paths as repo_paths

from . import holdout_audit
from .mining_diversity import canonical_ast_body_key
from .mining_state import MiningConfig
from .rank_portfolio_signals import expression_lookback_bars, factor_warmup_bars

KNOWLEDGE_INJECTION_DISABLED = True
knowledge_injection_disabled = True
CLEAN_LEDGER_VERSION = "clean-knowledge-v1"
PHASE2_SEARCH_TRAIN_CUT = "2025-10-30T00:00:00+00:00"


def _phase2_clean_asset_path() -> Path:
    return repo_paths.artifacts_root() / "preholdout_phase2" / "clean_203_and_legs.json"


def _dir(cfg: MiningConfig) -> Path:
    return repo_paths.global_factor_memory_dir() / "knowledge"


def ledger_path(cfg: MiningConfig) -> Path:
    tf = str(getattr(cfg, "timeframe", "4h") or "4h").strip()
    return _dir(cfg) / f"clean_knowledge_{tf}.json"


def _search_cut_ts(cfg: MiningConfig) -> pd.Timestamp:
    return holdout_audit.search_cut(cfg)


def _as_utc(value: Any) -> Optional[pd.Timestamp]:
    if not value:
        return None
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _clean_record_from_entry(
    entry: Mapping[str, Any],
    *,
    search_cut: str,
    source: str,
    timeframe: str,
) -> Optional[Dict[str, Any]]:
    expr = str(entry.get("expression") or entry.get("expr") or "").strip()
    if not expr:
        return None
    try:
        ast_key = str(entry.get("canonical_ast_key") or canonical_ast_body_key(expr))
    except Exception:
        ast_key = expr
    lb = int(entry.get("lookback") if entry.get("lookback") is not None else expression_lookback_bars(expr))
    wb = int(entry.get("warmup_bars") if entry.get("warmup_bars") is not None else factor_warmup_bars(expr))
    st_ic = entry.get("st_ic", entry.get("st_ic_leanK3", entry.get("oos_ic", 0.0)))
    st_t_nw = entry.get("st_t_nw", entry.get("st_t_nw_leanK3", entry.get("xs_nw_tstat", 0.0)))
    sign_st = entry.get("sign_st", entry.get("sign_st_leanK3", 1.0 if float(st_ic or 0.0) >= 0 else -1.0))
    return {
        "name": str(entry.get("name") or "")[:64],
        "cohort": str(entry.get("cohort") or source),
        "expression": expr,
        "canonical_ast_key": ast_key,
        "timeframe": timeframe,
        "lookback": lb,
        "warmup_bars": wb,
        "st_ic": float(st_ic or 0.0),
        "st_t_nw": float(st_t_nw or 0.0),
        "sign_st": float(sign_st or 1.0),
        "search_cut": search_cut,
        "source": source,
    }


def bootstrap_clean_ledger(
    cfg: MiningConfig,
    *,
    source_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Build Search-Train-only structured records from ``clean_203_and_legs.json`` (zero Inner-OOS / N8 prose)."""
    src = Path(source_path) if source_path is not None else _phase2_clean_asset_path()
    if not src.exists():
        return []
    payload = json.loads(src.read_text(encoding="utf-8"))
    tf = str(getattr(cfg, "timeframe", "4h") or "4h").strip()
    cut_ts = _search_cut_ts(cfg)
    p2_cut = _as_utc(PHASE2_SEARCH_TRAIN_CUT)
    if p2_cut is not None and p2_cut > cut_ts:
        return []
    records: List[Dict[str, Any]] = []
    seen_ast: set[str] = set()
    for bucket, src_label in (("parents", "clean_203_parent"), ("atomic_legs", "clean_87_atomic_leg")):
        for row in payload.get(bucket) or []:
            rec = _clean_record_from_entry(
                row,
                search_cut=PHASE2_SEARCH_TRAIN_CUT,
                source=src_label,
                timeframe=tf,
            )
            if rec is None or rec["canonical_ast_key"] in seen_ast:
                continue
            seen_ast.add(rec["canonical_ast_key"])
            records.append(rec)
    return records


def load_clean_ledger(
    cfg: MiningConfig,
    *,
    max_search_cut: Optional[pd.Timestamp] = None,
) -> List[Dict[str, Any]]:
    """Load Search-Train-gated structured records with ``search_cut <= max_search_cut``."""
    path = ledger_path(cfg)
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    cut_ts = max_search_cut if max_search_cut is not None else _search_cut_ts(cfg)
    out: List[Dict[str, Any]] = []
    for row in payload.get("records") or []:
        if not isinstance(row, Mapping):
            continue
        r_cut = _as_utc(row.get("search_cut"))
        if r_cut is None or r_cut > cut_ts:
            continue
        # Strip any accidental holdout/oos/inner_oos/consumed fields if externally edited.
        clean_row = {
            k: v for k, v in row.items()
            if not str(k).startswith(("oos_", "holdout_", "val3_", "inner_oos_", "consumed_"))
        }
        out.append(clean_row)
    return out


def record_clean_entries(
    cfg: MiningConfig,
    records: Sequence[Mapping[str, Any]],
    *,
    tag: str,
    loop: int,
) -> Path:
    """Persist Search-Train-verified causal records to ``clean_knowledge_<timeframe>.json``."""
    path = ledger_path(cfg)
    tf = str(getattr(cfg, "timeframe", "4h") or "4h").strip()
    cut_str = _search_cut_ts(cfg).isoformat()
    existing: List[Dict[str, Any]] = []
    if path.exists():
        try:
            existing = list((json.loads(path.read_text(encoding="utf-8")) or {}).get("records") or [])
        except Exception:
            existing = []

    by_ast: Dict[str, Dict[str, Any]] = {}
    for row in existing:
        if isinstance(row, Mapping) and row.get("expression"):
            key = str(row.get("canonical_ast_key") or canonical_ast_body_key(str(row["expression"])))
            by_ast[key] = dict(row)

    for row in records:
        rec = _clean_record_from_entry(
            row,
            search_cut=cut_str,
            source=f"mining:{tag}:loop{loop}",
            timeframe=tf,
        )
        if rec is None:
            continue
        by_ast[rec["canonical_ast_key"]] = rec

    out_payload = {
        "version": CLEAN_LEDGER_VERSION,
        "timeframe": tf,
        "knowledge_injection_disabled": True,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "records": list(by_ast.values()),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out_payload, indent=2, default=str), encoding="utf-8")
    return path


def summarize_clean_ledger_for_context(
    cfg: MiningConfig,
    *,
    limit: int = 12,
    allow_bootstrap: bool = True,
) -> List[Dict[str, Any]]:
    """Return top Search-Train-verified causal entries (<= max_warmup_bars, <= search_cut) as structured JSON."""
    records = load_clean_ledger(cfg)
    if not records and allow_bootstrap and str(getattr(cfg, "timeframe", "")).strip() == "4h":
        records = bootstrap_clean_ledger(cfg)
    max_wb = int(getattr(cfg, "max_warmup_bars", 360) or 360)
    eligible = [r for r in records if int(r.get("warmup_bars", 0) or 0) <= max_wb]
    eligible.sort(
        key=lambda r: (abs(float(r.get("st_t_nw", 0.0) or 0.0)), abs(float(r.get("st_ic", 0.0) or 0.0))),
        reverse=True,
    )
    return eligible[: max(0, int(limit))]


def seed(previous: Path, cfg: MiningConfig) -> str:  # pragma: no cover - N8 prose knowledge.md disabled
    return ""


def file_page(path: Path, seed_text: str, cfg: MiningConfig, *, tag: str, loop: int,
              resumed: bool = False) -> Optional[Path]:  # pragma: no cover - N8 prose knowledge.md disabled
    return None

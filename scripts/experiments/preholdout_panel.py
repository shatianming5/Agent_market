"""The fresh pre-holdout panel the experiments read (rows <= 2026-06-12 20:00 UTC, labels crossing it masked).

    PYTHONPATH=src python scripts/experiments/preholdout_panel.py   # -> artifacts/tensor_proto/preholdout/

Every data file of the opus2yr checkout (read-only) is first copied with only its rows dated <= CUT, then the
panel is built from those copies with the current code (``build_big``, cg_taker_* in USD), so no row after the cut
is ever loaded. ``run/workflow/`` has the layout the probe CLI expects (panel + prepare.json with the run config).
"""
from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from agent_market.factor_lab import agent_probe, holdout_audit, mining

REPO = Path(__file__).resolve().parents[2]
SOURCE = Path("/home/ubuntu/repos/Agent_market-opus2yr/user_data/data")  # read-only
OPUS_RUN_PREPARE = Path("/home/ubuntu/repos/Agent_market-opus2yr/artifacts/factor_lab/mining/opus16_4h_2yr_20261130/workflow/prepare.json")
OUT = REPO / "artifacts/tensor_proto/preholdout"
DATA = OUT / "data"
RUN = OUT / "run"
PANEL = agent_probe.run_panel_path(RUN)
CUT = pd.Timestamp("2026-06-12 20:00", tz="UTC")
PAIRS = "BTC/USDT,ETH/USDT,SOL/USDT,XRP/USDT,DOGE/USDT,ADA/USDT,AVAX/USDT,LINK/USDT,DOT/USDT,BNB/USDT,SUI/USDT,LTC/USDT,NEAR/USDT,APT/USDT,ARB/USDT,OP/USDT"


def config() -> mining.MiningConfig:
    """The opus 16-pair 4h run's full config (windows, eval/purify modes), reading the truncated data copy."""
    saved = json.loads(OPUS_RUN_PREPARE.read_text(encoding="utf-8"))["config"]
    cfg = agent_probe.config_from_dict({**saved, "data_dir": str(DATA / "okx" / "futures"), "no_cache": True,
                                        "factor_kind": "tensor"})
    assert cfg.pairs == PAIRS and tuple(cfg.real_test3) == ("2026-06-15", "2026-10-23"), cfg
    return cfg


def copy_truncated() -> dict:
    """Copy every feather with rows dated <= CUT only; files without such rows are left out."""
    shutil.rmtree(DATA, ignore_errors=True)
    kept, skipped = 0, []
    for src in sorted(SOURCE.rglob("*.feather")):
        frame = pd.read_feather(src)
        frame = frame[pd.to_datetime(frame["date"], utc=True) <= CUT].reset_index(drop=True)
        if frame.empty:
            skipped.append(str(src.relative_to(SOURCE)))
            continue
        dst = DATA / src.relative_to(SOURCE)
        dst.parent.mkdir(parents=True, exist_ok=True)
        frame.to_feather(dst)
        kept += 1
    return {"files": kept, "skipped_no_pre_cut_rows": skipped}


def build() -> dict:
    copied = copy_truncated()
    cfg = config()
    big, base_cols = mining.build_big(
        timeframe=cfg.timeframe, label_bars=int(cfg.label_period), label_mode=cfg.label_mode,
        pair_reference=cfg.pair_reference, data_dir=cfg.data_dir, data_venue=cfg.data_venue, pairs=cfg.pairs,
        no_cache=True)
    assert big["date"].max() <= CUT, big["date"].max()
    PANEL.parent.mkdir(parents=True, exist_ok=True)
    holdout_audit.pre_holdout_panel(big, cfg).to_feather(PANEL)
    panel = agent_probe.load_panel(PANEL)
    search_panel, _ = agent_probe.search_view(panel, cfg)
    btc = panel.loc[panel["__pair__"] == "BTC/USDT", "cg_taker_buy_usd"]
    meta = {"config": asdict(cfg), "panel_path": str(PANEL), "panel_max_date": str(panel["date"].max()),
            "base_cols": list(base_cols),
            "allowed_columns": sorted(set(base_cols) | {"open", "high", "low", "close", "volume"}),
            "feature_stats": mining._feature_quality_stats(search_panel, base_cols),  # noqa: SLF001
            "rows": int(len(panel)), "pairs": int(panel["__pair__"].nunique()),
            "btc_cg_taker_buy_usd_median": float(btc.median()), **copied}
    (PANEL.parent / "prepare.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    return meta


def load() -> tuple[pd.DataFrame, dict]:
    meta = json.loads((PANEL.parent / "prepare.json").read_text(encoding="utf-8"))
    panel = agent_probe.load_panel(PANEL)
    assert panel["date"].max() <= CUT, panel["date"].max()
    return panel, meta


if __name__ == "__main__":
    out = build()
    print(json.dumps({k: v for k, v in out.items() if k not in ("feature_stats", "allowed_columns", "base_cols", "config")},
                     indent=1, default=str))

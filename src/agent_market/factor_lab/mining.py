"""Unified factor miner: IC + model-driven (LGB gain) + LLM + composition.

Combines the best of v2/v3/v4/v5:
  • Iterative loop with checkpointing (v5)
  • Fast IC + sign-consistency gate (v3)
  • Python compositional operators (v2/v3/v4)
  • LLM candidate generation + review (v5)
  • Model-driven LightGBM gain re-rank every K loops (v4)
  • Novelty penalty (v3)
"""
from __future__ import annotations

import ast
import json
import os
import random
import sys
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .paths import (BINANCE_FUTURES_DIR, BYBIT_FUTURES_DIR, KUCOIN_DIR, OKX_FUTURES_DIR, FEATURE_FILE, EXPRESSIONS_SCORED,
                    DEFAULT_LABEL_PERIOD, LAB_STATE,
                    TIMEFRAME_LABEL_BARS, feather_for_pair, resolve_feature_file, resolve_pairs)
from . import fitness as F
from .cache import CACHE_VERSION, DEFAULT_CACHE_DIR, file_fingerprint, get_cache, panel_fingerprint, stable_hash
from .purification import DEFAULT_EXPOSURE_GROUPS, apply_purification
from .timeframes import (
    normalize_lane,
    parse_label_horizons,
    primary_label_horizon,
)

# import existing engine
_SRC = str(Path(__file__).resolve().parents[2])
if _SRC not in sys.path: sys.path.insert(0, _SRC)
from agent_market.freqai.expression_engine import safe_eval_expression
from agent_market.freqai.features import apply_configured_features

# Split-out modules; mining re-exports every name they define.
from .mining_state import (  # noqa: F401
    _open_hub_client,
    _hub_event,
    MiningConfig,
    CandidateRecord,
    FUTURES_LEAN_VENUES,
    _lean_gate_enabled,
    _should_run_loop_lean_gate,
    _effective_lean_gate_venue,
    _effective_lean_gate_data_venue,
    _lean_gate_rank_kwargs,
    _cfg_float,
    _cfg_int,
    _lean_gate_summary,
    REJECTION_REASON_ORDER,
    _new_rejection_summary,
    _normalize_rejection_reason,
    _record_rejection,
    _summarize_rejections_for_prompt,
)
from .mining_eval import (  # noqa: F401
    _PAIR_INDEXERS_ATTR,
    _pair_indexers_in_big,
    _iter_pair_frames,
    _pairs_in_big,
    _is_composite_eval_mode,
    _alpha_objective,
    _pure_residual_enabled,
    _pure_residual_gates,
    _effective_purify_mode,
    _purify_config,
    _purification_enabled,
    _cache_enabled,
    _cache_for_cfg,
    _purify_config_for_panel,
    _purify_payload,
    _eval_payload,
    _effective_lane,
    _effective_label_horizons,
    _effective_embargo_bars,
    mining_lane_manifest,
    _effective_purify_sign_gate,
    _eval_factor_by_pair,
    _legacy_metrics_for_series,
    _merge_purification_metrics,
    _blend_selected_metrics,
    _pure_residual_rejection_reasons,
    _apply_pure_residual_objective,
    _candidate_pure_residual_rejection_reasons,
    spearman,
    _eval_composite_series,
    _record_eval_rejection,
)
from .mining_diversity import (  # noqa: F401
    DEFAULT_FAMILIES,
    CORE_PORTFOLIO_FAMILIES,
    _series_to_ranks,
    _rank_corr,
    _novelty_ok,
    _CANONICAL_WRAPPERS,
    _CALL_SYNONYMS,
    _call_name,
    _canonical_fallback,
    _canonical_ast,
    canonical_signature,
    infer_family_tags,
    primary_family,
    annotate_diversity,
    _base_score,
    _portfolio_key,
    _family_limit_for_top_n,
    _max_corr_to_selected,
    select_diverse_candidates,
    _select_for_mining,
    _needs_diversity_rank_cache,
    _rank_cache_for_selected,
    _prompt_elites_by_family,
    _candidate_export_row,
    _UnionFind,
    cluster_by_abs_corr,
    _effective_factor_count,
    _family_distribution,
    _select_diverse_export,
)


def _hub_register(hub, cand: "CandidateRecord", cfg: "MiningConfig",
                  tag: str, loop_idx: int) -> None:
    if hub is None: return
    try:
        annotate_diversity(cand)
        sub_origin = cand.origin or "unknown"
        category = "mined"
        if "llm" in sub_origin:   category = "llm_mined"
        if "seed" in sub_origin:  category = "seed"
        if "py" in sub_origin:    category = "composition"
        # Prefix origin so a consumer can filter by `origin LIKE '%mining%'`
        # without losing the sub-origin detail.
        origin = f"mining:{tag}:{sub_origin}"
        # composite/portfolio eval modes never touch REAL_TEST3 — tag as clean.
        # legacy mode uses DEFAULT_OOS as IC gate → tag as oos_snooped.
        snoop_level = "clean" if _is_composite_eval_mode(cfg) else "oos_snooped"
        fid = hub.propose(
            expression=cand.expression,
            name=f"{tag}_loop{loop_idx:04d}_{len(cand.expression)%10000}",
            category=category, origin=origin,
            status="candidate", source_lib=f"mining:{tag}",
            metadata={"train_ic": cand.train_ic, "oos_ic": cand.oos_ic,
                      "sign_agree": cand.sign_agree, "combined": cand.combined,
                      "loop_found": cand.loop_found, "mining_tag": tag,
                      "sub_origin": sub_origin,
                      "eval_mode": cfg.eval_mode,
                      "purify_mode": cand.purify_mode,
                      "raw_ic": cand.raw_ic,
                      "clean_ic": cand.clean_ic,
                      "neutralized_ic": cand.neutralized_ic,
                      "residual_ic_ratio": cand.residual_ic_ratio,
                      "exposure_r2": cand.exposure_r2,
                      "max_exposure_corr": cand.max_exposure_corr,
                      "snoop_level": snoop_level,
                      "timeframe": cfg.timeframe,
                      "primary_family": cand.primary_family,
                      "family_tags": list(cand.family_tags),
                      "canonical_signature": cand.canonical_signature,
                      "max_corr_to_kept": cand.max_corr_to_kept},
        )
        hub.add_evaluation(fid, eval_type="ic", metric_name="oos_ic",
                           metric_value=cand.oos_ic,
                           period_start=cfg.oos[0], period_end=cfg.oos[1],
                           sign_agree=cand.sign_agree,
                           notes=f"mining:{tag} loop {loop_idx}",
                           metadata={"train_ic": cand.train_ic,
                                     "combined": cand.combined,
                                     "origin": sub_origin})
    except Exception as exc:  # noqa: BLE001
        print(f"[mining] factor-hub register failed: {exc!s:.120}")


# ============================================================
# Configuration
# ============================================================
MAX_EXPR_LEN = 450


# ============================================================
# Data loading
# ============================================================

FUTURES_VENUE_DIRS = {
    "okx": OKX_FUTURES_DIR,
    "bybit": BYBIT_FUTURES_DIR,
    "binance": BINANCE_FUTURES_DIR,
}


def _pair_file_token(pair: str) -> str:
    base = str(pair).split(":", 1)[0].replace("/", "_").upper()
    if base.endswith("_USDT"):
        return f"{base}_USDT"
    return base


def _futures_feather(pair: str, *, timeframe: str, data_dir: Optional[str | Path] = None) -> Path:
    root = Path(data_dir) if data_dir is not None else OKX_FUTURES_DIR
    return root / f"{_pair_file_token(pair)}-{timeframe}-futures.feather"


def _pair_from_futures_token(token: str) -> str:
    parts = str(token).upper().split("_")
    if len(parts) >= 3 and parts[-2:] == ["USDT", "USDT"]:
        return f"{'_'.join(parts[:-2])}/USDT"
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}"
    return str(token).upper()


def _discover_futures_pairs(data_dir: Optional[str | Path], timeframe: str) -> list[str]:
    root = Path(data_dir) if data_dir is not None else OKX_FUTURES_DIR
    if not root.exists():
        return []
    suffix = f"-{timeframe}-futures.feather"
    pairs: list[str] = []
    for path in sorted(root.glob(f"*{suffix}")):
        token = path.name[: -len(suffix)]
        pairs.append(_pair_from_futures_token(token))
    return pairs


def _resolve_mining_data(
    *,
    data_venue: str,
    data_dir: Optional[str | Path],
    timeframe: str,
    pairs: Optional[Sequence[str] | str],
) -> tuple[Path, list[str], list[Path]]:
    venue = str(data_venue or "kucoin").strip().lower()
    if venue in FUTURES_VENUE_DIRS:
        data_root = Path(data_dir) if data_dir is not None else FUTURES_VENUE_DIRS[venue]
        if isinstance(pairs, str) and pairs.strip().lower() == "auto":
            pair_list = _discover_futures_pairs(data_root, timeframe) or resolve_pairs("default")
        else:
            pair_list = resolve_pairs(pairs, data_dir=data_root, timeframe=timeframe)
        return data_root, pair_list, [_futures_feather(pair, timeframe=timeframe, data_dir=data_root) for pair in pair_list]

    data_root = Path(data_dir) if data_dir is not None else KUCOIN_DIR
    pair_list = resolve_pairs(pairs, data_dir=data_root, timeframe=timeframe)
    return data_root, pair_list, [feather_for_pair(pair, timeframe=timeframe, data_dir=data_root) for pair in pair_list]


def build_big(
    timeframe: str = "1h",
    label_bars: Optional[int] = None,
    *,
    label_mode: str = "forward_return",
    pair_reference: str = "BTC/USDT",
    data_dir: Optional[str | Path] = None,
    data_venue: str = "auto",
    pairs: Optional[Sequence[str] | str] = None,
    cache_dir: Optional[str | Path] = None,
    no_cache: bool = False,
) -> Tuple[pd.DataFrame, List[str]]:
    """Load all pairs, apply base+mtf4h+xs+funding+micro, create labels.

    timeframe: "1h" (default) / "4h" / "1m" — must have feather data at that freq.
    label_bars: forward-return horizon in bars. Defaults to 12 for 1h, 3 for 4h, etc.
    """
    if label_bars is None:
        label_bars = TIMEFRAME_LABEL_BARS.get(timeframe, DEFAULT_LABEL_PERIOD)
    venue = str(data_venue or "kucoin").strip().lower()
    data_root, pair_list, feather_paths = _resolve_mining_data(
        data_venue=venue,
        data_dir=data_dir,
        timeframe=timeframe,
        pairs=pairs,
    )
    existing_paths = [p for p in feather_paths if p.exists()]
    from .live_evaluator import enrich_pair_ohlcv_in_memory, side_feature_dirs  # local: live_evaluator imports mining

    side_dirs = side_feature_dirs(data_root)
    feat_path = resolve_feature_file(FEATURE_FILE)
    cache_enabled = bool(cache_dir) and not bool(no_cache)
    cache = get_cache(cache_dir, no_cache=not cache_enabled)
    panel_key_payload = {
        "kind": "panel",
        "cache_version": CACHE_VERSION,
        "timeframe": timeframe,
        "label_bars": int(label_bars),
        "label_mode": str(label_mode or "forward_return"),
        "pair_reference": pair_reference,
        "data_venue": venue,
        "data_root": str(data_root),
        "pairs": pair_list,
        "feature_file": file_fingerprint(feat_path),
        "data_files": [file_fingerprint(path) for path in existing_paths],
        "side_files": [file_fingerprint(p) for d in side_dirs.values() for p in sorted(d.glob("*.feather"))],
    }
    panel_key = stable_hash(panel_key_payload)
    if cache_enabled:
        loaded = cache.load_panel(panel_key)
        if loaded is not None:
            cached_big, meta = loaded
            base_cols = list(meta.get("base_cols") or [])
            cached_big.attrs["factor_lab_panel_key"] = panel_key
            cached_big.attrs["factor_lab_panel_payload"] = panel_key_payload
            cached_big.attrs["factor_lab_cache_dir"] = str(cache.root)
            return cached_big, base_cols

    feat_cfg = json.loads(feat_path.read_text(encoding="utf-8-sig")) if feat_path.exists() else {"features": []}
    frames = []
    for pair, f in zip(pair_list, feather_paths):
        if not f.exists(): continue
        df = pd.read_feather(f)
        df["date"] = pd.to_datetime(df["date"], utc=True)
        df = df.reset_index(drop=True)
        # Same causal in-memory funding/Coinglass/LSR merge as the live evaluator, so mined columns exist live.
        df = (enrich_pair_ohlcv_in_memory(df, pair, timeframe=timeframe, feature_cfg=feat_cfg, **side_dirs)
              if side_dirs else apply_configured_features(df, feat_cfg))
        df["__pair__"] = pair
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no {venue} {timeframe} feather data found under {data_root}")
    big = pd.concat(frames, ignore_index=True)
    big["date"] = pd.to_datetime(big["date"], utc=True)
    big = big.sort_values(["__pair__", "date"]).reset_index(drop=True)
    big["__fwd_raw__"] = (big.groupby("__pair__")["close"].shift(-int(label_bars)) / big["close"]) - 1.0

    mode = str(label_mode or "forward_return").strip().lower()
    if mode == "forward_return":
        big["__fwd_ret__"] = big["__fwd_raw__"]
    else:
        ref = big.loc[big["__pair__"] == pair_reference, ["date", "__fwd_raw__", "close"]].rename(
            columns={"__fwd_raw__": "__fwd_ref__", "close": "__ref_close__"}
        )
        if ref.empty:
            raise ValueError(f"pair reference `{pair_reference}` not found for label_mode={mode}")
        big = big.merge(ref, on="date", how="left")
        if mode == "pair_spread_btc":
            big["__fwd_ret__"] = big["__fwd_raw__"] - big["__fwd_ref__"]
        elif mode == "pair_beta_resid_btc":
            big["__ret_1__"] = big.groupby("__pair__")["close"].pct_change(1)
            ref_r = big.loc[big["__pair__"] == pair_reference, ["date", "__ret_1__"]].rename(
                columns={"__ret_1__": "__ret_ref_1__"}
            )
            big = big.merge(ref_r, on="date", how="left")
            beta_window = max(48, int(label_bars) * 6)
            min_periods = max(24, beta_window // 3)
            beta = np.full(len(big), np.nan, dtype=float)
            for _, idx in big.groupby("__pair__").groups.items():
                sub = big.loc[idx]
                cov = sub["__ret_1__"].rolling(beta_window, min_periods=min_periods).cov(sub["__ret_ref_1__"])
                var = sub["__ret_ref_1__"].rolling(beta_window, min_periods=min_periods).var(ddof=0)
                beta[idx] = (cov / (var + 1e-9)).to_numpy()
            big["__beta_ref__"] = beta
            big["__fwd_ret__"] = big["__fwd_raw__"] - big["__beta_ref__"] * big["__fwd_ref__"]
        else:
            raise ValueError(f"unknown label_mode: {label_mode}")

        # Reference pair against itself has no pair-trade label.
        big.loc[big["__pair__"] == pair_reference, "__fwd_ret__"] = np.nan

    exclude = {
        "date","open","high","low","close","volume","__pair__","__fwd_ret__",
        "__fwd_raw__","__fwd_ref__","__ref_close__","__ret_1__","__ret_ref_1__","__beta_ref__",
    }
    base_cols = [c for c in big.columns if c not in exclude]
    big.attrs["factor_lab_panel_key"] = panel_key
    big.attrs["factor_lab_panel_payload"] = panel_key_payload
    if cache_enabled:
        big.attrs["factor_lab_cache_dir"] = str(cache.root)
        cache.save_panel(
            panel_key,
            big,
            {
                "base_cols": base_cols,
                "rows": int(len(big)),
                "pairs": pair_list,
                "timeframe": timeframe,
                "label_bars": int(label_bars),
                "label_mode": str(label_mode or "forward_return"),
                "pair_reference": pair_reference,
                "data_venue": venue,
            },
        )
    return big, base_cols


def factor_versions(big: pd.DataFrame, expr: str, cfg: MiningConfig) -> Dict[str, Any]:
    """Return raw/clean/neutralized/selected factor series, using persistent cache."""
    pcfg = _purify_config_for_panel(big, cfg)
    payload = {
        "kind": "factor_version",
        "cache_version": CACHE_VERSION,
        "panel": panel_fingerprint(big),
        "expression": stable_hash({"expr": str(expr)}),
        "purify": _purify_payload(pcfg),
    }
    key = stable_hash(payload)
    cache = _cache_for_cfg(cfg)
    if _cache_enabled(cfg):
        loaded = cache.load_npz_bundle("factor_version", key)
        if loaded is not None:
            arrays, meta = loaded
            try:
                if len(arrays.get("raw", [])) == len(big):
                    raw = pd.Series(arrays["raw"], index=big.index, dtype="float64")
                    clean = pd.Series(arrays.get("clean", arrays["raw"]), index=big.index, dtype="float64")
                    neutralized = pd.Series(arrays.get("neutralized", arrays["raw"]), index=big.index, dtype="float64")
                    selected_name = str(meta.get("selected_name") or "selected")
                    if selected_name in arrays:
                        selected = pd.Series(arrays[selected_name], index=big.index, dtype="float64")
                    else:
                        selected = pd.Series(arrays.get("selected", arrays["raw"]), index=big.index, dtype="float64")
                    return {
                        "raw": raw,
                        "clean": clean,
                        "neutralized": neutralized,
                        "selected": selected,
                        "diagnostics": dict(meta.get("diagnostics") or {}),
                        "cache_key": key,
                        "cache_hit": True,
                    }
            except Exception:
                pass

    raw = _eval_factor_by_pair(big, expr)
    if pcfg.mode == "off":
        versions = {
            "raw": raw,
            "clean": raw,
            "neutralized": raw,
            "selected": raw,
            "diagnostics": {},
            "cache_key": key,
            "cache_hit": False,
        }
        selected_name = "raw"
    else:
        pur = apply_purification(big, raw, pcfg)
        versions = {
            "raw": pur.raw,
            "clean": pur.clean,
            "neutralized": pur.neutralized,
            "selected": pur.selected,
            "diagnostics": pur.diagnostics,
            "cache_key": key,
            "cache_hit": False,
        }
        selected_name = "clean" if pcfg.mode == "clean" else ("neutralized" if pcfg.mode in {"neutralized", "blend"} else "raw")

    if _cache_enabled(cfg):
        arrays = {
            "raw": np.asarray(versions["raw"], dtype=np.float64),
            "clean": np.asarray(versions["clean"], dtype=np.float64),
            "neutralized": np.asarray(versions["neutralized"], dtype=np.float64),
            "selected": np.asarray(versions["selected"], dtype=np.float64),
        }
        cache.save_npz_bundle(
            "factor_version",
            key,
            arrays,
            {
                "payload": payload,
                "selected_name": selected_name,
                "diagnostics": versions.get("diagnostics", {}),
            },
        )
    return versions


def _eval_legacy_purified(big: pd.DataFrame, expr: str, cfg: MiningConfig,
                          return_oos_series: bool) -> Dict:
    versions = factor_versions(big, expr, cfg)
    raw_m = _legacy_metrics_for_series(big, versions["raw"], cfg, return_oos_series=False)
    clean_m = _legacy_metrics_for_series(big, versions["clean"], cfg, return_oos_series=False)
    neutral_m = _legacy_metrics_for_series(big, versions["neutralized"], cfg, return_oos_series=return_oos_series)

    metrics = {"raw": raw_m, "clean": clean_m, "neutralized": neutral_m}
    mode = _effective_purify_mode(cfg)
    if _pure_residual_enabled(cfg):
        out = _merge_purification_metrics(neutral_m, raw_m, clean_m, neutral_m, versions["diagnostics"], "neutralized")
        out["eval_mode"] = "legacy"
        out = _apply_pure_residual_objective(out, cfg)
    elif mode == "blend":
        if clean_m.get("status") != "ok" and neutral_m.get("status") != "ok":
            return {"status": "insufficient"}
        out = _blend_selected_metrics(raw_m, clean_m, neutral_m, versions["diagnostics"])
    else:
        selected_name = "neutralized" if mode == "neutralized" else "clean"
        selected = metrics[selected_name]
        if selected.get("status") != "ok":
            return selected
        out = _merge_purification_metrics(selected, raw_m, clean_m, neutral_m, versions["diagnostics"], mode)

    if not _pure_residual_enabled(cfg):
        out["eval_mode"] = "legacy"
        out["passes"] = (
            out.get("status") == "ok"
            and abs(float(out.get("oos_ic", 0.0) or 0.0)) >= cfg.ic_gate
            and int(out.get("sign_agree", 0) or 0) >= _effective_purify_sign_gate(big, cfg)
            and float(out.get("fitness", out.get("combined", 0.0)) or 0.0) > 0.0
        )
    if return_oos_series and "oos_series" not in out:
        selected_series = versions["selected"] if mode != "clean" else versions["clean"]
        oo = _legacy_metrics_for_series(big, selected_series, cfg, return_oos_series=True)
        if "oos_series" in oo:
            out["oos_series"] = oo["oos_series"]
    out["factor_cache_key"] = str(versions.get("cache_key", ""))
    out["factor_cache_hit"] = bool(versions.get("cache_hit", False))
    return out


def _eval_legacy(big: pd.DataFrame, expr: str, cfg: MiningConfig,
                 return_oos_series: bool) -> Dict:
    """Backwards-compatible path: Spearman IC on train + OOS two sections."""
    if _purification_enabled(cfg):
        return _eval_legacy_purified(big, expr, cfg, return_oos_series)
    ics_tr, ics_oo = [], []
    oos_chunks: List[np.ndarray] = []
    for _, _, sub in _iter_pair_frames(big):
        series = safe_eval_expression(expr, sub)
        m_tr = ((sub["date"] >= pd.Timestamp(cfg.train[0], tz="UTC"))
                & (sub["date"] < pd.Timestamp(cfg.train[1], tz="UTC")))
        m_oo = ((sub["date"] >= pd.Timestamp(cfg.oos[0], tz="UTC"))
                & (sub["date"] < pd.Timestamp(cfg.oos[1], tz="UTC")))
        ic_t = spearman(series[m_tr.values], sub.loc[m_tr, "__fwd_ret__"])
        ic_o = spearman(series[m_oo.values], sub.loc[m_oo, "__fwd_ret__"])
        if not np.isnan(ic_t): ics_tr.append(ic_t)
        if not np.isnan(ic_o): ics_oo.append(ic_o)
        if return_oos_series:
            oos_chunks.append(np.asarray(series[m_oo.values], dtype=np.float64))
    if not ics_tr or not ics_oo:
        return {"status": "insufficient"}
    tr = float(np.mean(ics_tr)); oo = float(np.mean(ics_oo))
    sig = sum(1 for ic in ics_oo if ic * oo > 0)
    passes = abs(oo) >= cfg.ic_gate and sig >= cfg.sign_gate
    result = {"status": "ok", "train_ic": tr, "oos_ic": oo, "sign_agree": sig,
              "n_pairs": len(ics_oo),
              "combined": abs(oo) * sig / 10.0, "fitness": abs(oo) * sig / 10.0,
              "passes": passes, "eval_mode": "legacy"}
    if return_oos_series and oos_chunks:
        result["oos_series"] = np.concatenate(oos_chunks)
    return result


def _eval_composite_purified(big: pd.DataFrame, expr: str, cfg: MiningConfig,
                             return_oos_series: bool) -> Dict:
    versions = factor_versions(big, expr, cfg)
    raw_m = _eval_composite_series(big, versions["raw"], cfg, return_oos_series=False)
    clean_m = _eval_composite_series(big, versions["clean"], cfg, return_oos_series=False)
    neutral_m = _eval_composite_series(big, versions["neutralized"], cfg, return_oos_series=return_oos_series)

    mode = _effective_purify_mode(cfg)
    if _pure_residual_enabled(cfg):
        out = _merge_purification_metrics(neutral_m, raw_m, clean_m, neutral_m, versions["diagnostics"], "neutralized")
        out["eval_mode"] = "composite"
        out = _apply_pure_residual_objective(out, cfg)
    elif mode == "blend":
        if clean_m.get("status") != "ok" and neutral_m.get("status") != "ok":
            return {"status": "insufficient"}
        out = _blend_selected_metrics(raw_m, clean_m, neutral_m, versions["diagnostics"])
    else:
        selected = neutral_m if mode == "neutralized" else clean_m
        if selected.get("status") != "ok":
            return selected
        out = _merge_purification_metrics(selected, raw_m, clean_m, neutral_m, versions["diagnostics"], mode)

    if not _pure_residual_enabled(cfg):
        out["eval_mode"] = "composite"
        out["passes"] = (
            out.get("status") == "ok"
            and abs(float(out.get("oos_ic", 0.0) or 0.0)) >= cfg.ic_gate
            and int(out.get("sign_agree", 0) or 0) >= _effective_purify_sign_gate(big, cfg)
            and float(out.get("fitness", out.get("combined", 0.0)) or 0.0) > 0.0
        )
    if return_oos_series and "oos_series" not in out:
        selected_series = versions["selected"] if mode != "clean" else versions["clean"]
        selected_m = _eval_composite_series(big, selected_series, cfg, return_oos_series=True)
        if "oos_series" in selected_m:
            out["oos_series"] = selected_m["oos_series"]
    out["factor_cache_key"] = str(versions.get("cache_key", ""))
    out["factor_cache_hit"] = bool(versions.get("cache_hit", False))
    return out


def _eval_composite(big: pd.DataFrame, expr: str, cfg: MiningConfig,
                    return_oos_series: bool) -> Dict:
    """Composite-fitness path: TS IC in multi-period + XS IC + turnover penalty.

    train3 is used to measure decay/stability; fitness decisions are made on
    VAL3's rolling sub-windows. REAL_TEST3 is never inspected here.
    """
    if _purification_enabled(cfg):
        return _eval_composite_purified(big, expr, cfg, return_oos_series)
    # Per-pair TS IC on each VAL sub-window + full TRAIN3
    factor_wide_parts: Dict[str, pd.Series] = {}
    fwd_wide_parts: Dict[str, pd.Series] = {}
    ts_ics_per_pair_window: List[List[float]] = []  # [pair][window]
    train_ics: List[float] = []
    per_pair_val_ic: List[float] = []  # for sign_agree vs val mean
    oos_chunks: List[np.ndarray] = []
    turnovers: List[float] = []

    ts_train = pd.Timestamp(cfg.train3[0], tz="UTC")
    te_train = pd.Timestamp(cfg.train3[1], tz="UTC")
    ts_val   = pd.Timestamp(cfg.val3[0],   tz="UTC")
    te_val   = pd.Timestamp(cfg.val3[1],   tz="UTC")

    for pair, _, sub in _iter_pair_frames(big):
        if len(sub) < 500:
            continue
        series = safe_eval_expression(expr, sub)
        s_arr = np.asarray(series, dtype=np.float64)
        fwd = np.asarray(sub["__fwd_ret__"].values, dtype=np.float64)
        dates = sub["date"].values
        m_tr = (sub["date"] >= ts_train) & (sub["date"] < te_train)
        m_val_full = (sub["date"] >= ts_val) & (sub["date"] < te_val)
        ic_train = F.timeseries_ic(s_arr[m_tr.values], fwd[m_tr.values])
        ic_val = F.timeseries_ic(s_arr[m_val_full.values], fwd[m_val_full.values])
        train_ics.append(ic_train)
        per_pair_val_ic.append(ic_val)
        # Multi-period IC inside VAL
        per_win = F.ics_by_windows(s_arr, fwd, sub["date"], cfg.val_windows)
        ts_ics_per_pair_window.append(per_win)
        # Turnover on TRAIN (where the signal should be stable)
        turnovers.append(F.turnover(s_arr[m_tr.values]))
        # Keep wide-format factor for XS IC (on VAL only)
        ds_val = pd.Series(dates[m_val_full.values])
        if m_val_full.sum() > 0:
            factor_wide_parts[pair] = pd.Series(s_arr[m_val_full.values],
                                                index=ds_val.values)
            fwd_wide_parts[pair] = pd.Series(fwd[m_val_full.values],
                                             index=ds_val.values)
        if return_oos_series:
            oos_chunks.append(s_arr[m_val_full.values])

    if not train_ics or not per_pair_val_ic:
        return {"status": "insufficient"}

    # Mean per-pair IC across all VAL sub-windows (one number per pair)
    per_pair_mean_val_ic = [float(np.mean(w)) for w in ts_ics_per_pair_window]
    val_ic_mean = float(np.mean(per_pair_mean_val_ic))
    sign_agree = sum(1 for ic in per_pair_mean_val_ic if ic * val_ic_mean > 0)

    # Collapse multi-period list: we already have [pair][window]. For stability
    # we average across pairs per window first, then aggregate across windows.
    arr = np.asarray(ts_ics_per_pair_window, dtype=np.float64)
    per_window_cross_pair = [float(np.nanmean(arr[:, w])) for w in range(arr.shape[1])]

    # XS IC across pairs on VAL
    if factor_wide_parts:
        factor_wide = pd.DataFrame(factor_wide_parts).sort_index()
        fwd_wide = pd.DataFrame(fwd_wide_parts).sort_index()
        xs_ic = F.cross_sectional_ic(factor_wide, fwd_wide)
    else:
        xs_ic = 0.0

    turnover_mean = float(np.mean(turnovers)) if turnovers else 0.0
    fcfg = F.FitnessConfig(
        fee=cfg.fee_rate, slippage=cfg.slippage,
        turnover_weight=cfg.turnover_weight,
        stability_mode=cfg.stability_mode,
        xs_weight=cfg.xs_weight,
    )
    fit = F.composite_fitness(
        ts_ics=per_window_cross_pair, xs_ic=xs_ic,
        turnover_val=turnover_mean, sign_agree=sign_agree,
        n_pairs=len(per_pair_mean_val_ic),
        train_ic=float(np.mean(train_ics)),
        cfg=fcfg,
    )
    passes = (abs(fit["combined_ic"]) >= cfg.ic_gate
              and sign_agree >= cfg.sign_gate
              and fit["fitness"] > 0)
    result = {
        "status": "ok", "eval_mode": "composite",
        "train_ic": float(np.mean(train_ics)),
        "oos_ic": float(fit["combined_ic"]),
        "ts_agg": float(fit["ts_agg"]),
        "xs_ic": float(xs_ic),
        "turnover": turnover_mean,
        "cost_mult": fit["cost_mult"],
        "sign_agree": sign_agree,
        "n_pairs": len(per_pair_mean_val_ic),
        "combined": fit["fitness"],
        "fitness": fit["fitness"],
        "per_window_ic": per_window_cross_pair,
        "passes": passes,
    }
    if return_oos_series and oos_chunks:
        result["oos_series"] = np.concatenate(oos_chunks)
    return result


def eval_ic(big: pd.DataFrame, expr: str, cfg: MiningConfig,
            return_oos_series: bool = False) -> Dict:
    cache = _cache_for_cfg(cfg)
    cache_key = stable_hash(_eval_payload(big, expr, cfg))
    if _cache_enabled(cfg):
        cached = cache.load_eval(cache_key, need_oos_series=return_oos_series)
        if cached is not None:
            return cached
    try:
        if _is_composite_eval_mode(cfg):
            out = _eval_composite(big, expr, cfg, return_oos_series)
        else:
            out = _eval_legacy(big, expr, cfg, return_oos_series)
    except Exception as e:
        out = {"status": "error", "error": str(e)[:200]}
    out["cache_key"] = cache_key
    out["cache_hit"] = False
    if _cache_enabled(cfg):
        cache.save_eval(cache_key, out)
    return out


_DSL_FUNCTION_NAMES = {
    "z", "ts_z", "zscore", "shift", "diff", "roll_mean", "roll_std",
    "rolling_mean", "rolling_std", "rolling_sum", "pct_change", "sign",
    "clip", "ema", "rolling_max", "rolling_min", "decay_linear",
    "winsorize", "robust_z", "log1p", "log", "exp", "sqrt", "tanh",
    "abs", "ifelse", "rank_xs", "zscore_xs", "corr_xs", "neutralize",
    "fill_prob", "impact_proxy", "queue_pos_proxy", "max", "min", "sum",
    "mean", "median",
}


def _expression_feature_names(expr: str) -> set[str]:
    try:
        tree = ast.parse(str(expr or "").strip(), mode="eval")
    except SyntaxError:
        return set()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in _DSL_FUNCTION_NAMES:
            if node.id not in {"True", "False", "None"}:
                names.add(node.id)
    return names


def _feature_quality_stats(big: pd.DataFrame, columns: Sequence[str]) -> Dict[str, Dict[str, float | int]]:
    n_rows = max(1, int(len(big)))
    stats: Dict[str, Dict[str, float | int]] = {}
    for col in columns:
        if col not in big.columns:
            continue
        # Some parquet-backed arrays can produce misleading reductions when
        # viewed without copying on this stack; force a plain NumPy buffer once.
        values = pd.to_numeric(big[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
        finite = np.isfinite(values)
        finite_count = int(finite.sum())
        if finite_count > 1:
            std = float(np.std(values[finite]))
        else:
            std = 0.0
        stats[col] = {
            "coverage": float(finite_count / n_rows),
            "finite_count": finite_count,
            "std": std,
        }
    return stats


def _feature_quality_ok(stat: Optional[Dict[str, float | int]], cfg: MiningConfig) -> bool:
    if not bool(getattr(cfg, "llm_filter_low_coverage", True)):
        return True
    if not stat:
        return True
    return (
        float(stat.get("coverage", 0.0) or 0.0) >= float(cfg.llm_min_feature_coverage)
        and int(stat.get("finite_count", 0) or 0) >= int(cfg.llm_min_feature_rows)
        and float(stat.get("std", 0.0) or 0.0) > 1e-12
    )


def _llm_usable_feature_cols(
    base_cols: Sequence[str],
    feature_stats: Dict[str, Dict[str, float | int]],
    cfg: MiningConfig,
) -> List[str]:
    if not bool(getattr(cfg, "llm_filter_low_coverage", True)):
        return list(base_cols)
    return [col for col in base_cols if _feature_quality_ok(feature_stats.get(col), cfg)]


def _feature_rejection_detail(
    expr: str,
    *,
    allowed_columns: set[str],
    feature_stats: Dict[str, Dict[str, float | int]],
    cfg: MiningConfig,
) -> Tuple[str, str]:
    refs = _expression_feature_names(expr)
    missing = sorted(ref for ref in refs if ref not in allowed_columns)
    if missing:
        return "invalid_expr", "unknown features: " + ", ".join(missing[:8])
    if not bool(getattr(cfg, "llm_filter_low_coverage", True)):
        return "", ""
    bad = sorted(ref for ref in refs if ref in feature_stats and not _feature_quality_ok(feature_stats.get(ref), cfg))
    if not bad:
        return "", ""
    parts = []
    for ref in bad[:8]:
        stat = feature_stats.get(ref, {})
        parts.append(
            f"{ref}(coverage={float(stat.get('coverage', 0.0) or 0.0):.4f},"
            f"rows={int(stat.get('finite_count', 0) or 0)})"
        )
    return "low_feature_coverage", "; ".join(parts)


def _format_feature_filter_note(
    base_cols: Sequence[str],
    usable_cols: Sequence[str],
    feature_stats: Dict[str, Dict[str, float | int]],
    cfg: MiningConfig,
) -> str:
    if not bool(getattr(cfg, "llm_filter_low_coverage", True)):
        return ""
    usable = set(usable_cols)
    dropped = [col for col in base_cols if col not in usable]
    if not dropped:
        return (
            "\n\n## Feature availability guard\n"
            "Only use columns listed above; all listed columns passed the data coverage and non-constant checks."
        )
    dropped_sorted = sorted(
        dropped,
        key=lambda c: (
            float(feature_stats.get(c, {}).get("coverage", 0.0) or 0.0),
            int(feature_stats.get(c, {}).get("finite_count", 0) or 0),
            c,
        ),
    )
    examples = []
    for col in dropped_sorted[:18]:
        stat = feature_stats.get(col, {})
        examples.append(
            f"{col}(coverage={float(stat.get('coverage', 0.0) or 0.0):.4f},"
            f"rows={int(stat.get('finite_count', 0) or 0)})"
        )
    return (
        "\n\n## Feature availability guard\n"
        "Use ONLY columns listed in the Available features section. Columns omitted from that list failed "
        f"coverage >= {float(cfg.llm_min_feature_coverage):.2f}, "
        f"rows >= {int(cfg.llm_min_feature_rows)}, and non-constant checks. "
        "Do not use omitted sparse L2/orderbook columns even if their names are familiar.\n"
        "Omitted examples: " + "; ".join(examples)
    )


# ============================================================
# Python compositional offspring
# ============================================================

def gen_python_offspring(top_exprs: List[str], round_idx: int, n: int = 10,
                          available_cols: Optional[set] = None) -> List[str]:
    if not top_exprs: return []
    out = set()
    rng = random.Random(42 + round_idx)
    wrappers = ["z({x})", "ema({x}, 12)", "ema({x}, 24)", "sign({x})", "tanh({x})",
                "rolling_max({x}, 24)", "rolling_min({x}, 24)", "roll_std({x}, 24)", "-({x})"]
    base_regimes = ["adx_14 > 25", "adx_14 < 20", "di_spread > 0", "di_spread < 0",
                    "rsi_14 > 70", "rsi_14 < 30"]
    mtf_regimes = ["mtf4h_rsi_14 > 60", "mtf4h_rsi_14 < 40"]
    funding_regimes = [
        "funding_z_200 > 1", "funding_z_200 < -1",
        "funding_cumsum_72 > 0", "funding_cumsum_72 < 0",
        "abs(funding_rate) > 0.0002",
    ]
    vol_regimes = [
        "realized_vol_24 > realized_vol_72",
        "volume_zscore_24 > 1", "volume_zscore_24 < -1",
        "atr_norm_14 > 0.02",
    ]
    # Only include a regime family if its columns exist in the feature matrix.
    # This lets the same generator work on 1h (with mtf4h+funding), 4h (neither),
    # and future timeframes without manual per-tf branches.
    regimes = list(base_regimes)
    if available_cols is None or "mtf4h_rsi_14" in available_cols:
        regimes += mtf_regimes
    if available_cols is None or "funding_z_200" in available_cols:
        regimes += funding_regimes
    if available_cols is None or "volume_zscore_24" in available_cols:
        regimes += vol_regimes
    deep_tmpls = ["z(ema({x}, 12) - ema({x}, 48))",
                  "tanh(rolling_max({x}, 24) - rolling_min({x}, 24))",
                  "sign({x}) * roll_std({x}, 24)"]

    attempts = 0
    while len(out) < n * 3 and attempts < n * 10:
        attempts += 1
        mode = rng.choice(["arith","wrap","regime","deep"])
        if mode == "arith" and len(top_exprs) >= 2:
            a, b = rng.sample(top_exprs, 2); op = rng.choice(["+","-","*","/"])
            out.add(f"({a}) / ((abs({b})) + 1e-6)" if op == "/" else f"({a}) {op} ({b})")
        elif mode == "wrap":
            out.add(rng.choice(wrappers).format(x=rng.choice(top_exprs)))
        elif mode == "regime" and len(top_exprs) >= 2:
            a, b = rng.sample(top_exprs, 2)
            out.add(f"ifelse({rng.choice(regimes)}, ({a}), ({b}))")
        elif mode == "deep":
            try: out.add(rng.choice(deep_tmpls).format(x=rng.choice(top_exprs)))
            except: pass
    return [e for e in out if 4 < len(e) < MAX_EXPR_LEN][:n]


# ============================================================
# Seed pool
# ============================================================

def load_seeds() -> List[str]:
    from .paths import USER_DATA, EXPRESSIONS_FILE

    seeds: set = set()

    def _pull_json(path: Path) -> None:
        if not path.exists(): return
        try:
            d = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            return
        # Shape A: scored miner output
        for c in d.get("candidates", []) or []:
            e = (c.get("expression") or "").strip()
            if e: seeds.add(e)
        # Shape B: canonical freqai_expressions.json
        for e in d.get("expressions", []) or []:
            expr = (e.get("expression") or "").strip()
            if expr: seeds.add(expr)

    _pull_json(EXPRESSIONS_SCORED)
    _pull_json(EXPRESSIONS_FILE)
    _pull_json(USER_DATA / "freqai_expressions.g13.bak.json")
    _pull_json(USER_DATA / "freqai_expressions.production_backup.json")
    # archived libraries contribute too (dedup via set)
    archive = USER_DATA / "factor_lib_archive"
    if archive.exists():
        for p in sorted(archive.glob("freqai_expressions*.json")):
            _pull_json(p)
    return list(seeds)


# ============================================================
# State management (resume-safe)
# ============================================================

def state_dir(tag: str) -> Path:
    d = LAB_STATE / "mining" / tag
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_state(
    tag: str,
    loop: int,
    survivors: List[CandidateRecord],
    evaluated: set,
    cfg: Optional[MiningConfig] = None,
    rejection_summary: Optional[Dict[str, Any]] = None,
):
    sd = state_dir(tag)
    state = {
        "loop": loop, "survivors": [asdict(c) for c in survivors],
        "all_evaluated_count": len(evaluated),
        "all_evaluated": list(evaluated),
        "timestamp": time.time(),
    }
    if cfg is not None:
        state["config"] = asdict(cfg)
        state.update(mining_lane_manifest(cfg))
        state["intraday"] = mining_lane_manifest(cfg)
        state["alpha_objective"] = _alpha_objective(cfg)
        state["cache_stats"] = _cache_for_cfg(cfg).snapshot()
        if _pure_residual_enabled(cfg):
            state["pure_residual_gates"] = _pure_residual_gates(cfg)
    if rejection_summary is not None:
        state["rejection_summary"] = rejection_summary
    (sd / "latest.json").write_text(json.dumps(state), encoding="utf-8")
    (sd / f"state_{loop:04d}.json").write_text(json.dumps(state), encoding="utf-8")


def load_state_config(tag: str) -> Dict[str, Any]:
    sd = LAB_STATE / "mining" / tag / "latest.json"
    if not sd.exists():
        return {}
    try:
        d = json.loads(sd.read_text(encoding="utf-8"))
    except Exception:
        return {}
    cfg = d.get("config")
    return cfg if isinstance(cfg, dict) else {}


def load_state(tag: str) -> Optional[Tuple[int, List[CandidateRecord], set]]:
    sd = state_dir(tag) / "latest.json"
    if not sd.exists(): return None
    d = json.loads(sd.read_text())
    allowed = {f.name for f in fields(CandidateRecord)}
    sur = [CandidateRecord(**{k: v for k, v in r.items() if k in allowed}) for r in d["survivors"]]
    return int(d["loop"]), sur, set(d.get("all_evaluated", []))


def _record_loop_lean_gate(tag: str, loop: int, result: Mapping[str, Any]) -> None:
    sd = state_dir(tag)
    summary = _lean_gate_summary(result, loop)
    history_path = sd / "lean_gate_history.jsonl"
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(summary, sort_keys=True, default=str) + "\n")
    for state_path in (sd / "latest.json", sd / f"state_{loop:04d}.json"):
        if not state_path.exists():
            continue
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            state["lean_gate_latest"] = summary
            state["lean_gate_history"] = str(history_path)
            state_path.write_text(json.dumps(state), encoding="utf-8")
        except Exception:
            pass


def _run_loop_lean_gate(tag: str, loop: int, cfg: MiningConfig) -> Dict[str, Any]:
    from . import mine_lean_gate

    sd = state_dir(tag)
    candidate_state = sd / f"state_{loop:04d}.json"
    if not candidate_state.exists():
        raise FileNotFoundError(f"mining state snapshot missing for LEAN gate: {candidate_state}")
    run_id = f"loop_{loop:04d}"
    result = mine_lean_gate.run_mine_lean_gate(
        tag=tag,
        n=int(getattr(cfg, "lean_gate_n", 30) or 30),
        candidate_state=candidate_state,
        run_id=run_id,
        output=sd / "lean_gate" / run_id,
        rank_tag=f"{tag}_lean_{run_id}",
        venue=_effective_lean_gate_venue(cfg),
        timeframe=cfg.timeframe,
        data_venue=_effective_lean_gate_data_venue(cfg),
        start=str(getattr(cfg, "lean_gate_start", "2025-12-01") or "2025-12-01"),
        end=str(getattr(cfg, "lean_gate_end", "2026-04-12") or "2026-04-12"),
        lean_bin=str(getattr(cfg, "lean_gate_bin", "lean") or "lean"),
        lean_timeout=(
            int(getattr(cfg, "lean_gate_timeout", 0))
            if int(getattr(cfg, "lean_gate_timeout", 0) or 0) > 0
            else None
        ),
        lean_data_root=(str(getattr(cfg, "lean_gate_data_root", "") or "") or None),
        lean_required_status=str(getattr(cfg, "lean_gate_required_status", "ok") or "ok"),
        min_final_equity=_cfg_float(cfg, "lean_gate_min_final_equity", 1.0),
        max_drawdown_pct=_cfg_float(cfg, "lean_gate_max_drawdown_pct", 25.0),
        min_trades=_cfg_int(cfg, "lean_gate_min_trades", 80),
        force=bool(getattr(cfg, "lean_gate_force", True)),
        rank_kwargs=_lean_gate_rank_kwargs(cfg),
    )
    _record_loop_lean_gate(tag, loop, result)
    return dict(result)


# ============================================================
# LLM helper
# ============================================================

def _llm_generate(
    cfg: MiningConfig,
    elites: Sequence[CandidateRecord | str],
    feature_glossary: str,
    round_idx: int,
    rejection_summary: Optional[Dict[str, Any]] = None,
) -> List[Dict]:
    try:
        from agent_market.freqai.llm import LLMConfig, request_completion, _format_allowed_functions
        from agent_market.freqai.llm_miner_v2 import (
            build_system_prompt, build_generation_prompt_v2,
            parse_llm_response, KNOWN_FAILURES, FactorExample,
        )
    except Exception as exc:
        print(f"[llm] import/setup failed: {exc!s:.200}")
        return []

    llm = LLMConfig()
    llm.timeout = cfg.llm_timeout
    max_token_default = 20000 if str(cfg.llm_reasoning_effort or "").strip().lower() == "max" else 4096
    llm.max_tokens = int(cfg.llm_max_tokens or os.environ.get("LLM_MAX_TOKENS", str(max_token_default)))
    llm.temperature = 0.5
    llm.retries = cfg.llm_retries
    llm.reasoning_effort = cfg.llm_reasoning_effort or llm.reasoning_effort

    prompt_good: List[FactorExample] = []
    for i, elite in enumerate(elites[:10]):
        if isinstance(elite, CandidateRecord):
            prompt_good.append(FactorExample(
                name=f"c{i}",
                expression=elite.expression,
                category=elite.primary_family or "evolved",
                abs_ic=abs(float(elite.neutralized_ic or elite.oos_ic or 0.0)),
                oos_ic=float(elite.oos_ic or 0.0),
                raw_ic=float(elite.raw_ic or 0.0),
                clean_ic=float(elite.clean_ic or 0.0),
                neutralized_ic=float(elite.neutralized_ic or 0.0),
                residual_ic_ratio=float(elite.residual_ic_ratio or 0.0),
                exposure_r2=float(elite.exposure_r2 or 0.0),
                max_exposure_corr=float(elite.max_exposure_corr or 0.0),
            ))
        else:
            prompt_good.append(FactorExample(name=f"c{i}", expression=str(elite), category="evolved",
                                             abs_ic=0.0, oos_ic=0.0))

    prompt_profile = str(cfg.prompt_profile or "default")
    mechanism_quota: Optional[Dict[str, int]] = None
    if prompt_profile == "residual_alpha_v2" and len(elites) < 10:
        mechanism_quota = {
            "microstructure surprise": 2,
            "funding dislocation after beta/vol control": 1,
            "liquidity shock reversal residual": 1,
            "cross-asset disagreement residual": 1,
            "regime-conditioned residual momentum": 1,
        }

    sys_p = build_system_prompt(prompt_profile=prompt_profile)
    gen_p = build_generation_prompt_v2(
        feature_glossary=feature_glossary,
        functions_doc=_format_allowed_functions()[:800],
        success_examples=prompt_good,
        avoid_examples=[
            FactorExample(name=f"r{i}", expression=str(r["expression"]), category=str(r.get("reason") or "rejected"),
                          abs_ic=0.0, oos_ic=0.0)
            for i, r in enumerate((rejection_summary or {}).get("recent", [])[-8:]) if r.get("expression")
        ],
        failure_patterns=KNOWN_FAILURES[:3],
        round_idx=round_idx,
        request_count=cfg.llm_per_loop,
        label_period=cfg.label_period,
        category_quota=mechanism_quota,
        prompt_profile=prompt_profile,
        rejection_summary=_summarize_rejections_for_prompt(rejection_summary or {}),
    )
    try:
        raw = request_completion(gen_p, llm, system_prompt=sys_p)
        if isinstance(raw, tuple): raw = raw[0]
        return parse_llm_response(raw)
    except Exception as exc:
        print(f"[llm] request failed (round={round_idx}): {exc!s:.240}")
        return []


# ============================================================
# Main mining loop
# ============================================================

def mine(cfg: MiningConfig, tag: str = "default", resume: bool = True) -> List[CandidateRecord]:
    if cfg.workflow_mode:
        from .workflow import run_agentic_factor_workflow

        return run_agentic_factor_workflow(cfg, tag=tag, resume=resume)
    random.seed(42); np.random.seed(42)
    lane = _effective_lane(cfg)
    cfg.evaluation_lane = lane.lane
    cfg.timeframe = lane.timeframe
    cfg.label_horizons = _effective_label_horizons(cfg)
    cfg.embargo_bars = _effective_embargo_bars(cfg)
    cfg.label_period = primary_label_horizon(cfg.label_horizons, default=lane.label_horizons)
    print(f"[mining] loading {cfg.timeframe} feature matrix "
          f"(lane={cfg.evaluation_lane}, venue={cfg.data_venue}, horizons={list(cfg.label_horizons)}, "
          f"eval_mode={cfg.eval_mode}, turnover_w={cfg.turnover_weight}, "
          f"xs_w={cfg.xs_weight}, label_mode={cfg.label_mode}, pairs={cfg.pairs}, "
          f"purify={_effective_purify_mode(cfg)}/{cfg.purify_neutralize}, "
          f"alpha_objective={_alpha_objective(cfg)}, prompt_profile={cfg.prompt_profile})...", flush=True)
    big, base_cols = build_big(
        timeframe=cfg.timeframe,
        label_bars=int(cfg.label_period),
        label_mode=cfg.label_mode,
        pair_reference=cfg.pair_reference,
        data_dir=cfg.data_dir,
        data_venue=cfg.data_venue,
        pairs=cfg.pairs,
        cache_dir=cfg.cache_dir,
        no_cache=cfg.no_cache,
    )
    print(f"  rows={len(big):,}  pairs={big['__pair__'].nunique()}  base_features={len(base_cols)}")
    feature_stats = _feature_quality_stats(big, base_cols)
    llm_base_cols = _llm_usable_feature_cols(base_cols, feature_stats, cfg)
    allowed_expr_columns = set(base_cols) | {"open", "high", "low", "close", "volume"}
    if cfg.use_llm and bool(getattr(cfg, "llm_filter_low_coverage", True)):
        dropped_n = len(base_cols) - len(llm_base_cols)
        print(
            f"[llm] feature filter: usable={len(llm_base_cols)}/{len(base_cols)} "
            f"dropped={dropped_n} min_coverage={float(cfg.llm_min_feature_coverage):.2f} "
            f"min_rows={int(cfg.llm_min_feature_rows)}",
            flush=True,
        )

    hub = _open_hub_client(tag)
    _hub_event(hub, "mining.started", tag=tag, rounds=cfg.rounds,
               ic_gate=cfg.ic_gate, sign_gate=cfg.sign_gate,
               novelty_gate=cfg.novelty_gate,
               hard_corr_gate=cfg.hard_corr_gate,
               soft_corr_penalty_start=cfg.soft_corr_penalty_start,
               max_same_family_in_top40=cfg.max_same_family_in_top40,
               max_same_signature=cfg.max_same_signature,
               label_period=cfg.label_period,
               label_horizons=list(cfg.label_horizons),
               evaluation_lane=cfg.evaluation_lane,
               data_venue=cfg.data_venue,
               embargo_bars=cfg.embargo_bars,
               label_mode=cfg.label_mode,
               pair_reference=cfg.pair_reference,
               data_dir=cfg.data_dir,
               pairs=cfg.pairs,
               purify_mode=cfg.purify_mode,
               purify_neutralize=cfg.purify_neutralize,
               purify_exposures=cfg.purify_exposures,
               alpha_objective=_alpha_objective(cfg),
               prompt_profile=cfg.prompt_profile,
               pure_residual_gates=_pure_residual_gates(cfg) if _pure_residual_enabled(cfg) else None,
               train=list(cfg.train), oos=list(cfg.oos))

    survivors: List[CandidateRecord] = []
    evaluated: set = set()
    survivor_ranks: Dict[str, np.ndarray] = {}
    novelty_rejected = 0
    rejection_summary = _new_rejection_summary()
    start = 1
    if resume:
        state = load_state(tag)
        if state:
            start, survivors, evaluated = state
            start += 1
            survivors = [annotate_diversity(c) for c in survivors]
            print(f"[mining] resumed from loop {start-1}, {len(survivors)} survivors, {len(evaluated)} evaluated")
            # Rebuild rank cache for current survivors so novelty gate keeps working
            if _needs_diversity_rank_cache(cfg):
                hard_gate = min(float(cfg.hard_corr_gate), float(cfg.novelty_gate))
                print(f"[mining] rebuilding rank cache for diversity gate (gate={hard_gate})...")
                for c in survivors:
                    r = eval_ic(big, c.expression, cfg, return_oos_series=True)
                    if r.get("status") == "ok" and "oos_series" in r:
                        ranks = _series_to_ranks(r["oos_series"])
                        if ranks is not None:
                            survivor_ranks[c.expression] = ranks
            _hub_event(hub, "mining.started", tag=tag, resumed=True, loop=start-1,
                       survivors=len(survivors), evaluated=len(evaluated))

    # Seed round (only if no checkpoint)
    if not survivors:
        if cfg.seed_file:
            sp = Path(cfg.seed_file)
            if not sp.exists():
                raise FileNotFoundError(f"seed_file {sp} not found")
            sd = json.loads(sp.read_text(encoding="utf-8-sig"))
            seeds = [e["expression"] for e in sd.get("expressions", []) if e.get("expression")]
            print(f"[mining] seed pool (from {sp.name}): {len(seeds)} expressions  novelty_gate={cfg.novelty_gate}")
        else:
            seeds = load_seeds()
            print(f"[mining] seed pool: {len(seeds)} expressions  novelty_gate={cfg.novelty_gate}")
        # Seed pass: score first, then pick a diversity-aware survivor set.
        seed_candidates: List[CandidateRecord] = []
        seed_rank_cache: Dict[str, np.ndarray] = {}
        seed_rejections: Dict[str, int] = {reason: 0 for reason in REJECTION_REASON_ORDER}
        for i, expr in enumerate(seeds):
            if i == 0 or i % 5 == 0:
                print(f"  seed eval [{i}/{len(seeds)}] scored={len(seed_candidates)}", flush=True)
            if expr in evaluated: continue
            evaluated.add(expr)
            m = eval_ic(big, expr, cfg, return_oos_series=_needs_diversity_rank_cache(cfg))
            if m.get("status") == "ok" and m.get("passes"):
                cand = CandidateRecord(
                    expression=expr, origin="seed",
                    train_ic=m["train_ic"], oos_ic=m["oos_ic"],
                    sign_agree=m["sign_agree"], combined=m["combined"],
                    xs_ic=float(m.get("xs_ic", 0.0)),
                    turnover=float(m.get("turnover", 0.0)),
                    cost_mult=float(m.get("cost_mult", 1.0)),
                    stability_ic=float(m.get("ts_agg", m["oos_ic"])),
                    fitness=float(m.get("fitness", m["combined"])),
                    raw_ic=float(m.get("raw_ic", 0.0)),
                    clean_ic=float(m.get("clean_ic", 0.0)),
                    neutralized_ic=float(m.get("neutralized_ic", 0.0)),
                    residual_ic_ratio=float(m.get("residual_ic_ratio", 0.0)),
                    exposure_r2=float(m.get("exposure_r2", 0.0)),
                    max_exposure_corr=float(m.get("max_exposure_corr", 0.0)),
                    exposure_count=int(m.get("exposure_count", 0)),
                    purify_mode=str(m.get("purify_mode", cfg.purify_mode)),
                    eval_cache_key=str(m.get("cache_key", "")),
                )
                seed_candidates.append(annotate_diversity(cand))
                if "oos_series" in m:
                    ranks = _series_to_ranks(m["oos_series"])
                    if ranks is not None:
                        seed_rank_cache[expr] = ranks
            else:
                _record_eval_rejection(rejection_summary, seed_rejections, m, cfg, expression=expr)
        print(f"  seed scoring complete: {len(seed_candidates)} pass IC gate; "
              f"now applying diversity gates...")

        survivors, seed_rejected = _select_for_mining(seed_candidates, seed_rank_cache, cfg)
        survivor_ranks = _rank_cache_for_selected(survivors, seed_rank_cache)
        novelty_rejected += len(seed_rejected)
        for row in seed_rejected:
            if row.get("reason") in {"corr_gate", "family_quota", "signature_quota"}:
                _record_rejection(
                    rejection_summary,
                    seed_rejections,
                    str(row.get("reason") or "duplicate_corr"),
                    expression=str(row.get("expression") or ""),
                    detail=str(row.get("collision_expression") or ""),
                )
        rejection_summary["last_loop"] = dict(seed_rejections)
        for cand in survivors:
            _hub_register(hub, cand, cfg, tag, loop_idx=0)
        save_state(tag, 0, survivors, evaluated, cfg, rejection_summary=rejection_summary)
        print(f"[mining] seed round: kept {len(survivors)} top-K={cfg.top_k}  "
              f"diversity_rejected={novelty_rejected}")
        _hub_event(hub, "mining.loop_completed", tag=tag, loop=0, phase="seed",
                   survivors=len(survivors), evaluated=len(evaluated),
                   novelty_rejected=novelty_rejected)

    # Feature glossary for LLM
    from agent_market.freqai.llm import build_feature_glossary
    feat_cfg = json.loads(FEATURE_FILE.read_text(encoding="utf-8-sig"))
    glossary = build_feature_glossary(feat_cfg, llm_base_cols, combos=[], max_items=max(200, len(llm_base_cols)))
    glossary += _format_feature_filter_note(base_cols, llm_base_cols, feature_stats, cfg)

    t0 = time.time()
    llm_calls = 0
    for loop in range(start, cfg.rounds + 1):
        new_cands = []
        loop_rejections: Dict[str, int] = {reason: 0 for reason in REJECTION_REASON_ORDER}
        elite_records = sorted(
            (annotate_diversity(c) for c in survivors),
            key=lambda c: _portfolio_key(c, "portfolio"),
            reverse=True,
        )[:max(12, min(cfg.top_k, 24))]
        elite_exprs = _prompt_elites_by_family(survivors, limit=max(12, min(cfg.top_k, 24)))
        if cfg.use_llm:
            llm_rows = _llm_generate(cfg, elite_records[:12], glossary, loop, rejection_summary)
            llm_queued = 0
            for c in llm_rows:
                e = (c.get("expression") or "").strip()
                if not e or len(e) >= MAX_EXPR_LEN:
                    _record_rejection(rejection_summary, loop_rejections, "invalid_expr", expression=e)
                else:
                    reason, detail = _feature_rejection_detail(
                        e,
                        allowed_columns=allowed_expr_columns,
                        feature_stats=feature_stats,
                        cfg=cfg,
                    )
                    if reason:
                        _record_rejection(
                            rejection_summary,
                            loop_rejections,
                            reason,
                            expression=e,
                            detail=detail,
                        )
                    elif e in evaluated:
                        _record_rejection(rejection_summary, loop_rejections, "already_evaluated", expression=e)
                    else:
                        new_cands.append(("llm", e))
                        llm_queued += 1
            if bool(getattr(cfg, "llm_required", False)) and llm_queued <= 0:
                raise RuntimeError(
                    f"LLM required but produced no usable candidates at loop {loop}; "
                    f"raw_candidates={len(llm_rows)}"
                )
            llm_calls += 1
        for e in gen_python_offspring(elite_exprs[:cfg.top_k], loop, cfg.py_per_loop, available_cols=set(base_cols)):
            reason, detail = _feature_rejection_detail(
                e,
                allowed_columns=allowed_expr_columns,
                feature_stats=feature_stats,
                cfg=cfg,
            )
            if reason:
                _record_rejection(
                    rejection_summary,
                    loop_rejections,
                    reason,
                    expression=e,
                    detail=detail,
                )
            elif e not in evaluated:
                new_cands.append(("py", e))
            else:
                _record_rejection(rejection_summary, loop_rejections, "already_evaluated", expression=e)

        passed = 0
        rejected_novelty = 0
        for origin, expr in new_cands:
            evaluated.add(expr)
            m = eval_ic(big, expr, cfg, return_oos_series=_needs_diversity_rank_cache(cfg))
            if m.get("status") != "ok" or not m.get("passes"):
                _record_eval_rejection(rejection_summary, loop_rejections, m, cfg, expression=expr)
                continue
            if any(c.expression == expr for c in survivors):
                _record_rejection(rejection_summary, loop_rejections, "duplicate", expression=expr)
                continue
            cand = CandidateRecord(
                expression=expr, origin=f"{origin}_loop{loop}",
                train_ic=m["train_ic"], oos_ic=m["oos_ic"],
                sign_agree=m["sign_agree"], combined=m["combined"],
                loop_found=loop,
                xs_ic=float(m.get("xs_ic", 0.0)),
                turnover=float(m.get("turnover", 0.0)),
                cost_mult=float(m.get("cost_mult", 1.0)),
                stability_ic=float(m.get("ts_agg", m["oos_ic"])),
                fitness=float(m.get("fitness", m["combined"])),
                raw_ic=float(m.get("raw_ic", 0.0)),
                clean_ic=float(m.get("clean_ic", 0.0)),
                neutralized_ic=float(m.get("neutralized_ic", 0.0)),
                residual_ic_ratio=float(m.get("residual_ic_ratio", 0.0)),
                exposure_r2=float(m.get("exposure_r2", 0.0)),
                max_exposure_corr=float(m.get("max_exposure_corr", 0.0)),
                exposure_count=int(m.get("exposure_count", 0)),
                purify_mode=str(m.get("purify_mode", cfg.purify_mode)),
                eval_cache_key=str(m.get("cache_key", "")),
            )
            survivors.append(annotate_diversity(cand))
            if "oos_series" in m:
                cand_ranks = _series_to_ranks(m.get("oos_series"))
                if cand_ranks is not None:
                    survivor_ranks[expr] = cand_ranks
            _hub_register(hub, cand, cfg, tag, loop_idx=loop)
            passed += 1

        survivors, diversity_rejected = _select_for_mining(survivors, survivor_ranks, cfg)
        survivor_ranks = _rank_cache_for_selected(survivors, survivor_ranks)
        rejected_novelty = sum(
            1 for r in diversity_rejected
            if r.get("reason") in {"corr_gate", "family_quota", "signature_quota"}
        )
        for row in diversity_rejected:
            if row.get("reason") in {"corr_gate", "family_quota", "signature_quota"}:
                _record_rejection(
                    rejection_summary,
                    loop_rejections,
                    str(row.get("reason") or "duplicate_corr"),
                    expression=str(row.get("expression") or ""),
                    detail=str(row.get("collision_expression") or ""),
                )
        novelty_rejected += rejected_novelty
        rejection_summary["last_loop"] = dict(loop_rejections)

        elapsed = (time.time() - t0) / 60
        avg_loop = elapsed / max(loop - start + 1, 1)
        eta = avg_loop * (cfg.rounds - loop)
        best = survivors[0].oos_ic if survivors else 0
        print(f"[loop {loop:>3}/{cfg.rounds}] new={len(new_cands):>2} pass={passed} "
              f"div_rej={rejected_novelty} sur={len(survivors)} seen={len(evaluated):,} "
              f"best={best:+.3f} elapsed={elapsed:.1f}m eta={eta:.1f}m llm={llm_calls}",
              flush=True)
        if _pure_residual_enabled(cfg) and loop % 50 == 0:
            breakdown = ", ".join(
                f"{reason}={int(loop_rejections.get(reason, 0))}"
                for reason in REJECTION_REASON_ORDER
                if int(loop_rejections.get(reason, 0)) > 0
            ) or "none"
            total = ", ".join(
                f"{reason}={int(rejection_summary['total'].get(reason, 0))}"
                for reason in REJECTION_REASON_ORDER
                if int(rejection_summary["total"].get(reason, 0)) > 0
            ) or "none"
            print(f"[pure-alpha] loop_rejects: {breakdown} | total_rejects: {total}", flush=True)
        if loop % 50 == 0:
            cs = _cache_for_cfg(cfg).snapshot()
            print(
                "[cache] "
                f"panel h/m={cs.get('panel_hits', 0)}/{cs.get('panel_misses', 0)} "
                f"exposure h/m={cs.get('exposure_hits', 0)}/{cs.get('exposure_misses', 0)} "
                f"factor h/m={cs.get('factor_version_hits', 0)}/{cs.get('factor_version_misses', 0)} "
                f"eval h/m={cs.get('eval_hits', 0)}/{cs.get('eval_misses', 0)}",
                flush=True,
            )

        _hub_event(hub, "mining.loop_completed", tag=tag, loop=loop,
                   new=len(new_cands), passed=passed,
                   novelty_rejected_loop=rejected_novelty,
                   survivors=len(survivors),
                   best_oos_ic=best, evaluated=len(evaluated),
                   elapsed_min=round(elapsed, 2))

        should_checkpoint = loop % cfg.checkpoint_every == 0
        should_lean_gate = _should_run_loop_lean_gate(cfg, loop)
        if should_checkpoint or should_lean_gate:
            save_state(tag, loop, survivors, evaluated, cfg, rejection_summary=rejection_summary)
        if should_lean_gate:
            print(f"[lean-gate loop {loop:>3}/{cfg.rounds}] running LEAN gate...", flush=True)
            try:
                gate_result = _run_loop_lean_gate(tag, loop, cfg)
            except Exception as exc:
                gate_result = {
                    "status": "failed",
                    "reason": f"LEAN gate hook failed: {exc}",
                    "violations": [f"LEAN gate hook failed: {exc}"],
                    "artifacts": {},
                }
                _record_loop_lean_gate(tag, loop, gate_result)
            status = str(gate_result.get("status") or "unknown")
            comparison_status = str(gate_result.get("comparison_status") or "missing")
            reason = str(gate_result.get("reason") or "")
            print(
                f"[lean-gate loop {loop:>3}/{cfg.rounds}] "
                f"status={status} comparison={comparison_status} reason={reason[:220]}",
                flush=True,
            )
            _hub_event(
                hub,
                "mining.lean_gate_completed",
                tag=tag,
                loop=loop,
                status=status,
                comparison_status=comparison_status,
                reason=reason,
                artifacts=gate_result.get("artifacts"),
            )
            if bool(getattr(cfg, "lean_gate_fail_fast", False)) and status != "passed":
                raise RuntimeError(f"LEAN gate failed at loop {loop}: {reason or status}")

    final_saved_in_loop = (
        (int(cfg.rounds) % int(cfg.checkpoint_every) == 0)
        or _should_run_loop_lean_gate(cfg, int(cfg.rounds))
    )
    if not final_saved_in_loop:
        save_state(tag, cfg.rounds, survivors, evaluated, cfg, rejection_summary=rejection_summary)
    _hub_event(hub, "mining.finished", tag=tag, rounds=cfg.rounds,
               survivors=len(survivors), evaluated=len(evaluated),
               novelty_rejected_total=novelty_rejected,
               novelty_gate=cfg.novelty_gate,
               best_oos_ic=(survivors[0].oos_ic if survivors else 0.0))
    return survivors


def export_top(
    tag: str,
    n: int = 30,
    out_name: str = None,
    *,
    diverse: bool = False,
    corr_gate: float = 0.65,
    score_mode: str = "combined",
    family_max: int = 6,
    timeframe: str = "1h",
    evaluation_lane: str = "auto",
    data_venue: str = "auto",
    label_horizons: Sequence[int] | str | None = None,
    eval_mode: str = "legacy",
    label_mode: str = "forward_return",
    pair_reference: str = "BTC/USDT",
    data_dir: Optional[str] = None,
    pairs: str = "auto",
    purify_mode: str = "off",
    purify_winsor: str = "mad",
    purify_standardize: str = "zscore",
    purify_neutralize: str = "ridge",
    purify_exposures: str = ",".join(DEFAULT_EXPOSURE_GROUPS),
    cache_dir: Optional[str | Path] = DEFAULT_CACHE_DIR,
    no_cache: bool = False,
) -> Path:
    """Export survivors from checkpoint to user_data/freqai_expressions_<tag>.json.

    Refused when that file is the gated export of an agentic tag: only ``mine`` writes it, after its gates pass.
    """
    out_name = out_name or f"freqai_expressions_{tag}{'_diverse' if diverse else ''}.json"
    sd = state_dir(tag)
    # The tag whose gated export this file name is: `tag` itself, or another tag the name collides with
    # (`--diverse` on tag `a` writes the file of a tag named `a_diverse`).
    owner = LAB_STATE / "mining" / out_name.removeprefix("freqai_expressions_").removesuffix(".json")
    if (owner / "workflow").is_dir():
        # Checkpoint survivors never went through the gates.
        summary = owner / "workflow_summary.json"
        status = (json.loads(summary.read_text(encoding="utf-8")).get("status") if summary.exists()
                  else "unfinished (no workflow_summary.json)")
        raise RuntimeError(
            f"tag `{owner.name}` was mined by the agentic workflow (status: {status}); user_data/{out_name} is "
            "written only by `mine` itself, after every gate passes, so mine-export does not write it ("
            + ("re-run `mine` for a gated export; `--diverse` writes ungated survivors to a file of its own"
               if owner.name == tag else f"the export name of tag `{tag}` collides with that tag's gated file")
            + ")"
        )
    default_cache_dir = str(DEFAULT_CACHE_DIR)
    cache_dir_str = str(cache_dir) if cache_dir is not None else ""
    state = load_state(tag)
    if not state:
        raise FileNotFoundError(f"no state for tag={tag}")
    _, survivors, _ = state
    survivors = [annotate_diversity(c) for c in survivors]
    run_cfg = load_state_config(tag)
    if run_cfg:
        if timeframe == "1h":
            timeframe = str(run_cfg.get("timeframe") or timeframe)
        if eval_mode == "legacy":
            eval_mode = str(run_cfg.get("eval_mode") or eval_mode)
        if label_mode == "forward_return":
            label_mode = str(run_cfg.get("label_mode") or label_mode)
        if pair_reference == "BTC/USDT":
            pair_reference = str(run_cfg.get("pair_reference") or pair_reference)
        if data_dir is None and run_cfg.get("data_dir") is not None:
            data_dir = str(run_cfg.get("data_dir"))
        if pairs == "auto":
            pairs = str(run_cfg.get("pairs") or pairs)
        if purify_mode == "off":
            purify_mode = str(run_cfg.get("purify_mode") or purify_mode)
        if purify_winsor == "mad":
            purify_winsor = str(run_cfg.get("purify_winsor") or purify_winsor)
        if purify_standardize == "zscore":
            purify_standardize = str(run_cfg.get("purify_standardize") or purify_standardize)
        if purify_neutralize == "ridge":
            purify_neutralize = str(run_cfg.get("purify_neutralize") or purify_neutralize)
        if purify_exposures == ",".join(DEFAULT_EXPOSURE_GROUPS):
            purify_exposures = str(run_cfg.get("purify_exposures") or purify_exposures)
        if cache_dir_str == default_cache_dir and run_cfg.get("cache_dir"):
            cache_dir = str(run_cfg.get("cache_dir"))
            cache_dir_str = str(cache_dir)
        if not no_cache:
            no_cache = bool(run_cfg.get("no_cache", no_cache))
    cfg_kwargs = {f.name: run_cfg[f.name] for f in fields(MiningConfig) if f.name in run_cfg}
    export_cfg = MiningConfig(**cfg_kwargs) if cfg_kwargs else MiningConfig()
    lane_raw = str(evaluation_lane or getattr(export_cfg, "evaluation_lane", "auto") or "auto").strip().lower()
    if lane_raw not in {"", "auto", "1h"} and str(timeframe or "1h").strip().lower() == "1h":
        lane = normalize_lane(lane_raw)
        timeframe = lane.timeframe
    else:
        lane = normalize_lane(lane_raw, timeframe=timeframe)
    export_cfg.timeframe = timeframe
    export_cfg.evaluation_lane = lane.lane
    export_cfg.label_horizons = parse_label_horizons(label_horizons, default=lane.label_horizons) if label_horizons not in (None, "") else parse_label_horizons(getattr(export_cfg, "label_horizons", ()), default=lane.label_horizons)
    export_cfg.label_period = primary_label_horizon(export_cfg.label_horizons, default=lane.label_horizons)
    export_cfg.embargo_bars = int(getattr(export_cfg, "embargo_bars", 0) or lane.embargo_bars)
    if str(data_venue or "auto").lower() == "auto":
        export_cfg.data_venue = str(getattr(export_cfg, "data_venue", "kucoin") or "kucoin")
    else:
        export_cfg.data_venue = str(data_venue)
    export_cfg.eval_mode = eval_mode
    export_cfg.label_mode = label_mode
    export_cfg.pair_reference = pair_reference
    export_cfg.data_dir = data_dir
    export_cfg.pairs = pairs
    export_cfg.purify_mode = purify_mode
    export_cfg.purify_winsor = purify_winsor
    export_cfg.purify_standardize = purify_standardize
    export_cfg.purify_neutralize = purify_neutralize
    export_cfg.purify_exposures = purify_exposures
    export_cfg.cache_dir = cache_dir_str
    export_cfg.no_cache = bool(no_cache)
    if _pure_residual_enabled(export_cfg):
        survivors = [
            cand for cand in survivors
            if not _candidate_pure_residual_rejection_reasons(cand, export_cfg)
        ]
    from .paths import USER_DATA

    report: Optional[Dict[str, Any]] = None
    if diverse:
        cfg = export_cfg
        print(f"[export] recomputing OOS rank series for {len(survivors)} survivors...")
        big, _ = build_big(
            timeframe=timeframe,
            label_bars=int(export_cfg.label_period),
            label_mode=label_mode,
            pair_reference=pair_reference,
            data_dir=data_dir,
            data_venue=export_cfg.data_venue,
            pairs=pairs,
            cache_dir=cache_dir,
            no_cache=no_cache,
        )
        rank_cache: Dict[str, np.ndarray] = {}
        eval_errors: List[Dict[str, str]] = []
        for cand in survivors:
            metrics = eval_ic(big, cand.expression, cfg, return_oos_series=True)
            if metrics.get("status") == "ok" and "oos_series" in metrics:
                ranks = _series_to_ranks(metrics["oos_series"])
                if ranks is not None:
                    rank_cache[cand.expression] = ranks
                    continue
            eval_errors.append({"expression": cand.expression, "status": str(metrics.get("status")), "error": str(metrics.get("error", ""))})
        top, report = _select_diverse_export(
            survivors,
            rank_cache,
            n=n,
            corr_gate=corr_gate,
            score_mode=score_mode,
            family_max=family_max,
        )
        report.update({
            "version": f"lab-{tag}-diverse",
            "tag": tag,
            "ranked_survivors": len(rank_cache),
            "eval_errors": eval_errors[:100],
            "timestamp": time.time(),
        })
        report_path = USER_DATA / f"factor_diversity_report_{tag}.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    else:
        top = sorted(survivors, key=lambda c: _portfolio_key(c, score_mode), reverse=True)[:n]

    out = USER_DATA / out_name
    manifest = mining_lane_manifest(export_cfg)
    out.write_text(json.dumps({
        "version": f"lab-{tag}{'-diverse' if diverse else ''}",
        "diverse": bool(diverse),
        "corr_gate": corr_gate if diverse else None,
        "score_mode": score_mode,
        **manifest,
        "intraday": manifest,
        "expressions": [
            _candidate_export_row(s, i)
            for i, s in enumerate(top)
        ],
    }, indent=2), encoding="utf-8")
    return out

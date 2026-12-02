"""Candidate loading, factor gates, greedy selection and rank cache build.

Split out of rank_portfolio.py; rank_portfolio re-exports every name here.
"""
from __future__ import annotations

import json
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np
from agent_market import paths as repo_paths
from . import mining, tensor_factor
from .cache import DEFAULT_CACHE_DIR
from .paths import DEFAULT_PAIRS, USER_DATA
from .rank_portfolio_models import DEFAULT_TAG, SelectedFactor, SelectionConfig, _safe_float


def _candidate_from_row(row: Dict[str, Any]) -> mining.CandidateRecord:
    allowed = {f.name for f in fields(mining.CandidateRecord)}
    data = {k: v for k, v in row.items() if k in allowed}
    data["expression"] = tensor_factor.factor_expression(row)  # expression / formula / tensor record
    data.setdefault("origin", str(row.get("origin") or "rank_fallback"))
    return mining.CandidateRecord(**data)


def load_candidates(
    tag: str = DEFAULT_TAG,
    *,
    candidate_state: Optional[str | Path] = None,
) -> Tuple[List[mining.CandidateRecord], str]:
    """Load mining checkpoint survivors first, then fallback to exported JSON."""
    if candidate_state:
        path = Path(candidate_state).expanduser()
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("survivors") or payload.get("expressions") or []
        if not rows:
            raise ValueError(f"candidate state has no survivors/expressions: {path}")
        return [mining.annotate_diversity(_candidate_from_row(row)) for row in rows], str(path)

    state = mining.load_state(tag)
    if state:
        _, survivors, _ = state
        return [mining.annotate_diversity(c) for c in survivors], "checkpoint"

    path = repo_paths.user_data_root() / f"freqai_expressions_{tag}.json"
    if not path.exists():
        path = USER_DATA / f"freqai_expressions_{tag}.json"
    if not path.exists():
        raise FileNotFoundError(f"no mining checkpoint or expression file found for tag={tag}")
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    rows = payload.get("expressions") or []
    return [mining.annotate_diversity(_candidate_from_row(row)) for row in rows], str(path)


def _ic_for_direction(cand: mining.CandidateRecord) -> float:
    neutralized = _safe_float(getattr(cand, "neutralized_ic", 0.0))
    if abs(neutralized) > 1e-12:
        return neutralized
    return _safe_float(getattr(cand, "oos_ic", 0.0))


def factor_direction(cand: Any) -> float:
    """+1 / -1 applied to the raw expression: the direction frozen with the selection when the candidate
    carries one; else, for a survivor of the agentic ``mine`` (origin ``agent:...``, as its checkpoint holds
    them), the sign the workflow freezes (``holdout_audit.freeze_directions``: raw IC, else ``oos_ic``); else
    the sign of ``_ic_for_direction``. The ledger, the gate, rank signals and live read it here."""
    frozen = np.sign(_safe_float(getattr(cand, "frozen_direction", 0.0)))
    if str(getattr(cand, "origin", "") or "").startswith("agent:"):
        ic = _safe_float(getattr(cand, "raw_ic", 0.0)) or _safe_float(getattr(cand, "oos_ic", 0.0))
    else:
        ic = _ic_for_direction(cand)
    return float(frozen or np.sign(ic) or 1.0)


def _residual_ratio(cand: mining.CandidateRecord) -> float:
    ratio = _safe_float(getattr(cand, "residual_ic_ratio", 0.0), default=0.0)
    return ratio if ratio > 0 else 1.0


def _factor_score(cand: mining.CandidateRecord) -> float:
    ic = abs(_ic_for_direction(cand))
    sign_ratio = max(0.0, min(1.0, float(getattr(cand, "sign_agree", 0) or 0) / 10.0))
    residual_bonus = max(0.1, min(2.0, _residual_ratio(cand))) / 2.0
    fitness = _safe_float(getattr(cand, "fitness", 0.0), default=0.0)
    fitness_bonus = 1.0 + min(1.0, abs(fitness) / max(ic, 1e-9)) * 0.10 if ic > 0 else 1.0
    return float(ic * sign_ratio * residual_bonus * fitness_bonus)


def _passes_factor_gates(cand: mining.CandidateRecord, *, abs_ic: float, residual_ratio: float, sign_agree: int) -> bool:
    return (
        abs(_ic_for_direction(cand)) >= float(abs_ic)
        and _residual_ratio(cand) >= float(residual_ratio)
        and int(getattr(cand, "sign_agree", 0) or 0) >= int(sign_agree)
    )


def _rank_corr_from_cache(a_expr: str, b_expr: str, rank_cache: Dict[str, np.ndarray]) -> float:
    a = rank_cache.get(a_expr)
    b = rank_cache.get(b_expr)
    if a is None or b is None:
        return 0.0
    return abs(mining._rank_corr(a, b))  # noqa: SLF001


def _greedy_select(
    candidates: Sequence[mining.CandidateRecord],
    *,
    n: int,
    corr_gate: float,
    family_cap: int,
    rank_cache: Optional[Dict[str, np.ndarray]],
) -> Tuple[List[mining.CandidateRecord], Dict[str, Any]]:
    rank_cache = rank_cache or {}
    selected: List[mining.CandidateRecord] = []
    rejected: List[Dict[str, Any]] = []
    family_counts: Dict[str, int] = {}
    sorted_candidates = sorted(
        (mining.annotate_diversity(c) for c in candidates),
        key=lambda c: (_factor_score(c), abs(_ic_for_direction(c)), int(c.sign_agree or 0)),
        reverse=True,
    )

    for cand in sorted_candidates:
        if len(selected) >= int(n):
            break
        family = cand.primary_family or mining.primary_family(cand.expression)
        if family_cap > 0 and family_counts.get(family, 0) >= int(family_cap):
            rejected.append({"expression": cand.expression, "reason": "family_cap", "primary_family": family})
            continue
        max_corr = 0.0
        collision = ""
        for kept in selected:
            corr = _rank_corr_from_cache(cand.expression, kept.expression, rank_cache)
            if corr > max_corr:
                max_corr = corr
                collision = kept.expression
        if max_corr >= float(corr_gate):
            rejected.append({
                "expression": cand.expression,
                "reason": "corr_gate",
                "max_corr_to_kept": float(max_corr),
                "collision_expression": collision,
            })
            continue
        cand.max_corr_to_kept = float(max_corr)
        selected.append(cand)
        family_counts[family] = family_counts.get(family, 0) + 1

    return selected, {
        "family_distribution": dict(family_counts),
        "rejected": rejected[:200],
        "rank_cache_size": len(rank_cache),
    }


def select_factor_records(
    candidates: Sequence[mining.CandidateRecord],
    *,
    config: Optional[SelectionConfig] = None,
    rank_cache: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[List[SelectedFactor], Dict[str, Any]]:
    """Select, orient, and weight factors for the rank ensemble."""
    cfg = config or SelectionConfig()
    strict_pool = [
        c for c in candidates
        if _passes_factor_gates(
            c,
            abs_ic=cfg.strict_abs_ic,
            residual_ratio=cfg.min_residual_ratio,
            sign_agree=cfg.min_sign_agree,
        )
    ]
    strict_selected, strict_report = _greedy_select(
        strict_pool,
        n=cfg.n,
        corr_gate=cfg.strict_corr_gate,
        family_cap=cfg.family_cap,
        rank_cache=rank_cache,
    )
    use_fallback = len(strict_selected) < min(int(cfg.min_before_fallback), int(cfg.n))

    selection_mode = "strict"
    selected = strict_selected
    report = {
        "mode": selection_mode,
        "strict_pool": len(strict_pool),
        "strict_selected": len(strict_selected),
        "strict": strict_report,
    }
    if use_fallback:
        fallback_pool = [
            c for c in candidates
            if _passes_factor_gates(
                c,
                abs_ic=cfg.fallback_abs_ic,
                residual_ratio=cfg.min_residual_ratio,
                sign_agree=cfg.min_sign_agree,
            )
        ]
        fallback_selected, fallback_report = _greedy_select(
            fallback_pool,
            n=cfg.n,
            corr_gate=cfg.fallback_corr_gate,
            family_cap=cfg.family_cap,
            rank_cache=rank_cache,
        )
        selected = fallback_selected
        selection_mode = "fallback_relaxed"
        report.update({
            "mode": selection_mode,
            "fallback_pool": len(fallback_pool),
            "fallback_selected": len(fallback_selected),
            "fallback": fallback_report,
        })

    raw_scores = np.asarray([_factor_score(c) for c in selected], dtype=np.float64)
    if raw_scores.size == 0:
        weights = np.asarray([], dtype=np.float64)
    elif float(np.nansum(raw_scores)) > 0:
        weights = raw_scores / float(np.nansum(raw_scores))
    else:
        weights = np.full(raw_scores.shape, 1.0 / float(len(raw_scores)))

    selected_factors: List[SelectedFactor] = []
    for i, (cand, weight) in enumerate(zip(selected, weights)):
        selected_factors.append(
            SelectedFactor(
                name=f"rp_f{i + 1:03d}",
                expression=cand.expression,
                direction=factor_direction(cand),
                weight=float(weight),
                ensemble_score=float(_factor_score(cand)),
                neutralized_ic=_safe_float(getattr(cand, "neutralized_ic", 0.0)),
                oos_ic=_safe_float(getattr(cand, "oos_ic", 0.0)),
                residual_ic_ratio=_residual_ratio(cand),
                sign_agree=int(getattr(cand, "sign_agree", 0) or 0),
                primary_family=cand.primary_family or mining.primary_family(cand.expression),
                max_corr_to_kept=float(getattr(cand, "max_corr_to_kept", 0.0) or 0.0),
                origin=str(getattr(cand, "origin", "") or ""),
                selection_mode=selection_mode,
            )
        )

    report.update({
        "requested_n": int(cfg.n),
        "selected_n": len(selected_factors),
        "corr_gate": cfg.fallback_corr_gate if use_fallback else cfg.strict_corr_gate,
        "family_cap": int(cfg.family_cap),
        "selected": [asdict(f) for f in selected_factors],
    })
    return selected_factors, report


def _mining_config_from_tag(tag: str) -> mining.MiningConfig:
    run_cfg = mining.load_state_config(tag)
    cfg_kwargs = {f.name: run_cfg[f.name] for f in fields(mining.MiningConfig) if f.name in run_cfg}
    cfg = mining.MiningConfig(**cfg_kwargs) if cfg_kwargs else mining.MiningConfig()
    if not getattr(cfg, "cache_dir", None):
        cfg.cache_dir = str(DEFAULT_CACHE_DIR)
    return cfg


def _mining_config_from_candidate_state(candidate_state: Optional[str | Path], *, tag: str) -> mining.MiningConfig:
    if not candidate_state:
        return _mining_config_from_tag(tag)
    path = repo_paths.resolve_repo_path(candidate_state)
    if not path.exists():
        return _mining_config_from_tag(tag)
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return _mining_config_from_tag(tag)
    run_cfg = payload.get("config") if isinstance(payload, Mapping) else {}
    run_cfg = mining.current_config_keys(run_cfg) if isinstance(run_cfg, Mapping) else {}
    cfg_kwargs = {f.name: run_cfg[f.name] for f in fields(mining.MiningConfig) if isinstance(run_cfg, Mapping) and f.name in run_cfg}
    cfg = mining.MiningConfig(**cfg_kwargs) if cfg_kwargs else _mining_config_from_tag(tag)
    if not getattr(cfg, "cache_dir", None):
        cfg.cache_dir = str(DEFAULT_CACHE_DIR)
    return cfg


def _candidate_state_manifest(candidate_state: Optional[str | Path]) -> dict[str, Any]:
    if not candidate_state:
        return {}
    path = repo_paths.resolve_repo_path(candidate_state)
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}
    if not isinstance(payload, Mapping):
        return {}
    manifest = {
        "timeframe": payload.get("timeframe"),
        "evaluation_lane": payload.get("evaluation_lane") or payload.get("lane"),
        "data_venue": payload.get("data_venue"),
        "label_horizons": payload.get("label_horizons"),
        "pairs": payload.get("pairs"),
    }
    if isinstance(payload.get("intraday"), Mapping):
        intraday = payload["intraday"]
        for key in ("timeframe", "evaluation_lane", "data_venue", "label_horizons", "pairs"):
            manifest[key] = manifest.get(key) or intraday.get(key)
    if isinstance(payload.get("config"), Mapping):
        cfg = payload["config"]
        for key in ("timeframe", "evaluation_lane", "data_venue", "label_horizons", "pairs"):
            manifest[key] = manifest.get(key) or cfg.get(key)
    return {k: v for k, v in manifest.items() if v not in (None, "", [])}


def _resolve_rank_pair_universe(
    *,
    tag: str,
    candidate_state: Optional[str | Path],
    timeframe: str,
    feature_venue: str,
    pairs: Optional[Sequence[str] | str] = None,
) -> tuple[list[str], dict[str, Any]]:
    mine_cfg = _mining_config_from_candidate_state(candidate_state, tag=tag)
    requested: Optional[Sequence[str] | str] = pairs
    source = "argument"
    if requested in (None, ""):
        requested = getattr(mine_cfg, "pairs", None) or "default"
        source = "mining_config"
    if isinstance(requested, str) and requested.strip().lower() == "all":
        requested = "auto"
    cfg_venue = str(getattr(mine_cfg, "data_venue", "") or "").strip().lower()
    data_dir = getattr(mine_cfg, "data_dir", None) if cfg_venue == str(feature_venue).strip().lower() else None
    data_root, pair_list, _ = mining._resolve_mining_data(  # noqa: SLF001
        data_venue=feature_venue,
        data_dir=data_dir,
        timeframe=timeframe,
        pairs=requested,
    )
    if not pair_list:
        pair_list = list(DEFAULT_PAIRS)
    return pair_list, {
        "source": source,
        "requested": requested,
        "count": len(pair_list),
        "pairs": pair_list,
        "timeframe": timeframe,
        "data_venue": feature_venue,
        "data_root": str(data_root),
    }


def build_rank_cache_for_selection(
    tag: str,
    candidates: Sequence[mining.CandidateRecord],
    *,
    config: Optional[SelectionConfig] = None,
    candidate_state: Optional[str | Path] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Recompute OOS rank series for correlation-gated factor selection."""
    cfg = config or SelectionConfig()
    loose_pool = [
        c for c in candidates
        if _passes_factor_gates(
            c,
            abs_ic=cfg.fallback_abs_ic,
            residual_ratio=cfg.min_residual_ratio,
            sign_agree=cfg.min_sign_agree,
        )
    ]
    mine_cfg = _mining_config_from_candidate_state(candidate_state, tag=tag)
    rank_cache: Dict[str, np.ndarray] = {}
    errors: List[Dict[str, str]] = []
    try:
        big, _ = mining.build_big(
            timeframe=mine_cfg.timeframe,
            label_bars=int(getattr(mine_cfg, "label_period", mining.DEFAULT_LABEL_PERIOD) or mining.DEFAULT_LABEL_PERIOD),
            label_mode=mine_cfg.label_mode,
            pair_reference=mine_cfg.pair_reference,
            data_dir=mine_cfg.data_dir,
            data_venue=getattr(mine_cfg, "data_venue", "kucoin"),
            pairs=mine_cfg.pairs,
            cache_dir=mine_cfg.cache_dir,
            no_cache=mine_cfg.no_cache,
        )
        for cand in loose_pool:
            metrics = mining.eval_ic(big, cand.expression, mine_cfg, return_oos_series=True)
            if metrics.get("status") == "ok" and "oos_series" in metrics:
                ranks = mining._series_to_ranks(np.asarray(metrics["oos_series"], dtype=np.float64))  # noqa: SLF001
                if ranks is not None:
                    rank_cache[cand.expression] = ranks
                    continue
            errors.append({"expression": cand.expression, "status": str(metrics.get("status")), "error": str(metrics.get("error", ""))})
    except Exception as exc:  # noqa: BLE001
        errors.append({"expression": "*", "status": "rank_cache_failed", "error": str(exc)[:240]})
    return rank_cache, {"loose_pool": len(loose_pool), "ranked": len(rank_cache), "errors": errors[:100]}

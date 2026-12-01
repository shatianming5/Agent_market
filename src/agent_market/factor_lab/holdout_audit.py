"""Stage 1 leakage guard and Stage 4 frozen REAL_TEST3 audit for the agentic factor workflow.

* ``check_windows`` / ``pre_holdout_panel``: everything an agent can see ends
  before ``real_test3[0] - embargo_bars`` and forward labels that would look
  past that cut are masked (so the label horizon cannot leak either).
* ``audit_factors``: pass/fail audit of the frozen selection as a whole, evaluated
  only on rows in ``[real_test3[0], real_test3[1])`` (pre-holdout history is only warm-up).
* ``run_portfolio_gate``: mandatory, fail-closed rank-backtest and/or
  mine-lean-gate on the same frozen window.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd

from . import fitness as F
from . import mine_lean_gate, mining, rank_portfolio, validation
from .mining_state import CandidateRecord, MiningConfig
from .purification import residual_exposure_r2
from .timeframes import timeframe_minutes

LABEL_COLUMNS = ("__fwd_ret__", "__fwd_raw__", "__fwd_ref__")
AUTOCORR_LAGS = (1, 3, 6, 12, 24)
STATUS_PASSED = "passed"
STATUS_FAILED = "failed"
RANDOM_BASELINE_N = 20  # random expressions behind the holdout IC-lift baseline


def _ts(value: str) -> pd.Timestamp:
    return pd.Timestamp(value, tz="UTC")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def check_windows(cfg: MiningConfig) -> None:
    """Raise ValueError when any search window reaches into REAL_TEST3."""
    rt0 = _ts(cfg.real_test3[0])
    if _ts(cfg.real_test3[1]) <= rt0:
        raise ValueError(f"real_test3 start must be before end: {cfg.real_test3}")
    windows = [("train3", cfg.train3), ("val3", cfg.val3)]
    windows += [(f"val_windows[{i}]", w) for i, w in enumerate(cfg.val_windows)]
    for name, (_, end) in windows:
        if _ts(end) > rt0:
            raise ValueError(
                f"{name} ends at {end}, after real_test3 start {cfg.real_test3[0]}: "
                "search windows must not overlap the frozen holdout"
            )


def pre_holdout_cut(cfg: MiningConfig) -> pd.Timestamp:
    embargo = pd.Timedelta(minutes=timeframe_minutes(cfg.timeframe) * int(cfg.embargo_bars or 0))
    return _ts(cfg.real_test3[0]) - embargo


def pre_holdout_panel(big: pd.DataFrame, cfg: MiningConfig) -> pd.DataFrame:
    """Rows strictly before the pre-holdout cut, with labels masked where the horizon crosses it."""
    return _cut_panel(big, pre_holdout_cut(cfg), int(cfg.label_period))


def _cut_panel(big: pd.DataFrame, cut: pd.Timestamp, label_period: int) -> pd.DataFrame:
    """Rows strictly before ``cut``; labels whose ``t + label_period`` is NaT or >= cut become NaN."""
    # big is sorted by (__pair__, date) like build_big's own label shift.
    fwd_date = big.groupby("__pair__", sort=False)["date"].shift(-label_period)
    leaks = fwd_date.isna() | (fwd_date >= cut)
    keep = big["date"] < cut
    out = big.loc[keep].copy()
    for col in LABEL_COLUMNS:
        if col in out.columns:
            out.loc[leaks.loc[keep], col] = np.nan
    out.attrs = {}
    return out.reset_index(drop=True)


def _long_short(hold: pd.DataFrame, factor: pd.Series, direction: float) -> Dict[str, float]:
    df = pd.DataFrame({"date": hold["date"], "f": factor * direction, "y": hold["__fwd_ret__"]}).dropna()
    if df.empty:
        return {"long_short_mean": 0.0, "long_short_ir": 0.0, "long_short_periods": 0}
    grp = df.groupby("date")["f"]
    rank = grp.rank(method="first")
    n = grp.transform("count")
    k = np.floor(n * 0.2).clip(lower=1)
    df = df.loc[n >= 5]
    rank, n, k = rank.loc[df.index], n.loc[df.index], k.loc[df.index]
    top = df.loc[rank > n - k].groupby("date")["y"].mean()
    bottom = df.loc[rank <= k].groupby("date")["y"].mean()
    spread = (top - bottom).dropna()
    if spread.empty:
        return {"long_short_mean": 0.0, "long_short_ir": 0.0, "long_short_periods": 0}
    std = float(spread.std(ddof=0))
    return {
        "long_short_mean": float(spread.mean()),
        "long_short_ir": float(spread.mean() / std) if std > 1e-12 else 0.0,
        "long_short_periods": int(len(spread)),
    }


def _per_pair_mean(hold: pd.DataFrame, factor: pd.Series, fn) -> float:
    vals = [fn(factor.loc[idx]) for _, idx in hold.groupby("__pair__", sort=False).groups.items()]
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else 0.0


def audit_factors(
    big: pd.DataFrame,
    candidates: Sequence[CandidateRecord],
    cfg: MiningConfig,
    *,
    out_dir: Path,
    base_feats: Sequence[str],
) -> Dict[str, Any]:
    """REAL_TEST3 audit of the frozen selection; sets ``holdout_ic`` on each candidate.

    The selection passes or fails as a whole (pass rate >= ``holdout_min_pass_rate``); no
    member is dropped or reordered on REAL_TEST3 results.
    """
    rt0, rt1 = _ts(cfg.real_test3[0]), _ts(cfg.real_test3[1])
    big = _cut_panel(big, rt1, int(cfg.label_period))  # nothing at or after real_test3[1], prices or labels
    exprs = [{"name": f"f{i + 1:03d}", "expression": c.expression} for i, c in enumerate(candidates)]
    val = validation.validate_panel(
        big, exprs, real_test3=cfg.real_test3, label_col="__fwd_ret__",
        base_feats=base_feats, n_random=max(RANDOM_BASELINE_N, len(exprs)),
    )
    _write_json(out_dir / "holdout_validation.json", val)
    random_ic = float(val.get("random_mean_ic") or 0.0)
    # No random expression gave a usable IC: there is nothing to beat, so the lift is 0 and the check fails.
    has_baseline = int(val.get("n_random_valid") or 0) > 0 and random_ic > 0.0
    mask = (big["date"] >= rt0) & (big["date"] < rt1)
    hold = big.loc[mask]
    factor_rows: List[Dict[str, Any]] = []
    exposure_rows: List[Dict[str, Any]] = []
    for cand, row in zip(candidates, exprs):
        versions = mining.factor_versions(big, cand.expression, cfg)
        raw = versions["raw"].loc[mask]
        direction = float(np.sign(cand.raw_ic or cand.oos_ic) or 1.0)
        per = val["per_factor"].get(row["name"], {})
        holdout_ic = float(per.get("full", float("nan")))
        holdout_ic = holdout_ic if np.isfinite(holdout_ic) else 0.0
        cand.holdout_ic = holdout_ic
        exposure_r2 = residual_exposure_r2(hold, versions["clean"].loc[mask], versions["neutralized"].loc[mask])
        report = {
            "name": row["name"],
            "expression": cand.expression,
            "direction": direction,
            "holdout_ic": holdout_ic,
            "slice_ic": {k: v for k, v in per.items() if k not in {"full", "stable"}},
            "random_mean_ic": random_ic,
            "ic_lift_vs_random": abs(holdout_ic) / (random_ic + 1e-9) if has_baseline else 0.0,
            **_long_short(hold, raw, direction),
            "turnover": _per_pair_mean(hold, raw, lambda s: F.turnover(s.to_numpy(dtype=float), skip_first=0)),
            **{f"autocorr_lag_{lag}": _per_pair_mean(hold, raw, lambda s, lag=lag: s.autocorr(lag)) for lag in AUTOCORR_LAGS},
            "exposure_r2": exposure_r2,
        }
        checks = {
            "sign_stable_3_slices": bool(per.get("stable")),
            "sign_matches_validation": np.sign(holdout_ic) == direction,
            "random_lift": has_baseline and report["ic_lift_vs_random"] >= float(cfg.holdout_min_lift),
            "long_short_positive": report["long_short_mean"] > 0.0,
            "exposure_r2": exposure_r2 <= float(cfg.pure_residual_exposure_r2_gate),
        }
        report["checks"] = {k: bool(v) for k, v in checks.items()}
        report["failed_checks"] = [k for k, ok in checks.items() if not ok]
        report["passes"] = not report["failed_checks"]
        factor_rows.append(report)
        exposure_rows.append({
            "name": row["name"],
            "expression": cand.expression,
            "holdout_exposure_r2": exposure_r2,
            "validation_exposure_r2": cand.exposure_r2,
            "validation_max_exposure_corr": cand.max_exposure_corr,
            "exposure_count": cand.exposure_count,
        })
    n_passed = sum(r["passes"] for r in factor_rows)
    pass_rate = n_passed / len(candidates) if candidates else 0.0
    summary = {
        "window": list(cfg.real_test3),
        "evaluated_rows": int(mask.sum()),
        "thresholds": {
            "min_random_lift": float(cfg.holdout_min_lift),
            "max_exposure_r2": float(cfg.pure_residual_exposure_r2_gate),
            "min_pass_rate": float(cfg.holdout_min_pass_rate),
        },
        "n_candidates": len(candidates),
        "n_passed": n_passed,
        "pass_rate": pass_rate,
        "status": STATUS_PASSED if candidates and pass_rate >= float(cfg.holdout_min_pass_rate) else STATUS_FAILED,
        "factors": factor_rows,
    }
    _write_json(out_dir / "holdout_factor_report.json", summary)
    _write_json(out_dir / "holdout_exposure_report.json", {"window": list(cfg.real_test3), "factors": exposure_rows})
    return summary


def _rank_gate(cfg: MiningConfig, *, tag: str, candidate_state: Path, pairs: Sequence[str]) -> Dict[str, Any]:
    thresholds = {
        "min_final_equity": float(cfg.lean_gate_min_final_equity),
        "max_drawdown_pct": float(cfg.lean_gate_max_drawdown_pct),
        "min_trades": int(cfg.lean_gate_min_trades),
    }
    try:
        result = rank_portfolio.rank_backtest(
            tag=f"{tag}_holdout_rank",
            venue=mining._effective_lean_gate_venue(cfg),  # noqa: SLF001
            timeframe=cfg.timeframe,
            data_venue=mining._effective_lean_gate_data_venue(cfg),  # noqa: SLF001
            pairs=list(pairs),
            n=int(cfg.export_n),
            start=cfg.real_test3[0],
            end=cfg.real_test3[1],
            candidate_state=candidate_state,
            **mining._lean_gate_rank_kwargs(cfg),  # noqa: SLF001
        )
    except Exception as exc:  # noqa: BLE001 - any backtest error fails the gate closed
        return {"status": STATUS_FAILED, "reason": f"rank backtest failed: {exc}", "violations": [str(exc)[:300]],
                "thresholds": thresholds}
    violations = []
    if float(result.get("end_equity", 0.0)) <= thresholds["min_final_equity"]:
        violations.append(f"end_equity={result.get('end_equity')} <= {thresholds['min_final_equity']}")
    if float(result.get("max_drawdown_pct", 1e9)) > thresholds["max_drawdown_pct"]:
        violations.append(f"max_drawdown_pct={result.get('max_drawdown_pct')} > {thresholds['max_drawdown_pct']}")
    if int(result.get("trades", 0)) < thresholds["min_trades"]:
        violations.append(f"trades={result.get('trades')} < {thresholds['min_trades']}")
    return {
        "status": STATUS_FAILED if violations else STATUS_PASSED,
        "reason": "; ".join(violations) or "rank backtest gate passed",
        "violations": violations,
        "thresholds": thresholds,
        "result": result,
    }


def _lean_gate(cfg: MiningConfig, *, tag: str, candidate_state: Path, pairs: Sequence[str], out_dir: Path) -> Dict[str, Any]:
    lean_bin = str(cfg.lean_gate_bin or "lean")
    if not (shutil.which(lean_bin) or Path(lean_bin).expanduser().exists()):
        return {"status": STATUS_FAILED, "reason": f"LEAN binary not found: {lean_bin}",
                "violations": [f"LEAN binary not found: {lean_bin}"]}
    result = mine_lean_gate.run_mine_lean_gate(
        tag=tag,
        n=int(cfg.export_n),
        candidate_state=candidate_state,
        run_id="holdout",
        output=out_dir / "lean_gate",
        rank_tag=f"{tag}_holdout_lean",
        venue=mining._effective_lean_gate_venue(cfg),  # noqa: SLF001
        timeframe=cfg.timeframe,
        data_venue=mining._effective_lean_gate_data_venue(cfg),  # noqa: SLF001
        pairs=list(pairs),
        start=cfg.real_test3[0],
        end=cfg.real_test3[1],
        lean_bin=lean_bin,
        lean_timeout=int(cfg.lean_gate_timeout) if int(cfg.lean_gate_timeout or 0) > 0 else None,
        lean_data_root=str(cfg.lean_gate_data_root or "") or None,
        lean_required_status=str(cfg.lean_gate_required_status or "ok"),
        min_final_equity=float(cfg.lean_gate_min_final_equity),
        max_drawdown_pct=float(cfg.lean_gate_max_drawdown_pct),
        min_trades=int(cfg.lean_gate_min_trades),
        force=True,
        rank_kwargs=mining._lean_gate_rank_kwargs(cfg),  # noqa: SLF001
    )
    return {
        "status": STATUS_PASSED if result.get("status") == mine_lean_gate.STATUS_PASSED else STATUS_FAILED,
        "reason": str(result.get("reason") or ""),
        "violations": list(result.get("violations") or []),
        "summary": str(out_dir / "lean_gate" / "mine_lean_gate.json"),
    }


def run_portfolio_gate(
    cfg: MiningConfig,
    *,
    tag: str,
    candidate_state: Path,
    pairs: Sequence[str],
    out_dir: Path,
) -> Dict[str, Any]:
    """Run the mandatory portfolio gate(s) on REAL_TEST3 and write portfolio_gate.json."""
    mode = str(cfg.portfolio_gate or "both")
    if mode not in {"both", "rank", "lean"}:
        raise ValueError(f"portfolio_gate must be both, rank or lean, got {mode!r}")
    gates: Dict[str, Mapping[str, Any]] = {}
    if mode in {"rank", "both"}:
        gates["rank"] = _rank_gate(cfg, tag=tag, candidate_state=candidate_state, pairs=pairs)
    if mode in {"lean", "both"}:
        gates["lean"] = _lean_gate(cfg, tag=tag, candidate_state=candidate_state, pairs=pairs, out_dir=out_dir)
    failed = [name for name, gate in gates.items() if gate.get("status") != STATUS_PASSED]
    payload = {
        "mode": mode,
        "window": list(cfg.real_test3),
        "candidate_state": str(candidate_state),
        "status": STATUS_FAILED if failed else STATUS_PASSED,
        "failed_gates": failed,
        "gates": gates,
    }
    _write_json(out_dir / "portfolio_gate.json", payload)
    return payload

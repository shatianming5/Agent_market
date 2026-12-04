"""Stage 1 leakage guard and Stage 4 frozen REAL_TEST3 audit for the agentic factor workflow.

* ``check_windows`` / ``pre_holdout_panel``: everything an agent can see ends
  before ``real_test3[0] - embargo_bars`` and forward labels that would look
  past that cut are masked (so the label horizon cannot leak either).
* ``audit_factors``: pass/fail audit of the frozen selection as a whole, evaluated
  only on rows in ``[real_test3[0], real_test3[1])`` (pre-holdout history is only warm-up).
* ``run_portfolio_gate``: mandatory, fail-closed FMZ backtest of the frozen
  selection's target weights on the same window (``fmz_gate``).
"""
from __future__ import annotations

import contextvars
import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd

from agent_market import paths as repo_paths

from . import fitness as F
from . import fmz_gate, mining, paths, validation
from .cache import stable_hash
from .mining_state import CandidateRecord, MiningConfig
from .purification import residual_exposure_r2
from .timeframes import timeframe_minutes

LABEL_COLUMNS = ("__fwd_ret__", "__fwd_raw__", "__fwd_ref__")
AUTOCORR_LAGS = (1, 3, 6, 12, 24)
STATUS_PASSED = "passed"
STATUS_FAILED = "failed"
RANDOM_BASELINE_N = 20  # random expressions behind the holdout IC-lift baseline


def _ts(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


_SUPPRESS_LOOK_DEPTH: contextvars.ContextVar[int] = contextvars.ContextVar("holdout_audit_suppress_look", default=0)


@contextmanager
def _suppress_sub_looks():
    token = _SUPPRESS_LOOK_DEPTH.set(_SUPPRESS_LOOK_DEPTH.get() + 1)
    try:
        yield
    finally:
        _SUPPRESS_LOOK_DEPTH.reset(token)


def _should_record_look() -> bool:
    return _SUPPRESS_LOOK_DEPTH.get() == 0


def resolve_window_role(window_start: Any, window_end: Any, requested_role: str = "window") -> str:
    role = str(requested_role or "window").strip().lower() or "window"
    ws = _ts(window_start)
    we = _ts(window_end)
    s0 = _ts(paths.SEALED_REAL_TEST3[0])
    s1 = _ts(paths.SEALED_REAL_TEST3[1])
    if ws < s1 and we > s0:
        return "real_test3"
    return role


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def record_window_look(
    tag: str,
    window_start: Any,
    window_end: Any,
    *,
    source: str,
    fingerprint_payload: Mapping[str, Any] | None = None,
    window_role: str = "window",
    top_level: bool = True,
) -> Dict[str, Any]:
    """Append a structured window-look record to ``artifacts_root()/factor_lab/holdout_looks.jsonl``."""
    ws = _ts(window_start)
    we = _ts(window_end)
    if we <= ws:
        raise ValueError(f"window_start must be before window_end: ({window_start!r}, {window_end!r})")
    ws_iso = ws.isoformat()
    we_iso = we.isoformat()
    role = resolve_window_role(ws, we, requested_role=window_role)
    payload = (
        dict(fingerprint_payload)
        if fingerprint_payload is not None
        else {"tag": str(tag), "source": str(source), "window": [ws_iso, we_iso], "window_role": role}
    )
    fp = stable_hash(payload)
    path = repo_paths.artifacts_root() / "factor_lab" / "holdout_looks.jsonl"
    row: Dict[str, Any] = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tag": str(tag),
        "source": str(source),
        "window_start": ws_iso,
        "window_end": we_iso,
        "window": [ws_iso, we_iso],
        "window_role": role,
        "top_level": bool(top_level),
        "fingerprint": fp,
    }
    if role == "real_test3":
        row["real_test3"] = [ws_iso, we_iso]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, default=str) + "\n")

    def _row_window(rec: Mapping[str, Any]) -> List[Any]:
        return list(rec.get("window") or rec.get("real_test3") or [rec.get("window_start"), rec.get("window_end")])

    def _row_role(rec: Mapping[str, Any]) -> str:
        if "window_role" in rec:
            return str(rec.get("window_role") or "window").strip().lower()
        return "real_test3" if "real_test3" in rec else "window"

    seen = [
        r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())
        if r.get("top_level", True) is True
        and _row_role(r) == role
        and _row_window(r) == [ws_iso, we_iso]
    ]
    return {
        "look": len({(tuple(_row_window(r)), r["fingerprint"]) for r in seen}),
        "rows": len(seen),
        "fingerprint": fp,
        "ledger": str(path),
        "window_start": ws_iso,
        "window_end": we_iso,
        "window_role": role,
        "top_level": bool(top_level),
        "source": str(source),
    }


def check_windows(cfg: MiningConfig) -> None:
    """Raise ValueError when any search window reaches into REAL_TEST3."""
    if (
        not isinstance(cfg.real_test3, (tuple, list))
        or len(cfg.real_test3) != 2
        or not cfg.real_test3[0]
        or not cfg.real_test3[1]
    ):
        raise ValueError(f"real_test3 must be a non-empty (start, end) tuple, got {cfg.real_test3!r}")
    rt0 = _ts(cfg.real_test3[0])
    rt1 = _ts(cfg.real_test3[1])
    if pd.isna(rt0) or pd.isna(rt1) or rt1 <= rt0:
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


def search_cut(cfg: MiningConfig) -> pd.Timestamp:
    """Where the agent's search data ends: ``val3[0]`` minus the embargo. VAL3 is scored once, after the search."""
    embargo = pd.Timedelta(minutes=timeframe_minutes(cfg.timeframe) * int(cfg.embargo_bars or 0))
    return _ts(cfg.val3[0]) - embargo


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


def freeze_directions(candidates: Sequence[CandidateRecord]) -> None:
    """Fix each selected factor's direction before anything prices it: the sign of the raw expression's
    validation IC, since the raw expression is the series the audit, the ledger, the gate and live all use."""
    for cand in candidates:
        cand.frozen_direction = float(np.sign(cand.raw_ic or cand.oos_ic) or 1.0)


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
    if _should_record_look():
        record_window_look(
            "audit_factors",
            cfg.real_test3[0],
            cfg.real_test3[1],
            source="holdout_audit.audit_factors",
            fingerprint_payload={"window": list(cfg.real_test3), "expressions": [c.expression for c in candidates]},
            window_role="real_test3",
            top_level=True,
        )
    big = _cut_panel(big, rt1, int(cfg.label_period))  # nothing at or after real_test3[1], prices or labels
    exprs = [{"name": f"f{i + 1:03d}", "expression": c.expression} for i, c in enumerate(candidates)]
    with _suppress_sub_looks():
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


def run_portfolio_gate(
    cfg: MiningConfig,
    panel: pd.DataFrame,
    selected: Sequence[CandidateRecord],
    *,
    candidate_state: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    """Run the mandatory FMZ portfolio gate on REAL_TEST3 and write portfolio_gate.json."""
    gates = {
        "fmz": fmz_gate.run_gate(
            cfg,
            panel,
            selected,
            out_dir=out_dir,
            window_start=cfg.real_test3[0],
            window_end=cfg.real_test3[1],
            window_role="real_test3",
        )
    }
    failed = [name for name, gate in gates.items() if gate.get("status") != STATUS_PASSED]
    payload = {
        "mode": "fmz",
        "window": list(cfg.real_test3),
        "candidate_state": str(candidate_state),
        "status": STATUS_FAILED if failed else STATUS_PASSED,
        "failed_gates": failed,
        "gates": gates,
    }
    _write_json(out_dir / "portfolio_gate.json", payload)
    return payload

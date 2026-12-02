"""Deterministic pre-holdout factor probe for external mining agents.

Usage (from inside an agent loop directory)::

    python -m agent_market.factor_lab.agent_probe --context context/prepare.json \
        --expr "ts_z(feature_a, 48) - ts_z(feature_b, 48)" [--expr ...] [--candidates-file candidates.json]

The probe only reads the pre-truncated panel the prepare stage wrote for the run
the context file belongs to (``run_panel_path``); the agent can write the context
file, so a ``panel_path`` in it that points anywhere else is refused. That panel
ends before ``real_test3[0]`` minus the embargo and its forward labels are masked
wherever they would look past the cut, so REAL_TEST3 cannot leak into agent
search. The command line goes one step further (``search_view``): it scores on
TRAIN3 only, the last third of TRAIN3 standing in for VAL3, so no VAL3 bar or
label reaches the agent. The workflow re-runs this same code in-process on the
same view during search, and once on the locked TRAIN3 + VAL3/val_windows
composite after the last loop (the one selection look); an agent's own claims
about metrics are never trusted. The window dates come from the run's
``workflow/prepare.json``, which is outside the agent's loop directory.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from agent_market.factor_memory import _repair_recipe_from_failure_reasons

from . import mining, tensor_factor
from .cache import panel_fingerprint
from .holdout_audit import _cut_panel, search_cut
from .timeframes import timeframe_minutes
from .mining_state import MiningConfig, current_config_keys

PROBE_VERSION = "factor-agent-probe-v1"
# Compact per-variant table printed by --tensor-file (the full rows stay available in-process).
TENSOR_TABLE_KEYS = ("name", "passes", "rejection_reasons", "val_ic", "train_ic", "neutralized_ic", "exposure_r2",
                     "sign_agree", "turnover", "active_frac", "max_corr_to_pool", "collision_expression", "detail")
_TUPLE_FIELDS = {"train", "oos", "train3", "val3", "real_test3", "label_horizons"}
# Probe reasons -> factor_memory repair-recipe vocabulary.
_MEMORY_REASON = {
    "low_feature_coverage": "nan_ratio",
    "duplicate_corr": "corr_to_library",
    "nonpositive_fitness": "turnover",
}
_EXPOSURE_HINTS = {
    "high_exposure_r2": (
        "Exposure model explains most of this factor (exposure_r2={exposure_r2:.2f}, "
        "max_exposure_corr={max_exposure_corr:.2f}); residualize against market/volatility/"
        "momentum (ret_24, ret_72, relative_strength_24) or use a driver outside the exposure set."
    ),
    "low_residual_ratio": (
        "Only {residual_ic_ratio:.2f} of the clean IC survives neutralization; the signal is mostly "
        "exposure beta. Replace the dominant price-momentum/volatility term with an orthogonal driver."
    ),
    "ic_sign_flip": (
        "raw_ic={raw_ic:+.4f} and neutralized_ic={neutralized_ic:+.4f} have opposite signs: the raw series is what "
        "gets traded, and it points the other way from its exposure-neutralized residual. Negating the expression "
        "flips both and fixes nothing. Drop or residualize the exposure-driven term (market/volatility/momentum) "
        "so that the raw series itself carries the residual's sign."
    ),
    "low_train_ic": (
        "train_ic={train_ic:+.4f} on the first two-thirds of TRAIN3 is too weak: an edge that shows up only in the "
        "validation third is noise; find a driver that holds over the whole search period."
    ),
    "train_oos_sign_flip": (
        "train_ic={train_ic:+.4f} and oos_ic={oos_ic:+.4f} point opposite ways: the edge reversed between the train "
        "and validation windows, so neither sign can be traded; negating the expression fixes nothing."
    ),
}
# |train_ic| must reach this share of ic_gate (0.015 at the default 0.025).
TRAIN_IC_GATE_RATIO = 0.6
# A candidate with a strong raw or residual signal that failed only these gates is worth one repair attempt.
NEAR_MISS_REASONS = frozenset({"high_exposure_r2", "low_residual_ratio", "nonpositive_fitness", "ic_sign_flip"})


def _finite(value: Any, default: float = 0.0) -> float:
    v = default if value is None else float(value)
    return v if np.isfinite(v) else default


def ic_sign_flip(raw_ic: float, neutralized_ic: float) -> bool:
    """Both search-period ICs are non-zero and point opposite ways: the measured edge sits in the neutralized
    residual, against the raw series that is traded, so the factor has no well-defined trade direction."""
    return bool(np.isfinite(raw_ic) and np.isfinite(neutralized_ic) and np.sign(raw_ic) * np.sign(neutralized_ic) < 0)


def config_from_dict(raw: Mapping[str, Any]) -> MiningConfig:
    allowed = {f.name for f in fields(MiningConfig)}
    kwargs: Dict[str, Any] = {}
    for key, value in current_config_keys(raw).items():
        if key not in allowed:
            continue
        if key in _TUPLE_FIELDS and isinstance(value, list):
            value = tuple(value)
        elif key == "val_windows" and isinstance(value, list):
            value = tuple(tuple(w) for w in value)
        kwargs[key] = value
    return MiningConfig(**kwargs)


def run_panel_path(root: Path) -> Path:
    """Where the prepare stage writes the pre-holdout panel of the run rooted at ``root``."""
    return Path(root) / "workflow" / "pre_holdout_panel.feather"


def search_view(panel: pd.DataFrame, cfg: MiningConfig) -> tuple[pd.DataFrame, MiningConfig]:
    """What the agent's command-line probe scores on: rows before ``val3[0]`` minus the embargo, labels masked at
    that cut, and the last third of TRAIN3 (after a label_period + embargo purge) as the validation window(s).

    Pre-holdout walk-forward (scripts/experiments/exp3_preholdout_splits.py): letting search read the validation
    window picked factors that won there and lost out of sample; search on train, select once, did not.
    """
    bar = pd.Timedelta(minutes=timeframe_minutes(cfg.timeframe))
    embargo = int(cfg.embargo_bars or 0)
    cut = search_cut(cfg)
    t0 = pd.Timestamp(cfg.train3[0], tz="UTC")
    split = (t0 + (cut - t0) * 2 / 3).floor(bar)
    edges = pd.date_range(split + bar * (int(cfg.label_period) + embargo), cut, periods=max(1, len(cfg.val_windows)) + 1)
    fmt = lambda ts: ts.strftime("%Y-%m-%d %H:%M")  # noqa: E731
    windows = tuple((fmt(a), fmt(b)) for a, b in zip(edges[:-1], edges[1:]))
    view = replace(cfg, train3=(cfg.train3[0], fmt(split)), val3=(windows[0][0], fmt(cut)), val_windows=windows)
    return _cut_panel(panel.sort_values(["__pair__", "date"], kind="stable"), cut, int(cfg.label_period)), view


def load_panel(path: str | Path) -> pd.DataFrame:
    panel = pd.read_feather(path)
    panel["date"] = pd.to_datetime(panel["date"], utc=True)
    # Hash once so every probe (agent subprocess or workflow) shares one eval-cache key for this panel.
    panel.attrs["factor_lab_panel_fingerprint"] = panel_fingerprint(panel)
    return panel


def pool_rank_cache(panel: pd.DataFrame, expressions: Iterable[str], cfg: MiningConfig) -> Dict[str, np.ndarray]:
    cache: Dict[str, np.ndarray] = {}
    for expr in expressions:
        metrics = mining.eval_ic(panel, expr, cfg, return_oos_series=True)
        if metrics.get("status") == "ok" and "oos_series" in metrics:
            ranks = mining._series_to_ranks(np.asarray(metrics["oos_series"], dtype=np.float64))  # noqa: SLF001
            if ranks is not None:
                cache[expr] = ranks
    return cache


def pool_collision(expr: str, oos_series: Any, pool_ranks: Mapping[str, np.ndarray]) -> tuple[float, str]:
    """Highest |rank corr| of the VAL series against the pool, and the pool expression that hit it."""
    ranks = mining._series_to_ranks(np.asarray(oos_series, dtype=np.float64))  # noqa: SLF001
    max_corr, collision = 0.0, ""
    if ranks is not None:
        for other, other_ranks in pool_ranks.items():
            if other == expr or len(other_ranks) != len(ranks):
                continue
            corr = abs(mining._rank_corr(ranks, other_ranks))  # noqa: SLF001
            if np.isfinite(corr) and corr > max_corr:
                max_corr, collision = float(corr), other
    return max_corr, collision


def repair_hints(reasons: Sequence[str], metrics: Mapping[str, Any]) -> Dict[str, List[str]]:
    memory_reasons = sorted({_MEMORY_REASON.get(r, "gate_fail") for r in reasons})
    recipe = _repair_recipe_from_failure_reasons(memory_reasons)
    values = {k: _finite(metrics.get(k)) for k in
              ("exposure_r2", "max_exposure_corr", "residual_ic_ratio", "raw_ic", "neutralized_ic", "train_ic", "oos_ic")}
    for reason in reasons:
        if reason in _EXPOSURE_HINTS:
            recipe["mutation_hints"].append(_EXPOSURE_HINTS[reason].format(**values))
    return recipe


def lookahead_detail(expr: str) -> str:
    """Why a candidate reads bars after the one it scores, or "" when it does not.

    ``z(x)``, one-argument ``zscore(x)`` and ``winsorize(x, p)`` take their mean / std / quantiles over the whole
    series, and so do ``rank_xs`` / ``zscore_xs`` / ``corr_xs`` / ``neutralize`` on the one-pair series a candidate
    is scored on, whatever their arguments. ``pct_change(x, n)`` reads forward unless ``n`` is a positive whole
    constant. The expression engine still evaluates all of them for saved libraries; a new candidate of the
    agentic ``mine`` may not. A tensor factor is checked by its own AST whitelist and params rule (its
    prefix-invariance gate needs a panel and runs in the prober).
    """
    if tensor_factor.is_tensor(expr):
        try:
            spec = tensor_factor.tensor_record(expr)
            tensor_factor._raw_columns(ast.parse(spec["source"]), spec["params"], strict=True)  # noqa: SLF001
            tensor_factor.compile_function(spec["source"], spec["function"])
        except (ValueError, SyntaxError, KeyError, TypeError) as exc:  # UnsafeCode is a ValueError
            return f"tensor factor rejected: {exc}"[:240]
        return ""
    for node in ast.walk(ast.parse(expr, mode="eval")):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        name = node.func.id
        if name in ("z", "winsorize") or (name == "zscore" and len(node.args) == 1):
            return (f"{name}() takes its statistics over the whole sample, later bars included (look-ahead); use "
                    "ts_z(x, window) with a rolling window instead (clip(ts_z(x, window), -3, 3) to cap outliers)")
        if name in ("rank_xs", "zscore_xs", "corr_xs", "neutralize"):
            return (f"{name}() is a cross-sectional op: on one pair's series it works over the whole sample, later "
                    "bars included (look-ahead); ranking and neutralization across pairs run downstream, so use "
                    "ts_z(x, window) for a per-pair scale")
        if name == "pct_change" and len(node.args) == 2:
            try:
                n = ast.literal_eval(node.args[1])
            except ValueError:
                n = None
            if not (isinstance(n, (int, float)) and n > 0 and float(n).is_integer()):  # the engine takes int(n)
                return "pct_change(x, n) needs a whole constant n > 0: n <= 0 reads later bars (look-ahead)"
    return ""


def _unique(items: Iterable[str]) -> List[str]:
    out: List[str] = []
    for item in items:
        if item and item not in out:
            out.append(item)
    return out


def probe_expression(
    panel: pd.DataFrame,
    expr: str,
    cfg: MiningConfig,
    *,
    allowed_columns: set[str],
    feature_stats: Mapping[str, Mapping[str, Any]],
    pool_ranks: Mapping[str, np.ndarray],
) -> Dict[str, Any]:
    expr = str(expr or "").strip()
    out: Dict[str, Any] = {
        "expression": expr,
        "passes": False,
        "status": "invalid",
        "family": mining.primary_family(expr) if expr else "",
        "family_tags": list(mining.infer_family_tags(expr)) if expr else [],
        "max_corr_to_pool": 0.0,
        "collision_expression": "",
        "near_miss": False,
    }
    try:
        ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        out.update(rejection_reasons=["invalid_expr"], detail=f"syntax error: {exc.msg}")
        out["repair_hints"] = repair_hints(out["rejection_reasons"], {})
        return out
    detail = lookahead_detail(expr)
    if detail:
        hints = repair_hints(["lookahead"], {})
        hints["mutation_hints"].append(detail)
        out.update(rejection_reasons=["lookahead"], detail=detail, repair_hints=hints)
        return out
    reason, detail = mining._feature_rejection_detail(  # noqa: SLF001
        expr, allowed_columns=allowed_columns, feature_stats=dict(feature_stats), cfg=cfg,
    )
    if reason:
        out.update(rejection_reasons=[reason], detail=detail)
        out["repair_hints"] = repair_hints([reason], {})
        return out

    return gate_metrics(out, panel, cfg, mining.eval_ic(panel, expr, cfg, return_oos_series=True), pool_ranks)


def gate_metrics(out: Dict[str, Any], panel: pd.DataFrame, cfg: MiningConfig, metrics: Mapping[str, Any],
                 pool_ranks: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    """The probe gates on ``eval_ic``-form metrics; shared by DSL probes and the tensor batch kernel."""
    expr = out["expression"]
    if metrics.get("status") != "ok":
        out.update(rejection_reasons=["invalid_expr"], detail=str(metrics.get("error") or metrics.get("status")))
        out["repair_hints"] = repair_hints(["invalid_expr"], {})
        return out

    if "max_corr_to_pool" in metrics:  # the tensor kernel already compared against the pool
        max_corr, collision = _finite(metrics["max_corr_to_pool"]), str(metrics["collision_expression"])
    else:
        max_corr, collision = pool_collision(expr, metrics.get("oos_series", []), pool_ranks)
    oos_ic = float("nan") if metrics.get("oos_ic") is None else float(metrics.get("oos_ic", 0.0))
    reasons = list(metrics.get("reject_reasons") or [])
    if not (np.isfinite(oos_ic) and abs(oos_ic) > 0.0 and abs(oos_ic) >= float(cfg.ic_gate)):
        reasons.append("low_neutralized_ic")
    # Partial-dict test mocks omit train_ic; every real evaluator sets it.
    train_ic = float("nan") if metrics.get("train_ic") is None else float(metrics["train_ic"])
    if "train_ic" in metrics:
        if not (np.isfinite(train_ic) and abs(train_ic) > 0.0
                and abs(train_ic) >= TRAIN_IC_GATE_RATIO * float(cfg.ic_gate)):
            reasons.append("low_train_ic")
        if np.isfinite(train_ic) and np.isfinite(oos_ic) and ic_sign_flip(train_ic, oos_ic):
            reasons.append("train_oos_sign_flip")
    if int(_finite(metrics.get("sign_agree"))) < mining._effective_purify_sign_gate(panel, cfg):  # noqa: SLF001
        reasons.append("sign_instability")
    fitness = float("nan") if metrics.get("fitness") is None else float(metrics.get("fitness", 0.0))
    if not (np.isfinite(fitness) and fitness > 0.0):
        reasons.append("nonpositive_fitness")
    reasons += [
        r for r in mining._pure_residual_rejection_reasons(metrics, cfg)  # noqa: SLF001
        if r in {"low_residual_ratio", "high_exposure_r2"}
    ]
    oos_ic_f = _finite(oos_ic)
    raw_ic = _finite(metrics.get("raw_ic", oos_ic))
    neutralized_ic = _finite(metrics.get("neutralized_ic"))
    # `raw_ic` above falls back to `oos_ic` when the evaluation measured none: only a measured raw IC can disagree.
    if "raw_ic" in metrics and ic_sign_flip(raw_ic, neutralized_ic):
        reasons.append("ic_sign_flip")
    if max_corr >= float(cfg.hard_corr_gate):
        reasons.append("duplicate_corr")
    reasons = _unique(reasons)

    out.update({
        "status": "ok",
        "passes": not reasons,
        "train_ic": _finite(train_ic),
        "oos_ic": oos_ic_f,
        "val_ic": oos_ic_f,
        "raw_ic": raw_ic,
        "clean_ic": _finite(metrics.get("clean_ic")),
        "neutralized_ic": neutralized_ic,
        "residual_ic_ratio": _finite(metrics.get("residual_ic_ratio")),
        "exposure_r2": _finite(metrics.get("exposure_r2")),
        "max_exposure_corr": _finite(metrics.get("max_exposure_corr")),
        "exposure_count": int(_finite(metrics.get("exposure_count"))),
        "sign_agree": int(_finite(metrics.get("sign_agree"))),
        "n_pairs": int(_finite(metrics.get("n_pairs"))),
        "turnover": _finite(metrics.get("turnover")),
        "xs_ic": _finite(metrics.get("xs_ic")),
        "cost_mult": _finite(metrics.get("cost_mult"), 1.0),
        "fitness": _finite(fitness),
        "max_corr_to_pool": max_corr,
        "collision_expression": collision,
        "rejection_reasons": reasons,
        "repair_hints": repair_hints(reasons, metrics),
        "near_miss": bool(reasons) and max(abs(raw_ic), abs(oos_ic_f)) >= float(cfg.ic_gate)
        and set(reasons) <= NEAR_MISS_REASONS,
    })
    return out


class Prober:
    """Loads a prepare.json context once and probes expressions against it."""

    def __init__(self, context: Mapping[str, Any], *, panel: pd.DataFrame, cfg: Optional[MiningConfig] = None) -> None:
        self.context = dict(context)
        self.cfg = cfg or config_from_dict(self.context["config"])
        self.panel = panel  # the caller's pre-holdout panel; never a path taken from the context
        self.allowed_columns = set(self.context.get("allowed_columns") or [])
        self.feature_stats = dict(self.context.get("feature_stats") or {})
        pool = [str(row.get("expression") or "") for row in self.context.get("pool") or []]
        self.pool_ranks = pool_rank_cache(self.panel, [p for p in pool if p], self.cfg)
        self._raw: Optional[Mapping[str, Any]] = None
        self._tampered: Dict[int, Mapping[str, Any]] = {}
        self._kernel: Any = None

    def probe(self, expr: str) -> Dict[str, Any]:
        return probe_expression(
            self.panel, expr, self.cfg,
            allowed_columns=self.allowed_columns,
            feature_stats=self.feature_stats,
            pool_ranks=self.pool_ranks,
        )

    def probe_tensor(
        self, rows: Sequence[Mapping[str, Any]], *, timeout: float = tensor_factor.DEFAULT_TIMEOUT_S,
    ) -> List[Dict[str, Any]]:
        """Gate tensor variants (rows from ``tensor_factor.load_candidates``) and score survivors in one batch.

        Per variant: feature/coverage check, AST whitelist, wall-clock limit, output checks and the
        prefix-invariance gate (``lookahead_violation``); then ``TensorKernel.score`` and the same gates
        as :func:`probe_expression`.
        """
        if self._raw is None:
            cols = [c for c in self.panel.columns if c in self.allowed_columns or c in ("date", "__pair__")]
            self._raw = tensor_factor.panel_to_raw(self.panel[cols])[0]  # agent code sees allowed columns only
            self._tampered = tensor_factor.tampered_views(self._raw)
        outs, keep = [], []
        for row in rows:
            expr = str(row["expression"])
            out: Dict[str, Any] = {
                "expression": expr, "name": str(row.get("name") or ""), "passes": False, "status": "invalid",
                "family": str(row.get("family") or ""), "family_tags": [str(row.get("family") or "")],
                "max_corr_to_pool": 0.0, "collision_expression": "", "near_miss": False,
            }
            outs.append(out)
            reason, detail = mining._feature_rejection_detail(  # noqa: SLF001
                expr, allowed_columns=self.allowed_columns, feature_stats=self.feature_stats, cfg=self.cfg,
            )
            reasons = [reason] if reason else []
            values = None
            if not reasons:
                spec = tensor_factor.tensor_record(expr)
                values, reasons, detail = tensor_factor.run_variant(
                    spec["source"], spec["function"], spec["params"], self._raw, timeout=timeout,
                    tampered=self._tampered)
            if reasons:
                out.update(rejection_reasons=reasons, detail=detail, repair_hints=repair_hints(reasons, {}))
            else:
                keep.append((out, values))
        if keep:
            if self._kernel is None:
                from .tensor_kernel import TensorKernel

                self._kernel = TensorKernel.load(self.panel, self.cfg, self.context.get("kernel_cache_dir"))
            scored = self._kernel.score([v for _, v in keep], [o["expression"] for o, _ in keep], self.pool_ranks)
            for (out, _), metrics in zip(keep, scored):
                gate_metrics(out, self.panel, self.cfg, metrics, self.pool_ranks)
                out.update(active_frac=_finite(metrics.get("active_frac")), kernel_path=metrics["kernel_path"],
                           near_miss=False)  # shortcut: no directed repair for tensor variants yet
        return outs


def _expressions_from_file(path: str) -> List[str]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload.get("candidates", []) if isinstance(payload, Mapping) else payload
    return [str(r.get("expression") if isinstance(r, Mapping) else r) for r in rows]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m agent_market.factor_lab.agent_probe",
        description="Probe factor expressions on the pre-holdout panel (TRAIN3 only, its last third as validation; VAL3 and REAL_TEST3 are never loaded).",
    )
    p.add_argument("--context", required=True, help="loop context/prepare.json written by the agentic mining workflow")
    p.add_argument("--expr", action="append", default=[], help="factor expression to probe (repeatable)")
    p.add_argument("--candidates-file", default=None,
                   help='JSON file with {"candidates": [{"expression": ...}]} to probe as well')
    p.add_argument("--tensor-file", default=None,
                   help="candidates.py with tensor functions and CANDIDATES (batch mode; prints a compact table)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    rows: List[Dict[str, Any]] = []
    exprs = list(args.expr)
    if args.tensor_file:
        try:
            rows = tensor_factor.load_candidates(args.tensor_file)
        except (tensor_factor.UnsafeCode, ValueError, SyntaxError) as exc:
            print(json.dumps({"version": PROBE_VERSION, "error": f"{type(exc).__name__}: {exc}"}))
            return 2
    else:
        if args.candidates_file:
            exprs += _expressions_from_file(args.candidates_file)
        if not exprs:
            print("agent_probe: pass at least one --expr or --candidates-file", file=sys.stderr)
            return 2
    ctx_path = Path(args.context).resolve()
    # <run>/iterations/loop_XXXX/context/prepare.json -> the panel the prepare stage wrote for <run>.
    run_root = ctx_path.parent.parent.parent.parent
    panel_path = run_panel_path(run_root)
    # The agent is started inside its own run (cwd = its loop or repair directory) and its Bash whitelist has no
    # `cd`, so the working directory says which run is asking. Another run's panel can cover this run's REAL_TEST3.
    if not Path.cwd().resolve().is_relative_to(run_root / "iterations"):
        print(f"agent_probe: refusing --context {ctx_path}: the probe only serves the run it is started in, and "
              f"the working directory {Path.cwd()} is not under {run_root / 'iterations'}", file=sys.stderr)
        return 2
    context = json.loads(ctx_path.read_text(encoding="utf-8"))
    named = context.get("panel_path")
    if not panel_path.is_file() or (named is not None and Path(str(named)).resolve() != panel_path):
        print(f"agent_probe: refusing --context {ctx_path}: the probe only reads the pre-holdout panel of the run "
              f"the context file belongs to ({panel_path}), not panel_path={named!r}", file=sys.stderr)
        return 2
    # The run's own config, from the prepare stage's file outside the loop directory: the loop context carries only
    # the search view (no VAL3 dates), and the agent can write its loop directory.
    run_prepare = run_root / "workflow" / "prepare.json"
    if not run_prepare.is_file():
        print(f"agent_probe: refusing --context {ctx_path}: {run_prepare} is missing", file=sys.stderr)
        return 2
    run_cfg = config_from_dict(json.loads(run_prepare.read_text(encoding="utf-8"))["config"])
    panel, cfg = search_view(load_panel(panel_path), run_cfg)
    prober = Prober(context, panel=panel, cfg=cfg)
    if args.tensor_file:
        table = [{k: r[k] for k in TENSOR_TABLE_KEYS if k in r} for r in prober.probe_tensor(rows)]
        print(json.dumps({"version": PROBE_VERSION, "panel_max_date": str(prober.panel["date"].max()),
                          "validation": list(cfg.val3), "results": table}, default=float))
        return 0
    payload = {
        "version": PROBE_VERSION,
        "panel_max_date": str(prober.panel["date"].max()),
        "validation": list(cfg.val3),  # an inner TRAIN3 window, not VAL3
        "results": [prober.probe(e) for e in exprs],
    }
    print(json.dumps(payload, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

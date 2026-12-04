"""Rank correlation, novelty gate, canonical AST signatures, family tags and diverse selection/export clustering.

Split out of mining.py; mining re-exports every name here.
"""
from __future__ import annotations

import ast
import copy
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import tensor_factor
from .mining_state import CandidateRecord, MiningConfig


DEFAULT_FAMILIES = (
    "trend",
    "volatility",
    "micro",
    "funding",
    "cross_sectional",
    "mtf",
    "regime",
)
CORE_PORTFOLIO_FAMILIES = ("trend", "volatility", "funding", "micro", "cross_sectional")


# ============================================================
# Novelty gate — reject candidates whose |Spearman rank corr| with any
# existing survivor exceeds a threshold. Stops 30 monotone-variant
# wrappers of the same signal from all surviving.
# ============================================================

def _series_to_ranks(series: np.ndarray) -> Optional[np.ndarray]:
    """Convert an arbitrary series into dense ranks, dropping NaN/inf.
    Returns None if too few valid observations to compare reliably."""
    mask = np.isfinite(series)
    if mask.sum() < 200:
        return None
    vals = series[mask]
    # Fast dense rank via argsort — ties get average ranks via bottleneck-like pattern.
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(len(vals), dtype=np.float64)
    ranks[order] = np.arange(1, len(vals) + 1, dtype=np.float64)
    # Full array aligned to original length (NaN where missing).
    out = np.full(series.shape, np.nan, dtype=np.float64)
    out[mask] = ranks
    return out


def _rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson corr on pre-ranked arrays == Spearman rank corr.
    Both inputs must be aligned (same length) with NaN where invalid."""
    if a.shape != b.shape:
        n = min(len(a), len(b))
        if n <= 0:
            return 0.0
        a = a[:n]
        b = b[:n]
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 200:
        return 0.0
    av, bv = a[mask], b[mask]
    if av.std() == 0 or bv.std() == 0:
        return 0.0
    return float(np.corrcoef(av, bv)[0, 1])


def _novelty_ok(cand_ranks: Optional[np.ndarray],
                survivor_ranks: Dict[str, np.ndarray],
                gate: float) -> Tuple[bool, float, str]:
    """Return (is_novel, max_abs_corr, collision_expr)."""
    if cand_ranks is None:
        return True, 0.0, ""
    best = 0.0
    worst_expr = ""
    for expr, r in survivor_ranks.items():
        c = abs(_rank_corr(cand_ranks, r))
        if c > best:
            best = c
            worst_expr = expr
        if c >= gate:
            return False, c, expr
    return True, best, worst_expr


# ============================================================
# Diversity metadata + selection
# ============================================================

_CANONICAL_WRAPPERS = {
    "z", "zscore", "ts_z", "robust_z", "ema", "roll_mean", "rolling_mean",
    "decay_linear", "sign", "tanh", "clip", "winsorize", "abs",
}
_CALL_SYNONYMS = {"rolling_mean": "roll_mean"}


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id.lower()
    if isinstance(node, ast.Attribute):
        return node.attr.lower()
    return ""


def _canonical_fallback(expr: str) -> str:
    text = re.sub(r"\s+", "", expr.lower())
    text = re.sub(r"\b(ema|z|zscore|ts_z|robust_z|roll_mean|rolling_mean|sign|tanh)\(", "wrap(", text)
    text = re.sub(r"\d+(?:\.\d+)?", "n", text)
    return text[:240]


def _canonical_ast(node: ast.AST) -> str:
    if isinstance(node, ast.Expression):
        return _canonical_ast(node.body)
    if isinstance(node, ast.Name):
        return node.id.lower()
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return "num"
        return repr(node.value).lower()
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        # `-x` is a sign-flipped variant, not an independent source.
        return _canonical_ast(node.operand)
    if isinstance(node, ast.BinOp):
        left = _canonical_ast(node.left)
        right = _canonical_ast(node.right)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return "lin(" + ",".join(sorted((left, right))) + ")"
        if isinstance(node.op, ast.Mult):
            return "mul(" + ",".join(sorted((left, right))) + ")"
        if isinstance(node.op, ast.Div):
            return f"div({left},{right})"
        return f"bin({type(node.op).__name__.lower()},{left},{right})"
    if isinstance(node, ast.BoolOp):
        op = "and" if isinstance(node.op, ast.And) else "or"
        vals = sorted(_canonical_ast(v) for v in node.values)
        return f"{op}(" + ",".join(vals) + ")"
    if isinstance(node, ast.Compare):
        left = _canonical_ast(node.left)
        parts = [left]
        for op, comp in zip(node.ops, node.comparators):
            parts.append(type(op).__name__.lower())
            parts.append(_canonical_ast(comp))
        return "cmp(" + ",".join(parts) + ")"
    if isinstance(node, ast.Call):
        name = _CALL_SYNONYMS.get(_call_name(node.func), _call_name(node.func))
        if name in _CANONICAL_WRAPPERS and node.args:
            return _canonical_ast(node.args[0])
        args = [_canonical_ast(arg) for arg in node.args]
        if name in {"max", "min"}:
            args = sorted(args)
        return f"{name}(" + ",".join(args) + ")"
    if isinstance(node, ast.IfExp):
        return f"if({ _canonical_ast(node.test)},{_canonical_ast(node.body)},{_canonical_ast(node.orelse)})"
    return _canonical_fallback(ast.dump(node, include_attributes=False))


def canonical_signature(expr: str) -> str:
    """Return a source-level signature where monotone wrappers/sign flips collapse."""
    raw = str(expr or "").strip()
    if not raw:
        return ""
    try:
        tree = ast.parse(raw, mode="eval")
    except SyntaxError:
        return _canonical_fallback(raw)
    return _canonical_ast(tree)[:240]


def canonical_ast_body_key(expr: str) -> str:
    """Cross-function canonical AST body key: ignores function name and inlines scalar params."""
    raw = str(expr or "").strip()
    if not raw:
        return ""
    if not tensor_factor.is_tensor(raw):
        try:
            return "dsl:" + ast.unparse(ast.parse(raw, mode="eval"))
        except SyntaxError:
            return "dsl:" + _canonical_fallback(raw)
    spec = tensor_factor.tensor_record(raw)
    tree = ast.parse(spec["source"])
    fn = tree.body[0]
    if not isinstance(fn, ast.FunctionDef):
        return "tensor:" + _canonical_fallback(raw)
    pos_args = [a.arg for a in (fn.args.posonlyargs + fn.args.args)]
    raw_name = pos_args[0] if len(pos_args) >= 1 else "raw"
    ops_name = pos_args[1] if len(pos_args) >= 2 else "ops"
    params = dict(spec.get("params") or {})

    class _Norm(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if isinstance(node.ctx, ast.Load):
                if node.id == raw_name:
                    return ast.copy_location(ast.Name(id="raw", ctx=ast.Load()), node)
                if node.id == ops_name:
                    return ast.copy_location(ast.Name(id="ops", ctx=ast.Load()), node)
                if node.id in params and isinstance(params[node.id], (int, float, str, bool, type(None))):
                    return ast.copy_location(ast.Constant(value=params[node.id]), node)
            return node

    norm_fn = copy.deepcopy(fn)
    norm_fn.name = "factor"
    if (
        norm_fn.body
        and isinstance(norm_fn.body[0], ast.Expr)
        and isinstance(norm_fn.body[0].value, ast.Constant)
        and isinstance(norm_fn.body[0].value.value, str)
    ):
        norm_fn.body = norm_fn.body[1:]
    norm_fn.args = ast.arguments(
        posonlyargs=[],
        args=[ast.arg(arg="raw"), ast.arg(arg="ops")],
        kwonlyargs=[],
        kw_defaults=[],
        defaults=[],
    )
    norm_fn = _Norm().visit(norm_fn)
    ast.fix_missing_locations(norm_fn)
    return "tensor:" + ast.unparse(norm_fn)


def infer_family_tags(expr: str) -> Tuple[str, ...]:
    """Infer coarse signal families from expression text.

    Families are intentionally broad and conservative; the OOS rank correlation
    remains the primary independence test.
    """
    text = str(expr or "").lower()
    patterns = {
        "funding": r"\bfunding|open_?interest|\boi\b|premium|perp|basis",
        "micro": r"\bmicro|lob|order_?book|bid|ask|spread|ofi|imbalance|depth|queue|taker|trade_|vwap",
        "cross_sectional": r"rank_xs|\bxs_|cross_?section|relative_strength|btc_rel|btc_.*rel|rel_?btc|pair_rank|\bpair_",
        "volatility": r"volatility|\bvol\b|realized_vol|atr|roll_std|rolling_std|std|range|drawdown|crash|bb_|band",
        "mtf": r"\bmtf|4h|1d|higher_?tf|multi_?tf",
        "regime": r"\bifelse\b|\bwhere\b|adx|regime|trend_filter|risk_?on|risk_?off",
        "trend": r"ema|sma|tema|macd|momentum|pct_change|diff|return|close|di_spread|trend|rsi|mfi",
    }
    tags = [family for family in DEFAULT_FAMILIES if re.search(patterns[family], text)]
    if not tags:
        tags = ["trend"]
    return tuple(tags)


def primary_family(expr: str) -> str:
    tags = infer_family_tags(expr)
    priority = ("funding", "micro", "cross_sectional", "volatility", "mtf", "regime", "trend")
    for family in priority:
        if family in tags:
            return family
    return tags[0] if tags else "trend"


def annotate_diversity(cand: CandidateRecord) -> CandidateRecord:
    tags = infer_family_tags(cand.expression)
    cand.family_tags = tuple(tags)
    cand.primary_family = primary_family(cand.expression)
    cand.canonical_signature = canonical_signature(cand.expression)
    return cand


def _base_score(cand: CandidateRecord, score_mode: str = "combined") -> float:
    mode = (score_mode or "combined").lower()
    if mode in {"fitness", "portfolio"} and cand.fitness:
        return float(cand.fitness)
    return float(cand.combined)


def _portfolio_key(cand: CandidateRecord, score_mode: str = "combined") -> Tuple[float, float, float, float]:
    base = _base_score(cand, score_mode)
    return (
        base,
        abs(float(cand.stability_ic or cand.oos_ic or 0.0)),
        float(cand.sign_agree or 0),
        abs(float(cand.oos_ic or 0.0)),
    )


def _family_limit_for_top_n(max_same_family_in_top40: int, top_n: int) -> int:
    if max_same_family_in_top40 <= 0:
        return top_n
    return max(1, int(np.ceil(max_same_family_in_top40 * max(top_n, 1) / 40.0)))


def _max_corr_to_selected(
    cand: CandidateRecord,
    selected: Sequence[CandidateRecord],
    rank_cache: Dict[str, np.ndarray],
) -> Tuple[float, str]:
    ranks = rank_cache.get(cand.expression)
    if ranks is None or not selected:
        return 0.0, ""
    best = 0.0
    best_expr = ""
    for kept in selected:
        kept_ranks = rank_cache.get(kept.expression)
        if kept_ranks is None:
            continue
        corr = abs(_rank_corr(ranks, kept_ranks))
        if corr > best:
            best = corr
            best_expr = kept.expression
    return best, best_expr


def select_diverse_candidates(
    candidates: Sequence[CandidateRecord],
    rank_cache: Dict[str, np.ndarray],
    *,
    top_n: int,
    hard_corr_gate: float = 0.85,
    soft_corr_penalty_start: float = 0.55,
    max_same_family: int = 8,
    max_same_signature: int = 2,
    score_mode: str = "combined",
) -> Tuple[List[CandidateRecord], List[Dict[str, Any]]]:
    """Greedy low-correlation selector used by both mining and export."""
    remaining = [annotate_diversity(c) for c in candidates if c.expression]
    original_order = {id(c): i for i, c in enumerate(remaining)}
    selected: List[CandidateRecord] = []
    rejected: List[Dict[str, Any]] = []
    family_counts: Dict[str, int] = {}
    signature_counts: Dict[str, int] = {}

    hard_gate = float(hard_corr_gate)
    soft_start = float(soft_corr_penalty_start)

    while remaining and len(selected) < top_n:
        best_idx: Optional[int] = None
        best_key: Optional[Tuple[float, float, float, float, float]] = None
        best_corr = 0.0
        best_collision = ""

        for idx, cand in enumerate(remaining):
            family = cand.primary_family or primary_family(cand.expression)
            signature = cand.canonical_signature or canonical_signature(cand.expression)
            if max_same_family > 0 and family_counts.get(family, 0) >= max_same_family:
                continue
            if max_same_signature > 0 and signature_counts.get(signature, 0) >= max_same_signature:
                continue

            max_corr, collision = _max_corr_to_selected(cand, selected, rank_cache)
            if hard_gate < 1.0 and max_corr >= hard_gate:
                continue

            base, stability, sign_agree, abs_ic = _portfolio_key(cand, score_mode)
            penalty = 0.0
            if soft_start < 1.0 and max_corr > soft_start:
                penalty = (max_corr - soft_start) * max(abs(base), 0.01)
            adjusted = base - penalty
            key = (adjusted, stability, sign_agree, abs_ic, -float(original_order[id(cand)]))
            if best_key is None or key > best_key:
                best_idx = idx
                best_key = key
                best_corr = max_corr
                best_collision = collision

        if best_idx is None:
            break

        chosen = remaining.pop(best_idx)
        chosen.max_corr_to_kept = float(best_corr)
        family_counts[chosen.primary_family] = family_counts.get(chosen.primary_family, 0) + 1
        signature_counts[chosen.canonical_signature] = signature_counts.get(chosen.canonical_signature, 0) + 1
        selected.append(chosen)

    selected_exprs = {c.expression for c in selected}
    for cand in remaining:
        family = cand.primary_family or primary_family(cand.expression)
        signature = cand.canonical_signature or canonical_signature(cand.expression)
        max_corr, collision = _max_corr_to_selected(cand, selected, rank_cache)
        if max_same_family > 0 and family_counts.get(family, 0) >= max_same_family:
            reason = "family_quota"
        elif max_same_signature > 0 and signature_counts.get(signature, 0) >= max_same_signature:
            reason = "signature_quota"
        elif hard_gate < 1.0 and max_corr >= hard_gate:
            reason = "corr_gate"
        else:
            reason = "not_selected"
        rejected.append({
            "expression": cand.expression,
            "primary_family": family,
            "canonical_signature": signature,
            "reason": reason,
            "max_corr_to_kept": float(max_corr),
            "collision_expression": collision,
        })
    # Include any duplicate object that might have been removed upstream.
    for cand in candidates:
        if cand.expression not in selected_exprs and all(r["expression"] != cand.expression for r in rejected):
            rejected.append({"expression": cand.expression, "reason": "not_selected"})
    return selected, rejected


def _select_for_mining(
    candidates: Sequence[CandidateRecord],
    rank_cache: Dict[str, np.ndarray],
    cfg: MiningConfig,
) -> Tuple[List[CandidateRecord], List[Dict[str, Any]]]:
    family_limit = _family_limit_for_top_n(cfg.max_same_family_in_top40, cfg.top_k)
    hard_gate = min(float(cfg.hard_corr_gate), float(cfg.novelty_gate))
    return select_diverse_candidates(
        candidates,
        rank_cache,
        top_n=cfg.top_k,
        hard_corr_gate=hard_gate,
        soft_corr_penalty_start=cfg.soft_corr_penalty_start,
        max_same_family=family_limit,
        max_same_signature=cfg.max_same_signature,
        score_mode="portfolio",
    )


def _needs_diversity_rank_cache(cfg: MiningConfig) -> bool:
    return (
        min(float(cfg.hard_corr_gate), float(cfg.novelty_gate)) < 1.0
        or float(cfg.soft_corr_penalty_start) < 1.0
    )


def _rank_cache_for_selected(
    selected: Sequence[CandidateRecord],
    rank_cache: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    selected_exprs = {c.expression for c in selected}
    return {expr: ranks for expr, ranks in rank_cache.items() if expr in selected_exprs}


def _prompt_elites_by_family(survivors: Sequence[CandidateRecord], limit: int = 12) -> List[str]:
    """Pick prompt examples by family instead of a single top-score leaderboard."""
    by_family: Dict[str, List[CandidateRecord]] = {family: [] for family in DEFAULT_FAMILIES}
    for cand in sorted((annotate_diversity(c) for c in survivors), key=lambda c: _portfolio_key(c, "portfolio"), reverse=True):
        by_family.setdefault(cand.primary_family, []).append(cand)

    out: List[str] = []
    for family in DEFAULT_FAMILIES:
        if by_family.get(family):
            out.append(by_family[family][0].expression)
            if len(out) >= limit:
                return out
    for cand in sorted(survivors, key=lambda c: _portfolio_key(c, "portfolio"), reverse=True):
        if cand.expression not in out:
            out.append(cand.expression)
            if len(out) >= limit:
                break
    return out


def _candidate_export_row(cand: CandidateRecord, idx: int) -> Dict[str, Any]:
    annotate_diversity(cand)
    tensor = tensor_factor.tensor_record(cand.expression) if tensor_factor.is_tensor(cand.expression) else {}
    return {
        "name": f"f{idx+1:03d}",
        "expression": cand.expression,
        **tensor,  # kind/function/params/source: the record a loader re-checks with the AST guard
        "origin": cand.origin,
        "train_ic": cand.train_ic,
        "oos_ic": cand.oos_ic,
        "sign_agree": cand.sign_agree,
        "combined": cand.combined,
        "fitness": cand.fitness,
        "stability_ic": cand.stability_ic,
        "loop_found": cand.loop_found,
        "primary_family": cand.primary_family,
        "family_tags": list(cand.family_tags),
        "canonical_signature": cand.canonical_signature,
        "max_corr_to_kept": cand.max_corr_to_kept,
        "cluster_id": cand.cluster_id,
        "raw_ic": cand.raw_ic,
        "clean_ic": cand.clean_ic,
        "neutralized_ic": cand.neutralized_ic,
        "residual_ic_ratio": cand.residual_ic_ratio,
        "exposure_r2": cand.exposure_r2,
        "max_exposure_corr": cand.max_exposure_corr,
        "exposure_count": cand.exposure_count,
        "purify_mode": cand.purify_mode,
        "eval_cache_key": cand.eval_cache_key,
    }


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def cluster_by_abs_corr(
    candidates: Sequence[CandidateRecord],
    rank_cache: Dict[str, np.ndarray],
    *,
    corr_gate: float,
) -> Tuple[Dict[int, List[CandidateRecord]], List[Dict[str, Any]]]:
    """Cluster candidates by connected components of abs Spearman rank corr."""
    ranked = [annotate_diversity(c) for c in candidates if c.expression in rank_cache]
    uf = _UnionFind(len(ranked))
    pair_rows: List[Dict[str, Any]] = []
    for i in range(len(ranked)):
        for j in range(i + 1, len(ranked)):
            corr = abs(_rank_corr(rank_cache[ranked[i].expression], rank_cache[ranked[j].expression]))
            if corr >= corr_gate:
                uf.union(i, j)
            pair_rows.append({
                "a": ranked[i].expression,
                "b": ranked[j].expression,
                "abs_corr": float(corr),
            })

    root_to_cluster: Dict[int, int] = {}
    clusters: Dict[int, List[CandidateRecord]] = {}
    for i, cand in enumerate(ranked):
        root = uf.find(i)
        if root not in root_to_cluster:
            root_to_cluster[root] = len(root_to_cluster)
        cluster_id = root_to_cluster[root]
        cand.cluster_id = cluster_id
        clusters.setdefault(cluster_id, []).append(cand)
    return clusters, pair_rows


def _effective_factor_count(selected: Sequence[CandidateRecord], rank_cache: Dict[str, np.ndarray]) -> float:
    if len(selected) <= 1:
        return float(len(selected))
    mat = []
    for i, a in enumerate(selected):
        row = []
        for j, b in enumerate(selected):
            if i == j:
                row.append(1.0)
            else:
                row.append(abs(_rank_corr(rank_cache[a.expression], rank_cache[b.expression])))
        mat.append(row)
    corr = np.asarray(mat, dtype=np.float64)
    try:
        eig = np.linalg.eigvalsh(corr)
    except np.linalg.LinAlgError:
        return float(len(selected))
    denom = float(np.sum(eig ** 2))
    if denom <= 0:
        return float(len(selected))
    return float((np.sum(eig) ** 2) / denom)


def _family_distribution(candidates: Sequence[CandidateRecord]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for cand in candidates:
        family = cand.primary_family or primary_family(cand.expression)
        out[family] = out.get(family, 0) + 1
    return out


def _select_diverse_export(
    candidates: Sequence[CandidateRecord],
    rank_cache: Dict[str, np.ndarray],
    *,
    n: int,
    corr_gate: float,
    score_mode: str,
    family_max: int,
) -> Tuple[List[CandidateRecord], Dict[str, Any]]:
    clusters, pair_rows = cluster_by_abs_corr(candidates, rank_cache, corr_gate=corr_gate)
    medoids: List[CandidateRecord] = []
    for members in clusters.values():
        medoids.append(max(members, key=lambda c: _portfolio_key(c, score_mode)))

    selected: List[CandidateRecord] = []
    selected_exprs: set[str] = set()
    family_counts: Dict[str, int] = {}
    selected_clusters: Dict[int, int] = {}
    exemptions: List[Dict[str, Any]] = []

    def can_add(cand: CandidateRecord, *, allow_same_cluster: bool = False) -> Tuple[bool, str, float, str]:
        family = cand.primary_family or primary_family(cand.expression)
        if family_max > 0 and family_counts.get(family, 0) >= family_max:
            return False, "family_quota", 0.0, ""
        if not allow_same_cluster and cand.cluster_id in selected_clusters:
            return False, "cluster_medoid_only", 0.0, ""
        max_corr, collision = _max_corr_to_selected(cand, selected, rank_cache)
        if corr_gate < 1.0 and max_corr >= corr_gate:
            return False, "corr_gate", max_corr, collision
        return True, "", max_corr, collision

    def add(cand: CandidateRecord, *, allow_same_cluster: bool = False) -> bool:
        ok, reason, max_corr, collision = can_add(cand, allow_same_cluster=allow_same_cluster)
        if not ok:
            return False
        cand.max_corr_to_kept = float(max_corr)
        selected.append(cand)
        selected_exprs.add(cand.expression)
        family = cand.primary_family or primary_family(cand.expression)
        family_counts[family] = family_counts.get(family, 0) + 1
        selected_clusters[cand.cluster_id] = selected_clusters.get(cand.cluster_id, 0) + 1
        if allow_same_cluster and selected_clusters[cand.cluster_id] > 1:
            exemptions.append({
                "cluster_id": cand.cluster_id,
                "expression": cand.expression,
                "reason": "same_cluster_different_family_pairwise_below_gate",
                "max_corr_to_kept": float(max_corr),
                "collision_expression": collision,
            })
        return True

    sorted_medoids = sorted(medoids, key=lambda c: _portfolio_key(c, score_mode), reverse=True)
    for family in CORE_PORTFOLIO_FAMILIES:
        family_options = [c for c in sorted_medoids if c.primary_family == family and c.expression not in selected_exprs]
        for cand in family_options:
            if add(cand):
                break
        if len(selected) >= n:
            break

    for cand in sorted_medoids:
        if len(selected) >= n:
            break
        if cand.expression not in selected_exprs:
            add(cand)

    if len(selected) < n:
        extras = sorted(
            [c for c in candidates if c.expression in rank_cache and c.expression not in selected_exprs],
            key=lambda c: _portfolio_key(c, score_mode),
            reverse=True,
        )
        selected_cluster_families: Dict[int, set[str]] = {}
        for cand in selected:
            selected_cluster_families.setdefault(cand.cluster_id, set()).add(cand.primary_family)
        for cand in extras:
            if len(selected) >= n:
                break
            same_cluster_families = selected_cluster_families.get(cand.cluster_id, set())
            allow_same_cluster = bool(same_cluster_families and cand.primary_family not in same_cluster_families)
            if add(cand, allow_same_cluster=allow_same_cluster):
                selected_cluster_families.setdefault(cand.cluster_id, set()).add(cand.primary_family)

    strict_selected_n = len(selected)
    if len(selected) < n:
        relaxed_pool = sorted(
            [c for c in candidates if c.expression in rank_cache and c.expression not in selected_exprs],
            key=lambda c: _portfolio_key(c, score_mode),
            reverse=True,
        )
        for cand in relaxed_pool:
            if len(selected) >= n:
                break
            family = cand.primary_family or primary_family(cand.expression)
            max_corr, collision = _max_corr_to_selected(cand, selected, rank_cache)
            violates_family_max = family_max > 0 and family_counts.get(family, 0) >= family_max
            same_cluster = cand.cluster_id in selected_clusters
            cand.max_corr_to_kept = float(max_corr)
            selected.append(cand)
            selected_exprs.add(cand.expression)
            family_counts[family] = family_counts.get(family, 0) + 1
            selected_clusters[cand.cluster_id] = selected_clusters.get(cand.cluster_id, 0) + 1
            exemptions.append({
                "cluster_id": cand.cluster_id,
                "expression": cand.expression,
                "reason": "relaxed_fill_to_requested_n",
                "max_corr_to_kept": float(max_corr),
                "collision_expression": collision,
                "violates_corr_gate": bool(corr_gate < 1.0 and max_corr >= corr_gate),
                "violates_family_max": bool(violates_family_max),
                "same_cluster": bool(same_cluster),
            })

    violations: List[Dict[str, Any]] = []
    max_pair = {"abs_corr": 0.0, "a": "", "b": ""}
    for i, a in enumerate(selected):
        for b in selected[i + 1:]:
            corr = abs(_rank_corr(rank_cache[a.expression], rank_cache[b.expression]))
            if corr > max_pair["abs_corr"]:
                max_pair = {"abs_corr": float(corr), "a": a.expression, "b": b.expression}
            if corr >= corr_gate:
                violations.append({"a": a.expression, "b": b.expression, "abs_corr": float(corr)})

    selected_cluster_ids = {c.cluster_id for c in selected}
    rejected: List[Dict[str, Any]] = []
    for cand in sorted(candidates, key=lambda c: _portfolio_key(c, score_mode), reverse=True):
        if cand.expression in selected_exprs:
            continue
        if cand.expression not in rank_cache:
            reason = "eval_failed"
            max_corr, collision = 0.0, ""
        else:
            ok, reason, max_corr, collision = can_add(cand, allow_same_cluster=False)
            if ok and cand.cluster_id not in selected_cluster_ids:
                reason = "ranked_below_cut"
        rejected.append({
            "expression": cand.expression,
            "primary_family": cand.primary_family,
            "cluster_id": cand.cluster_id,
            "reason": reason,
            "max_corr_to_kept": float(max_corr),
            "collision_expression": collision,
        })

    report = {
        "requested_n": n,
        "selected_n": len(selected),
        "strict_selected_n": strict_selected_n,
        "relaxed_fill_n": max(0, len(selected) - strict_selected_n),
        "corr_gate": corr_gate,
        "score_mode": score_mode,
        "family_max": family_max,
        "family_distribution": _family_distribution(selected),
        "cluster_count": len(clusters),
        "selected_cluster_count": len(selected_cluster_ids),
        "largest_cluster_size": max((len(v) for v in clusters.values()), default=0),
        "max_pairwise_abs_corr": max_pair,
        "effective_factor_count": _effective_factor_count(selected, rank_cache),
        "correlation_violations": violations,
        "same_cluster_exemptions": exemptions,
        "selected": [
            {
                "name": f"f{i+1:03d}",
                "expression": cand.expression,
                "primary_family": cand.primary_family,
                "family_tags": list(cand.family_tags),
                "cluster_id": cand.cluster_id,
                "combined": cand.combined,
                "fitness": cand.fitness,
                "stability_ic": cand.stability_ic,
                "sign_agree": cand.sign_agree,
                "max_corr_to_kept": cand.max_corr_to_kept,
                "raw_ic": cand.raw_ic,
                "clean_ic": cand.clean_ic,
                "neutralized_ic": cand.neutralized_ic,
                "residual_ic_ratio": cand.residual_ic_ratio,
                "exposure_r2": cand.exposure_r2,
                "max_exposure_corr": cand.max_exposure_corr,
                "purify_mode": cand.purify_mode,
            }
            for i, cand in enumerate(selected)
        ],
        "rejected_similar": rejected[:200],
        "top_correlated_pairs": sorted(pair_rows, key=lambda row: row["abs_corr"], reverse=True)[:50],
    }
    return selected, report

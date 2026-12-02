"""Tensor factors: restricted-Python functions over ``(T, N)`` matrices, next to the one-line string DSL.

Candidate contract (``candidates.py`` in the agent loop directory)::

    def vol_squeeze(raw, ops, w):
        c = raw["close"]
        return ops.xs_rank(-ops.roll_std(ops.pct_change(c, 1), w))

    CANDIDATES = [
        {"fn": vol_squeeze, "name": "vol_squeeze", "family": "volatility", "hypothesis": "...",
         "orthogonality_claim": "...", "params": [{"w": 20}, {"w": 60}]},   # micro-grid: one variant per dict
    ]

The file is never executed: top-level ``def``s are cut out by source, each passes the AST whitelist and
is compiled on its own, and ``CANDIDATES`` is read as a literal. A variant is stored as the string
``tensor:{"function", "params", "source"}`` in every place that holds a DSL ``expression`` today, so
survivors, the elite pool, factor memory, exports and every downstream evaluator carry it unchanged and
replay it from source through :func:`factor_values`.
"""
from __future__ import annotations

import ast
import builtins
import json
import signal
import threading
import types
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from agent_market.freqai.expression_engine import safe_eval_expression

TENSOR_PREFIX = "tensor:"
PREFIX_TOL = 1e-12
TAMPER_SEED = 20261130
DEFAULT_TIMEOUT_S = 30.0  # wall-clock limit per variant run
RAW_META_KEYS = frozenset({"pairs", "btc_idx", "eth_idx", "dates"})


# ============================================================
# Record encoding and the shared evaluation entry
# ============================================================

def is_tensor(expr: Any) -> bool:
    return isinstance(expr, str) and expr.startswith(TENSOR_PREFIX)


_PARAM_TYPES = (bool, int, float, str, type(None))


def check_params(params: Any) -> Dict[str, Any]:
    """Params must be a flat dict of scalars: a list or dict value is one object shared by the prefix-gate runs
    and the full-panel run, so a function could carry state from one run to the next through it."""
    if not isinstance(params, Mapping):
        raise UnsafeCode("params must be a dict")
    for key, value in params.items():
        if not isinstance(key, str) or not isinstance(value, _PARAM_TYPES):
            raise UnsafeCode(f"param {key!r} must be bool, int, float, str or None, got {type(value).__name__}")
    return dict(params)


def encode(source: str, function: str, params: Mapping[str, Any]) -> str:
    payload = {"function": str(function), "params": check_params(params), "source": str(source)}
    return TENSOR_PREFIX + json.dumps(payload, sort_keys=True, separators=(",", ":"))


def tensor_record(expr: str) -> Dict[str, Any]:
    """Export form of a tensor factor: ``kind`` plus function name, params and source."""
    spec = json.loads(expr[len(TENSOR_PREFIX):])
    spec["params"] = check_params(spec.get("params") or {})
    return {"kind": "tensor", **spec}


def factor_expression(factor: Any) -> str:
    """String form of a factor given as a DSL/tensor string or an exported record."""
    if isinstance(factor, str):
        return factor.strip()
    if isinstance(factor, Mapping):
        if factor.get("kind") == "tensor":
            return encode(factor["source"], factor["function"], factor.get("params") or {})
        return str(factor.get("expression") or factor.get("formula") or "").strip()
    return str(getattr(factor, "expression", "") or "").strip()


def _raw_columns(tree: ast.AST, params: Optional[Mapping[str, Any]] = None, *, strict: bool = True) -> set[str]:
    """Resolve and validate every ``raw[col]`` / ``raw.get(col[, default])`` read in a tensor function.

    ``raw`` (the first parameter) may not be reassigned, shadowed, or passed around, and every key read from
    it must be either a string literal or an unmodified string parameter in ``params``.
    """
    fn = tree.body[0] if tree.body and isinstance(tree.body[0], ast.FunctionDef) else None
    if fn is None:
        return set()
    pos = fn.args.posonlyargs + fn.args.args
    if len(pos) < 2 or fn.args.vararg is not None:
        if strict:
            raise UnsafeCode("tensor function must take (raw, ops, ...) without *args")
        return set()
    raw_name = pos[0].arg
    param_names = {a.arg for a in (*pos[1:], *fn.args.kwonlyargs)}
    bound = {
        n.id for s in fn.body for n in ast.walk(s)
        if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)
    } | {
        n.name for s in fn.body for n in ast.walk(s) if isinstance(n, ast.FunctionDef)
    } | {
        a.arg for s in fn.body for n in ast.walk(s) if isinstance(n, (ast.Lambda, ast.FunctionDef))
        for a in (*n.args.posonlyargs, *n.args.args, *n.args.kwonlyargs,
                  *([n.args.vararg] if n.args.vararg else []), *([n.args.kwarg] if n.args.kwarg else []))
    }
    if raw_name in bound:
        if strict:
            raise UnsafeCode(f"{raw_name!r} may not be reassigned or shadowed")
        return set()
    allowed_raw: set[int] = set()
    key_nodes: List[ast.AST] = []
    for s in fn.body:
        for node in ast.walk(s):
            if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                    and node.value.id == raw_name and isinstance(node.ctx, ast.Load)):
                allowed_raw.add(id(node.value))
                key_nodes.append(node.slice)
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and isinstance(node.func.value, ast.Name) and node.func.value.id == raw_name
                  and node.func.attr == "get" and 1 <= len(node.args) <= 2 and not node.keywords):
                allowed_raw.add(id(node.func.value))
                key_nodes.append(node.args[0])
    if any(isinstance(n, ast.Name) and n.id == raw_name and id(n) not in allowed_raw
           for s in fn.body for n in ast.walk(s)):
        if strict:
            raise UnsafeCode(f"{raw_name!r} may only be read via {raw_name}[col] or {raw_name}.get(col[, default])")
        return set()
    cols: set[str] = set()
    for key in key_nodes:
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            val = key.value
        elif isinstance(key, ast.Name) and key.id in param_names and key.id not in bound:
            if params is None:
                continue
            raw_val = params.get(key.id)
            if not isinstance(raw_val, str):
                if strict:
                    raise UnsafeCode(f"{raw_name}[{key.id}] requires string param {key.id!r} in params")
                continue
            val = raw_val
        else:
            if strict:
                raise UnsafeCode(f"{raw_name}[...] key must be a string literal or an unmodified string param")
            continue
        if val.startswith("__"):
            if strict:
                raise UnsafeCode(f"disallowed column name: {val}")
            continue
        cols.add(val)
    return cols - RAW_META_KEYS


def referenced_columns(expr: str) -> set[str]:
    """Panel columns a tensor factor reads via ``raw[col]`` or ``raw.get(col)`` (literal or unmodified string param)."""
    spec = tensor_record(expr)
    return _raw_columns(ast.parse(spec["source"]), spec["params"], strict=False)


def factor_values(panel: pd.DataFrame, factor: Any) -> pd.Series:
    """The one evaluator from a factor (DSL string, tensor string or record) to values aligned to ``panel``.

    DSL expressions run per pair (rolling windows stay inside a pair); tensor factors run once on the
    ``(T, N)`` matrices of the whole panel. A tensor source is re-checked by the AST guard on load.
    """
    expr = factor_expression(factor)
    if is_tensor(expr):
        spec = tensor_record(expr)
        _raw_columns(ast.parse(spec["source"]), spec["params"], strict=True)
        fn = compile_function(spec["source"], spec["function"])
        raw, t_codes, p_codes = panel_to_raw(panel)
        values = np.asarray(fn(raw, OPS, **spec["params"]), dtype=np.float64)
        expected = (len(raw["dates"]), len(raw["pairs"]))
        if values.shape != expected:
            raise ValueError(f"tensor factor returned shape {values.shape}, expected {expected}")
        out = pd.Series(values[t_codes, p_codes], index=panel.index, dtype="float64")
        return out.replace([np.inf, -np.inf], np.nan)
    out = pd.Series(np.nan, index=panel.index, dtype="float64")
    for _, idx in panel.groupby("__pair__", sort=False).groups.items():
        sub = panel.loc[idx]
        out.loc[idx] = np.asarray(safe_eval_expression(expr, sub), dtype=np.float64)
    return out.replace([np.inf, -np.inf], np.nan)


LOOKBACK_PROBE_ROWS = 4000
LOOKBACK_PROBE_CUT = 1000  # W(f) is measured up to LOOKBACK_PROBE_ROWS - LOOKBACK_PROBE_CUT bars
LOOKBACK_PROBE_PAIRS = 16  # enough pairs that cross-sectional z-scores reach the thresholds real panels do
LOOKBACK_TOL = 1e-9  # relative and absolute
IIR_TAIL = 1e-12  # an ewm / event_ewm counts the bars until the weight left on older history is below this
STATIC_PROBE_ROWS = 64


def _probe_raw(columns: set[str], seed: int, positive: bool) -> Mapping[str, Any]:
    """Fixed synthetic (T, N) panel: OHLCV as random walks, other columns heavy-tailed signed noise on scales from
    1e-6 to 1e9 (``positive``: every column a positive random walk instead)."""
    rng = np.random.default_rng(seed)
    shape = (LOOKBACK_PROBE_ROWS, LOOKBACK_PROBE_PAIRS)
    walk = lambda: 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, shape), axis=0))  # noqa: E731
    raw: Dict[str, Any] = {}
    for col in sorted(columns | {"open", "high", "low", "close", "volume"}):
        if positive or col in {"open", "high", "low", "close", "volume"}:
            raw[col] = _frozen(walk())
        else:
            raw[col] = _frozen(rng.standard_t(2, shape) * 10.0 ** rng.uniform(-6.0, 9.0, (1, shape[1])))
    raw["pairs"] = ("BTC/USDT:USDT", "ETH/USDT:USDT", *(f"P{i}/USDT:USDT" for i in range(2, shape[1])))
    raw["btc_idx"], raw["eth_idx"] = 0, 1
    raw["dates"] = tuple(pd.date_range("2020-01-01", periods=LOOKBACK_PROBE_ROWS, freq="4h", tz="UTC"))
    return types.MappingProxyType(raw)


def _iir_bars(per_bar_decay: float) -> int:
    """Bars until ``per_bar_decay ** k`` falls below IIR_TAIL."""
    return int(np.ceil(np.log(IIR_TAIL) / np.log(per_bar_decay))) if 0.0 < per_bar_decay < 1.0 else 0


class _Lagged(np.ndarray):
    """An array that carries ``lb``, a bound on the bars of history behind its values, through numpy calls."""

    lb = 0

    def __array_finalize__(self, obj: Any) -> None:
        self.lb = getattr(obj, "lb", 0)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        lb = _lb((inputs, kwargs))
        return _tag(getattr(ufunc, method)(*_plain(inputs), **_plain(kwargs)), lb)

    def __array_function__(self, func, types_, args, kwargs):
        lb = _lb((args, kwargs))
        return _tag(func(*_plain(args), **_plain(kwargs)), lb)


def _lb(x: Any) -> int:
    if isinstance(x, _Lagged):
        return int(x.lb)
    if isinstance(x, (list, tuple)):
        return max((_lb(v) for v in x), default=0)
    if isinstance(x, Mapping):
        return max((_lb(v) for v in x.values()), default=0)
    return 0


def _plain(x: Any) -> Any:
    if isinstance(x, _Lagged):
        return x.view(np.ndarray)
    if isinstance(x, tuple):
        return tuple(_plain(v) for v in x)
    if isinstance(x, list):
        return [_plain(v) for v in x]
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    return x


def _tag(x: Any, lb: int) -> Any:
    if isinstance(x, np.ndarray) and x.ndim > 0:
        out = x.view(_Lagged)
        out.lb = int(lb)
        return out
    if isinstance(x, tuple):
        return tuple(_tag(v, lb) for v in x)
    return x


def _static_ops() -> types.SimpleNamespace:
    """OPS whose results carry ``lb`` = the inputs' ``lb`` plus the op's own window (an ewm's IIR tail included)."""
    import inspect

    window = lambda a: int(a["w"]) - 1  # noqa: E731
    lag = lambda a: int(a["n"])  # noqa: E731
    extra = {
        **dict.fromkeys(("roll_mean", "roll_std", "roll_sum", "roll_max", "roll_min", "decay_linear", "ts_z",
                         "robust_z"), window),
        "shift": lag, "diff": lag, "pct_change": lag,
        "ewm": lambda a: _iir_bars(1.0 - 2.0 / (float(a["span"]) + 1.0)),
        "event_ewm": lambda a: _iir_bars(0.5 ** (1.0 / float(a["halflife"]))),
        "btc_lead_resid": lambda a: int(a["w"]) - 1 + int(a["lag"]),
    }

    def wrap(name: str, fn: Callable) -> Callable:
        sig = inspect.signature(fn)

        def run(*args, **kwargs):
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            own = extra.get(name, lambda a: 0)({k: _plain(v) for k, v in bound.arguments.items()})
            return _tag(fn(*_plain(args), **_plain(kwargs)), _lb(bound.arguments) + max(0, own))

        return run

    return types.SimpleNamespace(**{name: wrap(name, fn) for name, fn in vars(OPS).items()})


def static_lookback_bars(expr: str) -> Optional[int]:
    """W(f) bound from the ops it calls: nested windows add up, an ewm counts its IIR tail to IIR_TAIL. None when
    the function cannot run on the small probe. Blind to history read by hand (slicing, Python loops):
    :func:`lookback_bars` adds the measured W for those."""
    spec = tensor_record(expr)
    raw = _probe_raw(referenced_columns(expr), TAMPER_SEED, False)
    tagged = {k: (_tag(np.asarray(v[:STATIC_PROBE_ROWS]), 0) if isinstance(v, np.ndarray) else v)
              for k, v in raw.items()}
    tagged["dates"] = raw["dates"][:STATIC_PROBE_ROWS]
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            out = compile_function(spec["source"], spec["function"])(
                types.MappingProxyType(tagged), _static_ops(), **spec["params"])
    except Exception:  # noqa: BLE001 - agent code may raise anything; the measured W still applies
        return None
    return _lb(out)


def lookback_bars(expr: str) -> int:
    """W(f): bars of history a tensor factor reads before the bar it scores, so that evaluating it on
    ``[t0 - W, T]`` gives the same values from ``t0`` on as evaluating it on the full history.

    The larger of :func:`static_lookback_bars` (op windows and IIR tails, summed through nesting) and a measured
    W: ``f`` runs on two fixed synthetic 16-pair panels and on the same panels without their first
    ``LOOKBACK_PROBE_CUT`` rows; the measured W is the number of rows after the cut where the two still differ
    (relative and absolute tolerance 1e-9, or a different NaN mask). Memory that never dies out (cumsum, state
    since the first row) returns the probe length, ``LOOKBACK_PROBE_ROWS - LOOKBACK_PROBE_CUT``.
    """
    # shortcut: the measured part runs on synthetic data, so history read by hand that only shows on real values
    # can be underestimated; the truncation check on the real pre-holdout panel (exp3 `lookback_check`) is the
    # test, upgrade to a per-panel measurement if it fails
    spec = tensor_record(expr)
    cols = referenced_columns(expr)
    worst = 0
    for seed, positive in ((TAMPER_SEED, False), (TAMPER_SEED + 1, True)):
        raw = _probe_raw(cols, seed, positive)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            full = np.asarray(compile_function(spec["source"], spec["function"])(raw, OPS, **spec["params"]),
                              dtype=np.float64)[LOOKBACK_PROBE_CUT:]
            cut = np.asarray(compile_function(spec["source"], spec["function"])(
                slice_rows(raw, LOOKBACK_PROBE_CUT), OPS, **spec["params"]), dtype=np.float64)
        differs = ~np.isclose(full, cut, rtol=LOOKBACK_TOL, atol=LOOKBACK_TOL, equal_nan=True).all(axis=1)
        if differs.any():
            worst = max(worst, int(np.flatnonzero(differs)[-1]) + 1)
    return max(worst, static_lookback_bars(expr) or 0)


def panel_to_raw(panel: pd.DataFrame) -> Tuple[Mapping[str, Any], np.ndarray, np.ndarray]:
    """Read-only ``(T, N)`` float64 matrix per numeric panel column on the union date grid (NaN = no bar).

    Returns ``(raw, t_codes, p_codes)`` so ``matrix[t_codes, p_codes]`` maps back to panel rows. Columns
    starting with ``__`` (labels, pair key) are never exposed.
    """
    dates, pairs, t_codes, p_codes = grid_codes(panel)
    shape = (len(dates), len(pairs))
    raw: Dict[str, Any] = {}
    for col in panel.columns:
        if col == "date" or str(col).startswith("__") or not pd.api.types.is_numeric_dtype(panel[col]):
            continue
        mat = np.full(shape, np.nan)
        mat[t_codes, p_codes] = panel[col].to_numpy(dtype=np.float64, na_value=np.nan)
        mat.flags.writeable = False
        raw[str(col)] = mat
    bases = [str(p).split("/")[0] for p in pairs]
    raw["pairs"] = tuple(str(p) for p in pairs)
    raw["btc_idx"] = bases.index("BTC") if "BTC" in bases else None
    raw["eth_idx"] = bases.index("ETH") if "ETH" in bases else None
    raw["dates"] = tuple(pd.DatetimeIndex(dates, tz="UTC"))
    return types.MappingProxyType(raw), t_codes, p_codes


def grid_codes(panel: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sorted union dates, sorted pairs and each panel row's (t, n) cell on that grid."""
    dates, t_codes = np.unique(pd.to_datetime(panel["date"], utc=True).to_numpy(), return_inverse=True)
    pairs, p_codes = np.unique(panel["__pair__"].astype(str).to_numpy(), return_inverse=True)
    return dates, pairs, t_codes, p_codes


def slice_rows(raw: Mapping[str, Any], start: int) -> Mapping[str, Any]:
    """Read-only copy of ``raw`` from row ``start`` on (history before ``start`` dropped)."""
    out = {k: (_frozen(v[start:]) if isinstance(v, np.ndarray) else v) for k, v in raw.items()}
    out["dates"] = raw["dates"][start:]
    return types.MappingProxyType(out)


def slice_raw(raw: Mapping[str, Any], t: int) -> Mapping[str, Any]:
    """Read-only copy of the first ``t`` rows: no view (``.base``) leads back to the full matrices."""
    out = {k: (_frozen(v[:t]) if isinstance(v, np.ndarray) else v) for k, v in raw.items()}
    out["dates"] = raw["dates"][:t]
    return types.MappingProxyType(out)


# ============================================================
# Causal, vectorised, NaN-aware operator library
# ============================================================
# Time-axis ops follow the DSL (pandas rolling with min_periods == window), so a DSL factor and its
# tensor rewrite agree column by column.

def _frozen(a: np.ndarray) -> np.ndarray:
    a = a.copy()
    a.flags.writeable = False
    return a


def _f64(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def _df(x: Any) -> pd.DataFrame:
    a = _f64(x)
    return pd.DataFrame(a.reshape(len(a), -1))


def _out(frame: pd.DataFrame, like: Any) -> np.ndarray:
    return frame.to_numpy(dtype=np.float64).reshape(np.shape(like))


def _window(w: Any) -> int:
    w = int(w)
    if w <= 0:
        raise ValueError("window must be > 0")
    return w


def _per_window(x: Any, w: Any, reduce: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Reduce each trailing window on its own values only (NaN in the window -> NaN), so the result at t
    never depends on where the series starts; pandas' running sums leave ~1e-10 start-dependent noise."""
    w = _window(w)
    a = _f64(x)
    out = np.full(a.shape, np.nan)
    if len(a) >= w:
        win = sliding_window_view(a, w, axis=0)
        step = max(1, 4_000_000 // max(1, win[0].size))  # bounds the two-pass std temporaries
        for s in range(0, len(win), step):
            out[w - 1 + s:w - 1 + s + step] = reduce(win[s:s + step])
    return out


def roll_mean(x, w):
    return _per_window(x, w, lambda v: v.mean(axis=-1))


def roll_std(x, w):
    return _per_window(x, w, lambda v: v.std(axis=-1))


def roll_sum(x, w):
    return _per_window(x, w, lambda v: v.sum(axis=-1))


def roll_max(x, w):
    return _out(_df(x).rolling(_window(w)).max(), x)


def roll_min(x, w):
    return _out(_df(x).rolling(_window(w)).min(), x)


def ewm(x, span):
    return _out(_df(x).ewm(span=int(span), adjust=False).mean(), x)


def ts_z(x, w):
    return (_f64(x) - roll_mean(x, w)) / (roll_std(x, w) + 1e-9)


def _windows(x: Any, w: int) -> Tuple[np.ndarray, np.ndarray]:
    """(T-w+1, ..., w) trailing windows and a mask of windows without NaN (pandas min_periods == w)."""
    win = sliding_window_view(_f64(x), w, axis=0)
    return win, ~np.isnan(win).any(axis=-1)


def decay_linear(x, w):
    w = _window(w)
    a = _f64(x)
    out = np.full(a.shape, np.nan)
    if len(a) >= w:
        weights = np.arange(1.0, w + 1.0)
        win, full = _windows(a, w)
        out[w - 1:] = np.where(full, (win * weights).sum(axis=-1) / weights.sum(), np.nan)
    return out


def robust_z(x, w):
    w = _window(w)
    a = _f64(x)
    med = _out(_df(a).rolling(w).median(), a)
    mad = np.full(a.shape, np.nan)
    if len(a) >= w:
        win, full = _windows(a, w)
        with np.errstate(invalid="ignore"):
            m = np.median(np.abs(win - np.median(win, axis=-1, keepdims=True)), axis=-1)
        mad[w - 1:] = np.where(full, m, np.nan)
    return (a - med) / (1.4826 * mad + 1e-9)


def shift(x, n=1):
    n = int(n)
    if n < 0:
        raise ValueError("shift n must be >= 0 (no lookahead)")
    a = _f64(x)
    out = np.full(a.shape, np.nan)
    if n < len(a):
        out[n:] = a[: len(a) - n]
    return out


def diff(x, n=1):
    if int(n) <= 0:
        raise ValueError("diff n must be > 0")
    return _f64(x) - shift(x, n)


def pct_change(x, n=1):
    if int(n) <= 0:
        raise ValueError("pct_change n must be > 0")
    with warnings.catch_warnings():  # same implicit pad as the DSL's Series.pct_change
        warnings.simplefilter("ignore", FutureWarning)
        return _out(_df(x).pct_change(periods=int(n)), x)


def event_ewm(event, halflife):
    """Decaying state after an event: resets to the event value where ``event != 0``, else decays.

    NaN counts as no event; the state starts at 0.
    """
    e = np.nan_to_num(_f64(event), nan=0.0, posinf=0.0, neginf=0.0)
    decay = 0.5 ** (1.0 / float(halflife))
    out = np.empty(e.shape)
    state = np.zeros(e.shape[1:])
    for t in range(len(e)):
        state = np.where(e[t] != 0.0, e[t], state * decay)
        out[t] = state
    return out


def _row_nan(fn, a: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return fn(a, axis=1, keepdims=True)


def xs_rank(x):
    a = _f64(x)
    return a if a.size == 0 else pd.DataFrame(a).rank(axis=1, method="average", pct=True).to_numpy()


def xs_demean(x):
    a = _f64(x)
    return a - _row_nan(np.nanmean, a)


def xs_zscore(x):
    a = _f64(x)
    centered = a - _row_nan(np.nanmean, a)
    return centered / (np.sqrt(_row_nan(np.nanmean, centered ** 2)) + 1e-9)


def xs_median(x):
    a = _f64(x)
    return np.broadcast_to(_row_nan(np.nanmedian, a), a.shape).copy()


def btc_lead_resid(x, btc_idx, w, lag=1):
    """Residual of each pair after a rolling-beta fit on BTC's same series ``lag`` (>= 0) bars earlier."""
    a = _f64(x)
    b = np.broadcast_to(shift(a[:, int(btc_idx)], lag)[:, None], a.shape)
    mx, mb = roll_mean(a, w), roll_mean(b, w)
    beta = (roll_mean(a * b, w) - mx * mb) / (roll_mean(b * b, w) - mb * mb + 1e-12)
    return a - beta * b


OPS = types.SimpleNamespace(
    roll_mean=roll_mean, roll_std=roll_std, roll_sum=roll_sum, roll_max=roll_max, roll_min=roll_min,
    ewm=ewm, decay_linear=decay_linear, ts_z=ts_z, robust_z=robust_z, shift=shift, diff=diff,
    pct_change=pct_change, event_ewm=event_ewm, xs_rank=xs_rank, xs_zscore=xs_zscore, xs_demean=xs_demean,
    xs_median=xs_median, btc_lead_resid=btc_lead_resid,
)
OPS_SIGNATURES = (
    "roll_mean(x, w)", "roll_std(x, w)", "roll_sum(x, w)", "roll_max(x, w)", "roll_min(x, w)", "ewm(x, span)",
    "decay_linear(x, w)", "ts_z(x, w)", "robust_z(x, w)", "shift(x, n>=0)", "diff(x, n=1)", "pct_change(x, n=1)",
    "event_ewm(event, halflife)", "xs_rank(x)", "xs_zscore(x)", "xs_demean(x)", "xs_median(x)",
    "btc_lead_resid(x, btc_idx, w, lag=1)",
)

_NP_NAMES = (
    "abs", "arange", "clip", "cumsum", "exp", "expm1", "fmax", "fmin", "full", "full_like", "isfinite", "isnan",
    "log", "log1p", "maximum", "minimum", "nan_to_num", "nanmax", "nanmean", "nanmedian", "nanmin", "nanstd",
    "nansum", "ones_like", "power", "roll", "sign", "sqrt", "square", "tanh", "where", "zeros_like",
)
NP = types.SimpleNamespace(**{name: getattr(np, name) for name in _NP_NAMES}, nan=np.nan, inf=np.inf, pi=np.pi)


# ============================================================
# AST whitelist
# ============================================================
# shortcut: this whitelist is a guard against accidental I/O, imports and lookahead-prone tricks in
# agent-written code, NOT a security boundary (numpy arrays still expose attributes); run only code
# from your own agents, and move to a sandboxed subprocess if untrusted code ever has to run.

_ALLOWED_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.AugAssign, ast.Expr,
    ast.If, ast.For, ast.While, ast.Break, ast.Continue, ast.Pass, ast.Name, ast.Load, ast.Store,
    ast.Constant, ast.Attribute, ast.Subscript, ast.Slice, ast.Tuple, ast.List, ast.Dict, ast.ListComp,
    ast.DictComp, ast.GeneratorExp, ast.comprehension, ast.IfExp, ast.BoolOp, ast.And, ast.Or, ast.BinOp,
    ast.UnaryOp, ast.Compare, ast.Call, ast.keyword, ast.Lambda, ast.Starred, ast.operator, ast.unaryop,
    ast.cmpop,
)
_FORBIDDEN_NAMES = frozenset({
    "open", "eval", "exec", "compile", "getattr", "setattr", "delattr", "globals", "locals", "vars",
    "__import__", "input", "breakpoint", "memoryview", "type", "object", "super",
})
# ndarray attributes that reach the full matrix behind a slice or make a read-only input writable
_FORBIDDEN_ATTRS = frozenset({"base", "flags", "setflags", "ctypes", "data"})
_SAFE_BUILTINS = {
    name: getattr(builtins, name)
    for name in ("abs", "bool", "dict", "enumerate", "float", "int", "len", "list", "max", "min", "range",
                 "round", "sum", "tuple", "zip")
}


class UnsafeCode(ValueError):
    """Agent source rejected by the AST whitelist."""


def check_ast(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise UnsafeCode(f"disallowed syntax: {type(node).__name__}")
        for ident in (getattr(node, "id", None), getattr(node, "attr", None), getattr(node, "arg", None),
                      node.name if isinstance(node, ast.FunctionDef) else None):
            if isinstance(ident, str) and ("__" in ident or ident in _FORBIDDEN_NAMES):
                raise UnsafeCode(f"disallowed name: {ident}")
        if isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_ATTRS:
            raise UnsafeCode(f"disallowed attribute: {node.attr}")
        if isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
            raise UnsafeCode("attribute assignment is not allowed")
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            raise UnsafeCode("decorators are not allowed")
        # a default value lives on the function object: a mutable one could carry state between the
        # prefix-gate runs and the full-panel run
        if isinstance(node, ast.arguments) and (node.defaults or any(d is not None for d in node.kw_defaults)):
            raise UnsafeCode("parameter default values are not allowed: pass every value in params")
    _raw_columns(tree, strict=True)


def compile_function(source: str, name: str):
    """Compile one self-contained top-level ``def`` after the AST check, in a fresh restricted namespace.

    Not cached: every call gets a new function object, so no state survives from one run to the next.
    """
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != name:
        raise UnsafeCode(f"source must be exactly one top-level def {name}(raw, ops, **params)")
    check_ast(tree)
    namespace = {"__builtins__": dict(_SAFE_BUILTINS), "np": NP, "ops": OPS}
    exec(compile(tree, f"<tensor:{name}>", "exec"), namespace)  # noqa: S102 - AST-checked source
    return namespace[name]


def load_candidates(path: str | Path) -> List[Dict[str, Any]]:
    """Parse ``candidates.py`` without executing it; one row per (function, params) variant."""
    text = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(text)
    sources: Dict[str, str] = {}
    entries: Optional[ast.AST] = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            sources[node.name] = ast.get_source_segment(text, node) or ""
        elif isinstance(node, ast.Assign) and [getattr(t, "id", "") for t in node.targets] == ["CANDIDATES"]:
            entries = node.value
        elif not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):  # docstring
            raise UnsafeCode(f"{path}: only top-level defs and one CANDIDATES = [...] are allowed "
                             f"(line {node.lineno}: {type(node).__name__})")
    if not isinstance(entries, ast.List):
        raise ValueError(f"{path}: missing CANDIDATES = [ {{...}}, ... ]")
    rows: List[Dict[str, Any]] = []
    for i, entry in enumerate(entries.elts):
        if not isinstance(entry, ast.Dict) or any(not isinstance(k, ast.Constant) for k in entry.keys):
            raise ValueError(f"{path}: CANDIDATES[{i}] must be a dict literal")
        meta = {k.value: v for k, v in zip(entry.keys, entry.values)}
        fn = meta.pop("fn", None)
        if not isinstance(fn, ast.Name) or fn.id not in sources:
            raise ValueError(f"{path}: CANDIDATES[{i}] needs 'fn': <a top-level def in this file>")
        info = {k: ast.literal_eval(v) for k, v in meta.items()}
        grid = info.get("params") or [{}]
        grid = [grid] if isinstance(grid, dict) else list(grid)
        name = str(info.get("name") or fn.id)
        for j, params in enumerate(grid):
            if not isinstance(params, dict):
                raise ValueError(f"{path}: CANDIDATES[{i}] params must be a dict or a list of dicts")
            check_params(params)
            rows.append({
                "name": name if len(grid) == 1 else f"{name}_{j}",
                "family": str(info.get("family") or ""), "hypothesis": str(info.get("hypothesis") or ""),
                "orthogonality_claim": str(info.get("orthogonality_claim") or ""),
                "function": fn.id, "params": params, "expression": encode(sources[fn.id], fn.id, params),
            })
    return rows


# ============================================================
# Running candidates: output checks, wall-clock limit, prefix-invariance gate
# ============================================================

@contextmanager
def time_limit(seconds: float) -> Iterator[None]:
    """SIGALRM wall-clock limit for agent code (main thread only; elsewhere it is a no-op)."""
    if seconds <= 0 or threading.current_thread() is not threading.main_thread():
        yield
        return

    def _expire(signum, frame):  # noqa: ARG001
        raise TimeoutError(f"tensor candidate exceeded the {seconds:g}s wall-clock limit")

    previous = signal.signal(signal.SIGALRM, _expire)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def output_problem(out: Any, shape: Tuple[int, int]) -> Optional[str]:
    if not isinstance(out, np.ndarray):
        return "non_array_output"
    if out.shape != shape:
        return "wrong_shape"
    if out.dtype.kind != "f":
        return "non_float_output"
    if np.isinf(out).any():
        return "inf_output"
    return None


def _tampered(raw: Mapping[str, Any], t: int, seed: int) -> Mapping[str, Any]:
    rng = np.random.default_rng(seed)
    out = dict(raw)
    for key, value in raw.items():
        if isinstance(value, np.ndarray) and value.ndim == 2:
            arr = value.copy()
            tail = arr[t:].shape
            arr[t:] = rng.choice([-1.0, 1.0], size=tail) * 10.0 ** rng.uniform(3.0, 9.0, size=tail)
            arr.flags.writeable = False
            out[key] = arr
    return types.MappingProxyType(out)


def cut_points(n_rows: int) -> Tuple[int, int, int]:
    """Two interior cuts plus one at 0.9T, so a branch that only peeks in the last part of the panel is seen."""
    return max(1, n_rows // 3), max(2, (2 * n_rows) // 3), max(3, (9 * n_rows) // 10)


def tampered_views(raw: Mapping[str, Any]) -> Dict[int, Mapping[str, Any]]:
    """The tampered copy of ``raw`` for each cut; build once per panel and reuse for every variant."""
    return {t: _tampered(raw, t, TAMPER_SEED + t) for t in cut_points(len(raw["dates"]))}


def prefix_violation(fn, raw: Mapping[str, Any], params: Mapping[str, Any],
                     tampered: Optional[Mapping[int, Mapping[str, Any]]] = None) -> Optional[str]:
    """``lookahead_violation`` when the past of ``fn``'s output changes after the future inputs are tampered
    with, an :func:`output_problem` reason when a cut run returns a bad array, else None.

    Deterministic cuts from :func:`cut_points`: ``f(raw[:t])`` must match ``f(tampered)[:t]`` (same NaN
    mask, max abs diff < 1e-12). Each run gets fresh read-only copies, and ``fn`` can hold no state (no
    default values, no cache), so nothing one run sees can reach another. Three cuts are a test, not a
    proof of causality.
    """
    tampered = tampered or tampered_views(raw)
    for t in cut_points(len(raw["dates"])):
        a = fn(slice_raw(raw, t), OPS, **params)
        b = fn(slice_raw(tampered[t], len(raw["dates"])), OPS, **params)
        problem = output_problem(a, (t, len(raw["pairs"]))) or output_problem(b, (len(raw["dates"]), len(raw["pairs"])))
        if problem:
            return problem
        a, b = a.astype(np.float64), b[:t].astype(np.float64)
        na, nb = ~np.isfinite(a), ~np.isfinite(b)
        if not np.array_equal(na, nb) or not np.array_equal(a[na], b[nb], equal_nan=True):
            return "lookahead_violation"
        if na.all():
            continue
        if float(np.max(np.abs(a[~na] - b[~nb]))) >= PREFIX_TOL:
            return "lookahead_violation"
    return None


def run_variant(source: str, function: str, params: Mapping[str, Any], raw: Mapping[str, Any], *,
                timeout: float = DEFAULT_TIMEOUT_S, tampered: Optional[Mapping[int, Mapping[str, Any]]] = None,
                ) -> Tuple[Optional[np.ndarray], List[str], str]:
    """AST check, prefix gate, then full evaluation and output checks for one variant.

    The prefix gate runs first and each run uses its own compile of the source, so the full-panel run
    cannot hand anything to the runs on cut or tampered rows.

    Returns ``(values, rejection_reasons, detail)``; values is None when the variant is rejected.
    ``tampered`` is :func:`tampered_views` of ``raw``, passed in when many variants share one panel.
    """
    shape = (len(raw["dates"]), len(raw["pairs"]))
    try:
        params = check_params(params)
        _raw_columns(ast.parse(source), params, strict=True)
        compile_function(source, function)
    except (UnsafeCode, SyntaxError) as exc:
        return None, ["unsafe_code"], str(exc)[:240]
    try:
        with time_limit(timeout), warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            problem = prefix_violation(compile_function(source, function), raw, params, tampered)
            if problem == "lookahead_violation":
                return None, [problem], "past values changed when future rows were tampered"
            if problem:
                return None, [problem], f"output must be a float ndarray of shape {shape} without inf"
            out = compile_function(source, function)(raw, OPS, **params)
            problem = output_problem(out, shape)
            if problem:
                return None, [problem], f"output must be a float ndarray of shape {shape} without inf"
    except TimeoutError as exc:
        return None, ["timeout"], str(exc)
    except Exception as exc:  # noqa: BLE001 - agent code may raise anything
        return None, ["runtime_error"], f"{type(exc).__name__}: {exc}"[:240]
    return np.asarray(out, dtype=np.float64), [], ""

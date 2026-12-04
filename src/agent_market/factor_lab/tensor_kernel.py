"""Batch scoring of ``(T, N)`` factor matrices, equal to ``mining.eval_ic``'s purified composite path.

The reference (``mining.eval_ic`` -> ``factor_versions`` -> ``purification.apply_purification`` ->
``mining_eval._eval_composite_series`` for raw/clean/neutralized) is replayed in vectorised form:

* factor-independent parts are built once and cached to disk: the exposure matrix in panel row order,
  its per-date standardised ``(T, N, K)`` form used by the balanced ridge, and the 128 sampled dates of
  the exposure-correlation diagnostic;
* the factor-dependent exposure subset (``_global_exposure_subset``: top-|corr| columns on the factor's
  own valid rows) is computed exactly per candidate, with one batched GEMM over all candidates.

Panels or configs the kernel does not replay (unbalanced panels, clean/off purification, non-default
winsorise/standardise) go through ``mining.eval_ic`` itself; :attr:`TensorKernel.reason` says why.
"""
from __future__ import annotations

import hashlib
import json
import time
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import fitness as F
from . import mining
from . import tensor_factor
from .agent_probe import pool_collision
from .cache import panel_fingerprint
from .mining_state import MiningConfig
from .purification import _sample_group_items, build_exposure_frame, build_lean_exposures, neutralize_xs, normalize_basis

KERNEL_VERSION = "tensor-kernel-v2"


def unsupported_reason(panel: pd.DataFrame, cfg: MiningConfig) -> str:
    """Empty when the kernel replays the reference exactly for this panel/config, else why not."""
    pcfg = mining._purify_config(cfg)  # noqa: SLF001
    if not mining._is_composite_eval_mode(cfg):  # noqa: SLF001
        return "eval_mode is not composite"
    if pcfg.mode not in {"neutralized", "blend"}:
        return f"purify mode {pcfg.mode!r}"
    if (pcfg.winsor, pcfg.standardize, pcfg.neutralize) not in {("mad", "zscore", "ridge"), ("mad", "zscore", "ols")}:
        return "non-default winsorise/standardise/neutralise"
    try:
        normalize_basis(getattr(pcfg, "basis", "lean_k2"))
    except ValueError as exc:
        return str(exc)
    n_rows = len(panel)
    t_count, p_count = panel["date"].nunique(), panel["__pair__"].nunique()
    if p_count < 3 or t_count * p_count > max(n_rows * 2, n_rows + p_count):
        return "panel is not near-rectangular (reference neutralises date by date)"
    if panel.duplicated(["date", "__pair__"]).any():
        return "duplicate (date, pair) rows"
    return ""


# ============================================================
# Vectorised building blocks
# ============================================================

@contextmanager
def _quiet() -> Iterator[None]:
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def _row_median(x: np.ndarray) -> np.ndarray:
    """NaN-skipping median along the last axis (NaN where a row has no value), keepdims."""
    srt = np.sort(x, axis=-1)
    cnt = np.sum(~np.isnan(x), axis=-1, keepdims=True)
    lo = np.take_along_axis(srt, np.maximum((cnt - 1) // 2, 0), axis=-1)
    hi = np.take_along_axis(srt, np.maximum(cnt // 2, 0), axis=-1)
    return np.where(cnt > 0, (lo + hi) / 2.0, np.nan)


def _group_mean(x: np.ndarray, order: np.ndarray) -> np.ndarray:
    """pandas ``groupby(date).transform("mean")`` bit for bit: Kahan sum over each date's rows in panel order.

    ``order`` (T, N) lists each date's grid columns by panel row position; keepdims result.
    """
    xo = np.take_along_axis(x, np.broadcast_to(order, x.shape), axis=-1)
    total = np.zeros(x.shape[:-1])
    comp = np.zeros(x.shape[:-1])
    count = np.zeros(x.shape[:-1])
    for j in range(xo.shape[-1]):
        v = xo[..., j]
        ok = ~np.isnan(v)
        y = v - comp
        t = total + y
        c = t - total - y
        comp = np.where(ok, np.where(np.isnan(c), 0.0, c), comp)
        total = np.where(ok, t, total)
        count += ok
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan)[..., None]


def _avg_ranks(x: np.ndarray, valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Average ranks (1-based, ties averaged) along axis 1 over ``valid`` cells (NaN elsewhere), and
    whether every valid cell of a row is tied."""
    key = np.where(valid, x, np.inf)
    order = np.argsort(key, axis=1)
    sk = np.take_along_axis(key, order, axis=1)
    first, last = _tie_bounds(sk)
    ranks = np.empty(sk.shape)
    np.put_along_axis(ranks, order, (first + last) / 2.0 + 1.0, axis=1)
    n = valid.sum(axis=1)
    tied = (n > 0) & (sk[:, 0] == sk[np.arange(len(sk)), np.maximum(n - 1, 0)])
    return np.where(valid, ranks, np.nan), tied


def _tie_bounds(sorted_key: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    length = sorted_key.shape[1]
    pos = np.arange(length)
    start = np.ones(sorted_key.shape, dtype=bool)
    start[:, 1:] = sorted_key[:, 1:] != sorted_key[:, :-1]
    stop = np.ones(sorted_key.shape, dtype=bool)
    stop[:, :-1] = start[:, 1:]
    first = np.maximum.accumulate(np.where(start, pos, 0), axis=1)
    last = np.minimum.accumulate(np.where(stop, pos, length - 1)[:, ::-1], axis=1)[:, ::-1]
    return first, last


def _pearson_rows(rx: np.ndarray, ry: np.ndarray, valid: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Pearson correlation per row of two rank arrays (both ranks average to (n+1)/2), clipped like corrcoef."""
    mean = (n + 1) / 2.0
    dx = np.where(valid, rx - mean[:, None], 0.0)
    dy = np.where(valid, ry - mean[:, None], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.clip(np.sum(dx * dy, axis=1) / np.sqrt(np.sum(dx * dx, axis=1) * np.sum(dy * dy, axis=1)), -1, 1)


class _Slices:
    """Padded (row, position) gathers for per-pair Spearman ICs, with the label's sort order precomputed."""

    def __init__(self, cells: List[Tuple[np.ndarray, np.ndarray]], fwd: np.ndarray, min_n: int = 200) -> None:
        length = max([len(t) for t, _ in cells] + [1])
        self.min_n = min_n
        self.t = np.zeros((len(cells), length), dtype=np.int64)
        self.n = np.zeros((len(cells), length), dtype=np.int64)
        self.pad = np.ones((len(cells), length), dtype=bool)
        for i, (t, n) in enumerate(cells):
            self.t[i, : len(t)], self.n[i, : len(n)], self.pad[i, : len(t)] = t, n, False
        self.lengths = (~self.pad).sum(axis=1)
        self.y = np.where(self.pad, np.nan, fwd[self.t, self.n])
        self.y_ok = np.isfinite(self.y)
        key = np.where(self.y_ok, self.y, np.inf)
        self.y_order = np.argsort(key, axis=1, kind="stable")
        first, last = _tie_bounds(np.take_along_axis(key, self.y_order, axis=1))
        self.y_first, self.y_last = first, last
        tie_size = np.where(np.take_along_axis(self.y_ok, self.y_order, axis=1), last - first + 1, 1)
        self.y_no_ties = bool((tie_size == 1).all())
        self.y_may_tie_all = tie_size.max(axis=1) >= min_n  # only these rows can have an all-tied label subset

    def spearman(self, x: np.ndarray) -> np.ndarray:
        """``fitness._spearman`` per slice; ``x`` is (V * S, L) values gathered for V stacked versions."""
        reps = len(x) // len(self.t)
        valid = np.isfinite(x) & np.tile(self.y_ok, (reps, 1))
        rx, tied_x = _avg_ranks(x, valid)
        order = np.tile(self.y_order, (reps, 1))
        m = np.take_along_axis(valid, order, axis=1)
        c = np.cumsum(m, axis=1)
        if self.y_no_ties:
            ry = c.astype(np.float64)
        else:  # label ties: average rank of each tie group restricted to the valid cells
            first, last = np.tile(self.y_first, (reps, 1)), np.tile(self.y_last, (reps, 1))
            before = np.where(first > 0, np.take_along_axis(c, np.maximum(first - 1, 0), axis=1), 0)
            ry = before + (np.take_along_axis(c, last, axis=1) - before + 1) / 2.0
        n = c[:, -1]
        ic = _pearson_rows(np.take_along_axis(rx, order, axis=1), ry, m, n)
        ic = np.where(n < self.min_n, 0.0, ic)
        y_rows = np.tile(np.arange(len(self.t)), reps)
        tied_y = np.zeros(len(x), dtype=bool)
        for i in np.flatnonzero(np.tile(self.y_may_tie_all, reps) & (n >= self.min_n)):
            yv = self.y[y_rows[i]][valid[i]]
            tied_y[i] = yv.max() == yv.min()
        for i in np.flatnonzero((n >= self.min_n) & (tied_x | tied_y)):
            # reference: exact std()==0 -> 0.0, else corrcoef of constant ranks -> NaN
            ic[i] = 0.0 if (x[i][valid[i]].std() == 0 or self.y[y_rows[i]][valid[i]].std() == 0) else np.nan
        return ic

    def turnover(self, x: np.ndarray, skip_first: int = 100) -> np.ndarray:
        """``fitness.turnover`` per slice of (V * S, L) gathered values."""
        reps = len(x) // len(self.t)
        lengths = np.tile(self.lengths, reps)
        pos = np.arange(x.shape[1])
        use = (pos >= skip_first) & np.isfinite(x)
        cnt = use.sum(axis=1)
        order = np.argsort(~use, axis=1, kind="stable")  # used cells first, in time order
        s = np.take_along_axis(np.where(use, x, 0.0), order, axis=1)
        k = pos[None, :] < cnt[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = np.sum(s * k, axis=1) / cnt
            sd = np.sqrt(np.sum(np.where(k, s - mu[:, None], 0.0) ** 2, axis=1) / cnt)
            z = (s - mu[:, None]) / sd[:, None]
            d = np.where(k[:, 1:], np.abs(np.diff(z, axis=1)), 0.0)
            tv = np.sum(d, axis=1) / (cnt - 1) / 2.0
        return np.where((lengths <= skip_first) | (cnt < 10) | (sd == 0), 0.0, tv)


# ============================================================
# Kernel
# ============================================================

class TensorKernel:
    """Panel + config bound scorer. Build with :meth:`load` (disk-cached exposure projection)."""

    def __init__(self, panel: pd.DataFrame, cfg: MiningConfig, arrays: Optional[Mapping[str, Any]] = None) -> None:
        self.panel, self.cfg = panel, cfg
        self.reason = unsupported_reason(panel, cfg)
        self.timings: Dict[str, float] = {}
        tic = time.perf_counter()
        dates, pairs, t_codes, p_codes = tensor_factor.grid_codes(panel)
        self.t_codes, self.p_codes = t_codes, p_codes
        self.shape = (len(dates), len(pairs))
        self.exists = np.zeros(self.shape, dtype=bool)
        self.exists[t_codes, p_codes] = True
        row_pos = np.full(self.shape, len(panel))
        row_pos[t_codes, p_codes] = np.arange(len(panel))
        self.date_order = np.argsort(row_pos, axis=1, kind="stable")
        if self.reason:
            return
        self.max_group = int(self.exists.sum(axis=1).max())
        fwd = np.full(self.shape, np.nan)
        fwd[t_codes, p_codes] = panel["__fwd_ret__"].to_numpy(dtype=np.float64)
        self.fwd = fwd
        self._index_slices(panel, pairs, t_codes, p_codes)
        self.timings["index_s"] = time.perf_counter() - tic
        self._set_exposures(arrays if arrays is not None else self.build_arrays(panel, cfg))

    # ---------- factor-independent arrays (disk cache) ----------
    @staticmethod
    def build_arrays(panel: pd.DataFrame, cfg: MiningConfig) -> Dict[str, Any]:
        pcfg = mining._purify_config_for_panel(panel, cfg)  # noqa: SLF001
        basis_norm = normalize_basis(getattr(pcfg, "basis", "lean_k2"))
        dates, pairs, t_codes, p_codes = tensor_factor.grid_codes(panel)
        if basis_norm in {"raw", "lean_k1"}:
            x_long = np.zeros((len(panel), 0), dtype=np.float64)
            x_std_mat = np.zeros((len(dates), len(pairs), 0), dtype=np.float64)
            cols: List[str] = []
        elif basis_norm in {"lean_k2", "lean_k3"}:
            exists = np.zeros((len(dates), len(pairs)), dtype=bool)
            exists[t_codes, p_codes] = True
            close_grid = np.full((len(dates), len(pairs)), np.nan, dtype=np.float64)
            close_grid[t_codes, p_codes] = pd.to_numeric(panel["close"], errors="coerce").to_numpy(dtype=np.float64)
            rv_grid = None
            if "rv_72" in panel.columns:
                rv_grid = np.full((len(dates), len(pairs)), np.nan, dtype=np.float64)
                rv_grid[t_codes, p_codes] = pd.to_numeric(panel["rv_72"], errors="coerce").to_numpy(dtype=np.float64)
            beta1_std, lean2_std = build_lean_exposures(
                close_grid, [str(p) for p in pairs], rv_grid, active_mask=exists
            )
            if basis_norm == "lean_k2":
                x_std_mat = beta1_std
                cols = ["beta_btc_72"]
            else:
                x_std_mat = lean2_std
                cols = ["beta_btc_72", "rv_72"]
            x_long = x_std_mat[t_codes, p_codes]
        else:
            frame, cols = build_exposure_frame(panel, pcfg.exposures, cache_dir=pcfg.cache_dir, no_cache=pcfg.no_cache,
                                               panel_fingerprint_hint=pcfg.panel_fingerprint or None)
            x_long = frame[list(cols)].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64) if cols else \
                np.zeros((len(panel), 0))
            x_mat = np.full((len(dates), len(pairs), x_long.shape[1]), np.nan)
            x_mat[t_codes, p_codes] = x_long
            with _quiet():  # same arithmetic as purification._neutralize_balanced_panel, per column
                x_mean = np.nanmean(x_mat, axis=1, keepdims=True)
                x_std = np.nanstd(x_mat, axis=1, keepdims=True)
            x_mean = np.where(np.isfinite(x_mean), x_mean, 0.0)
            x_std = np.where(np.isfinite(x_std) & (x_std > 1e-12), x_std, 1.0)
            x_std_mat = np.where(np.isfinite(x_mat), (x_mat - x_mean) / (x_std + 1e-9), 0.0)
        sample = [v for _, v in _sample_group_items(panel, max_groups=128)]
        pos = panel.index.get_indexer(pd.Index(np.concatenate(sample)))
        sizes = [len(v) for v in sample]
        return {"x_long": x_long, "x_std_mat": x_std_mat, "cols": np.asarray(list(cols), dtype=str),
                "sample_pos": pos, "sample_sizes": np.asarray(sizes, dtype=np.int64)}

    @classmethod
    def cache_key(cls, panel: pd.DataFrame, cfg: MiningConfig) -> str:
        pcfg = mining._purify_config(cfg)  # noqa: SLF001
        payload = {
            "v": KERNEL_VERSION,
            "panel": panel_fingerprint(panel),
            "basis": normalize_basis(getattr(pcfg, "basis", "lean_k2")),
            "exposures": list(pcfg.exposures),
            "nw_maxlags": int(getattr(cfg, "nw_maxlags", 12) or 12),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]

    @classmethod
    def load(cls, panel: pd.DataFrame, cfg: MiningConfig, cache_dir: str | Path | None) -> "TensorKernel":
        """Load the exposure projection from ``cache_dir`` (build and save it on a miss)."""
        if unsupported_reason(panel, cfg) or not cache_dir:
            return cls(panel, cfg)
        path = Path(cache_dir) / f"tensor_kernel_{cls.cache_key(panel, cfg)}.npz"
        tic = time.perf_counter()
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                arrays = {k: data[k] for k in data.files}
            kernel = cls(panel, cfg, arrays)
            kernel.timings.update(load_s=time.perf_counter() - tic, cache_hit=1.0)
            return kernel
        arrays = cls.build_arrays(panel, cfg)
        build_s = time.perf_counter() - tic
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **arrays)
        tmp.replace(path)
        kernel = cls(panel, cfg, arrays)
        kernel.timings.update(build_s=build_s, build_save_s=time.perf_counter() - tic, cache_hit=0.0)
        return kernel

    def _set_exposures(self, arrays: Mapping[str, Any]) -> None:
        self.cols = [str(c) for c in arrays["cols"]]
        x_long = np.asarray(arrays["x_long"], dtype=np.float64)
        self.x_long = x_long
        self.x_std_mat = np.asarray(arrays["x_std_mat"], dtype=np.float64)
        # Moments for |corr| scoring: globally centred columns keep the one-pass sums well conditioned.
        finite = np.isfinite(x_long)
        with _quiet():
            centre = np.nanmean(x_long, axis=0)
        centre = np.where(np.isfinite(centre), centre, 0.0)
        xz = np.where(finite, x_long - centre, 0.0)
        self._mf = finite.astype(np.float64)
        self._b1 = np.concatenate([self._mf, xz, xz * xz], axis=1)
        self._b2 = np.concatenate([self._mf, xz], axis=1)
        pos = np.asarray(arrays["sample_pos"], dtype=np.int64)
        sizes = np.asarray(arrays["sample_sizes"], dtype=np.int64)
        groups = np.split(pos, np.cumsum(sizes)[:-1])
        self.sample_t = np.asarray([self.t_codes[g[0]] for g in groups], dtype=np.int64)
        n_k = x_long.shape[1]
        self.sample_x = np.full((len(groups), self.shape[1], n_k), np.nan)
        self.sample_in = np.zeros((len(groups), self.shape[1]), dtype=bool)
        for s, g in enumerate(groups):
            self.sample_x[s, self.p_codes[g]] = x_long[g]
            self.sample_in[s, self.p_codes[g]] = True

    def _index_slices(self, panel: pd.DataFrame, pairs: np.ndarray, t_codes: np.ndarray, p_codes: np.ndarray) -> None:
        cfg = self.cfg
        date = pd.to_datetime(panel["date"], utc=True)
        ts = lambda v: pd.Timestamp(v, tz="UTC")  # noqa: E731
        in_train = ((date >= ts(cfg.train3[0])) & (date < ts(cfg.train3[1]))).to_numpy()
        in_val = ((date >= ts(cfg.val3[0])) & (date < ts(cfg.val3[1]))).to_numpy()
        windows = [((date >= ts(a)) & (date < ts(b))).to_numpy() for a, b in cfg.val_windows]
        train_cells, win_cells, oos_pos, kept = [], [], [], []
        for _, indexer in mining._pair_indexers_in_big(panel):  # noqa: SLF001 - same pair order as the reference
            rows = np.arange(len(panel))[indexer]
            if len(rows) < 500:
                continue
            kept.append(int(p_codes[rows[0]]))
            tr = rows[in_train[rows]]
            train_cells.append((t_codes[tr], p_codes[tr]))
            for w in windows:
                r = rows[w[rows]]
                win_cells.append((t_codes[r], p_codes[r]))
            oos_pos.append(rows[in_val[rows]])
        self.kept = np.asarray(kept, dtype=np.int64)
        self.n_windows = len(windows)
        self.train = _Slices(train_cells, self.fwd) if kept else None
        self.wins = _Slices(win_cells, self.fwd) if kept and windows else None
        oos = np.concatenate(oos_pos) if oos_pos else np.zeros(0, dtype=np.int64)
        self.oos_t, self.oos_n = t_codes[oos], p_codes[oos]
        # XS IC: VAL3 dates where a kept pair has a row, columns = kept pairs with VAL3 rows.
        xs_cols = [k for k, rows in zip(kept, oos_pos) if len(rows)]
        val_t = np.unique(t_codes[np.concatenate(oos_pos)]) if xs_cols else np.zeros(0, dtype=np.int64)
        self.xs_t, self.xs_cols = val_t, np.asarray(xs_cols, dtype=np.int64)
        member = np.zeros(self.shape, dtype=bool)
        for k, rows in zip(kept, oos_pos):
            member[t_codes[rows], k] = True
        self.xs_member = member[np.ix_(val_t, self.xs_cols)]
        self.xs_y = np.where(self.xs_member, self.fwd[np.ix_(val_t, self.xs_cols)], np.nan)
        # Also record TRAIN3 XS IC slice for XS NW HAC & sign-consistency checks
        tr_pos = [rows[in_train[rows]] for _, indexer in mining._pair_indexers_in_big(panel)
                  if len(rows := np.arange(len(panel))[indexer]) >= 500]
        tr_cols = [k for k, rows in zip(kept, tr_pos) if len(rows)]
        tr_t = np.unique(t_codes[np.concatenate(tr_pos)]) if tr_cols else np.zeros(0, dtype=np.int64)
        self.tr_xs_t, self.tr_xs_cols = tr_t, np.asarray(tr_cols, dtype=np.int64)
        tr_member = np.zeros(self.shape, dtype=bool)
        for k, rows in zip(kept, tr_pos):
            tr_member[t_codes[rows], k] = True
        self.tr_xs_member = tr_member[np.ix_(tr_t, self.tr_xs_cols)]
        self.tr_xs_y = np.where(self.tr_xs_member, self.fwd[np.ix_(tr_t, self.tr_xs_cols)], np.nan)

    # ---------- per-candidate pipeline ----------
    def _clean(self, raw: np.ndarray) -> np.ndarray:
        """winsorize_cross_section('mad') then standardize_cross_section('zscore') on the (T, N) grid."""
        x = raw
        with _quiet():
            if self.max_group >= 3:
                med = _row_median(x)
                mad = _row_median(np.abs(x - med))
                width = 5.0 * 1.4826 * mad
                x = np.where(mad > 1e-12, np.clip(x, med - width, med + width), x)
            mean = _group_mean(x, self.date_order)
            centered = x - mean
            std = np.sqrt(_group_mean(centered ** 2, self.date_order))
            out = np.where(std > 1e-12, (x - mean) / (std + 1e-9), 0.0)
        out = np.where(self.exists, out, np.nan)
        return np.where(np.isfinite(out), out, np.nan)

    def _subsets(self, ys: Sequence[np.ndarray], max_cols: int, max_rows: int) -> List[List[int]]:
        """``purification._global_exposure_subset`` for many factors at once (column indices)."""
        n_k = len(self.cols)
        if not n_k or max_cols <= 0:
            return [[] for _ in ys]
        if n_k <= max_cols:
            return [list(range(n_k)) for _ in ys]
        out: List[Optional[List[int]]] = [None] * len(ys)
        weights, wy, wy2, todo = [], [], [], []
        for i, y in enumerate(ys):
            y_long = y[self.t_codes, self.p_codes]
            idx = np.flatnonzero(np.isfinite(y_long))
            if len(idx) < 100:
                out[i] = []
                continue
            if len(idx) > max_rows:
                idx = idx[np.linspace(0, len(idx) - 1, int(max_rows), dtype=int)]
            yv = y_long[idx]
            if float(np.nanstd(yv)) <= 1e-12:
                out[i] = []
                continue
            w = np.zeros(len(y_long))
            w[idx] = 1.0
            yc = np.zeros(len(y_long))
            yc[idx] = yv - yv.mean()
            weights.append(w), wy.append(yc), wy2.append(yc * yc), todo.append(i)
        if todo:
            m1 = np.asarray(weights) @ self._b1
            m2 = np.asarray(wy) @ self._b2
            syy = np.asarray(wy2) @ self._mf
            n, sx, sxx = m1[:, :n_k], m1[:, n_k:2 * n_k], m1[:, 2 * n_k:]
            sy, sxy = m2[:, :n_k], m2[:, n_k:]
            with _quiet():
                cx = sxx - sx * sx / n
                cy = syy - sy * sy / n
                corr = np.abs((sxy - sx * sy / n) / np.sqrt(cx * cy))
                x_sd = np.sqrt(np.maximum(cx, 0.0) / n)
            score = np.where((n < 100) | ~(x_sd > 1e-12) | ~np.isfinite(corr), 0.0, corr)
            for row, i in enumerate(todo):
                out[i] = [int(c) for c in np.argsort(-score[row], kind="stable")[:max_cols]]
        return out  # type: ignore[return-value]

    def _neutralize(self, y_mat: np.ndarray, cols: List[int]) -> np.ndarray:
        """``purification._neutralize_balanced_panel`` / ``neutralize_xs`` on the grid."""
        y_valid = np.isfinite(y_mat)
        valid_counts = y_valid.sum(axis=1)
        with _quiet():
            y_mean = np.nanmean(y_mat, axis=1, keepdims=True)
        y_mean = np.where(np.isfinite(y_mean), y_mean, 0.0)
        y0 = np.where(y_valid, y_mat - y_mean, 0.0)
        if not cols:
            resid = np.where((valid_counts[:, None] >= 3) & y_valid, y0, y_mat)
            return np.where(np.isfinite(resid), resid, np.nan)
        x_std_mat = self.x_std_mat[:, :, cols]
        cnt_t = np.maximum(valid_counts, 1)[:, None, None]
        xe_raw = np.where(y_valid[:, :, None] & np.isfinite(x_std_mat), x_std_mat, 0.0)
        xe_mean = np.sum(xe_raw, axis=1, keepdims=True) / cnt_t
        x_eff = np.where(y_valid[:, :, None], xe_raw - xe_mean, 0.0)
        x_eff_t = x_eff.transpose(0, 2, 1)
        xtx = x_eff_t @ x_eff
        xty = (x_eff_t @ y0[:, :, None])[..., 0]
        eye = np.eye(len(cols), dtype=float)[None, :, :]
        alpha = max(float(self.cfg.purify_ridge_alpha), 1e-9)
        try:
            beta = np.linalg.solve(xtx + alpha * eye, xty[..., None])[..., 0]
        except np.linalg.LinAlgError:
            beta = np.einsum("tkl,tl->tk", np.linalg.pinv(xtx + alpha * eye), xty)
        resid = y0 - (x_eff @ beta[:, :, None])[..., 0]
        resid = np.where((valid_counts[:, None] >= 3) & y_valid, resid, y_mat)
        return np.where(np.isfinite(resid), resid, np.nan)

    def _exposure_r2(self, clean: np.ndarray, resid: np.ndarray) -> float:
        """``purification.residual_exposure_r2``."""
        with _quiet():
            y0 = clean - np.nanmean(clean, axis=1, keepdims=True)
        mask = np.isfinite(y0) & np.isfinite(resid)
        if int(mask.sum()) < 10:
            return 0.0
        denom = float(np.sum(np.square(y0[mask])))
        if denom <= 1e-12:
            return 0.0
        return float(max(0.0, min(1.0, 1.0 - float(np.sum(np.square(resid[mask]))) / denom)))

    def _max_exposure_corr(self, target: np.ndarray, cols: List[int]) -> float:
        """``purification.max_abs_exposure_corr`` over the 128 sampled dates."""
        if not cols or self.max_group < 3:
            return 0.0
        y = np.where(self.sample_in, target[self.sample_t], np.nan)  # (S, N)
        y_ok = np.isfinite(y)
        with _quiet():
            y_sd = np.nanstd(y, axis=1)
        date_ok = (y_ok.sum(axis=1) >= 3) & (y_sd > 1e-12)
        x = self.sample_x[:, :, cols]  # (S, N, k)
        mask = np.isfinite(x) & y_ok[:, :, None] & date_ok[:, None, None]
        cnt = mask.sum(axis=1)
        yb = np.where(mask, y[:, :, None], 0.0)
        xb = np.where(mask, x, 0.0)
        with _quiet():
            my, mx = yb.sum(axis=1) / cnt, xb.sum(axis=1) / cnt
            dy = np.where(mask, y[:, :, None] - my[:, None, :], 0.0)
            dx = np.where(mask, x - mx[:, None, :], 0.0)
            x_sd = np.sqrt(np.sum(dx * dx, axis=1) / cnt)
            corr = np.sum(dx * dy, axis=1) / np.sqrt(np.sum(dx * dx, axis=1) * np.sum(dy * dy, axis=1))
        use = (cnt >= 3) & (x_sd > 1e-12) & np.isfinite(corr)
        means = [float(np.mean(np.abs(corr[use[:, j], j]))) for j in range(len(cols)) if use[:, j].any()]
        return float(max(means)) if means else 0.0

    def _xs_ic_series(self, stack: np.ndarray, t_idx: np.ndarray, cols: np.ndarray,
                      member: np.ndarray, y_mat: np.ndarray) -> List[np.ndarray]:
        if not len(cols) or not len(t_idx):
            return [np.zeros(0, dtype=np.float64) for _ in range(len(stack))]
        n_dates = len(t_idx)
        f = np.where(member, stack[:, t_idx[:, None], cols[None, :]], np.nan)
        f = f.reshape(len(stack) * n_dates, -1)
        y = np.tile(y_mat, (len(stack), 1))
        valid = ~np.isnan(f) & ~np.isnan(y)
        n = valid.sum(axis=1)
        (rf, tied_f), (ry, tied_y) = _avg_ranks(f, valid), _avg_ranks(y, valid)
        ic = _pearson_rows(rf, ry, valid, n)
        use = ((n >= 3) & ~tied_f & ~tied_y).reshape(len(stack), n_dates)
        ic = np.where(use, ic.reshape(len(stack), n_dates), np.nan)
        return [ic[v] for v in range(len(stack))]

    def _xs_ic(self, stack: np.ndarray) -> List[float]:
        """``fitness.cross_sectional_ic`` on VAL3 (rank across kept pairs per date) for stacked versions."""
        series = self._xs_ic_series(stack, self.xs_t, self.xs_cols, self.xs_member, self.xs_y)
        return [float(np.nanmean(s)) if np.isfinite(s).any() else 0.0 for s in series]

    def _composite(self, versions: Sequence[np.ndarray]) -> List[Dict[str, Any]]:
        """``mining_eval._eval_composite_series`` (without the OOS series) for each version."""
        cfg = self.cfg
        if not len(self.kept):
            return [{"status": "insufficient"} for _ in versions]
        stack = np.stack(versions)
        n_v, n_p = len(versions), len(self.kept)
        tr, wn = self.train, self.wins
        x_tr = np.where(np.tile(tr.pad, (n_v, 1)), np.nan, stack[:, tr.t, tr.n].reshape(n_v * n_p, -1))
        x_wn = np.where(np.tile(wn.pad, (n_v, 1)), np.nan, stack[:, wn.t, wn.n].reshape(n_v * len(wn.t), -1))
        train_ics = tr.spearman(x_tr).reshape(n_v, n_p)
        wins = wn.spearman(x_wn).reshape(n_v, n_p, self.n_windows)
        turnovers = tr.turnover(x_tr).reshape(n_v, n_p)
        xs_val_series = self._xs_ic_series(stack, self.xs_t, self.xs_cols, self.xs_member, self.xs_y)
        xs_tr_series = self._xs_ic_series(stack, self.tr_xs_t, self.tr_xs_cols, self.tr_xs_member, self.tr_xs_y)
        xs_ics = [float(np.nanmean(s)) if np.isfinite(s).any() else 0.0 for s in xs_val_series]
        xs_tr_ics = [float(np.nanmean(s)) if np.isfinite(s).any() else 0.0 for s in xs_tr_series]
        nw_maxlags = int(getattr(cfg, "nw_maxlags", 12) or 12)
        fcfg = F.FitnessConfig(fee=cfg.fee_rate, slippage=cfg.slippage, turnover_weight=cfg.turnover_weight,
                               stability_mode=cfg.stability_mode, xs_weight=cfg.xs_weight)
        out = []
        for v in range(n_v):
            win = wins[v]
            per_pair_mean = [float(np.mean(row)) for row in win]
            val_ic_mean = float(np.mean(per_pair_mean))
            sign_agree = sum(1 for ic in per_pair_mean if ic * val_ic_mean > 0)
            with _quiet():
                per_window = [float(np.nanmean(win[:, w])) for w in range(self.n_windows)]
            turnover_mean = float(np.mean(turnovers[v]))
            train_ic = float(np.mean(train_ics[v]))
            nw_stats = F.xs_newey_west_tstat_segmented([xs_tr_series[v], xs_val_series[v]], maxlags=nw_maxlags)
            fit = F.composite_fitness(ts_ics=per_window, xs_ic=xs_ics[v], turnover_val=turnover_mean,
                                      sign_agree=sign_agree, n_pairs=len(per_pair_mean), train_ic=train_ic, cfg=fcfg)
            out.append({
                "status": "ok", "eval_mode": "composite", "train_ic": train_ic,
                "oos_ic": float(fit["combined_ic"]), "ts_agg": float(fit["ts_agg"]), "xs_ic": float(xs_ics[v]),
                "xs_ic_train": float(xs_tr_ics[v]), "xs_ic_val": float(xs_ics[v]),
                "xs_nw_tstat": float(nw_stats["t_stat"]), "xs_nw_p_value": float(nw_stats["p_value"]),
                "turnover": turnover_mean, "cost_mult": fit["cost_mult"], "sign_agree": sign_agree,
                "n_pairs": len(per_pair_mean), "combined": fit["fitness"], "fitness": fit["fitness"],
                "per_window_ic": per_window,
                "passes": (abs(fit["combined_ic"]) >= cfg.ic_gate and sign_agree >= cfg.sign_gate
                           and fit["fitness"] > 0),
            })
        return out

    def score(self, matrices: Sequence[np.ndarray], expressions: Sequence[str],
              pool_ranks: Optional[Mapping[str, np.ndarray]] = None) -> List[Dict[str, Any]]:
        """Metrics for each candidate, in ``mining.eval_ic(..., return_oos_series=True)`` form.

        Adds ``active_frac`` (share of non-zero, non-NaN raw cells), ``max_corr_to_pool``,
        ``collision_expression`` and ``kernel_path`` ("kernel" or "reference").
        """
        pool_ranks = pool_ranks or {}
        if self.reason:
            out = []
            for mat, expr in zip(matrices, expressions):
                metrics = mining.eval_ic(self.panel, expr, self.cfg, return_oos_series=True)
                metrics["active_frac"] = self._active_frac(mat)
                out.append(self._finish(metrics, expr, pool_ranks, "reference"))
            return out
        pcfg = mining._purify_config(self.cfg)  # noqa: SLF001
        basis_norm = normalize_basis(getattr(pcfg, "basis", "lean_k2"))
        raws = []
        for mat in matrices:
            raw = np.asarray(mat, dtype=np.float64)
            raws.append(np.where(self.exists & np.isfinite(raw), raw, np.nan))
        if basis_norm == "raw":
            cleans = raws
            neutrals = raws
            diag_cols = [[] for _ in cleans]
        elif basis_norm == "lean_k1":
            cleans = [neutralize_xs(r, basis="lean_k1", active_mask=self.exists) for r in raws]
            neutrals = cleans
            diag_cols = [[] for _ in cleans]
        elif basis_norm in {"lean_k2", "lean_k3"}:
            cleans = [neutralize_xs(r, basis="lean_k1", active_mask=self.exists) for r in raws]
            cols = list(range(len(self.cols)))
            neutrals = [
                neutralize_xs(
                    r,
                    self.x_std_mat,
                    basis=basis_norm,
                    ridge_alpha=self.cfg.purify_ridge_alpha,
                    active_mask=self.exists,
                )
                for r in raws
            ]
            diag_cols = [cols for _ in cleans]
        else:
            cleans = [self._clean(r) for r in raws]
            sub_cols = max(1, min(self.max_group - 2, 8))
            subsets = self._subsets(cleans, sub_cols, 50_000) if self.max_group >= 3 else [[] for _ in cleans]
            neutrals = [self._neutralize(c, cols) for c, cols in zip(cleans, subsets)]
            diag_cols = self._subsets(neutrals, min(8, max(1, self.max_group - 2)) if self.cols else 0, 25_000)
        return [self._score_one(*args, pool_ranks) for args in zip(raws, cleans, neutrals, diag_cols, expressions)]

    def _score_one(self, raw: np.ndarray, clean: np.ndarray, neutral: np.ndarray, cols: List[int], expr: str,
                   pool_ranks: Mapping[str, np.ndarray]) -> Dict[str, Any]:
        pcfg = mining._purify_config(self.cfg)  # noqa: SLF001
        basis_norm = normalize_basis(getattr(pcfg, "basis", "lean_k2"))
        diagnostics = {
            "purify_mode": pcfg.mode, "purify_basis": basis_norm,
            "purify_winsor": pcfg.winsor, "purify_standardize": pcfg.standardize,
            "purify_neutralize": pcfg.neutralize,
            "purify_exposures": list(self.cols) if basis_norm != "n8" else list(pcfg.exposures),
            "exposure_count": len(self.cols), "exposure_r2": self._exposure_r2(clean, neutral),
            "max_exposure_corr": self._max_exposure_corr(neutral, cols),
        }
        metrics = mining.merge_composite_versions(
            self.panel, self.cfg, *self._composite([raw, clean, neutral]), diagnostics,
        )
        if metrics.get("status") == "ok":
            metrics["oos_series"] = neutral[self.oos_t, self.oos_n]
        metrics["active_frac"] = self._active_frac(raw)
        return self._finish(metrics, expr, pool_ranks, "kernel")

    def _active_frac(self, mat: np.ndarray) -> float:
        raw = np.asarray(mat, dtype=np.float64)
        return float(np.sum(self.exists & np.isfinite(raw) & (raw != 0)) / max(1, int(self.exists.sum())))

    @staticmethod
    def _finish(metrics: Dict[str, Any], expr: str, pool_ranks: Mapping[str, np.ndarray], path: str) -> Dict[str, Any]:
        max_corr, collision = pool_collision(expr, metrics.get("oos_series", []), pool_ranks)
        metrics.update(max_corr_to_pool=max_corr, collision_expression=collision, kernel_path=path)
        return metrics
